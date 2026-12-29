# `dspy-gate` — High-Level Design (HLD)

## 1. Overview

### The Problem: Why Regular Tests Aren't Enough for LLM Apps
In traditional software, if you change a function and open a pull request, automated tests (`pytest`) tell you immediately whether you broke something. If tests fail, the PR is blocked.

LLM-powered apps don't have that safety net by default:
- **Silent regressions:** A small wording tweak, a new DSPy pipeline step, or a model update from your provider can fix one case while quietly breaking five others that used to pass.
- **Hard-to-debug multi-step failures:** If an AI workflow has Step 1 → Step 2 and the final answer is wrong, looking only at the final score doesn't tell you whether Step 1 made the mistake or Step 2 did.
- **Painful model switches:** Prompts tuned by hand for an expensive model often lose accuracy when moved to a cheaper or local model, forcing developers to guess and rewrite prompts manually.
- **Hidden cost and speed spikes:** An edit might keep accuracy high while doubling token usage (cost) or blowing past your latency limit.

`dspy-gate` solves this by acting like **pytest + a performance/cost gate + an automated prompt tuner** inside your CI/CD pipeline (built as a Python CLI and GitHub Action).

---

### Quick Mental Model: What Is DSPy?
If you're new to **DSPy**, think of it as separating *what* your AI steps should do from the exact wording sent to the model:
- Instead of maintaining giant hand-written prompt strings, you define typed Python **signatures** (e.g., *"take `alert_text`, return `severity`"*).
- You chain those steps together inside a Python class (a **module** / pipeline).
- DSPy **optimizers** (`BootstrapFewShot`, `MIPROv2`, `GEPA`) act like a lightweight compile step: they test candidate instructions and few-shot examples against your labeled training examples, score them with your metric, and pick the best-performing setup.
- The result is saved as a plain JSON file (`dspy_state.json`) containing the tuned instructions and examples — no model weights, just versioned program state.

`dspy-gate` treats that JSON snapshot like a **build artifact**, not a random prompt string pasted into code.

---

### A Concrete Example: `incident_triage`
Imagine an on-call bot that receives monitoring alerts like `"Checkout API returning 502 spike in us-east-1"` and runs a 2-step DSPy pipeline:
1. **`classify_severity`:** Reads the alert and predicts a severity (`P1`, `P2`, `P3`, or `P4`).
2. **`extract_service`:** Reads the alert *plus* the severity from Step 1 and outputs the affected service (`checkout-api`).

Here is how `dspy-gate` helps in three everyday situations:

1. **You change code, data, or model and open a PR (`dspy-gate check`):**
   - `dspy-gate` runs your pipeline on a fixed set of labeled alerts (e.g., 20 held-out test cases).
   - It compares every case against your pinned **baseline** (your last known-good version).
   - It checks your budgets (minimum accuracy, maximum accuracy drop, p95 latency, and estimated cost per 1,000 requests).
   - Suppose alert `inc-007` used to pass and now fails (`PASS -> FAIL`). Using **cascade attribution**, `dspy-gate` inspects Step 1 and Step 2 in order and tells you Step 1 wrongly predicted `P3` instead of `P1` — pinpointing the *earliest* failing step instead of making you guess.
   - It prints a summary table in your terminal and writes a Markdown report for the PR comment, then exits `0` (pass), `1` (regression/budget violation), or `2` (config/runtime error) so GitHub Actions knows whether to block the PR.

2. **You want to cut costs by switching to a cheaper model (`dspy-gate migrate`):**
   - Say you want to move from an expensive frontier model to a cheaper or local model.
   - `dspy-gate migrate --to <new-model>` gives you a clear 3-row side-by-side comparison (*illustrative numbers*):

   | Stage | Accuracy | Cost / 1k Requests | What It Tells You |
   | --- | ---: | ---: | --- |
   | `Old Model (baseline)` | 86% | \$0.80 | Where you are today |
   | `New Model (baseline prompt)` | 68% | \$0.10 | How badly accuracy drops if you just swap the model |
   | `New Model (re-compiled)` | 85% | \$0.12 | How much accuracy DSPy recovers automatically (and your real savings) |

   - You only switch your baseline when you're happy with the numbers.

3. **You want reproducible, safe history (`dspy-gate compile`):**
   - Every compile writes a brand-new, immutable folder named with a unique `compile_id` (e.g., `20261229_085000Z_bootstrap_openai-gpt-4o-mini_a1b2c3`) holding the saved DSPy state (`dspy_state.json`), metadata like model/git SHA/hashes (`manifest.json`), and per-example results (`eval_results.json`).
   - Old baselines are never overwritten silently; you explicitly choose which snapshot becomes the official baseline with `--promote`.

---

### How the Pieces Work Together (High-Level Flow)
```mermaid
flowchart LR
    DATA["Labeled dataset (dataset.jsonl)"] --> COMPILE["compile / migrate (tune with DSPy)"]
    PIPE["Pipeline & metrics (pipeline.py, metrics.py)"] --> COMPILE
    COMPILE --> ART["Immutable snapshot (artifacts/compile_id)"]
    ART -- "--promote" --> BASE["Pinned baseline (baseline.json)"]
    BASE --> CHECK["check (on every PR)"]
    PIPE --> CHECK
    DATA --> CHECK
    CHECK --> OUT["PR Markdown diff + exit code 0 / 1 / 2"]
```

### Quick Glossary (Plain English)
| Term | What It Means |
| --- | --- |
| **Baseline** | Your last trusted, known-good compiled snapshot that future changes are measured against. |
| **`compile_id`** | Unique ID for one saved build snapshot (timestamp + optimizer + model + short hash). |
| **Eval dataset** | Held-out test examples the optimizer never trained on, used to measure real-world quality fairly. |
| **Deterministic metric** | A fast, rule-based check (exact match, regex, JSON schema) that scores answers without paying for an extra LLM call. You can also plug in an LLM-as-a-judge metric when rules aren't enough. |
| **`accuracy` vs. `pass_rate`** | `accuracy` is the average score across all examples (allows partial credit, e.g., `0.5` if 1 of 2 steps succeeded). `pass_rate` is the fraction of examples that strictly passed (used to spot `PASS -> FAIL` flips). |
| **p95 latency** | The response time that 95% of requests finish faster than — catches slow tail requests that an average hides. |
| **Cascade attribution** | When an example fails overall, checking each pipeline step in execution order to flag the *first* step that went wrong. |
| **Budget** | A hard guardrail in `gate.yaml` (e.g., `min_accuracy: 0.80`, `max_accuracy_drop: 0.03`, `max_p95_latency_ms: 2500`, `max_avg_cost_usd_per_1k: 0.50`). |

---

## 2. Goals and Non-Goals

### Goals
- **Deterministic-first CI gating:** Fast, repeatable evaluations using exact/schema/regex metrics by default, with unambiguous exit codes:
  - `0` — Gate passed (all configured budgets satisfied)
  - `1` — Regression detected or budget violated
  - `2` — Config, schema, missing/incompatible artifact, or runtime error
- **Immutable artifact lineage:** Every compile writes a new directory keyed by `compile_id` with JSON-only serialized DSPy state, manifest provenance (including structural signature fingerprint), and full per-example results. Baselines are never overwritten silently.
- **Simple, extensible Python architecture:** Small, single-responsibility modules with readable names, minimal dependencies (`dspy`, `typer`, `pydantic`, `pyyaml`, `rich`), and clean extension points for new optimizers and report formats.
- **Safe offline testing:** All core logic works without live LLM API keys via a `FakeLM` subclassing `dspy.BaseLM`.
- **Actionable failure attribution:** Surface which predictor stage in a multi-step DSPy pipeline failed first instead of only reporting a failing end-to-end score.
- **Repeatable model migration:** Quantify raw regression of the baseline prompt on a new model, re-compile for that model, and compare accuracy and cost per 1k requests side by side without silently mutating `baseline.json` or `gate.yaml`.

### Non-Goals
- Hosted SaaS dashboard, web UI, or database storage (artifacts live as plain files on disk or in CI storage/cache).
- Posting PR comments from inside the Python CLI (the CLI writes Markdown; `.github/workflows/dspy-gate.yml` posts the comment).
- Sandboxing untrusted `gate.yaml` configs from external forks (dynamic loading runs local repository Python code, matching pytest/mypy trust models; CI skips secret-bearing runs on fork PRs).
- Pickle/cloudpickle whole-program serialization (`save_program=True`) due to arbitrary code execution risk.
- Automatic edits to `gate.yaml` during `compile` or `migrate`.

---

## 3. System Architecture

```mermaid
flowchart TD
    CLI["cli.py (Typer Entrypoints)"]
    CFG["config.py (gate.yaml Schema)"]
    MOD["models.py (Domain Schemas & Errors)"]
    UTIL["utils.py (Hash, Cost, Percentile, LM)"]
    LOAD["loader.py (Dynamic Imports & Splits)"]
    ART["artifacts.py (Immutable Snapshot Store)"]
    ATTR["attribution.py (Trace, Stage Contracts, GEPA)"]
    RUN["runner.py (Eval & Budget Engine)"]
    OPT["optimizers.py (Strategy Registry)"]
    REP["reporter.py (Diff, Rich & Markdown)"]
    DSPY["DSPy Runtime (dspy.context / Optimizers)"]

    CLI --> CFG
    CLI --> LOAD
    CLI --> ART
    CLI --> OPT
    CLI --> RUN
    CLI --> ATTR
    CLI --> REP
    CLI --> UTIL
    CLI --> MOD

    OPT --> DSPY
    OPT --> RUN
    OPT --> ATTR
    OPT --> LOAD
    OPT --> CFG
    OPT --> MOD

    RUN --> DSPY
    RUN --> ATTR
    RUN --> LOAD
    RUN --> UTIL
    RUN --> CFG
    RUN --> MOD

    REP --> RUN
    REP --> CFG
    REP --> MOD

    ART --> DSPY
    ART --> UTIL
    ART --> MOD

    ATTR --> DSPY
    ATTR --> UTIL
    ATTR --> MOD

    LOAD --> DSPY
    LOAD --> UTIL
    LOAD --> CFG
    LOAD --> MOD

    UTIL --> DSPY
    UTIL --> CFG
    UTIL --> MOD
    CFG --> MOD
```

### Module Responsibilities
| Module | Responsibility |
| --- | --- |
| `models.py` | Shared Pydantic domain models, exit code constants, and exception hierarchy (keeps dependencies acyclic). |
| `config.py` | Parses and strictly validates `gate.yaml` (`extra="forbid"`, `allow_inf_nan=False`), resolves relative paths, enforces cross-field invariants. |
| `utils.py` | Canonical/strict JSON helpers, SHA-256 hashing, git SHA lookup, cost-per-1k math, linear-interpolated percentiles, slug sanitization, `compile_id` generation, token usage extraction, and `dspy.LM` factory. |
| `loader.py` | Dynamically loads `path_or_module:symbol` pipelines and metrics; reads JSONL datasets into `DatasetRecord`s; performs leak-safe split resolution. |
| `artifacts.py` | Validates `compile_id` against traversal/symlinks, checks `schema_version` and `pipeline_fingerprint`, atomically writes immutable artifact directories and `baseline.json`. |
| `attribution.py` | Normalizes metric outputs, maps DSPy predictor IDs to attribute names, records execution-order stage outputs and optional contract scores, computes `first_failure_stage`, warns on unmatched metric keys, and builds GEPA feedback metrics. |
| `runner.py` | Evaluates a `dspy.Module` inside `dspy.context(...)` with cache disabled by default, captures latency, token usage, traces, and per-example errors, aggregates `MetricsSummary`, and checks budgets. |
| `optimizers.py` | Strategy registry mapping `none`, `bootstrap`, `miprov2`, `gepa` to thin DSPy wrappers, plus budget-aware `auto` shootout selection on `valset`. |
| `reporter.py` | Builds `DiffReport` and 3-row `MigrationReport`, renders escaped/truncated Rich terminal output and Markdown PR/migration reports. |
| `cli.py` | Thin Typer command layer (`init`, `compile`, `check`, `migrate`) with centralized error handling mapping **all** failures (`DspyGateError` and unexpected exceptions) to exit code `2`. |

---

## 4. Core Workflows

### 4.1 `init` Flow
1. Creates starter `gate.yaml` (minimal, valid, commented template) and `<dir>/.dspy_gate/artifacts/`.
2. Refuses to overwrite an existing `gate.yaml` unless `--force` is passed (exit `2`).
3. Does not overwrite or generate user `pipeline.py`, `metrics.py`, or `dataset.jsonl`.

### 4.2 `compile` Flow
```mermaid
sequenceDiagram
    participant U as User / CI
    participant CLI as cli.py
    participant L as loader.py
    participant O as optimizers.py
    participant R as runner.py
    participant A as artifacts.py

    U->>CLI: dspy-gate compile --config gate.yaml --optimizer auto [--promote]
    CLI->>L: Load pipeline factory, metrics, train/val/eval splits
    CLI->>O: Run optimizer (for auto, select winner on valset)
    O-->>CLI: OptimizeResult (winning module, metadata, skipped adapters)
    CLI->>R: Single final eval on held-out eval split
    CLI->>A: Atomically write immutable artifact (<compile_id>)
    opt --promote
        CLI->>A: Atomically update baseline.json -> compile_id
    end
```
- `auto` selects the winning optimizer on `valset` (explicit `val` split or a deterministic disjoint subset of `train`), never on `evalset`, so the single final `evalset` score remains unbiased.
- Note: `compile` exits `0` upon saving the artifact even if `budgets.min_accuracy` is unmet (it prints a warning if `min_accuracy` is missed; CI gating is `check`'s job).

### 4.3 `check` Flow
1. Load and strictly validate `gate.yaml`.
2. Resolve baseline `compile_id` via precedence: `--baseline` flag -> `gate.yaml:baseline_id` -> `baseline_pointer_path` -> `None`. If a configured `baseline_id` or `baseline.json` pointer is missing or corrupt, fail with `ArtifactError` (exit `2`) rather than silently falling back.
3. Baseline evaluation data comes from the baseline artifact's saved `eval_results.json`.
4. Determine candidate evaluation:
   - **`--candidate <id> --reuse-eval`:** Reuse that artifact's saved `eval_results.json` (no LLM calls).
   - **`--candidate <id>`:** Instantiate the current pipeline, load the candidate's `dspy_state.json` (verifying `pipeline_fingerprint` match), and evaluate live.
   - **`--uncompiled`:** Instantiate the current pipeline without loading any saved state and evaluate live (used to gate structural or instruction changes before re-compiling).
   - **Default (no `--candidate`, no `--uncompiled`):** Instantiate the current pipeline. If a baseline exists, verify `pipeline_fingerprint` matches and load the baseline's `dspy_state.json` (gating runtime, dataset, or model regressions). If `pipeline_fingerprint` differs (e.g., a PR edited signature instructions or fields), fail with `ArtifactError` (exit `2`) instructing the user to re-compile and pass `--candidate <id>` or run with `--uncompiled` instead of silently overwriting the PR's new instructions with the old baseline prompt.
5. Enforce all configured budgets (`min_accuracy`, `max_accuracy_drop`, `max_p95_latency_ms`, `max_avg_cost_usd_per_1k`). Emit a `SKIPPED` notice for `max_accuracy_drop` when no baseline exists, and surface warnings on dataset/threshold/model mismatches.
6. Compute diffs and flips by `example_id`, render Rich summary and optional `--markdown-out` file.
7. Exit `0` if passed, `1` if any budget/regression failed, `2` on error.

### 4.4 `migrate` Flow
1. Resolve an existing baseline (via `--baseline`, `gate.yaml:baseline_id`, or `baseline_pointer_path`; exit `2` if none exists).
2. **Row 1 — `Old Model (baseline)`:** Read the baseline artifact's saved `metrics_summary` (no re-eval against the old provider required).
3. **Row 2 — `New Model (baseline prompt)`:** Load the baseline's `dspy_state.json` onto a fresh pipeline instance (checking `pipeline_fingerprint`) and evaluate it on the **new** target model (`--to`) to measure raw cross-model regression.
4. **Row 3 — `New Model (re-compiled)`:** Compile a fresh pipeline instance targeting the **new** model with `--optimizer` (default `bootstrap`) and evaluate on the exact same held-out `eval` split.
5. Save Row 3 immutably under a new `compile_id` (recording `target_model` in `ArtifactManifest.model` and the winning optimizer name in `ArtifactManifest.optimizer`). Never mutate `gate.yaml`.
6. When `--promote` is passed and `budgets.max_avg_cost_usd_per_1k` is set without target pricing, fail fast **before** Step 3 LLM calls with `ConfigError` (exit `2`) unless `--force-promote` is also passed (in which case the cost budget check is marked `SKIPPED`). Otherwise, evaluate configured budgets on Row 3 against Row 1: promote `baseline.json` only if all budgets pass (or if `--force-promote` is set). If `--promote` is blocked by failing budgets, exit `1` without updating `baseline.json`.
7. Render the 3-way comparison table (Rich + optional `--markdown-out`) with accuracy drop, recovery, and cost savings per 1k requests.

---

## 5. Key Design Decisions and Trade-Offs

### 5.1 JSON-Only DSPy State + `pipeline_fingerprint`
- **Decision:** Always persist compiled state via `module.save(path, save_program=False)` to `dspy_state.json`, paired with a deterministic `pipeline_fingerprint` (predictor names, input/output fields, signature instructions) in `manifest.json`.
- **Rationale:** Avoids pickle/cloudpickle arbitrary code execution risk and prevents DSPy's `module.load()` from silently overwriting edited signature instructions with old baseline prompts during `check`.
- **Trade-off:** Changing signature instructions or predictor structure requires either `check --uncompiled` or compiling a candidate artifact and running `check --candidate <id>`.

### 5.2 Shared `models.py` Module
- **Decision:** Centralize domain schemas (`DatasetRecord`, `DatasetSplits`, artifact/report models), `COMPILE_ID_PATTERN`, exit codes, and exceptions in `models.py` (keeping config models in `config.py` and optimizer context/results in `optimizers.py`).
- **Rationale:** Guarantees a strictly acyclic dependency graph (`config`, `utils`, `loader`, `artifacts`, `attribution`, `runner`, `optimizers`, `reporter` never import each other in cycles).

### 5.3 Strict Relative Path Resolution & Strict Configs
- **Decision:** Resolve relative paths in `gate.yaml` (`pipeline`, `dataset`, `train_dataset`, `eval_dataset`, `metrics`, `artifacts_dir`, `baseline_file`) strictly against `gate.yaml`'s parent directory. Enforce `extra="forbid"` and `allow_inf_nan=False` on all config models.
- **Rationale:** Guarantees deterministic paths regardless of CWD, and catches typos (like `budget:` instead of `budgets:`) or `.inf`/`.nan` thresholds immediately with exit code `2` instead of silently disabling CI gates.

### 5.4 Summary of Intentional Deviations from `docs/spec.md`
Where `HLD.md`/`LLD.md` differ from the initial draft in `docs/spec.md`, `HLD.md`/`LLD.md` are authoritative:

| Area | `docs/spec.md` | `HLD.md` / `LLD.md` | Why |
| --- | --- | --- | --- |
| `examples/incident_triage/gate.yaml` paths | Repo-root-relative (`examples/incident_triage/...`) | Folder-relative (`pipeline.py`, `dataset.jsonl`, `metrics.py`) | Deterministic regardless of CWD |
| `migrate` Step A label | `"New Model (uncompiled)"` | `"New Model (baseline prompt)"` | Matches the actual behavior (evaluating baseline `dspy_state.json` on the new model) |
| `compile_id` & optimizer casing | `2026-12-29_miprov2_gpt4omini_a1b2c3`, `"MIPROv2"` | `20261229_085000Z_miprov2_openai-gpt-4o-mini_a1b2c3`, `"miprov2"` | Sortable UTC timestamps, collision-free, consistent registry names |
| Added optimizer & CLI flags | `bootstrap\|miprov2\|gepa\|auto` | Adds `none`, `--candidate`, `--reuse-eval`, `--uncompiled`, `--baseline`, `migrate --promote` / `--force-promote` | Supports baseline pinning, offline artifact diffs, and safe instruction-edit gating |
| `examples/incident_triage/dataset.jsonl` | 20–40 examples | 40 examples (20 `train`, 20 `eval`) | Meaningful p95 latency and `max_accuracy_drop: 0.03` resolution |

### 5.5 Cache Disabled During Eval by Default
- **Decision:** Disable DSPy's answer cache (`cache=False`) during benchmarked evaluation runs by default, with tri-state `--use-cache / --no-use-cache` overriding `execution.use_cache`.
- **Rationale:** DSPy cache hits yield sub-millisecond latency and return `None` from `get_lm_usage()`, which silently defeats latency and cost gates.

### 5.6 Structured Dataset Format & Content-Hash Splitting
- **Decision:** Require JSONL rows with explicit `inputs` and `expected` dicts (plus optional `id` and `split`). When splitting an unsplit single file, bucket deterministically by SHA-256 of `seed:id` instead of shuffling by list index.
- **Rationale:** Eliminates input/label guessing, keeps IDs stable across insertions/deletions, prevents train/eval reshuffling leakage when new examples are added, and rejects duplicate IDs across all splits.

### 5.7 Non-Intrusive Trace Capture & Predictor Attribution
- **Decision:** Capture predictor calls via `dspy.context(trace=[])` and map predictor objects via `module.named_predictors()`. Record every traced predictor call's outputs in `stage_results` even when `stage_metrics` is empty.
- **Rationale:** Requires zero changes to user `forward()` methods, satisfies full intermediate-output logging, preserves runtime execution order for earliest-failure cascade attribution, and supports `dspy.ChainOfThought` inner `.predict` names via unambiguous parent-name fallback.

### 5.8 `accuracy` vs. `pass_rate` Terminology
- **`accuracy`** is the mean normalized per-example score (`0.0..1.0`), matching DSPy `Evaluate` conventions (supports partial credit).
- **`pass_rate`** is the fraction of examples scoring `>= metrics.pass_threshold` (strict binary pass used for `PASS -> FAIL` / `FAIL -> PASS` flip detection).

### 5.9 Strategy Registry & Budget-Aware `auto` Shootout
- **Decision:** Register optimizers behind `OptimizerAdapter` (`none`, `bootstrap`, `miprov2`, `gepa`). In `auto` mode, pick the winner strictly on `valset` (never `evalset`), filter against all configured budgets, and normalize cost/latency against fixed targets (configured budgets or reference constants) instead of candidate max.
- **Rationale:** Prevents eval-set overfitting, preserves independence of irrelevant alternatives, and avoids rewarding missing token telemetry.

---

## 6. Security and Reliability Boundaries
- **Path traversal & symlink safety:** `compile_id` must full-match `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z` and resolve strictly as a direct child of `artifacts_dir` (never `.`, `..`, trailing newlines, or symlink escape).
- **Atomic writes:** Artifact directories stage into `.tmp_<uuid>` and move into place without overwriting existing targets; `baseline.json` writes via sibling temp file + `os.replace`. Temp artifacts are cleaned up on `BaseException`.
- **No secret persistence:** API keys come from runtime environment variables (via DSPy/LiteLLM) and are never written to manifests, eval results, or reports.
- **Safe PR reporting:** All dynamic text in Markdown tables is escaped and truncated (capping total report size below GitHub's 65,536-character comment limit); Rich terminal output disables markup parsing on untrusted text.
- **Fork-safe CI workflow:** `.github/workflows/dspy-gate.yml` uses `pull_request` (never `pull_request_target`) and runs offline tests on all PRs while gating secret-bearing live checks to same-repo PRs.
- **Telemetry & pricing honesty:** Missing pricing or missing token usage is represented as `None` (never coerced to `0.0`). When `max_avg_cost_usd_per_1k` is set, missing pricing (at config load) or `usage_coverage < 1.0` (at eval time) fails with exit code `2`.

---

## 7. Extensibility Points
1. **New optimizers:** Implement `OptimizerAdapter` and register in `OPTIMIZER_REGISTRY` (`optimizers.py`).
2. **Custom LM providers / test stubs:** Inject an `lm` object or replace `lm_factory` (production uses `default_lm_factory` wrapping `dspy.LM`).
3. **Custom metrics & judges:** Any callable matching `(gold, pred, trace=None) -> bool | float | dspy.Prediction` works. Judge metrics that call an LLM manage their own LM configuration (judge token/latency overhead is not automatically separated from pipeline calls).
4. **Additional report formats:** `DiffReport` and `MigrationReport` are plain Pydantic models decoupled from Rich and Markdown rendering.

---

## 8. Implementation Milestones
1. **Milestone 1 — Core & MVP Check:** `pyproject.toml`, `__init__.py`, `models.py`, `config.py`, `utils.py`, `loader.py`, `artifacts.py`, `attribution.py`, `runner.py`, `examples/incident_triage/` (40 examples), `dspy-gate init` and `check`, offline unit tests with `FakeLM`.
2. **Milestone 2 — Optimizers & Migration:** `optimizers.py` (`none`, `bootstrap`, `miprov2`, `gepa`, `auto`), `dspy-gate compile --promote`, `dspy-gate migrate --to`, unit tests.
3. **Milestone 3 — Reporting & Cascade Attribution:** Complete `reporter.py` (Rich + escaped/truncated Markdown PR & migration reports), flip/cascade/security tests.
4. **Milestone 4 — GitHub Action & Docs:** Fork-safe `.github/workflows/dspy-gate.yml`, `README.md` with quickstart, Mermaid architecture diagram, and sample PR report output, end-to-end verification.
