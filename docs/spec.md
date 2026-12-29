# `dspy-gate` — Subagent Build Specification

## 1. Project Overview
`dspy-gate` is a lightweight Python CLI tool and GitHub Action for **CI/CD LLM regression testing, spec-compliance gating, and automated model migration** powered by **DSPy**.

Instead of treating prompts as static strings, `dspy-gate` treats them as compiled, versioned artifacts. When a developer changes a DSPy pipeline, modifies a spec, or swaps the underlying LLM (e.g., migrating from a frontier model to a cheaper/local model), `dspy-gate`:
1. Evaluates the pipeline against a versioned eval dataset using deterministic + optional LLM-as-a-judge metrics.
2. Compares accuracy, latency (p95), and token cost against a pinned baseline artifact (`compile_id`).
3. Outputs a Markdown diff report (ideal for PR comments) showing exact test-case flips (`PASS -> FAIL` / `FAIL -> PASS`) and cascade attribution if a multi-step module fails.
4. Supports automated re-compilation across DSPy optimizers (`BootstrapFewShot`, `MIPROv2`, `GEPA`) to recover accuracy after a model swap.

---

## 2. Design Principles
- **Small, hackable, zero bloat:** Pure Python (`>=3.10`), `typer` (or `click`) for CLI, `pydantic` for schemas, `pyyaml` for config, `dspy` for pipelines/optimizers.
- **Deterministic first:** Default metrics should run without extra LLM calls where possible (JSON schema, regex, exact/fuzzy match) so CI stays fast and cheap.
- **Artifact immutability:** Never overwrite baseline artifacts silently. Every compile generates a unique `compile_id` and stores its full metadata alongside the DSPy serialized state.
- **Clear CI exit codes:**
  - `0` — Gate passed (within accuracy, latency, and cost budgets)
  - `1` — Regression detected / budget violated
  - `2` — Config, schema, or runtime error

---

## 3. Target Repository Structure

```text
dspy-gate/
├── pyproject.toml
├── README.md
├── .github/
│   └── workflows/
│       └── dspy-gate.yml          # Sample GitHub Action workflow
├── examples/
│   └── incident_triage/           # Minimal end-to-end demo project
│       ├── gate.yaml
│       ├── pipeline.py            # Multi-step DSPy module (2-3 signatures)
│       ├── metrics.py             # Deterministic + optional judge metrics
│       └── dataset.jsonl          # 20–40 labeled eval examples
├── src/
│   └── dspy_gate/
│       ├── __init__.py
│       ├── cli.py                 # Typer CLI entrypoints
│       ├── config.py              # Pydantic models for gate.yaml
│       ├── loader.py              # Dynamic loader for pipeline, metrics, dataset
│       ├── runner.py              # Evaluation runner (tracks tokens, latency, traces)
│       ├── optimizers.py          # Multi-optimizer wrapper (BootstrapFewShot, MIPROv2, GEPA)
│       ├── artifacts.py           # Versioning, hashing, save/load of compile_id snapshots
│       ├── attribution.py         # Per-signature eval & cascade failure attribution
│       ├── reporter.py            # Terminal + Markdown PR diff report generator
│       └── utils.py               # Cost estimation, hashing, caching helpers
└── tests/
    ├── test_config.py
    ├── test_artifacts.py
    ├── test_runner.py
    └── test_reporter.py
```

---

## 4. Configuration Schema (`gate.yaml`)

```yaml
project: incident-triage
pipeline: examples/incident_triage/pipeline.py:IncidentTriagePipeline
dataset: examples/incident_triage/dataset.jsonl

model:
  name: openai/gpt-4o-mini
  temperature: 0.0
  # Optional cost table (USD per 1M tokens) for budget calculation
  input_cost_per_1m: 0.15
  output_cost_per_1m: 0.60

metrics:
  primary: examples/incident_triage/metrics.py:overall_score
  # Optional per-signature contracts for cascade attribution
  signatures:
    classify_severity: examples/incident_triage/metrics.py:check_severity
    extract_service: examples/incident_triage/metrics.py:check_service

budgets:
  min_accuracy: 0.80
  max_accuracy_drop: 0.03        # Fail if new score drops > 3% below baseline
  max_p95_latency_ms: 2500
  max_avg_cost_usd_per_1k: 0.50

artifacts_dir: .dspy_gate/artifacts
baseline_id: null              # Optional pinned compile_id; defaults to latest promoted baseline
```

---

## 5. Artifact Format (`.dspy_gate/artifacts/<compile_id>/`)

Each run of `compile` or `migrate` writes an immutable directory:

```text
.dspy_gate/artifacts/<compile_id>/
├── dspy_state.json       # Output of module.save(...)
├── manifest.json         # Metadata: compile_id, model, optimizer, git_sha, timestamp, config_hash
└── eval_results.json     # Aggregate metrics + per-example pass/fail, latency, tokens, intermediate outputs
```

### `manifest.json` Example
```json
{
  "compile_id": "2026-12-29_miprov2_gpt4omini_a1b2c3",
  "created_at": "2026-12-29T08:50:00Z",
  "git_sha": "f4c9a12",
  "model": "openai/gpt-4o-mini",
  "optimizer": "MIPROv2",
  "metrics_summary": {
    "accuracy": 0.86,
    "p95_latency_ms": 1120,
    "avg_input_tokens": 410,
    "avg_output_tokens": 95,
    "est_cost_per_1k_usd": 0.1185
  }
}
```

---

## 6. CLI Interface (`src/dspy_gate/cli.py`)

Implement the following commands using `typer`:

1. `dspy-gate init`
   - Scaffolds a starter `gate.yaml` and `.dspy_gate/` directory.
2. `dspy-gate compile --config gate.yaml --optimizer [bootstrap|miprov2|gepa|auto] [--promote]`
   - Loads pipeline, dataset, and metrics.
   - Runs the selected DSPy optimizer (if `auto`, runs a lightweight shootout across enabled optimizers and picks the winner by weighted score of accuracy, cost, and latency).
   - Evaluates the compiled module on the held-out/eval split.
   - Saves a new `compile_id` artifact. If `--promote` is passed, updates `.dspy_gate/baseline.json` to point to this `compile_id`.
3. `dspy-gate check --config gate.yaml [--baseline <compile_id>] [--markdown-out report.md]`
   - Evaluates the current compiled baseline (or candidate state) against the dataset.
   - Compares metrics against the pinned baseline artifact.
   - Checks `budgets` (`min_accuracy`, `max_accuracy_drop`, `max_p95_latency_ms`, `max_avg_cost_usd_per_1k`).
   - Prints a summary table and optionally writes a Markdown PR diff report.
   - Exits `0` if all gates pass, `1` if any regression/budget fails.
4. `dspy-gate migrate --config gate.yaml --to <model_name> --optimizer [bootstrap|miprov2|gepa|auto]`
   - Step A: Evaluates the **existing** compiled prompt on the **new** model (measures raw regression).
   - Step B: Runs DSPy re-compilation targeting the **new** model.
   - Step C: Outputs a side-by-side comparison table: `Old Model (baseline)` vs. `New Model (uncompiled)` vs. `New Model (re-compiled)`, including accuracy recovered and cost savings per 1k requests.

---

## 7. Phased Implementation Plan (Instructions for Subagent)

Execute these milestones sequentially. After each milestone, run unit tests and ensure everything passes before moving on.

### Milestone 1: Core Skeleton & Eval Runner (MVP)
- Initialize `pyproject.toml` with dependencies: `dspy`, `typer`, `pydantic`, `pyyaml`, `rich`, `pytest`.
- Implement `config.py`, `loader.py`, `artifacts.py`, and `runner.py`.
- Create `examples/incident_triage/` with a small 2-step DSPy pipeline (`classify_severity` -> `extract_service`) and a synthetic `dataset.jsonl` (~20 examples).
- Implement `dspy-gate check` with a mock/stub LM test in `tests/` so CI tests don't require API keys.

### Milestone 2: Multi-Optimizer Compile & Artifact Promotion
- Implement `optimizers.py` supporting `BootstrapFewShot` (default/fast), `MIPROv2`, and `GEPA` (with graceful fallback/clear error if a given DSPy version lacks an optimizer).
- Wire up `dspy-gate compile` with `--promote`.
- Implement `dspy-gate migrate --to <model>`.

### Milestone 3: PR Diff Reporter & Cascade Attribution
- Implement `attribution.py` to inspect per-signature metric results on failing examples and flag the earliest failing stage in a multi-step pipeline.
- Implement `reporter.py` to generate:
  - Rich terminal tables
  - Clean Markdown PR reports listing budget checks, aggregate deltas, flipped test cases (`PASS -> FAIL` / `FAIL -> PASS`), and first-failure attribution.

### Milestone 4: GitHub Action & Polish
- Add `.github/workflows/dspy-gate.yml` demonstrating how to run `dspy-gate check --markdown-out report.md` on a PR and post the report as a PR comment.
- Write a crisp `README.md` with a quickstart, sample Markdown PR output, and an architecture diagram (ASCII or Mermaid).

---

## 8. Acceptance Criteria
- `pip install -e .` installs the `dspy-gate` CLI cleanly.
- `pytest` passes all unit tests **without requiring live LLM API keys** (mock LM responses).
- Running `dspy-gate check --markdown-out report.md` produces a valid Markdown diff table comparing two artifacts and returns exit code `1` when a regression is intentionally injected.
- Running `dspy-gate migrate` clearly reports accuracy before and after re-compilation alongside estimated cost savings.