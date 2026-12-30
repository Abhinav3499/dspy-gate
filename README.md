# `dspy-gate`

CI/CD regression testing, spec-compliance gating, and automated model migration for **DSPy** pipelines (`>=3.5`).

Instead of treating prompts as static strings, `dspy-gate` versions compiled DSPy module state as immutable snapshots (`compile_id`). On every PR or model switch, it evaluates your pipeline against your labeled JSONL dataset, checks accuracy, p95 latency, and token-cost budgets, pinpoints the earliest failing stage in multi-step pipelines, and writes a Markdown diff report ready for PR comments.

## Exit Codes

| Code | Meaning |
| ---: | --- |
| `0` | Gate passed (all configured budgets satisfied) |
| `1` | Regression detected or budget violated |
| `2` | Config, schema, missing/incompatible artifact, or runtime error |

## Quickstart

### 1. Install

```bash
pip install dspy-gate
```

Or run without creating a virtualenv using [`uv`](https://docs.astral.sh/uv/):

```bash
uvx dspy-gate --help
```

Optional extra for the reflective `GEPA` optimizer:

```bash
pip install "dspy-gate[gepa]"
```

For local development and offline tests (zero API keys via [`FakeLM`](tests/conftest.py) on DSPy 3.5's `lm15.Engine`):

```bash
pip install -e ".[dev]"
pytest
```

### 2. Initialize a config

```bash
dspy-gate init --dir my_project
```

This creates a starter `gate.yaml` and `.dspy_gate/artifacts/`. Supply your own `pipeline.py`, `metrics.py`, and labeled `dataset.jsonl` (or try the bundled demo in [`examples/incident_triage/`](examples/incident_triage/)).

### 3. Compile and pin a baseline

Requires a provider API key in the environment (for example `OPENAI_API_KEY`) or a local endpoint configured via `model.api_base`:

```bash
dspy-gate compile \
  --config examples/incident_triage/gate.yaml \
  --optimizer bootstrap \
  --promote
```

Supported optimizers: `none`, `bootstrap`, `miprov2`, `gepa`, and `auto` (budget-aware shootout evaluated on `val`, or a disjoint train sub-split when no `val` rows exist — never on the held-out `eval` split).

Every compile writes an immutable snapshot under `.dspy_gate/artifacts/<compile_id>/`:
- `dspy_state.json` — JSON-only DSPy state (`save_program=False`)
- `manifest.json` — model, optimizer, git SHA, hashes, `pipeline_fingerprint`, and summary metrics
- `eval_results.json` — per-example scores, latency, tokens, and stage traces

### 4. Gate a PR (`check`)

```bash
dspy-gate check \
  --config examples/incident_triage/gate.yaml \
  --markdown-out report.md
```

Useful flags:
- `--baseline <compile_id>` — compare against a specific baseline instead of `baseline.json`
- `--candidate <compile_id> --reuse-eval` — diff two saved artifacts offline with zero LLM calls
- `--uncompiled` — evaluate modified pipeline code/instructions before re-compiling
- `--min-confidence 0.95` — gate regressions using paired bootstrap confidence (superseding raw `max_accuracy_drop`; also configurable via `budgets.min_confidence` and honored by `migrate --promote`)
- `--tag <name>` / `--sample <fraction>` / `--smoke` — evaluate a fast tag-filtered or deterministic subset (15% for `--smoke`) and align baseline comparison on matching IDs; enforce per-slice minimums with `budgets.tag_min_accuracy`
- `--json-out report.json` — write machine-readable JSON output (also supported on `diff` and `migrate`)

Shorthand to diff two saved artifacts offline with prompt/demo unified diffs:

```bash
dspy-gate diff <baseline_compile_id> <candidate_compile_id> \
  --config examples/incident_triage/gate.yaml \
  --markdown-out diff.md \
  --json-out diff.json
```

### 5. Migrate to a cheaper or local model (`migrate`)

```bash
dspy-gate migrate \
  --config examples/incident_triage/gate.yaml \
  --to openai/gpt-4o-mini \
  --optimizer auto \
  --to-input-cost 0.15 \
  --to-output-cost 0.60 \
  --promote
```

Compares three rows side by side:
1. `Old Model (baseline)`
2. `New Model (baseline prompt)` — measures raw cross-model regression
3. `New Model (re-compiled)` — measures accuracy recovered and cost savings per 1k requests

`--promote` updates `baseline.json` only if all budgets pass (use `--force-promote` to override).

## Sample Markdown PR Output (Excerpt)

```markdown
## `dspy-gate` Report — FAIL

- **Project:** `incident-triage`
- **Baseline:** `20261229_085000Z_bootstrap_openai-gpt-4o-mini_a1b2c3` (openai/gpt-4o-mini)
- **Candidate:** `workspace (baseline state)` (openai/gpt-4o-mini)

### Summary Metrics

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Accuracy (mean score) | 0.9500 | 0.8750 | -0.0750 |
| Pass Rate | 0.9000 | 0.8000 | -0.1000 |
| P50 Latency | 410.0 ms | 428.5 ms | +18.5 ms |
| P95 Latency | 820.0 ms | 860.0 ms | +40.0 ms |
| Cost / 1k Requests | $0.2400 | $0.2450 | +$0.0050 |
| Errors | 0 | 0 | +0 |

### Budget Checks

| Check | Status | Actual | Threshold | Detail |
| --- | --- | ---: | ---: | --- |
| `min_accuracy` | **PASS** | 0.8750 | 0.8000 | accuracy 0.8750 >= 0.8000 |
| `max_accuracy_drop` | **FAIL** | 0.0750 | 0.0300 | accuracy drop 0.0750 > 0.0300 |
| `max_p95_latency_ms` | **PASS** | 860.0000 | 2500.0000 | p95 latency 860.0ms <= 2500.0ms |
| `max_avg_cost_usd_per_1k` | **PASS** | 0.2450 | 0.5000 | cost $0.2450/1k <= $0.5000/1k |

### Cascade Attribution

| First Failing Stage | Failures |
| --- | ---: |
| `classify_severity` | 2 |
| `extract_service` | 2 |

### Flipped Test Cases

| ID | Change | Scores | First Failing Stage | Note |
| --- | --- | --- | --- | --- |
| `inc-021` | PASS -> FAIL | 1.0000 -> 0.0000 | `classify_severity` |  |
| `inc-026` | PASS -> FAIL | 1.0000 -> 0.5000 | `classify_severity` |  |
```

## Architecture

Operational guides: [Troubleshooting](docs/troubleshooting.md), [Performance tuning](docs/performance.md), and [Artifact schema notes](docs/schema-migrations.md).

Dependencies flow strictly downward with zero cycles (simplified DAG; direct imports to `config.py`, `models.py`, and `utils.py` omitted below `cli.py`):

```mermaid
flowchart TD
    CLI["cli.py"] --> REP["reporter.py"]
    CLI --> OPT["optimizers.py"]
    CLI --> ART["artifacts.py"]
    CLI --> RUN["runner.py"]
    CLI --> LOAD["loader.py"]
    CLI --> ATTR["attribution.py"]
    CLI --> UTIL["utils.py"]
    CLI --> CFG["config.py"]
    CLI --> MOD["models.py"]

    OPT --> RUN
    OPT --> ATTR
    OPT --> LOAD
    REP --> RUN
    RUN --> ATTR
    RUN --> LOAD
    RUN --> UTIL
    ART --> UTIL
    ATTR --> UTIL
    LOAD --> UTIL
    UTIL --> CFG
    CFG --> MOD
```

See [docs/HLD.md](docs/HLD.md) for a beginner-friendly overview and design decisions, [docs/LLD.md](docs/LLD.md) for exact schemas and contracts, and [docs/reviews/](docs/reviews/) for the Elephant-Goldfish review trail.

## GitHub Actions

Drop `dspy-gate` into any repository using the reusable composite action ([`action.yml`](action.yml)), passing whichever provider API key your `gate.yaml` uses via `env:`:

```yaml
permissions:
  contents: read
  pull-requests: write # omit if setting comment-pr: "false"

steps:
  - uses: actions/checkout@v4
  - uses: Abhinav3499/dspy-gate@main
    with:
      config: examples/incident_triage/gate.yaml
      smoke: "true" # optional fast 15% subset
    env:
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

In this repo, [`.github/workflows/dspy-gate.yml`](.github/workflows/dspy-gate.yml) uses `pull_request` (never `pull_request_target`) for fork safety and also runs on pushes to `main`:
- Runs offline `pytest` across Python `3.10`–`3.13` and verifies packaging (`python -m build` + `twine check`) on every PR and push.
- Runs live `dspy-gate check` and posts a sticky PR comment only on same-repo PRs when `OPENAI_API_KEY` is configured.
- To activate `max_accuracy_drop` regression gating in CI, commit a promoted `.dspy_gate/baseline.json` (and its artifact directory) or pass `--baseline <compile_id>`.

Releases published on GitHub trigger [`.github/workflows/publish.yml`](.github/workflows/publish.yml) to publish to PyPI via Trusted Publishing (OIDC).

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup and pull request guidelines.

Licensed under the [MIT License](LICENSE).
