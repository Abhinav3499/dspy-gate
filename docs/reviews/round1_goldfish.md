# Goldfish Review — Round 1 Summary & Resolution

Three independent, zero-context Goldfish subagents reviewed `docs/HLD.md` and `docs/LLD.md` (with `docs/spec.md` withheld from the Comprehension and Readiness reviewers).

- **Comprehension Reviewer:** Flagged 5 BLOCKER, 12 MAJOR, 13 MINOR
- **Antagonistic Technical Critic:** Flagged 4 BLOCKER, 14 MAJOR, 12 MINOR
- **Implementation Readiness Reviewer:** Verdict **NO-GO** (9 BLOCKER, 10 MAJOR, minor polish items)

## Key Resolutions Applied in Rev 2 of `HLD.md` and `LLD.md`

| Issue | Resolution |
| --- | --- |
| `module.load()` silently overwrites modified pipeline instructions during `check` | Added `pipeline_fingerprint` (predictor names, input/output fields, instructions) stored in `manifest.json` and verified in `load_module_state`; signature/instruction edits raise `ArtifactError` directing users to `--uncompiled` or `--candidate <id>`. |
| `auto` shootout leaked `evalset`, coerced `None` cost to `0.0`, ignored latency/cost budgets, used IIA-violating max-normalization | Selection runs on `valset` (explicit or deterministic subset of `trainset`), never `evalset`. Candidates are filtered against **all** configured budgets first, normalized against budgets (or fixed reference units), and `None` cost omits the cost term cleanly instead of coercing to `0.0`. Final `evalset` evaluation runs exactly once. |
| `BootstrapFewShot` / `MIPROv2` broke on `dspy.Prediction` or partial-credit metrics | Wrapped `primary_metric` to return scalar `float` via `normalize_metric_output` and passed `metric_threshold=config.metrics.pass_threshold` to `BootstrapFewShot`. Wrapped all optimizer `.compile()` calls in `dspy.context(lm=ctx.lm)` and passed `requires_permission_to_run=False` to `MIPROv2`. |
| Uncaught non-`DspyGateError` exceptions exited `1`, colliding with `EXIT_GATE_FAILED` | Added fallback `except Exception` in `cli.py` returning `EXIT_ERROR` (`2`), with `--verbose` for full tracebacks. |
| `migrate` Step A mislabeled `uncompiled-on-new` / `uncompiled_summary` | Renamed to `baseline-prompt-on-new` / `baseline_on_new_summary` (`"New Model (baseline prompt)"`) everywhere. Added exact formulas, zero/epsilon guards, `--baseline`, `--optimizer bootstrap` default, explicit target pricing rules, and budget-gated `--promote` (overridable via `--force-promote`). |
| Unresolved inline draft notes in `LLD.md` | Removed all four: mixed split labels raise `LoadError`; `loader.py` inserts script parent once and uses content-hash module names; `load_pipeline_factory` validates eagerly; loop predictor calls record every invocation with base `stage` + 1-based `call_index`. |
| Broken cross-module contracts | Added `added_example_ids`, `removed_example_ids`, `warnings`, `baseline_model`, `candidate_model` to `DiffReport`; added `predictor_names` to `build_gepa_feedback_metric` (with `pred_trace` unwrapping and `.removesuffix(".predict")` fallback); added `use_cache` to `OptimizeContext`, `skipped_optimizers` + `selection_split` + `CandidateScore` to `OptimizeResult`, and explicit `run_optimizer` / `load_jsonl` / `load_dataset_splits` signatures. |
| Missing helper specs & JSON serialization rules | Specified `canonical_json`, `to_jsonable`, `sha256_prefix`, `utc_now_iso`, strict RFC 8259 JSON (`allow_nan=False`), and provenance hash formulas (`config_hash`, `dataset_hash`, `pipeline_hash`). |
| Data leakage & config silent-ignore hazards | Switched unsplit dataset splitting to stable content-hash buckets, removed `line_number` from auto IDs, rejected duplicate IDs across all splits and reserved `dspy.Example` keys, set `extra="forbid", allow_inf_nan=False` on config and dataset models, and added `api_base`, `timeout_s`, `num_retries`, and nullable `temperature` to `ModelConfig`. |
| Partial `usage_coverage` & runner edge cases | Guarded `pass_rate` for `n == 0`, required `usage_coverage == 1.0` for `max_avg_cost_usd_per_1k`, preserved intermediate trace outputs even when `stage_metrics` is empty (nullable `passed`/`score`), stopped swallowing `EvaluationError` in per-example `except`, excluded errored calls from latency percentiles, and warned on multi-model usage or cached pre-built LMs. |
| Artifact & PR comment security | Tightened `COMPILE_ID_PATTERN` (rejecting `.`/`..`/symlinks), added `schema_version` and `compile_id` checks on load, verified all 3 files before `promote_baseline`, escaped/truncated Markdown & Rich output, and specified fork-safe `pull_request` GitHub Action (never `pull_request_target`). |
| `FakeLM` DSPy 3.x usage tracking & dataset size | Specified `FakeLM` subclassing `dspy.BaseLM` (recording into `dspy.settings.usage_tracker`), added `test_utils.py`, and expanded `examples/incident_triage/dataset.jsonl` to 40 examples (20 `train`, 20 `eval`). |
