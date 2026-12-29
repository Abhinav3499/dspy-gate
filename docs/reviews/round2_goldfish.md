# Goldfish Review — Round 2 Verification Summary

One fresh-context Goldfish verifier reviewed Rev 2 of `docs/HLD.md`, `docs/LLD.md`, and `docs/spec.md` (without reading `round1_goldfish.md`).

- **Blockers:** 0
- **Verdict:** NO-GO (4 crisp MAJOR issues + minor cleanups)

## Fixes Applied in Rev 3

| Finding | Fix Applied |
| --- | --- |
| `dspy.GEPA` missing required budget parameter (`auto`) | Specified `auto=ctx.config.optimizers.auto_level` and `student = ctx.pipeline_factory()`, plus exception handling for stage metrics inside `build_gepa_feedback_metric`. |
| Cost-budget `EvaluationError` broke `auto` fallback and `migrate --promote` | In `auto`, check `est_cost_per_1k_usd is None or usage_coverage < 1.0 - FLOAT_EPSILON` *before* calling `evaluate_budgets` so missing usage sets `meets_budgets=False` instead of skipping every candidate. In `migrate`, validate target pricing up front before Step 3 LLM calls (`ConfigError` if `--promote` without `--force-promote`; `--force-promote` marks cost check `SKIPPED`). |
| `auto` `train-subsplit` omitted `sub_ctx` replacement (data-leakage trap) | Extracted shared `split_train_val(trainset, seed)` helper (requiring `len(trainset) >= 3`), constructed `sub_ctx = replace(ctx, trainset=sub_train, valset=sub_val)` for every candidate in `auto` mode, and noted fresh `student = ctx.pipeline_factory()` in `bootstrap`/`miprov2`/`gepa`. |
| Two circular module imports (`config -> artifacts -> utils -> config` and `utils -> loader -> utils`) | Moved `COMPILE_ID_PATTERN` (with `\Z` / `fullmatch`), `DatasetRecord`, and `DatasetSplits` into `models.py`. Added `RUN --> LOAD` and removed stray `CONFIG_EDGE` node in `HLD.md`. |
| Minor fixes | Scoped GitHub Action `pull-requests: write` to `gate-check` and moved secret check out of job-level `if:` to step-level `if:`; added `MAX_MARKDOWN_CHARS = 60_000` and ordered `_md_cell` truncate-before-escape; broadened reserved `dspy.Example` key guard (`key.startswith("_") or hasattr(dspy.Example, key)`); defined deterministic boundary element for hash split; wrapped `factory()` exceptions in `LoadError`; handled `ArtifactStore(baseline_pointer_path=None)`, broken symlinks, and `parent.mkdir`; defined `base_name` in `evaluate_stages`, `predicted=to_jsonable(prediction)`, `stage_metrics={}` on error, unattributed count omission in `stage_failure_counts`, `--to-no-temperature`, `--reflection-model` scope (`gepa` + `miprov2`), `ArtifactManifest.reflection_model`, and HLD deviations table from `docs/spec.md`. |
