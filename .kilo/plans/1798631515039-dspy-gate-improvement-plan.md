# dspy-gate End-to-End Improvement Plan

## Goal
Improve reliability, maintainability, security, performance, and developer experience of `dspy-gate` without changing core CLI behavior or breaking artifact compatibility.

## Phase 1: Developer Tooling and Quality Gates
1. Add `ruff`, `mypy`, and `pytest-cov` to `[project.optional-dependencies].dev`.
2. Add `[tool.ruff]` and `[tool.mypy]` config in `pyproject.toml`.
3. Add pre-commit config (ruff check/format, mypy on src, pytest smoke).
4. Add CI steps: ruff, mypy, pytest with coverage upload.

## Phase 2: Artifact and Concurrency Safety
1. Add file locking around artifact save/promote using a lock file.
2. Add atomic baseline pointer updates (already mostly) and fsync option.
3. Add `dspy-gate artifacts gc --keep N` command.
4. Add schema migration hooks for future `SCHEMA_VERSION` bumps.

## Phase 3: Security Hardening
1. Validate all output paths stay within base dir.
2. Ensure dynamic module import path is resolved and contained.
3. Add checks for symlink escapes on output files.
4. Document trust model and fork behavior.

## Phase 4: Performance
1. Stream JSONL dataset loading.
2. Add bounded concurrency for evaluation.
3. Add optional progress bar.
4. Cache dataset hash and pipeline fingerprint.

## Phase 5: Observability and UX
1. Add `--quiet`, `--no-color`, and optional JSON logs.
2. Standardize warnings.
3. Improve narrow terminal table rendering.

## Phase 6: Tests
1. Integration tests for compile/check/migrate.
2. Property tests for hashing and splitting.
3. CLI error-path tests.
4. Snapshot tests for reports.

## Phase 7: Documentation
1. Troubleshooting guide.
2. Performance tuning.
3. Schema migration notes.

## Validation
- Run `pytest -q`.
- Run ruff and mypy on changed files.
- Manual smoke compile/check/migrate on example.

## Risks
- Type-checking DSPy may require ignores.
- Concurrency changes must preserve determinism.
- Streaming changes must keep error reporting line numbers.

## Open Questions
- Minimum supported Python version?
- Default concurrency level?
- Artifact retention default?