# dspy-gate Full Improvement Plan

## Phases and Tasks

### Phase 1: Developer Tooling (Done)
- Add ruff, mypy, pytest-cov, pre-commit to dev deps.
- Add tool config in pyproject.
- Add .pre-commit-config.yaml.

### Phase 2: Artifact Concurrency (Done)
- Add file locking around baseline promotion.
- Lock next to baseline pointer.

### Phase 3: Security Hardening (Todo)
- Validate output paths stay within base dir.
- Restrict dynamic imports to configured files.
- Add symlink escape checks for output files.

### Phase 4: Performance (Todo)
- Stream JSONL loading.
- Add bounded concurrency for evaluation.
- Add progress reporting.
- Cache dataset hash and fingerprint.

### Phase 5: Observability/UX (Todo)
- Add --quiet/--no-color.
- Optional JSON logs.
- Improve narrow terminal tables.

### Phase 6: Testing (Todo)
- Integration tests for compile/check/migrate.
- Property tests for hashing/splitting.
- CLI error-path tests.
- Snapshot tests for reports.

### Phase 7: Documentation (Todo)
- Troubleshooting guide.
- Performance tuning docs.
- Schema migration notes.

## Validation
- Run full pytest.
- Run ruff/mypy.
- Manual smoke compile/check/migrate.

## Open Questions
- Minimum Python version.
- Default concurrency.
- Artifact retention default.