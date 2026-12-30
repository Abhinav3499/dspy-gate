# Artifact schema notes

Artifacts and baseline pointers carry `schema_version`. The current version is `1` (`SCHEMA_VERSION` in `src/dspy_gate/models.py`). Readers validate the version and reject unsupported values rather than guessing how to convert them. There is no automatic on-disk artifact migration command.

When a future release changes a persisted model:

1. Keep the existing artifact directory and baseline pointer as a backup.
2. Update the schema models and version together, and add compatibility tests for readers and writers.
3. If an old artifact cannot be read, use the project's current `gate.yaml`, pipeline, and dataset to compile a fresh artifact with the new release.
4. Run `check` against the fresh artifact, then promote it only after its evaluation and budgets are acceptable.

Do not manually change `schema_version` in an artifact. Changing the number does not transform its contents and may make an incompatible file appear valid.

The `migrate` CLI command evaluates a model migration; it does not convert artifact schemas.
