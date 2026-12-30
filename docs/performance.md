# Performance tuning

## Evaluation concurrency

Evaluation is sequential by default. To run multiple examples concurrently, set `execution.max_concurrency` to a positive integer in `gate.yaml`:

```yaml
execution:
  max_concurrency: 4
```

Parallel evaluation keeps results in dataset order and limits submitted work to the configured concurrency. Opt in only when the DSPy module, LM client, and metric callables are safe for concurrent calls. Consider provider rate limits and connection-pool limits when selecting a value.

When `execution.max_errors` is exceeded, work that has not started is canceled. Calls already running may complete before the command returns.

## Dataset size and caching

JSONL rows are parsed as they are read, avoiding an extra in-memory copy of raw lines. Normalized records are still retained because deterministic splitting, validation, optimization, and evaluation need repeat access to the dataset.

Dataset hashes and pipeline fingerprints are computed once per relevant CLI operation and reused for its report or artifact. They are intentionally not cached across operations because dataset records and pipeline modules can be mutable.

Use `execution.use_cache` or `--use-cache` only when model-response caching is acceptable for the task; cached responses can make latency and token-usage measurements unrepresentative. Interactive terminal runs show evaluation progress. `--quiet` suppresses routine output, and `--json-logs` disables progress output to keep log records machine-readable.
