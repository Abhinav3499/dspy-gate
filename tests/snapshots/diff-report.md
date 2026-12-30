## `dspy-gate` Report — FAIL

- **Project:** `demo`
- **Baseline:** `base-1` (model-a)
- **Candidate:** `candidate-1` (model-b)

### Warnings
- Baseline model 'model-a' differs from candidate model 'model-b'.

### Summary Metrics

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Accuracy (mean score) | 1.0000 | 0.0000 | -1.0000 |
| Pass Rate | 1.0000 | 0.0000 | -1.0000 |
| P50 Latency | 20.0 ms | 20.0 ms | +0.0 ms |
| P95 Latency | 40.0 ms | 40.0 ms | +0.0 ms |
| Cost / 1k Requests | $0.2000 | $0.2000 | +$0.0000 |
| Errors | 0 | 0 | +0 |

### Budget Checks

| Check | Status | Actual | Threshold | Detail |
| --- | --- | ---: | ---: | --- |
| `min_accuracy` | **FAIL** | 0.0000 | 0.5000 | accuracy 0.0000 &lt; 0.5000 |
| `max_accuracy_drop` | **FAIL** | 1.0000 | 0.1000 | accuracy drop 1.0000 &gt; 0.1000 |

### Statistical Significance

- **Paired examples:** 1 (`PASS -> FAIL`: 1, `FAIL -> PASS`: 0)
- **Mean score delta (95% bootstrap CI):** -1.0000 `[-1.0000, -1.0000]`
- **McNemar exact p-value (two-sided):** 1.0000

### Cascade Attribution

| First Failing Stage | Failures |
| --- | ---: |
| `classify` | 1 |

### Flipped Test Cases

| ID | Change | Scores | First Failing Stage | Note |
| --- | --- | --- | --- | --- |
| `ex-1` | PASS -> FAIL | 1.0000 -> 0.0000 | `classify` | wrong label |
