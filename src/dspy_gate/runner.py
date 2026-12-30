import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import dspy

from dspy_gate.attribution import (
    build_predictor_name_map,
    evaluate_stages,
    find_first_failure_stage,
    normalize_metric_output,
)
from dspy_gate.config import BudgetsConfig, ModelConfig
from dspy_gate.loader import record_to_example
from dspy_gate.models import (
    FLOAT_EPSILON,
    BudgetCheckResult,
    DatasetRecord,
    EvalReport,
    EvaluationError,
    ExampleResult,
    MetricsSummary,
)
from dspy_gate.utils import (
    default_lm_factory,
    estimate_cost_per_1k,
    extract_token_usage,
    percentile,
    to_jsonable,
)

LmFactory = Callable[[ModelConfig, bool], Any]


def _serialize_prediction(prediction: Any) -> dict[str, Any]:
    converted = to_jsonable(prediction)
    if isinstance(converted, dict):
        return converted
    return {"value": converted}


def _check_usage_model_warning(prediction: Any, expected_model: str) -> str | None:
    getter = getattr(prediction, "get_lm_usage", None)
    if not callable(getter):
        return None
    usage_by_model = getter()
    if not isinstance(usage_by_model, dict) or not usage_by_model:
        return None
    keys = sorted(str(key) for key in usage_by_model)
    if len(keys) > 1:
        return f"Token usage reported across multiple models ({', '.join(keys)}); priced using '{expected_model}'."
    reported_bare = keys[0].rsplit("/", 1)[-1]
    expected_bare = expected_model.rsplit("/", 1)[-1]
    if reported_bare != expected_bare:
        return f"Token usage model '{keys[0]}' differs from configured model '{expected_model}'."
    return None


def summarize_examples(
    results: list[ExampleResult],
    *,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> MetricsSummary:
    total = len(results)
    passed_count = sum(1 for item in results if item.passed)
    error_count = sum(1 for item in results if item.error is not None)
    accuracy = sum(item.score for item in results) / total if total else 0.0
    pass_rate = passed_count / total if total else 0.0

    # Exclude errored calls so fast crashes cannot artificially lower p50/p95 latency.
    ok_latencies = [item.latency_ms for item in results if item.error is None]
    p50_ms = percentile(ok_latencies, 50.0)
    p95_ms = percentile(ok_latencies, 95.0)

    usage_pairs = [
        (item.input_tokens, item.output_tokens)
        for item in results
        if item.input_tokens is not None and item.output_tokens is not None
    ]
    usage_coverage = len(usage_pairs) / total if total else 0.0
    avg_input = sum(inp for inp, _ in usage_pairs) / len(usage_pairs) if usage_pairs else None
    avg_output = sum(out for _, out in usage_pairs) / len(usage_pairs) if usage_pairs else None
    est_cost = estimate_cost_per_1k(
        avg_input,
        avg_output,
        input_cost_per_1m,
        output_cost_per_1m,
    )

    return MetricsSummary(
        total_examples=total,
        passed_examples=passed_count,
        error_examples=error_count,
        accuracy=accuracy,
        pass_rate=pass_rate,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
        avg_input_tokens=avg_input,
        avg_output_tokens=avg_output,
        usage_coverage=usage_coverage,
        est_cost_per_1k_usd=est_cost,
    )


def _summarize_results(results: list[ExampleResult], model_cfg: ModelConfig) -> MetricsSummary:
    return summarize_examples(
        results,
        input_cost_per_1m=model_cfg.input_cost_per_1m,
        output_cost_per_1m=model_cfg.output_cost_per_1m,
    )


def _evaluate_record(
    module: dspy.Module,
    record: DatasetRecord,
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    model_cfg: ModelConfig,
    predictor_names: dict[int, str],
    pass_threshold: float,
    active_lm: Any,
) -> tuple[ExampleResult, str | None]:
    example = record_to_example(record)
    trace: list[Any] = []
    started = time.perf_counter()
    try:
        with dspy.context(lm=active_lm, track_usage=True, trace=trace):
            prediction = module(**example.inputs())
    except EvaluationError:
        raise
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        error_text = f"{type(exc).__name__}: {exc}"[:500]
        partial_stages = evaluate_stages(example, trace, predictor_names, {}, pass_threshold)
        return (
            ExampleResult(
                example_id=record.id or "",
                passed=False,
                score=0.0,
                latency_ms=latency_ms,
                error=error_text,
                inputs=record.inputs,
                expected=record.expected,
                predicted={},
                stage_results=partial_stages,
                first_failure_stage=None,
                tags=list(record.tags),
            ),
            None,
        )

    latency_ms = (time.perf_counter() - started) * 1000.0
    usage_warning = _check_usage_model_warning(prediction, model_cfg.name)
    input_tokens, output_tokens = extract_token_usage(prediction)
    score, feedback = normalize_metric_output(primary_metric(example, prediction, trace))
    stage_results = evaluate_stages(example, trace, predictor_names, stage_metrics, pass_threshold)
    passed = score + FLOAT_EPSILON >= pass_threshold
    first_failure = None if passed else find_first_failure_stage(stage_results)

    return (
        ExampleResult(
            example_id=record.id or "",
            passed=passed,
            score=score,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            feedback=feedback,
            inputs=record.inputs,
            expected=record.expected,
            predicted=_serialize_prediction(prediction),
            stage_results=stage_results,
            first_failure_stage=first_failure,
            tags=list(record.tags),
        ),
        usage_warning,
    )


def _ordered_evaluations(
    module: dspy.Module,
    records: list[DatasetRecord],
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    model_cfg: ModelConfig,
    predictor_names: dict[int, str],
    pass_threshold: float,
    active_lm: Any,
    max_concurrency: int,
):
    def evaluate(record: DatasetRecord) -> tuple[ExampleResult, str | None]:
        return _evaluate_record(
            module,
            record,
            primary_metric,
            stage_metrics,
            model_cfg,
            predictor_names,
            pass_threshold,
            active_lm,
        )

    if max_concurrency == 1:
        for record in records:
            yield evaluate(record)
        return

    record_iter = iter(records)
    pending: deque[tuple[DatasetRecord, Future[tuple[ExampleResult, str | None]]]] = deque()
    with ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="dspy-gate-eval") as executor:
        try:
            for _ in range(max_concurrency):
                initial_record = next(record_iter, None)
                if initial_record is None:
                    break
                pending.append((initial_record, executor.submit(evaluate, initial_record)))

            while pending:
                record, future = pending.popleft()
                yield future.result()
                next_record = next(record_iter, None)
                if next_record is not None:
                    pending.append((next_record, executor.submit(evaluate, next_record)))
        finally:
            for _, future in pending:
                future.cancel()


def evaluate_pipeline(
    module: dspy.Module,
    records: list[DatasetRecord],
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    model_cfg: ModelConfig,
    *,
    dataset_hash: str,
    pass_threshold: float = 1.0,
    use_cache: bool = False,
    max_errors: int = 0,
    max_concurrency: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
    lm_factory: LmFactory = default_lm_factory,
    lm: Any | None = None,
) -> tuple[EvalReport, list[str]]:
    if not records:
        raise EvaluationError("Evaluation dataset is empty.")
    if not 0.0 <= pass_threshold <= 1.0:
        raise EvaluationError(f"pass_threshold must be between 0.0 and 1.0, got {pass_threshold}")
    if max_concurrency < 1:
        raise EvaluationError(f"max_concurrency must be at least 1, got {max_concurrency}")

    warnings: list[str] = []
    active_lm = lm if lm is not None else lm_factory(model_cfg, use_cache)
    if not use_cache and getattr(active_lm, "cache", False) is True:
        warnings.append("Active LM has cache=True while use_cache=False; latency/usage may reflect cache hits.")

    predictor_names = build_predictor_name_map(module)
    results: list[ExampleResult] = []
    error_count = 0
    seen_usage_warning = False

    evaluations = _ordered_evaluations(
        module,
        records,
        primary_metric,
        stage_metrics,
        model_cfg,
        predictor_names,
        pass_threshold,
        active_lm,
        max_concurrency,
    )
    try:
        for completed, (_record, (result, usage_warning)) in enumerate(
            zip(records, evaluations, strict=True),
            start=1,
        ):
            results.append(result)
            if result.error is not None:
                error_count += 1
                if error_count > max_errors:
                    raise EvaluationError(
                        f"Evaluation failed on {error_count} example(s) (max_errors={max_errors}); "
                        f"last error on '{result.example_id}': {result.error[:300]}"
                    )
            elif not seen_usage_warning and usage_warning is not None:
                warnings.append(usage_warning)
                seen_usage_warning = True

            if progress_callback is not None:
                progress_callback(completed, len(records))
    finally:
        evaluations.close()

    report = EvalReport(
        model=model_cfg.name,
        pass_threshold=pass_threshold,
        dataset_hash=dataset_hash,
        summary=_summarize_results(results, model_cfg),
        examples=results,
    )
    return report, warnings


def _has_full_ok_usage_coverage(summary: MetricsSummary) -> bool:
    ok_count = summary.total_examples - summary.error_examples
    if ok_count <= 0:
        return False
    covered_count = summary.usage_coverage * summary.total_examples
    return covered_count + FLOAT_EPSILON >= ok_count


def evaluate_budgets(
    candidate: MetricsSummary,
    budgets: BudgetsConfig,
    baseline: MetricsSummary | None = None,
    *,
    skip_cost_check: bool = False,
) -> list[BudgetCheckResult]:
    checks: list[BudgetCheckResult] = []

    if budgets.min_accuracy is not None:
        passed = candidate.accuracy + FLOAT_EPSILON >= budgets.min_accuracy
        checks.append(
            BudgetCheckResult(
                name="min_accuracy",
                status="PASS" if passed else "FAIL",
                actual=candidate.accuracy,
                threshold=budgets.min_accuracy,
                message=(
                    f"accuracy {candidate.accuracy:.4f} >= {budgets.min_accuracy:.4f}"
                    if passed
                    else f"accuracy {candidate.accuracy:.4f} < {budgets.min_accuracy:.4f}"
                ),
            )
        )

    if budgets.max_accuracy_drop is not None:
        if baseline is None:
            checks.append(
                BudgetCheckResult(
                    name="max_accuracy_drop",
                    status="SKIPPED",
                    actual=None,
                    threshold=budgets.max_accuracy_drop,
                    message="No baseline configured.",
                )
            )
        else:
            drop = baseline.accuracy - candidate.accuracy
            passed = drop <= budgets.max_accuracy_drop + FLOAT_EPSILON
            if drop < -FLOAT_EPSILON:
                message = f"accuracy improved by {-drop:.4f} (max drop {budgets.max_accuracy_drop:.4f})"
            elif passed:
                message = f"accuracy drop {max(0.0, drop):.4f} <= {budgets.max_accuracy_drop:.4f}"
            else:
                message = f"accuracy drop {drop:.4f} > {budgets.max_accuracy_drop:.4f}"
            checks.append(
                BudgetCheckResult(
                    name="max_accuracy_drop",
                    status="PASS" if passed else "FAIL",
                    actual=drop,
                    threshold=budgets.max_accuracy_drop,
                    message=message,
                )
            )

    if budgets.max_p95_latency_ms is not None:
        if candidate.total_examples > 0 and candidate.error_examples == candidate.total_examples:
            checks.append(
                BudgetCheckResult(
                    name="max_p95_latency_ms",
                    status="FAIL",
                    actual=None,
                    threshold=budgets.max_p95_latency_ms,
                    message="No successful examples available to measure p95 latency.",
                )
            )
        else:
            passed = candidate.p95_latency_ms <= budgets.max_p95_latency_ms + FLOAT_EPSILON
            checks.append(
                BudgetCheckResult(
                    name="max_p95_latency_ms",
                    status="PASS" if passed else "FAIL",
                    actual=candidate.p95_latency_ms,
                    threshold=budgets.max_p95_latency_ms,
                    message=(
                        f"p95 latency {candidate.p95_latency_ms:.1f}ms <= {budgets.max_p95_latency_ms:.1f}ms"
                        if passed
                        else f"p95 latency {candidate.p95_latency_ms:.1f}ms > {budgets.max_p95_latency_ms:.1f}ms"
                    ),
                )
            )

    if budgets.max_avg_cost_usd_per_1k is not None:
        if skip_cost_check:
            checks.append(
                BudgetCheckResult(
                    name="max_avg_cost_usd_per_1k",
                    status="SKIPPED",
                    actual=None,
                    threshold=budgets.max_avg_cost_usd_per_1k,
                    message="Skipped by caller override.",
                )
            )
        elif candidate.est_cost_per_1k_usd is None:
            raise EvaluationError("Cost budget requires model pricing and reported token usage.")
        elif not _has_full_ok_usage_coverage(candidate):
            raise EvaluationError("Cost budget requires 100% token usage coverage across successful examples.")
        else:
            cost = candidate.est_cost_per_1k_usd
            passed = cost <= budgets.max_avg_cost_usd_per_1k + FLOAT_EPSILON
            checks.append(
                BudgetCheckResult(
                    name="max_avg_cost_usd_per_1k",
                    status="PASS" if passed else "FAIL",
                    actual=cost,
                    threshold=budgets.max_avg_cost_usd_per_1k,
                    message=(
                        f"cost ${cost:.4f}/1k <= ${budgets.max_avg_cost_usd_per_1k:.4f}/1k"
                        if passed
                        else f"cost ${cost:.4f}/1k > ${budgets.max_avg_cost_usd_per_1k:.4f}/1k"
                    ),
                )
            )

    return checks
