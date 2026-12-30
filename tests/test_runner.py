import time
from pathlib import Path
from threading import Lock

import dspy
import pytest

from conftest import FakeLM, format_fields
from dspy_gate.config import BudgetsConfig, ModelConfig, load_config
from dspy_gate.loader import load_dataset_splits, load_metric, load_pipeline_factory
from dspy_gate.models import DatasetRecord, EvaluationError, MetricsSummary
from dspy_gate.runner import evaluate_budgets, evaluate_pipeline
from dspy_gate.utils import compute_dataset_hash


def _incident_example_responder(overrides: dict[str, tuple[str, str]] | None = None):
    overrides = overrides or {}
    example_dir = Path(__file__).resolve().parents[1] / "examples" / "incident_triage"
    cfg = load_config(example_dir / "gate.yaml")
    splits = load_dataset_splits(cfg)
    lookup = {
        rec.inputs["alert_text"]: (rec.expected["severity"], rec.expected["service"])
        for rec in (*splits.train, *splits.eval)
    }

    def respond(_request, text: str) -> str:
        # Match the current alert at the end of the prompt (after any system instructions).
        best_alert = max(
            (alert for alert in lookup if alert in text),
            key=lambda alert: text.rfind(alert),
        )
        sev, svc = overrides.get(best_alert, lookup[best_alert])
        if "affected service slug" in text.lower():
            return format_fields(service=svc)
        return format_fields(severity=sev)

    return respond


def test_evaluate_pipeline_end_to_end_partial_score_and_stage_attribution() -> None:
    example_dir = Path(__file__).resolve().parents[1] / "examples" / "incident_triage"
    cfg = load_config(example_dir / "gate.yaml")
    splits = load_dataset_splits(cfg)
    pipeline = load_pipeline_factory(cfg.pipeline, cfg.base_dir)()
    primary = load_metric(cfg.metrics.primary, cfg.base_dir)
    stage_metrics = {name: load_metric(spec, cfg.base_dir) for name, spec in cfg.metrics.signatures.items()}
    dataset_hash = compute_dataset_hash(splits)

    stage1_alert = splits.eval[0].inputs["alert_text"]
    stage2_alert = splits.eval[1].inputs["alert_text"]
    lm = FakeLM(
        _incident_example_responder(
            {
                stage1_alert: ("P4", "wrong-service"),
                stage2_alert: (splits.eval[1].expected["severity"], "wrong-service"),
            }
        ),
        model=cfg.model.name,
        input_tokens=400,
        output_tokens=100,
    )
    report, warnings = evaluate_pipeline(
        pipeline,
        splits.eval,
        primary,
        stage_metrics,
        cfg.model,
        dataset_hash=dataset_hash,
        pass_threshold=cfg.metrics.pass_threshold,
        lm=lm,
    )

    assert warnings == []
    assert report.summary.total_examples == 20
    assert report.summary.passed_examples == 18
    assert report.summary.pass_rate == pytest.approx(0.90)
    assert report.summary.accuracy == pytest.approx((18 + 0.5) / 20)
    assert report.summary.usage_coverage == pytest.approx(1.0)
    assert report.summary.est_cost_per_1k_usd == pytest.approx(2 * (400 * 0.15 + 100 * 0.60) / 1000.0)
    assert report.examples[0].first_failure_stage == "classify_severity"
    assert report.examples[1].first_failure_stage == "extract_service"
    assert [stage.stage for stage in report.examples[0].stage_results] == ["classify_severity", "extract_service"]


def test_evaluate_pipeline_error_exclusion_and_cost_budget_with_max_errors() -> None:
    class _SingleStep(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = dspy.Predict("text -> label")

        def forward(self, text: str) -> dspy.Prediction:
            return self.step(text=text)

    records = [
        DatasetRecord(id="ok1", inputs={"text": "good"}, expected={"label": "A"}),
        DatasetRecord(id="err1", inputs={"text": "boom"}, expected={"label": "A"}),
    ]
    model_cfg = ModelConfig(name="openai/gpt-4o-mini", input_cost_per_1m=0.15, output_cost_per_1m=0.60)

    def respond(_req, text: str) -> str | Exception:
        if "boom" in text:
            time.sleep(0.05)
            return RuntimeError("transient error")
        return format_fields(label="A")

    lm = FakeLM(respond, delay_s=0.0)
    report, _ = evaluate_pipeline(
        _SingleStep(),
        records,
        lambda g, p, t=None: 1.0 if g.label == p.label else 0.0,
        {},
        model_cfg,
        dataset_hash="ds",
        max_errors=1,
        lm=lm,
    )
    assert report.summary.error_examples == 1
    assert report.summary.accuracy == pytest.approx(0.5)
    assert report.summary.p95_latency_ms < 40.0
    err_row = report.examples[1]
    assert err_row.error and "transient error" in err_row.error
    assert err_row.score == 0.0 and not err_row.passed
    assert err_row.predicted == {} and err_row.first_failure_stage is None

    # Allowed errors should not break cost budget checks when successful examples report usage.
    cost_checks = evaluate_budgets(report.summary, BudgetsConfig(max_avg_cost_usd_per_1k=1.0))
    assert cost_checks[0].status == "PASS"

    with pytest.raises(EvaluationError, match="max_errors=0"):
        evaluate_pipeline(
            _SingleStep(),
            records,
            lambda g, p, t=None: 1.0,
            {},
            model_cfg,
            dataset_hash="ds",
            max_errors=0,
            lm=FakeLM(respond),
        )


def test_evaluate_pipeline_metric_bugs_not_swallowed_and_warnings() -> None:
    class _SingleStep(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = dspy.Predict("text -> label")

        def forward(self, text: str) -> dspy.Prediction:
            return self.step(text=text)

    records = [DatasetRecord(id="r1", inputs={"text": "hi"}, expected={"label": "A"})]
    model_cfg = ModelConfig(name="openai/gpt-4o-mini")
    cached_other = FakeLM(lambda _r, _t: format_fields(label="A"), model="other/model", cache=True)

    with pytest.raises(EvaluationError):
        evaluate_pipeline(
            _SingleStep(),
            records,
            lambda g, p, t=None: 95.0,
            {},
            model_cfg,
            dataset_hash="ds",
            max_errors=5,
            lm=cached_other,
        )

    with pytest.raises(TypeError):
        evaluate_pipeline(
            _SingleStep(),
            records,
            lambda g, p: 1.0,
            {},
            model_cfg,
            dataset_hash="ds",
            max_errors=5,
            lm=cached_other,
        )

    with pytest.raises(EvaluationError, match="empty"):
        evaluate_pipeline(_SingleStep(), [], lambda g, p, t=None: 1.0, {}, model_cfg, dataset_hash="ds", lm=cached_other)

    used_factory: list[bool] = []

    def factory(_cfg, _cache):
        used_factory.append(True)
        return FakeLM(lambda _r, _t: format_fields(label="A"), model="openai/gpt-4o-mini")

    _, warnings = evaluate_pipeline(
        _SingleStep(),
        records,
        lambda g, p, t=None: 1.0,
        {},
        model_cfg,
        dataset_hash="ds",
        use_cache=False,
        lm_factory=factory,
    )
    assert used_factory == [True]
    assert warnings == []

    _, mismatch_warnings = evaluate_pipeline(
        _SingleStep(),
        records,
        lambda g, p, t=None: 1.0,
        {},
        model_cfg,
        dataset_hash="ds",
        use_cache=False,
        lm=cached_other,
    )
    assert any("cache=True" in w for w in mismatch_warnings)
    assert any("differs from configured model" in w for w in mismatch_warnings)


def test_evaluate_pipeline_bounded_concurrency_preserves_result_order() -> None:
    class _SingleStep(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = dspy.Predict("text -> label")

        def forward(self, text: str) -> dspy.Prediction:
            return self.step(text=text)

    active = 0
    peak_active = 0
    lock = Lock()

    def respond(_request, text: str) -> str:
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(0.02)
            label = next((f"row-{i}" for i in range(6) if f"row-{i}" in text), "unknown")
            return format_fields(label=label)
        finally:
            with lock:
                active -= 1

    records = [
        DatasetRecord(id=f"row-{i}", inputs={"text": f"row-{i}"}, expected={"label": f"row-{i}"})
        for i in range(6)
    ]
    updates: list[tuple[int, int]] = []
    report, _ = evaluate_pipeline(
        _SingleStep(),
        records,
        lambda gold, pred, trace=None: 1.0 if gold.label == pred.label else 0.0,
        {},
        ModelConfig(name="openai/gpt-4o-mini"),
        dataset_hash="ds",
        max_concurrency=2,
        progress_callback=lambda completed, total: updates.append((completed, total)),
        lm=FakeLM(respond),
    )

    assert peak_active == 2
    assert [result.example_id for result in report.examples] == [record.id for record in records]
    assert updates == [(i, len(records)) for i in range(1, len(records) + 1)]


def test_parallel_evaluation_stops_submitting_after_error_limit() -> None:
    class _SingleStep(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = dspy.Predict("text -> label")

        def forward(self, text: str) -> dspy.Prediction:
            return self.step(text=text)

    records = [
        DatasetRecord(id=f"row-{i}", inputs={"text": f"row-{i}"}, expected={"label": f"row-{i}"})
        for i in range(5)
    ]

    def respond(_request, text: str) -> str | Exception:
        if "row-0" in text:
            return RuntimeError("first request failed")
        return format_fields(label="row-1")

    lm = FakeLM(respond)
    with pytest.raises(EvaluationError, match="max_errors=0"):
        evaluate_pipeline(
            _SingleStep(),
            records,
            lambda gold, pred, trace=None: 1.0,
            {},
            ModelConfig(name="openai/gpt-4o-mini"),
            dataset_hash="ds",
            max_concurrency=2,
            lm=lm,
        )

    assert len(lm.prompts) <= 2


def test_evaluate_budgets_all_branches_and_all_errors_latency() -> None:
    baseline = MetricsSummary(
        total_examples=10,
        passed_examples=8,
        error_examples=0,
        accuracy=0.86,
        pass_rate=0.8,
        p50_latency_ms=100.0,
        p95_latency_ms=200.0,
        usage_coverage=1.0,
        est_cost_per_1k_usd=0.20,
    )
    budgets = BudgetsConfig(
        min_accuracy=0.80,
        max_accuracy_drop=0.03,
        max_p95_latency_ms=250.0,
        max_avg_cost_usd_per_1k=0.20,
    )

    passing = evaluate_budgets(baseline.model_copy(update={"accuracy": 0.83}), budgets, baseline=baseline)
    assert all(check.status == "PASS" for check in passing)

    failing = {
        c.name: c
        for c in evaluate_budgets(
            baseline.model_copy(update={"accuracy": 0.70, "p95_latency_ms": 300.0, "est_cost_per_1k_usd": 0.30}),
            budgets,
            baseline=baseline,
        )
    }
    assert all(failing[name].status == "FAIL" for name in failing)

    improved = {
        c.name: c for c in evaluate_budgets(baseline.model_copy(update={"accuracy": 0.90}), budgets, baseline=baseline)
    }
    assert "improved" in improved["max_accuracy_drop"].message

    no_base = {c.name: c for c in evaluate_budgets(baseline, budgets, baseline=None)}
    assert no_base["max_accuracy_drop"].status == "SKIPPED"

    all_errored = baseline.model_copy(update={"error_examples": 10, "p95_latency_ms": 0.0, "usage_coverage": 0.0})
    all_err_checks = {
        c.name: c for c in evaluate_budgets(all_errored, BudgetsConfig(max_p95_latency_ms=100.0))
    }
    assert all_err_checks["max_p95_latency_ms"].status == "FAIL"

    with pytest.raises(EvaluationError, match="pricing"):
        evaluate_budgets(baseline.model_copy(update={"est_cost_per_1k_usd": None}), budgets, baseline=baseline)

    with pytest.raises(EvaluationError, match="100% token usage"):
        evaluate_budgets(baseline.model_copy(update={"usage_coverage": 0.9}), budgets, baseline=baseline)

    forced = {
        c.name: c
        for c in evaluate_budgets(
            baseline.model_copy(update={"usage_coverage": 0.9}),
            budgets,
            baseline=baseline,
            skip_cost_check=True,
        )
    }
    assert forced["max_avg_cost_usd_per_1k"].status == "SKIPPED"
