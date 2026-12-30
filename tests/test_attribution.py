import dspy
import pytest

from dspy_gate.attribution import (
    build_gepa_feedback_metric,
    build_predictor_name_map,
    evaluate_stages,
    find_first_failure_stage,
    normalize_metric_output,
    warn_unmatched_stage_metrics,
)
from dspy_gate.models import EvaluationError


class _TwoStep(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classify_severity = dspy.ChainOfThought("alert_text -> severity")
        self.extract_service = dspy.Predict("alert_text, severity -> service")


def test_normalize_metric_output_validates_types_and_range() -> None:
    assert normalize_metric_output(True) == (1.0, None)
    assert normalize_metric_output(False) == (0.0, None)
    assert normalize_metric_output(0.5) == (0.5, None)
    assert normalize_metric_output(dspy.Prediction(score=0.8, feedback="close")) == (0.8, "close")

    for bad in [1.5, -0.1, float("nan"), "1.0", dspy.Prediction(score=True), dspy.Prediction(score=None)]:
        with pytest.raises(EvaluationError):
            normalize_metric_output(bad)


def test_evaluate_stages_handles_chain_of_thought_loops_and_empty_metrics() -> None:
    module = _TwoStep()
    names = build_predictor_name_map(module)
    gold = dspy.Example(alert_text="502 spike", severity="P1", service="checkout-api").with_inputs("alert_text")

    sev_pred = module.classify_severity.predict
    svc_pred = module.extract_service
    trace = [
        (sev_pred, {}, dspy.Prediction(severity="P3")),
        (sev_pred, {}, dspy.Prediction(severity="P2")),
        (svc_pred, {}, dspy.Prediction(service="billing-api")),
    ]
    stage_metrics = {
        "classify_severity": lambda g, p: g.severity == p.severity,
        "extract_service": lambda g, p: g.service == p.service,
    }

    assert warn_unmatched_stage_metrics(module, {**stage_metrics, "missing_step": lambda g, p: 1.0}) == [
        "missing_step"
    ]

    results = evaluate_stages(gold, trace, names, stage_metrics, pass_threshold=1.0)
    assert [(r.stage, r.call_index, r.passed) for r in results] == [
        ("classify_severity", 1, False),
        ("classify_severity", 2, False),
        ("extract_service", 1, False),
    ]
    assert find_first_failure_stage(results) == "classify_severity"

    outputs_only = evaluate_stages(gold, trace, names, {}, pass_threshold=1.0)
    assert all(r.passed is None and r.score is None for r in outputs_only)
    assert outputs_only[0].outputs == {"severity": "P3"}
    assert find_first_failure_stage(outputs_only) is None


def test_build_gepa_feedback_metric_unwraps_pred_trace_and_keeps_primary_score() -> None:
    module = _TwoStep()
    names = build_predictor_name_map(module)
    gold = dspy.Example(alert_text="502 spike", severity="P1", service="checkout-api").with_inputs("alert_text")
    pred = dspy.Prediction(severity="P3", service="checkout-api")

    stage_metrics = {
        "classify_severity": lambda g, p: dspy.Prediction(
            score=1.0 if g.severity == p.severity else 0.0,
            feedback="severity mismatch",
        ),
        "extract_service": lambda g, p: 1.0 if g.service == p.service else 0.0,
    }
    def primary(g, p, trace=None):
        return 0.5
    gepa_fn = build_gepa_feedback_metric(primary, stage_metrics, names, pass_threshold=1.0)

    pred_trace = [(module.classify_severity.predict, {}, dspy.Prediction(severity="P3"))]
    res = gepa_fn(gold, pred, pred_name="classify_severity.predict", pred_trace=pred_trace)
    assert res.score == 0.5
    assert "classify_severity" in res.feedback
    assert "severity mismatch" in res.feedback


def test_gepa_feedback_handles_deepcopied_module_via_unique_signature_map() -> None:
    from dspy_gate.attribution import build_unique_signature_name_map

    original = _TwoStep()
    copied = original.deepcopy()
    gold = dspy.Example(alert_text="502 spike", severity="P1", service="checkout-api").with_inputs("alert_text")
    pred = dspy.Prediction(severity="P3", service="checkout-api")
    trace = [
        (copied.classify_severity.predict, {}, dspy.Prediction(severity="P3")),
        (copied.extract_service, {}, dspy.Prediction(service="checkout-api")),
    ]
    stage_metrics = {
        "classify_severity": lambda g, p: 1.0 if g.severity == p.severity else 0.0,
        "extract_service": lambda g, p: 1.0 if g.service == p.service else 0.0,
    }
    def primary(g, p, t=None):
        return dspy.Prediction(score=0.5, feedback="half right")

    gepa_fn = build_gepa_feedback_metric(
        primary,
        stage_metrics,
        build_predictor_name_map(original),
        pass_threshold=1.0,
        unique_sig_names=build_unique_signature_name_map(original),
    )
    res = gepa_fn(gold, pred, trace=trace)
    assert res.score == 0.5
    assert "classify_severity: score=0.00, passed=False" in res.feedback
    assert "half right" in res.feedback
