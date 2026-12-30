import math
from collections import Counter
from collections.abc import Callable
from typing import Any

import dspy

from dspy_gate.models import FLOAT_EPSILON, EvaluationError, StageResult
from dspy_gate.utils import canonical_json, sha256_text, to_jsonable


def _validate_unit_score(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"Metric score must be a number in [0.0, 1.0], got {type(value).__name__}")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise EvaluationError(f"Metric score must be finite and within [0.0, 1.0], got {score}")
    return score


def normalize_metric_output(raw: Any) -> tuple[float, str | None]:
    if isinstance(raw, bool):
        return (1.0 if raw else 0.0, None)
    if isinstance(raw, (int, float)):
        return (_validate_unit_score(raw), None)
    if hasattr(raw, "score"):
        score = _validate_unit_score(raw.score)
        raw_feedback = getattr(raw, "feedback", None)
        feedback = str(raw_feedback) if raw_feedback is not None else None
        return (score, feedback)
    raise EvaluationError(f"Unsupported metric return type: {type(raw).__name__}")


def _signature_key(predictor: Any) -> str | None:
    signature = getattr(predictor, "signature", None)
    if signature is None:
        return None
    payload = {
        "instructions": signature.instructions,
        "inputs": list(signature.input_fields.keys()),
        "outputs": list(signature.output_fields.keys()),
    }
    return sha256_text(canonical_json(payload))


def build_predictor_name_map(module: dspy.Module) -> dict[int, str]:
    return {id(predictor): name for name, predictor in module.named_predictors()}


def build_unique_signature_name_map(module: dspy.Module) -> dict[str, str]:
    counts: Counter[str] = Counter()
    pairs: list[tuple[str, str]] = []
    for name, predictor in module.named_predictors():
        sig_key = _signature_key(predictor)
        if sig_key is not None:
            counts[sig_key] += 1
            pairs.append((sig_key, name))
    return {sig_key: name for sig_key, name in pairs if counts[sig_key] == 1}


def resolve_stage_metric(
    predictor_name: str,
    stage_metrics: dict[str, Callable[..., Any]],
) -> tuple[str, Callable[..., Any]] | None:
    if predictor_name in stage_metrics:
        return predictor_name, stage_metrics[predictor_name]
    if predictor_name.endswith(".predict"):
        # ChainOfThought wraps its inner Predict under "<attr>.predict".
        parent_name = predictor_name.removesuffix(".predict")
        if parent_name in stage_metrics:
            return parent_name, stage_metrics[parent_name]
    return None


def warn_unmatched_stage_metrics(
    module: dspy.Module,
    stage_metrics: dict[str, Callable[..., Any]],
) -> list[str]:
    valid_names: set[str] = set()
    for name, _predictor in module.named_predictors():
        valid_names.add(name)
        if name.endswith(".predict"):
            valid_names.add(name.removesuffix(".predict"))
    return [key for key in stage_metrics if key not in valid_names]


def _extract_output_dict(outputs: Any) -> dict[str, Any]:
    if hasattr(outputs, "toDict"):
        raw = outputs.toDict()
    elif isinstance(outputs, dict):
        raw = outputs
    else:
        return {"value": to_jsonable(outputs)}
    converted = to_jsonable(raw)
    return converted if isinstance(converted, dict) else {"value": converted}


def _score_stage(
    metric_fn: Callable[..., Any],
    gold: dspy.Example,
    outputs: Any,
    pass_threshold: float,
) -> tuple[bool, float, str | None, str | None]:
    try:
        score, feedback = normalize_metric_output(metric_fn(gold, outputs))
        passed = score + FLOAT_EPSILON >= pass_threshold
        return passed, score, feedback, None
    except EvaluationError:
        raise
    except Exception as exc:
        return False, 0.0, None, str(exc)[:500]


def _resolve_predictor_name(
    predictor: Any,
    predictor_names: dict[int, str],
    unique_sig_names: dict[str, str] | None = None,
) -> str | None:
    direct = predictor_names.get(id(predictor))
    if direct is not None:
        return direct
    if unique_sig_names:
        sig_key = _signature_key(predictor)
        if sig_key is not None:
            return unique_sig_names.get(sig_key)
    return None


def evaluate_stages(
    gold: dspy.Example,
    trace: list[Any],
    predictor_names: dict[int, str],
    stage_metrics: dict[str, Callable[..., Any]],
    pass_threshold: float,
    *,
    unique_sig_names: dict[str, str] | None = None,
) -> list[StageResult]:
    results: list[StageResult] = []
    call_counts: Counter[str] = Counter()

    for entry in trace:
        if not isinstance(entry, tuple) or len(entry) != 3:
            continue
        predictor, _inputs, outputs = entry
        predictor_name = _resolve_predictor_name(predictor, predictor_names, unique_sig_names)
        if predictor_name is None:
            continue

        base_name = predictor_name.removesuffix(".predict")
        resolved = resolve_stage_metric(predictor_name, stage_metrics)
        stage_name = resolved[0] if resolved is not None else base_name
        call_counts[stage_name] += 1
        call_index = call_counts[stage_name]
        outputs_dict = _extract_output_dict(outputs)

        if resolved is None:
            results.append(StageResult(stage=stage_name, call_index=call_index, outputs=outputs_dict))
            continue

        passed, score, feedback, error = _score_stage(resolved[1], gold, outputs, pass_threshold)
        results.append(
            StageResult(
                stage=stage_name,
                call_index=call_index,
                passed=passed,
                score=score,
                feedback=feedback,
                outputs=outputs_dict,
                error=error,
            )
        )

    return results


def find_first_failure_stage(stage_results: list[StageResult]) -> str | None:
    for result in stage_results:
        if result.passed is False:
            return result.stage
    return None


def _call_primary_metric(
    primary_metric: Callable[..., Any],
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Any,
) -> tuple[float, str | None]:
    return normalize_metric_output(primary_metric(gold, pred, trace))


def build_gepa_feedback_metric(
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    predictor_names: dict[int, str],
    pass_threshold: float,
    *,
    unique_sig_names: dict[str, str] | None = None,
) -> Callable[..., dspy.Prediction]:
    def gepa_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        primary_score, primary_feedback = _call_primary_metric(primary_metric, gold, pred, trace)
        primary_note = f" | {primary_feedback}" if primary_feedback else ""

        if pred_name is not None and pred_trace and isinstance(pred_trace, (list, tuple)):
            resolved = resolve_stage_metric(pred_name, stage_metrics)
            if resolved is not None:
                last_entry = pred_trace[-1]
                if isinstance(last_entry, tuple) and len(last_entry) == 3:
                    passed, score, feedback, error = _score_stage(resolved[1], gold, last_entry[2], pass_threshold)
                    detail = f" error: {error}" if error else (f" {feedback}" if feedback else "")
                    message = f"Stage '{resolved[0]}' score={score:.2f} (passed={passed}).{detail}{primary_note}"
                    return dspy.Prediction(score=primary_score, feedback=message)

        if trace and stage_metrics:
            stage_results = evaluate_stages(
                gold,
                trace,
                predictor_names,
                stage_metrics,
                pass_threshold,
                unique_sig_names=unique_sig_names,
            )
            failing = [stage for stage in stage_results if stage.passed is False]
            selected = failing if failing else [stage for stage in stage_results if stage.score is not None]
            if selected:
                parts = []
                for stage in selected:
                    extra = f"error: {stage.error}" if stage.error else (stage.feedback or "")
                    suffix = f" ({extra})" if extra else ""
                    parts.append(f"{stage.stage}: score={stage.score:.2f}, passed={stage.passed}{suffix}")
                return dspy.Prediction(score=primary_score, feedback="; ".join(parts) + primary_note)

        feedback = primary_feedback if primary_feedback is not None else f"Program score={primary_score:.2f}."
        return dspy.Prediction(score=primary_score, feedback=feedback)

    return gepa_metric
