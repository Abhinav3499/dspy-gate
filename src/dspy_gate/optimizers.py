from collections.abc import Callable
from dataclasses import dataclass, field, replace
import importlib.util
from typing import Any, Protocol

import dspy

from dspy_gate.attribution import (
    build_gepa_feedback_metric,
    build_predictor_name_map,
    build_unique_signature_name_map,
    normalize_metric_output,
)
from dspy_gate.config import GateConfig, ModelConfig
from dspy_gate.loader import record_to_example, split_train_val
from dspy_gate.models import (
    ConfigError,
    DatasetRecord,
    DatasetSplits,
    EvaluationError,
    FLOAT_EPSILON,
    MetricsSummary,
    OptimizerUnavailableError,
)
from dspy_gate.runner import evaluate_budgets, evaluate_pipeline
from dspy_gate.utils import compute_dataset_hash


@dataclass(frozen=True)
class CandidateScore:
    optimizer: str
    utility: float
    meets_budgets: bool
    summary: MetricsSummary


@dataclass(frozen=True)
class _CompiledCandidate:
    name: str
    module: dspy.Module
    summary: MetricsSummary
    meets_budgets: bool


@dataclass(frozen=True)
class OptimizeContext:
    pipeline_factory: Callable[[], dspy.Module]
    trainset: list[DatasetRecord]
    valset: list[DatasetRecord]
    primary_metric: Callable[..., Any]
    stage_metrics: dict[str, Callable[..., Any]]
    config: GateConfig
    model_cfg: ModelConfig
    lm: Any
    reflection_lm: Any | None = None
    use_cache: bool = False


@dataclass(frozen=True)
class OptimizeResult:
    optimizer_name: str
    requested_optimizer: str
    module: dspy.Module
    selection_split: str | None
    candidates_tried: list[CandidateScore]
    skipped_optimizers: dict[str, str]
    warnings: list[str] = field(default_factory=list)


class OptimizerAdapter(Protocol):
    name: str

    def is_available(self) -> tuple[bool, str | None]: ...

    def compile(self, ctx: OptimizeContext) -> dspy.Module: ...


def _scalar_metric(primary_metric: Callable[..., Any]) -> Callable[..., float]:
    def metric_fn(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None) -> float:
        score, _ = normalize_metric_output(primary_metric(gold, pred, trace))
        return score

    return metric_fn


def _to_examples(records: list[DatasetRecord]) -> list[dspy.Example]:
    return [record_to_example(record) for record in records]


def _resolve_train_val(ctx: OptimizeContext) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    if ctx.valset:
        return ctx.trainset, ctx.valset
    return split_train_val(ctx.trainset, ctx.config.split.seed)


class NoneOptimizer:
    name = "none"

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def compile(self, ctx: OptimizeContext) -> dspy.Module:
        return ctx.pipeline_factory()


class BootstrapOptimizer:
    name = "bootstrap"

    def is_available(self) -> tuple[bool, str | None]:
        if not hasattr(dspy, "BootstrapFewShot"):
            return False, "dspy.BootstrapFewShot is not available in the installed DSPy version."
        return True, None

    def compile(self, ctx: OptimizeContext) -> dspy.Module:
        student = ctx.pipeline_factory()
        opt_cfg = ctx.config.optimizers
        optimizer = dspy.BootstrapFewShot(
            metric=_scalar_metric(ctx.primary_metric),
            metric_threshold=ctx.config.metrics.pass_threshold,
            max_bootstrapped_demos=opt_cfg.max_bootstrapped_demos,
            max_labeled_demos=opt_cfg.max_labeled_demos,
            max_rounds=1,
            max_errors=ctx.config.execution.max_errors,
        )
        with dspy.context(lm=ctx.lm):
            return optimizer.compile(student, trainset=_to_examples(ctx.trainset))


class MiproV2Optimizer:
    name = "miprov2"

    def is_available(self) -> tuple[bool, str | None]:
        if not hasattr(dspy, "MIPROv2"):
            return False, "dspy.MIPROv2 is not available in the installed DSPy version."
        return True, None

    def compile(self, ctx: OptimizeContext) -> dspy.Module:
        train_records, val_records = _resolve_train_val(ctx)
        student = ctx.pipeline_factory()
        opt_cfg = ctx.config.optimizers
        prompt_lm = ctx.reflection_lm if ctx.reflection_lm is not None else ctx.lm

        # Omit num_candidates/num_trials because DSPy rejects combining them with auto.
        optimizer = dspy.MIPROv2(
            metric=_scalar_metric(ctx.primary_metric),
            metric_threshold=ctx.config.metrics.pass_threshold,
            auto=opt_cfg.auto_level,
            prompt_model=prompt_lm,
            task_model=ctx.lm,
            max_bootstrapped_demos=opt_cfg.max_bootstrapped_demos,
            max_labeled_demos=opt_cfg.max_labeled_demos,
            max_errors=ctx.config.execution.max_errors,
            seed=ctx.config.split.seed,
        )
        with dspy.context(lm=ctx.lm):
            return optimizer.compile(
                student,
                trainset=_to_examples(train_records),
                valset=_to_examples(val_records),
                minibatch_size=min(35, len(val_records)),
            )


class GepaOptimizer:
    name = "gepa"

    def is_available(self) -> tuple[bool, str | None]:
        if not hasattr(dspy, "GEPA"):
            return False, "dspy.GEPA is not available in the installed DSPy version."
        if importlib.util.find_spec("gepa") is None:
            return False, "The optional 'gepa' package is not installed (install with pip install 'dspy-gate[gepa]')."
        return True, None

    def compile(self, ctx: OptimizeContext) -> dspy.Module:
        train_records, val_records = _resolve_train_val(ctx)
        student = ctx.pipeline_factory()
        feedback_metric = build_gepa_feedback_metric(
            ctx.primary_metric,
            ctx.stage_metrics,
            build_predictor_name_map(student),
            ctx.config.metrics.pass_threshold,
            unique_sig_names=build_unique_signature_name_map(student),
        )
        reflection_lm = ctx.reflection_lm if ctx.reflection_lm is not None else ctx.lm

        optimizer = dspy.GEPA(
            metric=feedback_metric,
            auto=ctx.config.optimizers.auto_level,
            reflection_lm=reflection_lm,
            seed=ctx.config.split.seed,
        )
        with dspy.context(lm=ctx.lm):
            return optimizer.compile(
                student,
                trainset=_to_examples(train_records),
                valset=_to_examples(val_records),
            )


OPTIMIZER_REGISTRY: dict[str, OptimizerAdapter] = {
    adapter.name: adapter
    for adapter in (
        NoneOptimizer(),
        BootstrapOptimizer(),
        MiproV2Optimizer(),
        GepaOptimizer(),
    )
}


def _has_complete_cost_data(summary: MetricsSummary) -> bool:
    if summary.est_cost_per_1k_usd is None:
        return False
    ok_count = summary.total_examples - summary.error_examples
    if ok_count <= 0:
        return False
    covered = summary.usage_coverage * summary.total_examples
    return covered + FLOAT_EPSILON >= ok_count


def _check_candidate_budgets(summary: MetricsSummary, ctx: OptimizeContext) -> bool:
    budgets = ctx.config.budgets
    if budgets.max_avg_cost_usd_per_1k is not None and not _has_complete_cost_data(summary):
        return False
    checks = evaluate_budgets(summary, budgets, baseline=None)
    return all(check.status != "FAIL" for check in checks)


def _compute_utility(summary: MetricsSummary, ctx: OptimizeContext, *, use_cost: bool) -> float:
    weights = ctx.config.optimizers.auto_weights
    budgets = ctx.config.budgets
    cost_ref = budgets.max_avg_cost_usd_per_1k or 1.0
    latency_ref = budgets.max_p95_latency_ms or 1000.0
    cost_term = (
        weights.cost * (summary.est_cost_per_1k_usd / cost_ref)
        if use_cost and summary.est_cost_per_1k_usd is not None
        else 0.0
    )
    latency_term = weights.latency * (summary.p95_latency_ms / latency_ref)
    return weights.accuracy * summary.accuracy - cost_term - latency_term


def _is_better_candidate(candidate: CandidateScore, current_best: CandidateScore) -> bool:
    if candidate.utility > current_best.utility + FLOAT_EPSILON:
        return True
    if abs(candidate.utility - current_best.utility) <= FLOAT_EPSILON:
        if candidate.summary.accuracy > current_best.summary.accuracy + FLOAT_EPSILON:
            return True
        if abs(candidate.summary.accuracy - current_best.summary.accuracy) <= FLOAT_EPSILON:
            return candidate.summary.p95_latency_ms < current_best.summary.p95_latency_ms - FLOAT_EPSILON
    return False


def _validate_auto_candidates(candidate_names: list[str]) -> list[OptimizerAdapter]:
    if not candidate_names:
        raise ConfigError("auto_candidates must contain at least one optimizer.")
    adapters: list[OptimizerAdapter] = []
    for name in candidate_names:
        adapter = OPTIMIZER_REGISTRY.get(name)
        if adapter is None:
            raise ConfigError(f"Unknown optimizer '{name}' in auto_candidates.")
        adapters.append(adapter)
    return adapters


def _run_auto_shootout(ctx: OptimizeContext) -> OptimizeResult:
    adapters = _validate_auto_candidates(ctx.config.optimizers.auto_candidates)
    warnings: list[str] = []
    skipped: dict[str, str] = {}

    if ctx.valset:
        selection_ctx = ctx
        selection_split = "val"
    else:
        sub_train, sub_val = split_train_val(ctx.trainset, ctx.config.split.seed)
        selection_ctx = replace(ctx, trainset=sub_train, valset=sub_val)
        selection_split = "train-subsplit"

    val_hash = compute_dataset_hash(DatasetSplits(train=[], val=selection_ctx.valset, eval=[]))
    compiled_entries: list[_CompiledCandidate] = []

    for adapter in adapters:
        available, reason = adapter.is_available()
        if not available:
            skipped[adapter.name] = reason or "Unavailable."
            continue

        try:
            candidate_module = adapter.compile(selection_ctx)
            eval_report, eval_warnings = evaluate_pipeline(
                candidate_module,
                selection_ctx.valset,
                selection_ctx.primary_metric,
                selection_ctx.stage_metrics,
                selection_ctx.model_cfg,
                dataset_hash=val_hash,
                pass_threshold=selection_ctx.config.metrics.pass_threshold,
                use_cache=selection_ctx.use_cache,
                max_errors=selection_ctx.config.execution.max_errors,
                max_concurrency=selection_ctx.config.execution.max_concurrency,
                lm=selection_ctx.lm,
            )
            warnings.extend(eval_warnings)
        except (ConfigError, EvaluationError):
            raise
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            skipped[adapter.name] = error_msg
            warnings.append(f"Skipped optimizer '{adapter.name}' after error: {error_msg}")
            continue

        meets_budgets = _check_candidate_budgets(eval_report.summary, selection_ctx)
        compiled_entries.append(
            _CompiledCandidate(
                name=adapter.name,
                module=candidate_module,
                summary=eval_report.summary,
                meets_budgets=meets_budgets,
            )
        )

    if not compiled_entries:
        details = "; ".join(f"{name}: {reason}" for name, reason in skipped.items())
        raise OptimizerUnavailableError(f"No optimizer succeeded in auto shootout ({details}).")

    eligible_entries = [entry for entry in compiled_entries if entry.meets_budgets]
    if not eligible_entries:
        warnings.append("No auto candidate satisfied all budgets; ranking across all candidates.")
        eligible_entries = compiled_entries

    weights = ctx.config.optimizers.auto_weights
    all_have_cost = all(_has_complete_cost_data(entry.summary) for entry in eligible_entries)
    use_cost = weights.cost > 0 and all_have_cost
    if weights.cost > 0 and not all_have_cost:
        warnings.append("Missing complete token cost on at least one candidate; omitted cost term from auto ranking.")

    # MIPROv2/GEPA tune on selection_ctx.valset; warn callers about comparing against the same split.
    if any(entry.name in {"miprov2", "gepa"} for entry in compiled_entries):
        warnings.append(
            "Auto shootout scored candidates on the same validation split used by MIPROv2/GEPA; "
            "rely on the held-out eval split for final comparison."
        )

    scores_by_name = {
        entry.name: CandidateScore(
            optimizer=entry.name,
            utility=_compute_utility(entry.summary, selection_ctx, use_cost=use_cost),
            meets_budgets=entry.meets_budgets,
            summary=entry.summary,
        )
        for entry in compiled_entries
    }

    best_entry = eligible_entries[0]
    best_score = scores_by_name[best_entry.name]
    for entry in eligible_entries[1:]:
        candidate_score = scores_by_name[entry.name]
        if _is_better_candidate(candidate_score, best_score):
            best_entry = entry
            best_score = candidate_score

    return OptimizeResult(
        optimizer_name=best_entry.name,
        requested_optimizer="auto",
        module=best_entry.module,
        selection_split=selection_split,
        candidates_tried=[scores_by_name[entry.name] for entry in compiled_entries],
        skipped_optimizers=skipped,
        warnings=warnings,
    )


def run_optimizer(name: str, ctx: OptimizeContext) -> OptimizeResult:
    if name == "auto":
        return _run_auto_shootout(ctx)

    adapter = OPTIMIZER_REGISTRY.get(name)
    if adapter is None:
        allowed = ", ".join([*sorted(OPTIMIZER_REGISTRY), "auto"])
        raise ConfigError(f"Unknown optimizer '{name}' (expected one of: {allowed}).")

    available, reason = adapter.is_available()
    if not available:
        raise OptimizerUnavailableError(reason or f"Optimizer '{name}' is unavailable.")

    module = adapter.compile(ctx)
    return OptimizeResult(
        optimizer_name=name,
        requested_optimizer=name,
        module=module,
        selection_split=None,
        candidates_tried=[],
        skipped_optimizers={},
    )
