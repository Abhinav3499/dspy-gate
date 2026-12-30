from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest

from conftest import FakeLM, format_fields
from dspy_gate.config import load_config
from dspy_gate.models import (
    ConfigError,
    DatasetRecord,
    EvaluationError,
    MetricsSummary,
    OptimizerUnavailableError,
)
from dspy_gate.optimizers import (
    OPTIMIZER_REGISTRY,
    GepaOptimizer,
    MiproV2Optimizer,
    OptimizeContext,
    run_optimizer,
)


class _EchoPipeline(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.step = dspy.Predict("text -> label")

    def forward(self, text: str) -> dspy.Prediction:
        return self.step(text=text)


def _make_config(tmp_path: Path, extra_yaml: str = ""):
    cfg_path = tmp_path / "gate.yaml"
    cfg_path.write_text(
        f"""
project: opt-demo
pipeline: pipeline.py:EchoPipeline
dataset: dataset.jsonl
model:
  name: openai/gpt-4o-mini
  input_cost_per_1m: 0.15
  output_cost_per_1m: 0.60
metrics:
  primary: metrics.py:score
  pass_threshold: 1.0
budgets:
  min_accuracy: 0.80
  max_p95_latency_ms: 500
  max_avg_cost_usd_per_1k: 0.50
{extra_yaml}
""",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def _records(prefix: str, count: int) -> list[DatasetRecord]:
    return [
        DatasetRecord(id=f"{prefix}-{i}", inputs={"text": f"msg-{i}"}, expected={"label": "A"})
        for i in range(count)
    ]


def _make_ctx(
    tmp_path: Path,
    *,
    valset: list[DatasetRecord] | None = None,
    lm=None,
    reflection_lm=None,
    metric=None,
    extra_yaml: str = "",
):
    cfg = _make_config(tmp_path, extra_yaml=extra_yaml)
    return OptimizeContext(
        pipeline_factory=_EchoPipeline,
        trainset=_records("t", 6),
        valset=valset if valset is not None else [],
        primary_metric=metric or (lambda g, p, t=None: 1.0 if g.label == p.label else 0.0),
        stage_metrics={},
        config=cfg,
        model_cfg=cfg.model,
        lm=lm or FakeLM(lambda _r, _t: format_fields(label="A")),
        reflection_lm=reflection_lm,
    )


def _summary(
    accuracy: float,
    latency_ms: float = 50.0,
    cost: float | None = 0.10,
    coverage: float = 1.0,
) -> MetricsSummary:
    return MetricsSummary(
        total_examples=10,
        passed_examples=int(accuracy * 10),
        error_examples=0,
        accuracy=accuracy,
        pass_rate=accuracy,
        p50_latency_ms=latency_ms,
        p95_latency_ms=latency_ms,
        usage_coverage=coverage,
        est_cost_per_1k_usd=cost,
    )


def test_none_and_unknown_optimizer(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    result = run_optimizer("none", ctx)
    assert result.optimizer_name == "none"
    assert isinstance(result.module, _EchoPipeline)

    with pytest.raises(ConfigError, match="Unknown optimizer"):
        run_optimizer("does-not-exist", ctx)


def test_bootstrap_wraps_prediction_metric_and_passes_threshold(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeBootstrap:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def compile(self, student, trainset):
            assert len(trainset) == 6
            gold = dspy.Example(text="x", label="A").with_inputs("text")
            pred = dspy.Prediction(label="A")
            assert captured["metric"](gold, pred) == 0.5
            return student

    monkeypatch.setattr(dspy, "BootstrapFewShot", _FakeBootstrap)
    ctx = _make_ctx(tmp_path, metric=lambda g, p, t=None: dspy.Prediction(score=0.5, feedback="half"))
    result = run_optimizer("bootstrap", ctx)
    assert result.optimizer_name == "bootstrap"
    assert captured["metric_threshold"] == 1.0
    assert captured["max_errors"] == 0


def test_miprov2_splits_disjoint_valset_and_forwards_threshold(tmp_path: Path, monkeypatch) -> None:
    init_kwargs: dict[str, object] = {}
    compile_kwargs: dict[str, object] = {}

    class _FakeMipro:
        def __init__(self, **kwargs):
            init_kwargs.update(kwargs)

        def compile(self, student, **kwargs):
            compile_kwargs.update(kwargs)
            return student

    monkeypatch.setattr(dspy, "MIPROv2", _FakeMipro)
    refl = FakeLM(lambda _r, _t: format_fields(label="A"), model="openai/gpt-4o")
    ctx = _make_ctx(tmp_path, reflection_lm=refl)
    MiproV2Optimizer().compile(ctx)

    assert init_kwargs["auto"] == "light"
    assert init_kwargs["metric_threshold"] == 1.0
    assert init_kwargs["prompt_model"] is refl
    assert init_kwargs["task_model"] is ctx.lm
    assert init_kwargs["seed"] == 42
    assert init_kwargs["max_errors"] == 0
    assert "num_candidates" not in init_kwargs
    assert "num_trials" not in init_kwargs
    assert compile_kwargs["minibatch_size"] == 2
    train_texts = {ex.text for ex in compile_kwargs["trainset"]}
    val_texts = {ex.text for ex in compile_kwargs["valset"]}
    assert train_texts.isdisjoint(val_texts)


def test_gepa_unavailable_and_disjoint_valset_compilation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "gepa" else object())
    ctx = _make_ctx(tmp_path)
    with pytest.raises(OptimizerUnavailableError, match="gepa"):
        run_optimizer("gepa", ctx)

    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    captured: dict[str, object] = {}

    class _FakeGepa:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def compile(self, student, trainset, valset):
            assert {ex.text for ex in trainset}.isdisjoint({ex.text for ex in valset})
            assert len(trainset) == 4 and len(valset) == 2
            return student

    monkeypatch.setattr(dspy, "GEPA", _FakeGepa)
    assert GepaOptimizer().is_available()[0] is True
    run_optimizer("gepa", ctx)
    assert captured["auto"] == "light"
    assert captured["seed"] == 42
    assert captured["reflection_lm"] is ctx.lm


def test_auto_shootout_ranks_eligible_candidates_and_handles_missing_cost(tmp_path: Path, monkeypatch) -> None:
    seen_val_ids: list[set[str]] = []

    class _StubAdapter:
        def __init__(self, name: str, available: bool = True, fail: bool = False):
            self.name = name
            self._available = available
            self._fail = fail

        def is_available(self):
            return (self._available, None if self._available else "missing dep")

        def compile(self, ctx: OptimizeContext) -> dspy.Module:
            if self._fail:
                raise RuntimeError("compile exploded")
            train_ids = {r.id for r in ctx.trainset}
            val_ids = {r.id for r in ctx.valset}
            assert train_ids.isdisjoint(val_ids)
            seen_val_ids.append(val_ids)
            mod = ctx.pipeline_factory()
            mod.tag = self.name
            return mod

    monkeypatch.setitem(OPTIMIZER_REGISTRY, "bootstrap", _StubAdapter("bootstrap"))
    monkeypatch.setitem(OPTIMIZER_REGISTRY, "miprov2", _StubAdapter("miprov2", fail=True))
    monkeypatch.setitem(OPTIMIZER_REGISTRY, "gepa", _StubAdapter("gepa"))

    summaries = {
        "bootstrap": _summary(accuracy=0.85, latency_ms=100.0, cost=0.45, coverage=1.0),
        "gepa": _summary(accuracy=0.85, latency_ms=100.0, cost=0.05, coverage=1.0),
    }

    def fake_eval(module, *_args, **_kwargs):
        return SimpleNamespace(summary=summaries[module.tag]), []

    monkeypatch.setattr("dspy_gate.optimizers.evaluate_pipeline", fake_eval)

    ctx = _make_ctx(tmp_path, valset=[])
    result = run_optimizer("auto", ctx)
    assert result.selection_split == "train-subsplit"
    assert "miprov2" in result.skipped_optimizers
    # Same accuracy and latency: cheaper eligible candidate wins via utility cost term.
    assert result.optimizer_name == "gepa"
    assert len(result.candidates_tried) == 2
    assert seen_val_ids[0] == seen_val_ids[1]


def test_auto_shootout_upfront_validation_fallback_and_eval_error_propagation(tmp_path: Path, monkeypatch) -> None:
    class _StubAdapter:
        def __init__(self, name: str, available: bool = True):
            self.name = name
            self._available = available

        def is_available(self):
            return (self._available, None if self._available else "not installed")

        def compile(self, ctx: OptimizeContext):
            mod = ctx.pipeline_factory()
            mod.tag = self.name
            return mod

    for name in ("bootstrap", "miprov2", "gepa"):
        monkeypatch.setitem(OPTIMIZER_REGISTRY, name, _StubAdapter(name, available=False))
    with pytest.raises(OptimizerUnavailableError, match="No optimizer succeeded"):
        run_optimizer("auto", _make_ctx(tmp_path))

    # Unknown candidate in registry should fail before running anything.
    ctx = _make_ctx(tmp_path)
    monkeypatch.setitem(OPTIMIZER_REGISTRY, "bootstrap", _StubAdapter("bootstrap", available=True))
    ctx.config.optimizers.auto_candidates.append("ghost")
    with pytest.raises(ConfigError, match="ghost"):
        run_optimizer("auto", ctx)

    # All candidates failing budgets should emit a warning and fall back to best utility.
    ctx_fallback = _make_ctx(tmp_path)
    monkeypatch.setattr(
        "dspy_gate.optimizers.evaluate_pipeline",
        lambda module, *a, **kw: (SimpleNamespace(summary=_summary(0.50, cost=None, coverage=0.0)), []),
    )
    fallback_res = run_optimizer("auto", ctx_fallback)
    assert any("No auto candidate satisfied all budgets" in w for w in fallback_res.warnings)
    assert any("omitted cost term" in w for w in fallback_res.warnings)

    # EvaluationError from a broken metric must propagate rather than get swallowed into skipped.
    monkeypatch.setattr(
        "dspy_gate.optimizers.evaluate_pipeline",
        lambda *a, **kw: (_ for _ in ()).throw(EvaluationError("bad metric")),
    )
    with pytest.raises(EvaluationError, match="bad metric"):
        run_optimizer("auto", _make_ctx(tmp_path))
