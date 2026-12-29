from io import StringIO

from rich.console import Console
import pytest

from dspy_gate.config import BudgetsConfig
from dspy_gate.models import BudgetCheckResult, EvalReport, ExampleResult, MetricsSummary
from dspy_gate.reporter import (
    MAX_DISPLAY_FLIPS,
    _md_code,
    build_diff_report,
    build_migration_report,
    render_diff_markdown,
    render_diff_terminal,
    render_migration_markdown,
    render_migration_terminal,
)


def _example(example_id: str, passed: bool, score: float, stage: str | None = None, note: str | None = None) -> ExampleResult:
    return ExampleResult(
        example_id=example_id,
        passed=passed,
        score=score,
        latency_ms=20.0,
        inputs={"alert": example_id},
        expected={"severity": "P1"},
        predicted={"severity": "P1" if passed else "P4"},
        first_failure_stage=stage,
        feedback=note,
    )


def _summary(accuracy: float, cost: float | None = 0.20, total: int = 2, passed: int = 2) -> MetricsSummary:
    return MetricsSummary(
        total_examples=total,
        passed_examples=passed,
        error_examples=0,
        accuracy=accuracy,
        pass_rate=passed / total if total else 0.0,
        p50_latency_ms=20.0,
        p95_latency_ms=40.0,
        usage_coverage=1.0,
        est_cost_per_1k_usd=cost,
    )


def test_build_diff_report_flips_ids_warnings_and_escaping() -> None:
    base = EvalReport(
        model="openai/gpt-4o",
        pass_threshold=1.0,
        dataset_hash="h1",
        summary=_summary(0.5, total=3, passed=1),
        examples=[
            _example("ex-1", True, 1.0),
            _example("ex-2", False, 0.0, stage="extract_service", note="old miss"),
            _example("removed-1", True, 1.0),
        ],
    )
    cand = EvalReport(
        model="openai/gpt-4o-mini",
        pass_threshold=1.0,
        dataset_hash="h2",
        summary=_summary(0.5, total=3, passed=1),
        examples=[
            _example("ex-1", False, 0.0, stage="classify_severity", note="<b>a|b</b>\n" + "x" * 250),
            _example("ex-2", True, 1.0),
            _example("added-1", False, 0.0),
        ],
    )

    report = build_diff_report(
        "demo",
        cand,
        BudgetsConfig(min_accuracy=0.80, max_accuracy_drop=0.05),
        baseline_report=base,
        baseline_id="base_1",
        candidate_id="cand_1",
    )
    assert not report.passed
    assert [(f.example_id, f.direction, f.first_failure_stage) for f in report.flips] == [
        ("ex-1", "PASS -> FAIL", "classify_severity"),
        ("ex-2", "FAIL -> PASS", "extract_service"),
    ]
    assert report.added_example_ids == ["added-1"]
    assert report.removed_example_ids == ["removed-1"]
    assert report.stage_failure_counts == {"classify_severity": 1}
    assert any("dataset_hash" in w for w in report.warnings)
    assert any("model" in w for w in report.warnings)

    md = render_diff_markdown(report)
    assert "## `dspy-gate` Report — FAIL" in md
    assert "&lt;b&gt;a\\|b&lt;/b&gt;" in md
    assert "<b>" not in md
    assert "(unattributed)" in md
    assert "1.0000 -> 0.0000" in md
    assert _md_code("a`b\\|c") == "``a`b\\\\\\|c``"

    buf = StringIO()
    render_diff_terminal(report, Console(file=buf, force_terminal=False))
    assert "FAIL" in buf.getvalue()


def test_markdown_caps_flips_and_truncates_total_length(monkeypatch) -> None:
    base_examples = [_example(f"ex-{i:03d}", True, 1.0) for i in range(MAX_DISPLAY_FLIPS + 10)]
    cand_examples = [_example(f"ex-{i:03d}", False, 0.0, note="y" * 200) for i in range(MAX_DISPLAY_FLIPS + 10)]
    base = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(1.0, total=60, passed=60), examples=base_examples)
    cand = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(0.0, total=60, passed=0), examples=cand_examples)

    report = build_diff_report("demo", cand, BudgetsConfig(), baseline_report=base)
    md = render_diff_markdown(report)
    assert "...and 10 more flipped case(s)." in md

    monkeypatch.setattr("dspy_gate.reporter.MAX_MARKDOWN_CHARS", 1200)
    truncated = render_diff_markdown(report)
    assert "report truncated" in truncated
    assert len(truncated) <= 1200


def test_build_migration_report_formulas_zero_guards_and_terminal_budgets() -> None:
    base_sum = _summary(0.86, cost=0.80)
    dropped = _summary(0.66, cost=0.10)
    recompiled = _summary(0.81, cost=0.12)

    mig = build_migration_report(
        "demo",
        "base_1",
        "openai/gpt-4o",
        base_sum,
        "openai/gpt-4o-mini",
        "bootstrap",
        "auto",
        dropped,
        recompiled,
        "new_1",
        budget_checks=[
            BudgetCheckResult(name="min_accuracy", status="FAIL", actual=0.81, threshold=0.85, message="too low")
        ],
    )
    assert mig.raw_accuracy_drop == pytest.approx(0.20)
    assert mig.accuracy_recovered == pytest.approx(0.15)
    assert mig.recovery_pct == pytest.approx(75.0)
    assert mig.cost_savings_per_1k_usd == pytest.approx(0.68)
    assert mig.cost_savings_pct == pytest.approx(85.0)
    assert [r.label for r in mig.rows] == [
        "Old Model (baseline)",
        "New Model (baseline prompt)",
        "New Model (re-compiled)",
    ]
    md = render_migration_markdown(mig)
    assert "75.0%" in md and "85.0%" in md and "min_accuracy" in md

    buf = StringIO()
    render_migration_terminal(mig, Console(file=buf, force_terminal=False))
    out = buf.getvalue()
    assert "75.0%" in out and "min_accuracy" in out and "too low" in out

    cost_increase = build_migration_report(
        "demo",
        "base_1",
        "old",
        _summary(0.80, cost=0.10),
        "new",
        "bootstrap",
        "bootstrap",
        _summary(0.85, cost=0.30),
        _summary(0.90, cost=0.30),
        "new_1",
    )
    assert cost_increase.recovery_pct is None
    assert "-$0.2000" in render_migration_markdown(cost_increase)

    zero_cost = build_migration_report(
        "demo",
        "base_1",
        "old",
        _summary(0.80, cost=0.0),
        "new",
        "bootstrap",
        "bootstrap",
        _summary(0.85, cost=0.0),
        _summary(0.90, cost=0.0),
        "new_1",
    )
    assert zero_cost.cost_savings_pct is None
