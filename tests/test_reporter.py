from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from dspy_gate.config import BudgetsConfig
from dspy_gate.models import BudgetCheckResult, EvalReport, ExampleResult, MetricsSummary
from dspy_gate.reporter import (
    MAX_DISPLAY_FLIPS,
    _md_code,
    build_diff_report,
    build_migration_report,
    exact_mcnemar_p_value,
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


def test_diff_report_markdown_snapshot() -> None:
    baseline = EvalReport(
        model="model-a",
        pass_threshold=1.0,
        dataset_hash="hash",
        summary=_summary(1.0, total=1, passed=1),
        examples=[_example("ex-1", True, 1.0)],
    )
    candidate = EvalReport(
        model="model-b",
        pass_threshold=1.0,
        dataset_hash="hash",
        summary=_summary(0.0, total=1, passed=0),
        examples=[_example("ex-1", False, 0.0, stage="classify", note="wrong label")],
    )
    report = build_diff_report(
        "demo",
        candidate,
        BudgetsConfig(min_accuracy=0.5, max_accuracy_drop=0.1),
        baseline_report=baseline,
        baseline_id="base-1",
        candidate_id="candidate-1",
    )
    snapshot = Path(__file__).parent / "snapshots" / "diff-report.md"
    assert render_diff_markdown(report) == snapshot.read_text(encoding="utf-8")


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


def test_exact_mcnemar_p_value_and_large_n_safety() -> None:
    assert exact_mcnemar_p_value(0, 0) == pytest.approx(1.0)
    assert exact_mcnemar_p_value(5, 5) == pytest.approx(1.0)
    assert exact_mcnemar_p_value(6, 0) == pytest.approx(2.0 / 64.0)
    p_large = exact_mcnemar_p_value(800, 700)
    assert 0.0 < p_large < 0.02


def test_paired_significance_gating_suppresses_noise_and_flags_real_drop() -> None:
    # Noisy drop: 2 PASS->FAIL and 1 FAIL->PASS on 40 examples (raw drop 0.025, CI crosses 0).
    noisy_base = [_example(f"ex-{i}", i != 0, 1.0 if i != 0 else 0.0) for i in range(40)]
    noisy_cand = [_example(f"ex-{i}", i not in (1, 2), 1.0 if i not in (1, 2) else 0.0) for i in range(40)]
    base_rep = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(39 / 40, total=40, passed=39), examples=noisy_base)
    cand_rep = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(38 / 40, total=40, passed=38), examples=noisy_cand)

    gated_noise = build_diff_report(
        "demo",
        cand_rep,
        BudgetsConfig(max_accuracy_drop=0.01, min_confidence=0.95),
        baseline_report=base_rep,
    )
    assert gated_noise.passed
    assert gated_noise.paired_stats is not None
    assert not gated_noise.paired_stats.significant_regression
    by_name = {c.name: c for c in gated_noise.budget_checks}
    assert by_name["max_accuracy_drop"].status == "SKIPPED"
    assert by_name["significant_regression"].status == "PASS"
    assert "### Statistical Significance" in render_diff_markdown(gated_noise)

    buf = StringIO()
    render_diff_terminal(gated_noise, Console(file=buf, force_terminal=False))
    assert "McNemar p=" in buf.getvalue()

    # Clear regression: 10 PASS->FAIL and 0 FAIL->PASS on 40 examples (CI strictly below -0.05).
    bad_cand = [_example(f"ex-{i}", i >= 10, 1.0 if i >= 10 else 0.0) for i in range(40)]
    bad_rep = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(30 / 40, total=40, passed=30), examples=bad_cand)
    gated_real = build_diff_report(
        "demo",
        bad_rep,
        BudgetsConfig(max_accuracy_drop=0.05, min_confidence=0.95),
        baseline_report=base_rep,
    )
    assert not gated_real.passed
    assert gated_real.paired_stats is not None
    assert gated_real.paired_stats.significant_regression
    assert {c.name: c.status for c in gated_real.budget_checks}["significant_regression"] == "FAIL"

    # Underpowered sample warning when paired examples < 20.
    small_base = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(1.0, total=4, passed=4), examples=[_example(f"s-{i}", True, 1.0) for i in range(4)])
    small_cand = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(0.75, total=4, passed=3), examples=[_example(f"s-{i}", i != 0, 1.0 if i != 0 else 0.0) for i in range(4)])
    small_rep = build_diff_report("demo", small_cand, BudgetsConfig(min_confidence=0.95), baseline_report=small_base)
    assert any("underpowered" in w for w in small_rep.warnings)

    # No baseline -> skipped check, no crash.
    no_base = build_diff_report("demo", small_cand, BudgetsConfig(min_confidence=0.95))
    assert no_base.passed
    assert no_base.paired_stats is None
    assert {c.name: c.status for c in no_base.budget_checks}["significant_regression"] == "SKIPPED"
    assert {c.name: c.threshold for c in no_base.budget_checks}["significant_regression"] == pytest.approx(0.0)


def test_paired_significance_edge_cases() -> None:
    from dspy_gate.models import EvaluationError

    # Disjoint IDs with min_confidence set keeps raw max_accuracy_drop active and skips significance check.
    base_a = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h1", summary=_summary(1.0, total=2, passed=2), examples=[_example("a1", True, 1.0), _example("a2", True, 1.0)])
    cand_b = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h2", summary=_summary(0.5, total=2, passed=1), examples=[_example("b1", True, 1.0), _example("b2", False, 0.0)])
    disjoint = build_diff_report("demo", cand_b, BudgetsConfig(max_accuracy_drop=0.10, min_confidence=0.95), baseline_report=base_a)
    assert not disjoint.passed
    assert disjoint.paired_stats is None
    by_name = {c.name: c for c in disjoint.budget_checks}
    assert by_name["max_accuracy_drop"].status == "FAIL"
    assert by_name["significant_regression"].status == "SKIPPED"
    assert by_name["significant_regression"].threshold == pytest.approx(-0.10)

    # Constant partial-credit drop (no binary flips -> McNemar p=1.0) at exact boundary.
    const_base = EvalReport(model="m", pass_threshold=0.4, dataset_hash="h", summary=_summary(1.0, total=4, passed=4), examples=[_example(f"c{i}", True, 1.0) for i in range(4)])
    const_cand = EvalReport(model="m", pass_threshold=0.4, dataset_hash="h", summary=_summary(0.5, total=4, passed=4), examples=[_example(f"c{i}", True, 0.5) for i in range(4)])
    exact_bound = build_diff_report("demo", const_cand, BudgetsConfig(max_accuracy_drop=0.5, min_confidence=0.95), baseline_report=const_base)
    assert exact_bound.passed
    assert exact_bound.paired_stats is not None
    assert exact_bound.paired_stats.mcnemar_p_value == pytest.approx(1.0)
    assert not exact_bound.paired_stats.significant_regression

    # Default (min_confidence=None) still computes paired_stats while gating on raw max_accuracy_drop.
    raw_gated = build_diff_report("demo", const_cand, BudgetsConfig(max_accuracy_drop=0.10), baseline_report=const_base)
    assert not raw_gated.passed
    assert raw_gated.paired_stats is not None
    assert "significant_regression" not in {c.name for c in raw_gated.budget_checks}

    # Non-finite scores raise EvaluationError instead of silently passing.
    nan_cand = EvalReport(model="m", pass_threshold=0.5, dataset_hash="h", summary=_summary(0.0, total=1, passed=0), examples=[_example("c0", False, float("nan"))])
    with pytest.raises(EvaluationError):
        build_diff_report("demo", nan_cand, BudgetsConfig(min_confidence=0.95), baseline_report=const_base)


def test_compute_state_diffs_and_rendering() -> None:
    from dspy_gate.reporter import compute_state_diffs

    base_state = {
        "classify": {
            "signature": {"instructions": "Classify alert [v1]."},
            "demos": [],
        },
        "metadata": {"python": "3.12"},
    }
    cand_state = {
        "classify": {
            "signature": {"instructions": "Classify alert [v2].\n```note```"},
            "demos": [{"alert": "db down", "severity": "P1"}],
        },
        "metadata": {"python": "3.13"},
    }
    diffs = compute_state_diffs(base_state, cand_state)
    assert len(diffs) == 1
    assert diffs[0].predictor == "classify"
    assert diffs[0].baseline_demo_count == 0
    assert diffs[0].candidate_demo_count == 1
    assert "-Classify alert [v1]." in diffs[0].instructions_diff
    assert "+Classify alert [v2]." in diffs[0].instructions_diff
    assert '"severity": "P1"' in diffs[0].demos_diff

    base_rep = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(1.0, total=1, passed=1), examples=[_example("e1", True, 1.0)])
    report = build_diff_report("demo", base_rep, BudgetsConfig(), baseline_report=base_rep, baseline_state=base_state, candidate_state=cand_state)
    md = render_diff_markdown(report)
    assert "### Prompt & Demo Changes" in md
    assert "````diff" in md
    assert "(demos: 0 -&gt; 1)" in md

    buf = StringIO()
    render_diff_terminal(report, Console(file=buf, force_terminal=False))
    out = buf.getvalue()
    assert "Prompt & Demo Changes" in out and "[v2]" in out

    narrow_buf = StringIO()
    render_diff_terminal(report, Console(file=narrow_buf, width=60, force_terminal=False))
    assert "Baseline -> Candidate" in narrow_buf.getvalue()

    # Identical state returns no diffs; long diffs truncate cleanly.
    assert compute_state_diffs(base_state, base_state) == []
    long_state = {
        "classify": {"signature": {"instructions": "\n".join(f"line-{i} " + "x" * 60 for i in range(120))}, "demos": []}
    }
    truncated = compute_state_diffs(base_state, long_state)[0].instructions_diff
    assert truncated.endswith("... (diff truncated)")
    assert len(truncated) <= 4_000


def test_slice_metrics_tag_budgets_and_slice_eval_report() -> None:
    from dspy_gate.reporter import slice_eval_report

    examples = [
        _example("e1", True, 1.0).model_copy(update={"tags": ["p1", "smoke"], "input_tokens": 100, "output_tokens": 50}),
        _example("e2", False, 0.0).model_copy(update={"tags": ["p1"], "input_tokens": 100, "output_tokens": 50}),
        _example("e3", True, 1.0).model_copy(update={"tags": ["p2"], "input_tokens": 100, "output_tokens": 50}),
    ]
    cand = EvalReport(model="m", pass_threshold=1.0, dataset_hash="h", summary=_summary(2 / 3, total=3, passed=2), examples=examples)
    report = build_diff_report(
        "demo",
        cand,
        BudgetsConfig(tag_min_accuracy={"p1": 0.90, "p2": 0.80, "missing": 0.50}),
    )
    assert not report.passed
    assert [(s.tag, s.total_examples, s.accuracy) for s in report.slice_summaries] == [
        ("p1", 2, pytest.approx(0.5)),
        ("p2", 1, pytest.approx(1.0)),
        ("smoke", 1, pytest.approx(1.0)),
    ]
    checks = {c.name: c.status for c in report.budget_checks}
    assert checks["tag_min_accuracy:p1"] == "FAIL"
    assert checks["tag_min_accuracy:p2"] == "PASS"
    assert checks["tag_min_accuracy:missing"] == "SKIPPED"
    assert "### Slice Metrics (by Tag)" in render_diff_markdown(report)

    buf = StringIO()
    render_diff_terminal(report, Console(file=buf, force_terminal=False))
    assert "Slice Metrics (by Tag)" in buf.getvalue()

    sliced = slice_eval_report(cand, {"e1", "e3"}, input_cost_per_1m=1.0, output_cost_per_1m=2.0)
    assert [e.example_id for e in sliced.examples] == ["e1", "e3"]
    assert sliced.summary.accuracy == pytest.approx(1.0)
    assert sliced.summary.est_cost_per_1k_usd == pytest.approx(0.20)
    tagged_slice = slice_eval_report(cand, {"e1", "e3"}, tag="p1")
    assert [item.example_id for item in tagged_slice.examples] == ["e1"]
