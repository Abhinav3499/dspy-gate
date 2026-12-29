from collections import Counter

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from dspy_gate.config import BudgetsConfig
from dspy_gate.models import (
    BudgetCheckResult,
    DiffReport,
    EvalReport,
    ExampleResult,
    FLOAT_EPSILON,
    FlippedCase,
    MetricsSummary,
    MigrationReport,
    MigrationRow,
)
from dspy_gate.runner import evaluate_budgets

MAX_CELL_LEN = 200
MAX_DISPLAY_FLIPS = 50
MAX_MARKDOWN_IDS = 50
MAX_MARKDOWN_CHARS = 60_000
_TRUNCATION_NOTICE = "\n\n... (report truncated to stay within GitHub PR comment limits)\n"


def _escape_table_pipes(text: str) -> str:
    # Escape backslashes before pipes so GFM never interprets \\| as an escaped slash + column break.
    out: list[str] = []
    backslashes = 0
    for char in text:
        if char == "\\":
            backslashes += 1
            out.append(char)
            continue
        if char == "|":
            if backslashes % 2 == 1:
                out.append("\\")
            out.append("\\|")
        else:
            out.append(char)
        backslashes = 0
    return "".join(out)


def _md_cell(value: object) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    # Truncate before escaping so HTML entities are never sliced in half.
    if len(text) > MAX_CELL_LEN:
        text = text[: MAX_CELL_LEN - 3] + "..."
    escaped_html = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _escape_table_pipes(escaped_html)


def _md_code(value: object) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > MAX_CELL_LEN:
        text = text[: MAX_CELL_LEN - 3] + "..."
    safe = _escape_table_pipes(text)
    longest_run = 0
    current = 0
    for char in safe:
        if char == "`":
            current += 1
            longest_run = max(longest_run, current)
        else:
            current = 0
    fence = "`" * (longest_run + 1)
    if safe.startswith("`") or safe.endswith("`"):
        return f"{fence} {safe} {fence}"
    return f"{fence}{safe}{fence}"


def _fmt_float(value: float | None, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def _fmt_cost(value: float | None) -> str:
    if value is None:
        return "N/A"
    if value < 0:
        return f"-${-value:.4f}"
    return f"${value:.4f}"


def _fmt_cost_delta(baseline: float | None, candidate: float | None) -> str:
    if baseline is None or candidate is None:
        return "N/A"
    diff = candidate - baseline
    sign = "+" if diff >= 0 else "-"
    return f"{sign}${abs(diff):.4f}"


def _fmt_delta(baseline: float | None, candidate: float | None, digits: int = 4, suffix: str = "") -> str:
    if baseline is None or candidate is None:
        return "N/A"
    return f"{candidate - baseline:+.{digits}f}{suffix}"


def _failure_note(example: ExampleResult) -> str | None:
    if example.error:
        return example.error
    for stage in example.stage_results:
        if stage.passed is False:
            return stage.error or stage.feedback or example.feedback
    return example.feedback


def _truncate_markdown(markdown: str) -> str:
    if len(markdown) <= MAX_MARKDOWN_CHARS:
        return markdown
    limit = max(0, MAX_MARKDOWN_CHARS - len(_TRUNCATION_NOTICE))
    cut = markdown.rfind("\n", 0, limit)
    prefix = markdown[:cut] if cut > 0 else markdown[:limit]
    return prefix + _TRUNCATION_NOTICE


def _format_id_list(ids: list[str]) -> str:
    shown = ids[:MAX_MARKDOWN_IDS]
    formatted = ", ".join(_md_code(item) for item in shown)
    remainder = len(ids) - len(shown)
    if remainder > 0:
        return f"{formatted} (+{remainder} more)"
    return formatted


def _render_budget_checks_markdown(checks: list[BudgetCheckResult]) -> list[str]:
    if not checks:
        return []
    lines = [
        "### Budget Checks",
        "",
        "| Check | Status | Actual | Threshold | Detail |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for check in checks:
        lines.append(
            f"| {_md_code(check.name)} | **{check.status}** | {_fmt_float(check.actual)} | "
            f"{_fmt_float(check.threshold)} | {_md_cell(check.message)} |"
        )
    lines.append("")
    return lines


def _render_budget_checks_terminal(checks: list[BudgetCheckResult], console: Console) -> None:
    if not checks:
        return
    checks_table = Table(title="Budget Checks")
    checks_table.add_column("Check")
    checks_table.add_column("Status")
    checks_table.add_column("Detail")
    for check in checks:
        checks_table.add_row(escape(check.name), escape(check.status), escape(check.message))
    console.print(checks_table)


def build_diff_report(
    project: str,
    candidate_report: EvalReport,
    budgets: BudgetsConfig,
    *,
    baseline_report: EvalReport | None = None,
    baseline_id: str | None = None,
    baseline_model: str | None = None,
    candidate_id: str | None = None,
    warnings: list[str] | None = None,
) -> DiffReport:
    report_warnings = list(warnings or [])
    baseline_summary = baseline_report.summary if baseline_report is not None else None
    budget_checks = evaluate_budgets(candidate_report.summary, budgets, baseline=baseline_summary)

    flips: list[FlippedCase] = []
    added_ids: list[str] = []
    removed_ids: list[str] = []

    if baseline_report is not None:
        if baseline_report.dataset_hash != candidate_report.dataset_hash:
            report_warnings.append("Baseline and candidate were evaluated on different datasets (dataset_hash differs).")
        if abs(baseline_report.pass_threshold - candidate_report.pass_threshold) > FLOAT_EPSILON:
            report_warnings.append(
                f"Baseline pass_threshold ({baseline_report.pass_threshold}) differs from candidate ({candidate_report.pass_threshold})."
            )
        if baseline_report.model != candidate_report.model:
            report_warnings.append(
                f"Baseline model '{baseline_report.model}' differs from candidate model '{candidate_report.model}'."
            )

        base_by_id = {item.example_id: item for item in baseline_report.examples}
        cand_by_id = {item.example_id: item for item in candidate_report.examples}
        added_ids = sorted(set(cand_by_id) - set(base_by_id))
        removed_ids = sorted(set(base_by_id) - set(cand_by_id))

        for example_id in sorted(set(base_by_id) & set(cand_by_id)):
            base_item = base_by_id[example_id]
            cand_item = cand_by_id[example_id]
            if base_item.passed == cand_item.passed:
                continue
            if base_item.passed and not cand_item.passed:
                direction = "PASS -> FAIL"
                failing_item = cand_item
            else:
                direction = "FAIL -> PASS"
                failing_item = base_item
            flips.append(
                FlippedCase(
                    example_id=example_id,
                    direction=direction,
                    baseline_score=base_item.score,
                    candidate_score=cand_item.score,
                    first_failure_stage=failing_item.first_failure_stage,
                    note=_failure_note(failing_item),
                )
            )

        flips.sort(key=lambda item: (0 if item.direction == "PASS -> FAIL" else 1, item.example_id))

    stage_counter: Counter[str] = Counter(
        item.first_failure_stage
        for item in candidate_report.examples
        if not item.passed and item.first_failure_stage is not None
    )
    stage_failure_counts = dict(sorted(stage_counter.items(), key=lambda pair: (-pair[1], pair[0])))
    passed = all(check.status != "FAIL" for check in budget_checks)

    return DiffReport(
        project=project,
        baseline_id=baseline_id,
        baseline_model=baseline_model or (baseline_report.model if baseline_report else None),
        candidate_id=candidate_id,
        candidate_model=candidate_report.model,
        baseline_summary=baseline_summary,
        candidate_summary=candidate_report.summary,
        budget_checks=budget_checks,
        flips=flips,
        stage_failure_counts=stage_failure_counts,
        added_example_ids=added_ids,
        removed_example_ids=removed_ids,
        warnings=report_warnings,
        passed=passed,
    )


def build_migration_report(
    project: str,
    baseline_id: str,
    baseline_model: str,
    baseline_summary: MetricsSummary,
    target_model: str,
    optimizer_name: str,
    requested_optimizer: str,
    baseline_on_new_summary: MetricsSummary,
    recompiled_summary: MetricsSummary,
    recompiled_compile_id: str,
    *,
    budget_checks: list[BudgetCheckResult] | None = None,
    promoted: bool = False,
) -> MigrationReport:
    raw_drop = baseline_summary.accuracy - baseline_on_new_summary.accuracy
    recovered = recompiled_summary.accuracy - baseline_on_new_summary.accuracy
    recovery_pct = (recovered / raw_drop) * 100.0 if raw_drop > FLOAT_EPSILON else None

    base_cost = baseline_summary.est_cost_per_1k_usd
    new_cost = recompiled_summary.est_cost_per_1k_usd
    if base_cost is not None and new_cost is not None:
        savings_usd: float | None = base_cost - new_cost
        savings_pct: float | None = (savings_usd / base_cost) * 100.0 if base_cost > FLOAT_EPSILON else None
    else:
        savings_usd = None
        savings_pct = None

    rows = [
        MigrationRow(
            label="Old Model (baseline)",
            model=baseline_model,
            compile_id=baseline_id,
            summary=baseline_summary,
        ),
        MigrationRow(
            label="New Model (baseline prompt)",
            model=target_model,
            compile_id=baseline_id,
            summary=baseline_on_new_summary,
        ),
        MigrationRow(
            label="New Model (re-compiled)",
            model=target_model,
            compile_id=recompiled_compile_id,
            summary=recompiled_summary,
        ),
    ]

    return MigrationReport(
        project=project,
        baseline_id=baseline_id,
        target_model=target_model,
        optimizer=optimizer_name,
        requested_optimizer=requested_optimizer,
        rows=rows,
        raw_accuracy_drop=raw_drop,
        accuracy_recovered=recovered,
        recovery_pct=recovery_pct,
        cost_savings_per_1k_usd=savings_usd,
        cost_savings_pct=savings_pct,
        budget_checks=list(budget_checks or []),
        promoted=promoted,
    )


def render_diff_markdown(report: DiffReport) -> str:
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"## `dspy-gate` Report — {badge}",
        "",
        f"- **Project:** {_md_code(report.project)}",
        f"- **Baseline:** {_md_code(report.baseline_id or 'none')} ({_md_cell(report.baseline_model or 'N/A')})",
        f"- **Candidate:** {_md_code(report.candidate_id or 'workspace')} ({_md_cell(report.candidate_model)})",
        "",
    ]

    if report.warnings:
        lines.append("### Warnings")
        lines.extend(f"- {_md_cell(warning)}" for warning in report.warnings)
        lines.append("")

    base = report.baseline_summary
    cand = report.candidate_summary
    lines.extend(
        [
            "### Summary Metrics",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| Accuracy (mean score) | {_fmt_float(base.accuracy if base else None)} | {_fmt_float(cand.accuracy)} | {_fmt_delta(base.accuracy if base else None, cand.accuracy)} |",
            f"| Pass Rate | {_fmt_float(base.pass_rate if base else None)} | {_fmt_float(cand.pass_rate)} | {_fmt_delta(base.pass_rate if base else None, cand.pass_rate)} |",
            f"| P50 Latency | {_fmt_float(base.p50_latency_ms if base else None, 1, ' ms')} | {_fmt_float(cand.p50_latency_ms, 1, ' ms')} | {_fmt_delta(base.p50_latency_ms if base else None, cand.p50_latency_ms, 1, ' ms')} |",
            f"| P95 Latency | {_fmt_float(base.p95_latency_ms if base else None, 1, ' ms')} | {_fmt_float(cand.p95_latency_ms, 1, ' ms')} | {_fmt_delta(base.p95_latency_ms if base else None, cand.p95_latency_ms, 1, ' ms')} |",
            f"| Cost / 1k Requests | {_fmt_cost(base.est_cost_per_1k_usd if base else None)} | {_fmt_cost(cand.est_cost_per_1k_usd)} | {_fmt_cost_delta(base.est_cost_per_1k_usd if base else None, cand.est_cost_per_1k_usd)} |",
            f"| Errors | {base.error_examples if base else 'N/A'} | {cand.error_examples} | {_fmt_delta(float(base.error_examples) if base else None, float(cand.error_examples), 0)} |",
            "",
        ]
    )

    lines.extend(_render_budget_checks_markdown(report.budget_checks))

    total_failed = cand.total_examples - cand.passed_examples
    attributed = sum(report.stage_failure_counts.values())
    unattributed = max(0, total_failed - attributed)
    if report.stage_failure_counts or unattributed > 0:
        lines.extend(
            [
                "### Cascade Attribution",
                "",
                "| First Failing Stage | Failures |",
                "| --- | ---: |",
            ]
        )
        for stage, count in report.stage_failure_counts.items():
            lines.append(f"| {_md_code(stage)} | {count} |")
        if unattributed > 0:
            lines.append(f"| _(unattributed)_ | {unattributed} |")
        lines.append("")

    if report.flips:
        lines.extend(
            [
                "### Flipped Test Cases",
                "",
                "| ID | Change | Scores | First Failing Stage | Note |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        shown_flips = report.flips[:MAX_DISPLAY_FLIPS]
        for flip in shown_flips:
            stage_label = _md_code(flip.first_failure_stage) if flip.first_failure_stage else "N/A"
            note = _md_cell(flip.note) if flip.note else ""
            lines.append(
                f"| {_md_code(flip.example_id)} | {flip.direction} | "
                f"{flip.baseline_score:.4f} -> {flip.candidate_score:.4f} | {stage_label} | {note} |"
            )
        remainder = len(report.flips) - len(shown_flips)
        if remainder > 0:
            lines.append("")
            lines.append(f"...and {remainder} more flipped case(s).")
        lines.append("")

    if report.added_example_ids or report.removed_example_ids:
        lines.append("### Dataset Diff")
        if report.added_example_ids:
            lines.append(f"- **Added ({len(report.added_example_ids)}):** {_format_id_list(report.added_example_ids)}")
        if report.removed_example_ids:
            lines.append(f"- **Removed ({len(report.removed_example_ids)}):** {_format_id_list(report.removed_example_ids)}")
        lines.append("")

    return _truncate_markdown("\n".join(lines).rstrip() + "\n")


def render_migration_markdown(report: MigrationReport) -> str:
    lines = [
        f"## `dspy-gate` Migration Report — {_md_code(report.target_model)}",
        "",
        f"- **Project:** {_md_code(report.project)}",
        f"- **Baseline:** {_md_code(report.baseline_id)}",
        f"- **Optimizer:** {_md_code(report.optimizer)} (requested: {_md_code(report.requested_optimizer)})",
        f"- **Promoted:** {'yes' if report.promoted else 'no'}",
        "",
        "| Stage | Model | Compile ID | Accuracy | Pass Rate | P95 (ms) | Cost / 1k |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report.rows:
        s = row.summary
        lines.append(
            f"| {_md_cell(row.label)} | {_md_code(row.model)} | {_md_code(row.compile_id or 'N/A')} | "
            f"{_fmt_float(s.accuracy)} | {_fmt_float(s.pass_rate)} | {_fmt_float(s.p95_latency_ms, 1)} | "
            f"{_fmt_cost(s.est_cost_per_1k_usd)} |"
        )

    lines.extend(
        [
            "",
            "### Migration Summary",
            f"- **Raw accuracy drop:** {report.raw_accuracy_drop:+.4f}",
            f"- **Accuracy recovered:** {report.accuracy_recovered:+.4f}"
            + (f" ({report.recovery_pct:.1f}%)" if report.recovery_pct is not None else " (N/A)"),
            f"- **Cost savings / 1k:** {_fmt_cost(report.cost_savings_per_1k_usd)}"
            + (f" ({report.cost_savings_pct:.1f}%)" if report.cost_savings_pct is not None else ""),
            "",
        ]
    )

    lines.extend(_render_budget_checks_markdown(report.budget_checks))
    return _truncate_markdown("\n".join(lines).rstrip() + "\n")


def render_diff_terminal(report: DiffReport, console: Console) -> None:
    status_style = "bold green" if report.passed else "bold red"
    status_text = "PASS" if report.passed else "FAIL"
    console.print(
        f"dspy-gate [{status_style}]{status_text}[/{status_style}] — "
        f"project={escape(report.project)} candidate={escape(report.candidate_id or 'workspace')}"
    )
    for warning in report.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")

    base = report.baseline_summary
    cand = report.candidate_summary
    metrics = Table(title="Summary Metrics")
    metrics.add_column("Metric")
    metrics.add_column("Baseline", justify="right")
    metrics.add_column("Candidate", justify="right")
    metrics.add_column("Delta", justify="right")
    metrics.add_row(
        "Accuracy",
        _fmt_float(base.accuracy if base else None),
        _fmt_float(cand.accuracy),
        _fmt_delta(base.accuracy if base else None, cand.accuracy),
    )
    metrics.add_row(
        "Pass Rate",
        _fmt_float(base.pass_rate if base else None),
        _fmt_float(cand.pass_rate),
        _fmt_delta(base.pass_rate if base else None, cand.pass_rate),
    )
    metrics.add_row(
        "P95 Latency (ms)",
        _fmt_float(base.p95_latency_ms if base else None, 1),
        _fmt_float(cand.p95_latency_ms, 1),
        _fmt_delta(base.p95_latency_ms if base else None, cand.p95_latency_ms, 1),
    )
    metrics.add_row(
        "Cost / 1k",
        _fmt_cost(base.est_cost_per_1k_usd if base else None),
        _fmt_cost(cand.est_cost_per_1k_usd),
        _fmt_cost_delta(base.est_cost_per_1k_usd if base else None, cand.est_cost_per_1k_usd),
    )
    console.print(metrics)

    _render_budget_checks_terminal(report.budget_checks, console)

    if report.flips:
        flips_table = Table(title=f"Flipped Cases ({len(report.flips)})")
        flips_table.add_column("ID")
        flips_table.add_column("Change")
        flips_table.add_column("First Failure")
        for flip in report.flips[:MAX_DISPLAY_FLIPS]:
            flips_table.add_row(
                escape(flip.example_id),
                escape(flip.direction),
                escape(flip.first_failure_stage or "N/A"),
            )
        console.print(flips_table)
        remainder = len(report.flips) - MAX_DISPLAY_FLIPS
        if remainder > 0:
            console.print(f"...and {remainder} more flipped case(s).")


def render_migration_terminal(report: MigrationReport, console: Console) -> None:
    table = Table(title=f"Model Migration -> {escape(report.target_model)}")
    table.add_column("Stage")
    table.add_column("Model")
    table.add_column("Accuracy", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("P95 (ms)", justify="right")
    table.add_column("Cost / 1k", justify="right")
    for row in report.rows:
        s = row.summary
        table.add_row(
            escape(row.label),
            escape(row.model),
            _fmt_float(s.accuracy),
            _fmt_float(s.pass_rate),
            _fmt_float(s.p95_latency_ms, 1),
            _fmt_cost(s.est_cost_per_1k_usd),
        )
    console.print(table)
    _render_budget_checks_terminal(report.budget_checks, console)
    recovery_label = f"{report.recovery_pct:.1f}%" if report.recovery_pct is not None else "N/A"
    savings_label = (
        f"{_fmt_cost(report.cost_savings_per_1k_usd)} ({report.cost_savings_pct:.1f}%)"
        if report.cost_savings_pct is not None
        else _fmt_cost(report.cost_savings_per_1k_usd)
    )
    console.print(
        f"Drop: {report.raw_accuracy_drop:+.4f} | Recovered: {report.accuracy_recovered:+.4f} ({recovery_label}) | "
        f"Cost savings/1k: {savings_label} | Promoted: {'yes' if report.promoted else 'no'}"
    )
