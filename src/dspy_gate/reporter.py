import difflib
import json
import math
import random
from collections import Counter
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from dspy_gate.config import BudgetsConfig
from dspy_gate.models import (
    FLOAT_EPSILON,
    BudgetCheckResult,
    DiffReport,
    EvalReport,
    EvaluationError,
    ExampleResult,
    FlippedCase,
    MetricsSummary,
    MigrationReport,
    MigrationRow,
    PairedStats,
    SliceSummary,
    StateDiff,
)
from dspy_gate.runner import evaluate_budgets, summarize_examples
from dspy_gate.utils import percentile

MAX_CELL_LEN = 200
MAX_DISPLAY_FLIPS = 50
MAX_MARKDOWN_IDS = 50
MAX_MARKDOWN_CHARS = 60_000
MAX_DIFF_CHARS = 4_000
DEFAULT_CI_LEVEL = 0.95
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 42
UNDERPOWERED_PAIRED_THRESHOLD = 20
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


def _log_binom_pmf(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def exact_mcnemar_p_value(pass_to_fail: int, fail_to_pass: int) -> float:
    discordant = pass_to_fail + fail_to_pass
    if discordant == 0:
        return 1.0
    tail_k = min(pass_to_fail, fail_to_pass)
    tail_prob = sum(math.exp(_log_binom_pmf(k, discordant)) for k in range(tail_k + 1))
    return min(1.0, 2.0 * tail_prob)


def _format_ci_pct(confidence: float) -> str:
    return f"{confidence * 100:g}%"


def compute_paired_stats(
    baseline_by_id: dict[str, ExampleResult],
    candidate_by_id: dict[str, ExampleResult],
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
    tolerance: float = 0.0,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> PairedStats | None:
    shared_ids = sorted(set(baseline_by_id) & set(candidate_by_id))
    if not shared_ids:
        return None

    deltas = [candidate_by_id[eid].score - baseline_by_id[eid].score for eid in shared_ids]
    if not all(math.isfinite(delta) for delta in deltas):
        raise EvaluationError("Paired significance calculation requires finite example scores.")
    pass_to_fail = sum(1 for eid in shared_ids if baseline_by_id[eid].passed and not candidate_by_id[eid].passed)
    fail_to_pass = sum(1 for eid in shared_ids if not baseline_by_id[eid].passed and candidate_by_id[eid].passed)
    mean_delta = sum(deltas) / len(deltas)

    if min(deltas) == max(deltas):
        ci_low = ci_high = mean_delta
    else:
        rng = random.Random(seed)
        n = len(deltas)
        boot_means = [sum(rng.choices(deltas, k=n)) / n for _ in range(iterations)]
        alpha = 1.0 - ci_level
        ci_low = percentile(boot_means, (alpha / 2.0) * 100.0)
        ci_high = percentile(boot_means, (1.0 - alpha / 2.0) * 100.0)

    return PairedStats(
        paired_examples=len(shared_ids),
        pass_to_fail=pass_to_fail,
        fail_to_pass=fail_to_pass,
        mcnemar_p_value=exact_mcnemar_p_value(pass_to_fail, fail_to_pass),
        mean_score_delta=mean_delta,
        ci_level=ci_level,
        ci_low=ci_low,
        ci_high=ci_high,
        significant_regression=ci_high < -(tolerance + FLOAT_EPSILON),
    )


def apply_significance_gate(
    budget_checks: list[BudgetCheckResult],
    budgets: BudgetsConfig,
    paired_stats: PairedStats | None,
    *,
    has_baseline: bool,
) -> tuple[list[BudgetCheckResult], list[str]]:
    if budgets.min_confidence is None:
        return budget_checks, []

    tolerance = budgets.max_accuracy_drop or 0.0
    threshold = 0.0 if tolerance == 0.0 else -tolerance
    ci_pct = _format_ci_pct(budgets.min_confidence)
    warnings: list[str] = []

    if not has_baseline:
        return [
            *budget_checks,
            BudgetCheckResult(
                name="significant_regression",
                status="SKIPPED",
                actual=None,
                threshold=threshold,
                message="No baseline configured.",
            ),
        ], warnings

    if paired_stats is None:
        return [
            *budget_checks,
            BudgetCheckResult(
                name="significant_regression",
                status="SKIPPED",
                actual=None,
                threshold=threshold,
                message="No overlapping examples between baseline and candidate; keeping raw max_accuracy_drop check.",
            ),
        ], warnings

    # Let the confidence interval gate supersede the raw point-estimate drop check.
    updated_checks = [
        check.model_copy(update={"status": "SKIPPED", "message": f"Gated by min_confidence ({ci_pct})."})
        if check.name == "max_accuracy_drop"
        else check
        for check in budget_checks
    ]
    if paired_stats.paired_examples < UNDERPOWERED_PAIRED_THRESHOLD:
        warnings.append(
            f"Only {paired_stats.paired_examples} paired example(s); "
            f"significance gating at {ci_pct} may be underpowered."
        )
    passed_sig = not paired_stats.significant_regression
    relation = "overlaps or exceeds" if passed_sig else "lies below"
    updated_checks.append(
        BudgetCheckResult(
            name="significant_regression",
            status="PASS" if passed_sig else "FAIL",
            actual=paired_stats.ci_high,
            threshold=threshold,
            message=(
                f"{ci_pct} CI [{paired_stats.ci_low:+.4f}, {paired_stats.ci_high:+.4f}] "
                f"{relation} {threshold:+.4f} (McNemar p={paired_stats.mcnemar_p_value:.4f})"
            ),
        )
    )
    return updated_checks, warnings


def _extract_predictors(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        name: entry
        for name, entry in state.items()
        if isinstance(entry, dict) and ("signature" in entry or "demos" in entry)
    }


def _extract_instructions(entry: dict[str, Any] | None) -> str:
    if not entry:
        return ""
    sig = entry.get("signature")
    if isinstance(sig, dict) and isinstance(sig.get("instructions"), str):
        return sig["instructions"]
    return ""


def _extract_demos(entry: dict[str, Any] | None) -> list[Any]:
    if not entry:
        return []
    demos = entry.get("demos")
    return demos if isinstance(demos, list) else []


def _unified_diff(before: str, after: str, from_label: str, to_label: str) -> str:
    if before == after:
        return ""
    lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
            n=2,
        )
    )
    text = "\n".join(lines)
    if len(text) > MAX_DIFF_CHARS:
        cut = text.rfind("\n", 0, MAX_DIFF_CHARS - 32)
        prefix = text[:cut] if cut > 0 else text[: MAX_DIFF_CHARS - 32]
        return prefix + "\n... (diff truncated)"
    return text


def _md_fenced_diff(diff_text: str) -> str:
    longest = 2
    run = 0
    for char in diff_text:
        if char == "`":
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    fence = "`" * (longest + 1)
    return f"{fence}diff\n{diff_text}\n{fence}"


def compute_state_diffs(
    baseline_state: dict[str, Any],
    candidate_state: dict[str, Any],
) -> list[StateDiff]:
    base_preds = _extract_predictors(baseline_state)
    cand_preds = _extract_predictors(candidate_state)
    diffs: list[StateDiff] = []

    for name in sorted(set(base_preds) | set(cand_preds)):
        base_entry = base_preds.get(name)
        cand_entry = cand_preds.get(name)

        base_inst = _extract_instructions(base_entry)
        cand_inst = _extract_instructions(cand_entry)
        inst_diff = _unified_diff(base_inst, cand_inst, f"baseline:{name}", f"candidate:{name}")

        base_demos = _extract_demos(base_entry)
        cand_demos = _extract_demos(cand_entry)
        base_demos_text = json.dumps(base_demos, indent=2, sort_keys=True, ensure_ascii=False)
        cand_demos_text = json.dumps(cand_demos, indent=2, sort_keys=True, ensure_ascii=False)
        demos_diff = _unified_diff(base_demos_text, cand_demos_text, f"baseline:{name}.demos", f"candidate:{name}.demos")

        if inst_diff or demos_diff:
            diffs.append(
                StateDiff(
                    predictor=name,
                    instructions_diff=inst_diff,
                    baseline_demo_count=len(base_demos),
                    candidate_demo_count=len(cand_demos),
                    demos_diff=demos_diff,
                )
            )
    return diffs


def slice_eval_report(
    report: EvalReport,
    example_ids: set[str],
    *,
    tag: str | None = None,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> EvalReport:
    filtered = [
        item
        for item in report.examples
        if item.example_id in example_ids and (tag is None or tag in item.tags)
    ]
    summary = summarize_examples(
        filtered,
        input_cost_per_1m=input_cost_per_1m,
        output_cost_per_1m=output_cost_per_1m,
    )
    return report.model_copy(update={"summary": summary, "examples": filtered})


def compute_slice_summaries(examples: list[ExampleResult]) -> list[SliceSummary]:
    buckets: dict[str, list[ExampleResult]] = {}
    for item in examples:
        for tag in dict.fromkeys(item.tags):
            buckets.setdefault(tag, []).append(item)

    slices: list[SliceSummary] = []
    for tag in sorted(buckets):
        rows = buckets[tag]
        total = len(rows)
        passed_count = sum(1 for row in rows if row.passed)
        accuracy = sum(row.score for row in rows) / total
        slices.append(
            SliceSummary(
                tag=tag,
                total_examples=total,
                passed_examples=passed_count,
                accuracy=accuracy,
                pass_rate=passed_count / total,
            )
        )
    return slices


def build_diff_report(
    project: str,
    candidate_report: EvalReport,
    budgets: BudgetsConfig,
    *,
    baseline_report: EvalReport | None = None,
    baseline_id: str | None = None,
    baseline_model: str | None = None,
    candidate_id: str | None = None,
    baseline_state: dict[str, Any] | None = None,
    candidate_state: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> DiffReport:
    report_warnings = list(warnings or [])
    baseline_summary = baseline_report.summary if baseline_report is not None else None
    budget_checks = evaluate_budgets(candidate_report.summary, budgets, baseline=baseline_summary)

    flips: list[FlippedCase] = []
    added_ids: list[str] = []
    removed_ids: list[str] = []
    paired_stats: PairedStats | None = None
    state_diffs: list[StateDiff] = []
    tolerance = budgets.max_accuracy_drop or 0.0
    ci_level = budgets.min_confidence if budgets.min_confidence is not None else DEFAULT_CI_LEVEL

    if baseline_state is not None and candidate_state is not None:
        state_diffs = compute_state_diffs(baseline_state, candidate_state)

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
        paired_stats = compute_paired_stats(base_by_id, cand_by_id, ci_level=ci_level, tolerance=tolerance)

        for example_id in sorted(set(base_by_id) & set(cand_by_id)):
            base_item = base_by_id[example_id]
            cand_item = cand_by_id[example_id]
            if base_item.passed == cand_item.passed:
                continue
            if base_item.passed and not cand_item.passed:
                flips.append(
                    FlippedCase(
                        example_id=example_id,
                        direction="PASS -> FAIL",
                        baseline_score=base_item.score,
                        candidate_score=cand_item.score,
                        first_failure_stage=cand_item.first_failure_stage,
                        note=_failure_note(cand_item),
                    )
                )
            else:
                flips.append(
                    FlippedCase(
                        example_id=example_id,
                        direction="FAIL -> PASS",
                        baseline_score=base_item.score,
                        candidate_score=cand_item.score,
                        first_failure_stage=base_item.first_failure_stage,
                        note=_failure_note(base_item),
                    )
                )

        flips.sort(key=lambda item: (0 if item.direction == "PASS -> FAIL" else 1, item.example_id))

    budget_checks, sig_warnings = apply_significance_gate(
        budget_checks,
        budgets,
        paired_stats,
        has_baseline=baseline_report is not None,
    )
    report_warnings.extend(sig_warnings)

    slice_summaries = compute_slice_summaries(candidate_report.examples)
    slices_by_tag = {item.tag: item for item in slice_summaries}
    for tag, min_acc in sorted(budgets.tag_min_accuracy.items()):
        slice_item = slices_by_tag.get(tag)
        if slice_item is None:
            budget_checks.append(
                BudgetCheckResult(
                    name=f"tag_min_accuracy:{tag}",
                    status="SKIPPED",
                    actual=None,
                    threshold=min_acc,
                    message=f"No evaluated examples carry tag '{tag}'.",
                )
            )
            continue
        passed_tag = slice_item.accuracy + FLOAT_EPSILON >= min_acc
        op = ">=" if passed_tag else "<"
        budget_checks.append(
            BudgetCheckResult(
                name=f"tag_min_accuracy:{tag}",
                status="PASS" if passed_tag else "FAIL",
                actual=slice_item.accuracy,
                threshold=min_acc,
                message=f"tag '{tag}' accuracy {slice_item.accuracy:.4f} {op} {min_acc:.4f} (n={slice_item.total_examples})",
            )
        )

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
        paired_stats=paired_stats,
        state_diffs=state_diffs,
        slice_summaries=slice_summaries,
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
        raw_savings = base_cost - new_cost
        savings_usd: float | None = raw_savings
        savings_pct: float | None = (raw_savings / base_cost) * 100.0 if base_cost > FLOAT_EPSILON else None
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

    if report.paired_stats is not None:
        ps = report.paired_stats
        ci_pct = _format_ci_pct(ps.ci_level)
        lines.extend(
            [
                "### Statistical Significance",
                "",
                f"- **Paired examples:** {ps.paired_examples} (`PASS -> FAIL`: {ps.pass_to_fail}, `FAIL -> PASS`: {ps.fail_to_pass})",
                f"- **Mean score delta ({ci_pct} bootstrap CI):** {ps.mean_score_delta:+.4f} `[{ps.ci_low:+.4f}, {ps.ci_high:+.4f}]`",
                f"- **McNemar exact p-value (two-sided):** {ps.mcnemar_p_value:.4f}",
                "",
            ]
        )

    if report.slice_summaries:
        lines.extend(
            [
                "### Slice Metrics (by Tag)",
                "",
                "| Tag | Count | Accuracy | Pass Rate |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for sl in report.slice_summaries:
            lines.append(
                f"| {_md_code(sl.tag)} | {sl.total_examples} | {sl.accuracy:.4f} | {sl.pass_rate:.4f} |"
            )
        lines.append("")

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

    if report.state_diffs:
        lines.append("### Prompt & Demo Changes")
        lines.append("")
        for diff in report.state_diffs:
            lines.append(
                f"<details><summary><code>{_md_cell(diff.predictor)}</code> "
                f"(demos: {diff.baseline_demo_count} -&gt; {diff.candidate_demo_count})</summary>"
            )
            lines.append("")
            if diff.instructions_diff:
                lines.append(_md_fenced_diff(diff.instructions_diff))
                lines.append("")
            if diff.demos_diff:
                lines.append(_md_fenced_diff(diff.demos_diff))
                lines.append("")
            lines.append("</details>")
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


def render_diff_terminal(
    report: DiffReport,
    console: Console,
    *,
    include_warnings: bool = True,
) -> None:
    status_style = "bold green" if report.passed else "bold red"
    status_text = "PASS" if report.passed else "FAIL"
    console.print(
        f"dspy-gate [{status_style}]{status_text}[/{status_style}] — "
        f"project={escape(report.project)} candidate={escape(report.candidate_id or 'workspace')}"
    )
    if include_warnings:
        for warning in report.warnings:
            console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")

    base = report.baseline_summary
    cand = report.candidate_summary
    compact = console.width < 80
    metrics = Table(title="Summary Metrics", expand=compact)
    metrics.add_column("Metric")
    if compact:
        metrics.add_column("Baseline -> Candidate", overflow="fold")
        for label, baseline_value, candidate_value in (
            ("Accuracy", _fmt_float(base.accuracy if base else None), _fmt_float(cand.accuracy)),
            ("Pass Rate", _fmt_float(base.pass_rate if base else None), _fmt_float(cand.pass_rate)),
            (
                "P95 Latency",
                _fmt_float(base.p95_latency_ms if base else None, 1),
                _fmt_float(cand.p95_latency_ms, 1),
            ),
            (
                "Cost / 1k",
                _fmt_cost(base.est_cost_per_1k_usd if base else None),
                _fmt_cost(cand.est_cost_per_1k_usd),
            ),
        ):
            metrics.add_row(label, f"{baseline_value} -> {candidate_value}")
    else:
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

    if report.paired_stats is not None:
        ps = report.paired_stats
        ci_pct = _format_ci_pct(ps.ci_level)
        console.print(
            f"Paired ({ps.paired_examples}): delta {ps.mean_score_delta:+.4f} "
            f"{ci_pct} CI [{ps.ci_low:+.4f}, {ps.ci_high:+.4f}] | "
            f"flips {ps.pass_to_fail} regressed/{ps.fail_to_pass} improved | McNemar p={ps.mcnemar_p_value:.4f}"
        )

    if report.slice_summaries:
        slice_table = Table(title="Slice Metrics (by Tag)", expand=compact)
        slice_table.add_column("Tag")
        if compact:
            slice_table.add_column("Count / Accuracy / Pass Rate", overflow="fold")
        else:
            slice_table.add_column("Count", justify="right")
            slice_table.add_column("Accuracy", justify="right")
            slice_table.add_column("Pass Rate", justify="right")
        for sl in report.slice_summaries:
            if compact:
                slice_table.add_row(
                    escape(sl.tag),
                    f"{sl.total_examples} / {sl.accuracy:.4f} / {sl.pass_rate:.4f}",
                )
            else:
                slice_table.add_row(
                    escape(sl.tag),
                    str(sl.total_examples),
                    f"{sl.accuracy:.4f}",
                    f"{sl.pass_rate:.4f}",
                )
        console.print(slice_table)

    if report.flips:
        flips_table = Table(title=f"Flipped Cases ({len(report.flips)})", expand=compact)
        if compact:
            flips_table.add_column("Case", overflow="fold")
            flips_table.add_column("First Failure", overflow="fold")
        else:
            flips_table.add_column("ID")
            flips_table.add_column("Change")
            flips_table.add_column("First Failure")
        for flip in report.flips[:MAX_DISPLAY_FLIPS]:
            if compact:
                flips_table.add_row(
                    f"{escape(flip.example_id)} ({escape(flip.direction)})",
                    escape(flip.first_failure_stage or "N/A"),
                )
            else:
                flips_table.add_row(
                    escape(flip.example_id),
                    escape(flip.direction),
                    escape(flip.first_failure_stage or "N/A"),
                )
        console.print(flips_table)
        remainder = len(report.flips) - MAX_DISPLAY_FLIPS
        if remainder > 0:
            console.print(f"...and {remainder} more flipped case(s).")

    if report.state_diffs:
        console.print(f"\n[bold]Prompt & Demo Changes ({len(report.state_diffs)})[/bold]")
        for diff in report.state_diffs:
            console.print(
                f"  {escape(diff.predictor)} (demos: {diff.baseline_demo_count} -> {diff.candidate_demo_count})"
            )
            if diff.instructions_diff:
                console.print(diff.instructions_diff, markup=False)
            if diff.demos_diff:
                console.print(diff.demos_diff, markup=False)


def render_migration_terminal(report: MigrationReport, console: Console) -> None:
    compact = console.width < 100
    table = Table(title=f"Model Migration -> {escape(report.target_model)}", expand=compact)
    if compact:
        table.add_column("Stage / Model", overflow="fold")
        table.add_column("Accuracy / Pass", justify="right")
        table.add_column("P95 / Cost", justify="right")
    else:
        table.add_column("Stage")
        table.add_column("Model")
        table.add_column("Accuracy", justify="right")
        table.add_column("Pass Rate", justify="right")
        table.add_column("P95 (ms)", justify="right")
        table.add_column("Cost / 1k", justify="right")
    for row in report.rows:
        s = row.summary
        if compact:
            table.add_row(
                f"{escape(row.label)}\n{escape(row.model)}",
                f"{_fmt_float(s.accuracy)} / {_fmt_float(s.pass_rate)}",
                f"{_fmt_float(s.p95_latency_ms, 1)} / {_fmt_cost(s.est_cost_per_1k_usd)}",
            )
        else:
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
