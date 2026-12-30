import importlib.metadata
import io
import json
import platform
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

try:
    from click.exceptions import Exit as _ClickExit
except ImportError:  # Typer 0.30+ no longer depends on click.
    _EXIT_EXCEPTIONS: tuple[type[BaseException], ...] = (typer.Exit,)
else:
    _EXIT_EXCEPTIONS = (typer.Exit, _ClickExit)

from dspy_gate.artifacts import ArtifactStore
from dspy_gate.attribution import warn_unmatched_stage_metrics
from dspy_gate.config import GateConfig, ModelConfig, load_config
from dspy_gate.loader import (
    is_file_spec,
    load_dataset_splits,
    load_metric,
    load_pipeline_factory,
    parse_symbol_spec,
    select_eval_subset,
)
from dspy_gate.models import (
    EXIT_ERROR,
    EXIT_GATE_FAILED,
    EXIT_PASS,
    FLOAT_EPSILON,
    ArtifactError,
    ArtifactManifest,
    ConfigError,
    DiffReport,
    DspyGateError,
    EvalReport,
)
from dspy_gate.optimizers import OptimizeContext, OptimizeResult, run_optimizer
from dspy_gate.reporter import (
    apply_significance_gate,
    build_diff_report,
    build_migration_report,
    compute_paired_stats,
    render_diff_markdown,
    render_diff_terminal,
    render_migration_markdown,
    render_migration_terminal,
    slice_eval_report,
)
from dspy_gate.runner import evaluate_budgets, evaluate_pipeline
from dspy_gate.utils import (
    compute_dataset_hash,
    compute_pipeline_fingerprint,
    default_lm_factory,
    generate_compile_id,
    get_git_sha,
    sha256_file,
    utc_now_iso,
)

app = typer.Typer(add_completion=False, help="CI/CD regression gating and model migration for DSPy pipelines.")
stdout_console = Console()
stderr_console = Console(stderr=True)
_quiet_mode = False
_json_logs = False

_REFLECTION_OPTIMIZERS = frozenset({"miprov2", "gepa", "auto"})

_STARTER_GATE_YAML = """project: my-dspy-project
pipeline: pipeline.py:Pipeline
dataset: dataset.jsonl

model:
  name: openai/gpt-4o-mini
  temperature: 0.0
  # Optional token pricing (USD per 1M tokens) required for cost budgets.
  # input_cost_per_1m: 0.15
  # output_cost_per_1m: 0.60

metrics:
  primary: metrics.py:score
  pass_threshold: 1.0
  signatures: {}

budgets:
  min_accuracy: 0.80
  max_accuracy_drop: 0.03
  # max_p95_latency_ms: 2500
  # max_avg_cost_usd_per_1k: 0.50

execution:
  use_cache: false
  max_errors: 0

artifacts_dir: .dspy_gate/artifacts
baseline_id: null
"""


@app.callback()
def main_callback(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", help="Show full tracebacks on unexpected errors."),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress routine output; errors remain visible."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable terminal colors."),
    json_logs: bool = typer.Option(False, "--json-logs", help="Write warnings and errors as JSON lines."),
) -> None:
    global stdout_console, stderr_console, _quiet_mode, _json_logs
    _quiet_mode = quiet
    _json_logs = json_logs
    stdout_console = Console(file=io.StringIO() if quiet else sys.stdout, no_color=no_color)
    stderr_console = Console(stderr=True, no_color=no_color, soft_wrap=json_logs)
    ctx.obj = {"verbose": verbose, "quiet": quiet, "json_logs": json_logs}


def _log(level: str, message: str) -> None:
    if level == "warning" and _quiet_mode:
        return
    if _json_logs:
        stderr_console.print(json.dumps({"level": level, "message": message}), markup=False)
    elif level == "error":
        stderr_console.print(f"[bold red]Error:[/bold red] {escape(message)}")
    elif level == "unexpected":
        stderr_console.print(f"[bold red]Unexpected error:[/bold red] {escape(message)}")
    else:
        stderr_console.print(f"[yellow]Warning:[/yellow] {escape(message)}")
def _run_guarded(ctx: typer.Context, action: Callable[[], int]) -> None:
    verbose = bool((ctx.obj or {}).get("verbose", False))
    try:
        exit_code = action()
    except _EXIT_EXCEPTIONS:
        raise
    except DspyGateError as exc:
        _log("error", str(exc))
        raise typer.Exit(EXIT_ERROR) from exc
    except Exception as exc:
        _log("unexpected", f"{type(exc).__name__}: {exc}")
        if verbose:
            if _json_logs:
                _log("debug", traceback.format_exc())
            else:
                stderr_console.print(traceback.format_exc(), markup=False)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(exit_code)


def _store_for(config: GateConfig) -> ArtifactStore:
    return ArtifactStore(config.resolve_output_path(config.artifacts_dir), config.baseline_pointer_path)


def _evaluate_with_progress(
    module: Any,
    records: list[Any],
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    model_cfg: ModelConfig,
    **kwargs: Any,
) -> tuple[EvalReport, list[str]]:
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=stderr_console,
        transient=True,
        disable=not stderr_console.is_terminal or _json_logs or _quiet_mode,
    ) as progress:
        task_id = progress.add_task("Evaluating examples", total=len(records))

        def update(completed: int, total: int) -> None:
            progress.update(task_id, total=total, completed=completed)

        return evaluate_pipeline(
            module,
            records,
            primary_metric,
            stage_metrics,
            model_cfg,
            progress_callback=update,
            **kwargs,
        )


def _render_diff_terminal(report: DiffReport) -> None:
    if _json_logs:
        for warning in report.warnings:
            _log("warning", warning)
    render_diff_terminal(report, stdout_console, include_warnings=not _json_logs)


def _resolve_baseline_id(store: ArtifactStore, config: GateConfig, cli_baseline: str | None) -> str | None:
    if cli_baseline is not None:
        return store.validate_compile_id(cli_baseline)
    if config.baseline_id is not None:
        return store.validate_compile_id(config.baseline_id)
    return store.get_baseline_id()


def _resolve_use_cache(use_cache_flag: bool | None, config: GateConfig) -> bool:
    return config.execution.use_cache if use_cache_flag is None else use_cache_flag


def _warn(message: str) -> None:
    _log("warning", message)


def _warn_if_baseline_pinned(config: GateConfig) -> None:
    if config.baseline_id is not None:
        _warn(f"gate.yaml pins baseline_id='{config.baseline_id}', which overrides baseline.json during check.")


def _build_reflection_lm(
    cli_reflection_model: str | None,
    config: GateConfig,
    optimizer: str,
    use_cache: bool,
) -> tuple[Any | None, str | None]:
    if optimizer not in _REFLECTION_OPTIMIZERS and cli_reflection_model is None:
        return None, None
    if cli_reflection_model is not None:
        try:
            refl_cfg = ModelConfig(name=cli_reflection_model, temperature=None)
        except ValidationError as exc:
            raise ConfigError(f"Invalid --reflection-model: {exc}") from exc
        return default_lm_factory(refl_cfg, use_cache), refl_cfg.name
    if config.optimizers.reflection_model is not None:
        raw_refl = config.optimizers.reflection_model
        refl_cfg = ModelConfig(name=raw_refl, temperature=None) if isinstance(raw_refl, str) else raw_refl
        return default_lm_factory(refl_cfg, use_cache), refl_cfg.name
    return None, None


def _load_stage_metrics(config: GateConfig) -> dict[str, Callable[..., Any]]:
    return {name: load_metric(spec, config.base_dir) for name, spec in config.metrics.signatures.items()}


def _warn_unmatched(module: Any, stage_metrics: dict[str, Callable[..., Any]]) -> None:
    unmatched = warn_unmatched_stage_metrics(module, stage_metrics)
    if unmatched:
        _warn(f"Stage metric(s) did not match any predictor: {', '.join(unmatched)}")


def _pipeline_file_hash(config: GateConfig) -> str | None:
    target, _symbol = parse_symbol_spec(config.pipeline)
    if not is_file_spec(target):
        return None
    return sha256_file(config.resolve_path(target))


def _build_manifest(
    *,
    compile_id: str,
    config: GateConfig,
    model_cfg: ModelConfig,
    optimizer_name: str,
    requested_optimizer: str,
    reflection_model_name: str | None,
    dataset_hash: str,
    pipeline_fingerprint: str,
    eval_report: EvalReport,
) -> ArtifactManifest:
    return ArtifactManifest(
        compile_id=compile_id,
        created_at=utc_now_iso(),
        git_sha=get_git_sha(config.base_dir),
        project=config.project,
        model=model_cfg.name,
        temperature=model_cfg.temperature,
        max_tokens=model_cfg.max_tokens,
        input_cost_per_1m=model_cfg.input_cost_per_1m,
        output_cost_per_1m=model_cfg.output_cost_per_1m,
        optimizer=optimizer_name,
        requested_optimizer=requested_optimizer,
        reflection_model=reflection_model_name,
        pass_threshold=config.metrics.pass_threshold,
        dspy_version=importlib.metadata.version("dspy"),
        python_version=platform.python_version(),
        config_hash=config.config_hash(),
        dataset_hash=dataset_hash,
        pipeline_hash=_pipeline_file_hash(config),
        pipeline_fingerprint=pipeline_fingerprint,
        metrics_summary=eval_report.summary,
    )


def _write_text(path: Path, content: str, allowed_roots: tuple[Path, ...] = ()) -> None:
    if path.is_symlink():
        raise ConfigError(f"Output path must not be a symlink: {path}")
    resolved = path.resolve()
    if allowed_roots:
        roots = [root.resolve() for root in allowed_roots]
        if not any(resolved.is_relative_to(root) for root in roots):
            allowed = ", ".join(str(root) for root in roots)
            raise ConfigError(f"Output path '{path}' escapes allowed directories ({allowed})")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content, encoding="utf-8")


def _resolve_budgets(config: GateConfig, min_confidence: float | None):
    if min_confidence is None:
        return config.budgets
    if not 0.5 < min_confidence < 1.0:
        raise ConfigError(f"--min-confidence must be between 0.5 and 1.0 (exclusive), got {min_confidence}.")
    return config.budgets.model_copy(update={"min_confidence": min_confidence})


def _print_optimizer_notes(opt_result: OptimizeResult) -> None:
    for warning in opt_result.warnings:
        _warn(warning)
    for name, reason in opt_result.skipped_optimizers.items():
        _log("warning", f"Skipped {name}: {reason}")
    if not opt_result.candidates_tried:
        return
    compact = stdout_console.width < 100
    table = Table(
        title=f"Auto Shootout ({escape(opt_result.selection_split or 'val')})",
        expand=compact,
    )
    if compact:
        table.add_column("Optimizer")
        table.add_column("Utility / Accuracy", justify="right")
        table.add_column("P95 / Budgets")
    else:
        table.add_column("Optimizer")
        table.add_column("Utility", justify="right")
        table.add_column("Accuracy", justify="right")
        table.add_column("P95 (ms)", justify="right")
        table.add_column("Budgets")
    for item in opt_result.candidates_tried:
        if compact:
            table.add_row(
                escape(item.optimizer),
                f"{item.utility:.4f} / {item.summary.accuracy:.4f}",
                f"{item.summary.p95_latency_ms:.1f} ms / {'PASS' if item.meets_budgets else 'FAIL'}",
            )
        else:
            table.add_row(
                escape(item.optimizer),
                f"{item.utility:.4f}",
                f"{item.summary.accuracy:.4f}",
                f"{item.summary.p95_latency_ms:.1f}",
                "PASS" if item.meets_budgets else "FAIL",
            )
    stdout_console.print(table)


@app.command()
def init(
    ctx: typer.Context,
    directory: Path = typer.Option(Path("."), "--dir", help="Target directory to scaffold."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing gate.yaml."),
) -> None:
    def _action() -> int:
        root = directory.resolve()
        root.mkdir(parents=True, exist_ok=True)
        config_path = root / "gate.yaml"
        if config_path.exists() and not force:
            raise ConfigError(f"{config_path} already exists (pass --force to overwrite).")
        config_path.write_text(_STARTER_GATE_YAML, encoding="utf-8")
        (root / ".dspy_gate" / "artifacts").mkdir(parents=True, exist_ok=True)
        stdout_console.print(f"Initialized {escape(str(config_path))} and .dspy_gate/artifacts/")
        return EXIT_PASS

    _run_guarded(ctx, _action)


@app.command("compile")
def compile_cmd(
    ctx: typer.Context,
    config_path: Path = typer.Option(Path("gate.yaml"), "--config", help="Path to gate.yaml."),
    optimizer: str = typer.Option("bootstrap", "--optimizer", help="bootstrap|miprov2|gepa|none|auto"),
    reflection_model: str | None = typer.Option(None, "--reflection-model", help="Override reflection model."),
    promote: bool = typer.Option(False, "--promote", help="Promote the compiled artifact to baseline.json."),
    use_cache: bool | None = typer.Option(None, "--use-cache/--no-use-cache", help="Override execution.use_cache."),
) -> None:
    def _action() -> int:
        config = load_config(config_path)
        effective_cache = _resolve_use_cache(use_cache, config)
        splits = load_dataset_splits(config, require_train=True)
        dataset_hash = compute_dataset_hash(splits)
        pipeline_factory = load_pipeline_factory(config.pipeline, config.base_dir)
        primary_metric = load_metric(config.metrics.primary, config.base_dir)
        stage_metrics = _load_stage_metrics(config)

        probe_module = pipeline_factory()
        _warn_unmatched(probe_module, stage_metrics)

        lm = default_lm_factory(config.model, effective_cache)
        refl_lm, refl_name = _build_reflection_lm(reflection_model, config, optimizer, effective_cache)
        opt_ctx = OptimizeContext(
            pipeline_factory=pipeline_factory,
            trainset=splits.train,
            valset=splits.val,
            primary_metric=primary_metric,
            stage_metrics=stage_metrics,
            config=config,
            model_cfg=config.model,
            lm=lm,
            reflection_lm=refl_lm,
            use_cache=effective_cache,
        )
        opt_result = run_optimizer(optimizer, opt_ctx)
        _print_optimizer_notes(opt_result)

        eval_report, eval_warnings = _evaluate_with_progress(
            opt_result.module,
            splits.eval,
            primary_metric,
            stage_metrics,
            config.model,
            dataset_hash=dataset_hash,
            pass_threshold=config.metrics.pass_threshold,
            use_cache=effective_cache,
            max_errors=config.execution.max_errors,
            max_concurrency=config.execution.max_concurrency,
            lm=lm,
        )
        for warning in eval_warnings:
            _warn(warning)

        compile_id = generate_compile_id(opt_result.optimizer_name, config.model.name)
        manifest = _build_manifest(
            compile_id=compile_id,
            config=config,
            model_cfg=config.model,
            optimizer_name=opt_result.optimizer_name,
            requested_optimizer=opt_result.requested_optimizer,
            reflection_model_name=refl_name,
            dataset_hash=dataset_hash,
            pipeline_fingerprint=compute_pipeline_fingerprint(opt_result.module),
            eval_report=eval_report,
        )

        store = _store_for(config)
        store.save_artifact(opt_result.module, manifest, eval_report)
        stdout_console.print(
            f"Saved artifact [bold]{escape(compile_id)}[/bold] "
            f"(optimizer={escape(opt_result.optimizer_name)}, accuracy={eval_report.summary.accuracy:.4f}, "
            f"pass_rate={eval_report.summary.pass_rate:.4f})"
        )

        if config.budgets.min_accuracy is not None:
            if eval_report.summary.accuracy + FLOAT_EPSILON < config.budgets.min_accuracy:
                _warn(
                    f"accuracy {eval_report.summary.accuracy:.4f} is below "
                    f"min_accuracy {config.budgets.min_accuracy:.4f}."
                )

        if promote:
            store.promote_baseline(compile_id)
            stdout_console.print(f"Promoted baseline to [bold]{escape(compile_id)}[/bold]")
            _warn_if_baseline_pinned(config)

        return EXIT_PASS

    _run_guarded(ctx, _action)


@app.command()
def check(
    ctx: typer.Context,
    config_path: Path = typer.Option(Path("gate.yaml"), "--config", help="Path to gate.yaml."),
    baseline: str | None = typer.Option(None, "--baseline", help="Pinned baseline compile_id."),
    candidate: str | None = typer.Option(None, "--candidate", help="Candidate compile_id."),
    reuse_eval: bool = typer.Option(False, "--reuse-eval", help="Reuse candidate's saved eval_results.json."),
    uncompiled: bool = typer.Option(False, "--uncompiled", help="Evaluate current pipeline without saved state."),
    min_confidence: float | None = typer.Option(
        None,
        "--min-confidence",
        help="Gate regressions on paired bootstrap confidence (e.g. 0.95).",
    ),
    tag: str | None = typer.Option(None, "--tag", help="Evaluate only eval examples carrying this tag."),
    sample: float | None = typer.Option(None, "--sample", help="Deterministic eval subset fraction in (0, 1]."),
    smoke: bool = typer.Option(False, "--smoke", help="Evaluate a fast deterministic 15% smoke subset."),
    use_cache: bool | None = typer.Option(None, "--use-cache/--no-use-cache", help="Override execution.use_cache."),
    markdown_out: Path | None = typer.Option(None, "--markdown-out", help="Write Markdown diff report to path."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON diff report to path."),
) -> None:
    def _action() -> int:
        if reuse_eval and candidate is None:
            raise ConfigError("--reuse-eval requires --candidate <compile_id>.")
        if candidate is not None and uncompiled:
            raise ConfigError("--candidate and --uncompiled are mutually exclusive.")
        if smoke and sample is not None:
            raise ConfigError("--smoke and --sample are mutually exclusive.")
        subset_active = tag is not None or sample is not None or smoke
        if reuse_eval and subset_active:
            raise ConfigError("--reuse-eval cannot be combined with --tag, --sample, or --smoke.")

        config = load_config(config_path)
        effective_budgets = _resolve_budgets(config, min_confidence)
        store = _store_for(config)
        baseline_id = _resolve_baseline_id(store, config, baseline)
        cand_id = store.validate_compile_id(candidate) if candidate is not None else None
        baseline_report = store.load_eval_report(baseline_id) if baseline_id is not None else None
        baseline_model = baseline_report.model if baseline_report is not None else None
        baseline_state = (
            store.load_state_dict(baseline_id)
            if baseline_id is not None and cand_id is not None
            else None
        )
        candidate_state = (
            store.load_state_dict(cand_id)
            if baseline_id is not None and cand_id is not None
            else None
        )

        runtime_warnings: list[str] = []
        if cand_id is not None and reuse_eval:
            if use_cache is not None:
                runtime_warnings.append("--use-cache/--no-use-cache is ignored when --reuse-eval is set.")
            candidate_report = store.load_eval_report(cand_id)
            if abs(candidate_report.pass_threshold - config.metrics.pass_threshold) > FLOAT_EPSILON:
                runtime_warnings.append(
                    f"Candidate saved pass_threshold ({candidate_report.pass_threshold}) differs from "
                    f"gate.yaml ({config.metrics.pass_threshold})."
                )
            candidate_label = cand_id
        else:
            effective_cache = _resolve_use_cache(use_cache, config)
            splits = load_dataset_splits(config, require_train=False)
            dataset_hash = compute_dataset_hash(splits)
            eval_records = splits.eval
            if subset_active:
                eval_records = select_eval_subset(
                    splits.eval,
                    tag=tag,
                    sample=sample,
                    smoke=smoke,
                    seed=config.split.seed,
                )
                runtime_warnings.append(
                    f"Subset evaluation active ({len(eval_records)}/{len(splits.eval)} eval examples); "
                    "comparing baseline on matching example IDs."
                )
            pipeline_factory = load_pipeline_factory(config.pipeline, config.base_dir)
            primary_metric = load_metric(config.metrics.primary, config.base_dir)
            stage_metrics = _load_stage_metrics(config)

            module = pipeline_factory()
            _warn_unmatched(module, stage_metrics)
            fingerprint = compute_pipeline_fingerprint(module)

            if cand_id is not None:
                store.load_module_state(module, cand_id, expected_fingerprint=fingerprint)
                candidate_label = cand_id
            elif uncompiled:
                candidate_label = "workspace (uncompiled)"
            elif baseline_id is not None:
                store.load_module_state(module, baseline_id, expected_fingerprint=fingerprint)
                candidate_label = "workspace (baseline state)"
            else:
                candidate_label = "workspace"

            lm = default_lm_factory(config.model, effective_cache)
            candidate_report, eval_warnings = _evaluate_with_progress(
                module,
                eval_records,
                primary_metric,
                stage_metrics,
                config.model,
                dataset_hash=dataset_hash,
                pass_threshold=config.metrics.pass_threshold,
                use_cache=effective_cache,
                max_errors=config.execution.max_errors,
                max_concurrency=config.execution.max_concurrency,
                lm=lm,
            )
            runtime_warnings.extend(eval_warnings)

            if subset_active and baseline_report is not None and baseline_id is not None:
                selected_ids = {item.example_id for item in candidate_report.examples}
                base_manifest = store.load_manifest(baseline_id)
                sliced_baseline = slice_eval_report(
                    baseline_report,
                    selected_ids,
                    tag=tag.strip() if tag is not None else None,
                    input_cost_per_1m=base_manifest.input_cost_per_1m,
                    output_cost_per_1m=base_manifest.output_cost_per_1m,
                )
                if sliced_baseline.examples:
                    baseline_report = sliced_baseline
                else:
                    baseline_report = None
                    baseline_id = None
                    baseline_model = None
                    runtime_warnings.append("No baseline examples matched the selected subset; skipping baseline diff.")

        report = build_diff_report(
            config.project,
            candidate_report,
            effective_budgets,
            baseline_report=baseline_report,
            baseline_id=baseline_id,
            baseline_model=baseline_model,
            candidate_id=candidate_label,
            baseline_state=baseline_state,
            candidate_state=candidate_state,
            warnings=runtime_warnings,
        )
        _render_diff_terminal(report)
        if markdown_out is not None:
            _write_text(markdown_out, render_diff_markdown(report), (config.base_dir, Path.cwd()))
        if json_out is not None:
            _write_text(json_out, report.model_dump_json(indent=2) + "\n", (config.base_dir, Path.cwd()))

        return EXIT_PASS if report.passed else EXIT_GATE_FAILED

    _run_guarded(ctx, _action)


@app.command("diff")
def diff_artifacts(
    ctx: typer.Context,
    baseline_id: str = typer.Argument(..., help="Baseline compile_id."),
    candidate_id: str = typer.Argument(..., help="Candidate compile_id."),
    config_path: Path = typer.Option(Path("gate.yaml"), "--config", help="Path to gate.yaml."),
    min_confidence: float | None = typer.Option(
        None,
        "--min-confidence",
        help="Gate regressions on paired bootstrap confidence (e.g. 0.95).",
    ),
    show_prompts: bool = typer.Option(True, "--show-prompts/--no-show-prompts", help="Include prompt and demo diffs."),
    markdown_out: Path | None = typer.Option(None, "--markdown-out", help="Write Markdown diff report to path."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON diff report to path."),
) -> None:
    def _action() -> int:
        config = load_config(config_path)
        effective_budgets = _resolve_budgets(config, min_confidence)
        store = _store_for(config)
        safe_base = store.validate_compile_id(baseline_id)
        safe_cand = store.validate_compile_id(candidate_id)

        baseline_report = store.load_eval_report(safe_base)
        candidate_report = store.load_eval_report(safe_cand)
        baseline_state = store.load_state_dict(safe_base) if show_prompts else None
        candidate_state = store.load_state_dict(safe_cand) if show_prompts else None

        warnings: list[str] = []
        if abs(candidate_report.pass_threshold - config.metrics.pass_threshold) > FLOAT_EPSILON:
            warnings.append(
                f"Candidate saved pass_threshold ({candidate_report.pass_threshold}) differs from "
                f"gate.yaml ({config.metrics.pass_threshold})."
            )

        report = build_diff_report(
            config.project,
            candidate_report,
            effective_budgets,
            baseline_report=baseline_report,
            baseline_id=safe_base,
            baseline_model=baseline_report.model,
            candidate_id=safe_cand,
            baseline_state=baseline_state,
            candidate_state=candidate_state,
            warnings=warnings,
        )
        _render_diff_terminal(report)
        if markdown_out is not None:
            _write_text(markdown_out, render_diff_markdown(report), (config.base_dir, Path.cwd()))
        if json_out is not None:
            _write_text(json_out, report.model_dump_json(indent=2) + "\n", (config.base_dir, Path.cwd()))

        return EXIT_PASS if report.passed else EXIT_GATE_FAILED

    _run_guarded(ctx, _action)


@app.command()
def migrate(
    ctx: typer.Context,
    config_path: Path = typer.Option(Path("gate.yaml"), "--config", help="Path to gate.yaml."),
    to_model: str = typer.Option(..., "--to", help="Target model identifier."),
    baseline: str | None = typer.Option(None, "--baseline", help="Baseline compile_id to migrate from."),
    optimizer: str = typer.Option("bootstrap", "--optimizer", help="bootstrap|miprov2|gepa|none|auto"),
    to_temperature: float | None = typer.Option(None, "--to-temperature", help="Target model temperature."),
    to_no_temperature: bool = typer.Option(False, "--to-no-temperature", help="Omit temperature for reasoning models."),
    to_max_tokens: int | None = typer.Option(None, "--to-max-tokens", help="Target model max_tokens."),
    to_input_cost: float | None = typer.Option(None, "--to-input-cost", help="Target input cost per 1M tokens."),
    to_output_cost: float | None = typer.Option(None, "--to-output-cost", help="Target output cost per 1M tokens."),
    reflection_model: str | None = typer.Option(None, "--reflection-model", help="Override reflection model."),
    promote: bool = typer.Option(False, "--promote", help="Promote new artifact if budgets pass."),
    force_promote: bool = typer.Option(False, "--force-promote", help="Promote even if budgets fail or pricing is absent."),
    use_cache: bool | None = typer.Option(None, "--use-cache/--no-use-cache", help="Override execution.use_cache."),
    markdown_out: Path | None = typer.Option(None, "--markdown-out", help="Write Markdown migration report to path."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON migration report to path."),
) -> None:
    def _action() -> int:
        if to_temperature is not None and to_no_temperature:
            raise ConfigError("--to-temperature and --to-no-temperature are mutually exclusive.")
        if (to_input_cost is None) != (to_output_cost is None):
            raise ConfigError("--to-input-cost and --to-output-cost must both be provided together.")

        config = load_config(config_path)
        target_temp = None if to_no_temperature else (
            to_temperature if to_temperature is not None else config.model.temperature
        )
        try:
            target_model_cfg = ModelConfig(
                name=to_model,
                temperature=target_temp,
                max_tokens=to_max_tokens if to_max_tokens is not None else config.model.max_tokens,
                input_cost_per_1m=to_input_cost,
                output_cost_per_1m=to_output_cost,
            )
        except ValidationError as exc:
            raise ConfigError(f"Invalid target model settings: {exc}") from exc

        has_target_pricing = to_input_cost is not None and to_output_cost is not None
        if promote and not force_promote and config.budgets.max_avg_cost_usd_per_1k is not None and not has_target_pricing:
            raise ConfigError(
                "Cannot gate --promote on max_avg_cost_usd_per_1k without --to-input-cost and --to-output-cost "
                "(or pass --force-promote)."
            )

        store = _store_for(config)
        baseline_id = _resolve_baseline_id(store, config, baseline)
        if baseline_id is None:
            raise ArtifactError("No baseline artifact found. Run 'dspy-gate compile --promote' first.")

        baseline_manifest = store.load_manifest(baseline_id)
        baseline_summary = baseline_manifest.metrics_summary

        effective_cache = _resolve_use_cache(use_cache, config)
        splits = load_dataset_splits(config, require_train=True)
        dataset_hash = compute_dataset_hash(splits)
        if baseline_manifest.dataset_hash != dataset_hash:
            _warn("Baseline artifact was evaluated on a different dataset (dataset_hash differs).")
        if abs(baseline_manifest.pass_threshold - config.metrics.pass_threshold) > FLOAT_EPSILON:
            _warn(
                f"Baseline pass_threshold ({baseline_manifest.pass_threshold}) differs from "
                f"gate.yaml ({config.metrics.pass_threshold})."
            )

        pipeline_factory = load_pipeline_factory(config.pipeline, config.base_dir)
        primary_metric = load_metric(config.metrics.primary, config.base_dir)
        stage_metrics = _load_stage_metrics(config)

        base_module = pipeline_factory()
        _warn_unmatched(base_module, stage_metrics)
        store.load_module_state(
            base_module,
            baseline_id,
            expected_fingerprint=compute_pipeline_fingerprint(base_module),
        )

        target_lm = default_lm_factory(target_model_cfg, effective_cache)
        baseline_on_new_report, step_a_warnings = _evaluate_with_progress(
            base_module,
            splits.eval,
            primary_metric,
            stage_metrics,
            target_model_cfg,
            dataset_hash=dataset_hash,
            pass_threshold=config.metrics.pass_threshold,
            use_cache=effective_cache,
            max_errors=config.execution.max_errors,
            max_concurrency=config.execution.max_concurrency,
            lm=target_lm,
        )
        for warning in step_a_warnings:
            _warn(warning)

        refl_lm, refl_name = _build_reflection_lm(reflection_model, config, optimizer, effective_cache)
        opt_ctx = OptimizeContext(
            pipeline_factory=pipeline_factory,
            trainset=splits.train,
            valset=splits.val,
            primary_metric=primary_metric,
            stage_metrics=stage_metrics,
            config=config,
            model_cfg=target_model_cfg,
            lm=target_lm,
            reflection_lm=refl_lm,
            use_cache=effective_cache,
        )
        opt_result = run_optimizer(optimizer, opt_ctx)
        _print_optimizer_notes(opt_result)

        recompiled_report, step_b_warnings = _evaluate_with_progress(
            opt_result.module,
            splits.eval,
            primary_metric,
            stage_metrics,
            target_model_cfg,
            dataset_hash=dataset_hash,
            pass_threshold=config.metrics.pass_threshold,
            use_cache=effective_cache,
            max_errors=config.execution.max_errors,
            max_concurrency=config.execution.max_concurrency,
            lm=target_lm,
        )
        for warning in step_b_warnings:
            _warn(warning)

        new_compile_id = generate_compile_id(opt_result.optimizer_name, target_model_cfg.name)
        manifest = _build_manifest(
            compile_id=new_compile_id,
            config=config,
            model_cfg=target_model_cfg,
            optimizer_name=opt_result.optimizer_name,
            requested_optimizer=opt_result.requested_optimizer,
            reflection_model_name=refl_name,
            dataset_hash=dataset_hash,
            pipeline_fingerprint=compute_pipeline_fingerprint(opt_result.module),
            eval_report=recompiled_report,
        )
        store.save_artifact(opt_result.module, manifest, recompiled_report)

        budget_checks = []
        promoted = False
        blocked_by_budgets = False
        if promote or force_promote:
            skip_cost = force_promote and not has_target_pricing and config.budgets.max_avg_cost_usd_per_1k is not None
            budget_checks = evaluate_budgets(
                recompiled_report.summary,
                config.budgets,
                baseline=baseline_summary,
                skip_cost_check=skip_cost,
            )
            if config.budgets.min_confidence is not None:
                baseline_report = store.load_eval_report(baseline_id)
                paired_stats = compute_paired_stats(
                    {item.example_id: item for item in baseline_report.examples},
                    {item.example_id: item for item in recompiled_report.examples},
                    ci_level=config.budgets.min_confidence,
                    tolerance=config.budgets.max_accuracy_drop or 0.0,
                )
                budget_checks, sig_warnings = apply_significance_gate(
                    budget_checks,
                    config.budgets,
                    paired_stats,
                    has_baseline=True,
                )
                for warning in sig_warnings:
                    _warn(warning)
            budgets_ok = all(check.status != "FAIL" for check in budget_checks)
            if budgets_ok or force_promote:
                if not budgets_ok:
                    _warn("Promoting artifact despite failing budgets due to --force-promote.")
                store.promote_baseline(new_compile_id)
                promoted = True
                _warn_if_baseline_pinned(config)
            else:
                blocked_by_budgets = True

        report = build_migration_report(
            project=config.project,
            baseline_id=baseline_id,
            baseline_model=baseline_manifest.model,
            baseline_summary=baseline_summary,
            target_model=target_model_cfg.name,
            optimizer_name=opt_result.optimizer_name,
            requested_optimizer=opt_result.requested_optimizer,
            baseline_on_new_summary=baseline_on_new_report.summary,
            recompiled_summary=recompiled_report.summary,
            recompiled_compile_id=new_compile_id,
            budget_checks=budget_checks,
            promoted=promoted,
        )
        render_migration_terminal(report, stdout_console)
        if markdown_out is not None:
            _write_text(markdown_out, render_migration_markdown(report), (config.base_dir, Path.cwd()))
        if json_out is not None:
            _write_text(json_out, report.model_dump_json(indent=2) + "\n", (config.base_dir, Path.cwd()))

        return EXIT_GATE_FAILED if blocked_by_budgets else EXIT_PASS

    _run_guarded(ctx, _action)
