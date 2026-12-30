import json
from io import StringIO
from pathlib import Path
import subprocess
import sys

from rich.console import Console
from typer.testing import CliRunner

import dspy_gate.cli as cli
from dspy_gate.cli import app
from dspy_gate.models import DiffReport, EXIT_ERROR, EXIT_GATE_FAILED, EXIT_PASS, MetricsSummary
from conftest import FakeLM, format_fields

runner = CliRunner()


def _scaffold_project(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    (tmp_path / "pipeline.py").write_text(
        "import dspy\n"
        "class TriageSig(dspy.Signature):\n"
        "    alert_text: str = dspy.InputField()\n"
        "    severity: str = dspy.OutputField()\n"
        "class TriagePipeline(dspy.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.classify = dspy.Predict(TriageSig)\n"
        "    def forward(self, alert_text: str):\n"
        "        return self.classify(alert_text=alert_text)\n",
        encoding="utf-8",
    )
    (tmp_path / "metrics.py").write_text(
        "def score(gold, pred, trace=None):\n"
        "    return 1.0 if gold.severity == pred.severity else 0.0\n"
        "def check_sev(gold, pred):\n"
        "    return 1.0 if gold.severity == pred.severity else 0.0\n",
        encoding="utf-8",
    )
    rows = [
        {"id": f"t{i}", "inputs": {"alert_text": f"train-{i}"}, "expected": {"severity": "P1"}, "split": "train"}
        for i in range(4)
    ] + [
        {"id": f"e{i}", "inputs": {"alert_text": f"eval-{i}"}, "expected": {"severity": "P1"}, "split": "eval"}
        for i in range(4)
    ]
    (tmp_path / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "gate.yaml"
    cfg_path.write_text(
        "project: cli-demo\n"
        "pipeline: pipeline.py:TriagePipeline\n"
        "dataset: dataset.jsonl\n"
        "model:\n"
        "  name: openai/gpt-4o\n"
        "  input_cost_per_1m: 1.0\n"
        "  output_cost_per_1m: 2.0\n"
        "metrics:\n"
        "  primary: metrics.py:score\n"
        "  signatures:\n"
        "    classify: metrics.py:check_sev\n"
        "budgets:\n"
        "  min_accuracy: 0.75\n"
        "  max_accuracy_drop: 0.10\n"
        "  max_avg_cost_usd_per_1k: 0.50\n",
        encoding="utf-8",
    )
    return cfg_path, {r["inputs"]["alert_text"]: r["expected"]["severity"] for r in rows}


def test_cli_init_and_force(tmp_path: Path) -> None:
    first = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert first.exit_code == EXIT_PASS
    assert (tmp_path / "gate.yaml").is_file()
    assert (tmp_path / ".dspy_gate" / "artifacts").is_dir()

    second = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert second.exit_code == EXIT_ERROR

    forced = runner.invoke(app, ["init", "--dir", str(tmp_path), "--force"])
    assert forced.exit_code == EXIT_PASS


def test_cli_quiet_and_json_logs(tmp_path: Path) -> None:
    quiet_dir = tmp_path / "quiet"
    quiet = runner.invoke(app, ["--quiet", "init", "--dir", str(quiet_dir)])
    assert quiet.exit_code == EXIT_PASS
    assert quiet.output == ""
    assert (quiet_dir / "gate.yaml").is_file()

    failed = runner.invoke(app, ["--json-logs", "compile", "--config", str(tmp_path / "missing.yaml")])
    assert failed.exit_code == EXIT_ERROR
    log_entry = json.loads(failed.output.strip().splitlines()[-1])
    assert log_entry["level"] == "error"
    assert "Config file not found" in log_entry["message"]

    no_color = runner.invoke(app, ["--no-color", "compile", "--config", str(tmp_path / "missing.yaml")])
    assert no_color.exit_code == EXIT_ERROR
    assert "\x1b[" not in no_color.output


def test_json_logs_include_diff_report_warnings(monkeypatch) -> None:
    summary = MetricsSummary(
        total_examples=1,
        passed_examples=1,
        error_examples=0,
        accuracy=1.0,
        pass_rate=1.0,
        p50_latency_ms=10.0,
        p95_latency_ms=10.0,
        usage_coverage=1.0,
    )
    report = DiffReport(
        project="demo",
        candidate_model="model",
        candidate_summary=summary,
        budget_checks=[],
        flips=[],
        stage_failure_counts={},
        warnings=["candidate model differs"],
        passed=True,
    )
    stdout = StringIO()
    stderr = StringIO()
    monkeypatch.setattr(cli, "stdout_console", Console(file=stdout, force_terminal=False))
    monkeypatch.setattr(cli, "stderr_console", Console(file=stderr, force_terminal=False))
    monkeypatch.setattr(cli, "_json_logs", True)
    monkeypatch.setattr(cli, "_quiet_mode", False)

    cli._render_diff_terminal(report)

    assert "candidate model differs" not in stdout.getvalue()
    log_entry = json.loads(stderr.getvalue())
    assert log_entry == {"level": "warning", "message": "candidate model differs"}


def test_cli_compile_check_pass_fail_and_reuse_eval(tmp_path: Path, monkeypatch) -> None:
    cfg_path, _ = _scaffold_project(tmp_path)

    good_lm = FakeLM(lambda _r, _t: format_fields(severity="P1"), model="openai/gpt-4o", input_tokens=100, output_tokens=50)
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda cfg, cache: good_lm)

    comp = runner.invoke(app, ["compile", "--config", str(cfg_path), "--optimizer", "none", "--promote"])
    assert comp.exit_code == EXIT_PASS, comp.output
    baseline_id = json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"]

    md_pass = tmp_path / "reports" / "pass.md"
    ok = runner.invoke(app, ["check", "--config", str(cfg_path), "--markdown-out", str(md_pass)])
    assert ok.exit_code == EXIT_PASS, ok.output
    assert "PASS" in md_pass.read_text(encoding="utf-8")

    # Inject regression: wrong severity on every eval alert -> exit code 1 (not swallowed to 2).
    bad_lm = FakeLM(lambda _r, _t: format_fields(severity="P4"), model="openai/gpt-4o", input_tokens=100, output_tokens=50)
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda cfg, cache: bad_lm)
    md_fail = tmp_path / "reports" / "fail.md"
    regressed = runner.invoke(app, ["check", "--config", str(cfg_path), "--markdown-out", str(md_fail)])
    assert regressed.exit_code == EXIT_GATE_FAILED, regressed.output
    fail_text = md_fail.read_text(encoding="utf-8")
    assert "FAIL" in fail_text and "PASS -> FAIL" in fail_text and "classify" in fail_text

    reused = runner.invoke(
        app,
        ["check", "--config", str(cfg_path), "--candidate", baseline_id, "--reuse-eval"],
    )
    assert reused.exit_code == EXIT_PASS, reused.output

    sig_fail = runner.invoke(
        app,
        ["check", "--config", str(cfg_path), "--min-confidence", "0.95", "--markdown-out", str(md_fail)],
    )
    assert sig_fail.exit_code == EXIT_GATE_FAILED, sig_fail.output
    sig_text = md_fail.read_text(encoding="utf-8")
    assert "significant_regression" in sig_text and "### Statistical Significance" in sig_text


def test_cli_flag_errors_and_uncaught_exception_exit_2(tmp_path: Path, monkeypatch) -> None:
    cfg_path, _ = _scaffold_project(tmp_path)

    res1 = runner.invoke(app, ["check", "--config", str(cfg_path), "--reuse-eval"])
    assert res1.exit_code == EXIT_ERROR

    res2 = runner.invoke(app, ["check", "--config", str(cfg_path), "--candidate", "a", "--uncompiled"])
    assert res2.exit_code == EXIT_ERROR

    bad_conf = runner.invoke(app, ["check", "--config", str(cfg_path), "--min-confidence", "1.0"])
    assert bad_conf.exit_code == EXIT_ERROR

    monkeypatch.setattr("dspy_gate.cli.load_config", lambda _p: (_ for _ in ()).throw(RuntimeError("boom")))
    res3 = runner.invoke(app, ["check", "--config", str(cfg_path)])
    assert res3.exit_code == EXIT_ERROR


def test_cli_migrate_3way_and_preflight_pricing_check(tmp_path: Path, monkeypatch) -> None:
    cfg_path, _ = _scaffold_project(tmp_path)

    def make_lm(model_cfg, _cache):
        return FakeLM(lambda _r, _t: format_fields(severity="P1"), model=model_cfg.name, input_tokens=100, output_tokens=50)

    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", make_lm)

    assert runner.invoke(app, ["compile", "--config", str(cfg_path), "--optimizer", "none", "--promote"]).exit_code == EXIT_PASS

    # --promote without target pricing under cost budget must fail fast with exit 2.
    no_price = runner.invoke(app, ["migrate", "--config", str(cfg_path), "--to", "openai/gpt-4o-mini", "--promote"])
    assert no_price.exit_code == EXIT_ERROR

    md_mig = tmp_path / "mig.md"
    mig = runner.invoke(
        app,
        [
            "migrate",
            "--config",
            str(cfg_path),
            "--to",
            "openai/gpt-4o-mini",
            "--optimizer",
            "none",
            "--to-input-cost",
            "0.15",
            "--to-output-cost",
            "0.60",
            "--promote",
            "--markdown-out",
            str(md_mig),
        ],
    )
    assert mig.exit_code == EXIT_PASS, mig.output
    text = md_mig.read_text(encoding="utf-8")
    assert "Old Model (baseline)" in text
    assert "New Model (baseline prompt)" in text
    assert "New Model (re-compiled)" in text
    assert "Promoted:** yes" in text

    # Budget-blocked --promote must exit 1 without updating baseline.json; --force-promote overrides.
    prev_baseline = json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"]
    monkeypatch.setattr(
        "dspy_gate.cli.default_lm_factory",
        lambda model_cfg, _cache: FakeLM(lambda _r, _t: format_fields(severity="P4"), model=model_cfg.name, input_tokens=100, output_tokens=50),
    )
    blocked = runner.invoke(
        app,
        [
            "migrate",
            "--config",
            str(cfg_path),
            "--to",
            "openai/gpt-4o-mini",
            "--optimizer",
            "none",
            "--to-input-cost",
            "0.15",
            "--to-output-cost",
            "0.60",
            "--promote",
        ],
    )
    assert blocked.exit_code == EXIT_GATE_FAILED, blocked.output
    assert json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"] == prev_baseline

    forced = runner.invoke(
        app,
        [
            "migrate",
            "--config",
            str(cfg_path),
            "--to",
            "openai/gpt-4o-mini",
            "--optimizer",
            "none",
            "--force-promote",
        ],
    )
    assert forced.exit_code == EXIT_PASS, forced.output
    assert json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"] != prev_baseline


def test_cli_imports_without_click() -> None:
    # Import typer first so this test also passes on older Typer (<0.30) that still requires click.
    script = (
        "import sys, typer\n"
        "sys.modules['click'] = None\n"
        "sys.modules['click.exceptions'] = None\n"
        "import dspy_gate.cli as cli\n"
        "assert cli._EXIT_EXCEPTIONS == (typer.Exit,)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_version_fallback_when_uninstalled() -> None:
    script = (
        "import importlib, importlib.metadata as meta, dspy_gate\n"
        "assert isinstance(dspy_gate.__version__, str) and dspy_gate.__version__\n"
        "def _missing(_name):\n"
        "    raise meta.PackageNotFoundError(_name)\n"
        "meta.version = _missing\n"
        "importlib.reload(dspy_gate)\n"
        "assert dspy_gate.__version__ == '0.0.0+unknown'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cli_diff_command_prompts_and_json_out(tmp_path: Path, monkeypatch) -> None:
    cfg_path, _ = _scaffold_project(tmp_path)
    good_lm = FakeLM(lambda _r, _t: format_fields(severity="P1"), model="openai/gpt-4o", input_tokens=100, output_tokens=50)
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda cfg, cache: good_lm)

    assert runner.invoke(app, ["compile", "--config", str(cfg_path), "--optimizer", "none", "--promote"]).exit_code == EXIT_PASS
    id1 = json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"]

    bad_lm = FakeLM(lambda _r, _t: format_fields(severity="P4"), model="openai/gpt-4o", input_tokens=100, output_tokens=50)
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda cfg, cache: bad_lm)
    assert runner.invoke(app, ["compile", "--config", str(cfg_path), "--optimizer", "none", "--promote"]).exit_code == EXIT_PASS
    id2 = json.loads((tmp_path / ".dspy_gate" / "baseline.json").read_text())["compile_id"]

    # Mutate candidate instructions in saved state to verify prompt diff appears.
    state_path = tmp_path / ".dspy_gate" / "artifacts" / id2 / "dspy_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["classify"]["signature"]["instructions"] = "Updated triage prompt."
    state_path.write_text(json.dumps(state), encoding="utf-8")

    # Diff must never construct an LM.
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("LM called")))

    md_path = tmp_path / "diff.md"
    json_path = tmp_path / "diff.json"
    res = runner.invoke(
        app,
        ["diff", id1, id2, "--config", str(cfg_path), "--markdown-out", str(md_path), "--json-out", str(json_path)],
    )
    assert res.exit_code == EXIT_GATE_FAILED, res.output
    md_text = md_path.read_text(encoding="utf-8")
    assert "### Prompt & Demo Changes" in md_text and "Updated triage prompt." in md_text
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["baseline_id"] == id1 and payload["candidate_id"] == id2
    assert len(payload["state_diffs"]) == 1

    same_res = runner.invoke(app, ["diff", id1, id1, "--config", str(cfg_path)])
    assert same_res.exit_code == EXIT_PASS, same_res.output

    bad_id_res = runner.invoke(app, ["diff", "../escape", id2, "--config", str(cfg_path)])
    assert bad_id_res.exit_code == EXIT_ERROR

    no_prompts_json = tmp_path / "diff_noprompts.json"
    res2 = runner.invoke(
        app,
        ["diff", id1, id2, "--config", str(cfg_path), "--no-show-prompts", "--json-out", str(no_prompts_json)],
    )
    assert res2.exit_code == EXIT_GATE_FAILED
    assert json.loads(no_prompts_json.read_text(encoding="utf-8"))["state_diffs"] == []


def test_cli_check_subset_tags_and_smoke(tmp_path: Path, monkeypatch) -> None:
    cfg_path, _ = _scaffold_project(tmp_path)
    dataset_path = tmp_path / "dataset.jsonl"
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for idx, row in enumerate(rows):
        if row["split"] == "eval":
            row["tags"] = ["critical"] if idx % 2 == 0 else ["routine"]
    dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    good_lm = FakeLM(lambda _r, _t: format_fields(severity="P1"), model="openai/gpt-4o", input_tokens=100, output_tokens=50)
    monkeypatch.setattr("dspy_gate.cli.default_lm_factory", lambda cfg, cache: good_lm)
    assert runner.invoke(app, ["compile", "--config", str(cfg_path), "--optimizer", "none", "--promote"]).exit_code == EXIT_PASS

    out_json = tmp_path / "tag.json"
    tag_res = runner.invoke(app, ["check", "--config", str(cfg_path), "--tag", "critical", "--json-out", str(out_json)])
    assert tag_res.exit_code == EXIT_PASS, tag_res.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["candidate_summary"]["total_examples"] == 2
    assert data["baseline_summary"]["total_examples"] == 2
    assert data["removed_example_ids"] == []
    assert [s["tag"] for s in data["slice_summaries"]] == ["critical"]

    routine_eval_index = next(
        index for index, row in enumerate(rows) if row["split"] == "eval" and row["tags"] == ["routine"]
    )
    rows[routine_eval_index]["tags"] = ["critical"]
    dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    drift_json = tmp_path / "tag-drift.json"
    drift = runner.invoke(
        app,
        ["check", "--config", str(cfg_path), "--tag", "critical", "--json-out", str(drift_json)],
    )
    assert drift.exit_code == EXIT_PASS, drift.output
    drift_report = json.loads(drift_json.read_text(encoding="utf-8"))
    assert drift_report["candidate_summary"]["total_examples"] == 3
    assert drift_report["baseline_summary"]["total_examples"] == 2
    assert any("dataset_hash" in warning for warning in drift_report["warnings"])

    smoke_res = runner.invoke(app, ["check", "--config", str(cfg_path), "--smoke"])
    assert smoke_res.exit_code == EXIT_PASS, smoke_res.output

    bad_combo = runner.invoke(app, ["check", "--config", str(cfg_path), "--smoke", "--sample", "0.5"])
    assert bad_combo.exit_code == EXIT_ERROR
