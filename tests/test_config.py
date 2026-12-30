from pathlib import Path

import pytest

from dspy_gate.config import GateConfig, load_config
from dspy_gate.models import ConfigError


def _write_yaml(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


VALID_BASE = """
project: incident-triage
pipeline: pipeline.py:IncidentTriagePipeline
dataset: dataset.jsonl
model:
  name: openai/gpt-4o-mini
  input_cost_per_1m: 0.15
  output_cost_per_1m: 0.60
metrics:
  primary: metrics.py:overall_score
  signatures:
    classify_severity: metrics.py:check_severity
budgets:
  min_accuracy: 0.80
  max_avg_cost_usd_per_1k: 0.50
"""


def test_load_valid_config_and_path_resolution(tmp_path: Path) -> None:
    cfg_path = _write_yaml(tmp_path / "gate.yaml", VALID_BASE)
    cfg = load_config(cfg_path)

    assert cfg.project == "incident-triage"
    assert cfg.base_dir == tmp_path.resolve()
    assert cfg.resolve_path("dataset.jsonl") == (tmp_path / "dataset.jsonl").resolve()
    assert cfg.baseline_pointer_path == (tmp_path / ".dspy_gate" / "baseline.json").resolve()
    assert cfg.config_hash() == load_config(cfg_path).config_hash()


def test_output_paths_must_stay_inside_config_directory(tmp_path: Path) -> None:
    cfg = load_config(_write_yaml(tmp_path / "gate.yaml", VALID_BASE))
    assert cfg.resolve_output_path(".dspy_gate/artifacts") == (
        tmp_path / ".dspy_gate" / "artifacts"
    ).resolve()

    with pytest.raises(ConfigError, match="within config directory"):
        cfg.resolve_output_path("../outside")

    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    link = tmp_path / "linked-artifacts"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ConfigError, match="must not be a symlink"):
        cfg.resolve_output_path("linked-artifacts")
    with pytest.raises(ConfigError, match="within config directory"):
        cfg.resolve_output_path("linked-artifacts/artifacts")

    pointer = tmp_path / "baseline.json"
    pointer.symlink_to(outside / "baseline.json")
    with pytest.raises(ConfigError, match="must not be a symlink"):
        cfg.resolve_output_path("baseline.json")

    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with pytest.raises(ConfigError, match="must not be a symlink"):
        cfg.resolve_output_path("loop")


def test_rejects_unknown_keys_and_non_finite_floats(tmp_path: Path) -> None:
    typo_path = _write_yaml(tmp_path / "typo.yaml", VALID_BASE + "\nbudget:\n  min_accuracy: 0.5\n")
    with pytest.raises(ConfigError):
        load_config(typo_path)

    inf_yaml = VALID_BASE.replace("min_accuracy: 0.80", "min_accuracy: .inf")
    inf_path = _write_yaml(tmp_path / "inf.yaml", inf_yaml)
    with pytest.raises(ConfigError):
        load_config(inf_path)


def test_execution_concurrency_defaults_to_sequential_and_must_be_positive(tmp_path: Path) -> None:
    cfg = load_config(_write_yaml(tmp_path / "default.yaml", VALID_BASE))
    assert cfg.execution.max_concurrency == 1

    parallel = VALID_BASE + "execution:\n  max_concurrency: 3\n"
    assert load_config(_write_yaml(tmp_path / "parallel.yaml", parallel)).execution.max_concurrency == 3

    invalid = VALID_BASE + "execution:\n  max_concurrency: 0\n"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "invalid.yaml", invalid))


def test_requires_paired_pricing_and_pricing_for_cost_budget(tmp_path: Path) -> None:
    unpaired = VALID_BASE.replace("  output_cost_per_1m: 0.60\n", "")
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "unpaired.yaml", unpaired))

    no_price = VALID_BASE.replace("  input_cost_per_1m: 0.15\n  output_cost_per_1m: 0.60\n", "")
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "no_price.yaml", no_price))


def test_dataset_mode_validation(tmp_path: Path) -> None:
    both = VALID_BASE + "train_dataset: train.jsonl\neval_dataset: eval.jsonl\n"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "both.yaml", both))

    only_train = VALID_BASE.replace("dataset: dataset.jsonl", "train_dataset: train.jsonl")
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "only_train.yaml", only_train))


def test_reflection_model_string_normalizes_and_baseline_id_validated(tmp_path: Path) -> None:
    body = VALID_BASE + "optimizers:\n  reflection_model: openai/gpt-4o\nbaseline_id: valid_id-1.0\n"
    cfg = load_config(_write_yaml(tmp_path / "cfg.yaml", body))
    assert cfg.optimizers.reflection_model is not None
    assert cfg.optimizers.reflection_model.name == "openai/gpt-4o"
    assert cfg.optimizers.reflection_model.temperature is None

    bad_id = VALID_BASE + "baseline_id: ../escape\n"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "bad_id.yaml", bad_id))


def test_reserved_base_dir_and_empty_yaml_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "empty.yaml", ""))

    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "reserved.yaml", VALID_BASE + "base_dir: /tmp\n"))


def test_duplicate_or_unknown_auto_candidates_rejected(tmp_path: Path) -> None:
    dup = VALID_BASE + "optimizers:\n  auto_candidates: [bootstrap, bootstrap]\n"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "dup.yaml", dup))

    unknown = VALID_BASE + "optimizers:\n  auto_candidates: [magic]\n"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "unknown.yaml", unknown))


def test_config_hash_ignores_baseline_id_and_base_dir(tmp_path: Path) -> None:
    cfg_a = load_config(_write_yaml(tmp_path / "a.yaml", VALID_BASE))
    cfg_b = load_config(_write_yaml(tmp_path / "b.yaml", VALID_BASE + "baseline_id: run_1\n"))
    assert isinstance(cfg_a, GateConfig)
    assert cfg_a.config_hash() == cfg_b.config_hash()


def test_blank_strings_invalid_utf8_and_missing_file_raise_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "does_not_exist.yaml")

    bad_utf8 = tmp_path / "binary.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigError):
        load_config(bad_utf8)

    for needle, replacement in [
        ("name: openai/gpt-4o-mini", "name: '   '"),
        ("dataset: dataset.jsonl", "dataset: '   '"),
        ("project: incident-triage", "project: '  '"),
    ]:
        bad_yaml = VALID_BASE.replace(needle, replacement)
        with pytest.raises(ConfigError):
            load_config(_write_yaml(tmp_path / "blank.yaml", bad_yaml))

    bad_api_base = VALID_BASE.replace("name: openai/gpt-4o-mini", "name: local\n  api_base: '  '")
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "api_base.yaml", bad_api_base))


def test_symbol_specs_are_stripped_and_model_compile_id_validated(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from dspy_gate.models import BaselinePointer, DatasetRecord, is_valid_compile_id

    spaced = VALID_BASE.replace("pipeline.py:IncidentTriagePipeline", "' pipeline.py : IncidentTriagePipeline '")
    cfg = load_config(_write_yaml(tmp_path / "spaced.yaml", spaced))
    assert cfg.pipeline == "pipeline.py:IncidentTriagePipeline"

    assert is_valid_compile_id("run_1-a.b")
    assert not is_valid_compile_id("run_1\n")
    assert not is_valid_compile_id("../bad")

    with pytest.raises(ValidationError):
        BaselinePointer(compile_id="../bad", promoted_at="2026-12-29T00:00:00Z")

    with pytest.raises(ValidationError):
        DatasetRecord(inputs={"a": float("nan")}, expected={"b": 1})


def test_min_confidence_bounds_validation(tmp_path: Path) -> None:
    for label, raw in [("half", "0.5"), ("one", "1.0"), ("low", "0.2"), ("nan", ".nan"), ("inf", ".inf")]:
        body = VALID_BASE + f"budgets:\n  min_confidence: {raw}\n"
        with pytest.raises(ConfigError):
            load_config(_write_yaml(tmp_path / f"bad_conf_{label}.yaml", body))

    ok_cfg = load_config(_write_yaml(tmp_path / "ok_conf.yaml", VALID_BASE + "budgets:\n  min_confidence: 0.95\n"))
    assert ok_cfg.budgets.min_confidence == pytest.approx(0.95)


def test_tag_min_accuracy_validation(tmp_path: Path) -> None:
    ok_yaml = VALID_BASE + "budgets:\n  tag_min_accuracy:\n    p1: 0.95\n    billing: 0.80\n"
    cfg = load_config(_write_yaml(tmp_path / "tags_ok.yaml", ok_yaml))
    assert cfg.budgets.tag_min_accuracy == {"p1": 0.95, "billing": 0.80}

    for label, entry in [("blank", '"  ": 0.5'), ("oob", "p1: 1.5"), ("neg", "p1: -0.1")]:
        bad_yaml = VALID_BASE + f"budgets:\n  tag_min_accuracy:\n    {entry}\n"
        with pytest.raises(ConfigError):
            load_config(_write_yaml(tmp_path / f"tags_bad_{label}.yaml", bad_yaml))
