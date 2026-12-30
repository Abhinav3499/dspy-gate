import json
from pathlib import Path

import dspy
import pytest

from dspy_gate.config import load_config
from dspy_gate.loader import (
    load_dataset_splits,
    load_jsonl,
    load_metric,
    load_pipeline_factory,
    record_to_example,
    split_train_val,
)
from dspy_gate.models import LoadError, OptimizerUnavailableError
from dspy_gate.safe_paths import read_file_beneath, supports_directory_descriptors


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _make_config(tmp_path: Path, extra_yaml: str = "dataset: dataset.jsonl\n"):
    cfg_path = tmp_path / "gate.yaml"
    cfg_path.write_text(
        f"""
project: demo
pipeline: pipeline.py:DemoPipeline
{extra_yaml}
model:
  name: openai/gpt-4o-mini
metrics:
  primary: metrics.py:score
""",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def test_load_jsonl_auto_id_stability_and_validations(tmp_path: Path) -> None:
    row_a = {"inputs": {"text": "hello"}, "expected": {"label": "ok"}}
    row_b = {"inputs": {"text": "world"}, "expected": {"label": "fail"}}

    first = load_jsonl(_write_jsonl(tmp_path / "a.jsonl", [row_a, row_b]))
    second = load_jsonl(_write_jsonl(tmp_path / "b.jsonl", [row_b, row_a]))
    assert first[0].id == second[1].id
    assert first[0].id.startswith("auto-")

    example = record_to_example(first[0])
    assert dict(example.inputs()) == {"text": "hello"}
    assert example.label == "ok"

    with pytest.raises(LoadError):
        load_jsonl(_write_jsonl(tmp_path / "overlap.jsonl", [{"inputs": {"x": 1}, "expected": {"x": 2}}]))

    with pytest.raises(LoadError):
        load_jsonl(_write_jsonl(tmp_path / "reserved.jsonl", [{"inputs": {"inputs": 1}, "expected": {"y": 2}}]))

    nan_file = tmp_path / "nan.jsonl"
    nan_file.write_text('{"inputs": {"x": NaN}, "expected": {"y": 1}}\n', encoding="utf-8")
    with pytest.raises(LoadError):
        load_jsonl(nan_file)


def test_dataset_splits_reject_mixed_and_duplicates_and_stay_stable(tmp_path: Path) -> None:
    rows = [{"id": f"r{i}", "inputs": {"q": i}, "expected": {"a": i}} for i in range(12)]
    _write_jsonl(tmp_path / "dataset.jsonl", rows)
    cfg = _make_config(tmp_path)
    splits_before = load_dataset_splits(cfg, require_train=True)

    _write_jsonl(tmp_path / "dataset.jsonl", [*rows, {"id": "r99", "inputs": {"q": 99}, "expected": {"a": 99}}])
    splits_after = load_dataset_splits(cfg, require_train=True)
    # Content-hash bucketing keeps existing IDs in the same split after appending a row.
    before_train = {r.id for r in splits_before.train}
    after_train = {r.id for r in splits_after.train}
    assert before_train.issubset(after_train)

    mixed = [
        {"id": "a", "inputs": {"q": 1}, "expected": {"a": 1}, "split": "train"},
        {"id": "b", "inputs": {"q": 2}, "expected": {"a": 2}},
    ]
    _write_jsonl(tmp_path / "dataset.jsonl", mixed)
    with pytest.raises(LoadError):
        load_dataset_splits(cfg)

    dup = [
        {"id": "same", "inputs": {"q": 1}, "expected": {"a": 1}, "split": "train"},
        {"id": "same", "inputs": {"q": 2}, "expected": {"a": 2}, "split": "eval"},
    ]
    _write_jsonl(tmp_path / "dataset.jsonl", dup)
    with pytest.raises(LoadError):
        load_dataset_splits(cfg)


def test_split_train_val_disjoint_and_min_size() -> None:
    from dspy_gate.models import DatasetRecord

    records = [
        DatasetRecord(id=f"t{i}", inputs={"q": i}, expected={"a": i})
        for i in range(6)
    ]
    sub_train, sub_val = split_train_val(records, seed=42)
    assert len(sub_val) == 2
    assert {r.id for r in sub_train}.isdisjoint({r.id for r in sub_val})

    with pytest.raises(OptimizerUnavailableError):
        split_train_val(records[:2], seed=42)


def test_split_train_val_properties_across_sizes_and_seeds() -> None:
    from dspy_gate.models import DatasetRecord

    for size in (3, 4, 7, 12, 31):
        records = [
            DatasetRecord(id=f"record-{i}", inputs={"value": i}, expected={"answer": i})
            for i in range(size)
        ]
        for seed in (0, 17, 42):
            train, val = split_train_val(records, seed)
            train_ids = {record.id for record in train}
            val_ids = {record.id for record in val}
            assert train_ids.isdisjoint(val_ids)
            assert train_ids | val_ids == {record.id for record in records}
            assert (train, val) == split_train_val(records, seed)


def test_dynamic_loader_loads_pipeline_and_reloads_on_edit(tmp_path: Path) -> None:
    pipeline_file = tmp_path / "pipeline.py"
    pipeline_file.write_text(
        "import dspy\n"
        "class DemoPipeline(dspy.Module):\n"
        "    version = 1\n"
        "    def forward(self, text):\n"
        "        return dspy.Prediction(out=text)\n",
        encoding="utf-8",
    )
    metric_file = tmp_path / "metrics.py"
    metric_file.write_text("def score(gold, pred, trace=None):\n    return 1.0\n", encoding="utf-8")

    factory_v1 = load_pipeline_factory("pipeline.py:DemoPipeline", tmp_path)
    assert isinstance(factory_v1(), dspy.Module)
    assert factory_v1().version == 1

    pipeline_file.write_text(
        pipeline_file.read_text(encoding="utf-8").replace("version = 1", "version = 2"),
        encoding="utf-8",
    )
    factory_v2 = load_pipeline_factory("pipeline.py:DemoPipeline", tmp_path)
    assert factory_v2().version == 2

    metric = load_metric("metrics.py:score", tmp_path)
    assert metric(None, None) == 1.0

    bad_file = tmp_path / "bad.py"
    bad_file.write_text(
        "import dspy\n"
        "NOT_A_MODULE = 123\n"
        "class NotModule:\n"
        "    pass\n"
        "class InstanceMod(dspy.Module):\n"
        "    def forward(self):\n"
        "        raise AssertionError('forward must not run during load')\n"
        "INSTANCE = InstanceMod()\n",
        encoding="utf-8",
    )
    with pytest.raises(LoadError):
        load_pipeline_factory("bad.py:NOT_A_MODULE", tmp_path)
    with pytest.raises(LoadError):
        load_pipeline_factory("bad.py:NotModule", tmp_path)
    with pytest.raises(LoadError, match="instance"):
        load_pipeline_factory("bad.py:INSTANCE", tmp_path)


def test_dynamic_loader_rejects_files_outside_config_directory(tmp_path: Path) -> None:
    outside_file = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside_file.write_text("VALUE = 1\n", encoding="utf-8")

    with pytest.raises(LoadError, match="within config directory"):
        load_metric(f"{outside_file}:VALUE", tmp_path)

    link = tmp_path / "external.py"
    link.symlink_to(outside_file)
    with pytest.raises(LoadError, match="within config directory"):
        load_metric("external.py:VALUE", tmp_path)

    loop = tmp_path / "loop.py"
    loop.symlink_to(loop)
    with pytest.raises(LoadError, match="Could not resolve Python file"):
        load_metric("loop.py:VALUE", tmp_path)


def test_descriptor_read_rejects_parent_symlink_added_after_resolution(tmp_path: Path) -> None:
    if not supports_directory_descriptors():
        pytest.skip("directory-descriptor file access is unavailable")

    base_dir = tmp_path / "project"
    source_dir = base_dir / "code"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "metrics.py"
    source_path.write_text("VALUE = 1\n", encoding="utf-8")
    resolved_path = source_path.resolve()

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "metrics.py").write_text("VALUE = 2\n", encoding="utf-8")
    source_dir.rename(base_dir / "original-code")
    source_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        read_file_beneath(base_dir, resolved_path)


def test_load_jsonl_preserves_unicode_line_separators(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "unicode.jsonl"
    jsonl_path.write_text(
        json.dumps({"id": "u1", "inputs": {"text": "line1\u2028line2"}, "expected": {"ok": True}}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    rows = load_jsonl(jsonl_path)
    assert len(rows) == 1
    assert rows[0].inputs["text"] == "line1\u2028line2"


def test_select_eval_subset_and_tags_validation() -> None:
    from pydantic import ValidationError

    from dspy_gate.loader import select_eval_subset
    from dspy_gate.models import DatasetRecord

    rows = [
        DatasetRecord(id=f"ex-{i}", inputs={"t": str(i)}, expected={"y": "ok"}, tags=["smoke", "p1"] if i < 2 else ["p2", "p2"])
        for i in range(10)
    ]
    assert rows[2].tags == ["p2"]

    with pytest.raises(ValidationError):
        DatasetRecord(id="bad", inputs={"t": "x"}, expected={"y": "ok"}, tags=["  "])

    tagged = select_eval_subset(rows, tag="smoke")
    assert [r.id for r in tagged] == ["ex-0", "ex-1"]

    with pytest.raises(LoadError, match="missing-tag"):
        select_eval_subset(rows, tag="missing-tag")

    sampled_a = select_eval_subset(rows, sample=0.3, seed=42)
    sampled_b = select_eval_subset(rows, sample=0.3, seed=42)
    assert len(sampled_a) == 3
    assert [r.id for r in sampled_a] == [r.id for r in sampled_b]

    smoked = select_eval_subset(rows, smoke=True, seed=42)
    assert 1 <= len(smoked) <= len(rows)

    with pytest.raises(LoadError):
        select_eval_subset(rows, sample=0.0)
