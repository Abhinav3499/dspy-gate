from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from pydantic import BaseModel

from dspy_gate.models import DatasetRecord, DatasetSplits
from dspy_gate.utils import (
    canonical_json,
    compute_dataset_hash,
    compute_pipeline_fingerprint,
    estimate_cost_per_1k,
    extract_token_usage,
    generate_compile_id,
    percentile,
    slugify,
    to_jsonable,
)


class _SampleModel(BaseModel):
    label: str
    score: float


def test_to_jsonable_handles_complex_and_circular_objects() -> None:
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic

    result = to_jsonable(
        {
            "model": _SampleModel(label="P1", score=1.0),
            "pred": dspy.Prediction(severity="P1"),
            "path": Path("/tmp/a.txt"),
            "nan": float("nan"),
            "raw": b"abc",
            "cyclic": cyclic,
        }
    )

    assert result["model"] == {"label": "P1", "score": 1.0}
    assert result["pred"] == {"severity": "P1"}
    assert result["path"] == "/tmp/a.txt"
    assert result["nan"] == "nan"
    assert result["raw"] == "<bytes len=3>"
    assert result["cyclic"] == {"self": "<circular>"}
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_estimate_cost_per_1k_matches_expected_math() -> None:
    assert estimate_cost_per_1k(410, 95, 0.15, 0.60) == pytest.approx(0.1185)
    assert estimate_cost_per_1k(None, 95, 0.15, 0.60) is None
    assert estimate_cost_per_1k(410, 95, None, None) is None


def test_percentile_linear_interpolation_and_bounds() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_extract_token_usage_preserves_zero_and_handles_multi_model() -> None:
    zero_pred = SimpleNamespace(get_lm_usage=lambda: {"m1": {"prompt_tokens": 0, "completion_tokens": 0}})
    assert extract_token_usage(zero_pred) == (0, 0)

    multi_pred = SimpleNamespace(
        get_lm_usage=lambda: {
            "m1": {"prompt_tokens": 100, "completion_tokens": 20},
            "m2": {"input_tokens": 50, "output_tokens": 10},
        }
    )
    assert extract_token_usage(multi_pred) == (150, 30)

    partial_pred = SimpleNamespace(get_lm_usage=lambda: {"m1": {"prompt_tokens": 100}})
    assert extract_token_usage(partial_pred) == (None, None)

    empty_pred = SimpleNamespace(get_lm_usage=lambda: None)
    assert extract_token_usage(empty_pred) == (None, None)


def test_slugify_and_generate_compile_id_convert_to_utc() -> None:
    assert slugify("OpenAI/GPT-4o Mini!!!") == "openai-gpt-4o-mini"
    assert slugify("!!!") == "item"

    plus_two = datetime(2026, 12, 29, 10, 50, 0, tzinfo=timezone(timedelta(hours=2)))
    compile_id = generate_compile_id("MIPROv2", "openai/gpt-4o-mini", now=plus_two, salt="fixed")
    assert compile_id.startswith("20261229_085000Z_miprov2_openai-gpt-4o-mini_")
    assert len(compile_id.rsplit("_", 1)[1]) == 6

    naive = datetime(2026, 12, 29, 8, 50, 0)
    naive_id = generate_compile_id("MIPROv2", "openai/gpt-4o-mini", now=naive, salt="fixed")
    assert naive_id.startswith("20261229_085000Z_")


def test_to_jsonable_cycles_in_dataclass_model_and_enums() -> None:
    from dataclasses import dataclass
    from enum import IntEnum

    class Code(IntEnum):
        OK = 200

    @dataclass
    class Node:
        name: str
        nxt: object = None

    class CyclicModel(BaseModel):
        child: object = None

    node = Node(name="root")
    node.nxt = node
    model = CyclicModel()
    model.child = model

    converted = to_jsonable({"node": node, "model": model, "code": Code.OK, "fs": frozenset({"b", "a"})})
    assert converted["node"] == {"name": "root", "nxt": "<circular>"}
    assert converted["model"] == {"child": "<circular>"}
    assert converted["code"] == 200 and type(converted["code"]) is int
    assert converted["fs"] == ["a", "b"]


def test_extract_token_usage_rejects_bad_numeric_values() -> None:
    for bad in [float("nan"), float("inf"), -1, 1.5, True]:
        pred = SimpleNamespace(get_lm_usage=lambda v=bad: {"m": {"prompt_tokens": v, "completion_tokens": 5}})
        assert extract_token_usage(pred) == (None, None)


def test_dataset_hash_is_stable_and_tracks_semantic_changes() -> None:
    record = DatasetRecord(id="ex-1", inputs={"text": "hello"}, expected={"label": "ok"})
    splits = DatasetSplits(train=[record], val=[], eval=[])
    first_hash = compute_dataset_hash(splits)

    assert compute_dataset_hash(splits) == first_hash
    assert compute_dataset_hash(DatasetSplits(train=[], val=[], eval=[record])) != first_hash

    changed = record.model_copy(update={"expected": {"label": "different"}})
    assert compute_dataset_hash(DatasetSplits(train=[changed], val=[], eval=[])) != first_hash
    tagged = record.model_copy(update={"tags": ["critical"]})
    assert compute_dataset_hash(DatasetSplits(train=[tagged], val=[], eval=[])) != first_hash


def test_pipeline_fingerprint_is_stable_and_tracks_signature_changes() -> None:
    class _SigV1(dspy.Signature):
        """Answer directly."""

        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    class _SigV2(dspy.Signature):
        """Answer concisely."""

        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    class _SigV3(dspy.Signature):
        """Answer directly."""

        question: str = dspy.InputField(desc="question from the user")
        answer: str = dspy.OutputField(desc="plain text response")

    class _SigV4(dspy.Signature):
        """Answer directly."""

        question: str = dspy.InputField()
        answer: int = dspy.OutputField()

    class _PipelineV1(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(_SigV1)

    class _PipelineV2(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(_SigV2)

    class _PipelineV3(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(_SigV3)

    class _PipelineV4(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(_SigV4)

    first = compute_pipeline_fingerprint(_PipelineV1())
    assert compute_pipeline_fingerprint(_PipelineV1()) == first
    assert compute_pipeline_fingerprint(_PipelineV2()) != first
    assert compute_pipeline_fingerprint(_PipelineV3()) != first
    assert compute_pipeline_fingerprint(_PipelineV4()) != first
