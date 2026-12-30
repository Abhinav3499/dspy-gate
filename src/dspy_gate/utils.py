import hashlib
import json
import math
import re
import subprocess
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from dspy_gate.config import ModelConfig
from dspy_gate.models import DatasetRecord, DatasetSplits

_NON_SLUG_CHARS = re.compile(r"[^a-z0-9]+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_jsonable(value: Any, *, max_depth: int = 10) -> Any:
    return _convert_jsonable(value, depth=0, max_depth=max_depth, active_ids=set())


def _convert_jsonable(value: Any, *, depth: int, max_depth: int, active_ids: set[int]) -> Any:
    # Check Enum before (bool, int, str) so IntEnum/StrEnum unwrap to primitives.
    if isinstance(value, Enum):
        return _convert_jsonable(value.value, depth=depth, max_depth=max_depth, active_ids=active_ids)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<bytes len={len(value)}>"
    if depth >= max_depth:
        return repr(value)

    obj_id = id(value)
    if obj_id in active_ids:
        return "<circular>"

    if hasattr(value, "toDict") and type(value).__name__ == "Prediction":
        active_ids.add(obj_id)
        try:
            return _convert_jsonable(value.toDict(), depth=depth + 1, max_depth=max_depth, active_ids=active_ids)
        finally:
            active_ids.discard(obj_id)

    if isinstance(value, BaseModel):
        active_ids.add(obj_id)
        try:
            raw_fields = {name: getattr(value, name) for name in type(value).model_fields}
            return _convert_jsonable(raw_fields, depth=depth + 1, max_depth=max_depth, active_ids=active_ids)
        finally:
            active_ids.discard(obj_id)

    if is_dataclass(value) and not isinstance(value, type):
        active_ids.add(obj_id)
        try:
            raw_fields = {field.name: getattr(value, field.name) for field in dataclass_fields(value)}
            return _convert_jsonable(raw_fields, depth=depth + 1, max_depth=max_depth, active_ids=active_ids)
        finally:
            active_ids.discard(obj_id)

    if isinstance(value, dict):
        active_ids.add(obj_id)
        try:
            return {
                str(k): _convert_jsonable(v, depth=depth + 1, max_depth=max_depth, active_ids=active_ids)
                for k, v in value.items()
            }
        finally:
            active_ids.discard(obj_id)

    if isinstance(value, (list, tuple, set, frozenset)):
        active_ids.add(obj_id)
        try:
            items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
            return [
                _convert_jsonable(item, depth=depth + 1, max_depth=max_depth, active_ids=active_ids)
                for item in items
            ]
        finally:
            active_ids.discard(obj_id)

    return repr(value)


def canonical_json(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_prefix(text: str, length: int = 6) -> str:
    return sha256_text(text)[:length]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slugify(text: str, max_len: int = 32) -> str:
    normalized = _NON_SLUG_CHARS.sub("-", text.lower()).strip("-")
    truncated = normalized[:max_len].rstrip("-")
    return truncated or "item"


def generate_compile_id(
    optimizer: str,
    model_name: str,
    now: datetime | None = None,
    salt: str = "",
) -> str:
    if now is None:
        timestamp = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        timestamp = now.replace(tzinfo=timezone.utc)
    else:
        timestamp = now.astimezone(timezone.utc)
    stamp = timestamp.strftime("%Y%m%d_%H%M%SZ")
    nonce = salt or uuid4().hex
    short_hash = sha256_prefix(f"{timestamp.isoformat()}:{optimizer}:{model_name}:{nonce}", 6)
    return f"{stamp}_{slugify(optimizer)}_{slugify(model_name)}_{short_hash}"


def get_git_sha(cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    if result.returncode != 0 or not sha:
        return None
    return sha


def compute_pipeline_fingerprint(module: Any) -> str:
    # Hash structure and instructions so check detects prompt or schema drift without relying on demos.
    predictors = []
    for name, predictor in module.named_predictors():
        signature = predictor.signature
        fields = {}
        for direction, signature_fields in (
            ("inputs", signature.input_fields),
            ("outputs", signature.output_fields),
        ):
            fields[direction] = [
                {
                    "name": field_name,
                    "type": _annotation_label(field.annotation),
                    "description": getattr(field, "description", None)
                    or (field.json_schema_extra or {}).get("desc"),
                    "prefix": (field.json_schema_extra or {}).get("prefix"),
                }
                for field_name, field in signature_fields.items()
            ]
        predictors.append(
            {
                "name": name,
                "instructions": signature.instructions,
                **fields,
            }
        )
    predictors.sort(key=lambda item: item["name"])
    return sha256_text(canonical_json(predictors))


def _annotation_label(annotation: Any) -> str:
    if getattr(annotation, "__args__", None):
        return str(annotation)
    module = getattr(annotation, "__module__", None)
    name = getattr(annotation, "__qualname__", None)
    if module and name:
        return f"{module}.{name}"
    return str(annotation)


def _serialize_records(records: list[DatasetRecord]) -> list[dict[str, Any]]:
    return [
        {"id": record.id, "inputs": record.inputs, "expected": record.expected, "tags": record.tags}
        for record in records
    ]


def compute_dataset_hash(splits: DatasetSplits) -> str:
    payload = {
        "train": _serialize_records(splits.train),
        "val": _serialize_records(splits.val),
        "eval": _serialize_records(splits.eval),
    }
    return sha256_text(canonical_json(payload))


def estimate_cost_per_1k(
    avg_input_tokens: float | None,
    avg_output_tokens: float | None,
    input_cost_per_1m: float | None,
    output_cost_per_1m: float | None,
) -> float | None:
    if (
        avg_input_tokens is None
        or avg_output_tokens is None
        or input_cost_per_1m is None
        or output_cost_per_1m is None
    ):
        return None
    return (avg_input_tokens * input_cost_per_1m + avg_output_tokens * output_cost_per_1m) / 1000.0


def percentile(values: list[float], pct: float) -> float:
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {pct}")
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    fraction = rank - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def _extract_count(entry: dict[str, Any], primary_key: str, fallback_key: str) -> int | None:
    value = entry.get(primary_key)
    if value is None:
        value = entry.get(fallback_key)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    count = int(value)
    return count if count >= 0 else None


def extract_token_usage(prediction: Any) -> tuple[int | None, int | None]:
    getter = getattr(prediction, "get_lm_usage", None)
    if not callable(getter):
        return (None, None)
    usage_by_model = getter()
    if not isinstance(usage_by_model, dict) or not usage_by_model:
        return (None, None)

    total_input = 0
    total_output = 0
    for entry in usage_by_model.values():
        if not isinstance(entry, dict):
            return (None, None)
        input_count = _extract_count(entry, "prompt_tokens", "input_tokens")
        output_count = _extract_count(entry, "completion_tokens", "output_tokens")
        if input_count is None or output_count is None:
            return (None, None)
        total_input += input_count
        total_output += output_count

    return (total_input, total_output)


def default_lm_factory(model_cfg: ModelConfig, use_cache: bool) -> Any:
    import dspy

    kwargs: dict[str, Any] = {
        "model": model_cfg.name,
        "cache": use_cache,
    }
    if model_cfg.temperature is not None:
        kwargs["temperature"] = model_cfg.temperature
    if model_cfg.max_tokens is not None:
        kwargs["max_tokens"] = model_cfg.max_tokens
    if model_cfg.api_base is not None:
        kwargs["api_base"] = model_cfg.api_base
    if model_cfg.timeout_s is not None:
        kwargs["timeout"] = model_cfg.timeout_s
    if model_cfg.num_retries is not None:
        kwargs["num_retries"] = model_cfg.num_retries
    return dspy.LM(**kwargs)
