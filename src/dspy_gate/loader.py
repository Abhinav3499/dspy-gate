import errno
import hashlib
import importlib
import json
import os
import sys
import types
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import dspy
from pydantic import ValidationError

from dspy_gate.config import GateConfig
from dspy_gate.models import (
    DatasetRecord,
    DatasetSplits,
    LoadError,
    OptimizerUnavailableError,
)
from dspy_gate.safe_paths import read_file_beneath, supports_directory_descriptors
from dspy_gate.utils import canonical_json, sha256_prefix

_EXTRA_RESERVED_KEYS = frozenset({"inputs", "labels", "with_inputs", "demos"})


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant '{token}' is not allowed")


def _validate_record_keys(record: DatasetRecord, line_number: int, path: Path) -> None:
    overlap = sorted(set(record.inputs) & set(record.expected))
    if overlap:
        joined = ", ".join(overlap)
        raise LoadError(f"{path}:{line_number}: keys appear in both inputs and expected: {joined}")

    for key in (*record.inputs.keys(), *record.expected.keys()):
        if key.startswith("_") or key in _EXTRA_RESERVED_KEYS or hasattr(dspy.Example, key):
            raise LoadError(f"{path}:{line_number}: key '{key}' conflicts with dspy.Example internals")


def _assign_default_id(record: DatasetRecord) -> DatasetRecord:
    if record.id is not None:
        return record
    digest = sha256_prefix(canonical_json({"inputs": record.inputs, "expected": record.expected}), 10)
    return record.model_copy(update={"id": f"auto-{digest}"})


def _validate_unique_ids(records: list[DatasetRecord]) -> None:
    seen: set[str] = set()
    for record in records:
        if record.id is None:
            raise LoadError("dataset record is missing an id after normalization")
        if record.id in seen:
            raise LoadError(f"duplicate example id '{record.id}' across dataset splits")
        seen.add(record.id)


def _bucket_score(record_id: str, seed: int) -> float:
    return int(sha256_prefix(f"{seed}:{record_id}", 8), 16) / 0x100000000


def load_jsonl(path: Path) -> list[DatasetRecord]:
    try:
        resolved = path.resolve()
        if not resolved.is_file():
            raise LoadError(f"Dataset file not found: {resolved}")
        with resolved.open("r", encoding="utf-8", newline=None) as handle:
            return _load_jsonl_lines(handle, resolved)
    except LoadError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise LoadError(f"Failed to read dataset '{path}': {exc}") from exc


def _load_jsonl_lines(lines: Iterable[str], path: Path) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    for line_number, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LoadError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise LoadError(f"{path}:{line_number}: each JSONL row must be an object")
        try:
            record = DatasetRecord.model_validate(payload)
        except ValidationError as exc:
            raise LoadError(f"{path}:{line_number}: invalid record schema: {exc}") from exc

        _validate_record_keys(record, line_number, path)
        records.append(_assign_default_id(record))

    return records


def split_train_val(
    trainset: list[DatasetRecord],
    seed: int,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    if len(trainset) < 3:
        raise OptimizerUnavailableError(
            f"Need at least 3 training examples to create a disjoint validation split, got {len(trainset)}"
        )

    ranked_indices = sorted(
        range(len(trainset)),
        key=lambda idx: sha256_prefix(f"{seed}:{trainset[idx].id or idx}", 8),
    )
    val_count = min(max(2, len(trainset) // 3), len(trainset) - 1)
    val_index_set = set(ranked_indices[:val_count])

    sub_train = [record for idx, record in enumerate(trainset) if idx not in val_index_set]
    sub_val = [record for idx, record in enumerate(trainset) if idx in val_index_set]
    return sub_train, sub_val


def _split_unlabeled_records(
    records: list[DatasetRecord],
    train_ratio: float,
    seed: int,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    scored = [(record, _bucket_score(record.id or "", seed)) for record in records]
    train = [record for record, score in scored if score < train_ratio]
    eval_set = [record for record, score in scored if score >= train_ratio]

    if len(records) >= 2 and (not train or not eval_set):
        # Move the record closest to the split boundary so both buckets stay non-empty.
        boundary_record = min(scored, key=lambda pair: abs(pair[1] - train_ratio))[0]
        if not train:
            eval_set.remove(boundary_record)
            train.append(boundary_record)
        else:
            train.remove(boundary_record)
            eval_set.append(boundary_record)

    return train, eval_set


def load_dataset_splits(config: GateConfig, *, require_train: bool = False) -> DatasetSplits:
    if config.train_dataset is not None and config.eval_dataset is not None:
        train_path = config.resolve_path(config.train_dataset)
        eval_path = config.resolve_path(config.eval_dataset)
        train_rows = load_jsonl(train_path)
        eval_rows = load_jsonl(eval_path)

        train: list[DatasetRecord] = []
        val: list[DatasetRecord] = []
        for record in train_rows:
            if record.split == "eval":
                raise LoadError(f"Record '{record.id}' in '{train_path}' has conflicting split 'eval'")
            if record.split == "val":
                val.append(record)
            else:
                train.append(record)

        for record in eval_rows:
            if record.split in {"train", "val"}:
                raise LoadError(f"Record '{record.id}' in '{eval_path}' has conflicting split '{record.split}'")

        eval_set = eval_rows
    else:
        if config.dataset is None:
            raise LoadError("Config is missing a dataset path")
        dataset_path = config.resolve_path(config.dataset)
        rows = load_jsonl(dataset_path)
        if not rows:
            raise LoadError(f"Dataset file is empty: {dataset_path}")

        labeled_flags = [row.split is not None for row in rows]
        if any(labeled_flags) and not all(labeled_flags):
            raise LoadError(f"Dataset '{dataset_path}' mixes rows with and without a 'split' field")

        if all(labeled_flags):
            train = [row for row in rows if row.split == "train"]
            val = [row for row in rows if row.split == "val"]
            eval_set = [row for row in rows if row.split == "eval"]
        else:
            train, eval_set = _split_unlabeled_records(rows, config.split.train_ratio, config.split.seed)
            val = []

    _validate_unique_ids([*train, *val, *eval_set])

    if not eval_set:
        raise LoadError("Dataset must contain at least one 'eval' example")
    if require_train and not train:
        raise LoadError("Dataset must contain at least one 'train' example for compilation")

    return DatasetSplits(train=train, val=val, eval=eval_set)


SMOKE_SAMPLE_RATIO = 0.15


def select_eval_subset(
    records: list[DatasetRecord],
    *,
    tag: str | None = None,
    sample: float | None = None,
    smoke: bool = False,
    seed: int = 42,
) -> list[DatasetRecord]:
    selected = list(records)
    if tag is not None:
        clean_tag = tag.strip()
        if not clean_tag:
            raise LoadError("--tag must not be blank.")
        selected = [record for record in selected if clean_tag in record.tags]
        if not selected:
            raise LoadError(f"No eval examples matched tag '{clean_tag}'.")

    ratio = SMOKE_SAMPLE_RATIO if (smoke and sample is None) else sample
    if ratio is not None:
        if not 0.0 < ratio <= 1.0:
            raise LoadError(f"--sample must be between 0.0 and 1.0, got {ratio}.")
        target_count = min(len(selected), max(1, round(len(selected) * ratio)))
        if target_count < len(selected):
            ranked = sorted(
                range(len(selected)),
                key=lambda idx: _bucket_score(selected[idx].id or str(idx), seed),
            )
            keep_indices = set(ranked[:target_count])
            selected = [record for idx, record in enumerate(selected) if idx in keep_indices]
    return selected


def record_to_example(record: DatasetRecord) -> dspy.Example:
    combined = {**record.expected, **record.inputs}
    return dspy.Example(**combined).with_inputs(*record.inputs.keys())


def parse_symbol_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise LoadError(f"Invalid symbol spec '{spec}': expected 'path_or_module:symbol'")
    target, symbol = spec.rsplit(":", 1)
    clean_target = target.strip()
    clean_symbol = symbol.strip()
    if not clean_target or not clean_symbol:
        raise LoadError(f"Invalid symbol spec '{spec}': both target and symbol must be non-empty")
    return clean_target, clean_symbol


def is_file_spec(target: str) -> bool:
    return target.endswith(".py") or "/" in target or "\\" in target


def _resolve_file_target(target: str, base_dir: Path) -> Path:
    path = Path(target)
    try:
        resolved = path.resolve() if path.is_absolute() else (base_dir / path).resolve()
        resolved_base = base_dir.resolve()
    except (OSError, RuntimeError) as exc:
        raise LoadError(f"Could not resolve Python file '{target}': {exc}") from exc
    if not resolved.is_relative_to(resolved_base):
        raise LoadError(f"Python file '{target}' must stay within config directory '{resolved_base}'")
    return resolved


def _reject_symlinked_components(path: Path) -> None:
    absolute_path = path.absolute()
    current = Path(absolute_path.anchor)
    for part in absolute_path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise LoadError(f"Python file path must not contain symlinks: {current}")


def _import_from_file(resolved_path: Path, base_dir: Path) -> Any:
    resolved_path = _resolve_file_target(str(resolved_path), base_dir)
    try:
        if supports_directory_descriptors():
            source_bytes = read_file_beneath(base_dir, resolved_path)
        else:
            _reject_symlinked_components(resolved_path)
            if not resolved_path.is_file():
                raise LoadError(f"Python file not found: {resolved_path}")
            descriptor = os.open(resolved_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(descriptor, "rb") as handle:
                source_bytes = handle.read()
    except LoadError:
        raise
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise LoadError(f"Python file path contains a symlink or non-directory component: {resolved_path}") from exc
        raise LoadError(f"Failed reading '{resolved_path}': {exc}") from exc

    # Append so user directory siblings never shadow stdlib or installed packages.
    parent_dir = str(resolved_path.parent)
    if parent_dir not in sys.path:
        sys.path.append(parent_dir)

    # Content hash + direct exec avoids stale .pyc / sys.modules entries when the entry file changes.
    content_hash = hashlib.sha256(source_bytes).hexdigest()
    module_name = f"_dspy_gate_user_{sha256_prefix(f'{resolved_path}:{content_hash}', 12)}"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    module = types.ModuleType(module_name)
    module.__file__ = str(resolved_path)
    sys.modules[module_name] = module
    try:
        code = compile(source_bytes, str(resolved_path), "exec")
        exec(code, module.__dict__)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise LoadError(f"Failed importing '{resolved_path}': {exc}") from exc
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_symbol(spec: str, base_dir: Path) -> Any:
    target, symbol_name = parse_symbol_spec(spec)
    if is_file_spec(target):
        module = _import_from_file(_resolve_file_target(target, base_dir), base_dir)
    else:
        try:
            module = importlib.import_module(target)
        except Exception as exc:
            raise LoadError(f"Failed importing module '{target}': {exc}") from exc

    try:
        return getattr(module, symbol_name)
    except AttributeError as exc:
        raise LoadError(f"Symbol '{symbol_name}' not found in '{target}'") from exc
    except Exception as exc:
        raise LoadError(f"Failed accessing '{symbol_name}' in '{target}': {exc}") from exc


def load_pipeline_factory(spec: str, base_dir: Path) -> Callable[[], dspy.Module]:
    symbol = load_symbol(spec, base_dir)
    if isinstance(symbol, dspy.Module):
        raise LoadError(
            f"Pipeline '{spec}' must be a dspy.Module subclass or factory callable, not an instance"
        )
    if isinstance(symbol, type):
        if not issubclass(symbol, dspy.Module):
            raise LoadError(f"Pipeline class '{spec}' must subclass dspy.Module")
        factory: Callable[[], dspy.Module] = symbol
    elif callable(symbol):
        factory = symbol
    else:
        raise LoadError(f"Pipeline '{spec}' must be a dspy.Module subclass or factory callable")

    # Instantiate once up front so broken __init__ logic fails before optimization starts.
    try:
        instance = factory()
    except Exception as exc:
        raise LoadError(f"Failed instantiating pipeline '{spec}': {exc}") from exc
    if not isinstance(instance, dspy.Module):
        raise LoadError(f"Pipeline '{spec}' factory must return a dspy.Module, got {type(instance).__name__}")
    return factory


def load_metric(spec: str, base_dir: Path) -> Callable[..., Any]:
    symbol = load_symbol(spec, base_dir)
    if not callable(symbol):
        raise LoadError(f"Metric '{spec}' must be callable")
    return symbol
