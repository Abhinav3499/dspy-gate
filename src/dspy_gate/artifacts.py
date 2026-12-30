import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil
from typing import Any, TypeVar
from uuid import uuid4

import dspy
from pydantic import BaseModel, ValidationError

from dspy_gate.models import (
    ArtifactError,
    ArtifactManifest,
    BaselinePointer,
    EvalReport,
    SCHEMA_VERSION,
    is_valid_compile_id,
)
from dspy_gate.utils import utc_now_iso

STATE_FILENAME = "dspy_state.json"
MANIFEST_FILENAME = "manifest.json"
EVAL_RESULTS_FILENAME = "eval_results.json"
REQUIRED_ARTIFACT_FILES = (STATE_FILENAME, MANIFEST_FILENAME, EVAL_RESULTS_FILENAME)

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant '{token}' is not allowed")


def _dump_json(path: Path, payload: BaseModel) -> None:
    try:
        text = json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        raise ArtifactError(f"Failed writing artifact file '{path}': {exc}") from exc


def _ensure_regular_file(path: Path, expected_parent: Path) -> None:
    if path.is_symlink():
        raise ArtifactError(f"Artifact file must not be a symlink: {path}")
    if not path.is_file():
        raise ArtifactError(f"Artifact file not found: {path}")
    if path.resolve().parent != expected_parent.resolve():
        raise ArtifactError(f"Artifact file escapes expected directory: {path}")


def _load_json_model(path: Path, expected_parent: Path, model_cls: type[_ModelT]) -> _ModelT:
    try:
        _ensure_regular_file(path, expected_parent)
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except ArtifactError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ArtifactError(f"Failed reading artifact file '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ArtifactError(f"Artifact file must contain a JSON object: {path}")

    raw_version = data.get("schema_version")
    if type(raw_version) is not int or raw_version != SCHEMA_VERSION:
        raise ArtifactError(
            f"Unsupported schema_version {raw_version!r} in '{path}' (expected {SCHEMA_VERSION})"
        )

    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        raise ArtifactError(f"Invalid artifact schema in '{path}': {exc}") from exc


def _write_model_atomic(target: Path, payload: BaseModel) -> None:
    tmp_path = target.parent / f".tmp_{target.name}_{uuid4().hex}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _dump_json(tmp_path, payload)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists() or tmp_path.is_symlink():
            tmp_path.unlink(missing_ok=True)
        raise


class ArtifactStore:
    def __init__(self, artifacts_dir: Path, baseline_pointer_path: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir.resolve()
        self.baseline_pointer_path = (
            baseline_pointer_path.resolve()
            if baseline_pointer_path is not None
            else self.artifacts_dir.parent / "baseline.json"
        )

    def validate_compile_id(self, compile_id: str) -> str:
        if not is_valid_compile_id(compile_id):
            raise ArtifactError(f"Invalid compile_id '{compile_id}'")
        candidate = self.artifacts_dir / compile_id
        if candidate.is_symlink():
            raise ArtifactError(f"Artifact path must not be a symlink: {candidate}")
        if candidate.resolve().parent != self.artifacts_dir:
            raise ArtifactError(f"Artifact path escapes artifacts directory: '{compile_id}'")
        return compile_id

    def artifact_path(self, compile_id: str) -> Path:
        self.validate_compile_id(compile_id)
        return self.artifacts_dir / compile_id

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        try:
            import fcntl
        except ImportError:
            yield
            return
        lock_dir = self.baseline_pointer_path.parent
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f".{self.baseline_pointer_path.name}.lock"
        with lock_path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield

    def save_artifact(
        self,
        module: dspy.Module,
        manifest: ArtifactManifest,
        eval_report: EvalReport,
    ) -> Path:
        target_dir = self.artifact_path(manifest.compile_id)
        if target_dir.exists() or target_dir.is_symlink():
            raise ArtifactError(f"Artifact '{manifest.compile_id}' already exists (artifacts are immutable)")

        try:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir = self.artifacts_dir / f".tmp_{uuid4().hex}"
            tmp_dir.mkdir()
        except OSError as exc:
            raise ArtifactError(f"Failed creating artifact staging directory: {exc}") from exc

        try:
            try:
                module.save(str(tmp_dir / STATE_FILENAME), save_program=False)
            except Exception as exc:
                raise ArtifactError(f"Failed saving DSPy module state: {exc}") from exc

            _dump_json(tmp_dir / MANIFEST_FILENAME, manifest)
            _dump_json(tmp_dir / EVAL_RESULTS_FILENAME, eval_report)

            # Re-check right before replace so an empty directory is never silently overwritten.
            if target_dir.exists() or target_dir.is_symlink():
                raise ArtifactError(f"Artifact '{manifest.compile_id}' already exists (artifacts are immutable)")
            try:
                os.replace(tmp_dir, target_dir)
            except OSError as exc:
                raise ArtifactError(f"Failed committing artifact '{manifest.compile_id}': {exc}") from exc
        except BaseException:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        return target_dir

    def load_manifest(self, compile_id: str) -> ArtifactManifest:
        artifact_dir = self.artifact_path(compile_id)
        manifest = _load_json_model(artifact_dir / MANIFEST_FILENAME, artifact_dir, ArtifactManifest)
        if manifest.compile_id != compile_id:
            raise ArtifactError(
                f"Manifest compile_id '{manifest.compile_id}' does not match directory '{compile_id}'"
            )
        return manifest

    def load_eval_report(self, compile_id: str) -> EvalReport:
        artifact_dir = self.artifact_path(compile_id)
        return _load_json_model(artifact_dir / EVAL_RESULTS_FILENAME, artifact_dir, EvalReport)

    def load_state_dict(self, compile_id: str) -> dict[str, Any]:
        artifact_dir = self.artifact_path(compile_id)
        state_path = artifact_dir / STATE_FILENAME
        try:
            _ensure_regular_file(state_path, artifact_dir)
            raw_text = state_path.read_text(encoding="utf-8")
            data = json.loads(raw_text, parse_constant=_reject_json_constant)
        except ArtifactError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError(f"Failed reading artifact state '{state_path}': {exc}") from exc
        if not isinstance(data, dict):
            raise ArtifactError(f"Artifact state must contain a JSON object: {state_path}")
        return data

    def load_module_state(
        self,
        module: dspy.Module,
        compile_id: str,
        *,
        expected_fingerprint: str | None = None,
    ) -> dspy.Module:
        artifact_dir = self.artifact_path(compile_id)
        if expected_fingerprint is not None:
            manifest = self.load_manifest(compile_id)
            if manifest.pipeline_fingerprint != expected_fingerprint:
                raise ArtifactError(
                    f"Pipeline signatures or instructions do not match artifact '{compile_id}'. "
                    "Use --uncompiled to evaluate the updated pipeline directly or compile a new candidate."
                )

        state_path = artifact_dir / STATE_FILENAME
        _ensure_regular_file(state_path, artifact_dir)
        try:
            module.load(str(state_path), allow_pickle=False, allow_unsafe_lm_state=False)
        except Exception as exc:
            raise ArtifactError(f"Failed loading state from '{compile_id}': {exc}") from exc
        return module

    def get_baseline_id(self) -> str | None:
        if not self.baseline_pointer_path.exists() and not self.baseline_pointer_path.is_symlink():
            return None
        if self.baseline_pointer_path.is_symlink() and not self.baseline_pointer_path.exists():
            return None
        pointer = _load_json_model(
            self.baseline_pointer_path,
            self.baseline_pointer_path.parent,
            BaselinePointer,
        )
        return self.validate_compile_id(pointer.compile_id)

    def promote_baseline(self, compile_id: str, promoted_at: str | None = None) -> Path:
        target_dir = self.artifact_path(compile_id)
        _ensure_regular_file(target_dir / STATE_FILENAME, target_dir)
        self.load_manifest(compile_id)
        self.load_eval_report(compile_id)

        pointer = BaselinePointer(
            compile_id=compile_id,
            promoted_at=promoted_at or utc_now_iso(),
        )
        with self._file_lock():
            try:
                _write_model_atomic(self.baseline_pointer_path, pointer)
            except OSError as exc:
                raise ArtifactError(f"Failed updating baseline pointer '{self.baseline_pointer_path}': {exc}") from exc
        return self.baseline_pointer_path
