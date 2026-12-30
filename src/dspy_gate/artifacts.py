import errno
import json
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

import dspy
from pydantic import BaseModel, ValidationError

from dspy_gate.models import (
    SCHEMA_VERSION,
    ArtifactError,
    ArtifactManifest,
    BaselinePointer,
    EvalReport,
    is_valid_compile_id,
)
from dspy_gate.safe_paths import (
    descriptor_path,
    open_directory,
    read_file_beneath,
    supports_directory_descriptors,
    write_file_at,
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


def _dump_json_at(directory_fd: int, filename: str, payload: BaseModel) -> None:
    try:
        text = json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False) + "\n"
        write_file_at(directory_fd, filename, text)
    except (OSError, TypeError, ValueError) as exc:
        raise ArtifactError(f"Failed writing artifact file '{filename}': {exc}") from exc


def _entry_is_symlink(directory_fd: int, name: str) -> bool:
    try:
        mode = os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(mode)


def _same_directory_entry(directory_fd: int, name: str, expected_fd: int) -> bool:
    try:
        entry_fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
    except OSError:
        return False
    try:
        entry = os.fstat(entry_fd)
        expected = os.fstat(expected_fd)
        return (entry.st_dev, entry.st_ino) == (expected.st_dev, expected.st_ino)
    finally:
        os.close(entry_fd)


def _ensure_regular_file(path: Path, expected_parent: Path) -> None:
    if path.is_symlink():
        raise ArtifactError(f"Artifact file must not be a symlink: {path}")
    if not path.is_file():
        raise ArtifactError(f"Artifact file not found: {path}")
    if path.resolve().parent != expected_parent.resolve():
        raise ArtifactError(f"Artifact file escapes expected directory: {path}")


def _read_artifact_bytes(path: Path, expected_parent: Path) -> bytes:
    if supports_directory_descriptors():
        try:
            return read_file_beneath(expected_parent, path)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ArtifactError(f"Artifact path contains a symlink or non-directory component: {path}") from exc
            raise
    _ensure_regular_file(path, expected_parent)
    return path.read_bytes()


def _load_json_model(path: Path, expected_parent: Path, model_cls: type[_ModelT]) -> _ModelT:
    try:
        raw_text = _read_artifact_bytes(path, expected_parent).decode("utf-8")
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
    if supports_directory_descriptors():
        parent_fd = open_directory(target.parent, create=True)
        tmp_name = f".tmp_{target.name}_{uuid4().hex}"
        try:
            if _entry_is_symlink(parent_fd, target.name):
                raise ArtifactError(f"Output file must not be a symlink: {target}")
            _dump_json_at(parent_fd, tmp_name, payload)
            if _entry_is_symlink(parent_fd, target.name):
                raise ArtifactError(f"Output file must not be a symlink: {target}")
            os.rename(tmp_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        finally:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
            os.close(parent_fd)
        return

    tmp_path = target.parent / f".tmp_{target.name}_{uuid4().hex}"
    try:
        _reject_symlinked_components(target.parent, "Output directory")
        if target.is_symlink():
            raise ArtifactError(f"Output file must not be a symlink: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        _reject_symlinked_components(target.parent, "Output directory")
        _dump_json(tmp_path, payload)
        _reject_symlinked_components(target.parent, "Output directory")
        if target.is_symlink():
            raise ArtifactError(f"Output file must not be a symlink: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists() or tmp_path.is_symlink():
            tmp_path.unlink(missing_ok=True)
        raise


def _reject_symlinked_components(path: Path, description: str) -> None:
    absolute_path = path.absolute()
    current = Path(absolute_path.anchor)
    for part in absolute_path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise ArtifactError(f"{description} path must not contain symlinks: {current}")


class ArtifactStore:
    def __init__(self, artifacts_dir: Path, baseline_pointer_path: Path | None = None) -> None:
        _reject_symlinked_components(artifacts_dir, "Artifact directory")
        if baseline_pointer_path is not None:
            _reject_symlinked_components(baseline_pointer_path, "Baseline pointer")
        self.artifacts_dir = Path(os.path.abspath(artifacts_dir))
        self.baseline_pointer_path = (
            Path(os.path.abspath(baseline_pointer_path))
            if baseline_pointer_path is not None
            else self.artifacts_dir.parent / "baseline.json"
        )

    def validate_compile_id(self, compile_id: str) -> str:
        if not is_valid_compile_id(compile_id):
            raise ArtifactError(f"Invalid compile_id '{compile_id}'")
        candidate = self.artifacts_dir / compile_id
        if candidate.is_symlink():
            raise ArtifactError(f"Artifact path must not be a symlink: {candidate}")
        if candidate.parent != self.artifacts_dir:
            raise ArtifactError(f"Artifact path escapes artifacts directory: '{compile_id}'")
        return compile_id

    def artifact_path(self, compile_id: str) -> Path:
        self.validate_compile_id(compile_id)
        return self.artifacts_dir / compile_id

    def save_artifact(
        self,
        module: dspy.Module,
        manifest: ArtifactManifest,
        eval_report: EvalReport,
    ) -> Path:
        self.validate_compile_id(manifest.compile_id)
        if supports_directory_descriptors():
            saved_path = self._save_artifact_with_directory_descriptors(module, manifest, eval_report)
            if saved_path is not None:
                return saved_path

        target_dir = self.artifact_path(manifest.compile_id)
        if target_dir.exists() or target_dir.is_symlink():
            raise ArtifactError(f"Artifact '{manifest.compile_id}' already exists (artifacts are immutable)")

        try:
            _reject_symlinked_components(self.artifacts_dir, "Artifact directory")
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            _reject_symlinked_components(self.artifacts_dir, "Artifact directory")
            tmp_dir = self.artifacts_dir / f".tmp_{uuid4().hex}"
            tmp_dir.mkdir()
        except OSError as exc:
            raise ArtifactError(f"Failed creating artifact staging directory: {exc}") from exc

        try:
            try:
                _reject_symlinked_components(tmp_dir, "Artifact staging directory")
                module.save(str(tmp_dir / STATE_FILENAME), save_program=False)
            except Exception as exc:
                raise ArtifactError(f"Failed saving DSPy module state: {exc}") from exc

            _dump_json(tmp_dir / MANIFEST_FILENAME, manifest)
            _dump_json(tmp_dir / EVAL_RESULTS_FILENAME, eval_report)

            # Re-check right before replace so an empty directory is never silently overwritten.
            _reject_symlinked_components(self.artifacts_dir, "Artifact directory")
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

    def _save_artifact_with_directory_descriptors(
        self,
        module: dspy.Module,
        manifest: ArtifactManifest,
        eval_report: EvalReport,
    ) -> Path | None:
        try:
            artifacts_fd = open_directory(self.artifacts_dir, create=True)
        except OSError as exc:
            raise ArtifactError(f"Failed creating artifact staging directory: {exc}") from exc
        staging_name = f".tmp_{uuid4().hex}"
        staging_fd: int | None = None
        staging_path: Path | None = None
        artifacts_root = descriptor_path(artifacts_fd)
        try:
            if _entry_is_symlink(artifacts_fd, manifest.compile_id):
                raise ArtifactError(f"Artifact path must not be a symlink: {manifest.compile_id}")
            try:
                os.stat(manifest.compile_id, dir_fd=artifacts_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ArtifactError(
                    f"Artifact '{manifest.compile_id}' already exists (artifacts are immutable)"
                )

            os.mkdir(staging_name, 0o700, dir_fd=artifacts_fd)
            staging_fd = os.open(
                staging_name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=artifacts_fd,
            )
            stage_root = descriptor_path(staging_fd)
            if artifacts_root is not None:
                staging_path = artifacts_root / staging_name
            if stage_root is None or artifacts_root is None:
                os.rmdir(staging_name, dir_fd=artifacts_fd)
                return None

            try:
                module.save(str(stage_root / STATE_FILENAME), save_program=False)
            except Exception as exc:
                raise ArtifactError(f"Failed saving DSPy module state: {exc}") from exc

            _dump_json_at(staging_fd, MANIFEST_FILENAME, manifest)
            _dump_json_at(staging_fd, EVAL_RESULTS_FILENAME, eval_report)

            if not _same_directory_entry(artifacts_fd, staging_name, staging_fd):
                raise ArtifactError("Artifact staging directory changed before commit")
            if _entry_is_symlink(artifacts_fd, manifest.compile_id):
                raise ArtifactError(f"Artifact path must not be a symlink: {manifest.compile_id}")
            try:
                os.stat(manifest.compile_id, dir_fd=artifacts_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ArtifactError(
                    f"Artifact '{manifest.compile_id}' already exists (artifacts are immutable)"
                )
            os.rename(
                staging_name,
                manifest.compile_id,
                src_dir_fd=artifacts_fd,
                dst_dir_fd=artifacts_fd,
            )
            if not _same_directory_entry(artifacts_fd, manifest.compile_id, staging_fd):
                raise ArtifactError("Committed artifact directory does not match the staged directory")
            return self.artifacts_dir / manifest.compile_id
        except OSError as exc:
            raise ArtifactError(f"Failed creating artifact staging directory: {exc}") from exc
        finally:
            if staging_fd is not None:
                os.close(staging_fd)
            if staging_path is not None and staging_path.exists():
                shutil.rmtree(staging_path, ignore_errors=True)
            os.close(artifacts_fd)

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
            raw_text = _read_artifact_bytes(state_path, artifact_dir).decode("utf-8")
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
        try:
            raw_text = _read_artifact_bytes(state_path, artifact_dir).decode("utf-8")
            state = json.loads(raw_text, parse_constant=_reject_json_constant)
            if not isinstance(state, dict):
                raise ArtifactError(f"Artifact state must contain a JSON object: {state_path}")
            module.load_state(state, allow_unsafe_lm_state=False)
        except ArtifactError:
            raise
        except Exception as exc:
            raise ArtifactError(f"Failed loading state from '{compile_id}': {exc}") from exc
        return module

    def get_baseline_id(self) -> str | None:
        if not self.baseline_pointer_path.exists() and not self.baseline_pointer_path.is_symlink():
            return None
        pointer = _load_json_model(
            self.baseline_pointer_path,
            self.baseline_pointer_path.parent,
            BaselinePointer,
        )
        return self.validate_compile_id(pointer.compile_id)

    @property
    def baseline_lock_path(self) -> Path:
        return self.baseline_pointer_path.with_name(f"{self.baseline_pointer_path.name}.lock")

    def promote_baseline(self, compile_id: str, promoted_at: str | None = None) -> Path:
        target_dir = self.artifact_path(compile_id)
        _ensure_regular_file(target_dir / STATE_FILENAME, target_dir)
        self.load_manifest(compile_id)
        self.load_eval_report(compile_id)

        pointer = BaselinePointer(
            compile_id=compile_id,
            promoted_at=promoted_at or utc_now_iso(),
        )
        try:
            with _file_lock(self.baseline_lock_path):
                _write_model_atomic(self.baseline_pointer_path, pointer)
        except OSError as exc:
            raise ArtifactError(f"Failed updating baseline pointer '{self.baseline_pointer_path}': {exc}") from exc
        return self.baseline_pointer_path


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    if lock_path.is_symlink():
        raise ArtifactError(f"Lock file must not be a symlink: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ArtifactError(f"Lock file must not be a symlink: {lock_path}") from exc
        raise
    with os.fdopen(fd, "a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
