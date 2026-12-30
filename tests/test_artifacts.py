from pathlib import Path

import dspy
import pytest

from dspy_gate.artifacts import ArtifactStore
from dspy_gate.models import ArtifactError, ArtifactManifest, EvalReport, MetricsSummary
from dspy_gate.utils import compute_pipeline_fingerprint


class _SigV1(dspy.Signature):
    """Classify alert severity."""

    alert_text: str = dspy.InputField()
    severity: str = dspy.OutputField()


class _SigV2(dspy.Signature):
    """Classify alert severity strictly from P1 to P4."""

    alert_text: str = dspy.InputField()
    severity: str = dspy.OutputField()


class _PipelineV1(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classify = dspy.Predict(_SigV1)


class _PipelineV2(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classify = dspy.Predict(_SigV2)


def _summary() -> MetricsSummary:
    return MetricsSummary(
        total_examples=1,
        passed_examples=1,
        error_examples=0,
        accuracy=1.0,
        pass_rate=1.0,
        p50_latency_ms=10.0,
        p95_latency_ms=10.0,
        usage_coverage=1.0,
    )


def _manifest(compile_id: str, fingerprint: str) -> ArtifactManifest:
    return ArtifactManifest(
        compile_id=compile_id,
        created_at="2026-12-29T08:50:00Z",
        project="demo",
        model="openai/gpt-4o-mini",
        optimizer="bootstrap",
        requested_optimizer="bootstrap",
        pass_threshold=1.0,
        dspy_version=dspy.__version__,
        python_version="3.12.0",
        config_hash="cfg",
        dataset_hash="ds",
        pipeline_fingerprint=fingerprint,
        metrics_summary=_summary(),
    )


def _report() -> EvalReport:
    return EvalReport(
        model="openai/gpt-4o-mini",
        pass_threshold=1.0,
        dataset_hash="ds",
        summary=_summary(),
        examples=[],
    )


def test_save_load_promote_and_immutability(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / ".dspy_gate" / "artifacts")
    module = _PipelineV1()
    fingerprint = compute_pipeline_fingerprint(module)
    compile_id = "20261229_085000Z_bootstrap_mock_abc123"

    assert store.get_baseline_id() is None
    saved_dir = store.save_artifact(module, _manifest(compile_id, fingerprint), _report())
    assert (saved_dir / "dspy_state.json").is_file()
    assert store.load_manifest(compile_id).compile_id == compile_id
    assert store.load_eval_report(compile_id).dataset_hash == "ds"

    with pytest.raises(ArtifactError):
        store.save_artifact(module, _manifest(compile_id, fingerprint), _report())

    store.promote_baseline(compile_id)
    assert store.get_baseline_id() == compile_id

    loaded = store.load_module_state(_PipelineV1(), compile_id, expected_fingerprint=fingerprint)
    assert isinstance(loaded, _PipelineV1)

    with pytest.raises(ArtifactError, match="uncompiled"):
        store.load_module_state(
            _PipelineV2(),
            compile_id,
            expected_fingerprint=compute_pipeline_fingerprint(_PipelineV2()),
        )


def test_rejects_traversal_symlinks_incomplete_promote_and_corrupt_pointer(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / ".dspy_gate" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    store = ArtifactStore(artifacts_dir)

    for bad_id in ["..", ".", "../escape", "bad/id", "bad\n"]:
        with pytest.raises(ArtifactError):
            store.validate_compile_id(bad_id)

    link_path = artifacts_dir / "symlink_id"
    link_path.symlink_to(tmp_path)
    with pytest.raises(ArtifactError):
        store.validate_compile_id("symlink_id")

    incomplete = artifacts_dir / "incomplete_1"
    incomplete.mkdir()
    (incomplete / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactError, match="incomplete"):
        store.promote_baseline("incomplete_1")

    store.baseline_pointer_path.parent.mkdir(parents=True, exist_ok=True)
    store.baseline_pointer_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ArtifactError):
        store.get_baseline_id()


def test_artifact_store_rejects_symlinked_output_paths(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    artifacts_link = tmp_path / "artifacts-link"
    artifacts_link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ArtifactError, match="must not contain symlinks"):
        ArtifactStore(artifacts_link)

    nested_artifacts = artifacts_link / "artifacts"
    with pytest.raises(ArtifactError, match="must not contain symlinks"):
        ArtifactStore(nested_artifacts)

    pointer_target = outside / "baseline.json"
    pointer_link = tmp_path / "baseline-link.json"
    pointer_link.symlink_to(pointer_target)
    with pytest.raises(ArtifactError, match="Baseline pointer path must not contain symlinks"):
        ArtifactStore(tmp_path / "artifacts", pointer_link)


def test_artifact_write_rejects_parent_symlink_added_after_store_creation(tmp_path: Path) -> None:
    root = tmp_path / "output"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    store = ArtifactStore(root / "artifacts")

    root.rename(tmp_path / "original-output")
    root.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ArtifactError, match="artifact staging directory"):
        store.save_artifact(_PipelineV1(), _manifest("race_case", "fp"), _report())
    assert not (outside / "artifacts").exists()


def test_artifact_read_rejects_parent_symlink_added_after_store_creation(tmp_path: Path) -> None:
    root = tmp_path / "output"
    root.mkdir()
    store = ArtifactStore(root / "artifacts")
    compile_id = "read_race"
    state_path = store.artifact_path(compile_id) / "dspy_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text("{}", encoding="utf-8")

    outside = tmp_path / "outside"
    external_state = outside / "artifacts" / compile_id / "dspy_state.json"
    external_state.parent.mkdir(parents=True)
    external_state.write_text('{"outside": true}', encoding="utf-8")
    root.rename(tmp_path / "original-output")
    root.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ArtifactError, match="symlink"):
        store.load_state_dict(compile_id)


def test_save_artifact_cleans_temp_dir_on_failure(tmp_path: Path) -> None:
    class _BrokenModule(dspy.Module):
        def save(self, path: str, save_program: bool = False, modules_to_serialize=None) -> None:
            raise RuntimeError("boom")

    artifacts_dir = tmp_path / ".dspy_gate" / "artifacts"
    store = ArtifactStore(artifacts_dir)
    with pytest.raises(ArtifactError, match="boom"):
        store.save_artifact(_BrokenModule(), _manifest("run_fail_1", "fp"), _report())

    assert list(artifacts_dir.iterdir()) == []


def test_rejects_symlinked_files_bad_schema_version_and_corrupt_promotion(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / ".dspy_gate" / "artifacts")
    compile_id = "20261229_085000Z_bootstrap_mock_bad123"
    artifact_dir = store.artifacts_dir / compile_id
    artifact_dir.mkdir(parents=True)

    (artifact_dir / "dspy_state.json").write_text("{}", encoding="utf-8")
    (artifact_dir / "manifest.json").write_text('{"schema_version": 99}', encoding="utf-8")
    (artifact_dir / "eval_results.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactError, match="schema_version"):
        store.load_manifest(compile_id)
    with pytest.raises(ArtifactError, match="schema_version"):
        store.promote_baseline(compile_id)

    outside = tmp_path / "secret.json"
    outside.write_text('{"schema_version": 1}', encoding="utf-8")
    (artifact_dir / "dspy_state.json").unlink()
    (artifact_dir / "dspy_state.json").symlink_to(outside)
    with pytest.raises(ArtifactError, match="symlink"):
        store.load_module_state(_PipelineV1(), compile_id)


def test_load_state_dict_happy_path_and_guards(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / ".dspy_gate" / "artifacts")
    compile_id = "20261229_085000Z_bootstrap_mock_state1"
    artifact_dir = store.artifacts_dir / compile_id
    artifact_dir.mkdir(parents=True)

    state_file = artifact_dir / "dspy_state.json"
    state_file.write_text('{"classify": {"signature": {"instructions": "ok"}, "demos": []}}', encoding="utf-8")
    assert store.load_state_dict(compile_id)["classify"]["signature"]["instructions"] == "ok"

    for bad_body in ("[]", '{"a": NaN}', "{not json"):
        state_file.write_text(bad_body, encoding="utf-8")
        with pytest.raises(ArtifactError):
            store.load_state_dict(compile_id)

    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    state_file.unlink()
    state_file.symlink_to(outside)
    with pytest.raises(ArtifactError, match="symlink"):
        store.load_state_dict(compile_id)
