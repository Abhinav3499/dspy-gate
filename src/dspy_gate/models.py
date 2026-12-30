from dataclasses import dataclass
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EXIT_PASS = 0
EXIT_GATE_FAILED = 1
EXIT_ERROR = 2

FLOAT_EPSILON = 1e-9
SCHEMA_VERSION = 1
COMPILE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z")

SplitName = Literal["train", "val", "eval"]


class DspyGateError(Exception):
    """Base error for conditions that should exit with code 2."""


class ConfigError(DspyGateError):
    """Invalid gate configuration or missing required pricing/fields."""


class LoadError(DspyGateError):
    """Failed to load a pipeline, metric callable, or dataset file."""


class ArtifactError(DspyGateError):
    """Invalid, missing, corrupt, or incompatible artifact snapshot."""


class OptimizerUnavailableError(DspyGateError):
    """Requested optimizer cannot run in the current environment or data split."""


class EvaluationError(DspyGateError):
    """Fatal evaluation failure such as bad metric output or missing usage."""


def is_valid_compile_id(compile_id: str) -> bool:
    return bool(COMPILE_ID_PATTERN.fullmatch(compile_id))


def _check_finite_floats(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("must not contain NaN or Infinity")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite_floats(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_finite_floats(item)


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str | None = None
    inputs: dict[str, Any]
    expected: dict[str, Any]
    split: SplitName | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("id must not be blank")
        return stripped

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            tag = raw.strip()
            if not tag:
                raise ValueError("tags must not contain blank values")
            if tag not in seen:
                cleaned.append(tag)
                seen.add(tag)
        return cleaned

    @field_validator("inputs", "expected")
    @classmethod
    def validate_non_empty_mapping(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("must not be empty")
        _check_finite_floats(value)
        return value


@dataclass(frozen=True)
class DatasetSplits:
    train: list[DatasetRecord]
    val: list[DatasetRecord]
    eval: list[DatasetRecord]


class BaselinePointer(BaseModel):
    schema_version: int = SCHEMA_VERSION
    compile_id: str
    promoted_at: str

    @field_validator("compile_id")
    @classmethod
    def validate_compile_id(cls, value: str) -> str:
        if not is_valid_compile_id(value):
            raise ValueError(f"invalid compile_id '{value}'")
        return value


class StageResult(BaseModel):
    stage: str
    call_index: int = 1
    passed: bool | None = None
    score: float | None = None
    feedback: str | None = None
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ExampleResult(BaseModel):
    example_id: str
    passed: bool
    score: float
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    feedback: str | None = None
    error: str | None = None
    inputs: dict[str, Any]
    expected: dict[str, Any]
    predicted: dict[str, Any]
    stage_results: list[StageResult] = Field(default_factory=list)
    first_failure_stage: str | None = None
    tags: list[str] = Field(default_factory=list)


class MetricsSummary(BaseModel):
    total_examples: int
    passed_examples: int
    error_examples: int
    accuracy: float
    pass_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_input_tokens: float | None = None
    avg_output_tokens: float | None = None
    usage_coverage: float
    est_cost_per_1k_usd: float | None = None


class ArtifactManifest(BaseModel):
    schema_version: int = SCHEMA_VERSION
    compile_id: str
    created_at: str
    git_sha: str | None = None
    project: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    optimizer: str
    requested_optimizer: str
    reflection_model: str | None = None
    pass_threshold: float
    dspy_version: str
    python_version: str
    config_hash: str
    dataset_hash: str
    pipeline_hash: str | None = None
    pipeline_fingerprint: str
    metrics_summary: MetricsSummary

    @field_validator("compile_id")
    @classmethod
    def validate_compile_id(cls, value: str) -> str:
        if not is_valid_compile_id(value):
            raise ValueError(f"invalid compile_id '{value}'")
        return value


class EvalReport(BaseModel):
    schema_version: int = SCHEMA_VERSION
    model: str
    pass_threshold: float
    dataset_hash: str
    summary: MetricsSummary
    examples: list[ExampleResult]


class BudgetCheckResult(BaseModel):
    name: str
    status: Literal["PASS", "FAIL", "SKIPPED"]
    actual: float | None = None
    threshold: float | None = None
    message: str


class FlippedCase(BaseModel):
    example_id: str
    direction: Literal["PASS -> FAIL", "FAIL -> PASS"]
    baseline_score: float
    candidate_score: float
    first_failure_stage: str | None = None
    note: str | None = None


class PairedStats(BaseModel):
    paired_examples: int
    pass_to_fail: int
    fail_to_pass: int
    mcnemar_p_value: float
    mean_score_delta: float
    ci_level: float
    ci_low: float
    ci_high: float
    significant_regression: bool


class StateDiff(BaseModel):
    predictor: str
    instructions_diff: str = ""
    baseline_demo_count: int = 0
    candidate_demo_count: int = 0
    demos_diff: str = ""


class SliceSummary(BaseModel):
    tag: str
    total_examples: int
    passed_examples: int
    accuracy: float
    pass_rate: float


class DiffReport(BaseModel):
    project: str
    baseline_id: str | None = None
    baseline_model: str | None = None
    candidate_id: str | None = None
    candidate_model: str
    baseline_summary: MetricsSummary | None = None
    candidate_summary: MetricsSummary
    budget_checks: list[BudgetCheckResult]
    flips: list[FlippedCase]
    stage_failure_counts: dict[str, int]
    paired_stats: PairedStats | None = None
    state_diffs: list[StateDiff] = Field(default_factory=list)
    slice_summaries: list[SliceSummary] = Field(default_factory=list)
    added_example_ids: list[str] = Field(default_factory=list)
    removed_example_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    passed: bool


class MigrationRow(BaseModel):
    label: str
    model: str
    compile_id: str | None = None
    summary: MetricsSummary


class MigrationReport(BaseModel):
    project: str
    baseline_id: str
    target_model: str
    optimizer: str
    requested_optimizer: str
    rows: list[MigrationRow]
    raw_accuracy_drop: float
    accuracy_recovered: float
    recovery_pct: float | None = None
    cost_savings_per_1k_usd: float | None = None
    cost_savings_pct: float | None = None
    budget_checks: list[BudgetCheckResult] = Field(default_factory=list)
    promoted: bool = False
