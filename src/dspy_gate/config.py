import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from dspy_gate.models import ConfigError, is_valid_compile_id

ALLOWED_OPTIMIZERS = frozenset({"none", "bootstrap", "miprov2", "gepa"})


def _strip_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank")
    return stripped


def _validate_symbol_spec(spec: str) -> str:
    if ":" not in spec:
        raise ValueError("must use 'path_or_module:symbol' format")
    target, symbol = spec.rsplit(":", 1)
    clean_target = target.strip()
    clean_symbol = symbol.strip()
    if not clean_target or not clean_symbol:
        raise ValueError("both target and symbol must be non-empty")
    return f"{clean_target}:{clean_symbol}"


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelConfig(StrictConfigModel):
    name: str
    temperature: float | None = Field(default=0.0, ge=0.0)
    max_tokens: int | None = Field(default=None, gt=0)
    api_base: str | None = None
    timeout_s: float | None = Field(default=None, gt=0.0)
    num_retries: int | None = Field(default=None, ge=0)
    input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _strip_non_blank(value, "model.name")

    @field_validator("api_base")
    @classmethod
    def validate_api_base(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_non_blank(value, "model.api_base")

    @model_validator(mode="after")
    def validate_paired_pricing(self) -> "ModelConfig":
        has_input = self.input_cost_per_1m is not None
        has_output = self.output_cost_per_1m is not None
        if has_input != has_output:
            raise ValueError("input_cost_per_1m and output_cost_per_1m must both be set or both be null")
        return self


class MetricsConfig(StrictConfigModel):
    primary: str
    pass_threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    signatures: dict[str, str] = Field(default_factory=dict)

    @field_validator("primary")
    @classmethod
    def validate_primary_spec(cls, value: str) -> str:
        return _validate_symbol_spec(value)

    @field_validator("signatures")
    @classmethod
    def validate_signature_specs(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for name, spec in value.items():
            clean_name = _strip_non_blank(name, "signature metric name")
            if clean_name in cleaned:
                raise ValueError(f"duplicate signature metric name '{clean_name}'")
            cleaned[clean_name] = _validate_symbol_spec(spec)
        return cleaned


class BudgetsConfig(StrictConfigModel):
    min_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    max_accuracy_drop: float | None = Field(default=None, ge=0.0, le=1.0)
    min_confidence: float | None = Field(default=None, gt=0.5, lt=1.0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0.0)
    max_avg_cost_usd_per_1k: float | None = Field(default=None, ge=0.0)
    tag_min_accuracy: dict[str, float] = Field(default_factory=dict)

    @field_validator("tag_min_accuracy")
    @classmethod
    def validate_tag_min_accuracy(cls, values: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for name, threshold in values.items():
            clean_name = _strip_non_blank(name, "tag_min_accuracy tag")
            if clean_name in cleaned:
                raise ValueError(f"duplicate tag '{clean_name}' in tag_min_accuracy")
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"tag_min_accuracy['{clean_name}'] must be between 0.0 and 1.0, got {threshold}")
            cleaned[clean_name] = threshold
        return cleaned


class SplitConfig(StrictConfigModel):
    train_ratio: float = Field(default=0.5, gt=0.0, lt=1.0)
    seed: int = 42


class AutoWeightsConfig(StrictConfigModel):
    accuracy: float = Field(default=1.0, ge=0.0)
    cost: float = Field(default=0.1, ge=0.0)
    latency: float = Field(default=0.05, ge=0.0)


class OptimizersConfig(StrictConfigModel):
    reflection_model: ModelConfig | str | None = None
    auto_candidates: list[str] = Field(default_factory=lambda: ["bootstrap", "miprov2", "gepa"], min_length=1)
    max_bootstrapped_demos: int = Field(default=4, ge=0)
    max_labeled_demos: int = Field(default=4, ge=0)
    auto_level: Literal["light", "medium", "heavy"] = "light"
    auto_weights: AutoWeightsConfig = Field(default_factory=AutoWeightsConfig)

    @field_validator("reflection_model")
    @classmethod
    def normalize_reflection_model(cls, value: ModelConfig | str | None) -> ModelConfig | None:
        if isinstance(value, str):
            # Omit temperature so reasoning reflection models keep provider defaults.
            return ModelConfig(name=_strip_non_blank(value, "reflection_model"), temperature=None)
        return value

    @field_validator("auto_candidates")
    @classmethod
    def validate_auto_candidates(cls, candidates: list[str]) -> list[str]:
        seen: set[str] = set()
        for name in candidates:
            if name not in ALLOWED_OPTIMIZERS:
                allowed = ", ".join(sorted(ALLOWED_OPTIMIZERS))
                raise ValueError(f"unknown optimizer '{name}' (expected one of: {allowed})")
            if name in seen:
                raise ValueError(f"duplicate optimizer '{name}' in auto_candidates")
            seen.add(name)
        return candidates


class ExecutionConfig(StrictConfigModel):
    use_cache: bool = False
    max_errors: int = Field(default=0, ge=0)
    max_concurrency: int = Field(default=1, ge=1)


class GateConfig(StrictConfigModel):
    project: str
    pipeline: str
    metrics: MetricsConfig
    model: ModelConfig
    dataset: str | None = None
    train_dataset: str | None = None
    eval_dataset: str | None = None
    split: SplitConfig = Field(default_factory=SplitConfig)
    optimizers: OptimizersConfig = Field(default_factory=OptimizersConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    artifacts_dir: str = ".dspy_gate/artifacts"
    baseline_file: str | None = None
    baseline_id: str | None = None
    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @field_validator("project", "artifacts_dir")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return _strip_non_blank(value, info.field_name)

    @field_validator("dataset", "train_dataset", "eval_dataset", "baseline_file")
    @classmethod
    def validate_optional_paths(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _strip_non_blank(value, info.field_name)

    @field_validator("pipeline")
    @classmethod
    def validate_pipeline_spec(cls, value: str) -> str:
        return _validate_symbol_spec(value)

    @field_validator("baseline_id")
    @classmethod
    def validate_baseline_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not is_valid_compile_id(value):
            raise ValueError(f"invalid baseline_id '{value}'")
        return value

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "GateConfig":
        has_single = self.dataset is not None
        has_train = self.train_dataset is not None
        has_eval = self.eval_dataset is not None

        if has_single and (has_train or has_eval):
            raise ValueError("specify either 'dataset' or both 'train_dataset' and 'eval_dataset', not both")
        if not has_single and not (has_train and has_eval):
            raise ValueError("specify either 'dataset' or both 'train_dataset' and 'eval_dataset'")

        has_cost_budget = self.budgets.max_avg_cost_usd_per_1k is not None
        has_pricing = self.model.input_cost_per_1m is not None and self.model.output_cost_per_1m is not None
        if has_cost_budget and not has_pricing:
            raise ValueError("max_avg_cost_usd_per_1k requires model.input_cost_per_1m and model.output_cost_per_1m")

        return self

    def resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.base_dir / candidate).resolve()

    def resolve_output_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        configured_path = candidate if candidate.is_absolute() else self.base_dir / candidate
        if configured_path.is_symlink():
            raise ConfigError(f"Output path must not be a symlink: {configured_path}")

        try:
            base_dir = self.base_dir.resolve()
            resolved = configured_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise ConfigError(f"Could not resolve output path '{raw_path}': {exc}") from exc
        if not resolved.is_relative_to(base_dir):
            raise ConfigError(f"Output path '{raw_path}' must stay within config directory '{base_dir}'")
        return resolved

    @property
    def baseline_pointer_path(self) -> Path:
        if self.baseline_file is not None:
            return self.resolve_output_path(self.baseline_file)
        artifacts_dir = self.resolve_output_path(self.artifacts_dir)
        return self.resolve_output_path(str(artifacts_dir.parent / "baseline.json"))

    def config_hash(self) -> str:
        # Hash locally with stdlib so config.py stays independent of utils.py.
        payload = self.model_dump(mode="json", exclude={"base_dir", "baseline_id"})
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def load_config(path: Path) -> GateConfig:
    try:
        resolved = path.resolve()
        if not resolved.is_file():
            raise ConfigError(f"Config file not found: {resolved}")
        raw_text = resolved.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except ConfigError:
        raise
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read config '{path}': {exc}") from exc

    if raw_data is None:
        raise ConfigError(f"Config file is empty: {resolved}")
    if not isinstance(raw_data, dict):
        raise ConfigError(f"Config file must contain a YAML mapping: {resolved}")
    if "base_dir" in raw_data:
        raise ConfigError("Config field 'base_dir' is reserved and cannot be set in YAML")

    try:
        return GateConfig.model_validate({**raw_data, "base_dir": resolved.parent})
    except ValidationError as exc:
        raise ConfigError(f"Invalid config '{resolved}':\n{exc}") from exc
