# `dspy-gate` — Low-Level Design (LLD)

This document specifies exact schemas, module interfaces, algorithms, error handling, CLI flags, CI workflow, and tests for `dspy-gate`. Target runtime: Python `>=3.10`, DSPy `>=3.0` (verify exact DSPy kwarg behavior against the installed 3.5.x release during Milestone 1).

All file reads and writes use `encoding="utf-8"`.

---

## 1. Repository Layout & Packaging

```text
dspy-gate/
├── pyproject.toml
├── README.md
├── docs/
│   ├── HLD.md
│   ├── LLD.md
│   ├── spec.md
│   └── reviews/
├── .github/
│   └── workflows/
│       └── dspy-gate.yml
├── examples/
│   └── incident_triage/
│       ├── gate.yaml
│       ├── pipeline.py
│       ├── metrics.py
│       └── dataset.jsonl
├── src/
│   └── dspy_gate/
│       ├── __init__.py          # Exports __version__ from package metadata
│       ├── models.py
│       ├── config.py
│       ├── utils.py
│       ├── loader.py
│       ├── artifacts.py
│       ├── attribution.py
│       ├── runner.py
│       ├── optimizers.py
│       ├── reporter.py
│       └── cli.py
└── tests/
    ├── conftest.py
    ├── test_utils.py
    ├── test_config.py
    ├── test_loader.py
    ├── test_artifacts.py
    ├── test_attribution.py
    ├── test_runner.py
    ├── test_optimizers.py
    ├── test_reporter.py
    └── test_cli.py
```

`pyproject.toml`:
- Build backend: `hatchling` (`packages = ["src/dspy_gate"]`).
- `name = "dspy-gate"`, `version = "0.1.0"`, `requires-python = ">=3.10"`.
- Runtime dependencies: `dspy>=3.5`, `typer>=0.12`, `pydantic>=2.0`, `pyyaml>=6.0`, `rich>=13.0`.
- Optional extras:
  - `dev = ["pytest>=8.0"]`
  - `gepa = ["gepa"]`
- Console script: `dspy-gate = "dspy_gate.cli:app"`.

---

## 2. Exit Codes and Exception Hierarchy (`models.py`)

```python
EXIT_PASS = 0
EXIT_GATE_FAILED = 1
EXIT_ERROR = 2

FLOAT_EPSILON = 1e-9
SCHEMA_VERSION = 1
COMPILE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z")
```

Shared dataset types `DatasetRecord` and `DatasetSplits` (detailed in §4.1–4.2) also live in `models.py` so `utils.py`, `loader.py`, `runner.py`, and `optimizers.py` stay strictly acyclic. `COMPILE_ID_PATTERN` is always checked with `.fullmatch(...)` (rejecting trailing newlines).

Exception hierarchy (all inherit from `DspyGateError` and map to `EXIT_ERROR` = `2` in `cli.py`):
- `DspyGateError(Exception)`
- `ConfigError(DspyGateError)` — invalid YAML, schema violation, unknown key, missing required file/pricing, invalid optimizer name
- `LoadError(DspyGateError)` — invalid `target:symbol` spec, import failure, invalid pipeline/metric type, bad dataset row or split
- `ArtifactError(DspyGateError)` — invalid `compile_id`, missing artifact, corrupt JSON, unsupported `schema_version`, `pipeline_fingerprint` mismatch, incompatible `dspy_state.json`
- `OptimizerUnavailableError(DspyGateError)` — optimizer unavailable in installed DSPy/Python environment or zero available candidates in `auto`
- `EvaluationError(DspyGateError)` — empty eval set, invalid metric return value/range, `error_examples > max_errors`, or missing/incomplete token usage under cost budget

---

## 3. Configuration Schema (`config.py`)

All Pydantic config models inherit from a small base with:
```python
model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
```

### 3.1 `gate.yaml` Example
```yaml
project: incident-triage
pipeline: pipeline.py:IncidentTriagePipeline
dataset: dataset.jsonl
train_dataset: null
eval_dataset: null

split:
  train_ratio: 0.5
  seed: 42

model:
  name: openai/gpt-4o-mini
  temperature: 0.0
  max_tokens: null
  api_base: null
  timeout_s: null
  num_retries: null
  input_cost_per_1m: 0.15
  output_cost_per_1m: 0.60

metrics:
  primary: metrics.py:overall_score
  pass_threshold: 1.0
  signatures:
    classify_severity: metrics.py:check_severity
    extract_service: metrics.py:check_service

optimizers:
  reflection_model: null
  auto_candidates: [bootstrap, miprov2, gepa]
  max_bootstrapped_demos: 4
  max_labeled_demos: 4
  auto_level: light
  auto_weights:
    accuracy: 1.0
    cost: 0.1
    latency: 0.05

budgets:
  min_accuracy: 0.80
  max_accuracy_drop: 0.03
  max_p95_latency_ms: 2500
  max_avg_cost_usd_per_1k: 0.50

execution:
  use_cache: false
  max_errors: 0
  max_concurrency: 1

artifacts_dir: .dspy_gate/artifacts
baseline_file: null          # Defaults to <artifacts_dir>/../baseline.json
baseline_id: null            # Optional pinned compile_id (overrides baseline.json)
```

### 3.2 Pydantic Models & Validation Rules
- `ModelConfig`:
  - `name: str` (`min_length=1`)
  - `temperature: float | None = 0.0` (`>= 0.0` when set; pass `null` for reasoning models like `o1`/`o3`/`gpt-5`)
  - `max_tokens: int | None = None` (`> 0`)
  - `api_base: str | None = None`
  - `timeout_s: float | None = None` (`> 0`)
  - `num_retries: int | None = None` (`>= 0`)
  - `input_cost_per_1m: float | None = None` (`>= 0.0`)
  - `output_cost_per_1m: float | None = None` (`>= 0.0`)
  - Validator: `input_cost_per_1m` and `output_cost_per_1m` must either both be set or both be `None`.
- `MetricsConfig`:
  - `primary: str` (validated as `target:symbol` with non-empty target and attr)
  - `pass_threshold: float = 1.0` (`0.0 <= x <= 1.0`)
  - `signatures: dict[str, str] = Field(default_factory=dict)` (keys are **predictor attribute names** on the DSPy module; every value validated as `target:symbol`)
- `BudgetsConfig`:
  - `min_accuracy: float | None = None` (`0.0 <= x <= 1.0`)
  - `max_accuracy_drop: float | None = None` (`0.0 <= x <= 1.0`)
  - `max_p95_latency_ms: float | None = None` (`> 0.0`)
  - `max_avg_cost_usd_per_1k: float | None = None` (`>= 0.0`)
- `SplitConfig`: `train_ratio: float = 0.5` (`0.0 < x < 1.0`), `seed: int = 42`.
- `AutoWeightsConfig`: `accuracy: float = 1.0`, `cost: float = 0.1`, `latency: float = 0.05` (all `>= 0.0`).
- `OptimizersConfig`:
  - `reflection_model: ModelConfig | str | None = None` (if `str`, converted to `ModelConfig(name=value, temperature=None)`)
  - `auto_candidates: list[str] = Field(default_factory=lambda: ["bootstrap", "miprov2", "gepa"])` (`min_length=1`, no duplicates, each in `{"none", "bootstrap", "miprov2", "gepa"}`)
  - `max_bootstrapped_demos: int = 4` (`>= 0`)
  - `max_labeled_demos: int = 4` (`>= 0`)
  - `auto_level: Literal["light", "medium", "heavy"] = "light"`
  - `auto_weights: AutoWeightsConfig = Field(default_factory=AutoWeightsConfig)`
- `ExecutionConfig`: `use_cache: bool = False`, `max_errors: int = 0` (`>= 0`), `max_concurrency: int = 1` (`>= 1`; parallel evaluation is opt-in).
- `GateConfig`:
  - Required fields: `project: str` (non-empty after strip), `pipeline: str` (valid `target:symbol`), `metrics: MetricsConfig`, `model: ModelConfig`.
  - Optional fields with defaults: `dataset: str | None = None`, `train_dataset: str | None = None`, `eval_dataset: str | None = None`, `split: SplitConfig = Field(default_factory=SplitConfig)`, `optimizers: OptimizersConfig = Field(default_factory=OptimizersConfig)`, `budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)`, `execution: ExecutionConfig = Field(default_factory=ExecutionConfig)`, `artifacts_dir: str = ".dspy_gate/artifacts"`, `baseline_file: str | None = None`, `baseline_id: str | None = None`.
  - `base_dir: Path` (set in `load_config` to `config_path.resolve().parent`; rejected if present in raw YAML, excluded on serialization with `Field(exclude=True)`).
  - Cross-field validators:
    1. Exactly one dataset mode: EITHER `dataset` is set (and both `train_dataset`/`eval_dataset` are `None`), OR both `train_dataset` and `eval_dataset` are set (and `dataset` is `None`).
    2. If `budgets.max_avg_cost_usd_per_1k is not None`, both `model.input_cost_per_1m` and `model.output_cost_per_1m` must be set.
    3. If `baseline_id is not None`, validate against `COMPILE_ID_PATTERN` (raises `ConfigError` on invalid ID).
- Helper methods/properties:
  - `resolve_path(raw: str) -> Path`: `(self.base_dir / raw).resolve()` if relative, else `Path(raw).resolve()`.
  - `resolve_output_path(raw: str) -> Path`: resolves output paths under `base_dir`; rejects escapes and symlink output paths.
  - `baseline_pointer_path -> Path`: resolves a configured `baseline_file` as an output path, or defaults to the sibling `baseline.json` under `base_dir`.
  - `config_hash() -> str`: computed with stdlib `hashlib.sha256(json.dumps(self.model_dump(mode="json", exclude={"base_dir", "baseline_id"}), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()` (no import from `utils.py`, keeping `config -> models` strictly acyclic).
- Function `load_config(path: Path) -> GateConfig`:
  - Raises `ConfigError` if file missing, unreadable, empty, non-mapping YAML, contains `base_dir`, or fails Pydantic validation.

---

## 4. Dataset Format and Loader (`loader.py`)

### 4.1 JSONL Row Schema (`DatasetRecord`, defined in `models.py`)
`DatasetRecord(BaseModel)` with `model_config = ConfigDict(extra="forbid")`:
- `id: str | None = None` (if provided, must be non-empty after strip)
- `inputs: dict[str, Any]` (must be non-empty)
- `expected: dict[str, Any]` (must be non-empty)
- `split: Literal["train", "val", "eval"] | None = None`

Rules:
- Blank lines are skipped. Error messages include 1-based physical line numbers.
- If any key appears in both `inputs` and `expected`, raise `LoadError`.
- If any key starts with `"_"` or shadows an existing `dspy.Example` attribute (`hasattr(dspy.Example, key)` or `key in {"inputs", "labels", "with_inputs", "demos"}`), raise `LoadError` (prevents shadowing `dspy.Example` methods/fields).
- If `id` is omitted, derive deterministically from content: `f"auto-{sha256_prefix(canonical_json({'inputs': record.inputs, 'expected': record.expected}), 10)}"` (independent of row position so insertions/deletions do not rename unrelated rows).
- Duplicate IDs anywhere across the loaded split(s) (`train`, `val`, `eval` combined) raise `LoadError`.

Conversion to DSPy:
```python
def record_to_example(record: DatasetRecord) -> dspy.Example:
    combined = {**record.expected, **record.inputs}
    return dspy.Example(**combined).with_inputs(*record.inputs.keys())
```

### 4.2 Split Resolution (`DatasetSplits`, defined in `models.py`)
```python
@dataclass(frozen=True)
class DatasetSplits:
    train: list[DatasetRecord]
    val: list[DatasetRecord]
    eval: list[DatasetRecord]

def load_jsonl(path: Path) -> list[DatasetRecord]: ...
def load_dataset_splits(config: GateConfig, *, require_train: bool = False) -> DatasetSplits: ...
def split_train_val(trainset: list[DatasetRecord], seed: int) -> tuple[list[DatasetRecord], list[DatasetRecord]]: ...
```

Rules:
0. Parse each JSONL line as it is read instead of retaining a second in-memory list of raw lines.
1. If `config.train_dataset` and `config.eval_dataset` are set:
   - Load both files. Reject any row whose `split` is set to a conflicting value (`"eval"` in `train_dataset`, or `"train"`/`"val"` in `eval_dataset`).
   - Rows with `split == "val"` inside `train_dataset` go to `val`; remaining rows in `train_dataset` go to `train`; all rows in `eval_dataset` go to `eval`.
   - Enforce unique IDs across `train + val + eval`.
2. Else load `config.dataset`:
   - If empty, raise `LoadError`.
   - If some rows specify `split` and some do not, raise `LoadError` (never mix labeled and unlabeled rows).
   - If all rows specify `split`: partition into `train`, `val`, `eval`.
   - If no rows specify `split`: compute bucket score `r = int(sha256_prefix(f"{config.split.seed}:{rec.id}", 8), 16) / 0xFFFFFFFF`; assign to `train` if `r < config.split.train_ratio`, else `eval` (preserving original row order within each split). If `len(rows) >= 2` and either bucket ends up empty, move the single element whose bucket score `r` is closest to `config.split.train_ratio` from the larger bucket into the empty one.
3. Shared `split_train_val(trainset, seed)`: requires `len(trainset) >= 3` (else raises `OptimizerUnavailableError`); sorts indices deterministically by `sha256_prefix(f"{seed}:{rec.id}", 8)` and holds out `val_count = min(max(2, len(trainset) // 3), len(trainset) - 1)` as disjoint `val` (remaining rows form `train`, preserving relative order).
4. Post-checks:
   - Always require `len(splits.eval) >= 1` (else raise `LoadError`).
   - When `require_train=True` (`compile`, `migrate`), require `len(splits.train) >= 1` (else raise `LoadError`).

### 4.3 Dynamic Symbol Loading
```python
def parse_symbol_spec(spec: str) -> tuple[str, str]: ...
def load_symbol(spec: str, base_dir: Path) -> Any: ...
def load_pipeline_factory(spec: str, base_dir: Path) -> Callable[[], dspy.Module]: ...
def load_metric(spec: str, base_dir: Path) -> Callable[..., Any]: ...
```
- `parse_symbol_spec`: splits on last `:`; raises `LoadError` if missing, target empty, or attr empty.
- File-mode (`target.endswith(".py")` or contains `/` or `\`):
  - Resolve relative to `base_dir`; raise `LoadError` if file does not exist.
  - Insert `str(resolved_path.parent)` into `sys.path` at index `0` if not already present (keeps sibling imports working inside `forward()`).
  - Module name: `f"_dspy_gate_user_{sha256_prefix(f'{resolved_path}:{sha256_file(resolved_path)}', 12)}"` (content-hashed so edits at the same path during tests never hit stale `sys.modules` entries).
  - Register in `sys.modules` before calling `exec_module`.
- Module-mode: import via `importlib.import_module(target)`.
- `load_pipeline_factory`:
  - If `isinstance(sym, type) and issubclass(sym, dspy.Module)`, factory is `sym`.
  - Else if `callable(sym)`, factory is `sym`.
  - Else raise `LoadError`.
  - **Eager validation:** Call `instance = factory()` once during load (wrapping any exception in `LoadError`) and assert `isinstance(instance, dspy.Module)` (discard instance; pipeline `__init__` must be lightweight and side-effect-free).
- `load_metric`: verify `callable(sym)`, else raise `LoadError`.

---

## 5. Domain Models and Artifact Store (`models.py`, `artifacts.py`)

### 5.1 Artifact Directory Layout
```text
<artifacts_dir>/<compile_id>/
├── dspy_state.json       # module.save(path, save_program=False)
├── manifest.json         # ArtifactManifest JSON
└── eval_results.json     # EvalReport JSON
```
`BaselinePointer` JSON at `config.baseline_pointer_path`:
```json
{
  "compile_id": "20261229_085000Z_bootstrap_openai-gpt-4o-mini_a1b2c3",
  "promoted_at": "2026-12-29T08:50:00Z"
}
```

### 5.2 Domain Schemas (all Pydantic `BaseModel` in `models.py`)
- `BaselinePointer`: `schema_version: int = 1`, `compile_id: str`, `promoted_at: str`.
- `StageResult`:
  - `stage: str` (base predictor attribute name)
  - `call_index: int = 1` (1-based invocation count for repeated loop calls to the same predictor)
  - `passed: bool | None = None` (`None` when no stage metric is configured for this predictor)
  - `score: float | None = None`
  - `feedback: str | None = None`
  - `outputs: dict[str, Any] = Field(default_factory=dict)`
  - `error: str | None = None`
- `ExampleResult`:
  - `example_id: str`
  - `passed: bool`
  - `score: float`
  - `latency_ms: float`
  - `input_tokens: int | None = None`
  - `output_tokens: int | None = None`
  - `feedback: str | None = None`
  - `error: str | None = None` (truncated to 500 chars)
  - `inputs: dict[str, Any]`
  - `expected: dict[str, Any]`
  - `predicted: dict[str, Any]`
  - `stage_results: list[StageResult] = Field(default_factory=list)`
  - `first_failure_stage: str | None = None`
- `MetricsSummary`:
  - `total_examples: int`
  - `passed_examples: int`
  - `error_examples: int`
  - `accuracy: float` (mean normalized `score`, `0.0` when `n == 0`)
  - `pass_rate: float` (`passed_examples / total_examples`, `0.0` when `n == 0`)
  - `p50_latency_ms: float` (computed over non-error examples; `0.0` if none)
  - `p95_latency_ms: float` (computed over non-error examples; `0.0` if none)
  - `avg_input_tokens: float | None = None`
  - `avg_output_tokens: float | None = None`
  - `usage_coverage: float` (`usage_rows / total_examples`, `0.0` when `n == 0`)
  - `est_cost_per_1k_usd: float | None = None`
- `ArtifactManifest`:
  - `schema_version: int = 1`
  - `compile_id: str`
  - `created_at: str` (UTC ISO-8601 `...Z`)
  - `git_sha: str | None`
  - `project: str`
  - `model: str`
  - `temperature: float | None`
  - `max_tokens: int | None`
  - `input_cost_per_1m: float | None`
  - `output_cost_per_1m: float | None`
  - `optimizer: str` (winning optimizer name, e.g. `"bootstrap"`, `"miprov2"`, `"gepa"`, `"none"`)
  - `requested_optimizer: str` (CLI arg, e.g. `"auto"` or `"bootstrap"`)
  - `reflection_model: str | None = None`
  - `pass_threshold: float`
  - `dspy_version: str` (`importlib.metadata.version("dspy")`)
  - `python_version: str` (`platform.python_version()`)
  - `config_hash: str`
  - `dataset_hash: str` (`sha256_text(canonical_json({"train": train_ids_and_data, "val": ..., "eval": ...}))`)
  - `pipeline_hash: str | None` (`sha256_file` for file-mode `pipeline`; `None` for installed module-mode)
  - `pipeline_fingerprint: str` (SHA-256 of canonical predictor names, input fields, output fields, and signature instructions)
  - `metrics_summary: MetricsSummary`
- `EvalReport`:
  - `schema_version: int = 1`
  - `model: str`
  - `pass_threshold: float`
  - `dataset_hash: str`
  - `summary: MetricsSummary`
  - `examples: list[ExampleResult]`
- `BudgetCheckResult`:
  - `name: str`
  - `status: Literal["PASS", "FAIL", "SKIPPED"]`
  - `actual: float | None`
  - `threshold: float | None`
  - `message: str`
- `FlippedCase`:
  - `example_id: str`
  - `direction: Literal["PASS -> FAIL", "FAIL -> PASS"]`
  - `baseline_score: float`
  - `candidate_score: float`
  - `first_failure_stage: str | None = None` (taken from failing side: candidate on `PASS -> FAIL`, baseline on `FAIL -> PASS`)
  - `note: str | None = None` (error, stage feedback, or primary feedback)
- `DiffReport`:
  - `project: str`
  - `baseline_id: str | None`
  - `baseline_model: str | None`
  - `candidate_id: str | None` (artifact ID, `"workspace"`, or `"workspace (uncompiled)"`)
  - `candidate_model: str`
  - `baseline_summary: MetricsSummary | None`
  - `candidate_summary: MetricsSummary`
  - `budget_checks: list[BudgetCheckResult]`
  - `flips: list[FlippedCase]`
  - `stage_failure_counts: dict[str, int]` (counts failing candidate examples with non-null `first_failure_stage`, grouped by base stage name, sorted desc by count then stage name; unattributed failures with `first_failure_stage is None` are omitted here)
  - `added_example_ids: list[str] = Field(default_factory=list)`
  - `removed_example_ids: list[str] = Field(default_factory=list)`
  - `warnings: list[str] = Field(default_factory=list)`
  - `passed: bool` (`True` iff no `BudgetCheckResult` has `status == "FAIL"`)
- `MigrationRow`:
  - `label: str` (`"Old Model (baseline)"`, `"New Model (baseline prompt)"`, `"New Model (re-compiled)"`)
  - `model: str`
  - `compile_id: str | None`
  - `summary: MetricsSummary`
- `MigrationReport`:
  - `project: str`
  - `baseline_id: str`
  - `target_model: str`
  - `optimizer: str` (winning optimizer name)
  - `requested_optimizer: str`
  - `rows: list[MigrationRow]` (always length 3)
  - `raw_accuracy_drop: float`
  - `accuracy_recovered: float`
  - `recovery_pct: float | None`
  - `cost_savings_per_1k_usd: float | None`
  - `cost_savings_pct: float | None`
  - `budget_checks: list[BudgetCheckResult] = Field(default_factory=list)`
  - `promoted: bool = False`

### 5.3 Artifact Store (`artifacts.py`)
```python
REQUIRED_ARTIFACT_FILES = ("dspy_state.json", "manifest.json", "eval_results.json")

class ArtifactStore:
    def __init__(self, artifacts_dir: Path, baseline_pointer_path: Path | None = None) -> None: ...
    def validate_compile_id(self, compile_id: str) -> str: ...
    def artifact_path(self, compile_id: str) -> Path: ...
    def save_artifact(
        self,
        module: dspy.Module,
        manifest: ArtifactManifest,
        eval_report: EvalReport,
    ) -> Path: ...
    def load_manifest(self, compile_id: str) -> ArtifactManifest: ...
    def load_eval_report(self, compile_id: str) -> EvalReport: ...
    def load_module_state(
        self,
        module: dspy.Module,
        compile_id: str,
        *,
        expected_fingerprint: str | None = None,
    ) -> dspy.Module: ...
    def get_baseline_id(self) -> str | None: ...
    def promote_baseline(self, compile_id: str, promoted_at: str | None = None) -> Path: ...
```
Details:
- `artifacts_dir` and `baseline_pointer_path` are checked for symlink components. On POSIX, descriptor-relative operations with no-follow flags anchor artifact and baseline writes; other platforms use repeated path checks. When `baseline_pointer_path` is `None`, it defaults to `self.artifacts_dir.parent / "baseline.json"`.
- `validate_compile_id`: enforces `COMPILE_ID_PATTERN.fullmatch(compile_id)` (defined in `models.py`), rejects `"."` and `".."`, verifies target path is not a symlink and `resolved.parent == self.artifacts_dir`.
- `save_artifact`:
  - Reject if `target_dir.exists() or target_dir.is_symlink()` (`ArtifactError`, immutable).
  - Stage state and metadata in a unique directory, then rename it into place relative to the open artifacts directory on POSIX.
  - Wrap module-save and filesystem errors in `ArtifactError`; clean up staging data on failure.
- `load_manifest` / `load_eval_report`: validate JSON, check `schema_version == SCHEMA_VERSION`, and verify `manifest.compile_id == compile_id` (else `ArtifactError`).
- `load_module_state`:
  - If `expected_fingerprint` is supplied and differs from `manifest.pipeline_fingerprint`, raise `ArtifactError` explaining the pipeline signature/instruction changed and recommending `check --uncompiled` or `compile` + `check --candidate <id>`.
  - Calls `module.load(str(state_path))` (mutates in place) and explicitly **returns `module`**. Wraps load errors in `ArtifactError`.
- `get_baseline_id`: returns `None` if `baseline_pointer_path` does not exist; raises `ArtifactError` if JSON is corrupt, `schema_version != SCHEMA_VERSION`, or `compile_id` fails `validate_compile_id`.
- `promote_baseline`: verifies all 3 `REQUIRED_ARTIFACT_FILES` exist inside `artifact_path(compile_id)`; calls `baseline_pointer_path.parent.mkdir(parents=True, exist_ok=True)`; writes temp file in `baseline_pointer_path.parent`, `os.replace` onto `baseline_pointer_path`; cleans up temp file on `BaseException`.

---

## 6. Utilities (`utils.py`)

```python
def utc_now_iso() -> str: ...
def canonical_json(obj: Any) -> str: ...
def to_jsonable(obj: Any, *, max_depth: int = 10) -> Any: ...
def sha256_text(text: str) -> str: ...
def sha256_prefix(text: str, length: int = 6) -> str: ...
def sha256_file(path: Path) -> str: ...
def slugify(text: str, max_len: int = 32) -> str: ...
def generate_compile_id(optimizer: str, model_name: str, now: datetime | None = None, salt: str = "") -> str: ...
def get_git_sha(cwd: Path) -> str | None: ...
def compute_pipeline_fingerprint(module: dspy.Module) -> str: ...
def compute_dataset_hash(splits: DatasetSplits) -> str: ...
def estimate_cost_per_1k(
    avg_input_tokens: float | None,
    avg_output_tokens: float | None,
    input_cost_per_1m: float | None,
    output_cost_per_1m: float | None,
) -> float | None: ...
def percentile(values: list[float], pct: float) -> float: ...
def extract_token_usage(prediction: Any) -> tuple[int | None, int | None]: ...
def default_lm_factory(model_cfg: ModelConfig, use_cache: bool) -> Any: ...
```

Exact rules:
- `utc_now_iso`: `datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")`.
- `to_jsonable`: recursively converts `BaseModel` -> `model_dump(mode="python")`, `dataclass` -> `asdict`, `dspy.Prediction` -> `toDict()` (fallback `dict(...)`), `Enum` -> `.value`, `Path` -> `str`, `datetime`/`date` -> `.isoformat()`, `bytes` -> `<bytes len=N>`, `set`/`tuple` -> `list`, `float` NaN/inf -> `str(val)`, unknown objects -> `repr(obj)`. Respects `max_depth` and tracks active container `id()`s to break circular references (`"<circular>"`).
- `canonical_json`: `json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)`.
- `slugify`: lowercase, replace non-`[a-z0-9]` runs with `-`, strip `-`, truncate to `max_len`, strip trailing `-`; fallback `"item"` if empty.
- `generate_compile_id`: converts `now` (default `datetime.now(timezone.utc)`) via `.astimezone(timezone.utc)` before formatting `%Y%m%d_%H%M%SZ`; appends `slugify(optimizer)`, `slugify(model_name)`, and 6-char SHA-256 hash using `salt or uuid4().hex`.
- `get_git_sha`: runs `git rev-parse --short HEAD` (`timeout=2`, `capture_output=True`, `text=True`); returns `None` on missing binary, non-zero exit, empty output, or timeout.
- `compute_pipeline_fingerprint`: hashes canonical JSON of sorted `[{"name": name, "instructions": pred.signature.instructions, "inputs": list(pred.signature.input_fields), "outputs": list(pred.signature.output_fields)}]` across `module.named_predictors()`.
- `estimate_cost_per_1k`: returns `None` if any arg is `None`; else `(avg_input_tokens * input_cost_per_1m + avg_output_tokens * output_cost_per_1m) / 1000.0`.
- `percentile`: returns `0.0` if empty; validates `0.0 <= pct <= 100.0`; sorts ascending, linear interpolation between `floor(rank)` and `ceil(rank)` where `rank = (pct / 100.0) * (len(s) - 1)`.
- `extract_token_usage`: calls `prediction.get_lm_usage()` if present. Expects non-empty `dict[str, dict[str, int]]`. Uses `is not None` (never `or` so `0` is preserved!): sums `prompt_tokens` (fallback `input_tokens`) and `completion_tokens` (fallback `output_tokens`) across entries. If any entry is missing either count, returns `(None, None)`.
- `default_lm_factory`: constructs `dspy.LM(model=model_cfg.name, cache=use_cache, ...)` forwarding `temperature`, `max_tokens`, `api_base`, `timeout` (`timeout_s`), and `num_retries` **only** when not `None`.

---

## 7. Attribution (`attribution.py`)

```python
def normalize_metric_output(raw: Any) -> tuple[float, str | None]: ...
def build_predictor_name_map(module: dspy.Module) -> dict[int, str]: ...
def resolve_stage_metric(
    predictor_name: str,
    stage_metrics: dict[str, Callable[..., Any]],
) -> tuple[str, Callable[..., Any]] | None: ...
def warn_unmatched_stage_metrics(
    module: dspy.Module,
    stage_metrics: dict[str, Callable[..., Any]],
) -> list[str]: ...
def evaluate_stages(
    gold: dspy.Example,
    trace: list[Any],
    predictor_names: dict[int, str],
    stage_metrics: dict[str, Callable[..., Any]],
    pass_threshold: float,
) -> list[StageResult]: ...
def find_first_failure_stage(stage_results: list[StageResult]) -> str | None: ...
def build_gepa_feedback_metric(
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    predictor_names: dict[int, str],
    pass_threshold: float,
) -> Callable[..., dspy.Prediction]: ...
```

Details:
- `normalize_metric_output`:
  - `bool` -> `(1.0 if raw else 0.0, None)`.
  - `int | float` (excluding `bool`) -> verify `math.isfinite(val)` and `0.0 <= val <= 1.0`, else raise `EvaluationError` (never silently clamp a `95.0` percentage metric to `1.0`).
  - `dspy.Prediction` (or object with `.score` attribute) -> validate `.score` with the same numeric rules (reject `None`, `bool`, non-finite, or out-of-range); extract `str(raw.feedback)` if present and not `None`.
  - Any other type -> raise `EvaluationError`.
- `resolve_stage_metric`: checks exact `predictor_name` first; if absent and `predictor_name.endswith(".predict")`, checks `predictor_name.removesuffix(".predict")` (handles `dspy.ChainOfThought` wrappers cleanly!).
- `warn_unmatched_stage_metrics`: returns keys in `stage_metrics` that do not match any predictor in `module.named_predictors()` (exact or `.removesuffix(".predict")`).
- `evaluate_stages`:
  - Tracks per-predictor 1-based `call_index`.
  - Iterates `trace` entries `(predictor, _inputs, outputs)` in execution order.
  - Resolves `predictor_name = predictor_names.get(id(predictor))`; skips unrecognized internal predictors.
  - Defines `base_name = predictor_name.removesuffix(".predict")` for `StageResult.stage` (matching `ChainOfThought` wrapper names consistently when no override exists).
  - Extracts `outputs_dict = to_jsonable(outputs)` (calling `outputs.toDict()` when available, else `dict(outputs)`).
  - If `resolve_stage_metric` matches `(matched_name, fn)`, calls `fn(gold, outputs)` (2 args — passing the raw `dspy.Prediction`) and normalizes via `normalize_metric_output`, setting `stage=matched_name` and `passed = score + FLOAT_EPSILON >= pass_threshold`. Catches non-`EvaluationError` exceptions into `StageResult(stage=matched_name, call_index=idx, passed=False, score=0.0, outputs=outputs_dict, error=str(exc)[:500])`.
  - If no stage metric is configured for that predictor, still appends `StageResult(stage=base_name, call_index=idx, passed=None, score=None, outputs=outputs_dict)`.
- `find_first_failure_stage`: returns `stage.stage` for the first `StageResult` with `stage.passed is False`, else `None`.
- `build_gepa_feedback_metric`:
  - Signature matches DSPy GEPA: `(gold, pred, trace=None, pred_name=None, pred_trace=None)`.
  - Always computes `(primary_score, primary_feedback)` via `primary_metric(gold, pred, trace)`.
  - Always returns `score=primary_score` so candidate selection stays aligned with the program objective.
  - Constructs `feedback`:
    - If `pred_name` matches a stage metric and `pred_trace` is a non-empty list of `(predictor, inputs, outputs)`, evaluates the **last** entry's `outputs` (catching non-`EvaluationError` exceptions into `stage_score=0.0, passed=False, stage_feedback=str(exc)[:500]`, matching `evaluate_stages`) and formats `f"Stage '{matched_name}' score={stage_score:.2f} (passed={passed}). {stage_feedback or ''}"`.
    - Else if `trace` is non-empty and `stage_metrics` is non-empty, runs `evaluate_stages` and joins failing stages (or all stages if primary failed without stage failures) with `"; "`.
    - Else uses `primary_feedback` or `f"Program score={primary_score:.2f}."`.

---

## 8. Evaluation Runner & Budget Checks (`runner.py`)

```python
LmFactory = Callable[[ModelConfig, bool], Any]

def evaluate_pipeline(
    module: dspy.Module,
    records: list[DatasetRecord],
    primary_metric: Callable[..., Any],
    stage_metrics: dict[str, Callable[..., Any]],
    model_cfg: ModelConfig,
    *,
    dataset_hash: str,
    pass_threshold: float = 1.0,
    use_cache: bool = False,
    max_errors: int = 0,
    max_concurrency: int = 1,
    lm_factory: LmFactory = default_lm_factory,
    lm: Any | None = None,
) -> tuple[EvalReport, list[str]]: ...  # (report, runtime_warnings)

def evaluate_budgets(
    candidate: MetricsSummary,
    budgets: BudgetsConfig,
    baseline: MetricsSummary | None = None,
    *,
    skip_cost_check: bool = False,
) -> list[BudgetCheckResult]: ...
```

Execution rules:
- If `len(records) == 0`, raise `EvaluationError("Evaluation dataset is empty.")`.
- Keep at most `max_concurrency` evaluations in flight, emit results in input order, and report interactive CLI progress. The default (`1`) preserves sequential behavior.
- Parallel mode is opt-in: the pipeline module, LM, and metric callables must be safe for concurrent calls. When `max_errors` is exceeded, queued futures are canceled; already-running calls are allowed to finish before the error returns.
- `active_lm = lm if lm is not None else lm_factory(model_cfg, use_cache)`. If caller supplies `lm` with `getattr(lm, "cache", False) is True` and `use_cache is False`, append a warning to `runtime_warnings`.
- For each `record`:
  1. Convert via `record_to_example(record)`.
  2. Prepare `trace: list[Any] = []`.
  3. Measure latency with `time.perf_counter()` around `with dspy.context(lm=active_lm, track_usage=True, trace=trace): prediction = module(**example.inputs())`.
  4. Extract `(input_tokens, output_tokens)` via `extract_token_usage(prediction)`. Note if `prediction.get_lm_usage()` contains multiple model keys or a key differing from `model_cfg.name`, record a warning once.
  5. Serialize `predicted = to_jsonable(prediction)` (if non-`dict`, wrap as `{"value": predicted}`).
  6. Evaluate `primary_metric(example, prediction, trace)` (user metrics must accept 3 args, e.g. `trace=None`) and normalize via `normalize_metric_output`. Let `EvaluationError` propagate immediately (programmer bug, never silently retried/swallowed).
  7. Run `evaluate_stages(...)` unconditionally so intermediate outputs are always logged.
  8. Set `passed = score + FLOAT_EPSILON >= pass_threshold` and `first_failure_stage = find_first_failure_stage(stage_results)` if `not passed` else `None`.
  9. On non-`EvaluationError` exception: increment `error_count`; record `ExampleResult` with `error=str(exc)[:500]`, `score=0.0`, `passed=False`, `predicted={}`, and partial `stage_results` from `evaluate_stages(..., stage_metrics={})` + `first_failure_stage=None`. If `error_count > max_errors`, raise `EvaluationError`.
- Aggregates (`MetricsSummary`):
  - `accuracy = sum(r.score for r in results) / n`
  - `pass_rate = sum(1 for r in results if r.passed) / n`
  - `error_examples = sum(1 for r in results if r.error is not None)`
  - `ok_latencies = [r.latency_ms for r in results if r.error is None]`
  - `p50_latency_ms = percentile(ok_latencies, 50.0)`, `p95_latency_ms = percentile(ok_latencies, 95.0)` (both `0.0` when `ok_latencies` is empty)
  - `usage_rows = [r for r in results if r.input_tokens is not None and r.output_tokens is not None]`
  - `usage_coverage = len(usage_rows) / n`
  - `avg_input_tokens`, `avg_output_tokens`: means over `usage_rows` (or `None` if empty).
  - `est_cost_per_1k_usd = estimate_cost_per_1k(avg_input_tokens, avg_output_tokens, model_cfg.input_cost_per_1m, model_cfg.output_cost_per_1m)`.

Budget checks (`evaluate_budgets`):
- `min_accuracy`: `PASS` if `candidate.accuracy + FLOAT_EPSILON >= threshold` else `FAIL`.
- `max_accuracy_drop`: if `baseline is None`, emit `status="SKIPPED"`, `actual=None`, `threshold=budgets.max_accuracy_drop`, `message="No baseline configured."`. Else `PASS` if `(baseline.accuracy - candidate.accuracy) <= threshold + FLOAT_EPSILON` else `FAIL`.
- `max_p95_latency_ms`: `PASS` if `candidate.p95_latency_ms <= threshold + FLOAT_EPSILON` else `FAIL`.
- `max_avg_cost_usd_per_1k`:
  - If `skip_cost_check=True` (used only by `migrate --force-promote` without target pricing), emit `status="SKIPPED"`, `actual=None`, `threshold=threshold`, `message="Skipped due to missing target model pricing (--force-promote)."`.
  - Else if `candidate.est_cost_per_1k_usd is None` or `candidate.usage_coverage < 1.0 - FLOAT_EPSILON`, raise `EvaluationError("Cost budget requires pricing and 100% token usage coverage.")`.
  - Else `PASS` if `candidate.est_cost_per_1k_usd <= threshold + FLOAT_EPSILON` else `FAIL`.

---

## 9. Optimizers (`optimizers.py`)

```python
@dataclass(frozen=True)
class CandidateScore:
    optimizer: str
    utility: float
    meets_budgets: bool
    summary: MetricsSummary

@dataclass(frozen=True)
class OptimizeContext:
    pipeline_factory: Callable[[], dspy.Module]
    trainset: list[DatasetRecord]
    valset: list[DatasetRecord]
    primary_metric: Callable[..., Any]
    stage_metrics: dict[str, Callable[..., Any]]
    config: GateConfig
    model_cfg: ModelConfig
    lm: Any
    reflection_lm: Any | None = None
    use_cache: bool = False

@dataclass(frozen=True)
class OptimizeResult:
    optimizer_name: str
    requested_optimizer: str
    module: dspy.Module
    selection_split: str | None      # "val", "train-subsplit", or None for single optimizer
    candidates_tried: list[CandidateScore]
    skipped_optimizers: dict[str, str]

class OptimizerAdapter(Protocol):
    name: str
    def is_available(self) -> tuple[bool, str | None]: ...
    def compile(self, ctx: OptimizeContext) -> dspy.Module: ...

OPTIMIZER_REGISTRY: dict[str, OptimizerAdapter]

def run_optimizer(name: str, ctx: OptimizeContext) -> OptimizeResult: ...
```

Metric wrapper for `bootstrap` and `miprov2`:
```python
def _scalar_metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None) -> float:
    score, _ = normalize_metric_output(ctx.primary_metric(gold, pred, trace))
    return score
```

Built-in adapters (every adapter instantiates a fresh `student = ctx.pipeline_factory()` and runs `.compile()` inside `with dspy.context(lm=ctx.lm):`):
1. `none`: returns `student` untouched.
2. `bootstrap`: `dspy.BootstrapFewShot(metric=_scalar_metric, metric_threshold=ctx.config.metrics.pass_threshold, max_bootstrapped_demos=..., max_labeled_demos=..., max_rounds=1)`.
3. `miprov2`:
   - Uses `ctx.valset` when non-empty; else calls `split_train_val(ctx.trainset, ctx.config.split.seed)` from `loader.py` (raises `OptimizerUnavailableError` if `len(ctx.trainset) < 3`).
   - Uses `prompt_model = ctx.reflection_lm or ctx.lm` and `task_model = ctx.lm`.
   - Passes `auto=ctx.config.optimizers.auto_level`, `max_bootstrapped_demos=...`, `max_labeled_demos=...` (do **not** pass `num_candidates` or `num_trials` when `auto` is set).
   - Calls `compile(student, trainset=..., valset=..., minibatch=len(effective_valset) >= 35, minibatch_size=min(35, len(effective_valset)), requires_permission_to_run=False)`.
4. `gepa`:
   - `is_available()`: checks `hasattr(dspy, "GEPA")` and `importlib.util.find_spec("gepa") is not None`.
   - Builds `predictor_names = build_predictor_name_map(student)` and wraps metric with `build_gepa_feedback_metric(...)`.
   - Passes `metric=feedback_metric`, `auto=ctx.config.optimizers.auto_level`, `reflection_lm=ctx.reflection_lm or ctx.lm`.
   - Calls `compile(student, trainset=train_examples, valset=(val_examples or train_examples))` (logs warning when falling back to `train_examples`).

`auto` shootout rules:
- Unknown optimizer name (neither `"auto"` nor in `OPTIMIZER_REGISTRY`) raises `ConfigError`.
- Selection dataset: if `ctx.valset` is non-empty, use `selection_ctx = ctx` and `selection_split = "val"`. Otherwise call `sub_train, sub_val = split_train_val(ctx.trainset, ctx.config.split.seed)`, build `selection_ctx = dataclasses.replace(ctx, trainset=sub_train, valset=sub_val)`, and set `selection_split = "train-subsplit"`. Every candidate compiles with `selection_ctx` and is evaluated on `selection_ctx.valset` (preventing both `evalset` and `sub_val` leakage!).
- Runs each adapter in `ctx.config.optimizers.auto_candidates`:
  - If `not adapter.is_available()[0]`, records reason in `skipped_optimizers` and continues.
  - If an available adapter raises an exception during compile/eval, records error message in `skipped_optimizers` and continues.
  - If zero candidates succeed, raises `OptimizerUnavailableError`.
- Budget eligibility (never throws `EvaluationError` inside the shootout):
  - If `budgets.max_avg_cost_usd_per_1k is not None` and (`s.est_cost_per_1k_usd is None` or `s.usage_coverage < 1.0 - FLOAT_EPSILON`): set `meets_budgets = False` directly without skipping the candidate.
  - Otherwise run `evaluate_budgets(s, budgets, baseline=None)` and set `meets_budgets = all(c.status != "FAIL" for c in checks)`.
- Utility calculation (no max-normalization IIA violation, no coercing `None` cost to `0.0`):
  - `cost_ref = budgets.max_avg_cost_usd_per_1k or 1.0`
  - `latency_ref = budgets.max_p95_latency_ms or 1000.0`
  - `use_cost = (w.cost > 0) and all(c.summary.est_cost_per_1k_usd is not None for c in candidates)` (if `False` and `w.cost > 0`, omit cost term across all candidates and log warning).
  - `utility = w.accuracy * s.accuracy - (w.cost * (s.est_cost_per_1k_usd / cost_ref) if use_cost else 0.0) - w.latency * (s.p95_latency_ms / latency_ref)`
- Pick winner: among candidates with `meets_budgets=True` if any, else all candidates. Tie-break: higher `accuracy` (+ `FLOAT_EPSILON`), lower `p95_latency_ms`, earlier order in `auto_candidates`.

---

## 10. Reporter (`reporter.py`)

```python
MAX_CELL_LEN = 200
MAX_MARKDOWN_FLIPS = 50
MAX_MARKDOWN_IDS = 50
MAX_MARKDOWN_CHARS = 60_000

def build_diff_report(
    project: str,
    candidate_report: EvalReport,
    budgets: BudgetsConfig,
    *,
    baseline_report: EvalReport | None = None,
    baseline_id: str | None = None,
    baseline_model: str | None = None,
    candidate_id: str | None = None,
    warnings: list[str] | None = None,
) -> DiffReport: ...

def build_migration_report(
    project: str,
    baseline_id: str,
    baseline_model: str,
    baseline_summary: MetricsSummary,
    target_model: str,
    optimizer_name: str,
    requested_optimizer: str,
    baseline_on_new_summary: MetricsSummary,
    recompiled_summary: MetricsSummary,
    recompiled_compile_id: str,
    *,
    budget_checks: list[BudgetCheckResult] | None = None,
    promoted: bool = False,
) -> MigrationReport: ...

def render_diff_terminal(report: DiffReport, console: Console) -> None: ...
def render_diff_markdown(report: DiffReport) -> str: ...
def render_migration_terminal(report: MigrationReport, console: Console) -> None: ...
def render_migration_markdown(report: MigrationReport) -> str: ...
```

Exact `MigrationReport` formulas:
- `raw_accuracy_drop = baseline_summary.accuracy - baseline_on_new_summary.accuracy`
- `accuracy_recovered = recompiled_summary.accuracy - baseline_on_new_summary.accuracy`
- `recovery_pct = (accuracy_recovered / raw_accuracy_drop) * 100.0` if `raw_accuracy_drop > FLOAT_EPSILON` else `None`
- `cost_savings_per_1k_usd = (baseline_summary.est_cost_per_1k_usd - recompiled_summary.est_cost_per_1k_usd)` if both are not `None` else `None`
- `cost_savings_pct = (cost_savings_per_1k_usd / baseline_summary.est_cost_per_1k_usd) * 100.0` if `cost_savings_per_1k_usd is not None and baseline_summary.est_cost_per_1k_usd > FLOAT_EPSILON` else `None`

Diff & formatting rules:
- `build_diff_report`: records warnings if `baseline_report` exists and `dataset_hash`, `pass_threshold`, or `model` differ. Matches examples by `example_id`; populates `added_example_ids`, `removed_example_ids`, sorted `flips` (`PASS -> FAIL` first, then `example_id`), and `stage_failure_counts` over failing candidate examples with non-null `first_failure_stage`.
- Markdown escaping helper `_md_cell(text)`: replaces `\r`/`\n` with spaces, **truncates first** to `MAX_CELL_LEN` with `"..."`, and **then** escapes `&`, `<`, `>`, `|` (never slices mid-entity). Missing numbers render as `"N/A"`.
- Total Markdown guard: if rendered Markdown exceeds `MAX_MARKDOWN_CHARS` (`60_000`), truncate cleanly and append `"\n\n... (report truncated to stay within GitHub PR comment limits)\n"`.
- `render_diff_markdown` sections: Header (`PASS`/`FAIL`), Warnings (if any), Summary Metrics table (`Metric | Baseline | Candidate | Delta`), Budget Checks table, Cascade Attribution table (if non-empty, with note if unattributed failures exist), Flipped Test Cases table (capped at `MAX_MARKDOWN_FLIPS` with `...and N more`), Dataset Diff note (each list capped at `MAX_MARKDOWN_IDS`).
- `render_migration_markdown` sections: Header, 3-Row Comparison table (`Stage | Model | Compile ID | Accuracy | Pass Rate | P95 (ms) | Cost / 1k`), Recovery & Cost Savings summary, Budget Checks table (if populated), Promotion status.
- Rich terminal output wraps dynamic text in `rich.markup.escape(...)` (or `markup=False`).

---

## 11. CLI Interface (`cli.py`)

Global behavior:
- Top-level Typer callback supports `--verbose` (prints traceback on unexpected errors), `--quiet` (suppresses routine stdout and warnings while keeping errors visible), `--no-color`, and `--json-logs` (JSON Lines for warnings and errors on stderr).
- Interactive evaluation progress is shown on stderr; JSON logging disables progress output so log lines stay machine-readable.
- Terminal report tables use compact columns on narrow consoles.
- Command execution wrapper catches `DspyGateError` and fallback `Exception`, **explicitly re-raising `_EXIT_EXCEPTIONS` first** (`typer.Exit`, plus `click.exceptions.Exit` when `click` is installed; Typer 0.30+ no longer depends on `click`) so `EXIT_GATE_FAILED` = `1` is never swallowed into `2`, prints concise sanitized error via Rich to `stderr`, and exits `EXIT_ERROR` (`2`).
- `warn_unmatched_stage_metrics` prints warnings to `stderr` in `compile`, `check`, and `migrate`.
- Tri-state cache option: `--use-cache / --no-use-cache` (default `None`, falling back to `config.execution.use_cache`); applies to `reflection_lm` construction as well.
- `--markdown-out` resolves relative to CWD and creates parent directories.

Commands:
1. `dspy-gate init [--dir .] [--force]`
   - Writes starter valid `gate.yaml` (pointing at `pipeline.py:Pipeline`, `dataset.jsonl`, `metrics.py:score`) and creates `.dspy_gate/artifacts/`. Refuses overwrite without `--force` (exit `2`).
2. `dspy-gate compile [--config gate.yaml] [--optimizer bootstrap|miprov2|gepa|none|auto] [--reflection-model <name>] [--promote] [--use-cache|--no-use-cache]`
   - Defaults: `--config gate.yaml`, `--optimizer bootstrap`.
   - `--reflection-model` overrides `config.optimizers.reflection_model` (constructed with `temperature=None` and effective `use_cache`); applies to `gepa` and `miprov2` (`prompt_model`).
   - Runs `run_optimizer`, then executes a **single** final `evaluate_pipeline` on `splits.eval`.
   - Writes immutable artifact (recording `reflection_model` name if used) and optionally promotes `baseline.json` (warns if `gate.yaml:baseline_id` overrides `baseline.json`).
   - Exits `0` (prints warning if `budgets.min_accuracy` is unmet).
3. `dspy-gate check [--config gate.yaml] [--baseline <id>] [--candidate <id>] [--reuse-eval] [--uncompiled] [--use-cache|--no-use-cache] [--markdown-out <path>]`
   - Defaults: `--config gate.yaml`.
   - `--reuse-eval` requires `--candidate` (else exit `2`); `--candidate` and `--uncompiled` are mutually exclusive (else exit `2`).
   - `--candidate <id> --reuse-eval` skips pipeline/dataset loading and `--use-cache` evaluation, comparing saved `eval_results.json` directly.
   - Exits `0` if `report.passed`, `1` if failed, `2` on error.
4. `dspy-gate migrate [--config gate.yaml] --to <model_name> [--baseline <id>] [--optimizer bootstrap|miprov2|gepa|none|auto] [--to-temperature <float>] [--to-no-temperature] [--to-max-tokens <int>] [--to-input-cost <float>] [--to-output-cost <float>] [--reflection-model <name>] [--promote] [--force-promote] [--use-cache|--no-use-cache] [--markdown-out <path>]`
   - Defaults: `--config gate.yaml`, `--optimizer bootstrap`.
   - `--to-temperature` and `--to-no-temperature` are mutually exclusive (`--to-no-temperature` sets `temperature=None` for reasoning models).
   - Target `ModelConfig`: inherits `temperature` and `max_tokens` from `config.model` unless overridden; `input_cost_per_1m` / `output_cost_per_1m` default to `None` (never inherited from old model; providing only one raises `ConfigError`).
   - **Preflight check before Step 3 LLM calls:** if `--promote` is passed (without `--force-promote`), `budgets.max_avg_cost_usd_per_1k is not None`, and target pricing is `None`, raise `ConfigError` immediately (exit `2`). With `--force-promote`, pass `skip_cost_check=True` into `evaluate_budgets`.
   - Executes HLD §4.4 Steps 1–7.
   - Exits `1` only when `--promote` (without `--force-promote`) is blocked by failing budgets; otherwise exits `0` (`2` on error).

---

## 12. Example Project & GitHub Action

### `examples/incident_triage/`
- `pipeline.py`: 2-step `dspy.Module` (`IncidentTriagePipeline`) with `self.classify_severity = dspy.Predict(ClassifySeverity)` (`alert_text -> severity`) and `self.extract_service = dspy.Predict(ExtractService)` (`alert_text, severity -> service`).
- `metrics.py`: allowed severities `{"P1", "P2", "P3", "P4"}`; lowercase kebab-case `service`; case-insensitive `.strip()` matching for `check_severity(gold, pred)` and `check_service(gold, pred)`; `overall_score(gold, pred, trace=None) = 0.5 * sev + 0.5 * svc`.
- `dataset.jsonl`: 40 synthetic examples (`inc-001`..`inc-040`, 20 `"train"`, 20 `"eval"`).
- `gate.yaml`: self-contained paths (`pipeline.py:IncidentTriagePipeline`, `dataset.jsonl`, `metrics.py:overall_score`).

### `.github/workflows/dspy-gate.yml`
- Trigger: `pull_request` (never `pull_request_target`!).
- Top-level permissions: `contents: read`.
- Job 1 (`test`): runs on all PRs (including forks) — installs `.[dev]` and runs `pytest` (zero secrets required).
- Job 2 (`gate-check`):
  - Permissions: `contents: read`, `pull-requests: write`.
  - Job-level `if: github.event.pull_request.head.repo.full_name == github.repository`.
  - Prior step (`id: secret_check`) receives `OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}` in `env:` and writes `has_key=true|false` to `$GITHUB_OUTPUT` (keeps the secret out of `actions/github-script` and avoids GitHub Actions' restriction on reading a step's own `env:` in that same step's `if:`).
  - Gate step (`id: gate_check`, `if: steps.secret_check.outputs.has_key == 'true'`, `continue-on-error: true`): passes `OPENAI_API_KEY` in `env:` and runs `dspy-gate check --config examples/incident_triage/gate.yaml --markdown-out report.md`.
  - Comment step (`if: steps.secret_check.outputs.has_key == 'true'` and `hashFiles('report.md') != ''`): posts `report.md` as a sticky PR comment via `actions/github-script`.
  - Final step (`if: steps.gate_check.outcome == 'failure'`): exits `1` so the PR check fails whenever `dspy-gate check` failed (uses `outcome`, not `conclusion`, because `continue-on-error: true` sets `conclusion` to `success`).

---

## 13. Test Plan (Zero Live API Keys)
- `tests/conftest.py`: `FakeLM(dspy.BaseLM)` returning deterministic lookup completions and recording synthetic usage directly via `dspy.settings.usage_tracker.add_usage(...)` when `dspy.settings.track_usage` is enabled, plus configurable latency delay and call counter.
- `test_utils.py`: `canonical_json`, `to_jsonable` (including circular refs, NaN, `BaseModel`, `Prediction`), `percentile`, `estimate_cost_per_1k`, `extract_token_usage` (`0` tokens, missing keys, multi-model), `slugify`, `generate_compile_id` (UTC conversion).
- `test_config.py`: strict `extra="forbid"`, `.inf`/`.nan` rejection, paired pricing, cost-budget-without-pricing, dataset-mode conflicts, `reflection_model` string conversion, `baseline_id` validation, path resolution.
- `test_loader.py`: JSONL validation, auto ID stability on row insert, duplicate IDs across splits, reserved `dspy.Example` keys, mixed split rejection, content-hash bucket stability, dynamic file/module loading, eager factory validation.
- `test_artifacts.py`: immutable save, collision rejection, temp cleanup on error, `"."`/`".."`/symlink rejection, `schema_version` check, `pipeline_fingerprint` mismatch error, `promote_baseline` missing-file rejection, corrupt `baseline.json` error.
- `test_attribution.py`: bool/float/Prediction normalization, out-of-range rejection, `ChainOfThought` `.predict` resolution, loop `call_index`, empty `stage_metrics` still recording outputs, `build_gepa_feedback_metric` unwrapping `pred_trace`, unmatched warnings.
- `test_runner.py`: `accuracy` vs `pass_rate`, error exclusion from p50/p95, `EvaluationError` propagation (not swallowed), `usage_coverage < 1.0` failure under cost budget, `FLOAT_EPSILON` boundary, caller `lm` cache warning, `max_accuracy_drop` `SKIPPED` without baseline.
- `test_optimizers.py`: `none`, `bootstrap` (`metric_threshold` + scalar wrapping), `miprov2` small-valset disjoint split & `requires_permission_to_run=False`, `gepa` unavailable error & feedback metric path, `auto` valset selection, budget filtering, `None` cost omission, tie-breaking, zero-available error.
- `test_reporter.py`: flips (`PASS -> FAIL` / `FAIL -> PASS`), added/removed IDs, mismatch warnings, cascade counts, Markdown escaping/truncation/cap, Rich markup escaping, migration recovery & divide-by-zero / `None` handling.
- `test_cli.py`: `init` & `--force`, `compile --promote` & `baseline_id` warning, `check` exit `0` / `1` / `2`, `--reuse-eval` without `--candidate`, `--candidate` + `--uncompiled`, uncaught exception exiting `2`, `migrate` 3-way output & budget-gated `--promote` / `--force-promote`.
