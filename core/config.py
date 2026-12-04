"""Validated configuration loader for NeuroRoute.

Reads YAML configuration and resolves environment variable references via .env.
Provides a deterministic SHA-256 config hash so every run and benchmark result
can be traced back to the exact configuration that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from core.types import Bucket, EscalationAction, NodeType, Risk, SystemName


class ProjectConfig(BaseModel):
    name: str = "neuroroute"
    version: str = "0.1.0"
    seed: int = 42


class ModelConfig(BaseModel):
    node_type: NodeType
    provider: Literal["ollama", "gemini", "nvidia", "openrouter", "openai_compat"]
    name: str
    base_url_env: str = ""
    api_key_env: str = ""
    fallback_api_key_env: str = ""
    cost_per_1k_input: float = Field(ge=0.0)
    cost_per_1k_output: float = Field(ge=0.0)
    timeout_s: float = Field(gt=0.0, default=30.0)
    max_output_tokens: int = Field(gt=0, default=512)
    temperature: float = Field(ge=0.0, le=2.0, default=0.2)
    supports_logprobs: bool = False
    fallback_to: str | None = None


class CalculatorToolConfig(BaseModel):
    node_type: NodeType = NodeType.CALCULATOR
    enabled: bool = True
    backend: Literal["ast"] = "ast"
    timeout_s: float = Field(gt=0.0, default=2.0)
    cost_units: float = Field(ge=0.0, default=0.0)
    allowed_functions: list[str] = Field(default_factory=list)


class SandboxToolConfig(BaseModel):
    node_type: NodeType = NodeType.PYTHON_SANDBOX
    enabled: bool = False
    timeout_s: float = Field(gt=0.0, default=5.0)
    max_memory_mb: int = Field(gt=0, default=256)
    cost_units: float = Field(ge=0.0, default=0.01)


class WebSearchToolConfig(BaseModel):
    node_type: NodeType = NodeType.WEB_SEARCH
    enabled: bool = False
    cost_units: float = Field(ge=0.0, default=0.05)


class ToolsConfig(BaseModel):
    calculator: CalculatorToolConfig = Field(default_factory=CalculatorToolConfig)
    python_sandbox: SandboxToolConfig = Field(default_factory=SandboxToolConfig)
    web_search: WebSearchToolConfig = Field(default_factory=WebSearchToolConfig)


class RetrievalConfig(BaseModel):
    node_type: NodeType = NodeType.RETRIEVER
    backend: Literal["qdrant"] = "qdrant"
    url_env: str = "QDRANT_URL"
    local_path: str = "data/qdrant_db"
    collection: str = "neuroroute_docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    top_k: int = Field(gt=0, default=5)
    hybrid: bool = True
    rrf_k: int = Field(gt=0, default=60)
    min_similarity: float = Field(ge=0.0, le=1.0, default=0.25)
    cost_units: float = Field(ge=0.0, default=0.01)
    fastembed_batch_size: int = Field(gt=0, default=4)
    onnx_threads: int = Field(gt=0, default=1)


class ClassifierConfig(BaseModel):
    path: str = "models/estimator.joblib"
    kind: Literal["logistic_regression", "distilbert"] = "logistic_regression"
    features: list[str] = Field(default_factory=list)


class DifficultyBucketsConfig(BaseModel):
    easy_max: float = Field(gt=0.0, lt=1.0, default=0.35)
    medium_max: float = Field(gt=0.0, lt=1.0, default=0.70)


class LLMRouterConfig(BaseModel):
    enabled: bool = False
    model: str = "small"
    max_latency_ms: int = Field(gt=0, default=400)


class DefaultBudgetMsConfig(BaseModel):
    easy: int = Field(gt=0, default=800)
    medium: int = Field(gt=0, default=2500)
    hard: int = Field(gt=0, default=6000)


class EstimatorConfig(BaseModel):
    mode: Literal["rules", "classifier", "llm", "hybrid"] = "hybrid"
    rules_confident_margin: float = Field(ge=0.0, le=0.5, default=0.25)
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    difficulty_buckets: DifficultyBucketsConfig = Field(default_factory=DifficultyBucketsConfig)
    keywords: dict[str, list[str]] = Field(default_factory=dict)
    llm_router: LLMRouterConfig = Field(default_factory=LLMRouterConfig)
    default_budget_ms: DefaultBudgetMsConfig = Field(default_factory=DefaultBudgetMsConfig)


class PlanCacheConfig(BaseModel):
    enabled: bool = False
    similarity_threshold: float = Field(ge=0.0, le=1.0, default=0.92)
    max_entries: int = Field(gt=0, default=1000)


class PlannerConfig(BaseModel):
    policies: dict[str, list[NodeType]] = Field(default_factory=dict)
    always_verify_risk: list[Risk] = Field(default_factory=lambda: [Risk.HIGH])
    parallelize_independent_nodes: bool = True
    speculative_small_draft: bool = False
    respect_request_budget: bool = True
    plan_cache: PlanCacheConfig = Field(default_factory=PlanCacheConfig)


class ExecutorConfig(BaseModel):
    max_parallel_nodes: int = Field(gt=0, default=3)
    node_retries: int = Field(ge=0, default=1)
    retry_backoff_s: float = Field(ge=0.0, default=0.5)
    fallback_on_error: bool = True
    record_outputs: bool = True
    output_preview_chars: int = Field(gt=0, default=300)


class SelfConsistencySignalConfig(BaseModel):
    enabled: bool = True
    apply_to_large: bool = False
    max_samples: int = Field(ge=1, default=3)
    early_exit_agree: int = Field(ge=2, default=2)
    agreement_metric: Literal["embedding_cosine", "exact_match"] = "embedding_cosine"
    agree_threshold: float = Field(ge=0.0, le=1.0, default=0.85)


class ToggleSignalConfig(BaseModel):
    enabled: bool = True


class ConfidenceSignalsConfig(BaseModel):
    self_consistency: SelfConsistencySignalConfig = Field(
        default_factory=SelfConsistencySignalConfig
    )
    retrieval_similarity: ToggleSignalConfig = Field(default_factory=ToggleSignalConfig)
    verifier_score: ToggleSignalConfig = Field(default_factory=ToggleSignalConfig)
    logprob: ToggleSignalConfig = Field(default_factory=lambda: ToggleSignalConfig(enabled=False))


class CalibrationConfig(BaseModel):
    method: Literal["isotonic"] | None = "isotonic"
    path: str = "models/calibrator.joblib"


class ConfidenceConfig(BaseModel):
    signals: ConfidenceSignalsConfig = Field(default_factory=ConfidenceSignalsConfig)
    weights: dict[str, float] = Field(default_factory=dict)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


class EscalationCapsConfig(BaseModel):
    max_steps: int = Field(ge=0, default=4)
    max_cost_units: float = Field(gt=0.0, default=5.0)
    max_latency_ms: int = Field(gt=0, default=10000)


class EscalationConfig(BaseModel):
    threshold: float = Field(ge=0.0, le=1.0, default=0.70)
    threshold_by_risk: dict[Risk, float] = Field(default_factory=dict)
    ladder: list[EscalationAction] = Field(default_factory=list)
    caps: EscalationCapsConfig = Field(default_factory=EscalationCapsConfig)
    on_cap_reached: Literal["return_best_with_flag"] = "return_best_with_flag"


class LearningConfig(BaseModel):
    enabled: bool = False
    run_log_db: str = "results/runs.sqlite"
    refit_every_n_runs: int = Field(gt=0, default=50)
    min_runs_before_refit: int = Field(gt=0, default=100)


class SplitsConfig(BaseModel):
    validation: float = Field(gt=0.0, lt=1.0, default=0.3)
    test: float = Field(gt=0.0, lt=1.0, default=0.7)


class LLMJudgeConfig(BaseModel):
    enabled: bool = True
    model: str = "large"
    manual_spot_check_n: int = Field(ge=0, default=20)


class GradingConfig(BaseModel):
    numeric_tolerance: float = Field(ge=0.0, default=0.01)
    exact_match_types: list[str] = Field(default_factory=lambda: ["numeric", "short_text"])
    llm_judge: LLMJudgeConfig = Field(default_factory=LLMJudgeConfig)


class BenchmarkConfig(BaseModel):
    dataset_path: str = "data/queries.jsonl"
    challenge_dataset_path: str = "data/queries_challenge.jsonl"
    escalation_challenge: bool = False
    buckets: list[Bucket] = Field(
        default_factory=lambda: [Bucket.TRIVIAL, Bucket.RETRIEVAL, Bucket.TOOL, Bucket.HIGH_RISK]
    )
    budget_tier_by_bucket: dict[str, Literal["easy", "medium", "hard"]] = Field(
        default_factory=lambda: {
            "trivial": "easy",
            "tool": "easy",
            "retrieval": "medium",
            "high_risk": "hard",
        }
    )
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    systems: list[SystemName] = Field(default_factory=list)
    ablations: list[SystemName] = Field(default_factory=list)
    threshold_sweep: list[float] = Field(default_factory=list)
    grading: GradingConfig = Field(default_factory=GradingConfig)
    repeats: int = Field(ge=1, default=1)
    concurrency: int = Field(ge=1, default=4)
    output_dir: str = "results"
    record_metadata: list[str] = Field(default_factory=list)


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    stream_events: bool = True
    max_upload_bytes: int = Field(gt=0, default=5_242_880)
    max_audio_bytes: int = Field(gt=0, default=10_485_760)
    max_request_bytes: int = Field(gt=0, default=12_582_912)
    max_query_chars: int = Field(gt=0, default=4000)
    demo_queries: dict[str, str] = Field(default_factory=dict)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: Literal["json", "text"] = "json"
    trace_dir: str = "results/traces"


class PathsConfig(BaseModel):
    data_dir: str = "data"
    results_dir: str = "results"
    models_dir: str = "models"


class NeuroRouteConfig(BaseModel):
    """Top-level configuration parsed from config.yaml."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    models: dict[str, ModelConfig]
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    estimator: EstimatorConfig = Field(default_factory=EstimatorConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    executor: ExecutorConfig = Field(default_factory=ExecutorConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    learning: LearningConfig = Field(default_factory=LearningConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @property
    def config_hash(self) -> str:
        """Deterministic hash of normalized config so results stay reproducible."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def resolve_env(self, env_name: str, default: str = "") -> str:
        """Return environment variable value or default without storing secrets in config."""
        if not env_name:
            return default
        value = os.environ.get(env_name, "").strip()
        return value if value else default

    def model_for_node(self, node_type: NodeType) -> tuple[str, ModelConfig]:
        """Lookup configured model key and settings matching a NodeType."""
        for key, cfg in self.models.items():
            if cfg.node_type == node_type:
                return key, cfg
        raise KeyError(f"No model configured for node_type={node_type.value}")


def git_commit_or_unknown() -> str:
    """Return short Git commit hash or 'unknown' when repository metadata is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def load_config(
    path: str | Path = "config.yaml", *, load_dotenv_file: bool = True
) -> NeuroRouteConfig:
    """Load YAML config and optionally populate environment variables from .env."""
    if load_dotenv_file:
        env_path = Path(path).resolve().parent / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)
        else:
            load_dotenv(override=False)

    cfg_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return NeuroRouteConfig.model_validate(raw)
