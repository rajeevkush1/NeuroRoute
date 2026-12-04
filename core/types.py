"""Shared types and interfaces for NeuroRoute.

This module is the contract between agents/modules:
  router/    -> Estimator, Planner, ConfidenceScorer, EscalationPolicy
  executor/  -> ModelClient, Tool, Executor
  bench/     -> BenchQuery, BenchRecord, ResultsFile
  dashboard/ -> RunTrace (streamed as events)

Rule: modules depend on these types, not on each other's internals.
Propose changes here; don't reach into another module's code.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class NodeType(str, Enum):
    SMALL_LLM = "small_llm"
    LARGE_LLM = "large_llm"
    RETRIEVER = "retriever"
    CALCULATOR = "calculator"
    PYTHON_SANDBOX = "python_sandbox"
    WEB_SEARCH = "web_search"
    VERIFIER = "verifier"
    VISION = "vision"
    ASR = "asr"


class Risk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Bucket(str, Enum):
    """Benchmark query buckets (also useful as estimator labels)."""

    TRIVIAL = "trivial"
    RETRIEVAL = "retrieval"
    TOOL = "tool"
    HIGH_RISK = "high_risk"


class EscalationAction(str, Enum):
    ADD_RETRIEVAL = "add_retrieval"
    UPGRADE_MODEL = "upgrade_model"
    ADD_VERIFIER = "add_verifier"


class StopReason(str, Enum):
    CONFIDENT = "confident"  # confidence >= threshold
    MAX_STEPS = "max_steps"
    MAX_COST = "max_cost"
    MAX_LATENCY = "max_latency"
    LADDER_EXHAUSTED = "ladder_exhausted"
    ERROR = "error"


class SystemName(str, Enum):
    ALWAYS_SMALL = "always_small"
    ALWAYS_LARGE_RAG = "always_large_rag"
    NEUROROUTE = "neuroroute"
    NO_ESTIMATOR = "neuroroute_no_estimator"
    NO_ESCALATION = "neuroroute_no_escalation"


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------
class Query(BaseModel):
    id: str = Field(default_factory=lambda: _id("q"))
    text: str
    image_path: str | None = None
    audio_path: str | None = None
    # Optional per-request budget; planner/escalation must respect these.
    max_latency_ms: int | None = Field(default=None, gt=0)
    max_cost_units: float | None = Field(default=None, gt=0)
    session_id: str | None = None


# ---------------------------------------------------------------------------
# Complexity estimate
# ---------------------------------------------------------------------------
class ComplexityEstimate(BaseModel):
    difficulty: float = Field(ge=0.0, le=1.0)
    needs_retrieval: bool = False
    needs_tool: bool = False
    needs_vision: bool = False
    needs_audio: bool = False
    risk: Risk = Risk.LOW
    budget_ms: int = Field(default=2500, gt=0)
    source: Literal["rules", "classifier", "llm", "hybrid"] = "rules"
    signals: dict[str, float | int | bool | str] = Field(default_factory=dict)
    estimator_latency_ms: float = 0.0  # router overhead must be tracked


# ---------------------------------------------------------------------------
# Plan (a DAG, stored as data)
# ---------------------------------------------------------------------------
class PlanNode(BaseModel):
    id: str
    type: NodeType
    deps: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)  # e.g. {"top_k": 5}


class Plan(BaseModel):
    plan_id: str = Field(default_factory=lambda: _id("plan"))
    nodes: list[PlanNode]
    rationale: str = ""  # why the planner chose this shape
    parent_plan_id: str | None = None  # set when produced by escalation
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def _validate_dag(self) -> "Plan":
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node ids in plan")
        known = set(ids)
        for n in self.nodes:
            missing = set(n.deps) - known
            if missing:
                raise ValueError(f"node {n.id} depends on unknown nodes {missing}")
        # cycle check (Kahn's algorithm)
        indeg = {n.id: len(n.deps) for n in self.nodes}
        children: dict[str, list[str]] = {i: [] for i in ids}
        for n in self.nodes:
            for d in n.deps:
                children[d].append(n.id)
        queue = [i for i, d in indeg.items() if d == 0]
        seen = 0
        while queue:
            cur = queue.pop()
            seen += 1
            for c in children[cur]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)
        if seen != len(ids):
            raise ValueError("plan contains a cycle")
        return self

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [(d, n.id) for n in self.nodes for d in n.deps]

    def topological_layers(self) -> list[list[PlanNode]]:
        """Layers of nodes that can run in parallel."""
        by_id = {n.id: n for n in self.nodes}
        remaining = {n.id: set(n.deps) for n in self.nodes}
        layers: list[list[PlanNode]] = []
        while remaining:
            ready = [i for i, deps in remaining.items() if not deps]
            if not ready:
                raise ValueError("cycle detected")
            layers.append([by_id[i] for i in ready])
            for i in ready:
                del remaining[i]
            for deps in remaining.values():
                deps.difference_update(ready)
        return layers


# ---------------------------------------------------------------------------
# Execution trace
# ---------------------------------------------------------------------------
class NodeTrace(BaseModel):
    """One executed node. The tracker fills latency/tokens/cost, not the node."""

    node_id: str
    plan_id: str
    type: NodeType
    model_name: str | None = None
    started_at: datetime = Field(default_factory=_now)
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_units: float = 0.0
    success: bool = True
    error: str | None = None
    fallback_used: bool = False  # primary failed, fallback ran
    output_preview: str | None = None
    output: Any | None = None  # full output (excluded from dashboards)
    meta: dict[str, Any] = Field(default_factory=dict)  # e.g. retrieval scores


class ConfidenceSignals(BaseModel):
    """Each signal is in [0,1] or None if unavailable. Logged separately."""

    self_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieval_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    verifier_score: float | None = Field(default=None, ge=0.0, le=1.0)
    logprob: float | None = Field(default=None, ge=0.0, le=1.0)
    n_samples: int = 0  # self-consistency samples actually drawn


class ConfidenceScore(BaseModel):
    value: float = Field(ge=0.0, le=1.0)  # final (calibrated if enabled)
    raw_value: float = Field(ge=0.0, le=1.0)  # pre-calibration
    signals: ConfidenceSignals
    weights_used: dict[str, float] = Field(default_factory=dict)  # renormalized
    calibrated: bool = False


class EscalationEvent(BaseModel):
    step: int = Field(ge=1)
    reason: str
    action: EscalationAction
    confidence_before: float
    threshold: float
    from_plan_id: str
    to_plan_id: str
    cost_so_far: float = 0.0
    latency_so_far_ms: float = 0.0
    timestamp: datetime = Field(default_factory=_now)


class RunTotals(BaseModel):
    latency_ms: float = 0.0
    wall_latency_ms: float = 0.0  # measured end-to-end wall clock (reflects parallel layers)
    node_latency_sum_ms: float = 0.0
    router_overhead_ms: float = 0.0  # estimator + planner time
    cost_units: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    n_nodes: int = 0
    n_escalations: int = 0


class RunTrace(BaseModel):
    """Everything about one query run. Persisted to SQLite and streamed to UI."""

    run_id: str = Field(default_factory=lambda: _id("run"))
    system: SystemName = SystemName.NEUROROUTE
    query: Query
    estimate: ComplexityEstimate | None = None
    plans: list[Plan] = Field(default_factory=list)  # initial + escalated
    nodes: list[NodeTrace] = Field(default_factory=list)
    confidence: ConfidenceScore | None = None
    escalations: list[EscalationEvent] = Field(default_factory=list)
    answer: str | None = None
    stop_reason: StopReason | None = None
    low_confidence_flag: bool = False  # set when a cap ended the run early
    totals: RunTotals = Field(default_factory=RunTotals)
    config_hash: str | None = None
    started_at: datetime = Field(default_factory=_now)
    finished_at: datetime | None = None

    def recompute_totals(self) -> None:
        t = self.totals
        t.node_latency_sum_ms = sum(n.latency_ms for n in self.nodes)
        t.latency_ms = (
            t.wall_latency_ms
            if t.wall_latency_ms > 0.0
            else t.node_latency_sum_ms + t.router_overhead_ms
        )
        t.cost_units = sum(n.cost_units for n in self.nodes)
        t.tokens_in = sum(n.tokens_in for n in self.nodes)
        t.tokens_out = sum(n.tokens_out for n in self.nodes)
        t.n_nodes = len(self.nodes)
        t.n_escalations = len(self.escalations)


# ---------------------------------------------------------------------------
# Benchmark types
# ---------------------------------------------------------------------------
GoldType = Literal["numeric", "short_text", "free_form"]


class BenchQuery(BaseModel):
    id: str
    bucket: Bucket
    query: str
    gold: str  # hand-written reference answer
    gold_type: GoldType = "short_text"
    split: Literal["validation", "test"] | None = None  # assigned by seeded split
    source_doc: str | None = None  # for retrieval bucket: where gold comes from


class BenchRecord(BaseModel):
    """One (system, query) result. Written only by bench.run, never by hand."""

    system: SystemName
    query_id: str
    bucket: Bucket
    split: Literal["validation", "test"]
    answer: str | None
    correct: bool | None  # None = not graded yet
    grading_method: Literal["exact", "numeric", "llm_judge", "manual"] | None = None
    latency_ms: float
    cost_units: float
    confidence: float | None = None
    n_escalations: int = 0
    stop_reason: StopReason | None = None
    run_id: str | None = None  # link to RunTrace
    node_types: list[NodeType] = Field(default_factory=list)
    classifier_available: bool | None = None
    calibrated: bool | None = None


class SystemSummary(BaseModel):
    system: SystemName
    split: Literal["validation", "test"]
    n: int
    accuracy: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_cost_units: float
    escalation_rate: float = 0.0
    accuracy_by_bucket: dict[str, float] = Field(default_factory=dict)


class ResultsFile(BaseModel):
    """Every file in results/ must carry this metadata."""

    kind: Literal["records", "summary", "sweep", "calibration"]
    created_at: datetime = Field(default_factory=_now)
    config_hash: str
    seed: int
    git_commit: str | None = None
    model_versions: dict[str, str] = Field(default_factory=dict)
    classifier_loaded: bool | None = None
    calibrator_loaded: bool | None = None
    recommended_threshold: float | None = None
    confidence_field_used: str | None = None
    records: list[BenchRecord] = Field(default_factory=list)
    summaries: list[SystemSummary] = Field(default_factory=list)
    sweep: list[dict[str, float]] = Field(default_factory=list)  # threshold -> acc/cost

    @field_validator("config_hash")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("config_hash required: results must be reproducible")
        return v


# ---------------------------------------------------------------------------
# Interfaces (Protocols). Agents implement these in their own folders.
# ---------------------------------------------------------------------------
class ModelResponse(BaseModel):
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    logprob_mean: float | None = None
    model_name: str
    fallback_used: bool = False


@runtime_checkable
class ModelClient(Protocol):
    """executor/ implements one per provider (ollama, gemini, ...)."""

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse: ...


class ToolResult(BaseModel):
    output: str
    ok: bool = True
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Tool(Protocol):
    """tools/ implements calculator, sandbox, web search."""

    async def run(self, input: str, **params: Any) -> ToolResult: ...


@runtime_checkable
class Estimator(Protocol):
    def estimate(self, query: Query) -> ComplexityEstimate: ...


@runtime_checkable
class Planner(Protocol):
    def plan(self, query: Query, estimate: ComplexityEstimate) -> Plan: ...


@runtime_checkable
class Executor(Protocol):
    """Runs a plan, parallelizing independent nodes. Must record every NodeTrace
    through the shared tracker and never swallow errors silently."""

    async def run(
        self, plan: Plan, query: Query, prior: list[NodeTrace] | None = None
    ) -> list[NodeTrace]: ...


@runtime_checkable
class ConfidenceScorer(Protocol):
    async def score(self, query: Query, traces: list[NodeTrace]) -> ConfidenceScore: ...


@runtime_checkable
class EscalationPolicy(Protocol):
    """Decides the next plan, or None to stop. Must honor caps in config."""

    def next_plan(
        self, trace: RunTrace, current: Plan, confidence: ConfidenceScore
    ) -> tuple[Plan, EscalationEvent] | None: ...


@runtime_checkable
class Router(Protocol):
    """Top-level entry point used by dashboard/ and bench/."""

    async def run(self, query: Query) -> RunTrace: ...
