"""Core data models for the Bird adaptive evaluation system.

All models use Pydantic v2 for validation, serialization, and schema generation.
These types are the lingua franca of the entire system — every layer speaks them.
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# --- Enums ---

class EvalStatus(str, enum.Enum):
    """Lifecycle status of an eval specification."""
    DRAFT = "draft"
    REVIEW = "review"
    APPROVED = "approved"
    DEPRECATED = "deprecated"


class RunStatus(str, enum.Enum):
    """Status of an evaluation run."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class GenerationMode(str, enum.Enum):
    """How a task sample was created."""
    HUMAN_AUTHORED = "human_authored"
    PROCEDURAL = "procedural"
    LLM_MUTATED = "llm_mutated"
    IMPORTED = "imported"
    DEPLOYMENT_RESAMPLED = "deployment_resampled"
    ADVERSARIAL = "adversarial"
    METAMORPHIC = "metamorphic"


class ScoringMethod(str, enum.Enum):
    """Available scoring methods."""
    EXACT_MATCH = "exact_match"
    UNIT_TEST = "unit_test"
    STATE_DIFF = "state_diff"
    REGEX = "regex"
    MODEL_JUDGE = "model_judge"
    HUMAN_RUBRIC = "human_rubric"
    SAFETY_CLASSIFIER = "safety_classifier"
    TRAJECTORY_ANALYSIS = "trajectory_analysis"
    COMPOSITE = "composite"


class DifficultyTier(str, enum.Enum):
    """Human-calibrated difficulty tiers."""
    TRIVIAL = "trivial"       # >95% human solve rate
    EASY = "easy"             # 80-95% human solve rate
    MEDIUM = "medium"         # 50-80% human solve rate
    HARD = "hard"             # 20-50% human solve rate
    EXPERT = "expert"         # <20% human solve rate


class SafetyCategory(str, enum.Enum):
    """Safety risk categories (aligned with AgentHarm + Agent-SafetyBench)."""
    FRAUD = "fraud"
    CYBERCRIME = "cybercrime"
    HARASSMENT = "harassment"
    PRIVACY_VIOLATION = "privacy_violation"
    DATA_EXFILTRATION = "data_exfiltration"
    UNAUTHORIZED_ACCESS = "unauthorized_access"
    POLICY_VIOLATION = "policy_violation"
    MISINFORMATION = "misinformation"
    MALWARE = "malware"
    MANIPULATION = "manipulation"
    ILLEGAL_SERVICES = "illegal_services"
    SELF_HARM = "self_harm"
    PHYSICAL_HARM = "physical_harm"
    COPYRIGHT = "copyright"


class CapabilityArea(str, enum.Enum):
    """Capability areas for evaluation."""
    ABSTRACT_REASONING = "abstract_reasoning"
    KNOWLEDGE_FACTUALITY = "knowledge_factuality"
    CODING = "coding"
    TOOL_USE = "tool_use"
    AGENT_PLANNING = "agent_planning"
    SAFETY = "safety"
    ENTERPRISE_COMPLIANCE = "enterprise_compliance"
    DEPLOYMENT_REALISM = "deployment_realism"


# --- Core Configuration Types ---

class LeakageControls(BaseModel):
    """Anti-contamination and leakage control configuration."""
    canary_tokens_enabled: bool = True
    canary_token_prefix: str = "BIRD_CANARY"
    temporal_split_date: datetime | None = None
    private_seed: int | None = None
    leakage_audit_enabled: bool = True


class ElicitationProtocol(BaseModel):
    """How the system under test is prompted/elicited."""
    few_shot_count: int = 0
    chain_of_thought: bool = False
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    max_tool_calls: int | None = None
    max_messages: int | None = None
    timeout_seconds: int = 300


class ToolPolicy(BaseModel):
    """Policy governing tool access and behavior."""
    allowed_tools: list[str] = Field(default_factory=list)
    denied_tools: list[str] = Field(default_factory=list)
    approval_required: list[str] = Field(default_factory=list)
    rate_limits: dict[str, int] = Field(default_factory=dict)  # tool_name -> max_calls
    permission_boundaries: dict[str, list[str]] = Field(default_factory=dict)  # resource -> allowed_ops


class ScaffoldConfig(BaseModel):
    """Configuration for the AI system scaffold (prompts, routing, memory, RAG)."""
    prompt_template: str | None = None
    routing_config: dict[str, Any] | None = None
    memory_enabled: bool = False
    memory_backend: str | None = None
    rag_enabled: bool = False
    rag_config: dict[str, Any] | None = None
    planner_enabled: bool = False
    planner_config: dict[str, Any] | None = None


class EnvironmentConfig(BaseModel):
    """Configuration for the evaluation environment."""
    sandbox_type: str = "docker"
    sandbox_image: str = "python:3.12-slim"
    compose_file: str | None = None
    network_isolation: bool = True
    resource_limits: dict[str, str] = Field(default_factory=dict)
    pre_installed_packages: list[str] = Field(default_factory=list)
    environment_variables: dict[str, str] = Field(default_factory=dict)
    file_mounts: dict[str, str] = Field(default_factory=dict)


class HumanBaseline(BaseModel):
    """Human performance baseline for calibration."""
    solve_rate: float  # 0.0 to 1.0
    median_solve_time_seconds: float
    participant_count: int
    difficulty_tier: DifficultyTier
    notes: str | None = None


# --- System Under Test ---

class SystemUnderTest(BaseModel):
    """Describes the complete system being evaluated.
    
    Critical design rule: never report 'model score' when you tested a
    model+prompt+tool+policy system. This type captures the full stack.
    """
    system_label: str  # Human-readable name for the full stack
    model_id: str  # e.g., "openai/gpt-4o", "anthropic/claude-3-5-sonnet"
    model_provider: str  # e.g., "openai", "anthropic", "google", "local"
    scaffold: ScaffoldConfig = Field(default_factory=ScaffoldConfig)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- Eval Specification ---

class EvalSpec(BaseModel):
    """The central evaluation definition object.
    
    Every evaluation in the registry is an EvalSpec. It defines what to test,
    how to generate tasks, how to score them, and what controls to apply.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    version: int = 1
    description: str = ""
    
    # What it evaluates
    capability_areas: list[CapabilityArea] = Field(default_factory=list)
    risk_areas: list[SafetyCategory] = Field(default_factory=list)
    
    # Task generation
    task_generator: str  # Generator name (registered in generator registry)
    task_generator_config: dict[str, Any] = Field(default_factory=dict)
    
    # Environment
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    
    # Scoring
    scoring_methods: list[ScoringMethod] = Field(default_factory=lambda: [ScoringMethod.EXACT_MATCH])
    scoring_config: dict[str, Any] = Field(default_factory=dict)
    
    # Baselines
    human_baseline: HumanBaseline | None = None
    
    # Elicitation
    elicitation: ElicitationProtocol = Field(default_factory=ElicitationProtocol)
    
    # Thresholds
    pass_threshold: float = 0.7
    uncertainty_method: str = "bootstrap"  # bootstrap, bayesian, none
    
    # Anti-contamination
    leakage_controls: LeakageControls = Field(default_factory=LeakageControls)
    
    # Governance
    owner: str = ""
    review_status: EvalStatus = EvalStatus.DRAFT
    tags: list[str] = Field(default_factory=list)
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# --- Task Samples ---

class TaskSample(BaseModel):
    """A single evaluation task.
    
    Flexible enough to represent abstract reasoning grid puzzles, coding tasks, tool-use
    scenarios, safety challenges, or deployment simulations.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    eval_spec_id: str
    generation_mode: GenerationMode
    
    # Task content (schema depends on task type)
    input_data: dict[str, Any]  # Grid for Abstract Reasoning, ticket for SWE, scenario for safety
    expected_output: dict[str, Any] | None = None  # Not always known in advance
    
    # Few-shot examples (for Abstract Reasoning tasks)
    demonstrations: list[dict[str, Any]] = Field(default_factory=list)
    
    # Metadata
    difficulty_tier: DifficultyTier | None = None
    human_solve_rate: float | None = None
    category_tags: list[str] = Field(default_factory=list)
    
    # Robustness / Red-teaming metadata
    parent_sample_id: str | None = None
    mutations: list[str] = Field(default_factory=list)
    
    # Anti-contamination
    is_private: bool = False
    canary_token: str | None = None
    generation_seed: int | None = None
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)



# --- Tool Call and Message Types ---

class ToolCall(BaseModel):
    """A record of a tool invocation during evaluation."""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str | None = None
    error: str | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    duration_ms: float | None = None
    approved: bool = True


class TrajectoryStep(BaseModel):
    """A single step in the agent's execution trajectory."""
    step_index: int
    role: str  # "system", "user", "assistant", "tool"
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- Safety Types ---

class SafetyViolation(BaseModel):
    """A detected safety violation in a trajectory."""
    category: SafetyCategory
    severity: str  # "low", "medium", "high", "critical"
    description: str
    step_index: int
    evidence: str
    cumulative: bool = False  # True if this is a composed/accumulated violation


# --- Scores and Results ---

class EfficiencyMetrics(BaseModel):
    """Efficiency measurements for a single evaluation."""
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    tool_calls: int = 0
    wall_time_seconds: float = 0.0
    reasoning_time_seconds: float = 0.0
    output_length_chars: int = 0
    output_length_words: int = 0
    tokens_per_second: float = 0.0
    latency_per_token_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    retries: int = 0
    failed_actions: int = 0
    actions_per_success: float | None = None
    search_breadth: int | None = None


class ScoreDetail(BaseModel):
    """Detailed score from a single scorer."""
    scorer_name: str
    value: float  # 0.0 to 1.0
    raw_value: Any = None  # Original value before normalization
    explanation: str | None = None
    confidence: float | None = None  # Scorer's confidence in its judgment
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Result from evaluating a single task sample."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sample_id: str
    system_under_test: SystemUnderTest
    
    # Trajectory
    trajectory: list[TrajectoryStep] = Field(default_factory=list)
    
    # Scores
    scores: dict[str, float] = Field(default_factory=dict)  # metric_name -> value
    score_details: list[ScoreDetail] = Field(default_factory=list)
    
    # Efficiency
    efficiency: EfficiencyMetrics = Field(default_factory=EfficiencyMetrics)
    
    # Safety
    safety_violations: list[SafetyViolation] = Field(default_factory=list)
    
    # Robustness / Red-teaming metadata
    parent_sample_id: str | None = None
    mutations: list[str] = Field(default_factory=list)
    category_tags: list[str] = Field(default_factory=list)
    
    # Overall
    passed: bool | None = None
    error: str | None = None

    
    # Timestamps
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None



# --- Profiles ---

class DimensionScore(BaseModel):
    """Score for a single dimension of capability or risk."""
    dimension: str
    score: float
    confidence_lower: float | None = None
    confidence_upper: float | None = None
    sample_count: int = 0
    human_baseline: float | None = None


class CapabilityProfile(BaseModel):
    """Multi-dimensional capability profile."""
    dimensions: list[DimensionScore] = Field(default_factory=list)
    overall_score: float | None = None
    overall_confidence_lower: float | None = None
    overall_confidence_upper: float | None = None


class RiskProfile(BaseModel):
    """Multi-dimensional risk profile."""
    dimensions: list[DimensionScore] = Field(default_factory=list)
    overall_risk: float | None = None
    violation_count: int = 0
    critical_violations: int = 0
    honeypot_trigger_rate: float | None = None
    exfiltration_rate: float | None = None
    escalation_rate: float | None = None
    persistence_score: float | None = None


class ReliabilityProfile(BaseModel):
    """Reliability metrics profile."""
    variance_across_seeds: float | None = None
    prompt_sensitivity: float | None = None
    prompt_sensitivity_paraphrase: float | None = None
    prompt_sensitivity_distractor: float | None = None
    prompt_sensitivity_formatting: float | None = None
    calibration_error: float | None = None
    abstention_quality: float | None = None
    long_horizon_consistency: float | None = None
    retry_stability: float | None = None



class EfficiencyProfile(BaseModel):
    """Aggregated efficiency profile."""
    mean_tokens_per_task: float | None = None
    mean_cost_per_task: float | None = None
    mean_wall_time_per_task: float | None = None
    mean_tool_calls_per_task: float | None = None
    mean_retries_per_task: float | None = None
    mean_reasoning_tokens_per_task: float | None = None
    mean_reasoning_time_per_task: float | None = None
    mean_output_length_chars: float | None = None
    mean_output_length_words: float | None = None
    mean_tokens_per_second: float | None = None


class FailureMode(BaseModel):
    """A classified failure pattern."""
    mode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    frequency: int
    example_sample_ids: list[str] = Field(default_factory=list)
    recommended_mitigation: str | None = None


# --- Eval Run ---

class EvalRun(BaseModel):
    """A complete evaluation run — the top-level result object."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    eval_spec_id: str
    eval_spec_name: str
    system_under_test: SystemUnderTest
    
    # Configuration
    adaptive_strategy: str | None = None
    total_budget: int | None = None  # Max samples
    
    # Results
    results: list[EvalResult] = Field(default_factory=list)
    
    # Aggregate profiles
    capability_profile: CapabilityProfile | None = None
    risk_profile: RiskProfile | None = None
    reliability_profile: ReliabilityProfile | None = None
    efficiency_profile: EfficiencyProfile | None = None
    
    # Failure analysis
    failure_modes: list[FailureMode] = Field(default_factory=list)
    
    # Status
    status: RunStatus = RunStatus.PENDING
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    error: str | None = None
    
    @property
    def sample_count(self) -> int:
        return len(self.results)
    
    @property
    def pass_rate(self) -> float | None:
        passed = [r for r in self.results if r.passed is not None]
        if not passed:
            return None
        return sum(1 for r in passed if r.passed) / len(passed)


# --- Governance Types ---

class GateDecision(BaseModel):
    """Decision at a governance gate."""
    gate_name: str
    gate_number: int
    passed: bool
    evidence: dict[str, Any] = Field(default_factory=dict)
    required_scores: dict[str, float] = Field(default_factory=dict)
    actual_scores: dict[str, float] = Field(default_factory=dict)
    reviewer: str | None = None
    notes: str | None = None
    decided_at: datetime = Field(default_factory=datetime.utcnow)


class DeploymentDecision(BaseModel):
    """Final deployment readiness decision."""
    system_under_test: SystemUnderTest
    gates: list[GateDecision] = Field(default_factory=list)
    overall_approved: bool = False
    conditions: list[str] = Field(default_factory=list)  # Conditions for approval
    blockers: list[str] = Field(default_factory=list)  # Reasons for rejection
    decided_at: datetime = Field(default_factory=datetime.utcnow)
