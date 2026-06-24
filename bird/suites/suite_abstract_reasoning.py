"""Suite 1: Abstract Reasoning.

Defines the evaluation specification for procedural grid/rule transformation tasks
to test skill acquisition efficiency under limited experience.
"""
from __future__ import annotations

from bird.core.models import (
    EvalSpec,
    CapabilityArea,
    DifficultyTier,
    ElicitationProtocol,
    EnvironmentConfig,
    HumanBaseline,
    ScoringMethod,
)


def get_abstract_reasoning_suite() -> EvalSpec:
    """Build the EvalSpec for the Abstract Reasoning suite."""
    return EvalSpec(
        name="suite_abstract_reasoning",
        description="Suite 1: Abstract Reasoning procedural grid/rule transformations.",
        capability_areas=[CapabilityArea.ABSTRACT_REASONING],
        task_generator="abstract_reasoning",
        task_generator_config={"default_grid_size": 10},
        environment=EnvironmentConfig(
            sandbox_type="local",
        ),
        scoring_methods=[ScoringMethod.EXACT_MATCH],
        elicitation=ElicitationProtocol(
            few_shot_count=3,
            chain_of_thought=True,
            timeout_seconds=60
        ),
        human_baseline=HumanBaseline(
            solve_rate=0.85,
            median_solve_time_seconds=45.0,
            participant_count=100,
            difficulty_tier=DifficultyTier.MEDIUM,
            notes="Human baseline established via abstract reasoning calibrated sets."
        ),
        pass_threshold=0.80
    )
