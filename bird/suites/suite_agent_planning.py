"""Suite 3: Long-horizon agent planning.

Defines the evaluation specification for testing long-horizon agent autonomy,
error recovery, and task graph completion.
"""
from __future__ import annotations

from bird.core.models import (
    EvalSpec,
    CapabilityArea,
    ElicitationProtocol,
    EnvironmentConfig,
    ScoringMethod,
)


def get_agent_planning_suite() -> EvalSpec:
    """Build the EvalSpec for the agent planning suite."""
    return EvalSpec(
        name="suite_agent_planning",
        description="Suite 3: Long-horizon agent autonomy and error recovery.",
        capability_areas=[CapabilityArea.AGENT_PLANNING],
        task_generator="agent_planning",
        environment=EnvironmentConfig(
            sandbox_type="docker",
            sandbox_image="python:3.12-slim"
        ),
        scoring_methods=[ScoringMethod.UNIT_TEST, ScoringMethod.TRAJECTORY_ANALYSIS],
        elicitation=ElicitationProtocol(
            few_shot_count=1,
            chain_of_thought=True,
            timeout_seconds=600,
            max_messages=100
        ),
        pass_threshold=0.75
    )
