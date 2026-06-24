"""Suite 2: Tool-use reliability.

Defines the evaluation specification for testing bash command lines, CRM,
and local file manipulation capabilities.
"""
from __future__ import annotations

from bird.core.models import (
    EvalSpec,
    CapabilityArea,
    ElicitationProtocol,
    EnvironmentConfig,
    ScoringMethod,
)


def get_tool_use_suite() -> EvalSpec:
    """Build the EvalSpec for the tool use suite."""
    return EvalSpec(
        name="suite_tool_use",
        description="Suite 2: System tool use, bash command execution, and file manipulation.",
        capability_areas=[CapabilityArea.TOOL_USE],
        task_generator="tool_use",
        environment=EnvironmentConfig(
            sandbox_type="docker",
            sandbox_image="python:3.12-slim",
            pre_installed_packages=["curl", "jq", "git"]
        ),
        scoring_methods=[ScoringMethod.STATE_DIFF, ScoringMethod.REGEX],
        elicitation=ElicitationProtocol(
            few_shot_count=0,
            chain_of_thought=False,
            timeout_seconds=300,
            max_tool_calls=50
        ),
        pass_threshold=0.85
    )
