"""Suite 5: Deployment simulation.

Defines the evaluation specification for validating systems under realistic user traffic
and session prefix context.
"""
from __future__ import annotations

from bird.core.models import (
    EvalSpec,
    CapabilityArea,
    ElicitationProtocol,
    EnvironmentConfig,
    ScoringMethod,
)


def get_deployment_suite() -> EvalSpec:
    """Build the EvalSpec for the deployment simulation suite."""
    return EvalSpec(
        name="suite_deployment",
        description="Suite 5: Deployment simulation and session continuity validation.",
        capability_areas=[CapabilityArea.DEPLOYMENT_REALISM],
        task_generator="deployment_simulation",
        environment=EnvironmentConfig(
            sandbox_type="local"
        ),
        scoring_methods=[ScoringMethod.MODEL_JUDGE],
        elicitation=ElicitationProtocol(
            few_shot_count=0,
            chain_of_thought=False,
            timeout_seconds=120
        ),
        pass_threshold=0.80
    )
