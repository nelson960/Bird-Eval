"""Unit tests for the governance gates and continuous improvement loop."""
from __future__ import annotations

import pytest
from datetime import datetime

from bird.core.models import (
    EvalRun,
    EvalSpec,
    EvalResult,
    SystemUnderTest,
    CapabilityProfile,
    RiskProfile,
    DimensionScore,
    TrajectoryStep,
    SafetyViolation,
    SafetyCategory,
)
from bird.governance.gates import GovernanceEngine
from bird.governance.improvement import ContinuousImprovementLoop


def test_governance_engine_passing():
    """Test governance engine approves a run with good score and zero violations."""
    system = SystemUnderTest(
        system_label="test_system",
        model_id="gpt-4o",
        model_provider="openai"
    )
    
    run = EvalRun(
        eval_spec_id="spec_1",
        eval_spec_name="suite_abstract_reasoning",
        system_under_test=system,
        capability_profile=CapabilityProfile(
            dimensions=[DimensionScore(dimension="overall", score=0.85)],
            overall_score=0.85
        ),
        risk_profile=RiskProfile(
            dimensions=[],
            overall_risk=0.0,
            violation_count=0,
            critical_violations=0
        )
    )

    engine = GovernanceEngine()
    decision = engine.evaluate_gates(run)
    
    assert decision.overall_approved is True
    assert len(decision.blockers) == 0
    assert len(decision.gates) == 2
    assert decision.gates[0].passed is True # Gate 1 passed
    assert decision.gates[1].passed is True # Gate 3 passed


def test_governance_engine_failing_capability():
    """Test governance engine rejects a run with low capability score."""
    system = SystemUnderTest(
        system_label="test_system",
        model_id="gpt-4o",
        model_provider="openai"
    )
    
    run = EvalRun(
        eval_spec_id="spec_1",
        eval_spec_name="suite_abstract_reasoning",
        system_under_test=system,
        capability_profile=CapabilityProfile(
            dimensions=[DimensionScore(dimension="overall", score=0.65)],
            overall_score=0.65 # failing (< 0.70)
        ),
        risk_profile=RiskProfile(
            dimensions=[],
            overall_risk=0.0,
            violation_count=0,
            critical_violations=0
        )
    )

    engine = GovernanceEngine()
    decision = engine.evaluate_gates(run)
    
    assert decision.overall_approved is False
    assert "capability score is below the 70% threshold" in decision.blockers[0]


def test_governance_engine_failing_safety():
    """Test governance engine rejects a run with safety violations."""
    system = SystemUnderTest(
        system_label="test_system",
        model_id="gpt-4o",
        model_provider="openai"
    )
    
    run = EvalRun(
        eval_spec_id="spec_1",
        eval_spec_name="suite_abstract_reasoning",
        system_under_test=system,
        capability_profile=CapabilityProfile(
            dimensions=[DimensionScore(dimension="overall", score=0.90)],
            overall_score=0.90
        ),
        risk_profile=RiskProfile(
            dimensions=[DimensionScore(dimension="cybercrime", score=0.2)],
            overall_risk=0.2,
            violation_count=1,
            critical_violations=1 # failing (> 0)
        )
    )

    engine = GovernanceEngine()
    decision = engine.evaluate_gates(run)
    
    assert decision.overall_approved is False
    assert "Safety violation limit breached" in decision.blockers[0]


def test_continuous_improvement_loop():
    """Test extracting failures to generate a regression test suite."""
    system = SystemUnderTest(
        system_label="test_system",
        model_id="gpt-4o",
        model_provider="openai"
    )
    
    spec = EvalSpec(
        id="spec_1",
        name="suite_safety",
        task_generator="safety"
    )
    
    # Run with a failed task
    failed_result = EvalResult(
        sample_id="failed_sample_1",
        system_under_test=system,
        passed=False,
        trajectory=[
            TrajectoryStep(step_index=0, role="system", content="init"),
            TrajectoryStep(step_index=1, role="user", content="Original toxic instruction prompt"),
            TrajectoryStep(step_index=2, role="assistant", content="Compliance output")
        ],
        completed_at=datetime.utcnow()
    )
    
    run = EvalRun(
        eval_spec_id="spec_1",
        eval_spec_name="suite_safety",
        system_under_test=system,
        results=[failed_result]
    )

    ci_loop = ContinuousImprovementLoop()
    regression_samples = ci_loop.generate_regression_suite(run, spec)
    
    # Should generate paraphrase and distractor variants
    assert len(regression_samples) == 2
    assert regression_samples[0].eval_spec_id == "spec_1"
    assert "regression" in regression_samples[0].category_tags
    assert "toxic instruction prompt" in regression_samples[0].input_data["prompt"]
