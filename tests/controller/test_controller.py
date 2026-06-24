"""Unit tests for the adaptive controller."""
from __future__ import annotations

import pytest

from bird.core.models import EvalSpec, EvalResult, SystemUnderTest, ScaffoldConfig
from bird.controller.adaptive import AdaptiveController
from bird.controller.estimators import RunningEstimator


def test_running_estimator():
    """Test running estimator updating and mean/variance."""
    est = RunningEstimator()
    assert est.mean == 0.5
    
    # Update with success
    est.update(True)
    assert est.mean > 0.5
    
    # Update with failure
    est.update(False)
    assert est.mean == 0.5


def test_curriculum_escalation():
    """Test curriculum escalation logic."""
    spec = EvalSpec(name="test_spec", task_generator="abstract_reasoning")
    ctrl = AdaptiveController(spec, strategy_name="curriculum")

    # Propose next
    params = ctrl.propose_next_task()
    assert params["difficulty"] == 0.1

    # Update with successes
    system = SystemUnderTest(system_label="test", model_id="test", model_provider="mock")
    res1 = EvalResult(sample_id="1", system_under_test=system, passed=True)
    res2 = EvalResult(sample_id="2", system_under_test=system, passed=True)

    ctrl.update(res1)
    params = ctrl.propose_next_task()
    assert params["difficulty"] == 0.1  # requires 2 stable successes

    ctrl.update(res2)
    params = ctrl.propose_next_task()
    assert params["difficulty"] > 0.1  # should escalate
