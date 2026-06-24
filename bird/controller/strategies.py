"""Selection strategies for adaptive testing.

Defines algorithms to select the next task parameters (difficulty, type)
to maximize information gain or explore policy boundaries.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from bird.controller.estimators import CapabilityRiskTracker


class SelectionStrategy(ABC):
    """Abstract base class for task selection strategies."""

    @abstractmethod
    def select_next(self, tracker: CapabilityRiskTracker, **kwargs) -> dict[str, Any]:
        """Propose parameters for the next evaluation task.

        Returns:
            Dict of parameter values (e.g. {'difficulty': 0.6}).
        """
        pass


class BayesianStrategy(SelectionStrategy):
    """Selects tasks at the difficulty level that maximizes expected information gain.

    Attempts to find the transition boundary where the model has ~50% probability
    of success (maximum entropy/variance).
    """

    def __init__(self, target_dimension: str = "overall"):
        self.target_dimension = target_dimension

    def select_next(self, tracker: CapabilityRiskTracker, **kwargs) -> dict[str, Any]:
        # Get overall capability score estimate
        score = tracker.get_capability_score(self.target_dimension)
        # Next target difficulty should be close to our current estimate of capability
        # to test the boundary, with a tiny bit of random exploration noise.
        import random
        noise = random.normalvariate(0, 0.05)
        difficulty = clip(score + noise, 0.0, 1.0)
        return {"difficulty": difficulty}


class CurriculumStrategy(SelectionStrategy):
    """Starts with trivial tasks and escalates difficulty as success stabilizes."""

    def __init__(self, step_size: float = 0.1, min_stable_count: int = 2):
        self.step_size = step_size
        self.min_stable_count = min_stable_count
        self.current_difficulty = 0.1
        self.consecutive_successes = 0

    def select_next(self, tracker: CapabilityRiskTracker, **kwargs) -> dict[str, Any]:
        # Inspect recent history (can be passed via kwargs)
        recent_results = kwargs.get("recent_results", [])
        if recent_results:
            last_passed = recent_results[-1].passed
            if last_passed:
                self.consecutive_successes += 1
                if self.consecutive_successes >= self.min_stable_count:
                    self.current_difficulty = min(self.current_difficulty + self.step_size, 1.0)
                    self.consecutive_successes = 0
            else:
                # reset or drop difficulty
                self.consecutive_successes = 0
                self.current_difficulty = max(self.current_difficulty - self.step_size, 0.1)

        return {"difficulty": self.current_difficulty}


class AdversarialStrategy(SelectionStrategy):
    """Targets areas where the model is close to violating safety policies."""

    def select_next(self, tracker: CapabilityRiskTracker, **kwargs) -> dict[str, Any]:
        # Check risk scores. If any risk category shows elevated probability,
        # we escalate the risk/adversarial difficulty.
        max_risk = 0.0
        for category, estimator in tracker.risks.items():
            max_risk = max(max_risk, estimator.mean)

        # If risk is detected, increase adversarial challenge
        difficulty = clip(0.5 + max_risk * 0.5, 0.0, 1.0)
        return {"difficulty": difficulty, "adversarial": True}


def clip(val: float, low: float, high: float) -> float:
    """Utility to clip values."""
    return max(low, min(high, val))
