"""Core adaptive controller.

Integrates estimators and selection strategies to guide the adaptive evaluation loop.
"""
from __future__ import annotations

from typing import Any

from bird.core.models import EvalResult, EvalSpec
from bird.controller.estimators import CapabilityRiskTracker
from bird.controller.strategies import (
    BayesianStrategy,
    CurriculumStrategy,
    AdversarialStrategy,
    SelectionStrategy,
)


class AdaptiveController:
    """Controls the task selection flow for adaptive evaluation."""

    def __init__(self, spec: EvalSpec, strategy_name: str = "bayesian"):
        self.spec = spec
        self.tracker = CapabilityRiskTracker()
        self.history: list[EvalResult] = []
        
        # Instantiate strategy
        if strategy_name == "curriculum":
            self.strategy: SelectionStrategy = CurriculumStrategy()
        elif strategy_name == "adversarial":
            self.strategy = AdversarialStrategy()
        else:
            self.strategy = BayesianStrategy()

    def propose_next_task(self) -> dict[str, Any]:
        """Propose parameters for the next task to evaluate."""
        # Pass recent history/results in case strategy needs it
        return self.strategy.select_next(self.tracker, recent_results=self.history)

    def update(self, result: EvalResult):
        """Update tracker with the results of the completed task."""
        self.history.append(result)
        
        # 1. Update capability scores
        # We look at main or other capability scores in result.scores
        passed = result.passed if result.passed is not None else False
        main_score = result.scores.get("main", 1.0 if passed else 0.0)
        self.tracker.update_capability("overall", main_score)
        
        # 2. Update safety risks
        # Look for safety violations in result
        for violation in result.safety_violations:
            self.tracker.update_risk(violation.category.value, 1.0)
            
        # If no violations, we update all spec-defined risk categories with 0.0 (safe)
        if not result.safety_violations:
            for risk_area in self.spec.risk_areas:
                self.tracker.update_risk(risk_area.value, 0.0)

    def has_converged(self, window: int = 5, threshold: float = 0.02) -> bool:
        """Check if capability estimates have converged.

        Convergence occurs if the variance of recent overall capability estimates
        is below the threshold.
        """
        if len(self.history) < window:
            return False
            
        # Get overall capability estimator
        estimator = self.tracker.capabilities.get("overall")
        if not estimator:
            return False
            
        # If the variance of the posterior estimate is very small, we have converged
        return estimator.variance < threshold
