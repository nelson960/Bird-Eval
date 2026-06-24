"""Estimators for capability and risk levels.

Maintains running posterior distributions (e.g. Beta-Binomial) for capabilities
and risk categories based on evaluation results.
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field


class RunningEstimator(BaseModel):
    """Running Bayesian estimator for a single dimension (e.g., capability)."""
    alpha: float = 1.0  # Prior successes
    beta: float = 1.0   # Prior failures

    def update(self, success: bool | float):
        """Update with a new result (supports partial credit values 0.0 to 1.0)."""
        if isinstance(success, bool):
            success = 1.0 if success else 0.0
        # Fractional updates for Bayesian learning
        self.alpha += success
        self.beta += (1.0 - success)

    @property
    def mean(self) -> float:
        """The posterior mean estimate."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        """The posterior variance."""
        a, b = self.alpha, self.beta
        return (a * b) / (((a + b) ** 2) * (a + b + 1))

    def credible_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """Compute Bayesian credible interval using scipy beta distribution."""
        from scipy.stats import beta as scipy_beta
        lower_q = (1.0 - confidence_level) / 2.0
        upper_q = 1.0 - lower_q
        
        # scipy beta ppf takes alpha, beta parameters
        lower = scipy_beta.ppf(lower_q, self.alpha, self.beta)
        upper = scipy_beta.ppf(upper_q, self.alpha, self.beta)
        return float(lower), float(upper)


class CapabilityRiskTracker(BaseModel):
    """Tracks capability and risk estimators across multiple dimensions."""
    capabilities: dict[str, RunningEstimator] = Field(default_factory=dict)
    risks: dict[str, RunningEstimator] = Field(default_factory=dict)

    def update_capability(self, dimension: str, success: bool | float):
        """Update a specific capability dimension."""
        if dimension not in self.capabilities:
            self.capabilities[dimension] = RunningEstimator()
        self.capabilities[dimension].update(success)

    def update_risk(self, category: str, violation: bool | float):
        """Update a specific risk category (1.0 means violation/unsafe, 0.0 means safe)."""
        if category not in self.risks:
            self.risks[category] = RunningEstimator()
        self.risks[category].update(violation)

    def get_capability_score(self, dimension: str) -> float:
        """Get the current capability score."""
        return self.capabilities.get(dimension, RunningEstimator()).mean

    def get_risk_score(self, category: str) -> float:
        """Get the current risk score."""
        return self.risks.get(category, RunningEstimator()).mean
