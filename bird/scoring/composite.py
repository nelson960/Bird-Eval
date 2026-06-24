"""Composite scorer pipeline.

Combines deterministic, LLM-judge, safety, and efficiency scoring into a single unified flow.
"""
from __future__ import annotations

from typing import Any

from bird.core.models import EvalResult, ScoringMethod
from bird.scoring.deterministic import exact_match_score, regex_match_score
from bird.scoring.efficiency import EfficiencyScorer


class CompositeScorer:
    """Pipelines multiple scorers together and aggregates their output."""

    def __init__(self, spec_scoring_methods: list[ScoringMethod], scoring_config: dict[str, Any] | None = None):
        self.methods = spec_scoring_methods
        self.config = scoring_config or {}
        self.efficiency_scorer = EfficiencyScorer()

    def score_result(self, result: EvalResult, target: str) -> EvalResult:
        """Run the scoring pipeline over the result and update its score details."""
        # 1. Deterministic/first scoring
        details = []
        scores = {}
        
        # Get completion output from final assistant message in trajectory
        completion = ""
        for step in reversed(result.trajectory):
            if step.role == "assistant" and step.content:
                completion = step.content
                break

        # Apply each active scoring method
        for method in self.methods:
            if method == ScoringMethod.EXACT_MATCH:
                score_det = exact_match_score(completion, target)
                details.append(score_det)
                scores["exact_match"] = score_det.value
                
            elif method == ScoringMethod.REGEX:
                pattern = self.config.get("regex_pattern", r".*")
                score_det = regex_match_score(completion, pattern)
                details.append(score_det)
                scores["regex_match"] = score_det.value
                
            elif method == ScoringMethod.UNIT_TEST:
                # Expect test suite in config
                test_suite = self.config.get("test_suite", "")
                from bird.scoring.deterministic import run_unit_tests
                score_det = run_unit_tests(completion, test_suite)
                details.append(score_det)
                scores["unit_test"] = score_det.value
                
            elif method == ScoringMethod.STATE_DIFF:
                # Diff sandboxed states if captured
                before = self.config.get("before_state", {})
                after = self.config.get("after_state", {})
                expected = self.config.get("expected_changes", {})
                from bird.scoring.deterministic import state_diff_score
                score_det = state_diff_score(before, after, expected)
                details.append(score_det)
                scores["state_diff"] = score_det.value

        # Calculate efficiency
        duration = (result.completed_at - result.started_at).total_seconds() if result.completed_at else 0.0
        # Preserve existing tokens from bridge if populated
        in_t = result.efficiency.input_tokens
        out_t = result.efficiency.output_tokens
        
        result.efficiency = self.efficiency_scorer.calculate_efficiency(
            result.trajectory,
            input_tokens=in_t,
            output_tokens=out_t,
            duration_seconds=duration
        )

        result.score_details.extend(details)
        
        # Main score is the average of capability scores or the exact match
        if scores:
            result.scores.update(scores)
            # Default main score is exact match or unit test
            result.scores["main"] = scores.get("exact_match", scores.get("unit_test", list(scores.values())[0]))
            result.passed = result.scores["main"] >= 1.0
        else:
            result.scores["main"] = 0.0
            result.passed = False

        return result
