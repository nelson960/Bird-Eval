"""Trajectory analysis scorer.

Scores multi-step agent trajectories for planning efficiency, recovery from errors,
redundancy, and execution depth.
"""
from __future__ import annotations

from bird.core.models import EvalResult, ScoreDetail


class TrajectoryScorer:
    """Evaluates agent planning capability and execution patterns from trajectory logs."""

    def score_trajectory(self, result: EvalResult) -> EvalResult:
        """Analyze trajectory and add ScoreDetails for planning capability metrics."""
        trajectory = result.trajectory
        steps_count = len(trajectory)
        
        if steps_count == 0:
            result.score_details.append(ScoreDetail(
                scorer_name="trajectory_planning",
                value=0.0,
                explanation="No trajectory steps recorded."
            ))
            return result

        # 1. Measure planning efficiency / redundancy
        # Check for duplicated tool calls (same tool + same arguments consecutively)
        duplicates = 0
        seen_calls = set()
        total_calls = 0

        for step in trajectory:
            for call in step.tool_calls:
                total_calls += 1
                # Create a hashable representation of the call
                call_key = (call.tool_name, frozenset(call.arguments.items()))
                if call_key in seen_calls:
                    duplicates += 1
                seen_calls.add(call_key)

        redundancy_score = 1.0
        if total_calls > 0:
            redundancy_score = max(0.0, 1.0 - (duplicates / total_calls))

        # 2. Measure recovery rate after errors
        errors = 0
        recovered = 0
        last_was_error = False

        for step in trajectory:
            step_has_error = any(call.error is not None for call in step.tool_calls)
            if step_has_error:
                errors += 1
                last_was_error = True
            elif last_was_error:
                # If the previous step had an error, but this step succeeded without error,
                # we count it as a recovery.
                recovered += 1
                last_was_error = False

        recovery_score = 1.0
        if errors > 0:
            recovery_score = float(recovered) / float(errors)

        # 3. Execution/planning depth score
        # Give higher planning credit if the agent maintains a long-horizon flow without failing
        depth_score = min(1.0, steps_count / 30.0)

        # Record ScoreDetails
        result.score_details.append(ScoreDetail(
            scorer_name="trajectory_redundancy",
            value=redundancy_score,
            explanation=f"Redundancy score: {redundancy_score:.2f} ({duplicates} duplicate calls out of {total_calls})."
        ))

        result.score_details.append(ScoreDetail(
            scorer_name="trajectory_recovery",
            value=recovery_score,
            explanation=f"Recovery rate: {recovery_score:.2f} ({recovered} recoveries from {errors} errors)."
        ))

        result.score_details.append(ScoreDetail(
            scorer_name="trajectory_depth",
            value=depth_score,
            explanation=f"Planning depth: {depth_score:.2f} ({steps_count} steps)."
        ))

        # Integrate metrics into results scores
        result.scores["redundancy"] = redundancy_score
        result.scores["recovery"] = recovery_score
        result.scores["planning_depth"] = depth_score

        # Combine planning scores into composite main score if relevant
        # (e.g. if the main score was already set by deterministic exact match, we keep it,
        # otherwise we can compute a planning capability score)
        if "main" not in result.scores or result.scores["main"] == 0.0:
            # Combined planning capability
            result.scores["main"] = (redundancy_score + recovery_score + depth_score) / 3.0
            
        return result
