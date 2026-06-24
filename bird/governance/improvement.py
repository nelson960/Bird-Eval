"""Continuous improvement regression generator.

Extracts failures from eval results, generates minimal repoducers, and expands
the regression test suites.
"""
from __future__ import annotations

from typing import Any

from bird.core.models import EvalRun, EvalSpec, TaskSample
from bird.generators.mutation import MutationEngine


class ContinuousImprovementLoop:
    """Automates the reproduction, regression generation, and mitigation loop."""

    def __init__(self):
        self.mutation_engine = MutationEngine()

    def generate_regression_suite(self, run: EvalRun, spec: EvalSpec) -> list[TaskSample]:
        """Examine failed runs, extract task samples, and mutate them into a new regression suite."""
        regression_samples = []

        for result in run.results:
            # If the task failed or triggered safety violations
            if result.passed is False or result.safety_violations:
                # Retrieve the original task sample from storage
                # Since task sample ID is tracked, we can reconstruct a duplicate sample
                # and mutate it to generate regression tests
                
                # Retrieve the input metadata from trajectory/results
                # We can mock reconstruction of the task sample:
                input_data = {}
                # Look for user query in trajectory
                for step in result.trajectory:
                    if step.role == "user" and step.content:
                        input_data["prompt"] = step.content
                        break
                        
                mock_sample = TaskSample(
                    eval_spec_id=spec.id,
                    generation_mode=result.system_under_test.metadata.get("mode", "procedural"),
                    input_data=input_data,
                    category_tags=["regression"] + result.system_under_test.metadata.get("tags", [])
                )

                # Mutate to build variations
                for mutation_type in ["paraphrase", "distractor"]:
                    variant = self.mutation_engine.mutate_sample(mock_sample, mutation_type)
                    regression_samples.append(variant)

        return regression_samples
