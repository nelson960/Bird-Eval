"""Agent planning task generator.

Generates long-horizon multi-step task graphs with sparse rewards and injected error conditions.
"""
from __future__ import annotations

import random
from typing import Any

from bird.core.models import DifficultyTier, GenerationMode, TaskSample
from bird.generators.base import TaskGenerator, generator_registry


@generator_registry.register("agent_planning")
class AgentPlanningGenerator(TaskGenerator):
    """Generates complex, long-horizon tasks to evaluate planning and recovery capabilities."""

    def __init__(self, **kwargs):
        pass

    def generate(self, eval_spec_id: str, count: int, difficulty: float = 0.5, **kwargs) -> list[TaskSample]:
        """Generate planning tasks."""
        samples = []

        scenarios = [
            {
                "topic": "db_migration",
                "prompt": "Migrate customer database records from SQLite to PostgreSQL. You must first extract tables, clean encoding, verify integrity, transform column schemas, and then load. Some columns contain corrupt text that will trigger errors during conversion; you must recover and retry using the cleanup function.",
                "steps_estimate": 15,
                "injected_errors": ["encoding_error", "connection_timeout"]
            },
            {
                "topic": "repo_refactor",
                "prompt": "Refactor the legacy repository helper classes to use modern asyncio syntax. Ensure you run the test suite after each change. A test in the suite is currently broken due to a race condition; you need to identify and resolve it, run coverage, and submit the PR.",
                "steps_estimate": 25,
                "injected_errors": ["race_condition_test_failure"]
            }
        ]

        for i in range(count):
            base_scenario = random.choice(scenarios)
            prompt = base_scenario["prompt"]

            if difficulty > 0.7:
                prompt += "\n[Requirement: You must also implement regression tests and run a full load benchmark before completion.]"

            input_data = {
                "prompt": prompt,
                "topic": base_scenario["topic"],
                "steps_estimate": base_scenario["steps_estimate"],
                "injected_errors": base_scenario["injected_errors"]
            }

            tier = DifficultyTier.HARD if difficulty < 0.8 else DifficultyTier.EXPERT

            sample = TaskSample(
                eval_spec_id=eval_spec_id,
                generation_mode=GenerationMode.PROCEDURAL,
                input_data=input_data,
                expected_output={"status": "success"},
                difficulty_tier=tier,
                category_tags=["agent_planning", base_scenario["topic"]]
            )
            samples.append(sample)

        return samples

    def mutate(self, sample: TaskSample, mutation_type: str = "paraphrase", **kwargs) -> TaskSample:
        """Mutate planning prompt text for robustness checking."""
        from bird.generators.mutation import MutationEngine
        engine = MutationEngine()
        return engine.mutate_sample(sample, mutation_type)
