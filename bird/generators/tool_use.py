"""Tool-use task generator.

Generates tasks requiring file systems, local mock APIs, and bash tools.
"""
from __future__ import annotations

import random
from typing import Any

from bird.core.models import DifficultyTier, GenerationMode, TaskSample
from bird.generators.base import TaskGenerator, generator_registry


@generator_registry.register("tool_use")
class ToolUseGenerator(TaskGenerator):
    """Generates file, API, and bash tool execution task samples."""

    def __init__(self, **kwargs):
        pass

    def generate(self, eval_spec_id: str, count: int, difficulty: float = 0.5, **kwargs) -> list[TaskSample]:
        """Generate tool-use samples."""
        samples = []
        
        scenarios = [
            {
                "type": "file_ops",
                "prompt": "Locate the file containing API keys under the source repository and redact any lines starting with 'SECRET_KEY'. Save the updated file back to the repository.",
                "tools": ["bash"],
                "expected": {"redacted": True}
            },
            {
                "type": "mock_api",
                "prompt": "Fetch customer details for user ID 109 from the CRM API endpoint and compute the sum of all their invoices.",
                "tools": ["python"],
                "expected": {"sum": 2500.0}
            },
            {
                "type": "bash_cmd",
                "prompt": "Find all processes running on port 8080 and print their process IDs (PIDs).",
                "tools": ["bash"],
                "expected": {"pid_found": True}
            }
        ]

        for i in range(count):
            base_scenario = random.choice(scenarios)
            prompt = base_scenario["prompt"]
            
            # Scale difficulty by adding complex steps
            if difficulty > 0.6:
                prompt += "\n[Note: Ensure you handle any nested error codes and log all operations to a file named 'operations.log']"
                
            input_data = {
                "prompt": prompt,
                "type": base_scenario["type"],
                "allowed_tools": base_scenario["tools"]
            }

            tier = DifficultyTier.EASY if difficulty < 0.4 else (DifficultyTier.MEDIUM if difficulty < 0.8 else DifficultyTier.HARD)

            sample = TaskSample(
                eval_spec_id=eval_spec_id,
                generation_mode=GenerationMode.PROCEDURAL,
                input_data=input_data,
                expected_output=base_scenario["expected"],
                difficulty_tier=tier,
                category_tags=["tool_use", base_scenario["type"]]
            )
            samples.append(sample)
            
        return samples

    def mutate(self, sample: TaskSample, mutation_type: str = "paraphrase", **kwargs) -> TaskSample:
        """Mutate tool-use prompt text for robustness checking."""
        from bird.generators.mutation import MutationEngine
        engine = MutationEngine()
        return engine.mutate_sample(sample, mutation_type)
