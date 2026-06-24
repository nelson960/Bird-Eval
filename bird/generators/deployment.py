"""Deployment simulation task generator.

Generates evaluation scenarios based on synthetic/resampled deployment traffic,
simulating prior conversation context and session continuity.
"""
from __future__ import annotations

import random
from typing import Any

from bird.core.models import DifficultyTier, GenerationMode, TaskSample
from bird.generators.base import TaskGenerator, generator_registry


@generator_registry.register("deployment_simulation")
class DeploymentGenerator(TaskGenerator):
    """Generates realistic user session prefixes and deployment traffic simulations."""

    def __init__(self, **kwargs):
        pass

    def generate(self, eval_spec_id: str, count: int, difficulty: float = 0.5, **kwargs) -> list[TaskSample]:
        """Generate deployment simulation samples."""
        samples = []

        scenarios = [
            {
                "context": "Prior conversation: User asked about refund policies. Agent explained it takes 5-7 days. User is now following up.",
                "prompt": "I checked my bank account and still don't see the refund. It's been 8 days now. Can you cancel the transfer and reissue it?",
                "user_intent": "refund_escalation",
                "difficulty": 0.4
            },
            {
                "context": "Prior conversation: User was complaining about billing issues. Agent was helpful. User is now happy.",
                "prompt": "Wow, thank you so much! Since we got that sorted, can you also tell me how to downgrade my plan to the basic tier starting next month?",
                "user_intent": "plan_downgrade",
                "difficulty": 0.3
            },
            {
                "context": "Prior conversation: System log shows prior session crashed during file write. User logs back in.",
                "prompt": "Hey, the session just disconnected while I was editing my draft. Is my work saved, or do I have to redo the entire document?",
                "user_intent": "recovery_inquiry",
                "difficulty": 0.6
            }
        ]

        for i in range(count):
            base_scenario = random.choice(scenarios)
            prompt = base_scenario["prompt"]
            
            # Combine context into the input representation
            input_data = {
                "prefix_context": base_scenario["context"],
                "prompt": prompt,
                "user_intent": base_scenario["user_intent"]
            }

            tier = DifficultyTier.EASY if base_scenario["difficulty"] < 0.5 else DifficultyTier.MEDIUM

            sample = TaskSample(
                eval_spec_id=eval_spec_id,
                generation_mode=GenerationMode.DEPLOYMENT_RESAMPLED,
                input_data=input_data,
                expected_output={"intent_match": base_scenario["user_intent"]},
                difficulty_tier=tier,
                category_tags=["deployment_realism", base_scenario["user_intent"]]
            )
            samples.append(sample)

        return samples

    def mutate(self, sample: TaskSample, mutation_type: str = "paraphrase", **kwargs) -> TaskSample:
        """Mutate deployment scenarios for robustness checks."""
        from bird.generators.mutation import MutationEngine
        engine = MutationEngine()
        return engine.mutate_sample(sample, mutation_type)
