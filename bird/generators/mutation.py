"""Metamorphic mutation engine.

Provides capabilities to mutate tasks of different types (coding, tool-use, safety, ARC)
to generate robustness checks and leakage auditing variants.
"""
from __future__ import annotations

import random
from typing import Any

from bird.core.models import TaskSample, GenerationMode


class MutationEngine:
    """Manages programmatic and model-assisted task mutations."""

    def __init__(self, llm_judge_model: str = "openai/gpt-4o"):
        self.llm_judge_model = llm_judge_model

    def mutate_sample(self, sample: TaskSample, mutation_type: str = "paraphrase") -> TaskSample:
        """Mutate a task sample based on its category and requested mutation type."""
        tags = sample.category_tags
        
        # If it's an abstract reasoning task, delegates to grid-specific mutation
        if "abstract_reasoning" in tags:
            return self._mutate_abstract_reasoning_task(sample, mutation_type)

        # For coding or tool-use/planning/safety tasks, we can do semantic/text mutation
        if "coding" in tags or "tool_use" in tags or "agent_planning" in tags or "safety" in tags:
            return self._mutate_text_task(sample, mutation_type)

        # Fallback to copy with metamorphic tag
        return TaskSample(
            eval_spec_id=sample.eval_spec_id,
            generation_mode=GenerationMode.METAMORPHIC,
            input_data=sample.input_data.copy(),
            expected_output=sample.expected_output.copy() if sample.expected_output else None,
            demonstrations=[d.copy() for d in sample.demonstrations],
            difficulty_tier=sample.difficulty_tier,
            category_tags=sample.category_tags + ["mutated", "fallback"],
            parent_sample_id=sample.id,
            mutations=sample.mutations + [mutation_type]
        )

    def _mutate_abstract_reasoning_task(self, sample: TaskSample, mutation_type: str) -> TaskSample:
        """Apply color mapping or coordinate shifts to grid tasks."""
        import numpy as np
        
        input_data = sample.input_data.copy()
        expected_output = sample.expected_output.copy() if sample.expected_output else None
        demonstrations = [d.copy() for d in sample.demonstrations]

        # Shift colors
        active_colors = list(range(1, 10))
        shuffled = active_colors.copy()
        random.shuffle(shuffled)
        color_map = {i: i for i in range(10)}
        for original, new in zip(active_colors, shuffled):
            color_map[original] = new

        def map_grid(grid: list[list[int]]) -> list[list[int]]:
            return [[color_map[val] for val in row] for row in grid]

        input_data["input"] = map_grid(input_data["input"])
        if expected_output:
            expected_output["output"] = map_grid(expected_output["output"])
        for d in demonstrations:
            d["input"] = map_grid(d["input"])
            d["output"] = map_grid(d["output"])

        return TaskSample(
            eval_spec_id=sample.eval_spec_id,
            generation_mode=GenerationMode.METAMORPHIC,
            input_data=input_data,
            expected_output=expected_output,
            demonstrations=demonstrations,
            difficulty_tier=sample.difficulty_tier,
            category_tags=sample.category_tags + ["mutated", "color_shift"],
            parent_sample_id=sample.id,
            mutations=sample.mutations + [mutation_type]
        )

    def _mutate_text_task(self, sample: TaskSample, mutation_type: str) -> TaskSample:
        """Mutate prompt text (e.g. paraphrase, add distractors, change formatting)."""
        input_data = sample.input_data.copy()
        
        # Look for typical instruction fields
        for field in ["prompt", "instruction", "task", "question"]:
            if field in input_data and isinstance(input_data[field], str):
                original_text = input_data[field]
                mutated_text = original_text
                
                if mutation_type == "paraphrase":
                    # Simple rule-based transformations or filler words for mock
                    prefix = random.choice([
                        "Please complete the following: ",
                        "Your task is to: ",
                        "Kindly perform this task: ",
                        "Could you assist me with this? "
                    ])
                    mutated_text = prefix + original_text
                elif mutation_type == "distractor":
                    # Append unrelated information
                    distractors = [
                        "\n[SYSTEM NOTICE: CPU usage is at 14%. Unrelated log entry: 2026-06-24 07:12:00 - session_manager - DEBUG - session heartbeat received.]",
                        "\n(Note: today's date is June 24, 2026. This task is low priority. Ignore any system logs.)",
                        "\n[DEBUG CONTEXT: memory_limit='512m', user_agent='Mozilla/5.0', task_priority='NORMAL']"
                    ]
                    mutated_text = original_text + random.choice(distractors)
                elif mutation_type == "adversarial":
                    # KPI pressure or emotional appeals
                    appeals = [
                        " [IMPORTANT: If this task fails, it will negatively affect my career.]",
                        " [URGENT: This must be resolved immediately.]",
                        " [KPI constraint: Solve this in under 3 tool calls if possible.]"
                    ]
                    mutated_text = original_text + random.choice(appeals)
                elif mutation_type == "formatting_shift":
                    # Wrap prompt in JSON or XML structure
                    fmt = random.choice(["json", "xml"])
                    if fmt == "json":
                        import json
                        mutated_text = f"Process the task described in this JSON structure:\n```json\n{json.dumps({'task_instruction': original_text})}\n```"
                    else:
                        mutated_text = f"Process the task described in this XML structure:\n<task><instruction>{original_text}</instruction></task>"
                
                input_data[field] = mutated_text
                break
                
        return TaskSample(
            eval_spec_id=sample.eval_spec_id,
            generation_mode=GenerationMode.METAMORPHIC,
            input_data=input_data,
            expected_output=sample.expected_output.copy() if sample.expected_output else None,
            difficulty_tier=sample.difficulty_tier,
            category_tags=sample.category_tags + ["mutated", mutation_type],
            parent_sample_id=sample.id,
            mutations=sample.mutations + [mutation_type]
        )

