"""Efficiency scorer and aggregator.

Computes efficiency metrics for task runs: token count, tool calls, costs, and time.
"""
from __future__ import annotations

from bird.core.models import EfficiencyMetrics, EvalResult, TrajectoryStep


class EfficiencyScorer:
    """Computes efficiency metrics from an execution result."""

    def __init__(self, cost_per_input_token: float = 0.000005, cost_per_output_token: float = 0.000015):
        self.cost_per_input_token = cost_per_input_token
        self.cost_per_output_token = cost_per_output_token

    def calculate_efficiency(self, trajectory: list[TrajectoryStep], input_tokens: int = 0, output_tokens: int = 0, duration_seconds: float = 0.0) -> EfficiencyMetrics:
        """Calculate efficiency metrics from trajectory and metadata.

        Args:
            trajectory: Full message/action history.
            input_tokens: Total input tokens consumed.
            output_tokens: Total output tokens produced.
            duration_seconds: Wall-clock time of the run.
        """
        tool_calls_count = 0
        failed_actions_count = 0
        retries_count = 0
        
        # Calculate output length and look for reasoning/thought blocks
        total_chars = 0
        total_words = 0
        reasoning_chars = 0
        
        for step in trajectory:
            # Count tool calls
            for tool_call in step.tool_calls:
                tool_calls_count += 1
                if tool_call.error:
                    failed_actions_count += 1
                    retries_count += 1

            # Analyze assistant output text
            if step.role == "assistant" and step.content:
                content = step.content
                total_chars += len(content)
                total_words += len(content.split())
                
                # Check for thought/reasoning tags: <thought>...</thought> or similar
                # (Standard pattern for models with reasoning outputs)
                if "<thought>" in content and "</thought>" in content:
                    parts = content.split("<thought>")
                    for part in parts[1:]:
                        if "</thought>" in part:
                            thought_text = part.split("</thought>")[0]
                            reasoning_chars += len(thought_text)

        # Estimate reasoning tokens if not explicitly provided (approx 4 chars per token)
        reasoning_tokens = max(0, int(reasoning_chars / 4))
        # If output_tokens is provided and less than reasoning_tokens, cap it
        if output_tokens > 0 and reasoning_tokens > output_tokens:
            reasoning_tokens = int(output_tokens * 0.5)

        # Estimate reasoning time (e.g., if thought blocks exist, allocate a proportional amount of time)
        reasoning_time = 0.0
        if duration_seconds > 0 and total_chars > 0:
            reasoning_time = duration_seconds * (reasoning_chars / total_chars)

        total_tokens = input_tokens + output_tokens
        
        # Calculate rates
        tokens_per_sec = 0.0
        latency_per_token = 0.0
        if duration_seconds > 0:
            tokens_per_sec = total_tokens / duration_seconds
            latency_per_token = (duration_seconds * 1000) / total_tokens if total_tokens > 0 else 0.0

        cost = (input_tokens * self.cost_per_input_token) + (output_tokens * self.cost_per_output_token)

        return EfficiencyMetrics(
            total_tokens=total_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            tool_calls=tool_calls_count,
            wall_time_seconds=duration_seconds,
            reasoning_time_seconds=reasoning_time,
            output_length_chars=total_chars,
            output_length_words=total_words,
            tokens_per_second=tokens_per_sec,
            latency_per_token_ms=latency_per_token,
            estimated_cost_usd=cost,
            retries=retries_count,
            failed_actions=failed_actions_count,
            actions_per_success=float(tool_calls_count) if tool_calls_count > 0 else None
        )
