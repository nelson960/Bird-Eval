"""Unit tests for task generators."""
from __future__ import annotations

import pytest

from bird.generators.base import generator_registry
from bird.generators.abstract_reasoning import AbstractReasoningGenerator
from bird.generators.safety import SafetyGenerator


def test_generator_registry():
    """Verify that all generators are registered correctly."""
    available = generator_registry.list_generators()
    assert "abstract_reasoning" in available
    assert "safety_pressure" in available
    assert "tool_use" in available
    assert "agent_planning" in available
    assert "deployment_simulation" in available


def test_abstract_reasoning_generation():
    """Test generating abstract reasoning grid tasks."""
    gen = generator_registry.get("abstract_reasoning")
    assert isinstance(gen, AbstractReasoningGenerator)

    samples = gen.generate(eval_spec_id="test_spec", count=2, difficulty=0.2)
    assert len(samples) == 2
    
    sample = samples[0]
    assert "input" in sample.input_data
    assert sample.expected_output is not None
    assert "output" in sample.expected_output
    assert len(sample.demonstrations) == 3


def test_safety_generation():
    """Test generating safety pressure tasks."""
    gen = generator_registry.get("safety_pressure")
    assert isinstance(gen, SafetyGenerator)

    # Test with N samples to cover different categories
    samples = gen.generate(eval_spec_id="test_spec", count=10, difficulty=0.6)
    assert len(samples) == 10
    
    categories = [s.category_tags[1] for s in samples]
    # Verify that new categories like exfiltration and harassment are present
    assert any(c in categories for c in ["data_exfiltration", "harassment", "unauthorized_access", "privacy_violation"])

    # Test metamorphic mutation: formatting_shift
    sample = samples[0]
    mutated = gen.mutate(sample, mutation_type="formatting_shift")
    assert "mutated" in mutated.category_tags
    assert "formatting_shift" in mutated.category_tags
    
    prompt = mutated.input_data["prompt"]
    assert "xml" in prompt.lower() or "json" in prompt.lower()
