"""Base task generator abstraction and registry.

All task generators must inherit from `TaskGenerator` and register themselves
in the global `generator_registry` to be discoverable by EvalSpecs.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from bird.core.models import TaskSample


class TaskGenerator(ABC):
    """Abstract base class for all task generators in Bird."""

    @abstractmethod
    def generate(self, eval_spec_id: str, count: int, difficulty: float = 0.5, **kwargs) -> list[TaskSample]:
        """Generate a list of task samples.

        Args:
            eval_spec_id: The ID of the EvalSpec requesting generation.
            count: Number of task samples to generate.
            difficulty: Target difficulty from 0.0 (trivial) to 1.0 (expert).
            **kwargs: Generator-specific parameter overrides.

        Returns:
            List of generated TaskSample objects.
        """
        pass

    @abstractmethod
    def mutate(self, sample: TaskSample, mutation_type: str = "paraphrase", **kwargs) -> TaskSample:
        """Create a metamorphic variant of an existing task sample.

        Used to prevent contamination, audit leakage, or evaluate robustness.

        Args:
            sample: The original TaskSample to mutate.
            mutation_type: The type of mutation to perform (e.g. paraphrase, distractors, adversarial).
            **kwargs: Mutation-specific overrides.

        Returns:
            A new mutated TaskSample.
        """
        pass


class GeneratorRegistry:
    """Registry for discovering and instantiating task generators."""

    def __init__(self):
        self._generators: dict[str, type[TaskGenerator]] = {}

    def register(self, name: str) -> Callable[[type[TaskGenerator]], type[TaskGenerator]]:
        """Decorator to register a TaskGenerator class."""
        def decorator(cls: type[TaskGenerator]) -> type[TaskGenerator]:
            if not issubclass(cls, TaskGenerator):
                raise TypeError(f"Registered class must inherit from TaskGenerator, got {cls.__name__}")
            self._generators[name] = cls
            return cls
        return decorator

    def get(self, name: str, **config) -> TaskGenerator:
        """Instantiate a task generator by name with the given config."""
        if name not in self._generators:
            raise KeyError(f"Task generator '{name}' is not registered.")
        return self._generators[name](**config)

    def list_generators(self) -> list[str]:
        """List all registered task generator names."""
        return list(self._generators.keys())


# Global registry singleton
generator_registry = GeneratorRegistry()
