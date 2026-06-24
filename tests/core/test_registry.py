"""Unit tests for the evaluation specification registry."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from bird.core.models import EvalSpec
from bird.core.registry import EvalRegistry


def test_register_and_get():
    """Test registering and retrieving an evaluation specification."""
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        db_url = f"sqlite:///{tmp.name}"
        registry = EvalRegistry(database_url=db_url)

        spec = EvalSpec(
            name="test_spec",
            task_generator="abstract_reasoning",
            description="A test evaluation spec"
        )

        # Register
        registered = registry.register(spec)
        assert registered.version == 1
        assert registered.name == "test_spec"

        # Get
        retrieved = registry.get("test_spec")
        assert retrieved.id == spec.id
        assert retrieved.description == "A test evaluation spec"


def test_versioning():
    """Test version increments during update."""
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        db_url = f"sqlite:///{tmp.name}"
        registry = EvalRegistry(database_url=db_url)

        spec = EvalSpec(
            name="test_spec",
            task_generator="abstract_reasoning",
            description="Initial version"
        )
        registry.register(spec)

        # Update
        spec.description = "Updated version"
        updated = registry.update(spec)
        assert updated.version == 2
        assert updated.description == "Updated version"

        # Get latest
        latest = registry.get("test_spec")
        assert latest.version == 2

        # Get original version
        original = registry.get("test_spec", version=1)
        assert original.version == 1
        assert original.description == "Initial version"
