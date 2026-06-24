"""Unit tests for the configuration system."""
from __future__ import annotations

import os
from pathlib import Path
import pytest
import yaml

from bird.core.config import (
    load_config,
    get_config,
    StorageConfig,
    ModelConfig,
    SandboxConfig,
    ControllerConfig,
    ScoringConfig,
    ReportingConfig,
    BirdConfig,
)


def test_config_defaults():
    """Test default values of configuration sections."""
    storage = StorageConfig()
    assert storage.backend == "sqlite"
    assert storage.database_path == "~/.bird/bird.db"
    assert storage.logs_path == "~/.bird/logs"
    assert isinstance(storage.resolved_database_path, Path)
    assert isinstance(storage.resolved_logs_path, Path)

    models = ModelConfig()
    assert models.default_provider == "openai"
    assert models.openai_api_key is None

    sandbox = SandboxConfig()
    assert sandbox.backend == "docker"
    assert sandbox.default_image == "python:3.12-slim"
    assert sandbox.timeout_seconds == 300
    assert sandbox.memory_limit == "512m"


def test_load_config_from_file(tmp_path):
    """Test loading configuration from a YAML file."""
    config_data = {
        "storage": {
            "backend": "mock_backend",
            "database_path": "/tmp/mock.db",
            "logs_path": "/tmp/logs",
        },
        "models": {
            "default_provider": "ollama",
            "openai_api_key": "test_key",
        },
        "sandbox": {
            "backend": "local",
            "timeout_seconds": 60,
        }
    }
    
    yaml_file = tmp_path / "bird.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(config_data, f)

    config = load_config(yaml_file)
    assert config.storage.backend == "mock_backend"
    assert config.storage.database_path == "/tmp/mock.db"
    assert config.models.default_provider == "ollama"
    assert config.models.openai_api_key == "test_key"
    assert config.sandbox.backend == "local"
    assert config.sandbox.timeout_seconds == 60


def test_config_env_overrides(monkeypatch):
    """Test that environment variables override defaults and file config."""
    monkeypatch.setenv("BIRD_STORAGE_BACKEND", "env_backend")
    monkeypatch.setenv("BIRD_MODEL_DEFAULT_PROVIDER", "env_provider")
    monkeypatch.setenv("BIRD_SANDBOX_TIMEOUT_SECONDS", "120")

    # Load default (no file) but with env variables set
    config = load_config(config_path="/nonexistent/path/bird.yaml")
    
    assert config.storage.backend == "env_backend"
    assert config.models.default_provider == "env_provider"
    assert config.sandbox.timeout_seconds == 120


def test_get_config_singleton():
    """Test that get_config returns a cached BirdConfig singleton."""
    c1 = get_config()
    c2 = get_config()
    assert c1 is c2
    assert isinstance(c1, BirdConfig)
