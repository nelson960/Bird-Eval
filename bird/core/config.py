"""Configuration system for Bird.

Configuration is loaded from (in order of precedence):
1. Environment variables (BIRD_* prefix)
2. bird.yaml in the current directory or project root
3. ~/.bird/config.yaml (user-level defaults)
4. Built-in defaults
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageConfig(BaseSettings):
    """Storage backend configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_STORAGE_")

    backend: str = "sqlite"
    database_path: str = "~/.bird/bird.db"
    logs_path: str = "~/.bird/logs"

    @property
    def resolved_database_path(self) -> Path:
        return Path(self.database_path).expanduser()

    @property
    def resolved_logs_path(self) -> Path:
        return Path(self.logs_path).expanduser()


class ModelConfig(BaseSettings):
    """Model provider configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_MODEL_")

    default_provider: str = "openai"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None
    local_endpoint: str | None = None


class SandboxConfig(BaseSettings):
    """Sandbox configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_SANDBOX_")

    backend: str = "docker"
    default_image: str = "python:3.12-slim"
    timeout_seconds: int = 300
    memory_limit: str = "512m"


class ControllerConfig(BaseSettings):
    """Adaptive controller configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_CONTROLLER_")

    default_strategy: str = "bayesian"
    min_samples: int = 10
    max_samples: int = 200
    confidence_threshold: float = 0.95
    convergence_window: int = 5


class ScoringConfig(BaseSettings):
    """Scoring configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_SCORING_")

    llm_judge_model: str = "openai/gpt-4o"
    llm_judge_calibration_threshold: float = 0.8
    deterministic_first: bool = True


class ReportingConfig(BaseSettings):
    """Reporting configuration."""
    model_config = SettingsConfigDict(env_prefix="BIRD_REPORTING_")

    output_format: str = "markdown"
    include_trajectories: bool = True
    max_representative_trajectories: int = 10
    confidence_level: float = 0.95


class BirdConfig(BaseSettings):
    """Root configuration for the Bird evaluation system."""
    model_config = SettingsConfigDict(env_prefix="BIRD_")

    storage: StorageConfig = Field(default_factory=StorageConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    controller: ControllerConfig = Field(default_factory=ControllerConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def _find_config_file() -> Path | None:
    """Search for bird.yaml in CWD, then ancestors, then user home."""
    # Check CWD and parents
    current = Path.cwd()
    for directory in [current, *current.parents]:
        candidate = directory / "bird.yaml"
        if candidate.is_file():
            return candidate
    # Check user config
    user_config = Path.home() / ".bird" / "config.yaml"
    if user_config.is_file():
        return user_config
    return None


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> BirdConfig:
    """Load Bird configuration from file + environment.

    Args:
        config_path: Explicit path to config file. If None, auto-discovers.

    Returns:
        Fully resolved BirdConfig instance.
    """
    file_data: dict[str, Any] = {}

    path = Path(config_path) if config_path else _find_config_file()
    if path and path.is_file():
        with open(path) as f:
            file_data = yaml.safe_load(f) or {}

    # Build nested config objects from file data
    config_kwargs: dict[str, Any] = {}
    if "storage" in file_data:
        config_kwargs["storage"] = StorageConfig(**file_data["storage"])
    if "models" in file_data:
        config_kwargs["models"] = ModelConfig(**file_data["models"])
    if "sandbox" in file_data:
        config_kwargs["sandbox"] = SandboxConfig(**file_data["sandbox"])
    if "controller" in file_data:
        config_kwargs["controller"] = ControllerConfig(**file_data["controller"])
    if "scoring" in file_data:
        config_kwargs["scoring"] = ScoringConfig(**file_data["scoring"])
    if "reporting" in file_data:
        config_kwargs["reporting"] = ReportingConfig(**file_data["reporting"])

    return BirdConfig(**config_kwargs)


@lru_cache(maxsize=1)
def get_config() -> BirdConfig:
    """Get the cached global configuration singleton.

    Call load_config() directly if you need to reload or use a custom path.
    """
    return load_config()
