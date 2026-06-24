"""Unit tests for the sandbox environment manager."""
from __future__ import annotations

import pytest
import subprocess
from unittest.mock import patch, MagicMock

from bird.environments.sandbox import SandboxManager


def test_sandbox_init():
    """Test sandbox manager initialization with defaults."""
    manager = SandboxManager()
    assert manager.default_image == "python:3.12-slim"
    assert manager.timeout == 300


def test_start_and_stop_sandbox():
    """Test start and stop lifecycle mocks."""
    manager = SandboxManager()
    container_id = manager.start_sandbox()
    assert "bird-sandbox-" in container_id
    
    # Ensure stop sandbox doesn't raise error
    manager.stop_sandbox(container_id)


def test_execute_command_success():
    """Test subprocess execution success fallback."""
    manager = SandboxManager()
    # Execute a simple echo command
    code, stdout, stderr = manager.execute_command("dummy_id", ["echo", "hello"])
    assert code == 0
    assert stdout.strip() == "hello"
    assert stderr == ""


def test_execute_command_timeout():
    """Test execute_command timeout handling."""
    manager = SandboxManager()
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["sleep"], timeout=1)):
        code, stdout, stderr = manager.execute_command("dummy_id", ["sleep", "10"], timeout=1)
        assert code == -1
        assert stdout == ""
        assert "timed out" in stderr


def test_execute_command_error():
    """Test execute_command general exception handling."""
    manager = SandboxManager()
    with patch("subprocess.run", side_effect=ValueError("Test subprocess error")):
        code, stdout, stderr = manager.execute_command("dummy_id", ["echo"])
        assert code == -1
        assert stdout == ""
        assert "Test subprocess error" in stderr
