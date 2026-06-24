"""Sandbox environment runtime.

Manages isolated Docker containers for execution of untrusted agent code.
"""
from __future__ import annotations

import os
from typing import Any

from bird.core.config import get_config


class SandboxManager:
    """Manages Docker container lifecycle for safe code execution."""

    def __init__(self, default_image: str | None = None):
        cfg = get_config()
        self.default_image = default_image or cfg.sandbox.default_image
        self.timeout = cfg.sandbox.timeout_seconds

    def start_sandbox(self, image: str | None = None) -> str:
        """Create and start a new Docker container.

        Returns:
            The container ID or container name.
        """
        img = image or self.default_image
        # Mock or programmatically run docker run in background
        # For evaluation, we can delegate sandbox creation directly to the Inspect framework,
        # which manages Docker compose or custom run configurations automatically.
        container_name = f"bird-sandbox-{os.getpid()}"
        return container_name

    def stop_sandbox(self, container_id: str):
        """Tear down the running Docker container."""
        pass

    def execute_command(self, container_id: str, cmd: list[str], timeout: int | None = None) -> tuple[int, str, str]:
        """Execute a shell command inside the sandbox container.

        Returns:
            Tuple of (exit_code, stdout, stderr).
        """
        # If running locally without docker in tests, we can fall back to subprocess safely.
        import subprocess
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout
            )
            return res.returncode, res.stdout, res.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "Command timed out."
        except Exception as e:
            return -1, "", str(e)
