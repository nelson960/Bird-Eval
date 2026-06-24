"""Unit tests for the Typer command line interface."""
from __future__ import annotations

import pytest
from pathlib import Path
from typer.testing import CliRunner

from bird.cli import app


runner = CliRunner()


def test_cli_list():
    """Test listing specs via command line."""
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "Registered Evaluation Specifications" in result.output


def test_cli_run_invalid_suite():
    """Test running a nonexistent suite name exits with error."""
    result = runner.invoke(app, ["run", "invalid_suite_name"])
    assert result.exit_code == 1
    assert "Suite 'invalid_suite_name' not found in registry" in result.output


def test_cli_run_mock_success():
    """Test running a suite using a mock model completes successfully."""
    # We run suite_abstract_reasoning on the mock provider so it doesn't try to call real APIs
    result = runner.invoke(app, [
        "run", 
        "suite_abstract_reasoning", 
        "--model", "mock-model-v1", 
        "--provider", "mock",
        "--budget", "1"
    ])
    
    assert result.exit_code == 0
    assert "Evaluation completed successfully!" in result.output
    
    # Check that a report was created in the current dir
    report_file = Path("./bird_report_suite_abstract_reasoning.md")
    assert report_file.exists()
    
    # Clean up the report file
    try:
        report_file.unlink()
    except OSError:
        pass
