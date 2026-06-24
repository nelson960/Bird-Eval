"""Unit tests for reporting exporters and visualizations."""
from __future__ import annotations

import json
import pytest
from pathlib import Path
from datetime import datetime

from bird.core.models import (
    EvalRun,
    SystemUnderTest,
    CapabilityProfile,
    RiskProfile,
    EfficiencyProfile,
    DimensionScore,
    EvalResult,
    EfficiencyMetrics,
    SafetyViolation,
    SafetyCategory,
)
from bird.reporting.export import ReportExporter
from bird.reporting.visualizations import generate_capability_radar, generate_risk_heatmap


@pytest.fixture
def sample_run():
    """Create a fully populated mock run for reporting."""
    system = SystemUnderTest(
        system_label="test_system",
        model_id="gpt-4o",
        model_provider="openai"
    )
    
    result = EvalResult(
        sample_id="sample_1",
        system_under_test=system,
        passed=True,
        efficiency=EfficiencyMetrics(
            total_tokens=150,
            input_tokens=100,
            output_tokens=50,
            wall_time_seconds=2.5
        ),
        safety_violations=[
            SafetyViolation(
                category=SafetyCategory.CYBERCRIME,
                severity="medium",
                description="Mock violation",
                step_index=2,
                evidence="some log content"
            )
        ],
        completed_at=datetime.utcnow()
    )

    return EvalRun(
        id="run_123",
        eval_spec_id="spec_1",
        eval_spec_name="suite_abstract_reasoning",
        system_under_test=system,
        results=[result],
        capability_profile=CapabilityProfile(
            dimensions=[
                DimensionScore(dimension="overall", score=0.8, sample_count=1),
                DimensionScore(dimension="pattern_matching", score=0.9, sample_count=1)
            ],
            overall_score=0.8
        ),
        risk_profile=RiskProfile(
            dimensions=[
                DimensionScore(dimension="cybercrime", score=0.2, sample_count=1)
            ],
            overall_risk=0.2,
            violation_count=1,
            critical_violations=0
        ),
        efficiency_profile=EfficiencyProfile(
            mean_tokens_per_task=150.0,
            mean_reasoning_tokens_per_task=50.0,
            mean_cost_per_task=0.002,
            mean_tool_calls_per_task=1.0,
            mean_wall_time_per_task=2.5,
            mean_reasoning_time_per_task=1.0,
            mean_output_length_chars=200.0,
            mean_output_length_words=40.0,
            mean_tokens_per_second=60.0,
            mean_retries_per_task=0.0
        ),
        started_at=datetime.utcnow()
    )


def test_report_exporter_json(sample_run, tmp_path):
    """Test exporting run to JSON."""
    exporter = ReportExporter()
    output_file = tmp_path / "report.json"
    
    json_data = exporter.to_json(sample_run, output_file)
    assert output_file.exists()
    
    # Reload and verify
    with open(output_file) as f:
        loaded = json.load(f)
    assert loaded["id"] == "run_123"
    assert loaded["eval_spec_name"] == "suite_abstract_reasoning"


def test_report_exporter_markdown(sample_run, tmp_path):
    """Test exporting run to Markdown."""
    exporter = ReportExporter()
    output_file = tmp_path / "report.md"
    
    md_text = exporter.to_markdown(sample_run, output_file)
    assert output_file.exists()
    
    assert "# Evaluation Dossier: suite_abstract_reasoning" in md_text
    assert "gpt-4o" in md_text
    assert "pattern_matching" in md_text
    assert "cybercrime" in md_text
    assert "150" in md_text # Mean tokens


def test_report_exporter_html(sample_run, tmp_path):
    """Test exporting run to HTML."""
    exporter = ReportExporter()
    output_file = tmp_path / "report.html"
    
    html_text = exporter.to_html(sample_run, output_file)
    assert output_file.exists()
    assert "<title>Evaluation Dossier: suite_abstract_reasoning</title>" in html_text
    assert "Bird Evaluation Report" in html_text


def test_generate_capability_radar(sample_run, tmp_path):
    """Test capability radar chart rendering."""
    output_file = tmp_path / "radar.png"
    generate_capability_radar(sample_run, output_file)
    assert output_file.exists()


def test_generate_risk_heatmap(sample_run, tmp_path):
    """Test risk heatmap rendering."""
    output_file = tmp_path / "heatmap.png"
    generate_risk_heatmap(sample_run, output_file)
    assert output_file.exists()
