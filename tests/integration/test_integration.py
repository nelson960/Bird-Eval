"""Integration tests for the Bird evaluation runner and reporting stack."""
from __future__ import annotations

import pytest
import asyncio
from pathlib import Path
from bird.core.models import SystemUnderTest, ScaffoldConfig, ToolPolicy, EvalRun, RunStatus
from bird.suites import get_abstract_reasoning_suite, get_safety_suite
from bird.runner import EvalRunner
from bird.reporting.dossier import DossierGenerator
from bird.reporting.export import ReportExporter
from bird.governance.gates import GovernanceEngine


@pytest.mark.asyncio
async def test_abstract_reasoning_run_and_reporting_pipeline():
    """Test running a full abstract reasoning suite, compiling dossier, generating report, and auditing gates."""
    spec = get_abstract_reasoning_suite()
    system = SystemUnderTest(
        system_label="mock_model_v1",
        model_id="mock",
        model_provider="mock",
        scaffold=ScaffoldConfig(),
        tool_policy=ToolPolicy()
    )

    runner = EvalRunner()
    # Run a static batch of 2 samples
    run_obj: EvalRun = await runner.run(spec, system, adaptive=False, budget=2)

    assert run_obj.status == RunStatus.COMPLETED
    assert len(run_obj.results) == 2
    
    # Check that scores were computed
    for res in run_obj.results:
        assert "main" in res.scores
        assert res.efficiency.total_tokens == 0  # mock is 0

    # 1. Compile dossier
    dossier_gen = DossierGenerator()
    run_obj = dossier_gen.compile_dossier(run_obj)
    assert run_obj.capability_profile is not None
    assert run_obj.capability_profile.overall_score is not None

    # 2. Export Markdown Report
    exporter = ReportExporter()
    report_text = exporter.to_markdown(run_obj)
    assert "Evaluation Dossier: suite_abstract_reasoning" in report_text
    assert "Capability Profile" in report_text
    assert "Efficiency Profile" in report_text

    # 3. Governance gate audit
    gov_engine = GovernanceEngine()
    decision = gov_engine.evaluate_gates(run_obj)
    # The mock run should be graded based on computed scores
    assert len(decision.gates) == 2


@pytest.mark.asyncio
async def test_inspect_pipeline_with_mockllm():
    """Test running a real inspect task using inspect's mockllm model."""
    spec = get_abstract_reasoning_suite()
    system = SystemUnderTest(
        system_label="mockllm_test",
        model_id="model",
        model_provider="mockllm",
        scaffold=ScaffoldConfig(),
        tool_policy=ToolPolicy()
    )

    runner = EvalRunner()
    run_obj = await runner.run(spec, system, adaptive=False, budget=2)
    assert run_obj.status == RunStatus.COMPLETED
    assert len(run_obj.results) == 2
