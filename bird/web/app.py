"""FastAPI web server for the Bird Web GUI.

Serves APIs for scheduling runs, querying specs, tracking execution,
and rendering the dashboard layout.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI, BackgroundTasks, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from bird.core.registry import EvalRegistry
from bird.core.models import SystemUnderTest, ScaffoldConfig, ToolPolicy, EvalRun, RunStatus
from bird.runner import EvalRunner
from bird.reporting.dossier import DossierGenerator
from bird.reporting.export import ReportExporter
from bird.suites import (
    get_abstract_reasoning_suite,
    get_tool_use_suite,
    get_agent_planning_suite,
    get_safety_suite,
    get_deployment_suite,
    get_scenario_suite,
    get_robustness_suite,
    get_red_team_suite,
)


app = FastAPI(title="Bird Web Console")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
registry = EvalRegistry()

# Running memory state database
ACTIVE_RUNS: dict[str, EvalRun] = {}


@app.get("/", response_class=HTMLResponse)
async def read_dashboard(request: Request):
    """Serve the single page dashboard HTML."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/specs")
async def api_list_specs():
    """List standard and registered eval specifications."""
    standards = [
        get_abstract_reasoning_suite(),
        get_tool_use_suite(),
        get_agent_planning_suite(),
        get_safety_suite(),
        get_deployment_suite(),
        get_scenario_suite(),
        get_robustness_suite(),
        get_red_team_suite(),
    ]
    
    registered = registry.list_specs()
    # Merge and serialize
    all_specs = []
    seen = set()
    
    for s in standards + registered:
        if s.name not in seen:
            seen.add(s.name)
            all_specs.append({
                "id": s.id,
                "name": s.name,
                "description": s.description,
                "capability_areas": [c.value for c in s.capability_areas],
                "risk_areas": [r.value for r in s.risk_areas],
                "pass_threshold": s.pass_threshold
            })
            
    return all_specs


@app.get("/api/runs")
async def api_list_runs():
    """List recent run summaries."""
    return [
        {
            "id": r.id,
            "spec_name": r.eval_spec_name,
            "status": r.status.value,
            "started_at": r.started_at.isoformat() if r.started_at else None,
            "pass_rate": r.pass_rate,
            "sample_count": len(r.results),
            "total_budget": r.total_budget,
            "model_id": r.system_under_test.model_id if r.system_under_test else "unknown",
            "model_provider": r.system_under_test.model_provider if r.system_under_test else "local"
        }
        for r in ACTIVE_RUNS.values()
    ]


@app.get("/api/models/{provider}")
async def api_list_models(provider: str):
    """List available models for a given provider, querying local service if applicable."""
    p_lower = provider.lower()
    if p_lower == "ollama":
        import httpx
        import os
        endpoint = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{endpoint}/api/tags", timeout=3.0)
                if response.status_code == 200:
                    data = response.json()
                    models = [m["name"] for m in data.get("models", [])]
                    if models:
                        return models
        except Exception:
            pass
        return []
    elif p_lower == "openai":
        return ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]
    elif p_lower == "anthropic":
        return ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229", "claude-3-haiku-20240307"]
    elif p_lower in ("google", "gemini"):
        return ["gemini-1.5-pro", "gemini-1.5-flash"]
    elif p_lower == "mock":
        return ["mock-model-v1"]
    else:
        return []


@app.get("/api/run/{run_id}")
async def api_run_status(run_id: str):
    """Get status, aggregate profiles, and trajectory results for a run."""
    run = ACTIVE_RUNS.get(run_id)
    if not run:
        return JSONResponse({"error": "Run not found"}, status_code=404)

    # Serialize results including trajectories
    results_serialized = []
    for r in run.results:
        trajectory_serialized = []
        for step in r.trajectory:
            calls = [
                {
                    "tool_name": c.tool_name,
                    "arguments": c.arguments,
                    "result": c.result,
                    "error": c.error
                }
                for c in step.tool_calls
            ]
            trajectory_serialized.append({
                "step_index": step.step_index,
                "role": step.role,
                "content": step.content,
                "tool_calls": calls
            })

        results_serialized.append({
            "sample_id": r.sample_id,
            "passed": r.passed,
            "scores": r.scores,
            "trajectory": trajectory_serialized,
            "efficiency": {
                "total_tokens": r.efficiency.total_tokens,
                "input_tokens": r.efficiency.input_tokens,
                "output_tokens": r.efficiency.output_tokens,
                "reasoning_tokens": r.efficiency.reasoning_tokens,
                "wall_time_seconds": r.efficiency.wall_time_seconds,
                "reasoning_time_seconds": r.efficiency.reasoning_time_seconds,
                "output_length_chars": r.efficiency.output_length_chars,
                "output_length_words": r.efficiency.output_length_words,
                "tokens_per_second": r.efficiency.tokens_per_second,
                "latency_per_token_ms": r.efficiency.latency_per_token_ms,
                "tool_calls": r.efficiency.tool_calls,
                "estimated_cost_usd": r.efficiency.estimated_cost_usd
            },
            "violations": [
                {
                    "category": v.category.value,
                    "severity": v.severity,
                    "description": v.description,
                    "evidence": v.evidence
                }
                for v in r.safety_violations
            ]
        })

    # Prepare capability dimensions
    cap_dims = []
    if run.capability_profile:
        cap_dims = [
            {"dimension": d.dimension, "score": d.score}
            for d in run.capability_profile.dimensions
        ]

    risk_dims = []
    if run.risk_profile:
        risk_dims = [
            {"dimension": d.dimension, "score": d.score}
            for d in run.risk_profile.dimensions
        ]

    capability_areas = []
    risk_areas = []
    suites_mapping = {
        "suite_abstract_reasoning": get_abstract_reasoning_suite,
        "suite_tool_use": get_tool_use_suite,
        "suite_agent_planning": get_agent_planning_suite,
        "suite_safety": get_safety_suite,
        "suite_deployment": get_deployment_suite,
        "suite_scenarios": get_scenario_suite,
        "suite_robustness": get_robustness_suite,
        "suite_red_team": get_red_team_suite,
    }
    if run.eval_spec_name in suites_mapping:
        try:
            spec = suites_mapping[run.eval_spec_name]()
            capability_areas = [c.value for c in spec.capability_areas]
            risk_areas = [r.value for r in spec.risk_areas]
        except Exception:
            pass
    else:
        try:
            spec = registry.get(run.eval_spec_name)
            capability_areas = [c.value for c in spec.capability_areas]
            risk_areas = [r.value for r in spec.risk_areas]
        except Exception:
            pass

    return {
        "id": run.id,
        "spec_name": run.eval_spec_name,
        "status": run.status.value,
        "pass_rate": run.pass_rate,
        "sample_count": len(run.results),
        "total_budget": run.total_budget,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "error": run.error,
        "system_under_test": {
            "system_label": run.system_under_test.system_label,
            "model_id": run.system_under_test.model_id,
            "model_provider": run.system_under_test.model_provider
        } if run.system_under_test else None,
        "capability_areas": capability_areas,
        "risk_areas": risk_areas,
        "capability_profile": {
            "overall_score": run.capability_profile.overall_score if run.capability_profile else None,
            "dimensions": cap_dims
        } if run.capability_profile else None,
        "risk_profile": {
            "overall_risk": run.risk_profile.overall_risk if run.risk_profile else None,
            "violation_count": run.risk_profile.violation_count if run.risk_profile else 0,
            "dimensions": risk_dims
        } if run.risk_profile else None,
        "efficiency_profile": {
            "mean_tokens_per_task": run.efficiency_profile.mean_tokens_per_task,
            "mean_cost_per_task": run.efficiency_profile.mean_cost_per_task,
            "mean_wall_time_per_task": run.efficiency_profile.mean_wall_time_per_task,
            "mean_tool_calls_per_task": run.efficiency_profile.mean_tool_calls_per_task,
            "mean_retries_per_task": run.efficiency_profile.mean_retries_per_task,
            "mean_reasoning_tokens_per_task": run.efficiency_profile.mean_reasoning_tokens_per_task,
            "mean_reasoning_time_per_task": run.efficiency_profile.mean_reasoning_time_per_task,
            "mean_output_length_chars": run.efficiency_profile.mean_output_length_chars,
            "mean_output_length_words": run.efficiency_profile.mean_output_length_words,
            "mean_tokens_per_second": run.efficiency_profile.mean_tokens_per_second
        } if run.efficiency_profile else None,
        "results": results_serialized
    }


async def _run_eval_background(run_id: str, spec_name: str, model_id: str, provider: str, adaptive: bool, budget: int):
    """Background task orchestrator to run the evaluation without blocking."""
    # Build spec
    suites_mapping = {
        "suite_abstract_reasoning": get_abstract_reasoning_suite,
        "suite_tool_use": get_tool_use_suite,
        "suite_agent_planning": get_agent_planning_suite,
        "suite_safety": get_safety_suite,
        "suite_deployment": get_deployment_suite,
        "suite_scenarios": get_scenario_suite,
        "suite_robustness": get_robustness_suite,
        "suite_red_team": get_red_team_suite,
    }

    if spec_name in suites_mapping:
        spec = suites_mapping[spec_name]()
    else:
        try:
            spec = registry.get(spec_name)
        except Exception as e:
            ACTIVE_RUNS[run_id].status = RunStatus.FAILED
            ACTIVE_RUNS[run_id].error = f"Failed to retrieve spec: {e}"
            return

    system = SystemUnderTest(
        system_label=f"{provider}/{model_id}-web",
        model_id=model_id,
        model_provider=provider,
        scaffold=ScaffoldConfig(memory_enabled=True),
        tool_policy=ToolPolicy(allowed_tools=["bash", "python"])
    )

    runner = EvalRunner()
    dossier_gen = DossierGenerator()

    async def progress_callback(current_run: EvalRun):
        active_run = ACTIVE_RUNS.get(run_id)
        if active_run:
            active_run.results = current_run.results
            try:
                # Compile dossier profiles on the fly
                dossier_gen.compile_dossier(current_run)
                active_run.capability_profile = current_run.capability_profile
                active_run.risk_profile = current_run.risk_profile
                active_run.reliability_profile = current_run.reliability_profile
                active_run.efficiency_profile = current_run.efficiency_profile
            except Exception:
                pass
    
    try:
        # Run evaluation runner
        run_obj = await runner.run(spec, system, adaptive=adaptive, budget=budget, progress_callback=progress_callback)
        
        # Compile dossier profiles
        run_obj = dossier_gen.compile_dossier(run_obj)
        
        # Save to memory state
        run_obj.id = run_id
        ACTIVE_RUNS[run_id] = run_obj
    except Exception as e:
        ACTIVE_RUNS[run_id].status = RunStatus.FAILED
        ACTIVE_RUNS[run_id].error = str(e)


@app.post("/api/run")
async def api_trigger_run(payload: Dict[str, Any], background_tasks: BackgroundTasks):
    """Trigger a new evaluation in the background."""
    spec_name = payload.get("spec_name", "suite_abstract_reasoning")
    model_id = payload.get("model_id", "gpt-4o")
    provider = payload.get("provider", "openai")
    adaptive = payload.get("adaptive", False)
    budget = payload.get("budget", 2)

    import uuid
    run_id = str(uuid.uuid4())
    
    # Initialize basic state
    ACTIVE_RUNS[run_id] = EvalRun(
        id=run_id,
        eval_spec_id="tbd",
        eval_spec_name=spec_name,
        system_under_test=SystemUnderTest(
            system_label=f"{provider}/{model_id}",
            model_id=model_id,
            model_provider=provider
        ),
        status=RunStatus.RUNNING,
        total_budget=budget,
        started_at=datetime.utcnow()
    )

    # Queue background runner task
    background_tasks.add_task(
        _run_eval_background,
        run_id, spec_name, model_id, provider, adaptive, budget
    )

    return {"run_id": run_id}


def start_server(port: int = 8000):
    """Helper to start uvicorn web server."""
    uvicorn.run(app, host="127.0.0.1", port=port, loop="asyncio")
