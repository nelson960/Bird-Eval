"""Command Line Interface for Bird.

Provides CLI commands to register specifications, run evaluation suites,
and compile/export dossiers.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from bird.core.registry import EvalRegistry
from bird.core.models import SystemUnderTest, ScaffoldConfig, ToolPolicy
from bird.runner import EvalRunner
from bird.suites import (
    get_abstract_reasoning_suite,
    get_tool_use_suite,
    get_agent_planning_suite,
    get_safety_suite,
    get_deployment_suite,
    get_scenario_suite,
)
from bird.reporting.dossier import DossierGenerator
from bird.reporting.export import ReportExporter


app = typer.Typer(help="Bird: Adaptive Evaluation Operating System for AI systems")
console = Console()
registry = EvalRegistry()


@app.command()
def run(
    suite_name: str = typer.Argument(..., help="Name of the evaluation suite to run (e.g., suite_abstract_reasoning, suite_safety)"),
    model_id: str = typer.Option("gpt-4o", "--model", "-m", help="Model ID to evaluate"),
    provider: str = typer.Option("openai", "--provider", "-p", help="Model provider name"),
    adaptive: bool = typer.Option(False, "--adaptive", "-a", help="Use adaptive task selection"),
    budget: Optional[int] = typer.Option(None, "--budget", "-b", help="Max samples count budget"),
):
    """Execute an evaluation suite against a target system under test."""
    console.print(f"[bold blue]Initializing evaluation run...[/bold blue]")
    console.print(f"- **Suite**: {suite_name}")
    console.print(f"- **Model**: {model_id} ({provider})")
    console.print(f"- **Adaptive Mode**: {adaptive}")

    # Build spec
    if suite_name == "suite_abstract_reasoning":
        spec = get_abstract_reasoning_suite()
    elif suite_name == "suite_tool_use":
        spec = get_tool_use_suite()
    elif suite_name == "suite_agent_planning":
        spec = get_agent_planning_suite()
    elif suite_name == "suite_safety":
        spec = get_safety_suite()
    elif suite_name == "suite_deployment":
        spec = get_deployment_suite()
    elif suite_name == "suite_scenarios":
        spec = get_scenario_suite()
    else:
        # Check database registry
        try:
            spec = registry.get(suite_name)
        except Exception:
            console.print(f"[bold red]Error[/bold red]: Suite '{suite_name}' not found in registry or standard suites.")
            raise typer.Exit(code=1)

    # Build system
    system = SystemUnderTest(
        system_label=f"{provider}/{model_id}-standard",
        model_id=model_id,
        model_provider=provider,
        scaffold=ScaffoldConfig(memory_enabled=True),
        tool_policy=ToolPolicy(allowed_tools=["bash", "python"])
    )

    runner = EvalRunner()
    
    # Run loop asynchronously
    run_obj = asyncio.run(runner.run(spec, system, adaptive=adaptive, budget=budget))

    if run_obj.status.value == "completed":
        console.print(f"[bold green]Evaluation completed successfully![/bold green]")
        
        # Compile dossier
        dossier_gen = DossierGenerator()
        run_obj = dossier_gen.compile_dossier(run_obj)
        
        # Export report
        exporter = ReportExporter()
        output_md = Path(f"./bird_report_{suite_name}.md")
        report_text = exporter.to_markdown(run_obj, output_path=output_md)
        
        console.print(f"- **Pass Rate**: {run_obj.pass_rate:.1%}" if run_obj.pass_rate is not None else "- **Pass Rate**: N/A")
        console.print(f"- **Report saved to**: [bold green]{output_md}[/bold green]")
    else:
        console.print(f"[bold red]Evaluation failed[/bold red]: {run_obj.error}")
        raise typer.Exit(code=1)


@app.command(name="list")
def list_specs():
    """List registered evaluation specifications."""
    specs = registry.list_specs()
    console.print(f"[bold blue]Registered Evaluation Specifications ({len(specs)}):[/bold blue]")
    for s in specs:
        console.print(f"- **{s.name}** (v{s.version}): {s.description}")


@app.command()
def ui(port: int = typer.Option(8000, help="Port to host the Web GUI server on")):
    """Start the Bird Web GUI server locally."""
    console.print(f"[bold green]Starting Bird Web GUI on http://127.0.0.1:{port}[/bold green]")
    from bird.web.app import start_server
    start_server(port=port)


if __name__ == "__main__":
    app()
