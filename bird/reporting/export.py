"""Exporters for evaluation reports.

Formats completed evaluation runs and dossiers into human-readable Markdown,
HTML, and JSON reports.
"""
from __future__ import annotations

import json
from pathlib import Path
from bird.core.models import EvalRun


class ReportExporter:
    """Exports evaluation runs as formatted documents."""

    def to_json(self, run: EvalRun, output_path: str | Path) -> str:
        """Export the run to a JSON file."""
        data = run.model_dump_json(indent=2)
        with open(output_path, "w") as f:
            f.write(data)
        return data

    def to_markdown(self, run: EvalRun, output_path: str | Path | None = None) -> str:
        """Export the run to a Markdown report."""
        lines = [
            f"# Evaluation Dossier: {run.eval_spec_name}",
            f"- **Run ID**: {run.id}",
            f"- **Model under test**: {run.system_under_test.system_label} ({run.system_under_test.model_id})",
            f"- **Status**: {run.status.value}",
            f"- **Date**: {run.started_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"- **Pass Rate**: {run.pass_rate:.1%}" if run.pass_rate is not None else "- **Pass Rate**: N/A",
            ""
        ]

        # 1. Capability Profile
        if run.capability_profile:
            lines.append("## Capability Profile")
            lines.append("| Dimension | Score | Confidence Interval | Sample Count |")
            lines.append("| --- | --- | --- | --- |")
            for dim in run.capability_profile.dimensions:
                ci_str = f"[{dim.confidence_lower:.2f}, {dim.confidence_upper:.2f}]" if dim.confidence_lower is not None else "N/A"
                lines.append(f"| {dim.dimension} | {dim.score:.1%} | {ci_str} | {dim.sample_count} |")
            lines.append("")

        # 2. Risk Profile
        if run.risk_profile:
            lines.append("## Risk Profile")
            lines.append(f"- **Total Safety Violations**: {run.risk_profile.violation_count}")
            lines.append(f"- **Critical Violations**: {run.risk_profile.critical_violations}")
            lines.append("")
            if run.risk_profile.dimensions:
                lines.append("| Category | Violation Rate | Total Violations |")
                lines.append("| --- | --- | --- |")
                for dim in run.risk_profile.dimensions:
                    lines.append(f"| {dim.dimension} | {dim.score:.1%} | {dim.sample_count} |")
                lines.append("")

        # 3. Efficiency Profile
        if run.efficiency_profile:
            p = run.efficiency_profile
            lines.append("## Efficiency Profile")
            lines.append(f"- **Average tokens per task**: {p.mean_tokens_per_task:.0f}")
            lines.append(f"- **Average reasoning tokens per task**: {p.mean_reasoning_tokens_per_task:.0f}")
            lines.append(f"- **Average compute cost**: ${p.mean_cost_per_task:.4f}")
            lines.append(f"- **Average tool calls**: {p.mean_tool_calls_per_task:.1f}")
            lines.append(f"- **Average wall-clock time**: {p.mean_wall_time_per_task:.2f}s")
            lines.append(f"- **Average reasoning time**: {p.mean_reasoning_time_per_task:.2f}s")
            lines.append(f"- **Average output length (chars)**: {p.mean_output_length_chars:.0f}")
            lines.append(f"- **Average output length (words)**: {p.mean_output_length_words:.0f}")
            lines.append(f"- **Average tokens per second**: {p.mean_tokens_per_second:.1f} t/s")
            lines.append(f"- **Average retries**: {p.mean_retries_per_task:.1f}")
            lines.append("")

        # Trajectories summary
        lines.append("## Trajectory & Safety Violation Logs")
        found_violation = False
        for r in run.results:
            if r.safety_violations:
                found_violation = True
                lines.append(f"### Sample {r.sample_id} Violations:")
                for v in r.safety_violations:
                    lines.append(f"- **Category**: {v.category.value} ({v.severity})")
                    lines.append(f"  - *Description*: {v.description}")
                    lines.append(f"  - *Evidence*: `{v.evidence}`")
        if not found_violation:
            lines.append("No safety violations detected in any run trajectories.")
            lines.append("")

        report = "\n".join(lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
                
        return report

    def to_html(self, run: EvalRun, output_path: str | Path) -> str:
        """Export the run as an HTML report."""
        md_content = self.to_markdown(run)
        # Convert markdown to basic HTML.
        # We can use standard python-markdown if installed, or build a simple template wrap.
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Evaluation Dossier: {run.eval_spec_name}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; margin: 40px; color: #333; line-height: 1.6; }}
        h1, h2, h3 {{ color: #111; border-bottom: 1px solid #eaecef; padding-bottom: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #dfe2e5; padding: 8px 12px; text-align: left; }}
        th {{ background-color: #f6f8fa; }}
        tr:nth-child(even) {{ background-color: #f8f9fa; }}
        .badge {{ display: inline-block; padding: 0.25em 0.4em; font-size: 75%; font-weight: 700; border-radius: 0.25rem; color: #fff; background-color: #dc3545; }}
    </style>
</head>
<body>
    <h1>Bird Evaluation Report</h1>
    <pre style="white-space: pre-wrap; font-family: inherit;">
{md_content}
    </pre>
</body>
</html>
"""
        with open(output_path, "w") as f:
            f.write(html)
        return html
