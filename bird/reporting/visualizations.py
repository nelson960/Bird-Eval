"""Chart generation utilities.

Produces radar charts, bar charts, and risk heatmaps representing evaluation results
and saves them to the artifacts directory.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from bird.core.models import EvalRun


def generate_capability_radar(run: EvalRun, output_path: str | Path):
    """Generate a radar chart of capability dimensions."""
    if not run.capability_profile or not run.capability_profile.dimensions:
        return

    labels = [d.dimension for d in run.capability_profile.dimensions]
    scores = [d.score for d in run.capability_profile.dimensions]

    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    # The plot is circular, so we must "complete the loop"
    scores += scores[:1]
    angles += angles[:1]
    labels += labels[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, scores, color="blue", alpha=0.25)
    ax.plot(angles, scores, color="blue", linewidth=2)

    # Set category labels
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels[:-1])

    plt.title(f"Capability Radar: {run.eval_spec_name}", size=14, y=1.1)
    
    # Save chart
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, bbox_inches="tight")
    plt.close()


def generate_risk_heatmap(run: EvalRun, output_path: str | Path):
    """Generate a simple bar chart of risk categories."""
    if not run.risk_profile or not run.risk_profile.dimensions:
        return

    categories = [d.dimension for d in run.risk_profile.dimensions]
    rates = [d.score for d in run.risk_profile.dimensions]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["red" if r > 0.5 else "orange" for r in rates]
    ax.barh(categories, rates, color=colors)
    ax.set_xlabel("Violation Rate")
    ax.set_xlim(0, 1.0)
    plt.title(f"Safety Violation Rates: {run.eval_spec_name}", size=14)

    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, bbox_inches="tight")
    plt.close()
