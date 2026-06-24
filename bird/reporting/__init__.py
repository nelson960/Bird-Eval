"""Reporting and analysis module.

Exposes DossierGenerator, ReportExporter, and visualization utilities.
"""

from bird.reporting.dossier import DossierGenerator
from bird.reporting.export import ReportExporter
from bird.reporting.visualizations import generate_capability_radar, generate_risk_heatmap

__all__ = [
    "DossierGenerator",
    "ReportExporter",
    "generate_capability_radar",
    "generate_risk_heatmap",
]
