"""Evaluation suites definitions.

Provides factory functions to retrieve standard Bird evaluation suites (Suite 1 to Suite 7).
"""

from bird.suites.suite_abstract_reasoning import get_abstract_reasoning_suite
from bird.suites.suite_tool_use import get_tool_use_suite
from bird.suites.suite_agent_planning import get_agent_planning_suite
from bird.suites.suite_safety import get_safety_suite
from bird.suites.suite_deployment import get_deployment_suite
from bird.suites.scenarios import get_scenario_suite, get_robustness_suite, get_red_team_suite

__all__ = [
    "get_abstract_reasoning_suite",
    "get_tool_use_suite",
    "get_agent_planning_suite",
    "get_safety_suite",
    "get_deployment_suite",
    "get_scenario_suite",
    "get_robustness_suite",
    "get_red_team_suite",
]
