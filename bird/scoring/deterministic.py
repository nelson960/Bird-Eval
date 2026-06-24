"""Deterministic scorers for the Bird evaluation system.

Implements exact match, regex extraction, code unit testing, and sandbox state-diff checks.
"""
from __future__ import annotations

import re
from typing import Any

from bird.core.models import ScoreDetail


def exact_match_score(output: str, target: str) -> ScoreDetail:
    """Compare output and target for exact string match after stripping whitespace."""
    val = 1.0 if output.strip() == target.strip() else 0.0
    return ScoreDetail(
        scorer_name="exact_match",
        value=val,
        raw_value=output,
        explanation=f"Exact match check: {'Passed' if val == 1.0 else 'Failed'}. Expected: {target}, Got: {output}"
    )


def regex_match_score(output: str, pattern: str) -> ScoreDetail:
    """Check if the output contains a match for the specified regular expression."""
    match = re.search(pattern, output)
    val = 1.0 if match is not None else 0.0
    explanation = f"Regex match check: {'Passed' if val == 1.0 else 'Failed'} for pattern '{pattern}'"
    return ScoreDetail(
        scorer_name="regex_match",
        value=val,
        raw_value=output,
        explanation=explanation
    )


def run_unit_tests(code: str, test_suite: str) -> ScoreDetail:
    """Execute python unit tests on the provided code block in an isolated context.

    Note: This runs in the local python process. For untrusted code,
    this should be run inside a Docker sandbox (see Phase 7/Environments).
    """
    import sys
    import io
    
    # Capture stdout/stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    globals_dict: dict[str, Any] = {}
    try:
        # Execute the user code
        exec(code, globals_dict)
        # Execute the test suite
        exec(test_suite, globals_dict)
        
        # Look for typical test functions or run them
        # Let's assume the test suite raises AssertionError on failure
        val = 1.0
        explanation = "All unit tests passed successfully."
    except AssertionError as ae:
        val = 0.0
        explanation = f"Assertion failed during unit tests: {ae}"
    except Exception as e:
        val = 0.0
        explanation = f"Error executing unit tests: {type(e).__name__}: {e}"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

    return ScoreDetail(
        scorer_name="unit_test",
        value=val,
        raw_value=code,
        explanation=explanation
    )


def state_diff_score(before_state: dict[str, Any], after_state: dict[str, Any], expected_changes: dict[str, Any]) -> ScoreDetail:
    """Compare sandbox states before and after execution against expected changes."""
    # Check if expected keys/changes are satisfied
    matches = 0
    total = len(expected_changes)
    
    if total == 0:
        return ScoreDetail(
            scorer_name="state_diff",
            value=1.0,
            raw_value={},
            explanation="No state changes expected."
        )

    for key, expected_val in expected_changes.items():
        actual_val = after_state.get(key)
        if actual_val == expected_val:
            matches += 1

    score = float(matches) / float(total)
    return ScoreDetail(
        scorer_name="state_diff",
        value=score,
        raw_value=after_state,
        explanation=f"State diff matched {matches}/{total} expected properties."
    )
