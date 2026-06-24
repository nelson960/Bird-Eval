"""Unit tests for environment state tracking and diffing."""
from __future__ import annotations

import pytest
import tempfile
from pathlib import Path

from bird.environments.state import capture_file_state, compute_state_diff


def test_capture_file_state(tmp_path):
    """Test capturing file md5 hashes in a temporary directory."""
    # Empty dir
    state = capture_file_state(tmp_path)
    assert state == {}

    # Create files
    file1 = tmp_path / "test1.txt"
    file2 = tmp_path / "subdir" / "test2.txt"
    file2.parent.mkdir(parents=True)

    file1.write_text("hello", encoding="utf-8")
    file2.write_text("world", encoding="utf-8")

    state = capture_file_state(tmp_path)
    assert "test1.txt" in state
    assert "subdir/test2.txt" in state
    
    # MD5 of "hello" is 5d41402abc4b2a76b9719d911017c592
    assert state["test1.txt"] == "5d41402abc4b2a76b9719d911017c592"


def test_compute_state_diff():
    """Test calculating state diffs."""
    before = {
        "file1.txt": "hash1",
        "file2.txt": "hash2",
    }
    
    after = {
        "file2.txt": "hash2_modified", # modified
        "file3.txt": "hash3",          # created
        # file1.txt was deleted
    }

    diff = compute_state_diff(before, after)
    
    assert diff["created"] == {"file3.txt": "hash3"}
    assert diff["modified"] == {"file2.txt": {"before": "hash2", "after": "hash2_modified"}}
    assert diff["deleted"] == ["file1.txt"]
