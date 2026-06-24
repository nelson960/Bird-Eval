"""Unit tests for the FastAPI web server."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from bird.web.app import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


def test_dashboard_endpoint(client):
    """Test that the index/dashboard endpoint renders successfully."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Bird" in response.text


def test_api_specs(client):
    """Test retrieving the specs list API."""
    response = client.get("/api/specs")
    assert response.status_code == 200
    specs = response.json()
    assert isinstance(specs, list)
    # Check that standard suites are returned
    suite_names = [s["name"] for s in specs]
    assert "suite_abstract_reasoning" in suite_names
    assert "suite_scenarios" in suite_names


def test_api_runs(client):
    """Test retrieving the runs list API."""
    response = client.get("/api/runs")
    assert response.status_code == 200
    runs = response.json()
    assert isinstance(runs, list)


def test_api_models(client):
    """Test retrieving models list API for different providers."""
    response = client.get("/api/models/openai")
    assert response.status_code == 200
    assert "gpt-4o" in response.json()

    response = client.get("/api/models/ollama")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
