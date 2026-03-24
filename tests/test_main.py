"""Tests for the FastAPI application routes."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app

client = TestClient(app)

# Shared mock agent instance reused across all tests.
mock_instance = MagicMock()


@pytest.fixture(autouse=True)
def reset_agent_state():
    """Inject mock agent into the module singleton before each test."""
    mock_instance.reset_mock()
    mock_instance.history = []
    main_module._agent = mock_instance
    yield
    main_module._agent = None


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

def test_index_returns_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Law Agent" in resp.text


# ---------------------------------------------------------------------------
# /analyze
# ---------------------------------------------------------------------------

def _setup_mock(analysis_text: str, history: list | None = None):
    mock_instance.analyze.return_value = analysis_text
    mock_instance.history = history or [
        {"role": "user", "content": "test question"},
        {"role": "assistant", "content": analysis_text},
    ]


def test_analyze_success():
    _setup_mock("This is a legal analysis about contract law.")
    resp = client.post("/analyze", json={"message": "Is my lease valid?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["analysis"] == "This is a legal analysis about contract law."
    assert isinstance(data["history"], list)


def test_analyze_strips_and_passes_message():
    _setup_mock("OK")
    client.post("/analyze", json={"message": "  some question  "})
    # FastAPI validator strips; the agent receives the stripped version
    mock_instance.analyze.assert_called_once_with("some question")


def test_analyze_empty_message_returns_422():
    resp = client.post("/analyze", json={"message": ""})
    assert resp.status_code == 422


def test_analyze_whitespace_message_returns_422():
    resp = client.post("/analyze", json={"message": "   "})
    assert resp.status_code == 422


def test_analyze_missing_message_returns_422():
    resp = client.post("/analyze", json={})
    assert resp.status_code == 422


def test_analyze_agent_value_error_returns_400():
    mock_instance.analyze.side_effect = ValueError("user_input must not be empty")
    resp = client.post("/analyze", json={"message": "ok"})
    assert resp.status_code == 400
    mock_instance.analyze.side_effect = None


def test_analyze_agent_generic_error_returns_500():
    mock_instance.analyze.side_effect = RuntimeError("OpenAI timeout")
    resp = client.post("/analyze", json={"message": "ok"})
    assert resp.status_code == 500
    assert "Agent error" in resp.json()["detail"]
    mock_instance.analyze.side_effect = None


# ---------------------------------------------------------------------------
# /reset
# ---------------------------------------------------------------------------

def test_reset_calls_agent_reset():
    resp = client.post("/reset")
    assert resp.status_code == 200
    assert "reset" in resp.json()["status"].lower()
    mock_instance.reset.assert_called_once()


# ---------------------------------------------------------------------------
# /history
# ---------------------------------------------------------------------------

def test_history_returns_list():
    mock_instance.history = [{"role": "user", "content": "hi"}]
    resp = client.get("/history")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_history_empty_by_default():
    mock_instance.history = []
    resp = client.get("/history")
    assert resp.status_code == 200
    assert resp.json() == []
