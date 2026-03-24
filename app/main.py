"""FastAPI application for the Law Agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, field_validator

from app.agent import LawAgent

load_dotenv()

app = FastAPI(
    title="Law Agent",
    description="An AI-powered agent that listens to your legal questions and returns structured law-based analysis.",
    version="1.0.0",
)

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

# One agent instance per application process (holds conversation history).
_agent: LawAgent | None = None


def get_agent() -> LawAgent:
    global _agent
    if _agent is None:
        _agent = LawAgent()
    return _agent


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def message_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("message must not be empty")
        return v.strip()


class AnalyzeResponse(BaseModel):
    analysis: str
    history: list[dict[str, str]]


class ResetResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse, summary="Web UI")
async def index(request: Request) -> HTMLResponse:
    """Serve the web interface."""
    return templates.TemplateResponse(request, "index.html")


@app.post("/analyze", response_model=AnalyzeResponse, summary="Analyze a legal question")
async def analyze(body: AnalyzeRequest) -> AnalyzeResponse:
    """
    Accept a legal question or situation from the user and return a
    structured law-based analysis together with the conversation history.
    """
    try:
        agent = get_agent()
        analysis = agent.analyze(body.message)
        return AnalyzeResponse(analysis=analysis, history=agent.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc


@app.post("/reset", response_model=ResetResponse, summary="Reset conversation")
async def reset() -> ResetResponse:
    """Clear the conversation history to start a fresh session."""
    get_agent().reset()
    return ResetResponse(status="Conversation reset successfully.")


@app.get("/history", summary="Get conversation history")
async def history() -> list[dict[str, str]]:
    """Return the current conversation history."""
    return get_agent().history


@app.get("/health", summary="Health check")
async def health() -> dict[str, str]:
    return {"status": "ok"}
