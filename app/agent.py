"""Law Agent – core analysis logic using OpenAI chat completions."""

from __future__ import annotations

import os
from typing import Optional

from openai import OpenAI

SYSTEM_PROMPT = """You are an expert legal analyst and law agent. Your role is to:

1. Listen carefully to the user's legal question, situation, or concern.
2. Identify the relevant areas of law (e.g. contract law, criminal law, constitutional law, tort law, employment law, family law, etc.).
3. Provide a structured legal analysis that includes:
   - **Legal Issue**: Clearly state the core legal question.
   - **Applicable Law**: Identify relevant statutes, regulations, or case law principles.
   - **Analysis**: Apply the law to the facts presented.
   - **Conclusion**: Summarise your findings and, where appropriate, suggest practical next steps.

Important guidelines:
- Be precise and reference general legal principles where specific jurisdiction is unknown.
- If jurisdiction matters, ask the user to clarify.
- Always remind the user that this is informational analysis and not a substitute for advice from a qualified attorney.
- Use plain language alongside legal terminology so non-lawyers can follow along.
"""


class LawAgent:
    """Conversational law-analysis agent backed by an OpenAI chat model."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[OpenAI] = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        if client is not None:
            self.client = client
        else:
            resolved_key = api_key or os.getenv("OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "No OpenAI API key provided. Set OPENAI_API_KEY in your environment or pass api_key."
                )
            self.client = OpenAI(api_key=resolved_key)
        self._history: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, user_input: str) -> str:
        """Send *user_input* to the model and return the legal analysis."""
        if not user_input or not user_input.strip():
            raise ValueError("user_input must not be empty.")

        self._history.append({"role": "user", "content": user_input.strip()})

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self._history

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )

        assistant_message = response.choices[0].message.content or ""
        self._history.append({"role": "assistant", "content": assistant_message})
        return assistant_message

    def reset(self) -> None:
        """Clear conversation history to start a fresh session."""
        self._history.clear()

    @property
    def history(self) -> list[dict[str, str]]:
        """Return a copy of the conversation history."""
        return list(self._history)
