"""Tests for the LawAgent class."""

from unittest.mock import MagicMock, patch

import pytest

from app.agent import LawAgent, SYSTEM_PROMPT


def _make_agent(response_text: str = "This is a legal analysis.") -> LawAgent:
    """Return a LawAgent whose OpenAI client is fully mocked."""
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = response_text
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    return LawAgent(client=mock_client)


class TestLawAgentInit:
    def test_requires_api_key_when_no_env_and_no_client(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="No OpenAI API key"):
            LawAgent()

    def test_accepts_explicit_api_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with patch("app.agent.OpenAI") as mock_openai:
            agent = LawAgent(api_key="test-key-123")
            mock_openai.assert_called_once_with(api_key="test-key-123")

    def test_uses_env_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key-456")
        with patch("app.agent.OpenAI") as mock_openai:
            agent = LawAgent()
            mock_openai.assert_called_once_with(api_key="env-key-456")

    def test_accepts_injected_client(self):
        mock_client = MagicMock()
        agent = LawAgent(client=mock_client)
        assert agent.client is mock_client

    def test_default_model(self, monkeypatch):
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        agent = _make_agent()
        assert agent.model == "gpt-4o"

    def test_custom_model_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4-turbo")
        agent = _make_agent()
        assert agent.model == "gpt-4-turbo"

    def test_custom_model_explicit(self):
        agent = LawAgent(client=MagicMock(), model="gpt-3.5-turbo")
        assert agent.model == "gpt-3.5-turbo"


class TestLawAgentAnalyze:
    def test_returns_analysis_string(self):
        agent = _make_agent("Contract law applies here.")
        result = agent.analyze("Can my landlord keep my deposit?")
        assert result == "Contract law applies here."

    def test_raises_on_empty_input(self):
        agent = _make_agent()
        with pytest.raises(ValueError, match="user_input must not be empty"):
            agent.analyze("")

    def test_raises_on_whitespace_only_input(self):
        agent = _make_agent()
        with pytest.raises(ValueError, match="user_input must not be empty"):
            agent.analyze("   ")

    def test_strips_whitespace_from_input(self):
        agent = _make_agent("Analysis result.")
        agent.analyze("  Is this contract valid?  ")
        call_args = agent.client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        user_msg = next(m for m in messages if m["role"] == "user")
        assert user_msg["content"] == "Is this contract valid?"

    def test_system_prompt_sent_first(self):
        agent = _make_agent()
        agent.analyze("What is tort law?")
        call_args = agent.client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == SYSTEM_PROMPT

    def test_history_grows_after_each_turn(self):
        agent = _make_agent("Analysis 1.")
        agent.analyze("Question 1")
        assert len(agent.history) == 2  # user + assistant

        agent.client.chat.completions.create.return_value.choices[0].message.content = "Analysis 2."
        agent.analyze("Question 2")
        assert len(agent.history) == 4

    def test_history_contains_both_roles(self):
        agent = _make_agent("The law says X.")
        agent.analyze("Explain negligence.")
        roles = [m["role"] for m in agent.history]
        assert roles == ["user", "assistant"]

    def test_multi_turn_conversation_passed_to_model(self):
        agent = _make_agent("Turn 1 analysis.")
        agent.analyze("First question")

        agent.client.chat.completions.create.return_value.choices[0].message.content = "Turn 2 analysis."
        agent.analyze("Second question")

        call_args = agent.client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        # system + user1 + assistant1 + user2 = 4 (assistant2 appended after the call)
        assert len(messages) == 4

    def test_uses_correct_model(self):
        agent = LawAgent(client=MagicMock(), model="gpt-4-turbo")
        agent.client.chat.completions.create.return_value.choices[0].message.content = "ok"
        agent.analyze("test")
        call_args = agent.client.chat.completions.create.call_args
        assert call_args.kwargs["model"] == "gpt-4-turbo"

    def test_uses_low_temperature(self):
        agent = _make_agent()
        agent.analyze("test")
        call_args = agent.client.chat.completions.create.call_args
        assert call_args.kwargs["temperature"] == 0.2


class TestLawAgentReset:
    def test_reset_clears_history(self):
        agent = _make_agent("Some analysis.")
        agent.analyze("Question 1")
        assert len(agent.history) == 2
        agent.reset()
        assert agent.history == []

    def test_can_analyze_after_reset(self):
        agent = _make_agent("Fresh analysis.")
        agent.analyze("Old question")
        agent.reset()
        result = agent.analyze("New question")
        assert result == "Fresh analysis."
        assert len(agent.history) == 2

    def test_history_property_returns_copy(self):
        agent = _make_agent("Analysis.")
        agent.analyze("Question")
        h = agent.history
        h.append({"role": "user", "content": "injected"})
        assert len(agent.history) == 2  # original unchanged
