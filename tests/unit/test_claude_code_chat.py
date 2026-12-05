"""claude_code provider: tool-less one-turn calls on the local Claude Code sign-in."""

from unittest.mock import patch

import pytest
from claude_agent_sdk import ClaudeSDKError, ResultMessage
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config import settings
from src.generation import claude_code_chat
from src.generation.claude_code_chat import ClaudeCodeChatModel, split_messages
from src.generation.provider_factory import build_chat_model


def _result(**kw):
    base = dict(
        subtype="success",
        duration_ms=10,
        duration_api_ms=8,
        is_error=False,
        num_turns=1,
        session_id="s",
        result="Answer [Doc 1].",
        usage={"input_tokens": 50, "output_tokens": 7},
    )
    base.update(kw)
    return ResultMessage(**base)


def _fake(messages):
    captured = {}

    async def fake(*, prompt, options):
        captured["prompt"], captured["options"] = prompt, options
        for m in messages:
            yield m

    return fake, captured


def test_split_messages_keeps_a_single_question_as_is():
    system, prompt = split_messages([SystemMessage("Be precise."), HumanMessage("What is CHG-01?")])
    assert (system, prompt) == ("Be precise.", "What is CHG-01?")


def test_split_messages_renders_earlier_turns_as_a_transcript():
    _, prompt = split_messages([HumanMessage("Q1"), AIMessage("A1"), HumanMessage("Q2")])
    assert prompt == "User: Q1\n\nAssistant: A1\n\nUser: Q2"


async def test_call_is_tool_less_isolated_and_reports_usage():
    fake, captured = _fake([_result()])
    model = ClaudeCodeChatModel(model="claude-opus-5-5", effort="low")
    with patch.object(claude_code_chat, "query", fake):
        reply = await model.ainvoke([SystemMessage("sys"), HumanMessage("q")])
    opts = captured["options"]
    assert opts.tools == [] and opts.setting_sources == [] and opts.max_turns == 1
    assert opts.system_prompt == "sys" and opts.model == "claude-opus-5-5"
    assert opts.env["ANTHROPIC_API_KEY"] == ""  # never fall back to an exported key
    assert reply.content == "Answer [Doc 1]."
    assert reply.usage_metadata["output_tokens"] == 7


async def test_error_result_raises():
    fake, _ = _fake([_result(is_error=True, result=None, errors=["Not logged in"])])
    with patch.object(claude_code_chat, "query", fake):
        with pytest.raises(ClaudeSDKError, match="Not logged in"):
            await ClaudeCodeChatModel().ainvoke([HumanMessage("q")])


def test_factory_builds_it_for_the_claude_code_provider(monkeypatch):
    monkeypatch.setattr(settings, "claude_code_effort", "low")
    model = build_chat_model(
        provider="claude_code",
        model="claude-sonnet-5-5",
        base_url=None,
        api_key="",
        temperature=0.0,
    )
    assert isinstance(model, ClaudeCodeChatModel)
    assert (model.model, model.effort) == ("claude-sonnet-5-5", "low")


def test_status_reports_when_chat_runs_on_the_sign_in(monkeypatch):
    from src.agent.runner import agent_status

    monkeypatch.setattr(settings, "frontier_model_provider", "openai_compatible")
    monkeypatch.setattr(settings, "mid_model_provider", "openai_compatible")
    monkeypatch.setattr(settings, "small_model_provider", "openai_compatible")
    assert agent_status()["chatOnClaudeSignin"] is False
    monkeypatch.setattr(settings, "frontier_model_provider", "claude_code")
    assert agent_status()["chatOnClaudeSignin"] is True
