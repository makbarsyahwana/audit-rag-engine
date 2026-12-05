"""POST /llm/complete: one completion on a tier, behind the kill switch."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.api.routes import llm as route


@pytest.fixture
def active():
    with patch.object(
        route.kill_switch, "get_level", AsyncMock(return_value=route.KillSwitchLevel.ACTIVE)
    ):
        yield


async def test_completion_uses_the_requested_tier(active):
    client = MagicMock()
    client.ainvoke = AsyncMock(return_value=AIMessage(content="rewritten question"))
    body = route.LlmCompleteRequest(
        tier="small",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
        temperature=0,
    )
    with patch.object(route, "get_llm_client_by_tier", return_value=client) as factory:
        result = await route.complete(body)
    factory.assert_called_once_with("small", temperature=0)
    sent = client.ainvoke.await_args.args[0]
    assert isinstance(sent[0], SystemMessage) and isinstance(sent[1], HumanMessage)
    assert result["content"] == "rewritten question"


async def test_kill_switch_blocks_completions():
    body = route.LlmCompleteRequest(messages=[{"role": "user", "content": "q"}])
    with patch.object(
        route.kill_switch, "get_level", AsyncMock(return_value=route.KillSwitchLevel.HARD_STOP)
    ):
        with pytest.raises(HTTPException) as exc:
            await route.complete(body)
    assert exc.value.status_code == 503


async def test_provider_failure_is_a_502(active):
    client = MagicMock()
    client.ainvoke = AsyncMock(side_effect=RuntimeError("402 credits"))
    body = route.LlmCompleteRequest(messages=[{"role": "user", "content": "q"}])
    with patch.object(route, "get_llm_client_by_tier", return_value=client):
        with pytest.raises(HTTPException) as exc:
            await route.complete(body)
    assert exc.value.status_code == 502
