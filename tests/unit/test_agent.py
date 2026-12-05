"""Research agent: source registry, scoped tools, event stream and route checks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ProcessError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from fastapi import HTTPException

from src.agent import runner, tools
from src.agent.sessions import AgentSession
from src.agent.sources import SourceRegistry
from src.api.routes import agent as agent_route
from src.config import settings
from src.models.retrieval import RetrievalMode, RetrievedChunk
from src.security.service_auth import RequestIdentity

GID = settings.global_engagement_id


def _chunk(
    cid: str, eng: str = "eng-1", text: str = "Indemnity capped at USD 2,000,000."
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        content=text,
        score=0.8,
        engagement_id=eng,
        document_id=f"doc-{cid}",
        document_name="L-DOC-01_master-service-agreement.docx",
        section="§8 Indemnification",
        page_number=3,
    )


def _ctx(include_global: bool = True) -> tools.AgentRunContext:
    return tools.AgentRunContext(
        engagement_id="eng-1", include_global=include_global, registry=SourceRegistry()
    )


# -- Source registry ----------------------------------------------------------


def test_registry_numbers_sources_once_and_resolves_citations_in_order():
    reg = SourceRegistry()
    assert reg.add(_chunk("c1"), "hybrid") == "S1"
    assert reg.add(_chunk("c2"), "hybrid") == "S2"
    assert reg.add(_chunk("c1"), "vector") == "S1"  # same chunk, same ref
    cited = reg.cited("Cap is USD 2m [S2][S1], see also [S2] and [S9].")
    assert [c["ref"] for c in cited] == ["S2", "S1"]
    assert cited[0]["documentTitle"].startswith("L-DOC-01")


def test_registry_restored_from_a_saved_session_continues_numbering():
    first = SourceRegistry()
    first.add(_chunk("c1"), "hybrid")
    resumed = SourceRegistry(first.sources)
    assert resumed.add(_chunk("c1"), "hybrid") == "S1"
    assert resumed.add(_chunk("c7"), "hybrid") == "S2"


# -- Tools ---------------------------------------------------------------------


async def test_search_is_scoped_to_the_run_and_drops_out_of_scope_chunks():
    ctx = _ctx(include_global=False)
    leaked = _chunk("c-other", eng="eng-2")
    with patch.object(
        tools,
        "retrieve_chunks",
        AsyncMock(return_value=([_chunk("c1"), leaked], 5.0, RetrievalMode.HYBRID)),
    ) as retrieve:
        result = await tools.search_documents_impl({"query": "indemnity cap", "top_k": 50}, ctx)

    args, kwargs = retrieve.await_args
    assert args[1] == "eng-1"
    assert kwargs["include_global"] is False
    assert kwargs["top_k"] == 15  # clamped
    text = result["content"][0]["text"]
    assert "[S1]" in text and "c-other" not in str(ctx.registry.sources)
    assert ctx.searches == [{"query": "indemnity cap", "mode": "hybrid", "results": 1}]


async def test_global_chunks_allowed_only_when_the_shared_library_is_on():
    ctx = _ctx(include_global=True)
    with patch.object(
        tools,
        "retrieve_chunks",
        AsyncMock(return_value=([_chunk("g1", eng=GID)], 5.0, RetrievalMode.VECTOR)),
    ):
        result = await tools.search_documents_impl({"query": "pasal 46"}, ctx)
    assert "shared library" in result["content"][0]["text"]


async def test_empty_search_tells_the_model_what_to_try():
    with patch.object(
        tools, "retrieve_chunks", AsyncMock(return_value=([], 1.0, RetrievalMode.FULLTEXT))
    ):
        result = await tools.search_documents_impl({"query": "CHG-99", "mode": "fulltext"}, _ctx())
    assert "No passages matched" in result["content"][0]["text"]
    assert "is_error" not in result


async def test_read_source_rejects_unknown_refs():
    result = await tools.read_source_impl({"ref": "S4"}, _ctx())
    assert result["is_error"] is True


async def test_read_source_refuses_a_chunk_outside_the_scope():
    ctx = _ctx(include_global=False)
    ctx.registry.add(_chunk("c1"), "hybrid")
    fake_db = {"chunks": MagicMock()}
    fake_db["chunks"].find_one = AsyncMock(
        return_value={"chunk_id": "c1", "engagement_id": "eng-2"}
    )
    with patch.object(tools, "document_store", SimpleNamespace(db=fake_db)):
        result = await tools.read_source_impl({"ref": "S1"}, ctx)
    assert result["is_error"] is True


async def test_tool_failures_are_returned_to_the_model():
    async def boom(_args, _ctx):
        raise RuntimeError("neo4j down")

    result = await tools._safe(boom, {}, _ctx())
    assert result["is_error"] is True and "RuntimeError" in result["content"][0]["text"]


# -- Runner --------------------------------------------------------------------


def _fake_query(messages):
    captured = {}

    async def fake(*, prompt, options):
        captured["prompt"], captured["options"] = prompt, options
        for m in messages:
            yield m

    return fake, captured


def _result(**kw):
    base = dict(
        subtype="success",
        duration_ms=1200,
        duration_api_ms=900,
        is_error=False,
        num_turns=3,
        session_id="sess-1",
        total_cost_usd=0.02,
        usage={"input_tokens": 100, "output_tokens": 40},
        result="Cap is USD 2,000,000 [S1].",
    )
    base.update(kw)
    return ResultMessage(**base)


async def _collect(gen):
    return [e async for e in gen]


async def test_runner_maps_the_sdk_stream_and_saves_the_session():
    messages = [
        SystemMessage(
            subtype="init",
            data={"session_id": "sess-1", "model": "claude-opus-5-5", "apiKeySource": "none"},
        ),
        StreamEvent(
            uuid="u",
            session_id="sess-1",
            event={
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "Searching"},
            },
        ),
        AssistantMessage(
            content=[
                ToolUseBlock(id="t1", name="mcp__audit__search_documents", input={"query": "cap"})
            ],
            model="m",
        ),
        UserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id="t1",
                    content=[{"type": "text", "text": 'Found 1 passages for "cap".\n\n[S1] ...'}],
                )
            ]
        ),
        _result(),
    ]
    fake, captured = _fake_query(messages)
    earlier = SourceRegistry()
    earlier.add(_chunk("c1"), "hybrid")  # S1, cited in an earlier turn
    session = AgentSession(
        session_id="sess-0", user_id="u1", engagement_id="eng-1", sources=earlier.sources, turns=1
    )
    with patch.object(runner, "save_session", AsyncMock()) as save:
        events = await _collect(
            runner.run_research_agent(
                "What is the cap?",
                engagement_id="eng-1",
                user_id="u1",
                include_global=True,
                resume=session,
                query_fn=fake,
            )
        )

    types = [e["type"] for e in events]
    assert types == ["start", "text", "tool_call", "tool_result", "done"]
    assert events[0]["auth"] == "claude_signin"
    assert events[2]["tool"] == "search_documents"
    assert events[3]["summary"].startswith("Found 1 passages")
    done = events[-1]
    assert [c["ref"] for c in done["citations"]] == ["S1"]
    assert done["sessionId"] == "sess-1" and done["turns"] == 3
    saved = save.await_args.args[0]
    assert (saved.session_id, saved.user_id, saved.turns) == ("sess-1", "u1", 2)
    assert captured["options"].resume == "sess-0"


async def test_runner_locks_the_agent_down():
    fake, captured = _fake_query([_result()])
    with patch.object(runner, "save_session", AsyncMock()):
        await _collect(
            runner.run_research_agent(
                "q", engagement_id="eng-1", user_id="u1", include_global=False, query_fn=fake
            )
        )
    opts = captured["options"]
    assert opts.tools == []  # no files, shell or web
    assert opts.setting_sources == []  # no user hooks, skills or memory
    assert opts.strict_mcp_config is True
    assert opts.permission_mode == "dontAsk"
    assert set(opts.allowed_tools) == set(tools.ALLOWED_TOOLS)
    assert "shared library is switched off" in opts.system_prompt


def test_subscription_mode_blanks_any_exported_api_key(monkeypatch):
    monkeypatch.setattr(settings, "agent_auth_mode", "subscription")
    assert runner.auth_env() == {"ANTHROPIC_API_KEY": ""}
    monkeypatch.setattr(settings, "agent_auth_mode", "api_key")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-test")
    assert runner.auth_env() == {"ANTHROPIC_API_KEY": "sk-test"}


async def test_error_result_becomes_an_actionable_message(monkeypatch):
    monkeypatch.setattr(settings, "agent_auth_mode", "subscription")
    fake, _ = _fake_query(
        [
            _result(
                is_error=True,
                subtype="success",
                result=None,
                api_error_status=401,
                errors=["Not logged in"],
            )
        ]
    )
    events = await _collect(
        runner.run_research_agent(
            "q", engagement_id="eng-1", user_id="u1", include_global=True, query_fn=fake
        )
    )
    assert events == [{"type": "error", "message": runner.SIGNIN_HELP}]


async def test_process_failure_is_reported_not_raised():
    async def broken(*, prompt, options):
        raise ProcessError("exit 1", exit_code=1, stderr="rate limit reached")
        yield  # pragma: no cover

    events = await _collect(
        runner.run_research_agent(
            "q", engagement_id="eng-1", user_id="u1", include_global=True, query_fn=broken
        )
    )
    assert events[0]["type"] == "error" and "usage limit" in events[0]["message"]


# -- Route ---------------------------------------------------------------------


def _req(engagements=("eng-1",), user="u1"):
    req = MagicMock()
    identity = RequestIdentity(
        service_authenticated=True,
        user_id=user,
        user_role="AUDITOR",
        engagement_ids=list(engagements),
    )
    return req, identity


@pytest.fixture
def route_env(monkeypatch):
    monkeypatch.setattr(settings, "agent_enabled", True)
    monkeypatch.setattr(settings, "agent_auth_mode", "subscription")
    with (
        patch.object(
            agent_route.kill_switch,
            "get_level",
            AsyncMock(return_value=agent_route.KillSwitchLevel.ACTIVE),
        ),
        patch.object(agent_route.token_budget, "check_budget", AsyncMock(return_value=True)),
    ):
        yield


async def test_route_refuses_another_engagement(route_env):
    req, identity = _req(engagements=("eng-2",))
    body = agent_route.AgentQueryRequest(question="q", engagement_id="eng-1")
    with patch.object(agent_route, "parse_identity", return_value=identity):
        with pytest.raises(HTTPException) as exc:
            await agent_route.agent_query(body, req)
    assert exc.value.status_code == 403


async def test_route_hides_conversations_owned_by_someone_else(route_env):
    req, identity = _req(user="u2")
    body = agent_route.AgentQueryRequest(question="q", engagement_id="eng-1", session_id="s1")
    other = AgentSession(session_id="s1", user_id="u1", engagement_id="eng-1")
    with (
        patch.object(agent_route, "parse_identity", return_value=identity),
        patch.object(agent_route, "load_session", AsyncMock(return_value=other)),
    ):
        with pytest.raises(HTTPException) as exc:
            await agent_route.agent_query(body, req)
    assert exc.value.status_code == 404


async def test_route_honours_the_kill_switch(route_env):
    req, identity = _req()
    body = agent_route.AgentQueryRequest(question="q", engagement_id="eng-1")
    with (
        patch.object(agent_route, "parse_identity", return_value=identity),
        patch.object(
            agent_route.kill_switch,
            "get_level",
            AsyncMock(return_value=agent_route.KillSwitchLevel.HARD_STOP),
        ),
        patch.object(agent_route.kill_switch, "get_reason", AsyncMock(return_value="incident")),
    ):
        with pytest.raises(HTTPException) as exc:
            await agent_route.agent_query(body, req)
    assert exc.value.status_code == 503


async def test_api_key_mode_without_a_key_is_reported_as_disabled(monkeypatch):
    monkeypatch.setattr(settings, "agent_enabled", True)
    monkeypatch.setattr(settings, "agent_auth_mode", "api_key")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    status = await agent_route.status()
    assert status["enabled"] is False and "ANTHROPIC_API_KEY" in status["reason"]
