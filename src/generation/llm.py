"""LLM client wrapper for generation."""

import logging
from typing import Literal, Optional

from langchain_openai import ChatOpenAI

from src.config import settings
from src.generation.provider_factory import build_chat_model

logger = logging.getLogger(__name__)

ModelTier = Literal["small", "mid", "frontier"]

_llm_clients: dict[tuple[str, str, float], ChatOpenAI] = {}


def get_llm_client(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    tier: "ModelTier" = "frontier",
) -> ChatOpenAI:
    """Get a cached chat client on the given tier's provider.

    *model* overrides only the model name; provider, base URL and API key
    always come from the tier configuration. (This used to build a bare
    ChatOpenAI against api.openai.com with OPENAI_API_KEY, so with the
    default OpenRouter setup every /generate call failed with a 401.)

    Args:
        model: Override the tier's model name.
        temperature: Override temperature.
        tier: Tier whose provider settings to use (default: frontier, the
            tier for final answers).
    """
    cfg = resolve_tier_config(tier)
    _model = model or cfg["model"]
    _temperature = temperature if temperature is not None else settings.llm_temperature
    key = (tier, _model, _temperature)
    client = _llm_clients.get(key)
    if client is None:
        client = build_chat_model(
            provider=cfg["provider"],
            model=_model,
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            temperature=_temperature,
        )
        _llm_clients[key] = client
        logger.info(
            "LLM client created (tier=%s, model=%s, temperature=%.2f)",
            tier,
            _model,
            _temperature,
        )
    return client


def resolve_tier_config(tier: ModelTier) -> dict[str, str]:
    """Resolve provider, model name, base_url, and api_key for a given tier.

    API key fallback chain: tier-specific key → openrouter_api_key → openai_api_key.

    Returns:
        Dict with keys: provider, model, base_url, api_key.
    """
    _fallback_key = settings.openrouter_api_key or settings.openai_api_key

    if tier == "small":
        provider = settings.small_model_provider
        model = settings.small_model_name or settings.llm_model
        base_url = settings.small_model_base_url or None
        api_key = settings.small_model_api_key or _fallback_key
    elif tier == "mid":
        provider = settings.mid_model_provider
        model = settings.mid_model_name or settings.llm_model
        base_url = settings.mid_model_base_url or None
        api_key = settings.mid_model_api_key or _fallback_key
    elif tier == "frontier":
        provider = settings.frontier_model_provider
        model = settings.frontier_model_name or settings.llm_model
        base_url = settings.frontier_model_base_url or None
        api_key = settings.frontier_model_api_key or _fallback_key
    else:
        provider = "openai_compatible"
        model = settings.llm_model
        base_url = None
        api_key = _fallback_key

    return {"provider": provider, "model": model, "base_url": base_url, "api_key": api_key}


def get_llm_client_by_tier(
    tier: ModelTier,
    temperature: Optional[float] = None,
) -> ChatOpenAI:
    """Get an LLM client configured for the specified model tier.

    Args:
        tier: One of 'small', 'mid', 'frontier'.
        temperature: Override temperature (default from settings).

    Returns:
        BaseChatModel instance for the tier (currently always ChatOpenAI).
    """
    cfg = resolve_tier_config(tier)
    _temperature = temperature if temperature is not None else settings.llm_temperature

    client = build_chat_model(
        provider=cfg["provider"],
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        temperature=_temperature,
    )
    logger.info(
        "Tier LLM client created (tier=%s, provider=%s, model=%s, base_url=%s)",
        tier,
        cfg["provider"],
        cfg["model"],
        cfg["base_url"] or "default",
    )
    return client


async def invoke_llm_by_tier(
    messages: list[dict[str, str]],
    tier: ModelTier,
    temperature: Optional[float] = None,
) -> str:
    """Invoke an LLM at the specified tier.

    Args:
        messages: List of message dicts with "role" and "content" keys.
        tier: One of 'small', 'mid', 'frontier'.
        temperature: Override temperature.

    Returns:
        The LLM response content string.
    """
    client = get_llm_client_by_tier(tier=tier, temperature=temperature)
    response = await client.ainvoke(messages)
    return response.content


async def invoke_llm(
    messages: list[dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    tier: ModelTier = "frontier",
) -> str:
    """Invoke the LLM with a list of messages and return the response content.

    Args:
        messages: List of message dicts with "role" and "content" keys.
        model: Override LLM model.
        temperature: Override temperature.
        tier: Provider tier (default frontier).

    Returns:
        The LLM response content string.
    """
    client = get_llm_client(model=model, temperature=temperature, tier=tier)
    response = await client.ainvoke(messages)
    return response.content


async def invoke_llm_with_usage(
    messages: list[dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    tier: ModelTier = "frontier",
) -> tuple[str, int, int]:
    """Invoke the LLM and return content plus prompt/completion token counts.

    Reads `usage_metadata` from the AIMessage (LangChain standard). Falls back
    to (0, 0) when the provider does not surface usage metadata.

    Returns:
        Tuple of (content, prompt_tokens, completion_tokens).
    """
    client = get_llm_client(model=model, temperature=temperature, tier=tier)
    response = await client.ainvoke(messages)
    usage = getattr(response, "usage_metadata", None) or {}
    prompt_tokens = int(usage.get("input_tokens", 0) or 0)
    completion_tokens = int(usage.get("output_tokens", 0) or 0)
    return response.content, prompt_tokens, completion_tokens


def llm_uses_claude_signin() -> bool:
    """True when any model tier runs on the local Claude Code sign-in.

    The API then limits chat to AGENT_OWNER_EMAILS: Anthropic's terms allow
    a personal sign-in only for its owner.
    """
    return any(
        resolve_tier_config(t)["provider"] == "claude_code" for t in ("small", "mid", "frontier")
    )
