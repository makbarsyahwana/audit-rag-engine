"""Model cards describe the configured tiers, not a hard-coded default."""

from src.config import settings
from src.observability.model_cards import model_registry, register_default_models


def test_one_card_per_tier_with_configured_model(monkeypatch):
    monkeypatch.setattr(settings, "frontier_model_provider", "openai_compatible")
    monkeypatch.setattr(settings, "frontier_model_name", "anthropic/claude-sonnet-4-5")
    monkeypatch.setattr(settings, "frontier_model_base_url", "https://openrouter.ai/api/v1")
    register_default_models()
    ids = {c["model_id"] for c in model_registry.to_dict()}
    assert {"llm-small", "llm-mid", "llm-frontier", "embedding-primary"} <= ids
    frontier = model_registry.get("llm-frontier")
    assert frontier.model_name == "anthropic/claude-sonnet-4-5"
    assert frontier.provider == "openrouter"
    assert frontier.max_output_tokens == settings.llm_max_tokens


def test_claude_code_tier_is_labelled_as_the_local_sign_in(monkeypatch):
    monkeypatch.setattr(settings, "frontier_model_provider", "claude_code")
    monkeypatch.setattr(settings, "frontier_model_name", "claude-opus-5-5")
    monkeypatch.setattr(settings, "frontier_model_base_url", "https://openrouter.ai/api/v1")
    register_default_models()
    card = model_registry.get("llm-frontier")
    assert card.provider == "claude-code (local sign-in)"
    assert card.context_window == 1_000_000
