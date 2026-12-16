"""Restricting the chain when an attachment needs a capability."""

from __future__ import annotations

import httpx
import pytest

from gptbot.config import Settings
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import OpenRouterClient

CHAIN = ["p/vision", "f/textonly", "f/vision2", "f/textonly2"]
VISION = ["p/vision", "f/vision2"]


def make_chain() -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
    )


def test_restriction_keeps_only_capable_models() -> None:
    limited = make_chain().restricted_to(VISION)
    assert limited._chain == ["p/vision", "f/vision2"]  # noqa: SLF001


def test_restriction_preserves_priority_order() -> None:
    limited = make_chain().restricted_to(["f/vision2", "p/vision"])
    assert limited._chain[0] == "p/vision"  # noqa: SLF001


def test_restriction_does_not_mutate_the_original() -> None:
    """Concurrent chats share one chain object, so this must return a new one."""
    chain = make_chain()
    chain.restricted_to(VISION)
    assert chain._chain == CHAIN  # noqa: SLF001


def test_no_capable_model_is_an_error_not_a_doomed_request() -> None:
    with pytest.raises(ValueError, match="required capability"):
        make_chain().restricted_to(["something/else"])


class TestVisionChainSetting:
    def make(self, **kw: object) -> Settings:
        base: dict[str, object] = {
            "telegram_bot_token": "t",
            "openrouter_api_key": "k",
            "_env_file": None,
        }
        base.update(kw)
        return Settings(**base)  # type: ignore[arg-type]

    def test_filters_the_chain_in_priority_order(self) -> None:
        s = self.make(
            llm_primary_model="a/one",
            llm_fallback_models="b/two,c/three",
            llm_vision_models="c/three,a/one",
        )
        assert s.vision_chain == ["a/one", "c/three"]

    def test_empty_when_nothing_is_configured(self) -> None:
        assert self.make().vision_chain == []

    def test_ignores_vision_models_not_in_the_chain(self) -> None:
        """A model that cannot be reached is not a usable fallback."""
        s = self.make(llm_primary_model="a/one", llm_vision_models="a/one,z/absent")
        assert s.vision_chain == ["a/one"]

    def test_parses_from_a_real_environment_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_VISION_MODELS", "a/one,b/two")
        monkeypatch.setenv("LLM_PRIMARY_MODEL", "a/one")
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "b/two")
        assert self.make().vision_chain == ["a/one", "b/two"]


class TestAPinMeetsTheVisionFilter:
    """A pinned model and an image in the same turn.

    handlers/chat.py composes these as pin, then filter. Both orders currently
    produce the same list, and reordering LLM_VISION_MODELS does not change
    either, because restricted_to takes its order from the chain rather than
    from its argument. So this is not a test that one order beats the other:
    it pins what happens to the pin when the turn carries an image.
    """

    def test_a_text_only_pin_is_dropped_for_an_image_turn(self) -> None:
        """An answer beats a refusal, so the pin loses. It must be logged."""
        chain = make_chain().led_by("f/textonly").restricted_to(VISION)
        assert chain.chain == ["p/vision", "f/vision2"]

    def test_a_capable_pin_still_leads_on_an_image_turn(self) -> None:
        chain = make_chain().led_by("f/vision2").restricted_to(VISION)
        assert chain.chain[0] == "f/vision2"

    def test_a_pin_does_not_rescue_a_chain_with_no_capable_model(self) -> None:
        """Pinning something text-only must not turn a clean refusal into a 400."""
        with pytest.raises(ValueError, match="required capability"):
            make_chain().led_by("f/textonly").restricted_to(["nothing/here"])
