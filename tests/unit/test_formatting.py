from __future__ import annotations

import pytest

from gptbot.core.formatting import (
    TELEGRAM_MAX_MESSAGE,
    escape,
    model_tag,
    split_for_render,
    split_message,
)
from gptbot.core.markdown import to_html


def test_escapes_the_characters_telegram_rejects() -> None:
    assert escape("a < b & c > d") == "a &lt; b &amp; c &gt; d"


def test_leaves_quotes_alone_for_readable_prose() -> None:
    assert escape('he said "hi"') == 'he said "hi"'


def test_escaped_tags_are_inert() -> None:
    assert "<b>" not in escape("<b>not bold</b>")


def test_short_text_is_one_chunk() -> None:
    assert split_message("hello") == ["hello"]


def test_empty_text_produces_nothing_to_send() -> None:
    assert split_message("") == []


def test_every_chunk_fits_telegram_limit() -> None:
    text = "word " * 4000
    for chunk in split_message(text):
        assert len(chunk) <= TELEGRAM_MAX_MESSAGE


def test_unbroken_text_is_hard_cut_rather_than_looping() -> None:
    """A single long token has no natural boundary. It must still terminate."""
    chunks = split_message("x" * 9000, limit=1000)
    assert len(chunks) == 9
    assert all(len(c) <= 1000 for c in chunks)


def test_paragraph_boundary_is_preferred() -> None:
    text = "a" * 600 + "\n\n" + "b" * 600
    first, second = split_message(text, limit=900)
    assert first == "a" * 600
    assert second == "b" * 600


def test_no_content_is_lost_when_splitting() -> None:
    text = "\n\n".join(f"paragraph {i} " + "z" * 200 for i in range(20))
    assert "".join(split_message(text, limit=500)).replace("\n", "") == text.replace("\n", "")


def test_tiny_early_boundary_is_not_taken() -> None:
    """Breaking at the first newline would emit a stream of near-empty messages."""
    text = "hi\n" + "y" * 800
    assert len(split_message(text, limit=500)[0]) > 250


def test_zero_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        split_message("text", limit=0)


def test_a_model_tag_survives_an_id_full_of_markdown_characters() -> None:
    """Ids carry _ . : / and the emphasis rules would otherwise pick at them."""
    rendered = to_html(model_tag("z-ai/glm_5.2:free"))
    assert "<code>z-ai/glm_5.2:free</code>" in rendered


def test_a_claude_reply_is_tagged_without_the_routing_prefix() -> None:
    """The owner's choice: the model, not which API was called."""
    assert model_tag("anthropic:claude-opus-5-5") == "\n\nvia `claude-opus-5-5`"


def test_an_openrouter_id_is_tagged_whole() -> None:
    """Including OpenRouter's own anthropic/ models, which are not Claude API entries."""
    assert model_tag("google/gemini-3.8-flash") == "\n\nvia `google/gemini-3.8-flash`"
    assert model_tag("anthropic/claude-opus-5.5") == "\n\nvia `anthropic/claude-opus-5.5`"


class TestSplitForRender:
    """`split_message` alone only bounds the *source* length. Escaping can
    grow text well past that (measured 2026-09-22): 200 repetitions of
    "Compare a < b && c > d when x & y hold. " split by `split_message`
    rendered to 5625 characters in the largest chunk, and the same
    characters inside a fenced block rendered to 5886, both over
    `TELEGRAM_MAX_MESSAGE` (4096). `split_for_render` is the fix: it checks
    the actual rendered length.
    """

    def test_every_chunk_of_ampersand_heavy_text_fits_once_rendered(self) -> None:
        text = "Compare a < b && c > d when x & y hold. " * 200
        chunks = split_for_render(text, to_html)
        assert chunks, "expected at least one chunk"
        for _source, rendered in chunks:
            assert len(rendered) <= TELEGRAM_MAX_MESSAGE

    def test_no_content_is_lost_joining_ampersand_heavy_chunks(self) -> None:
        text = "Compare a < b && c > d when x & y hold. " * 200
        chunks = split_for_render(text, to_html)
        joined = "".join(source for source, _ in chunks)
        # A natural-boundary cut can trim the one whitespace character at a
        # chunk edge (the same rstrip/lstrip split_message already does), so
        # whitespace-insensitive is the content guarantee, same as
        # test_no_content_is_lost_when_splitting above for split_message.
        assert "".join(joined.split()) == "".join(text.split())

    def test_every_chunk_of_an_ampersand_heavy_fenced_block_fits_once_rendered(self) -> None:
        body = "if (a < b && c > d) { x = y & z; }\n" * 200
        text = "```\n" + body + "```"
        chunks = split_for_render(text, to_html)
        assert chunks
        for _source, rendered in chunks:
            assert len(rendered) <= TELEGRAM_MAX_MESSAGE

    def test_a_fenced_block_straddling_the_limit_is_not_split_inside_it(self) -> None:
        """A fence that would land across the cut point is deferred whole to
        the next chunk rather than being cut in the middle of it, the same
        rule `_fence_safe_limit` applies for `split_message`.
        """
        prefix = "word " * 810  # ~4050 characters: alone under the cap
        fence = "```\nprint('long enough to straddle the limit boundary here')\n```"
        text = prefix + fence  # together, over the cap: a split is forced

        chunks = split_for_render(text, to_html)
        assert any(fence in source for source, _ in chunks)

    def test_short_text_is_one_chunk(self) -> None:
        assert split_for_render("hello", to_html) == [("hello", "hello")]

    def test_empty_text_produces_nothing_to_send(self) -> None:
        assert split_for_render("", to_html) == []

    def test_zero_limit_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            split_for_render("text", to_html, limit=0)
