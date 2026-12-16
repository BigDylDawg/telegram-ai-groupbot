"""Web search: the function, the plugin, citations, the results turn, and the wiring.

No live call. The shapes are the ones scripts/probe.py recorded on 2026-09-15.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

from gptbot import bot
from gptbot.chat.session import build, date_note
from gptbot.config import Settings
from gptbot.core.formatting import MAX_SOURCES, source_label, sources_footer
from gptbot.core.markdown import to_html
from gptbot.handlers import chat as chat_handler
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.client import BASE_URL
from gptbot.llm.errors import CatalogueUnavailable
from gptbot.llm.search import (
    MAX_QUERY_CHARS,
    MAX_SEARCHES,
    MAX_SNIPPET_CHARS,
    MAX_TURN_PAGES,
    SEARCH_TOOL,
    SEARCH_TOOL_NAME,
    Citation,
    ToolCall,
    WebSearch,
    citations_from,
    failed_block,
    interleaved,
    last_user_text,
    recent_history,
    results_block,
    search_queries,
    searched_block,
    supports_tools,
    tool_calls_from,
    with_results,
    without_parts,
)
from gptbot.llm.stream import TokenUsage, combined_usage

MODELS_URL = f"{BASE_URL}/models"
# PTB validates the shape of a token at build time, so it has to look real.
FAKE_TOKEN = "123456789:AAFakeTokenForTestingPurposesOnly1234567"
PAGE_URL = "https://www.cbsnews.com/news/us-confirms-weapons-in-space/"


def cite(
    url: str = PAGE_URL,
    title: str | None = "U.S. confirms for the first time that it has deployed weapons",
    content: str | None = "The United States confirmed on Monday that it has deployed weapons.",
) -> dict[str, object]:
    """One annotation, shaped as the Exa plugin returned it."""
    return {
        "type": "url_citation",
        "url_citation": {
            "url": url,
            "title": title,
            "content": content,
            "start_index": 0,
            "end_index": 120,
        },
    }


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "telegram_bot_token": FAKE_TOKEN,
        "openrouter_api_key": "k",
        "allowed_user_ids": {111},
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def call(arguments: str, name: str | None = SEARCH_TOOL_NAME) -> ToolCall:
    return ToolCall(id="call_1", name=name, arguments=arguments)


class TestTheFunctionAndThePlugin:
    def test_the_function_is_web_search_with_a_required_query(self) -> None:
        function = SEARCH_TOOL["function"]
        assert SEARCH_TOOL["type"] == "function"
        assert function["name"] == "web_search"
        assert function["parameters"]["required"] == ["query"]

    def test_the_plugin_is_the_web_plugin_with_the_engine_and_the_count(self) -> None:
        assert WebSearch(engine="exa", max_results=5).plugin() == {
            "id": "web",
            "engine": "exa",
            "max_results": 5,
        }

    def test_blocked_domains_ride_the_plugin_as_exclude_domains(self) -> None:
        plugin = WebSearch(blocked_domains=("pinterest.com",)).plugin()
        assert plugin["exclude_domains"] == ["pinterest.com"]

    def test_the_function_is_the_same_bytes_whatever_the_engine(self) -> None:
        """It rides at the front of every request, so it must not vary."""
        assert json.dumps(WebSearch().tool()) == json.dumps(WebSearch(engine="parallel").tool())


class TestCitations:
    def test_a_citation_keeps_its_page_text(self) -> None:
        """The text is what the model answers from."""
        [found] = citations_from([cite()])
        assert found.url == PAGE_URL
        assert (
            found.content == "The United States confirmed on Monday that it has deployed weapons."
        )

    def test_other_annotation_types_are_skipped(self) -> None:
        assert citations_from([{"type": "file_citation", "file_citation": {}}]) == []

    def test_a_non_web_url_is_dropped(self) -> None:
        """Whatever survives is sent to a chat as a link, so a javascript: one must not."""
        assert citations_from([cite(url="javascript:alert(1)")]) == []

    def test_a_blank_title_and_text_become_none(self) -> None:
        [found] = citations_from([cite(title="  ", content="")])
        assert found.title is None and found.content is None

    def test_a_malformed_list_is_empty_rather_than_a_crash(self) -> None:
        assert citations_from(None) == []
        assert citations_from([None, "x", {"type": "url_citation"}]) == []


class TestToolCalls:
    def test_a_buffered_call_is_read(self) -> None:
        """The exact shape Gemini returned on the buffered path."""
        raw = [
            {
                "type": "function",
                "index": 0,
                "id": "call_388325",
                "function": {
                    "name": "web_search",
                    "arguments": '{"query":"top world news headlines today"}',
                },
            }
        ]
        assert tool_calls_from(raw) == (
            ToolCall(
                id="call_388325",
                name="web_search",
                arguments='{"query":"top world news headlines today"}',
            ),
        )

    def test_malformed_entries_are_skipped(self) -> None:
        assert tool_calls_from([None, {"id": "x"}, "nope"]) == ()
        assert tool_calls_from(None) == ()


class TestTheQueries:
    def test_the_models_query_is_used(self) -> None:
        calls = [call('{"query": "top world news headlines today"}')]
        assert search_queries(calls, fallback="x") == ["top world news headlines today"]

    def test_no_web_search_call_means_no_search(self) -> None:
        assert search_queries([], fallback="x") == []
        assert search_queries([call("{}", name="something_else")], fallback="x") == []

    def test_unparseable_arguments_fall_back_to_the_turn(self) -> None:
        """The model asked to search; searching on what the user said beats not."""
        calls = [call("{not json")]
        assert search_queries(calls, fallback="what happened today?") == ["what happened today?"]

    def test_a_blank_query_falls_back_too(self) -> None:
        assert search_queries([call('{"query": "  "}')], fallback="scores tonight") == [
            "scores tonight"
        ]

    def test_it_is_clipped_and_its_whitespace_folded(self) -> None:
        arguments = json.dumps({"query": "a  b\n" + "c" * 500})
        (query,) = search_queries([call(arguments)], fallback="")
        assert query.startswith("a b c")
        assert len(query) == MAX_QUERY_CHARS

    def test_every_call_is_a_search_in_the_order_asked(self) -> None:
        """Probed 2026-11-24: two lookups arrive as two calls in one response."""
        calls = [call('{"query": "weather in Tokyo"}'), call('{"query": "latest F1 winner"}')]
        assert search_queries(calls, fallback="x") == ["weather in Tokyo", "latest F1 winner"]

    def test_the_same_query_twice_is_searched_once(self) -> None:
        calls = [call('{"query": "F1 winner"}'), call('{"query": "f1  WINNER"}')]
        assert search_queries(calls, fallback="x") == ["F1 winner"]

    def test_past_the_cap_a_call_is_dropped(self) -> None:
        calls = [call(json.dumps({"query": f"q{n}"})) for n in range(MAX_SEARCHES + 2)]
        assert search_queries(calls, fallback="x") == [f"q{n}" for n in range(MAX_SEARCHES)]

    def test_a_broken_call_beside_a_good_one_is_skipped_not_replaced(self) -> None:
        """The user's text stands in only when no call names a query at all."""
        calls = [call("{not json"), call('{"query": "weather in Tokyo"}')]
        assert search_queries(calls, fallback="the whole turn") == ["weather in Tokyo"]

    def test_the_fallback_is_the_newest_user_turn_without_its_image(self) -> None:
        messages = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "x"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "new"},
                    {"type": "image_url", "image_url": {"url": "data:"}},
                ],
            },
        ]
        assert last_user_text(messages) == "new"


class TestTheResultsInTheTurn:
    def test_results_are_numbered_with_title_url_and_text(self) -> None:
        citation = Citation(url="https://a.example/1", title="A story", content="Body of A")
        block = results_block(["news today"], [citation])
        assert 'Web search results for "news today"' in block
        assert "do not ask to search again" in block
        assert "[1] A story\nhttps://a.example/1\nBody of A" in block

    def test_several_queries_are_all_named(self) -> None:
        block = results_block(["a", "b", "c"], [Citation(url="https://a.example")])
        assert 'Web search results for "a", "b" and "c"' in block

    def test_page_text_is_clipped(self) -> None:
        long_page = Citation(url="https://a.example", content="x" * (MAX_SNIPPET_CHARS + 500))
        block = results_block(["q"], [long_page])
        assert "x" * MAX_SNIPPET_CHARS in block
        assert "x" * (MAX_SNIPPET_CHARS + 1) not in block

    def test_a_failed_search_tells_the_model_to_say_so(self) -> None:
        assert "could not check current sources" in failed_block(["q"])
        assert "could not check current sources" in failed_block(["q", "r"])

    def test_a_search_that_found_nothing_is_named_beside_one_that_did(self) -> None:
        found = [("weather in Tokyo", [Citation(url="https://w.example")]), ("F1 winner", [])]
        block = searched_block(found, MAX_TURN_PAGES)
        assert 'Web search results for "weather in Tokyo"' in block
        assert 'A web search for "F1 winner" was attempted and returned nothing' in block
        assert "https://w.example" in block

    def test_every_search_failing_is_the_failed_note_alone(self) -> None:
        block = searched_block([("a", []), ("b", [])], MAX_TURN_PAGES)
        assert block == failed_block(["a", "b"])

    def test_pages_alternate_between_searches_each_url_once_up_to_the_cap(self) -> None:
        """Otherwise a second search's best page loses to the first's fifth."""
        first = [Citation(url=f"https://a.example/{n}") for n in range(5)]
        second = [Citation(url="https://a.example/0"), Citation(url="https://b.example/1")]
        pages = interleaved([first, second], limit=4)
        assert [page.url for page in pages] == [
            "https://a.example/0",
            "https://a.example/1",
            "https://b.example/1",
            "https://a.example/2",
        ]

    def test_one_search_never_loses_a_page_to_the_turn_cap(self) -> None:
        assert WebSearch(max_results=10).turn_pages == 10
        assert WebSearch(max_results=5).turn_pages == MAX_TURN_PAGES

    def test_results_end_the_newest_user_turn_and_the_input_is_untouched(self) -> None:
        """Not a tool message: handed one, Gemini asked to search again every time."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "what happened?"},
        ]
        out = with_results(messages, "[results]")
        assert out[-1] == {"role": "user", "content": "what happened?\n\n[results]"}
        assert out[1]["content"] == "old"
        assert messages[-1]["content"] == "what happened?"
        assert all(message["role"] != "tool" for message in out)

    def test_an_image_turn_gains_a_text_part(self) -> None:
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}
        turn = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, image]}]
        out = with_results(turn, "[results]")
        assert out[-1]["content"][-1] == {"type": "text", "text": "[results]"}
        assert image in out[-1]["content"]


class TestTheAnswerCarriesOnlyRecentHistory:
    """The asking request already carried the window; the answer resends it uncached."""

    SYSTEM = {"role": "system", "content": "persona"}
    CURRENT = {"role": "user", "content": "who won last night?"}

    def history(self, pairs: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for n in range(pairs):
            rows.append({"role": "user", "content": f"question {n} " + "x" * 240})
            rows.append({"role": "assistant", "content": f"answer {n} " + "y" * 240})
        return rows

    def test_a_short_window_is_sent_whole(self) -> None:
        messages = [self.SYSTEM, *self.history(2), self.CURRENT]
        assert recent_history(messages, budget=4000) == messages

    def test_a_long_window_keeps_its_newest_rows(self) -> None:
        history = self.history(40)
        out = recent_history([self.SYSTEM, *history, self.CURRENT], budget=1000)
        assert out[0] == self.SYSTEM
        assert out[-1] == self.CURRENT
        kept = out[1:-1]
        assert 0 < len(kept) < len(history)
        assert kept == history[-len(kept) :]

    def test_the_kept_history_starts_on_a_user_row(self) -> None:
        """A reply with its question cut away reads as the bot talking to itself."""
        history = self.history(40)
        for budget in range(100, 1500, 37):
            kept = recent_history([self.SYSTEM, *history, self.CURRENT], budget=budget)[1:-1]
            assert not kept or kept[0]["role"] == "user"

    def test_no_budget_keeps_the_system_prompt_and_the_turn(self) -> None:
        out = recent_history([self.SYSTEM, *self.history(3), self.CURRENT], budget=0)
        assert out == [self.SYSTEM, self.CURRENT]

    def test_the_input_is_untouched(self) -> None:
        messages = [self.SYSTEM, *self.history(40), self.CURRENT]
        before = list(messages)
        recent_history(messages, budget=500)
        assert messages == before


class TestTheAnswerLeavesTheBackgroundOut:
    """Recall and kept group messages ride the asking request, not the answer."""

    def test_each_part_is_taken_out_of_the_current_turn_with_its_newline(self) -> None:
        turn = "[Today is Monday]\n[recalled]\n[chatter]\nSam: who won?"
        messages = [
            {"role": "user", "content": "[recalled] earlier"},
            {"role": "user", "content": turn},
        ]
        out = without_parts(messages, ("[recalled]", "[chatter]"))
        assert out[-1]["content"] == "[Today is Monday]\nSam: who won?"
        assert out[0]["content"] == "[recalled] earlier"

    def test_an_image_turn_keeps_its_image(self) -> None:
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}
        turn = [{"type": "text", "text": "[chatter]\nSam: what is this?"}, image]
        out = without_parts([{"role": "user", "content": turn}], ("[chatter]",))
        assert out[-1]["content"] == [{"type": "text", "text": "Sam: what is this?"}, image]

    def test_nothing_to_leave_out_changes_nothing(self) -> None:
        messages = [{"role": "user", "content": "Sam: who won?"}]
        assert without_parts(messages, ()) == messages
        assert without_parts(messages, ("[absent]",)) == messages

    def test_the_input_is_untouched(self) -> None:
        messages = [{"role": "user", "content": "[chatter]\nSam: who won?"}]
        without_parts(messages, ("[chatter]",))
        assert messages[-1]["content"] == "[chatter]\nSam: who won?"


class TestToolSupport:
    def test_tools_in_supported_parameters_means_capable(self) -> None:
        assert supports_tools({"supported_parameters": ["tools", "reasoning"]})

    def test_anything_else_is_not(self) -> None:
        """glm-5.2:free lists no tools, and a batch holding it is not offered search."""
        assert not supports_tools({"supported_parameters": ["reasoning"]})
        assert not supports_tools({})


class TestAddingUsage:
    def test_a_turn_of_several_requests_adds_up(self) -> None:
        asked = TokenUsage(prompt=16000, completion=20, reasoning=0, cached=0, cost=0.012)
        searched = TokenUsage(
            prompt=991, completion=475, reasoning=0, cached=0, cost=0.0094, web_searches=1
        )
        total = combined_usage(asked, searched)
        assert total is not None
        assert total.prompt == 16991
        assert total.web_searches == 1
        assert total.cost == pytest.approx(0.0214)

    def test_an_unreported_cost_adds_nothing_rather_than_erasing_the_rest(self) -> None:
        unreported = TokenUsage(prompt=1, completion=1, reasoning=0, cached=0, cost=None)
        billed = TokenUsage(prompt=1, completion=1, reasoning=0, cached=0, cost=0.007)
        assert unreported.plus(billed).cost == pytest.approx(0.007)

    def test_nothing_reported_is_none(self) -> None:
        assert combined_usage(None, None) is None


class TestTheFooter:
    def test_a_page_title_gives_way_to_the_host(self) -> None:
        """Exa returns page titles, far too long to be the text of a link."""
        source = Citation(url=PAGE_URL, title="U.S. confirms for the first time")
        assert source_label(source) == "cbsnews.com"

    def test_a_domain_shaped_title_is_kept(self) -> None:
        source = Citation(url="https://redirect.example/abc", title="theguardian.com")
        assert source_label(source) == "theguardian.com"

    def test_each_distinct_source_is_linked_once_in_order(self) -> None:
        footer = sources_footer(
            [
                Citation(url="https://www.bbc.co.uk/news/1", title="One"),
                Citation(url="https://www.bbc.co.uk/news/2", title="Two"),
                Citation(url="https://apnews.com/article/3", title="Three"),
            ]
        )
        assert footer == (
            "\n\nSources: [bbc.co.uk](https://www.bbc.co.uk/news/1), "
            "[apnews.com](https://apnews.com/article/3)"
        )

    def test_it_is_capped(self) -> None:
        many = [Citation(url=f"https://site{i}.example/a") for i in range(MAX_SOURCES + 3)]
        assert sources_footer(many).count("](") == MAX_SOURCES

    def test_no_sources_means_no_footer(self) -> None:
        assert sources_footer([]) == ""

    def test_a_parenthesis_cannot_end_the_link_early(self) -> None:
        footer = sources_footer([Citation(url="https://en.wikipedia.org/wiki/Foo_(bar)")])
        assert "(bar)" not in footer
        assert "%28bar%29" in footer

    def test_it_renders_as_real_links(self) -> None:
        footer = sources_footer([Citation(url="https://example.com/a?x=1&y=2")])
        html = to_html("An answer." + footer)
        assert '<a href="https://example.com/a?x=1&amp;y=2">example.com</a>' in html


class TestLinkEscaping:
    def test_an_ampersand_in_a_link_is_escaped_once(self) -> None:
        """It was escaped twice, turning & into &amp;amp; and breaking the link."""
        assert (
            to_html("[q](https://x.com/?a=1&b=2)") == '<a href="https://x.com/?a=1&amp;b=2">q</a>'
        )


class TestTheDateNote:
    def test_it_opens_the_current_turn_and_nothing_else(self) -> None:
        payload = build([], "what is new", token_budget=8000, today=dt.date(2026, 9, 15))
        assert payload[-1]["content"] == "[Today is Tuesday 15 September 2026, UTC]\nwhat is new"
        assert "2026" not in payload[0]["content"]

    def test_without_a_date_the_turn_is_unchanged(self) -> None:
        assert build([], "hi", token_budget=8000)[-1]["content"] == "hi"

    def test_the_note_names_the_weekday(self) -> None:
        assert date_note(dt.date(2026, 9, 15)).startswith("[Today is Tuesday")


class TestTheToolListing:
    @respx.mock
    async def test_only_models_that_can_call_tools_are_kept(self) -> None:
        listing = {
            "data": [
                {"id": "google/gemini", "supported_parameters": ["tools", "reasoning"]},
                {"id": "z-ai/glm-free", "supported_parameters": ["reasoning"]},
            ]
        }
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=listing))

        async with httpx.AsyncClient() as client:
            catalogue = Catalogue("k", max_input_price=4.0, max_output_price=10.0, client=client)
            assert catalogue.tool_models() == frozenset()
            await catalogue.refresh_tool_models()

        assert catalogue.tool_models() == frozenset({"google/gemini"})

    @respx.mock
    async def test_a_failed_read_keeps_the_last_answer(self) -> None:
        """A listing that blinked is no evidence a model lost the ability."""
        capable = {"data": [{"id": "google/gemini", "supported_parameters": ["tools"]}]}
        respx.get(MODELS_URL).mock(
            side_effect=[httpx.Response(200, json=capable), httpx.Response(503)]
        )

        async with httpx.AsyncClient() as client:
            catalogue = Catalogue("k", max_input_price=4.0, max_output_price=10.0, client=client)
            await catalogue.refresh_tool_models()
            with pytest.raises(CatalogueUnavailable):
                await catalogue.refresh_tool_models()

        assert catalogue.tool_models() == frozenset({"google/gemini"})


class TestSettingsAndWiring:
    def test_search_is_on_with_exa_and_five_pages_by_default(self) -> None:
        settings = make_settings()
        assert settings.llm_web_search is True
        assert settings.llm_web_search_engine == "exa"
        assert settings.llm_web_search_results == 5

    def test_it_is_configured_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Real environment variables, which is the source that has had parsing bugs."""
        monkeypatch.setenv("LLM_WEB_SEARCH", "false")
        monkeypatch.setenv("LLM_WEB_SEARCH_ENGINE", "parallel")
        settings = make_settings()
        assert settings.llm_web_search is False
        assert settings.llm_web_search_engine == "parallel"

    def test_an_engine_that_did_not_work_is_refused(self) -> None:
        """Firecrawl returned 500 without an account of its own, so it is not offered."""
        with pytest.raises(ValueError):
            make_settings(llm_web_search_engine="firecrawl")

    def test_the_page_count_is_bounded(self) -> None:
        with pytest.raises(ValueError):
            make_settings(llm_web_search_results=0)
        with pytest.raises(ValueError):
            make_settings(llm_web_search_results=11)

    def test_the_setting_and_the_refresh_job_are_wired(self) -> None:
        app = bot.build(make_settings())
        assert app.bot_data[chat_handler.SEARCH_KEY] == WebSearch(engine="exa", max_results=5)
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert any("tool_models" in name for name in names), names

    def test_switched_off_means_no_search_and_no_job(self) -> None:
        """Recall off too: since Phase 22 the history search needs the same listing."""
        app = bot.build(make_settings(llm_web_search=False, history_recall_tokens=0))
        assert app.bot_data[chat_handler.SEARCH_KEY] is None
        assert app.job_queue is not None
        assert not any("tool_models" in (job.name or "") for job in app.job_queue.jobs())

    def test_recall_alone_still_keeps_the_listing_fresh(self) -> None:
        """search_history is offered only to models that can call tools."""
        app = bot.build(make_settings(llm_web_search=False))
        assert app.job_queue is not None
        assert any("tool_models" in (job.name or "") for job in app.job_queue.jobs())

    async def test_the_job_survives_an_unreachable_listing(self) -> None:
        catalogue = MagicMock(spec=Catalogue)
        catalogue.refresh_tool_models = AsyncMock(side_effect=CatalogueUnavailable("down"))
        catalogue.tool_models = MagicMock(return_value=frozenset({"google/gemini"}))
        context = MagicMock()
        context.application.bot_data = {chat_handler.CATALOGUE_KEY: catalogue}

        await bot._refresh_tool_models(context)  # noqa: SLF001

        catalogue.refresh_tool_models.assert_awaited_once()


def test_cache_writes_are_read_and_add_up() -> None:
    from gptbot.llm.stream import TokenUsage

    one = TokenUsage.from_payload(
        {"prompt_tokens": 10, "prompt_tokens_details": {"cache_write_tokens": 4}}
    )
    two = TokenUsage.from_payload({"prompt_tokens": 10})
    assert one is not None and two is not None
    assert one.cache_write == 4 and two.cache_write == 0
    assert one.plus(two).cache_write == 4


class TestASearchWrittenAsText:
    """Four replies before 2026-11-24 were the model's search, written out as the answer."""

    def test_the_shapes_seen_live_are_read(self) -> None:
        from gptbot.llm.search import textual_search

        assert (
            textual_search(
                'call:web_search{query:"tall" OR "extra long" garden hose sizes 2025 2026}'
            )
            == '"tall" OR "extra long" garden hose sizes 2025 2026'
        )
        assert (
            textual_search("call:web_search{query:Harbor Ferry November 2026 timetable change}")
            == "Harbor Ferry November 2026 timetable change"
        )
        assert (
            textual_search('{[web_search: "folding camp chair reviews quality reddit"]}')
            == "folding camp chair reviews quality reddit"
        )
        assert textual_search('web_search({"query": "f1 winner"})') == "f1 winner"

    def test_an_answer_that_mentions_it_is_an_answer(self) -> None:
        from gptbot.llm.search import textual_search

        assert textual_search("web_search is a tool I have") is None
        assert textual_search("I could web_search that for you") is None
        assert textual_search('web_search: "a"\nand then some prose') is None
        assert textual_search("Sure, here it is") is None

    def test_a_stream_holds_only_what_could_still_be_one(self) -> None:
        from gptbot.llm.search import might_be_textual_search

        assert might_be_textual_search("")
        assert might_be_textual_search("{[web")
        assert might_be_textual_search("call:web_search{q")
        assert not might_be_textual_search("Sure")
        assert not might_be_textual_search("web_search is")
        assert not might_be_textual_search("calm down")
        assert not might_be_textual_search("call:web_search{query:" + "x" * 400)
