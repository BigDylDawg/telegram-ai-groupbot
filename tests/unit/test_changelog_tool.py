"""read_changelog (Phase 36): the model asks what changed in the bot, and is handed it."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from gptbot.chat.defuse import defuse
from gptbot.llm import changelog as tool
from gptbot.llm import search as search_module
from gptbot.llm.chain import ModelChain
from gptbot.llm.changelog import CHANGELOG_TOOL, CHANGELOG_TOOL_NAME, changelog_topic
from gptbot.llm.claude import carries_server_tools
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.history import HISTORY_TOOL
from gptbot.llm.reminder import REMINDER_TOOL, REMINDER_TOOL_NAME, ReminderOutcome
from gptbot.llm.search import SEARCH_TOOL, ToolCall, textual_call, textual_search
from tests.unit.test_reminder_tool import Setter, asks_several, buffered
from tests.unit.test_search_chain import (
    CHAIN,
    ENDPOINT,
    MESSAGES,
    SEARCH,
    answer,
    body_of,
    data,
    last_turn,
    no_sleep,
    sse,
    texts,
)

TOOLS = frozenset({"tools/primary"})
CHANGES = "**2026.11.30**\n- /changelog lists what changed."


class Reader:
    def __init__(self, text: str | Exception = CHANGES) -> None:
        self.text = text
        self.topics: list[str] = []

    def __call__(self, topic: str) -> str:
        self.topics.append(topic)
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


def call(arguments: str) -> ToolCall:
    return ToolCall(id="c", name=CHANGELOG_TOOL_NAME, arguments=arguments)


def asks_changelog(topic: str | None = "polls") -> httpx.Response:
    arguments = json.dumps({} if topic is None else {"topic": topic})
    fragment = {
        "index": 0,
        "id": "call_c",
        "type": "function",
        "function": {"name": CHANGELOG_TOOL_NAME, "arguments": arguments},
    }
    return sse(
        data({"model": "tools/primary", "choices": [{"delta": {"tool_calls": [fragment]}}]}),
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 10, "cost": 0.003},
            }
        ),
        "data: [DONE]",
    )


def chain_with(reader: Reader, *, search: bool = True) -> ModelChain:
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
        answer_history_tokens=0,
    )
    if search:
        chain = chain.with_search(SEARCH, TOOLS)
    return chain.with_changelog(reader, TOOLS)


async def drain(chain: ModelChain) -> list[object]:
    return [event async for event in chain.stream(MESSAGES)]


class TestTheFunction:
    def test_it_names_no_command_and_no_mechanism(self) -> None:
        """The changelog body names commands, the owner's choice; this module does not."""
        texts_ = [
            str(CHANGELOG_TOOL["function"]["description"]),
            json.dumps(CHANGELOG_TOOL["function"]["parameters"]),
            tool.read_block(""),
            tool.unread_block(),
        ]
        for text in texts_:
            assert "/" not in text, text[:60]
            assert "remember" not in text.lower()

    def test_its_notes_are_bot_notes(self) -> None:
        """A member typing one is turned round-bracketed (chat/defuse.py)."""
        assert defuse(tool.read_block("x")).startswith("(")
        assert defuse(tool.unread_block()).startswith("(")

    @pytest.mark.parametrize(
        ("arguments", "topic"),
        [
            ('{"topic": "polls"}', "polls"),
            ('{"topic": "  polls\\n and  dice "}', "polls and dice"),
            ("{}", ""),
            ("", ""),
            ("not json", ""),
            ('{"topic": 3}', ""),
            ("[1]", ""),
        ],
    )
    def test_a_call_is_answered_whatever_it_carries(self, arguments: str, topic: str) -> None:
        assert changelog_topic([call(arguments)]) == topic

    def test_no_call_is_none(self) -> None:
        assert changelog_topic([ToolCall(id="c", name="web_search", arguments="{}")]) is None

    def test_a_long_topic_is_clipped(self) -> None:
        found = changelog_topic([call(json.dumps({"topic": "x" * 999}))])
        assert found is not None and len(found) == tool.MAX_TOPIC_CHARS

    def test_the_search_module_knows_it_by_the_same_name(self) -> None:
        """search.py cannot import llm/changelog.py, which imports it."""
        assert search_module._ARGUMENTS[CHANGELOG_TOOL_NAME] == "topic"  # noqa: SLF001
        assert CHANGELOG_TOOL_NAME in search_module._TEXTUAL_HEADS  # noqa: SLF001

    def test_it_never_brings_claudes_server_tools(self) -> None:
        """Offered on nearly every turn, like set_reminder: fetch and code would ride along."""
        assert not carries_server_tools([CHANGELOG_TOOL_NAME])
        assert not carries_server_tools([CHANGELOG_TOOL_NAME, REMINDER_TOOL_NAME])
        assert carries_server_tools([CHANGELOG_TOOL_NAME, "web_search"])

    def test_nor_does_the_chain_say_it_does(self) -> None:
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
        ).with_changelog(Reader(), TOOLS)
        assert chain.offers_tools
        assert not chain.carries_server_tools


class TestWrittenOut:
    @pytest.mark.parametrize(
        ("text", "topic"),
        [
            ("call:read_changelog{topic:polls}", "polls"),
            ('{[read_changelog: "polls"]}', "polls"),
            ("call:read_changelog{}", ""),
            ("read_changelog()", ""),
        ],
    )
    def test_it_is_still_a_call(self, text: str, topic: str) -> None:
        found = textual_call(text)
        assert found is not None and found.name == CHANGELOG_TOOL_NAME
        assert json.loads(found.arguments) == {"topic": topic}

    def test_with_no_topic_it_is_still_not_none(self) -> None:
        """/compare, /catchup and /wrapped test this against None, never for truth."""
        assert textual_search("call:read_changelog{}") == ""

    def test_a_search_with_no_query_is_still_nothing(self) -> None:
        assert textual_call("call:web_search{}") is None
        assert textual_call("search_history()") is None

    def test_a_sentence_about_it_is_an_answer(self) -> None:
        assert textual_call("read_changelog is how I know") is None
        assert not search_module.might_be_textual_search("read_changelog is how I know")


class TestTheRoundTrip:
    @respx.mock
    async def test_offered_read_and_answered_lean_with_the_note(self) -> None:
        reader = Reader()
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_changelog("polls"), answer("Polls came in last week.")]

        events = await drain(chain_with(reader))

        assert texts(events) == ["Polls came in last week."]
        assert reader.topics == ["polls"]
        assert body_of(route.calls[0])["tools"] == [SEARCH_TOOL, CHANGELOG_TOOL]
        assert "tools" not in body_of(route.calls[1])
        assert tool.read_block(CHANGES) in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_between_search_history_and_set_reminder(self) -> None:
        async def nothing(request: object) -> str | None:
            return None

        route = respx.post(ENDPOINT).mock(return_value=answer("hi"))
        chain = (
            chain_with(Reader())
            .with_history(nothing, TOOLS)
            .with_reminders(Setter(ReminderOutcome()), TOOLS)
        )

        await drain(chain)

        assert body_of(route.calls[0])["tools"] == [
            SEARCH_TOOL,
            HISTORY_TOOL,
            CHANGELOG_TOOL,
            REMINDER_TOOL,
        ]

    @respx.mock
    async def test_a_call_with_no_topic_is_still_read(self) -> None:
        reader = Reader()
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_changelog(None), answer("Lots.")]

        await drain(chain_with(reader))

        assert reader.topics == [""]

    @respx.mock
    async def test_a_reader_that_raises_is_an_answer_saying_it_cannot_check(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_changelog(), answer("I can't check right now.")]

        events = await drain(chain_with(Reader(RuntimeError("boom"))))

        assert texts(events) == ["I can't check right now."]
        assert tool.unread_block() in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_beside_a_reminder_the_reminder_wins(self) -> None:
        reader = Reader()
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_several(
                (CHANGELOG_TOOL_NAME, {"topic": "reminders"}),
                (REMINDER_TOOL_NAME, {"request": "tomorrow at 9 to call mum"}),
            ),
            answer("Set."),
        ]

        await drain(chain_with(reader).with_reminders(setter, TOOLS))

        assert reader.topics == []
        assert setter.requests == ["tomorrow at 9 to call mum"]

    @respx.mock
    async def test_beside_a_search_the_first_called_wins(self) -> None:
        reader = Reader()
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_several(
                (CHANGELOG_TOOL_NAME, {"topic": "search"}),
                ("web_search", {"query": "f1 winner"}),
            ),
            answer("Search came in a while ago."),
        ]

        await drain(chain_with(reader))

        assert reader.topics == ["search"]
        assert len(route.calls) == 2

    @respx.mock
    async def test_written_out_in_a_stream_it_is_held_and_run(self) -> None:
        reader = Reader()
        route = respx.post(ENDPOINT)
        route.side_effect = [answer("call:read_changelog{}"), answer("Here is what is new.")]

        events = await drain(chain_with(reader, search=False))

        assert texts(events) == ["Here is what is new."]
        assert reader.topics == [""]

    @respx.mock
    async def test_buffered_too(self) -> None:
        reader = Reader()
        route = respx.post(ENDPOINT)
        route.side_effect = [
            buffered(
                None,
                calls=[
                    {
                        "id": "c",
                        "type": "function",
                        "function": {
                            "name": CHANGELOG_TOOL_NAME,
                            "arguments": json.dumps({"topic": "polls"}),
                        },
                    }
                ],
            ),
            buffered("Polls are new."),
        ]

        completion = await chain_with(reader).complete(MESSAGES)

        assert completion.text == "Polls are new."
        assert reader.topics == ["polls"]
        assert "tools" not in body_of(route.calls[1])

    @respx.mock
    async def test_a_model_that_cannot_call_tools_is_not_offered_it(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer("hi"))
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["free/one"],
            max_tokens=2048,
            sleep=no_sleep,
        ).with_changelog(Reader(), TOOLS)

        await drain(chain)

        assert "tools" not in body_of(route.calls[0])

    def test_a_check_never_offers_it(self) -> None:
        shared = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
        )
        turn = shared.with_changelog(Reader(), frozenset(CHAIN))
        assert not turn.checked_by("tools/primary", effort="low", max_tokens=600).offers_tools
