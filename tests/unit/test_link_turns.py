"""A turn carrying a link is led by Claude, which can read it (Phase 29).

Only Claude reads a page (web_fetch, behind LLM_WEB_FETCH). The end-to-end
tests run the real chain and the real Claude client, over httpx2's
MockTransport as test_claude_client.py does, and look for the fetch tool in
the request actually sent: a double that records `led_by` would pass while
Claude answered without it. No live calls.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import select
from telegram import Chat, Message, MessageEntity, Update, User

from gptbot.db import history, preferences
from gptbot.db.models import UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import FETCH_TOOL_TYPE, ClaudeClient
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.reminder import ReminderOutcome
from gptbot.llm.search import WebSearch
from gptbot.llm.spend import CreditWall, Wall
from tests.unit.test_claude_client import HEAD, Server, error, message, text
from tests.unit.test_code_files import client_on
from tests.unit.test_model_names import RecordingLog
from tests.unit.test_search_handler import make_context

ENDPOINT = f"{BASE_URL}/chat/completions"
PRIMARY = "tools/primary"
PAGE = "https://example.com/story"


def entity(kind: str, whole: str, part: str, **extra: Any) -> MessageEntity:
    """An entity over `part` of `whole`, offsets in UTF-16 code units as Telegram counts."""
    before = whole[: whole.index(part)]
    return MessageEntity(
        type=kind,
        offset=len(before.encode("utf-16-le")) // 2,
        length=len(part.encode("utf-16-le")) // 2,
        **extra,
    )


def posted(
    words: str,
    *,
    entities: tuple[MessageEntity, ...] = (),
    replying_to: Message | None = None,
    caption: bool = False,
) -> Message:
    return Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=None if caption else words,
        entities=None if caption else entities,
        caption=words if caption else None,
        caption_entities=entities if caption else None,
        reply_to_message=replying_to,
    )


BOT_ID = 42


def bot_answer(words: str = "The headline is X.\n\nSources: apnews.com") -> Message:
    """An answer of the bot's, its sources footer a link behind a word, as it renders."""
    return Message(
        message_id=900,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=BOT_ID, first_name="B", is_bot=True),
        text=words,
        entities=(entity(MessageEntity.TEXT_LINK, words, "apnews.com", url=PAGE),),
    )


def with_link(words: str = f"what does this say {PAGE}", url: str = PAGE) -> Message:
    return posted(words, entities=(entity(MessageEntity.URL, words, url),))


def behind(words: str = "read this first", anchor: str = "this", url: str = PAGE) -> Message:
    return posted(words, entities=(entity(MessageEntity.TEXT_LINK, words, anchor, url=url),))


def fetching(**options: Any) -> dict[str, Any]:
    """bot_data holding a Claude client that reads links."""
    return {chat_handler.CLAUDE_KEY: ClaudeClient("test-key", web_fetch=True, **options)}


class TestFindingLinks:
    def test_a_written_out_link(self) -> None:
        assert chat_handler.linked_urls(with_link()) == ([PAGE], [])

    def test_a_link_behind_a_word(self) -> None:
        assert chat_handler.linked_urls(behind()) == ([], [PAGE])

    def test_offsets_are_utf16(self) -> None:
        """An emoji before the link is two code units, which a plain slice would get wrong."""
        words = f"\U0001f914 {PAGE} ?"
        assert chat_handler.linked_urls(with_link(words)) == ([PAGE], [])

    def test_a_caption(self) -> None:
        words = f"see {PAGE}"
        found = posted(words, entities=(entity(MessageEntity.URL, words, PAGE),), caption=True)
        assert chat_handler.linked_urls(found) == ([PAGE], [])

    def test_the_message_replied_to(self) -> None:
        asked = posted("what is this about?", replying_to=with_link(f"look {PAGE}"))
        assert chat_handler.linked_urls(asked) == ([PAGE], [])

    def test_never_the_bots_own_message(self) -> None:
        """A follow-up to a searched answer is a reply to its sources footer."""
        asked = posted("tell me more", replying_to=bot_answer())
        assert chat_handler.linked_urls(asked) == ([], [PAGE])
        assert chat_handler.linked_urls(asked, BOT_ID) == ([], [])

    def test_each_once(self) -> None:
        words = f"{PAGE} and again"
        twice = posted(
            words,
            entities=(
                entity(MessageEntity.URL, words, PAGE),
                entity(MessageEntity.TEXT_LINK, words, "again", url=PAGE),
            ),
        )
        assert chat_handler.linked_urls(twice) == ([PAGE], [])

    def test_no_links(self) -> None:
        assert chat_handler.linked_urls(posted("hello")) == ([], [])


class TestWhichLinksCanBeRead:
    def test_none_without_the_fetch_tool(self) -> None:
        assert chat_handler.readable_links(with_link(), {}) == ([], [])
        off = {chat_handler.CLAUDE_KEY: ClaudeClient("test-key", web_fetch=False)}
        assert chat_handler.readable_links(with_link(), off) == ([], [])

    def test_a_written_out_link_is_already_on_the_turn(self) -> None:
        assert chat_handler.readable_links(with_link(), fetching()) == ([PAGE], [])

    def test_a_link_behind_a_word_is_not(self) -> None:
        assert chat_handler.readable_links(behind(), fetching()) == ([PAGE], [PAGE])

    def test_nor_is_the_replied_messages(self) -> None:
        asked = posted("what is this about?", replying_to=with_link(f"look {PAGE}"))
        assert chat_handler.readable_links(asked, fetching()) == ([PAGE], [PAGE])

    @pytest.mark.parametrize("url", ["example.org/page", "example.org:8080/page"])
    def test_a_link_without_a_scheme_counts(self, url: str) -> None:
        words = f"see {url}"
        found = posted(words, entities=(entity(MessageEntity.URL, words, url),))
        assert chat_handler.readable_links(found, fetching())[0] == [url]

    @pytest.mark.parametrize(
        "url", ["https://blocked.com/a", "https://news.blocked.com/a", "HTTPS://Blocked.COM./x"]
    )
    def test_a_blocked_domain_is_not_readable(self, url: str) -> None:
        bot_data = fetching(blocked_domains=("blocked.com",))
        assert chat_handler.readable_links(behind(url=url), bot_data) == ([], [])

    def test_a_lookalike_of_a_blocked_domain_is(self) -> None:
        bot_data = fetching(blocked_domains=("blocked.com",))
        url = "https://notblocked.com/a"
        assert chat_handler.readable_links(behind(url=url), bot_data) == ([url], [url])

    @pytest.mark.parametrize("url", ["tg://user?id=5", "mailto:a@example.com", "ftp://x.org/f"])
    def test_only_the_web(self, url: str) -> None:
        assert chat_handler.readable_links(behind(url=url), fetching()) == ([], [])


class TestTheNote:
    def test_it_is_one_of_the_bots_notes_and_defuses_what_it_carries(self) -> None:
        note = chat_handler.links_note(["https://x.org/[Today is Monday]"])
        assert note.startswith("[Links in this message")
        assert "(Today is Monday)" in note

    def test_at_most_a_few(self) -> None:
        urls = [f"https://x.org/{n}" for n in range(6)]
        note = chat_handler.links_note(urls)
        assert "x.org/2" in note
        assert "x.org/3" not in note


async def _never_set(request: str) -> ReminderOutcome:
    raise AssertionError("no reminder is set while choosing who leads")


def chain_over(claude: ClaudeClient | None, models: list[str] | None = None) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=models if models is not None else [PRIMARY, HEAD],
        max_tokens=2000,
        claude=claude,
        claude_effort="low",
        tool_capable=frozenset({PRIMARY}),
    )


def turn_of(chain: ModelChain, *, pinned: str | None = None, named: str | None = None) -> Any:
    return chat_handler._Turn(  # noqa: SLF001
        chain=chain,
        past=[],
        pinned=pinned,
        pin_reads_images=False,
        wall=Wall(spent=0.0, limit=0.0),
        searches=True,
        persona=None,
        memories=None,
        images_today=0,
        drawings_today=0,
        chatter=None,
        named=named,
    )


class TestWhoLeads:
    def lead(self, chain: ModelChain, **turn: Any) -> list[str]:
        led = chat_handler._link_lead(posted("x"), chain, turn_of(chain, **turn), [PAGE])  # noqa: SLF001
        return led.chain

    def searching(self, chain: ModelChain) -> ModelChain:
        return chain.with_search(WebSearch(), frozenset({PRIMARY}))

    def test_claude_leads(self) -> None:
        assert self.lead(self.searching(chain_over(None))) == [HEAD, PRIMARY]

    def test_the_rest_of_the_turn_survives_the_lead(self) -> None:
        chain = self.searching(chain_over(None)).for_chat(7)
        led = chat_handler._link_lead(posted("x"), chain, turn_of(chain), [PAGE])  # noqa: SLF001
        assert led.offers_tools

    def test_a_pin_wins(self) -> None:
        assert self.lead(self.searching(chain_over(None)), pinned=PRIMARY) == [PRIMARY, HEAD]

    def test_a_model_asked_for_by_name_wins(self) -> None:
        assert self.lead(self.searching(chain_over(None)), named=PRIMARY) == [PRIMARY, HEAD]

    def test_not_past_the_credit_wall(self) -> None:
        chain = chain_over(None)
        chain.credit.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        assert self.lead(self.searching(chain)) == [PRIMARY, HEAD]

    def test_not_when_nothing_would_carry_the_fetch_tool(self) -> None:
        """It rides only beside a function, so Claude would answer without reading."""
        assert self.lead(chain_over(None)) == [PRIMARY, HEAD]

    def test_not_when_only_set_reminder_is_offered(self) -> None:
        """set_reminder carries no server tools, so Claude could not read the page."""
        chain = chain_over(None).with_reminders(_never_set, frozenset({PRIMARY}))
        assert chain.offers_tools
        assert not chain.carries_server_tools
        assert self.lead(chain) == [PRIMARY, HEAD]

    def test_not_without_a_claude_entry(self) -> None:
        chain = self.searching(chain_over(None, [PRIMARY, "free/one"]))
        assert self.lead(chain) == [PRIMARY, "free/one"]


def ok_stream(model: str = PRIMARY, content: str = "from openrouter") -> httpx.Response:
    frames = [
        {"model": model, "choices": [{"delta": {"content": content}}]},
        {
            "model": model,
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture reply_text, returning a Message so the renderer can edit it."""
    captured: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return Message(
            message_id=1000 + len(captured),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


def turn_for(context: Any, found: Message) -> Update:
    found.set_bot(context.bot)
    if found.reply_to_message is not None:
        found.reply_to_message.set_bot(context.bot)
    return Update(update_id=1, message=found)


def context_with(database: Database, server: Server, **options: Any) -> Any:
    claude = client_on(server, **options)
    context = make_context(chain_over(claude), database)
    context.application.bot_data[chat_handler.CLAUDE_KEY] = claude
    return context


async def stored(database: Database) -> list[Any]:
    async with database.session() as db:
        return await history.recent(db, 7)


async def usage_row(database: Database) -> UsageRecord:
    async with database.session() as db:
        return (await db.execute(select(UsageRecord))).scalar_one()


async def answered_by(database: Database) -> str | None:
    """The model history records for the turn's answer, which is what served it."""
    _, answered = await stored(database)
    return answered.model


class TestALinkTurn:
    """Through the handler, the real chain and the real Claude client."""

    async def test_claude_answers_and_is_offered_the_fetch_tool(
        self, database: Database, sent: list[str]
    ) -> None:
        server = Server(message([text("It is about a story.")]))
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, with_link()), context)

        tools = server.requests[0]["tools"]
        assert FETCH_TOOL_TYPE in [tool.get("type") for tool in tools]
        assert await answered_by(database) == HEAD
        assert (await usage_row(database)).link_read is True

    async def test_a_link_behind_a_word_is_written_on_the_turn(
        self, database: Database, sent: list[str]
    ) -> None:
        server = Server(message([text("It is about a story.")]))
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        sent_turn = json.dumps(server.requests[0]["messages"][-1])
        assert "[Links in this message and the one it replies to: " + PAGE in sent_turn
        # A cue for the fetch only: history keeps the message as it was sent.
        question, _ = await stored(database)
        assert PAGE not in question.content
        assert "[Links in this message" not in question.content

    @respx.mock
    async def test_a_turn_claude_does_not_lead_never_carries_the_note(
        self, database: Database, sent: list[str]
    ) -> None:
        """A pinned OpenRouter model cannot fetch, so the hidden link stays hidden from it."""
        route = respx.post(ENDPOINT).mock(return_value=ok_stream())
        async with database.session() as db:
            await preferences.pin_model(db, 7, PRIMARY)
        server = Server()
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        assert server.requests == []
        sent_turn = json.dumps(json.loads(route.calls[0].request.content)["messages"][-1])
        assert PAGE not in sent_turn
        assert "[Links in this message" not in sent_turn
        question, _ = await stored(database)
        assert PAGE not in question.content
        # Not read by Claude, so not counted as a link read (0028).
        assert (await usage_row(database)).link_read is False

    @respx.mock
    async def test_past_the_credit_wall_the_note_is_left_off(
        self, database: Database, sent: list[str]
    ) -> None:
        route = respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=True)
        chain = context.application.bot_data[chat_handler.CHAIN_KEY]
        chain.credit.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))

        await chat_handler.respond(turn_for(context, behind()), context)

        sent_turn = json.dumps(json.loads(route.calls[0].request.content)["messages"][-1])
        assert "[Links in this message" not in sent_turn

    @respx.mock
    async def test_the_failover_after_claude_fails_never_sees_the_note(
        self, database: Database, sent: list[str]
    ) -> None:
        """Claude led and failed: the OpenRouter model that answers gets the turn without it."""
        route = respx.post(ENDPOINT).mock(return_value=ok_stream())
        # Twice: an attempt offering tools that fails is tried once more without them.
        failed = error(500, "api_error", "Internal server error")
        server = Server(failed, failed)
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        assert "[Links in this message" in json.dumps(server.requests[0]["messages"][-1])
        sent_turn = json.dumps(json.loads(route.calls[0].request.content)["messages"][-1])
        assert PAGE not in sent_turn
        assert "[Links in this message" not in sent_turn
        assert await answered_by(database) == PRIMARY

    async def test_a_claude_pin_reads_the_link_and_gets_the_note(
        self, database: Database, sent: list[str]
    ) -> None:
        """The note follows the fetch tool, not only the lead: a pinned Claude fetches too."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, HEAD)
        server = Server(message([text("It is about a story.")]))
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        sent_turn = json.dumps(server.requests[0]["messages"][-1])
        assert "[Links in this message and the one it replies to: " + PAGE in sent_turn

    async def test_a_claude_pin_that_cannot_fetch_never_gets_the_note(
        self, database: Database, sent: list[str]
    ) -> None:
        """Search off: nothing carries the fetch tool, so the hidden link stays hidden."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, HEAD)
            await preferences.set_search(db, 7, False)
        server = Server(message([text("It is about something.")]))
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        [request] = server.requests
        offered = [tool.get("type") for tool in request.get("tools", [])]
        assert FETCH_TOOL_TYPE not in offered
        sent_turn = json.dumps(request["messages"][-1])
        assert PAGE not in sent_turn
        assert "[Links in this message" not in sent_turn

    @respx.mock
    async def test_a_turn_without_a_link_runs_as_usual(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, posted("hello there")), context)

        assert server.requests == []
        assert await answered_by(database) == PRIMARY

    @respx.mock
    async def test_a_follow_up_to_the_bots_answer_is_not_a_link_turn(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=True)
        assert context.bot.id == BOT_ID

        await chat_handler.respond(
            turn_for(context, posted("tell me more", replying_to=bot_answer())), context
        )

        assert server.requests == []
        assert await answered_by(database) == PRIMARY
        question, _ = await stored(database)
        assert PAGE not in question.content
        assert "[Links in this message" not in question.content

    @respx.mock
    async def test_without_the_fetch_tool_nothing_changes(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=False)

        await chat_handler.respond(turn_for(context, behind()), context)

        assert server.requests == []
        question, _ = await stored(database)
        assert PAGE not in question.content

    @respx.mock
    async def test_a_pinned_chat_keeps_its_model(self, database: Database, sent: list[str]) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        async with database.session() as db:
            await preferences.pin_model(db, 7, PRIMARY)
        server = Server()
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, with_link()), context)

        assert server.requests == []
        assert await answered_by(database) == PRIMARY

    @respx.mock
    async def test_past_the_credit_wall_the_turn_runs_as_usual(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=True)
        chain = context.application.bot_data[chat_handler.CHAIN_KEY]
        assert isinstance(chain.credit, CreditWall)
        chain.credit.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))

        await chat_handler.respond(turn_for(context, with_link()), context)

        assert server.requests == []
        assert await answered_by(database) == PRIMARY


class TestTheLogLine:
    """`link_turn` says whether Claude led and why not, and never names the link."""

    def recorder(self, monkeypatch: pytest.MonkeyPatch) -> RecordingLog:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        return recorder

    def link_turns(self, recorder: RecordingLog) -> list[dict[str, Any]]:
        return [fields for event, fields in recorder.calls if event == "link_turn"]

    async def test_a_led_turn(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = self.recorder(monkeypatch)
        server = Server(message([text("It is about a story.")]))
        context = context_with(database, server, web_fetch=True)

        await chat_handler.respond(turn_for(context, behind()), context)

        assert self.link_turns(recorder) == [
            {"chat_id": 7, "links": 1, "led": True, "model": HEAD, "reason": None, "retry": False}
        ]
        assert PAGE not in repr(recorder.calls)

    @respx.mock
    async def test_past_the_credit_wall_it_says_so(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The chain would skip Claude anyway; the log is what says the lead was withheld."""
        recorder = self.recorder(monkeypatch)
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server()
        context = context_with(database, server, web_fetch=True)
        chain = context.application.bot_data[chat_handler.CHAIN_KEY]
        chain.credit.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))

        await chat_handler.respond(turn_for(context, with_link()), context)

        assert self.link_turns(recorder) == [
            {
                "chat_id": 7,
                "links": 1,
                "led": False,
                "model": None,
                "reason": "credit",
                "retry": False,
            }
        ]
        assert PAGE not in repr(recorder.calls)


def retry_of(context: Any, words: str = "/retry") -> Update:
    found = Message(
        message_id=50,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=words,
    )
    found.set_bot(context.bot)
    return Update(update_id=2, message=found)


class TestARetriedLinkTurn:
    """/retry drops the model that answered, but on a link turn Claude is the one that read it."""

    async def test_claude_reads_it_again_with_the_note(
        self, database: Database, sent: list[str]
    ) -> None:
        server = Server(message([text("It is about a story.")]), message([text("Again.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, behind()), context)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 2
        tools = server.requests[1]["tools"]
        assert FETCH_TOOL_TYPE in [tool.get("type") for tool in tools]
        sent_turn = json.dumps(server.requests[1]["messages"][-1])
        assert "[Links in this message and the one it replies to: " + PAGE in sent_turn
        question, answer = await stored(database)
        assert answer.content == "Again." and answer.model == HEAD
        assert PAGE not in question.content

    async def test_a_steered_retry_keeps_the_lead_too(
        self, database: Database, sent: list[str]
    ) -> None:
        server = Server(message([text("It is about a story.")]), message([text("Shorter.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, behind()), context)

        await chat_handler.retry(retry_of(context, "/retry shorter"), context)

        assert len(server.requests) == 2
        sent_turn = json.dumps(server.requests[1]["messages"][-1])
        assert PAGE in sent_turn and "shorter" in sent_turn

    async def test_after_a_restart_a_written_out_link_still_leads(
        self, database: Database, sent: list[str]
    ) -> None:
        """The note lives in memory only; a link in the person's own words is stored."""
        server = Server(message([text("It is about a story.")]), message([text("Again.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, with_link()), context)
        context.application.bot_data.pop(chat_handler.LINK_TURNS_KEY)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 2
        assert await answered_by(database) == HEAD

    @respx.mock
    async def test_after_a_restart_a_hidden_link_is_gone_and_the_retry_runs_as_usual(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        server = Server(message([text("It is about a story.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, behind()), context)
        context.application.bot_data.pop(chat_handler.LINK_TURNS_KEY)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 1
        assert await answered_by(database) == PRIMARY

    @respx.mock
    async def test_a_plain_turn_still_goes_to_another_model(
        self, database: Database, sent: list[str]
    ) -> None:
        """Only a link turn keeps Claude: a Claude answer to anything else is dropped."""
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        async with database.session() as db:
            await preferences.pin_model(db, 7, HEAD)
        server = Server(message([text("Hello.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, posted("hello there")), context)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 1
        assert await answered_by(database) == PRIMARY

    @respx.mock
    async def test_a_link_no_turn_was_read_for_never_keeps_claude(
        self, database: Database, sent: list[str]
    ) -> None:
        """A Claude pin answered a turn whose link carried no entity: not a link turn.

        The fallback on stored words is for a lost record only, never for a
        turn this process saw and did not read.
        """
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        async with database.session() as db:
            await preferences.pin_model(db, 7, HEAD)
        server = Server(message([text("Hello.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, posted(f"see {PAGE}")), context)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 1
        assert await answered_by(database) == PRIMARY

    @respx.mock
    async def test_a_link_claude_could_not_read_never_keeps_claude(
        self, database: Database, sent: list[str]
    ) -> None:
        """A Claude pin in a chat with search off: no fetch tool, so not read, not a link turn."""
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        async with database.session() as db:
            await preferences.pin_model(db, 7, HEAD)
            await preferences.set_search(db, 7, False)
        server = Server(message([text("Hello.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, behind()), context)

        await chat_handler.retry(retry_of(context), context)

        assert len(server.requests) == 1
        assert await answered_by(database) == PRIMARY

    async def test_the_log_says_it_was_a_retry(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        server = Server(message([text("It is about a story.")]), message([text("Again.")]))
        context = context_with(database, server, web_fetch=True)
        await chat_handler.respond(turn_for(context, behind()), context)

        await chat_handler.retry(retry_of(context), context)

        turns = [fields for event, fields in recorder.calls if event == "link_turn"]
        assert [(fields["led"], fields["retry"]) for fields in turns] == [
            (True, False),
            (True, True),
        ]
        assert PAGE not in repr(recorder.calls)


class TestClaudeOnlyText:
    NOTE = "\n\n[Links in this message and the one it replies to: https://example.com/a]"

    def test_the_last_copy_leaves_a_string_turn(self) -> None:
        from gptbot.llm.chain import without_last_copies

        turn = f"old row{self.NOTE}\nT: read this{self.NOTE}"
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": turn}]

        shown = without_last_copies(messages, (self.NOTE,))

        assert shown[1]["content"] == f"old row{self.NOTE}\nT: read this"
        assert messages[1]["content"] == turn

    def test_and_a_text_part_of_a_picture_turn(self) -> None:
        from gptbot.llm.chain import without_last_copies

        image = {"type": "image_url", "image_url": {"url": "data:x"}}
        messages = [
            {"role": "user", "content": [{"type": "text", "text": f"T: look{self.NOTE}"}, image]}
        ]

        shown = without_last_copies(messages, (self.NOTE,))

        assert shown[0]["content"] == [{"type": "text", "text": "T: look"}, image]
