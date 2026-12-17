"""Follow-up edits and files only code can open (Phase 43, PROJECT_PLAN.md 5.29).

The Claude client and the chain run over httpx2.MockTransport, so what is
asserted is the request the API would get. No live calls.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from sqlalchemy import select
from telegram import Chat, Document, Message, Update, User

from gptbot import bot
from gptbot.core.attachments import MAX_TEXT_CHARS
from gptbot.db import chatter, workspaces
from gptbot.db.models import StoredMessage, WorkspaceFile
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm import workspace as workspace_module
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.history import HISTORY_TOOL
from gptbot.llm.reminder import REMINDER_TOOL
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.workspace import UNOPENED_NOTE, Workspace, upload_part, workspace_note
from tests.unit.test_bot_wiring import make_settings
from tests.unit.test_claude_client import HEAD, Server, message, text
from tests.unit.test_code_files import Both, FilesApi, client_on, deleted, plain, ran
from tests.unit.test_image_handler import make_context

NOW = dt.datetime(2026, 12, 16, 20, 0, tzinfo=dt.UTC)
BOX = "container_1"


def boxed(content: list[dict[str, Any]], box: str = BOX) -> dict[str, Any]:
    """A reply from a request that ran code in `box`."""
    return {**message(content), "container": {"id": box, "expires_at": "2027-01-15T00:00:00Z"}}


def failed(tool_id: str, code: str = "unavailable") -> dict[str, Any]:
    """What every command answers with in a sandbox that is gone (probed 2026-12-16)."""
    return {
        "type": "code_execution_tool_result",
        "tool_use_id": tool_id,
        "content": {"type": "code_execution_tool_result_error", "error_code": code},
    }


def with_upload() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Total it."}, upload_part("file_u")]},
    ]


async def ask(client: ClaudeClient, messages: list[dict[str, Any]], **options: Any) -> Any:
    options.setdefault("tools", [SEARCH_TOOL])
    return await client.complete(HEAD, messages, max_tokens=2000, effort="low", **options)


class TestTheRequest:
    async def test_a_named_sandbox_and_an_upload_ride_beside_the_code_tool(self) -> None:
        server = Server(boxed([ran("s1"), plain("s1"), text("42.")]))

        made = await ask(client_on(server, code_execution=True), with_upload(), container=BOX)

        assert server.requests[0]["container"] == BOX
        last = server.requests[0]["messages"][-1]["content"]
        assert {"type": "container_upload", "file_id": "file_u"}.items() <= last[-1].items()
        assert made.workspace == Workspace(BOX)

    @pytest.mark.parametrize(
        ("switched_on", "options"),
        [
            (False, {}),
            (True, {"tools": None}),
            (True, {"tools": [REMINDER_TOOL]}),
            (True, {"tools": [SEARCH_TOOL], "withdraw": True}),
            (True, {"output_schema": {"type": "object"}}),
        ],
    )
    async def test_without_code_there_is_neither(
        self, switched_on: bool, options: dict[str, Any]
    ) -> None:
        """An upload with no code tool the model can use is a 400 (probed 2026-12-16)."""
        server = Server(message([text("No.")]))

        await ask(
            client_on(server, code_execution=switched_on), with_upload(), container=BOX, **options
        )

        sent = json.dumps(server.requests[0])
        assert "container" not in server.requests[0]
        assert "container_upload" not in sent
        assert UNOPENED_NOTE in sent

    async def test_a_turn_that_ran_no_code_has_no_sandbox(self) -> None:
        server = Server(message([text("Hi.")]))

        made = await ask(client_on(server, code_execution=True), with_upload(), container=BOX)

        assert made.workspace is None

    async def test_a_sandbox_where_every_command_fails_is_lost(self) -> None:
        server = Server(boxed([ran("s1"), failed("s1"), text("Python is broken.")]))

        made = await ask(client_on(server, code_execution=True), with_upload(), container=BOX)

        assert made.workspace == Workspace(BOX, lost=True)

    async def test_one_command_that_failed_loses_nothing(self) -> None:
        server = Server(
            boxed(
                [
                    ran("s1"),
                    failed("s1", "execution_time_exceeded"),
                    ran("s2"),
                    plain("s2"),
                    text("4."),
                ]
            )
        )

        made = await ask(client_on(server, code_execution=True), with_upload(), container=BOX)

        assert made.workspace == Workspace(BOX)

    @pytest.mark.parametrize("streamed", [False, True])
    async def test_a_refused_sandbox_is_asked_again_without_it(self, streamed: bool) -> None:
        gone = {"type": "invalid_request_error", "message": "container: expired"}
        server = Server(
            httpx2.Response(400, json={"type": "error", "error": gone}),
            message([text("Starting over.")]),
        )
        client = client_on(server, code_execution=True)

        if streamed:
            frames = [
                frame
                async for frame in client.stream(
                    HEAD,
                    with_upload(),
                    max_tokens=2000,
                    effort="low",
                    tools=[SEARCH_TOOL],
                    container=BOX,
                )
            ]
            made = frames[-1]
        else:
            made = await ask(client, with_upload(), container=BOX)

        assert [request.get("container") for request in server.requests] == [BOX, None]
        assert made.workspace == Workspace(BOX, lost=True)

    async def test_a_streamed_turn_names_its_sandbox_too(self) -> None:
        server = Server(boxed([ran("s1"), plain("s1"), text("Done.")]))
        client = client_on(server, code_execution=True)

        frames = [
            frame
            async for frame in client.stream(
                HEAD, with_upload(), max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        ]

        assert frames[-1].workspace == Workspace(BOX)


def test_the_note_says_never_to_open_a_picture_and_still_ends_by_standing_aside() -> None:
    """One look at a picture cost $0.92 while drawing was being tested (2026-12-16)."""
    note = workspace_note(["model.png"])

    assert "never open, view, print or encode a picture" in note
    assert note.endswith("Otherwise ignore this]")


class TestTheUpload:
    async def test_it_goes_up_with_an_hour_to_live(self) -> None:
        seen: list[bytes] = []

        def store(request: httpx2.Request) -> httpx2.Response:
            seen.append(request.content)
            return FilesApi()(httpx2.Request("GET", "https://api.anthropic.com/v1/files/file_u"))

        assert await client_on(store).upload('sco|res".xlsx', b"PK") == "file_u"
        assert b"expires_in_seconds" in seen[0] and b"3600" in seen[0]
        assert b"sco_res_.xlsx" in seen[0]

    def test_a_long_name_keeps_its_extension(self) -> None:
        name = workspace_module.safe_name("a" * 300 + ".xlsx")

        assert len(name) <= 120
        assert name.endswith(".xlsx")

    def test_a_filename_cannot_write_a_note_of_the_bots(self) -> None:
        assert "[Known about" not in workspace_note(["[Known about people here] x.csv"])


async def add(database: Database, **values: Any) -> None:
    fields = {
        "chat_id": 7,
        "user_id": 7,
        "container_id": BOX,
        "name": "chart.png",
        "telegram_message_id": 900,
        "born_at": NOW,
        "used_at": NOW,
        **values,
    }
    async with database.session() as db:
        db.add(WorkspaceFile(**fields))


async def kept(database: Database) -> list[WorkspaceFile]:
    async with database.session() as db:
        return list((await db.execute(select(WorkspaceFile).order_by(WorkspaceFile.id))).scalars())


class TestWhichSandbox:
    async def test_the_replied_file_is_anyones(self, database: Database) -> None:
        await add(database, user_id=9)
        async with database.session() as db:
            theirs = await workspaces.find(db, 7, 7, now=NOW, message_id=900)
            unasked = await workspaces.find(db, 7, 7, now=NOW)
            elsewhere = await workspaces.find(db, 8, 7, now=NOW, message_id=900)

        assert theirs is not None and theirs.container_id == BOX
        assert unasked is None
        assert elsewhere is None

    async def test_unreplied_it_is_the_persons_newest_for_a_day(self, database: Database) -> None:
        await add(database, container_id="older", used_at=NOW - dt.timedelta(hours=2))
        await add(database, name="b.csv", used_at=NOW - dt.timedelta(hours=1))
        async with database.session() as db:
            found = await workspaces.find(db, 7, 7, now=NOW)
            later = await workspaces.find(db, 7, 7, now=NOW + dt.timedelta(hours=24))

        assert found is not None
        assert (found.container_id, found.names) == (BOX, ("b.csv",))
        assert later is None

    async def test_never_past_its_life(self, database: Database) -> None:
        await add(database)
        past = NOW + workspaces.LIFETIME
        async with database.session() as db:
            assert await workspaces.find(db, 7, 7, now=past, message_id=900) is None
            assert await workspaces.purge(db, now=past) == 1

    async def test_a_reused_sandbox_keeps_its_birthday(self, database: Database) -> None:
        await add(database, born_at=NOW - dt.timedelta(days=5))
        async with database.session() as db:
            await workspaces.record(db, 7, 7, BOX, [("b.png", 901)], now=NOW)

        first, second = await kept(database)
        assert second.born_at == first.born_at
        assert first.used_at == second.used_at

    async def test_forgetting_a_person_lets_go_of_the_whole_sandbox(
        self, database: Database
    ) -> None:
        """Somebody else's edit of their file holds their data as much as the first did."""
        await add(database)
        await add(database, user_id=9, name="edited.png")
        await add(database, user_id=9, container_id="other")
        async with database.session() as db:
            assert await workspaces.forget_person(db, 7, 7) == 2

        assert [row.container_id for row in await kept(database)] == ["other"]


class Uploading(FilesApi):
    """A FilesApi that takes an upload too, naming it file_u."""

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            request = httpx2.Request("GET", "https://api.anthropic.com/v1/files/file_u")
        return super().__call__(request)


def spreadsheet(name: str = "scores.xlsx") -> Document:
    return Document(file_id="d", file_unique_id="du", file_name=name, file_size=64)


class Chatting:
    """One chat whose chain is Claude alone, over recorded requests."""

    def __init__(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, *replies: Any, code: bool = True
    ) -> None:
        self.server = Server(*replies)
        self.api = Uploading()
        claude = client_on(Both(self.server, self.api), code_execution=code)
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=[HEAD],
            max_tokens=2000,
            claude=claude,
            claude_effort="low",
        )
        self.context = make_context(chain, database)
        self.context.application.bot_data[chat_handler.CLAUDE_KEY] = claude
        self.context.application.bot_data[chat_handler.STREAM_KEY] = False
        self.said: list[str] = []
        self.data = b"PK not really"
        self._next = 1000

        async def landed(message: Message, *args: Any, **kwargs: Any) -> Message:
            self._next += 1
            if args:
                self.said.append(str(args[0]))
            return Message(
                message_id=self._next, date=dt.datetime.now(tz=dt.UTC), chat=message.chat
            )

        monkeypatch.setattr(Message, "reply_text", landed)
        monkeypatch.setattr(Message, "reply_photo", landed)
        monkeypatch.setattr(Message, "reply_document", landed)

        async def get_file(*args: Any, **kwargs: Any) -> Any:
            got = MagicMock()
            got.download_as_bytearray = AsyncMock(return_value=bytearray(self.data))
            return got

        self.context.bot.get_file = get_file

    async def send(
        self, words: str, *, user: int = 7, replying_to: Message | None = None, **fields: Any
    ) -> None:
        key = "caption" if "document" in fields else "text"
        fields[key] = words
        sent = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=user, first_name="T", is_bot=False),
            reply_to_message=replying_to,
            **fields,
        )
        sent.set_bot(self.context.bot)
        if replying_to is not None:
            replying_to.set_bot(self.context.bot)
        if sent.document is not None:
            sent.document.set_bot(self.context.bot)
        await chat_handler.respond(Update(update_id=1, message=sent), self.context)

    def turn(self, index: int = -1) -> str:
        return json.dumps(self.server.requests[index]["messages"][-1])


class TestAnUploadedFile:
    async def test_it_is_opened_in_the_sandbox_and_its_upload_deleted(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(
            database, monkeypatch, boxed([ran("s1"), plain("s1"), text("It totals 42.")])
        )

        await chat.send("total this", document=spreadsheet())

        assert "container_upload" in chat.turn() and "file_u" in chat.turn()
        assert deleted(chat.api) == ["file_u"]
        (row,) = await kept(database)
        assert (row.container_id, row.name, row.telegram_message_id) == (BOX, "scores.xlsx", 1)
        async with database.session() as db:
            question = (await db.execute(select(StoredMessage))).scalars().first()
        assert question is not None
        assert chat_handler.FILE_MARKER in question.content
        assert "file_u" not in question.content

    async def test_with_no_model_to_open_it_the_chat_is_told_before_anything_is_spent(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, code=False)

        await chat.send("total this", document=spreadsheet())

        assert chat.said == [chat_handler.NO_FILE_OPENER]
        assert chat.server.requests == []
        assert chat.api.calls == []

    async def test_a_long_csv_goes_whole_beside_the_start_of_its_text(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, message([text("Long.")]))
        chat.data = b"1,2,3\n" * MAX_TEXT_CHARS

        await chat.send("sum it", document=spreadsheet("long.csv"))

        assert "container_upload" in chat.turn()
        assert "1,2,3" in chat.turn()

    async def test_a_short_one_is_text_as_before(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, message([text("Six.")]))
        chat.data = b"1,2,3"

        await chat.send("sum it", document=spreadsheet("short.csv"))

        assert "container_upload" not in chat.turn()
        assert chat.api.calls == []

    async def test_the_upload_goes_even_when_the_turn_fails(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bad = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
        chat = Chatting(database, monkeypatch, httpx2.Response(400, json=bad))

        await chat.send("total this", document=spreadsheet())

        assert deleted(chat.api) == ["file_u"]
        assert await kept(database) == []


class TestAFollowUp:
    async def made(self, chat: Chatting) -> None:
        chat.server.queue.insert(0, boxed([ran("s1"), plain("s1", "file_a"), text("Here.")]))
        await chat.send("chart our scores")

    async def test_the_next_message_carries_on_in_the_same_sandbox(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(
            database, monkeypatch, boxed([ran("s2"), plain("s2", "file_b"), text("Green.")])
        )
        await self.made(chat)
        assert "container" not in chat.server.requests[0]

        await chat.send("make the bars green")

        assert chat.server.requests[1]["container"] == BOX
        assert "fantasy_points.png" in chat.turn()
        rows = await kept(database)
        assert [row.telegram_message_id is not None for row in rows] == [True, True]
        async with database.session() as db:
            stored = (await db.execute(select(StoredMessage.content))).scalars().all()
        assert not any("workspace" in content for content in stored)

    async def test_nobody_elses_turn_opens_on_it_unless_they_reply_to_the_file(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, message([text("a")]), message([text("b")]))
        await self.made(chat)
        (row,) = await kept(database)

        await chat.send("make it green", user=9)
        posted = Message(
            message_id=row.telegram_message_id or 0,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=999, first_name="B", is_bot=True),
            document=spreadsheet("fantasy_points.png"),
        )
        await chat.send("make it green", user=9, replying_to=posted)

        assert "container" not in chat.server.requests[1]
        assert chat.server.requests[2]["container"] == BOX

    async def test_a_lost_sandbox_is_not_named_twice(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(
            database,
            monkeypatch,
            boxed([ran("s2"), failed("s2"), text("Python is broken.")]),
            message([text("Sure.")]),
        )
        await self.made(chat)

        await chat.send("make the bars green")
        await chat.send("try again")

        assert await kept(database) == []
        assert "container" not in chat.server.requests[2]
        assert "workspace" not in chat.turn()

    async def test_nothing_is_noted_for_someone_opted_out(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch)
        async with database.session() as db:
            await chatter.opt_out(db, 7, 7)

        await self.made(chat)

        assert await kept(database) == []

    async def test_code_that_made_no_file_leaves_nothing(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, boxed([ran("s1"), plain("s1"), text("4.")]))

        await chat.send("what is 2 + 2")

        assert await kept(database) == []

    async def test_the_answer_after_a_bot_function_still_records_the_sandbox(self) -> None:
        call = {"type": "tool_use", "id": "t1", "name": "search_history", "input": {"query": "x"}}
        server = Server(
            {**boxed([ran("s1"), plain("s1", "file_a"), call]), "stop_reason": "tool_use"},
            message([text("Found it.")]),
        )
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=[HEAD],
            max_tokens=2000,
            claude=client_on(server, code_execution=True),
            claude_effort="low",
        ).with_history(AsyncMock(return_value="nothing"), frozenset())

        made = await chain.in_workspace(BOX).complete([{"role": "user", "content": "Find it."}])

        assert HISTORY_TOOL["function"]["name"] == "search_history"
        assert made.workspace == Workspace(BOX)


def posted(document: Document, *, author: int = 9, message_id: int = 500) -> Message:
    """A file somebody posted without addressing the bot."""
    return Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=author, first_name="A", is_bot=False),
        document=document,
    )


class TestAReplyToSomeonesFile:
    """Anyone's file is read by reply, the owner's choice on 2026-12-16."""

    async def test_it_is_opened_and_a_second_reply_finds_it_there(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(
            database,
            monkeypatch,
            boxed([ran("s1"), plain("s1"), text("42.")]),
            boxed([ran("s2"), plain("s2"), text("Ana.")]),
        )

        await chat.send("total this", replying_to=posted(spreadsheet()))
        await chat.send("who is top?", user=8, replying_to=posted(spreadsheet()))

        assert "container_upload" in chat.turn(0)
        assert "container_upload" not in chat.turn(1)
        assert chat.server.requests[1]["container"] == BOX
        assert deleted(chat.api) == ["file_u"]

    async def test_the_sandbox_is_the_senders_to_let_go_of_and_not_to_open(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(
            database,
            monkeypatch,
            boxed([ran("s1"), plain("s1"), text("42.")]),
            message([text("x")]),
        )
        await chat.send("total this", replying_to=posted(spreadsheet()))

        await chat.send("hello", user=9)

        assert "container" not in chat.server.requests[1]
        async with database.session() as db:
            assert await workspaces.forget_person(db, 7, 9) == 2
        assert await kept(database) == []

    async def test_one_is_noted_as_its_senders_when_a_reminder_answered_the_turn(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It went into the asker's sandbox, and its sender's /forgetme must reach that."""
        due = (dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M")
        asked = {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "set_reminder",
            "input": {"request": "in 3 hours to look at this"},
        }
        read = {"due_at": due, "text": "look at this", "repeat": None, "until": None, "error": None}
        chat = Chatting(
            database,
            monkeypatch,
            boxed([ran("s1"), plain("s1"), text("42.")]),
            message([asked], stop_reason="tool_use"),
            message([text(json.dumps(read))]),
            message([text("Done.")]),
        )
        await chat.send("total this", document=spreadsheet("mine.xlsx"))

        await chat.send("remind me about this", replying_to=posted(spreadsheet("theirs.xlsx")))

        assert chat.server.requests[1]["container"] == BOX
        assert "container_upload" in chat.turn(1)
        rows = {(row.user_id, row.name) for row in await kept(database)}
        assert rows == {(7, "mine.xlsx"), (7, "theirs.xlsx"), (9, "theirs.xlsx")}

    async def test_one_whose_sender_opted_out_is_not_opened(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, message([text("Can't see it.")]))
        async with database.session() as db:
            await chatter.opt_out(db, 7, 9)

        await chat.send("total this", replying_to=posted(spreadsheet("notes.csv")))

        assert "was not opened" in chat.turn()
        assert "PK not really" not in chat.turn()
        assert chat.api.calls == []

    async def test_its_text_is_stored_once_however_often_it_is_replied_to(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Chatting(database, monkeypatch, message([text("a")]), message([text("b")]))
        chat.data = b"marmalade recipe"

        await chat.send("what is it?", replying_to=posted(spreadsheet("notes.txt")))
        await chat.send("how long does it take?", replying_to=posted(spreadsheet("notes.txt")))

        assert "marmalade recipe" in chat.turn(0)
        assert "marmalade recipe" not in chat.turn(1)
        assert "its text is earlier in this chat" in chat.turn(1)
        assert "marmalade recipe" in json.dumps(chat.server.requests[1]["messages"])

    async def test_one_that_cannot_be_opened_does_not_refuse_the_turn(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ "Remind me about this tomorrow" needs nothing opened."""
        chat = Chatting(
            database, monkeypatch, message([text("Sure.")]), message([text("Sure.")]), code=False
        )
        huge = Document(file_id="d", file_unique_id="u", file_name="a.pdf", file_size=10**9)

        await chat.send("remind me about this", replying_to=posted(spreadsheet()))
        await chat.send("and this", replying_to=posted(huge))

        assert UNOPENED_NOTE in chat.turn(0)
        assert "was not opened" in chat.turn(1) and "20 MB" in chat.turn(1)
        assert chat_handler.NO_FILE_OPENER not in chat.said


def test_a_spreadsheet_is_routed_to_the_chat_handler() -> None:
    application = bot.build(make_settings())
    sent = Message(
        message_id=1,
        date=dt.datetime.fromtimestamp(time.time(), tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        document=spreadsheet(),
    )
    claimed = [
        handler.callback.__name__
        for handler in application.handlers[0]
        if handler.check_update(Update(update_id=1, message=sent)) not in (None, False)
    ]
    assert claimed == ["respond"]
