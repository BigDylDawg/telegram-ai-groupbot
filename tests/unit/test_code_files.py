"""Files from code execution (Phase 20, PROJECT_PLAN.md 5.11).

The client half, collecting file IDs from every result shape and fetching and
deleting a file, runs over the SDK's own HTTP client on httpx2.MockTransport,
as test_claude_client.py does, because respx does not patch httpx2. The
handler half sends them after a reply. No live calls.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import httpx2
import pytest
from telegram import Chat, InputMediaDocument, InputMediaPhoto, Message
from telegram.constants import FileSizeLimit
from telegram.error import BadRequest, RetryAfter, TimedOut

from gptbot.chat.unsent import Unsent, notice
from gptbot.core import reply as reply_module
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm import claude as claude_module
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import (
    MAX_FILE_BYTES,
    MAX_FILES,
    ClaudeClient,
    SandboxFile,
)
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.errors import LLMCreditExhausted, LLMError, LLMFileTooBig
from gptbot.llm.image import IMAGE_TOOL
from gptbot.llm.reminder import REMINDER_TOOL
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.stream import ContentDelta, StreamFinished
from gptbot.llm.workspace import CODE_RULE
from tests.unit.test_claude_client import (
    HEAD,
    MESSAGES,
    RecordingLog,
    Server,
    collect,
    events_for,
    message,
    sse,
    text,
)
from tests.unit.test_image_handler import make_context, make_update, rows, stored

PNG = b"\x89PNG\r\n\x1a\nnot really"


def ran(tool_id: str) -> dict[str, Any]:
    return {"type": "server_tool_use", "id": tool_id, "name": "code_execution", "input": {}}


def plain(tool_id: str, *file_ids: str) -> dict[str, Any]:
    """The shape the shipped tool version answered in on 2026-10-26."""
    return {
        "type": "code_execution_tool_result",
        "tool_use_id": tool_id,
        "content": {
            "type": "code_execution_result",
            "stdout": "",
            "stderr": "",
            "return_code": 0,
            "content": [{"type": "code_execution_output", "file_id": f} for f in file_ids],
        },
    }


def encrypted(tool_id: str, *file_ids: str) -> dict[str, Any]:
    return {
        "type": "code_execution_tool_result",
        "tool_use_id": tool_id,
        "content": {
            "type": "encrypted_code_execution_result",
            "encrypted_stdout": "x",
            "stderr": "",
            "return_code": 0,
            "content": [{"type": "code_execution_output", "file_id": f} for f in file_ids],
        },
    }


def bash(tool_id: str, *file_ids: str) -> dict[str, Any]:
    """The shape the documentation's examples show."""
    return {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": tool_id,
        "content": {
            "type": "bash_code_execution_result",
            "stdout": "",
            "stderr": "",
            "return_code": 0,
            "content": [{"type": "bash_code_execution_output", "file_id": f} for f in file_ids],
        },
    }


def client_on(handler: Any, **options: Any) -> ClaudeClient:
    return ClaudeClient(
        "test-key",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        **options,
    )


class TestTheToolIsOffered:
    async def test_with_tools_when_switched_on(self) -> None:
        server = Server(message([text("Hi.")]))

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL, IMAGE_TOOL]
        )

        assert server.requests[0]["tools"][-1]["name"] == "code_execution"

    async def test_with_the_rule_about_pictures_after_the_system_prompt(self) -> None:
        """On every such request, a first one included, and in an answer whose tools
        are taken back, which must open with the same bytes to read the cache."""
        server = Server(message([text("Hi.")]), message([text("Hi.")]), message([text("Hi.")]))
        client = client_on(server, code_execution=True)
        asked = [{"role": "system", "content": "Be brief."}, *MESSAGES[-1:]]
        options: dict[str, Any] = {"max_tokens": 2000, "effort": "low"}

        await client.complete(HEAD, asked, tools=[SEARCH_TOOL], **options)
        await client.complete(HEAD, asked, tools=[SEARCH_TOOL], withdraw=True, **options)
        await client.complete(HEAD, asked, **options)

        first, withdrawn, bare = (request["system"] for request in server.requests)
        assert first[0]["text"] == f"Be brief.\n\n{CODE_RULE}"
        assert withdrawn == first
        assert bare[0]["text"] == "Be brief."

    async def test_never_when_off(self) -> None:
        server = Server(message([text("Hi.")]))

        await client_on(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert all(tool["name"] != "code_execution" for tool in server.requests[0]["tools"])

    async def test_never_beside_structured_output(self) -> None:
        server = Server(message([text('{"speak": false}')]))

        await client_on(server, code_execution=True).complete(
            HEAD,
            MESSAGES,
            max_tokens=2000,
            effort="low",
            tools=[SEARCH_TOOL],
            output_schema={"type": "object"},
        )

        assert all(tool["name"] != "code_execution" for tool in server.requests[0]["tools"])

    async def test_the_client_names_what_it_adds_and_sends_just_that(self) -> None:
        """The chain logs these names, so they must be what the request carried."""
        server = Server(message([text("Hi.")]))
        client = client_on(server, web_fetch=True, code_execution=True)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL])

        assert client.server_tools() == ["web_fetch", "code_execution"]
        assert [tool["name"] for tool in server.requests[0]["tools"][1:]] == client.server_tools()
        assert client.server_tools(structured=True) == []

    async def test_never_beside_set_reminder_alone(self) -> None:
        """set_reminder rides nearly every turn, which never had server tools before it."""
        server = Server(message([text("Hi.")]))
        client = client_on(server, web_fetch=True, code_execution=True)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[REMINDER_TOOL])

        assert [tool["name"] for tool in server.requests[0]["tools"]] == ["set_reminder"]
        assert client.server_tools(functions=["set_reminder"]) == []

    async def test_beside_set_reminder_and_another_function(self) -> None:
        server = Server(message([text("Hi.")]))
        client = client_on(server, web_fetch=True, code_execution=True)

        await client.complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL, REMINDER_TOOL]
        )

        assert [tool["name"] for tool in server.requests[0]["tools"]] == [
            "web_search",
            "set_reminder",
            "web_fetch",
            "code_execution",
        ]

    async def test_never_on_a_request_without_tools(self) -> None:
        server = Server(message([text("Hi.")]))

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        assert "tools" not in server.requests[0]


class TestWhatRanIsLogged:
    """claude_code_ran: where a turn's input went, never what it was."""

    async def test_by_tool_and_size_and_never_by_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(claude_module, "log", recorder)
        shell = {**ran("s1"), "input": {"command": "cat secret.txt"}}
        printed = plain("s1")
        printed["content"]["stdout"] = "SECRET" * 10
        viewed = {
            "type": "text_editor_code_execution_tool_result",
            "tool_use_id": "s2",
            "content": {
                "type": "text_editor_code_execution_view_result",
                "file_type": "image",
                "content": "PIXELS" * 1000,
            },
        }
        look = {
            **ran("s2"),
            "name": "text_editor_code_execution",
            "input": {"command": "view", "path": "/files/output/secret.png"},
        }
        server = Server(message([shell, printed, look, viewed, text("Done.")]))

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        (fields,) = [f for _, event, f in recorder.calls if event == "claude_code_ran"]
        first, second = fields["largest"]
        assert fields["runs"] == 2
        assert first.startswith("text_editor_code_execution:view:image=60")
        assert second.startswith("code_execution=")
        assert not any(word in str(recorder.calls) for word in ("secret", "SECRET", "PIXELS"))

    async def test_a_turn_that_ran_nothing_logs_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(claude_module, "log", recorder)

        await client_on(Server(message([text("Hi.")])), code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert "claude_code_ran" not in events(recorder)


class TestFilesComeBack:
    async def test_from_every_result_shape_in_order(self) -> None:
        server = Server(
            message(
                [
                    ran("srvtoolu_1"),
                    plain("srvtoolu_1", "file_a"),
                    ran("srvtoolu_2"),
                    encrypted("srvtoolu_2", "file_b"),
                    ran("srvtoolu_3"),
                    bash("srvtoolu_3", "file_c", "file_a"),
                    text("Here is the chart."),
                ]
            )
        )

        completion = await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert completion.text == "Here is the chart."
        # Each once, oldest first.
        assert completion.files == ("file_a", "file_b", "file_c")

    async def test_every_one_however_many(self) -> None:
        """The cap is on sending. Until 2026-10-27 it was here, and a fifth file stayed."""
        ids = [f"file_{n}" for n in range(MAX_FILES + 2)]
        server = Server(message([ran("srvtoolu_1"), plain("srvtoolu_1", *ids), text("Done.")]))

        completion = await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert completion.files == tuple(ids)

    async def test_a_streamed_turn_carries_them_on_the_final_frame(self) -> None:
        server = Server(message([ran("srvtoolu_1"), plain("srvtoolu_1", "file_a"), text("Done.")]))

        events = await collect(
            client_on(server, code_execution=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        assert isinstance(events[-1], StreamFinished)
        assert events[-1].files == ("file_a",)

    async def test_a_file_and_no_words_is_an_answer(self) -> None:
        """Raised as empty until 2026-10-27: retried, the code ran again, then fell over."""
        server = Server(message([ran("srvtoolu_1"), plain("srvtoolu_1", "file_a")]))

        completion = await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert (completion.text, completion.files) == ("", ("file_a",))
        assert len(server.requests) == 1

    async def test_streamed_too(self) -> None:
        server = Server(message([ran("srvtoolu_1"), plain("srvtoolu_1", "file_a")]))

        events = await collect(
            client_on(server, code_execution=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        [done] = [event for event in events if isinstance(event, StreamFinished)]
        assert done.files == ("file_a",)
        assert not any(isinstance(event, ContentDelta) for event in events)

    async def test_switched_off_none_is_sent_and_each_is_still_deleted(self) -> None:
        """Search and fetch filter pages with code of their own, which is not the switch."""
        server = Server(message([ran("srvtoolu_1"), plain("srvtoolu_1", "file_a"), text("Hi.")]))
        written: list[str] = []

        completion = await client_on(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL], written=written
        )

        assert completion.files == ()
        assert written == ["file_a"]

    async def test_an_ordinary_reply_has_none(self) -> None:
        server = Server(message([text("Hi.")]))

        completion = await client_on(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

        assert completion.files == ()


class TestPassagesAroundCode:
    """Text either side of a server tool carries no whitespace of its own."""

    WORKED = [ran("s1"), plain("s1")]

    async def answered(self, *content: dict[str, Any]) -> str:
        server = Server(message(list(content)))
        completion = await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )
        return completion.text

    async def test_are_paragraphs(self) -> None:
        """Joined bare until 2026-10-27: "Let me work that out.Marlo owes Sam $4.12." """
        said = await self.answered(
            text("Let me work that out."), *self.WORKED, text("Marlo owes Sam $4.12.")
        )

        assert said == "Let me work that out.\n\nMarlo owes Sam $4.12."

    async def test_whitespace_already_there_is_not_doubled(self) -> None:
        said = await self.answered(text("On it.\n"), *self.WORKED, text("Done."))

        assert said == "On it.\nDone."

    async def test_blocks_with_nothing_between_stay_joined(self) -> None:
        """Citations split one passage into several blocks."""
        said = await self.answered(text("Python "), text("3.14"), text(" is out."))

        assert said == "Python 3.14 is out."

    async def test_across_a_pause(self) -> None:
        server = Server(
            message([text("Checking."), ran("s1")], stop_reason="pause_turn"),
            message([plain("s1"), text("Done.")]),
        )

        completion = await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert completion.text == "Checking.\n\nDone."

    async def test_streamed_the_same(self) -> None:
        server = Server(
            message([text("Let me work that out."), *self.WORKED, text("Marlo owes Sam $4.12.")])
        )

        events = await collect(
            client_on(server, code_execution=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        said = "".join(event.text for event in events if isinstance(event, ContentDelta))
        assert said == "Let me work that out.\n\nMarlo owes Sam $4.12."


def code_error(tool_id: str, code: str, *, shape: str = "code_execution") -> dict[str, Any]:
    """A run the sandbox could not finish, in the plain or the bash result shape."""
    return {
        "type": f"{shape}_tool_result",
        "tool_use_id": tool_id,
        "content": {"type": f"{shape}_tool_result_error", "error_code": code},
    }


class TestAFailedRunIsLogged:
    """The model reads the error and words it itself, so nothing else would show it."""

    @pytest.mark.parametrize("shape", ["code_execution", "bash_code_execution"])
    async def test_by_its_code(self, shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(claude_module, "log", recorder)
        server = Server(
            message(
                [
                    ran("s1"),
                    code_error("s1", "execution_time_exceeded", shape=shape),
                    text("I couldn't run that."),
                ]
            )
        )

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert [
            (event, fields["tool"], fields["error_code"])
            for _, event, fields in recorder.calls
            if event != "claude_code_ran"
        ] == [("claude_server_tool_failed", "code_execution", "execution_time_exceeded")]

    @pytest.mark.parametrize("kind", ["code_execution_result", "encrypted_code_execution_result"])
    async def test_when_it_called_a_tool_past_its_cap(
        self, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ordinary result with a failing exit, not an error block: on
        2026-12-16 the log showed only web_searches=0 on a reply that told
        the chat search was down."""
        logged = await self.logged_for(
            kind, "Server tool use limit exceeded during code execution.", monkeypatch
        )

        assert [(fields["tool"], fields["error_code"]) for _, _, fields in logged] == [
            ("code_execution", "tool_limit_exceeded_in_code")
        ]
        assert "Server tool use limit" not in repr(logged)

    async def test_but_not_the_models_own_mistake(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A bug in the code it wrote is read and mended in the same turn."""
        logged = await self.logged_for(
            "code_execution_result", "NameError: name 'x' is not defined", monkeypatch
        )

        assert logged == []

    async def logged_for(
        self, kind: str, stderr: str, monkeypatch: pytest.MonkeyPatch
    ) -> list[Any]:
        recorder = RecordingLog()
        monkeypatch.setattr(claude_module, "log", recorder)
        stdout = "encrypted_stdout" if kind.startswith("encrypted") else "stdout"
        result = {
            "type": "code_execution_tool_result",
            "tool_use_id": "s1",
            "content": {
                "type": kind,
                "return_code": 1,
                stdout: "",
                "stderr": stderr,
                "content": [],
            },
        }
        server = Server(message([ran("s1"), result, text("I couldn't check that.")]))

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        return [call for call in recorder.calls if call[1] != "claude_code_ran"]


class TestAPausedTurn:
    async def test_carries_on_in_the_same_sandbox(self) -> None:
        """Without the container, a resumed turn lost what its code had made so far."""
        paused = {
            **message([ran("srvtoolu_1"), plain("srvtoolu_1")], stop_reason="pause_turn"),
            "container": {"id": "container_1", "expires_at": "2026-10-27T15:00:00Z"},
        }
        server = Server(paused, message([text("Done.")]))

        await client_on(server, code_execution=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert "container" not in server.requests[0]
        assert server.requests[1]["container"] == "container_1"

    async def test_streamed_too(self) -> None:
        paused = {
            **message([ran("srvtoolu_1"), plain("srvtoolu_1")], stop_reason="pause_turn"),
            "container": {"id": "container_1", "expires_at": "2026-10-27T15:00:00Z"},
        }
        server = Server(paused, message([text("Done.")]))

        await collect(
            client_on(server, code_execution=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        assert server.requests[1]["container"] == "container_1"

    async def test_one_that_ran_no_code_names_none(self) -> None:
        server = Server(
            message([text("Checking. ")], stop_reason="pause_turn"), message([text("Done.")])
        )

        await client_on(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

        assert "container" not in server.requests[1]


class FilesApi:
    """The three Files API calls the bot makes, recorded."""

    def __init__(self, *, size: int = len(PNG), mime: str = "image/png", missing: bool = False):
        self.size = size
        self.mime = mime
        self.missing = missing
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.calls.append((request.method, path))
        if self.missing:
            body = {"type": "error", "error": {"type": "not_found_error", "message": "gone"}}
            return httpx2.Response(404, json=body)
        if request.method == "DELETE":
            return httpx2.Response(
                200, json={"id": path.rsplit("/", 1)[-1], "type": "file_deleted"}
            )
        if path.endswith("/content"):
            return httpx2.Response(200, content=PNG, headers={"content-type": self.mime})
        return httpx2.Response(
            200,
            json={
                "id": path.rsplit("/", 1)[-1],
                "type": "file",
                "filename": "fantasy_points.png",
                "mime_type": self.mime,
                "size_bytes": self.size,
                "created_at": "2026-10-26T23:25:19Z",
                "downloadable": True,
            },
        )


class TestDownloadAndDelete:
    async def test_a_file_is_fetched_with_its_name_and_type(self) -> None:
        api = FilesApi()

        made = await client_on(api).download("file_a")

        assert (made.name, made.mime_type, made.data) == ("fantasy_points.png", "image/png", PNG)
        assert made.is_image
        assert [method for method, _ in api.calls] == ["GET", "GET"]

    async def test_an_oversized_file_is_refused_before_download(self) -> None:
        api = FilesApi(size=MAX_FILE_BYTES + 1)

        with pytest.raises(LLMError):
            await client_on(api).download("file_a")

        assert len(api.calls) == 1

    def test_the_limit_is_what_telegram_takes(self) -> None:
        assert MAX_FILE_BYTES == FileSizeLimit.FILESIZE_UPLOAD

    async def test_a_missing_file_is_a_plain_failure(self) -> None:
        with pytest.raises(LLMError):
            await client_on(FilesApi(missing=True)).download("file_a")

    async def test_a_refused_file_is_never_read_as_a_key_or_credit_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Until 2026-10-27 a 403 here logged claude_auth_failed, as a bad key does."""
        recorder = RecordingLog()
        monkeypatch.setattr(claude_module, "log", recorder)

        def refuse(request: httpx2.Request) -> httpx2.Response:
            body = {
                "type": "error",
                "error": {"type": "permission_error", "message": "credit balance is too low"},
            }
            return httpx2.Response(403, json=body)

        with pytest.raises(LLMError) as raised:
            await client_on(refuse).delete("file_a")

        assert not isinstance(raised.value, LLMCreditExhausted)
        assert "code 403" in str(raised.value)
        assert recorder.calls == []

    async def test_delete(self) -> None:
        api = FilesApi()

        await client_on(api).delete("file_a")

        assert api.calls == [("DELETE", "/v1/files/file_a")]


def chat_message(**sends: Any) -> MagicMock:
    sent = MagicMock()
    sent.chat_id = -100
    sent.reply_photo = AsyncMock(side_effect=sends.get("photo_error"))
    sent.reply_document = AsyncMock()
    sent.reply_media_group = AsyncMock(side_effect=sends.get("album_error"))
    sent.reply_text = AsyncMock(side_effect=sends.get("text_error"))
    return sent


class MixedFilesApi(FilesApi):
    """A FilesApi whose files differ in type, by ID, each named after its ID."""

    def __init__(self, mimes: dict[str, str], names: dict[str, str] | None = None) -> None:
        super().__init__()
        self.mimes = mimes
        self.names = names or {}

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        file_id = request.url.path.removesuffix("/content").rsplit("/", 1)[-1]
        self.mime = self.mimes[file_id]
        response = super().__call__(request)
        if request.url.path.endswith("/content"):
            return response
        body = json.loads(response.content)
        body["filename"] = self.names.get(file_id, f"{file_id}.out")
        return httpx2.Response(200, json=body)


def kinds_in(album: Any) -> list[tuple[str, str | None]]:
    """Each item of an album sent, as (kind, caption)."""
    return [
        ("photo" if isinstance(item, InputMediaPhoto) else "document", item.caption)
        for item in album.kwargs["media"]
    ]


class TestTheHandlerSendsThem:
    async def test_an_image_goes_as_a_photo(self) -> None:
        api = FilesApi()
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a",)
        )

        sent.reply_photo.assert_awaited_once_with(photo=PNG, caption=None, parse_mode=None)
        sent.reply_document.assert_not_awaited()
        # Deleting is the sandbox's job, whatever happens here.
        assert all(method == "GET" for method, _ in api.calls)

    async def test_at_most_max_files_in_the_order_written_and_the_rest_are_said(self) -> None:
        ids = tuple(f"file_{n}" for n in range(MAX_FILES + 2))
        api = MixedFilesApi(dict.fromkeys(ids, "image/png"))
        sent = chat_message()

        done = await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ids
        )

        assert len(sent.reply_media_group.await_args.kwargs["media"]) == MAX_FILES
        sent.reply_photo.assert_not_awaited()
        fetched = [path for _, path in api.calls if path.endswith("/content")]
        assert fetched == [f"/v1/files/{file_id}/content" for file_id in ids[:MAX_FILES]]
        assert told(sent) == (
            "I can send 4 files at a time, so I left out 2 more that I made. Ask me for them."
        )
        assert [name for name, where in done.files if where is None] == ["file_4.out", "file_5.out"]

    async def test_a_file_written_twice_counts_once_and_the_newest_goes(self) -> None:
        """A script run again leaves its first try under the same name."""
        ids = tuple(f"file_{n}" for n in range(MAX_FILES + 1))
        api = MixedFilesApi(dict.fromkeys(ids, "text/csv"), names={"file_4": "file_0.out"})
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ids
        )

        fetched = [path.split("/")[3] for _, path in api.calls if path.endswith("/content")]
        assert fetched == ["file_4", "file_1", "file_2", "file_3"]
        sent.reply_text.assert_not_awaited()

    async def test_anything_else_goes_as_a_named_document(self) -> None:
        api = FilesApi(mime="text/csv")
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a",)
        )

        sent.reply_photo.assert_not_awaited()
        sent.reply_document.assert_awaited_once_with(
            document=PNG, filename="fantasy_points.png", caption=None, parse_mode=None
        )

    async def test_a_refused_photo_goes_as_a_document(self) -> None:
        api = FilesApi()
        sent = chat_message(photo_error=BadRequest("Photo_invalid_dimensions"))

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a",)
        )

        sent.reply_document.assert_awaited_once_with(
            document=PNG, filename="fantasy_points.png", caption=None, parse_mode=None
        )

    async def test_a_deleted_question_still_gets_the_chart(self) -> None:
        """Until 2026-10-27 it was retried as a document, failed the same way, and was lost."""
        api = FilesApi()
        sent = chat_message(photo_error=BadRequest("Message to be replied not found"))
        sent.get_bot.return_value.send_photo = AsyncMock()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a",)
        )

        sent.get_bot.return_value.send_photo.assert_awaited_once()
        sent.reply_document.assert_not_awaited()

    async def test_a_failed_download_is_said(self) -> None:
        """Only logged until 2026-12-17, so nobody knew there had been a file."""
        api = FilesApi(missing=True)
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a",)
        )

        sent.reply_photo.assert_not_awaited()
        sent.reply_document.assert_not_awaited()
        assert told(sent) == "I made a file but could not send it. Ask me for it again."

    async def test_nothing_happens_without_files_or_a_claude_client(self) -> None:
        sent = chat_message()

        await chat_handler._send_files(sent, {}, ("file_a",))  # noqa: SLF001
        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ()
        )

        sent.reply_photo.assert_not_awaited()


def told(sent: MagicMock) -> str:
    """The one message about files that did not arrive."""
    sent.reply_text.assert_awaited_once()
    return str(sent.reply_text.await_args.args[0])


class TestAFileThatDoesNotArrive:
    """Said in the chat since 2026-12-17, the owner's choice, in one message."""

    async def send(
        self, monkeypatch: pytest.MonkeyPatch, sent: MagicMock, *files: Any, **options: Any
    ) -> Any:
        client = client_on(FilesApi())
        monkeypatch.setattr(client, "download", AsyncMock(side_effect=files))
        ids = tuple(f"file_{n}" for n in range(len(files)))
        return await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client}, ids, **options
        )

    async def test_one_too_big_is_said_after_the_rest_went(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = chat_message()
        sent.reply_document.return_value.message_id = 5

        kept = await self.send(
            monkeypatch,
            sent,
            LLMFileTooBig("big.zip", 61_200_000, MAX_FILE_BYTES),
            sized("text/csv", 9, "a.csv"),
        )

        sent.reply_document.assert_awaited_once()
        assert told(sent) == (
            "I made a file that is too big to send here: 62 MB, and the limit is 50 MB. "
            "Ask and I will try to make it smaller."
        )
        # Named for a follow-up all the same: it is still in the sandbox.
        assert kept.files == [("a.csv", 5), ("big.zip", None)]
        assert kept.arrived

    async def test_nothing_is_said_when_all_arrive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = chat_message()

        await self.send(monkeypatch, sent, sized("text/csv", 9))

        sent.reply_text.assert_not_awaited()

    async def test_a_send_that_timed_out_may_have_landed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = chat_message(album_error=TimedOut())

        await self.send(monkeypatch, sent, *(sized("image/png", 9, name) for name in "ab"))

        assert told(sent).startswith("2 files I made may not have arrived.")

    async def test_a_refused_send_did_not(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = chat_message()
        sent.reply_document.side_effect = BadRequest("Something about https://api.example")

        await self.send(monkeypatch, sent, sized("text/csv", 9))

        assert told(sent) == "I made a file but could not send it. Ask me for it again."

    async def test_a_reply_that_was_only_files_still_names_its_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = chat_message()

        await self.send(monkeypatch, sent, LLMError("gone"), caption="<code>m</code>")

        assert told(sent).endswith("\n\n<code>m</code>")
        assert sent.reply_text.await_args.kwargs["parse_mode"] == "HTML"

    async def test_a_notice_that_fails_is_only_logged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        sent = chat_message(text_error=TimedOut())

        await self.send(monkeypatch, sent, LLMError("gone"))

        assert events(recorder) == ["code_file_failed", "unsent_not_told"]

    def test_each_reason_has_its_own_line(self) -> None:
        text = notice(
            [
                Unsent(size=60_000_000),
                Unsent(size=70_000_000),
                Unsent(),
                Unsent(),
                Unsent("a", unsure=True),
                Unsent("b", left_out=True),
            ],
            MAX_FILE_BYTES,
            MAX_FILES,
        )

        assert text.splitlines() == [
            "I made 2 files that are too big to send here: 60 MB and 70 MB, and the limit is "
            "50 MB. Ask and I will try to make them smaller.",
            "I made 2 files but could not send them. Ask me for them again.",
            "A file I made may not have arrived. If you do not see it, ask me for it again.",
            "I can send 4 files at a time, so I left out 1 more that I made. Ask me for it.",
        ]


def events(recorder: RecordingLog) -> list[str]:
    return [event for _, event, _ in recorder.calls]


def sized(kind: str, size: int, name: str = "a") -> SandboxFile:
    return SandboxFile(name=name, mime_type=kind, data=bytes(size))


class TestBigFiles:
    """Up to what Telegram takes since 2026-12-17; 20 MB before."""

    async def send(self, monkeypatch: pytest.MonkeyPatch, *files: SandboxFile) -> MagicMock:
        client = client_on(FilesApi())
        monkeypatch.setattr(client, "download", AsyncMock(side_effect=files))
        sent = chat_message()
        ids = tuple(f"file_{n}" for n in range(len(files)))
        await chat_handler._send_files(sent, {chat_handler.CLAUDE_KEY: client}, ids)  # noqa: SLF001
        return sent

    async def test_one_gets_time_to_upload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = await self.send(monkeypatch, sized("application/zip", 30_000_000))

        given = sent.reply_document.await_args.kwargs
        assert (given["write_timeout"], given["read_timeout"]) == (60.0, 60.0)

    async def test_an_image_too_big_for_a_photo_is_a_document(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = await self.send(monkeypatch, sized("image/png", FileSizeLimit.PHOTOSIZE_UPLOAD + 1))

        sent.reply_photo.assert_not_awaited()
        sent.reply_document.assert_awaited_once()

    async def test_files_too_big_together_go_one_at_a_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = await self.send(
            monkeypatch, *(sized("application/zip", 26_000_000, name) for name in "ab")
        )

        sent.reply_media_group.assert_not_awaited()
        names = [call.kwargs["filename"] for call in sent.reply_document.await_args_list]
        assert names == ["a", "b"]

    async def test_a_big_album_gets_time_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = await self.send(
            monkeypatch, *(sized("application/zip", 15_000_000, name) for name in "ab")
        )

        assert sent.reply_media_group.await_args.kwargs["write_timeout"] == 60.0


class TestSeveralGoAsAnAlbum:
    """Phase 40d: one send per kind, not one per file, each waiting out slow mode."""

    @pytest.mark.parametrize("count", range(2, MAX_FILES + 1))
    @pytest.mark.parametrize(("mime", "kind"), [("image/png", "photo"), ("text/csv", "document")])
    async def test_of_one_kind_in_one_album(self, count: int, mime: str, kind: str) -> None:
        ids = tuple(f"file_{n}" for n in range(count))
        api = MixedFilesApi(dict.fromkeys(ids, mime))
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ids, caption="via <code>m</code>"
        )

        sent.reply_media_group.assert_awaited_once()
        album = sent.reply_media_group.await_args
        assert kinds_in(album) == [(kind, "via <code>m</code>")] + [(kind, None)] * (count - 1)
        assert album.kwargs["media"][0].parse_mode == "HTML"
        sent.reply_photo.assert_not_awaited()
        sent.reply_document.assert_not_awaited()

    async def test_documents_keep_their_names_in_the_order_written(self) -> None:
        ids = ("file_c", "file_a", "file_b")
        api = MixedFilesApi(dict.fromkeys(ids, "text/csv"))
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ids
        )

        media = sent.reply_media_group.await_args.kwargs["media"]
        assert all(isinstance(item, InputMediaDocument) for item in media)
        assert [item.media.filename for item in media] == [f"{i}.out" for i in ids]

    @pytest.mark.parametrize(
        ("mimes", "albums", "single"),
        [
            # Two of each: two albums, the kind written first going first.
            (["image/png", "text/csv", "image/png", "text/csv"], ["photo", "document"], None),
            (["text/csv", "image/png", "text/csv", "image/png"], ["document", "photo"], None),
            # A kind with one file goes on its own, as it always did.
            (["image/png", "image/png", "text/csv"], ["photo"], "document"),
            (["text/csv", "image/png", "text/csv", "text/csv"], ["document"], "photo"),
        ],
    )
    async def test_a_mixed_set_is_an_album_per_kind(
        self, mimes: list[str], albums: list[str], single: str | None
    ) -> None:
        ids = tuple(f"file_{n}" for n in range(len(mimes)))
        api = MixedFilesApi(dict(zip(ids, mimes, strict=True)))
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ids, caption="tag"
        )

        sent_albums = sent.reply_media_group.await_args_list
        assert [{kind for kind, _ in kinds_in(call)} for call in sent_albums] == [
            {kind} for kind in albums
        ]
        assert sum(len(call.kwargs["media"]) for call in sent_albums) + bool(single) == len(ids)
        # The caption rides the first file that lands, and only that one.
        captions = [caption for call in sent_albums for _, caption in kinds_in(call)]
        assert captions == ["tag"] + [None] * (len(captions) - 1)
        if single is not None:
            alone = sent.reply_photo if single == "photo" else sent.reply_document
            alone.assert_awaited_once()
            assert alone.await_args.kwargs["caption"] is None

    async def test_one_photo_and_one_document_go_as_before(self) -> None:
        api = MixedFilesApi({"file_a": "image/png", "file_b": "text/csv"})
        sent = chat_message()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(api)}, ("file_a", "file_b"), caption="tag"
        )

        sent.reply_media_group.assert_not_awaited()
        sent.reply_photo.assert_awaited_once_with(photo=PNG, caption="tag", parse_mode="HTML")
        sent.reply_document.assert_awaited_once_with(
            document=PNG, filename="file_b.out", caption=None, parse_mode=None
        )

    async def test_each_file_in_an_album_is_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)

        await chat_handler._send_files(  # noqa: SLF001
            chat_message(), {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ("a", "b", "c")
        )

        sent = [fields for _, event, fields in recorder.calls if event == "code_file_sent"]
        assert [(fields["kind"], fields["album"]) for fields in sent] == [("photo", 3)] * 3

    async def test_a_refused_album_goes_one_by_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        sent = chat_message(album_error=BadRequest("Media_invalid"))

        await chat_handler._send_files(  # noqa: SLF001
            sent,
            {chat_handler.CLAUDE_KEY: client_on(FilesApi())},
            ("file_a", "file_b"),
            caption="tag",
        )

        captions = [call.kwargs["caption"] for call in sent.reply_photo.await_args_list]
        assert captions == ["tag", None]
        assert events(recorder) == ["code_album_refused", "code_file_sent", "code_file_sent"]

    async def test_one_by_one_a_refused_photo_still_goes_as_a_document(self) -> None:
        sent = chat_message(
            album_error=BadRequest("Media_invalid"),
            photo_error=[BadRequest("Photo_invalid_dimensions"), MagicMock()],
        )

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ("file_a", "file_b")
        )

        assert sent.reply_photo.await_count == 2
        sent.reply_document.assert_awaited_once()

    async def test_a_deleted_question_still_gets_the_album(self) -> None:
        sent = chat_message(album_error=BadRequest("Message to be replied not found"))
        sent.get_bot.return_value.send_media_group = AsyncMock()

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ("file_a", "file_b")
        )

        sent.get_bot.return_value.send_media_group.assert_awaited_once()
        sent.reply_photo.assert_not_awaited()

    async def test_any_other_failure_is_logged_and_not_repeated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A send that timed out may have landed: sending again could show it twice."""
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        sent = chat_message(album_error=TimedOut())

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ("file_a", "file_b")
        )

        sent.reply_media_group.assert_awaited_once()
        sent.reply_photo.assert_not_awaited()
        assert events(recorder) == ["code_file_failed", "unsent_told"]

    async def test_slow_mode_is_waited_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        slept: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)

        monkeypatch.setattr(reply_module, "_sleep", fake_sleep)
        sent = chat_message(album_error=[RetryAfter(10), (MagicMock(),)])

        await chat_handler._send_files(  # noqa: SLF001
            sent, {chat_handler.CLAUDE_KEY: client_on(FilesApi())}, ("file_a", "file_b")
        )

        assert slept == [11.0]
        assert sent.reply_media_group.await_count == 2
        sent.reply_photo.assert_not_awaited()

    async def test_a_failed_download_leaves_the_rest(self) -> None:
        """Two of three downloaded is still an album; one of two is a single file."""

        class OneMissing(FilesApi):
            def __call__(self, request: httpx2.Request) -> httpx2.Response:
                if "file_gone" in request.url.path:
                    body = {"type": "error", "error": {"type": "not_found_error", "message": "x"}}
                    return httpx2.Response(404, json=body)
                return super().__call__(request)

        client = client_on(OneMissing())
        three = chat_message()
        await chat_handler._send_files(  # noqa: SLF001
            three, {chat_handler.CLAUDE_KEY: client}, ("file_a", "file_gone", "file_b")
        )
        two = chat_message()
        await chat_handler._send_files(  # noqa: SLF001
            two, {chat_handler.CLAUDE_KEY: client}, ("file_gone", "file_a")
        )

        assert len(three.reply_media_group.await_args.kwargs["media"]) == 2
        two.reply_media_group.assert_not_awaited()
        two.reply_photo.assert_awaited_once()


class Both:
    """The Messages API from a Server, the Files API from a FilesApi, on one transport."""

    def __init__(self, server: Server, api: FilesApi) -> None:
        self.server = server
        self.api = api

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v1/files"):
            return self.api(request)
        return self.server(request)


def deleted(api: FilesApi) -> list[str]:
    return [path.rsplit("/", 1)[-1] for method, path in api.calls if method == "DELETE"]


def claude_chain(claude: ClaudeClient) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=[HEAD],
        max_tokens=2000,
        claude=claude,
        claude_effort="low",
    )


class TestEveryFileIsDeleted:
    """Whatever ends the turn. Until 2026-10-27 only a file that was sent was deleted."""

    async def test_after_an_answer(self) -> None:
        api = FilesApi()
        claude = client_on(
            Both(Server(message([ran("s1"), plain("s1", "file_a"), text("Done.")])), api),
            code_execution=True,
        )
        bot_data = {chat_handler.CLAUDE_KEY: claude}

        async with chat_handler._sandbox(bot_data, -100, claude_chain(claude)) as chain:  # noqa: SLF001
            completion = await chain.complete(MESSAGES)

        assert completion.files == ("file_a",)
        assert deleted(api) == ["file_a"]

    async def test_after_a_refusal_once_the_code_had_run(self) -> None:
        api = FilesApi()
        refused = message(
            [ran("s1"), plain("s1", "file_a")],
            stop_reason="refusal",
            stop_details={"type": "refusal", "category": None, "explanation": None},
        )
        claude = client_on(Both(Server(refused), api))
        bot_data = {chat_handler.CLAUDE_KEY: claude}

        with pytest.raises(LLMError):
            async with chat_handler._sandbox(bot_data, -100, claude_chain(claude)) as chain:  # noqa: SLF001
                await chain.complete(MESSAGES)

        assert deleted(api) == ["file_a"]

    async def test_after_a_stream_cut_off_past_its_result_block(self) -> None:
        """No final message arrives, so the file is known only from the block's start."""
        api = FilesApi()
        whole = message([text("Charting it."), ran("s1"), plain("s1", "file_a"), text("Done.")])
        # message_start, the text (3), the tool call (3), the result's start.
        cut = [
            *events_for(whole)[:8],
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        ]
        stream = httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(cut)
        )
        claude = client_on(Both(Server(stream), api))
        bot_data = {chat_handler.CLAUDE_KEY: claude}

        with pytest.raises(LLMError):
            async with chat_handler._sandbox(bot_data, -100, claude_chain(claude)) as chain:  # noqa: SLF001
                async for _ in chain.stream(MESSAGES):
                    pass

        assert deleted(api) == ["file_a"]

    async def test_every_one_past_the_cap(self) -> None:
        api = FilesApi()
        ids = [f"file_{n}" for n in range(MAX_FILES + 2)]
        claude = client_on(
            Both(Server(message([ran("s1"), plain("s1", *ids), text("Done.")])), api)
        )
        bot_data = {chat_handler.CLAUDE_KEY: claude}

        async with chat_handler._sandbox(bot_data, -100, claude_chain(claude)) as chain:  # noqa: SLF001
            await chain.complete(MESSAGES)

        assert deleted(api) == ids

    async def test_a_failed_delete_is_logged_and_never_raised(self) -> None:
        """Raising would post the generic failure under an answer already on screen."""
        api = FilesApi(missing=True)
        server = Server(message([ran("s1"), plain("s1", "file_a"), text("Done.")]))
        claude = client_on(Both(server, api))
        bot_data = {chat_handler.CLAUDE_KEY: claude}

        async with chat_handler._sandbox(bot_data, -100, claude_chain(claude)) as chain:  # noqa: SLF001
            await chain.complete(MESSAGES)

        assert api.calls == [("DELETE", "/v1/files/file_a")]

    async def test_without_a_claude_client_the_chain_passes_through(self) -> None:
        chain = claude_chain(client_on(FilesApi()))

        async with chat_handler._sandbox({}, -100, chain) as same:  # noqa: SLF001
            assert same is chain


class CodingChain:
    """Runs code that writes a chart, as a ModelChain view recording files would.

    Says `words` first, or nothing at all.
    """

    def __init__(self, words: str = "") -> None:
        self.words = words
        self.written: list[str] | None = None
        self.chain = [HEAD]

    def _same(self, *args: Any, **kwargs: Any) -> CodingChain:
        return self

    opens_files = None
    for_chat = excluding = without_walled = with_search = with_images = restricted_to = _same

    def recording_files(self, written: list[str]) -> CodingChain:
        self.written = written
        return self

    def _wrote(self) -> None:
        assert self.written is not None, "the handler must record what the turn writes"
        self.written.append("file_a")

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    def with_reminders(self, setter: Any, tool_capable: frozenset[str]) -> Any:
        return self

    def with_changelog(self, reader: Any, tool_capable: frozenset[str]) -> Any:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        self._wrote()
        if self.words:
            yield ContentDelta(self.words)
        yield StreamFinished(
            model=HEAD,
            provider="anthropic",
            finish_reason="stop",
            usage={"prompt_tokens": 1400, "completion_tokens": 20, "cost": 0.01},
            files=("file_a",),
        )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Everything the bot sent, in order: ("text", text) or ("photo", caption)."""
    events: list[tuple[str, Any]] = []

    def landed(chat: Chat) -> Message:
        return Message(message_id=1000 + len(events), date=dt.datetime.now(tz=dt.UTC), chat=chat)

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        events.append(("text", text))
        return landed(self.chat)

    async def reply_photo(self: Message, photo: Any, **kwargs: Any) -> Message:
        assert photo == PNG
        events.append(("photo", kwargs.get("caption")))
        return landed(self.chat)

    monkeypatch.setattr(Message, "reply_text", reply_text)
    monkeypatch.setattr(Message, "reply_photo", reply_photo)
    return events


def coding_context(chain: CodingChain, database: Database, api: FilesApi) -> MagicMock:
    context = make_context(chain, database, images=None)
    context.application.bot_data[chat_handler.CLAUDE_KEY] = client_on(api)
    return context


class TestAReplyThatIsOnlyAFile:
    async def test_the_chart_goes_out_tagged_and_nothing_else_is_said(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        """No UNAVAILABLE, and no message holding the tag alone."""
        api = FilesApi()
        context = coding_context(CodingChain(), database, api)

        await chat_handler.respond(make_update(context.bot, "chart our scores"), context)

        assert sent == [("photo", "via <code>claude-opus-5-5</code>")]
        assert deleted(api) == ["file_a"]

    async def test_history_keeps_a_note_so_retry_and_follow_ups_have_a_turn(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = coding_context(CodingChain(), database, FilesApi())

        await chat_handler.respond(make_update(context.bot, "chart our scores"), context)

        question, answered = await stored(database)
        assert question.content.endswith("chart our scores")
        assert answered.content == chat_handler.FILE_NOTE
        assert [row.kind for row in await rows(database)] == ["reply"]

    async def test_history_says_so_when_none_of_its_files_arrived(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        """Until 2026-12-17 it still said one was sent, and the model repeated that."""
        context = coding_context(CodingChain(), database, FilesApi(missing=True))

        await chat_handler.respond(make_update(context.bot, "chart our scores"), context)

        _, answered = await stored(database)
        assert answered.content == chat_handler.FILE_LOST_NOTE
        assert answered.model == HEAD
        assert [kind for kind, _ in sent] == ["text"]

    async def test_with_words_the_words_carry_the_tag_and_history_keeps_only_them(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = coding_context(CodingChain("Here you go."), database, FilesApi())

        await chat_handler.respond(make_update(context.bot, "chart our scores"), context)

        assert [kind for kind, _ in sent] == ["text", "photo"]
        assert sent[1] == ("photo", None)
        _, answered = await stored(database)
        assert answered.content == "Here you go."


def test_files_api_fixture_is_json() -> None:
    """Guard on the fixture itself: metadata must parse as the SDK expects."""
    response = FilesApi()(httpx2.Request("GET", "https://api.anthropic.com/v1/files/file_a"))
    assert json.loads(response.content)["mime_type"] == "image/png"
