"""Links to PDFs too long to open: found in text, measured once, taken out past the limit."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import anthropic
import httpx2
import pytest
from pypdf import PdfWriter

from gptbot.llm import pdf_links
from gptbot.llm.claude import CODE_CALLS, MEASURE_TRIES, ClaudeClient, claude_cost
from gptbot.llm.claude_models import ClaudeModel
from gptbot.llm.client import Message
from gptbot.llm.pdf_links import LONG_PDF, MAX_LINKED_PDF_PAGES
from gptbot.llm.reminder import REMINDER_TOOL
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.stream import StreamFinished
from tests.unit.test_claude_client import HEAD, collect, events_for, message, sse, text

LINK = "https://example.org/reports/annual.pdf"
CHEAP = "anthropic:claude-haiku-5-5"


def pdf(pages: int) -> str:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    out = io.BytesIO()
    writer.write(out)
    return base64.b64encode(out.getvalue()).decode()


def listed(entry: str, *, dynamic: bool = True) -> ClaudeModel:
    return ClaudeModel(
        entry=entry,
        name="Claude",
        efforts=("low", "medium", "high"),
        adaptive=True,
        dynamic_tools=dynamic,
        images=True,
        falls_back=True,
    )


class Server:
    """Answers a measuring request with a file, and any other with a reply."""

    def __init__(self, pages: int | None = None, *, status: int = 200) -> None:
        self.pages, self.status = pages, status
        self.measured: list[dict[str, Any]] = []
        self.asked: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        callers = [tool.get("allowed_callers") for tool in body.get("tools", [])]
        if callers != [list(CODE_CALLS)]:
            self.asked.append(body)
            reply = message([text("Here you go.")])
            if body.get("stream"):
                return httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse(events_for(reply)),
                )
            return httpx2.Response(200, json=reply)
        self.measured.append(body)
        if self.status != 200:
            error = {"type": "error", "error": {"type": "api_error", "message": "no"}}
            return httpx2.Response(self.status, json=error)
        source = (
            {"type": "text", "media_type": "text/plain", "data": "a page"}
            if self.pages is None
            else {"type": "base64", "media_type": "application/pdf", "data": pdf(self.pages)}
        )
        fetched = {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {
                "type": "web_fetch_result",
                "url": LINK,
                "content": {"type": "document", "source": source},
                "retrieved_at": "2026-12-16T00:00:00Z",
            },
        }
        return httpx2.Response(200, json=message([fetched, text("done")], model="claude-haiku-5-5"))


def client_for(server: Server, *, fetch: bool = True) -> ClaudeClient:
    transport = httpx2.MockTransport(server)
    client = ClaudeClient(
        "test-key",
        web_fetch=fetch,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=transport),
    )
    client._models = {  # noqa: SLF001
        HEAD: listed(HEAD),
        CHEAP: listed(CHEAP),
        "anthropic:claude-haiku-4-5-20251001": listed(
            "anthropic:claude-haiku-4-5-20251001", dynamic=False
        ),
    }
    return client


def asking(words: str, *, before: str | None = None) -> list[Message]:
    history: list[Message] = []
    if before is not None:
        history = [{"role": "user", "content": before}, {"role": "assistant", "content": "ok"}]
    return [{"role": "system", "content": "s"}, *history, {"role": "user", "content": words}]


async def ask(client: ClaudeClient, messages: list[Message], tools: Any = None) -> Any:
    return await client.complete(
        HEAD, messages, max_tokens=600, effort="low", tools=tools or [SEARCH_TOOL]
    )


def sent(body: dict[str, Any]) -> str:
    return json.dumps(body["messages"])


class TestFindingLinks:
    @pytest.mark.parametrize(
        ("said", "link"),
        [
            (f"read {LINK}.", LINK),
            (f"({LINK})", LINK),
            ("arxiv.org/pdf/1706.03762v7 please", "arxiv.org/pdf/1706.03762v7"),
            ("https://a.org/pdf?id=9", "https://a.org/pdf?id=9"),
            ("https://a.org/x.PDF?dl=1#page=2", "https://a.org/x.PDF?dl=1#page=2"),
        ],
    )
    def test_a_pdf_link_is_found(self, said: str, link: str) -> None:
        assert pdf_links.pdf_links(said) == [link]

    @pytest.mark.parametrize(
        "said",
        [
            "https://example.org/news",
            "send me report.pdf",
            "https://example.org/pdfs-explained",
            "https://example.org/a.pdfx",
            "https://example.org/" + "a" * 260 + ".pdf",
        ],
    )
    def test_anything_else_is_not(self, said: str) -> None:
        assert pdf_links.pdf_links(said) == []

    def test_a_long_run_of_text_is_quick(self) -> None:
        import time

        started = time.monotonic()
        for blob in ("a" * 200_000, "a." * 100_000, "a-" * 100_000):
            pdf_links.pdf_links(blob)
        assert time.monotonic() - started < 2


class TestTheLimit:
    async def test_a_long_pdf_is_taken_out_and_the_words_stay(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        await ask(client_for(server), asking(f"sum up {LINK}, please"))

        [body] = server.asked
        note = LONG_PDF.format(pages=MAX_LINKED_PDF_PAGES + 1, limit=MAX_LINKED_PDF_PAGES)
        assert f"sum up {note}, please" in sent(body)
        assert LINK not in sent(body)

    async def test_one_at_the_limit_is_left_to_be_read(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES)
        await ask(client_for(server), asking(f"sum up {LINK}"))
        assert LINK in sent(server.asked[0])

    async def test_a_link_in_history_or_a_photo_turn_is_caught_too(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        messages = asking("what does it say?", before=f"look: {LINK}")
        messages[-1] = {
            "role": "user",
            "content": [
                {"type": "text", "text": f"and {LINK}"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
        await ask(client_for(server), messages)
        assert LINK not in sent(server.asked[0])
        assert '"type": "image"' in sent(server.asked[0])

    async def test_it_is_measured_once(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        client = client_for(server)
        for _ in range(3):
            await ask(client, asking(f"sum up {LINK}"))
        assert len(server.measured) == 1
        assert all(LINK not in sent(body) for body in server.asked)

    async def test_measuring_uses_the_cheapest_model_that_can_and_only_from_code(self) -> None:
        server = Server(3)
        await ask(client_for(server), asking(f"sum up {LINK}"))
        [body] = server.measured
        assert body["model"] == "claude-haiku-5-5"
        assert body["tools"][0]["max_uses"] == 1
        assert body["output_config"] == {"effort": "low"}

    async def test_its_cost_is_the_turns(self) -> None:
        server = Server(3)
        client = client_for(server)
        plain = await ask(client, asking("hi"))
        linked = await ask(client, asking(f"sum up {LINK}"))
        measuring = claude_cost(
            "claude-haiku-5-5", anthropic.types.beta.BetaUsage(**message([])["usage"])
        )
        assert measuring
        assert linked.cost == pytest.approx(plain.cost + measuring)

    async def test_a_stream_is_limited_and_priced_too(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        client = client_for(server)
        plain, linked = [
            (
                await collect(
                    client.stream(
                        HEAD, asking(words), max_tokens=600, effort="low", tools=[SEARCH_TOOL]
                    )
                )
            )[-1]
            for words in ("hi", f"sum up {LINK}")
        ]
        assert isinstance(plain, StreamFinished)
        assert isinstance(linked, StreamFinished)
        assert LINK not in sent(server.asked[-1])
        assert linked.usage["cost"] > plain.usage["cost"]

    @pytest.mark.parametrize("server", [Server(status=500), Server(None)])
    async def test_one_that_cannot_be_measured_or_is_no_pdf_is_left_alone(
        self, server: Server
    ) -> None:
        result = await ask(client_for(server), asking(f"sum up {LINK}"))
        assert result.text == "Here you go."
        assert LINK in sent(server.asked[0])

    async def test_a_link_that_keeps_failing_is_not_tried_every_turn(self) -> None:
        server = Server(status=500)
        client = client_for(server)
        for _ in range(5):
            await ask(client, asking(f"sum up {LINK}"))
        assert len(server.measured) == MEASURE_TRIES
        assert len(server.asked) == 5

    async def test_nothing_is_measured_when_nothing_could_be_opened(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        await ask(client_for(server, fetch=False), asking(f"sum up {LINK}"))
        # A turn offering set_reminder alone carries no fetch tool.
        await ask(client_for(server), asking(f"sum up {LINK}"), tools=[REMINDER_TOOL])
        assert server.measured == []

    async def test_before_the_model_list_is_read_nothing_is_measured(self) -> None:
        server = Server(MAX_LINKED_PDF_PAGES + 1)
        client = client_for(server)
        client._models = {}  # noqa: SLF001
        await ask(client, asking(f"sum up {LINK}"))
        assert server.measured == []
