"""The Models API's listing, as it stood on 2026-12-21, for tests that need one.

Some of the sixteen models the live key listed: the ones that differ from
each other in what a request may carry, plus whichever a test adds.
"""

from __future__ import annotations

from typing import Any

import anthropic
import httpx2

from gptbot.llm.claude import ClaudeClient

ALL_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def listed(
    model_id: str,
    name: str,
    *,
    efforts: tuple[str, ...] = ALL_EFFORTS,
    adaptive: bool = True,
    code_execution: bool = True,
    fallbacks: tuple[str, ...] = (),
    lifecycle: str = "active",
) -> dict[str, Any]:
    def can(supported: bool) -> dict[str, bool]:
        return {"supported": supported}

    return {
        "id": model_id,
        "type": "model",
        "display_name": name,
        "created_at": "2026-11-01T00:00:00Z",
        "lifecycle": lifecycle,
        "line": None,
        "deprecated_at": None,
        "retires_at": None,
        "max_input_tokens": 1_000_000,
        "max_tokens": 128_000,
        "allowed_fallback_models": list(fallbacks) or None,
        "capabilities": {
            "batch": can(True),
            "citations": can(True),
            "code_execution": can(code_execution),
            "compaction": None,
            "context_management": {"supported": True},
            "effort": {
                "supported": bool(efforts),
                **{level: can(level in efforts) for level in ALL_EFFORTS},
            },
            "image_input": can(True),
            "pdf_input": can(True),
            "server_tools": {"supported": True},
            "structured_outputs": can(True),
            "thinking": {
                "supported": True,
                "types": {"adaptive": can(adaptive), "enabled": can(not adaptive)},
            },
        },
    }


LISTING = [
    listed("claude-fable-5-2", "Claude Fable 5.2", fallbacks=("claude-opus-4-8",)),
    listed("claude-haiku-5-5", "Claude Haiku 5.5"),
    listed("claude-sonnet-5-5", "Claude Sonnet 5.5", fallbacks=("claude-sonnet-5",)),
    listed(
        "claude-opus-5-6",
        "Claude Opus 5.6",
        fallbacks=("claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"),
    ),
    listed("claude-opus-5-5", "Claude Opus 5.5", fallbacks=("claude-opus-5",)),
    listed("claude-opus-5", "Claude Opus 5", fallbacks=("claude-opus-4-8",)),
    listed("claude-sonnet-4-6", "Claude Sonnet 4.6", efforts=("low", "medium", "high", "max")),
    listed(
        "claude-haiku-4-5-20251001",
        "Claude Haiku 4.5",
        efforts=(),
        adaptive=False,
        code_execution=False,
    ),
]


def page(models: list[dict[str, Any]] | None = None) -> httpx2.Response:
    data = LISTING if models is None else models
    return httpx2.Response(
        200, json={"data": data, "has_more": False, "first_id": None, "last_id": None}
    )


async def knowing_client(respond: Any = None, **options: Any) -> ClaudeClient:
    """A client that has read LISTING, and asks `respond` for everything else."""

    def serve(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/models":
            return page()
        assert respond is not None, f"unexpected request to {request.url.path}"
        answer: httpx2.Response = respond(request)
        return answer

    client = ClaudeClient(
        "test-key",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(serve)),
        **options,
    )
    await client.refresh_models()
    return client
