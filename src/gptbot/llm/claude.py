"""Claude API transport: one request, typed failures out.

Phase 17, PROJECT_PLAN.md 5.8. A chain entry written `anthropic:<model id>` is
called here rather than through OpenRouter, paid from the credit included with
a Claude subscription. The contract is OpenRouterClient's: `complete` returns
a `Completion`, `stream` yields `ContentDelta` and a final `StreamFinished`,
and every failure is one of the `LLMError` family, so the chain asks either
client the same way and learns no second vocabulary.

The official SDK rather than raw HTTP, with its retries off: the chain owns
retrying, and the SDK's default of two retries, timeouts included, would bring
back the multi-minute primary retries that finding 4 removed.

What the shape of each request rests on, measured by scripts/probe.py's
anthropic_* checks on 2026-10-26 rather than taken from documentation:

1. Thinking is adaptive and effort is always sent. On chat turns it spent 31
   to 91 tokens at every effort, so effort moves cost and length very little,
   and a 20-token budget still came back empty with `max_tokens` (finding 1).
2. The prompt cache held through two breakpoints, the end of the system
   prompt and the end of stored history: a repeat read all 5,050 tokens.
3. Search is Anthropic's server tool, up to three searches a turn. Two
   searches added 20,718 input tokens, $0.111 on Opus with no history at all;
   live, over cached history, a searched reply cost $0.082 against $0.027
   unsearched, about $0.05 a search. It was one a turn until a search that
   came back as an error left the model nothing to retry with (2026-10-26).
   Search and fetch are called directly, never from code (DIRECT_CALLS): the
   results arrive unfiltered, and a call past the cap fails alone.
4. `fallbacks: "default"` was accepted on Opus and on Haiku, so every request
   asks the server to re-run a classifier's decline on another Claude model.
5. One reply opened with two invisible U+FE00 variation selectors, which are
   dropped from the start of every reply.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import mimetypes
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import anthropic
import httpx2
from anthropic.types.beta import (
    BetaBashCodeExecutionToolResultBlock,
    BetaBashCodeExecutionToolResultError,
    BetaCitationCharLocation,
    BetaCitationPageLocation,
    BetaCitationsDelta,
    BetaCodeExecutionToolResultBlock,
    BetaCodeExecutionToolResultError,
    BetaFallbackBlock,
    BetaFallbackMessageIterationUsage,
    BetaMessage,
    BetaMessageIterationUsage,
    BetaRawContentBlockDeltaEvent,
    BetaRawContentBlockStartEvent,
    BetaServerToolUseBlock,
    BetaTextBlock,
    BetaTextDelta,
    BetaTextEditorCodeExecutionToolResultBlock,
    BetaTextEditorCodeExecutionToolResultError,
    BetaToolUseBlock,
    BetaUsage,
    BetaWebFetchBlock,
    BetaWebFetchToolResultBlock,
    BetaWebFetchToolResultErrorBlock,
    BetaWebSearchToolResultBlock,
    BetaWebSearchToolResultError,
)

from gptbot.llm import drawing, pdf_links, warming
from gptbot.llm.billed import with_bill
from gptbot.llm.changelog import CHANGELOG_TOOL_NAME
from gptbot.llm.claude_models import ClaudeModel, from_listing
from gptbot.llm.client import Completion, Message
from gptbot.llm.drawing import Drawn
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCreditExhausted,
    LLMCutOff,
    LLMError,
    LLMFileTooBig,
    LLMRateLimited,
    LLMRefused,
)
from gptbot.llm.image import ImageRequest
from gptbot.llm.markup import MARK_TOOL_NAME
from gptbot.llm.pdf_links import MAX_LINKED_PDF_PAGES, MEASURE_PROMPT
from gptbot.llm.providers import claude_entry, claude_model_id, is_claude
from gptbot.llm.reminder import REMINDER_TOOL_NAME
from gptbot.llm.search import MAX_SEARCHES, SEARCH_TOOL_NAME, Citation, ToolCall
from gptbot.llm.stream import ContentDelta, StreamFinished, Work, Working
from gptbot.llm.workspace import CODE_RULE, UPLOAD_PART, Workspace, safe_name, without_uploads
from gptbot.log import get_logger

log = get_logger(__name__)

PROVIDER = "anthropic"

FALLBACKS_BETA = "server-side-fallback-2026-07-01"
# A refusal before any output is charged only in these categories, and one after
# some always is ("How refusals are billed", read 2026-12-16, which says the
# list may change). Getting one wrong misstates /stats, never the bill.
BILLED_REFUSALS = frozenset({"bio", "frontier_llm", "reasoning_extraction"})
# Lets a request take its tools back with a closing system message, leaving the
# tool list, which leads the cached prefix, as it was. The answer after one of
# the bot's own functions is sent that way (ModelChain, _ToolOutcome.kept).
WITHDRAW_BETA = "inline-tools-2026-09-15"
# The models that take it, by a free token count on 2026-12-21: Sonnet 5, Opus
# 4.7 and older answer 400, and the Models API does not say which is which. A
# model missing here is sent that answer with no tools, as all were before.
WITHDRAWING_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    }
)
# How long a reply that arrives whole is waited for (_patience). Opus wrote 70
# to 110 tokens a second in the replies timed on 2026-12-17, so the pace leaves a
# slow hour room. The most is what the SDK waits by default.
WHOLE_REPLY_START_SECONDS = 60.0
SLOWEST_TOKENS_PER_SECOND = 30
WHOLE_REPLY_MAX_SECONDS = 600.0
CONNECT_SECONDS = 10.0
SEARCH_TOOL_TYPE = "web_search_20260318"
# Room for a second try after a search that fails and for a follow-up query.
# A failed search is an error block the model reads, not an exception, and at
# one use the model could only tell the chat it had hit a limit. The same cap
# as a turn searching through OpenRouter, so a turn searches at most this many
# times whichever API answers it.
SEARCH_MAX_USES = MAX_SEARCHES
FETCH_TOOL_TYPE = "web_fetch_20260318"
# A failed fetch counts, so at one use a dead link left nothing for the good
# one beside it. At three (2026-12-16) two pages can also be compared, or the
# best result of a search opened. Only tokens are charged for a page.
FETCH_MAX_USES = 3
# The newer web tools are called from code by default, to filter pages before
# the model reads them, and there one call past max_uses fails the whole run:
# on 2026-12-16 Fable 5.2 wrote one script of five searches against a cap of
# three, none came back, and the chat was told search was down. Called
# directly, only the calls past the cap fail, each as an error block.
DIRECT_CALLS = ("direct",)
# The web tools for a model that cannot run the newer ones, which filter pages
# with code of their own. Of the models listed on 2026-12-15, Haiku 4.5 alone.
BASIC_SEARCH_TOOL_TYPE = "web_search_20250305"
BASIC_FETCH_TOOL_TYPE = "web_fetch_20250910"
# A page's text is capped before it reaches the model, as search snippets are.
# An average page is about 2,500 tokens by Anthropic's count and an article or
# a story several times that: at 3,000, until 2026-12-16, those were cut short.
FETCH_MAX_CONTENT_TOKENS = 10_000
# That cap is on text alone: a linked PDF is read whole. One that looks like a
# PDF is measured first, and left out past a page limit (llm/pdf_links.py).
# Called from code, a fetched file comes back in the response without the
# model reading it, so measuring costs the question and not the pages: probed
# 2026-12-16 on Haiku 5.5, papers of 15 and 75 pages took 4 and 5 seconds and
# $0.001 each.
CODE_CALLS = ("code_execution_20260120",)
MEASURE_MAX_TOKENS = 1000
MEASURE_TIMEOUT_SECONDS = 20.0
# Tries at a link whose measuring fails before it is left unmeasured for good:
# it stays in the window for many turns, and each try holds one up.
MEASURE_TRIES = 2
# At most this many unmeasured links a request, and this many remembered.
MEASURED_PER_REQUEST = 3
REMEMBERED_PDFS = 256
# Code execution (Phase 20): Anthropic's sandbox, for exact sums and for files
# such as charts. Beside the web tools, despite the documentation's caution
# that two execution environments "can confuse the model": probed 2026-10-26,
# search, banter and a chart all came out right. Free on a request carrying
# search or fetch, otherwise against 1,550 free container hours a month.
CODE_TOOL_TYPE = "code_execution_20260521"
CODE_TOOL_NAME = "code_execution"
FETCH_TOOL_NAME = "web_fetch"
# An uploaded file is deleted when its turn ends; this is for one that was not.
UPLOAD_EXPIRES_SECONDS = 3600
# At most this many are sent to the chat after the reply; more would bury it.
# The rest are deleted unsent, like every file once the turn ends.
MAX_FILES = 4
# Functions that never bring the server tools with them. set_reminder is
# offered on nearly every turn since Phase 33 (past the budget and in a chat
# with search off too), and before it a turn offering nothing got no server
# tools: riding on it alone would put link reading and code execution, and
# their cost and data, on turns that never had them. read_changelog (Phase 36)
# is offered as widely, for the same reason.
_BARE_FUNCTIONS = frozenset({REMINDER_TOOL_NAME, CHANGELOG_TOOL_NAME, MARK_TOOL_NAME})


def carries_server_tools(functions: Sequence[str]) -> bool:
    """Whether a request offering these functions also gets the server tools."""
    return any(name not in _BARE_FUNCTIONS for name in functions)


# The result blocks that can carry a written file, in either shape.
_FILE_RESULTS = ("bash_code_execution_tool_result", "code_execution_tool_result")
# Every result block code execution answers in, and the error each can hold
# in place of a result, for claude_server_tool_failed.
_CODE_RESULTS = (
    BetaCodeExecutionToolResultBlock,
    BetaBashCodeExecutionToolResultBlock,
    BetaTextEditorCodeExecutionToolResultBlock,
)
_CODE_ERRORS = (
    BetaCodeExecutionToolResultError,
    BetaBashCodeExecutionToolResultError,
    BetaTextEditorCodeExecutionToolResultError,
)
# What each server tool is to somebody waiting (core/progress.py).
_WORK: dict[str, Work] = {
    CODE_TOOL_NAME: "code",
    "bash_code_execution": "code",
    "text_editor_code_execution": "code",
    SEARCH_TOOL_NAME: "search",
    FETCH_TOOL_NAME: "read",
}
# For claude_code_ran: the file editor's own words, the only ones it may log, as
# a shell command is under the same key. And how many results it names.
_EDITOR_COMMANDS = ("view", "create", "str_replace", "insert")
_VIEWED_TYPES = ("text", "image", "pdf")
LOGGED_RUNS = 5
# What a run says, on stderr and with a failing exit code rather than an error
# block, when its code called a server tool past that tool's max_uses. Seen
# 2026-12-16. Logged under a code of the bot's own, since the API gives none.
_LIMIT_MESSAGE = "Server tool use limit exceeded"
LIMIT_IN_CODE = "tool_limit_exceeded_in_code"
# What Telegram takes from a bot (PTB's FileSizeLimit.FILESIZE_UPLOAD, which a
# test holds it to). 20 MB until 2026-12-17, which dropped files Telegram
# would have taken.
MAX_FILE_BYTES = 50_000_000


@dataclass(frozen=True)
class SandboxFile:
    """A file code execution wrote, downloaded for the chat."""

    name: str
    mime_type: str
    data: bytes

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


# A server tool that runs long ends the response with `pause_turn`, and the
# turn is resumed by sending it back. Bounded, so a loop cannot bill forever.
MAX_CONTINUATIONS = 3

# Cache diagnostics (GA 2026-09-23, no beta header): a request carrying
# `diagnostics` names the previous response of its conversation, and the API
# says where the two requests diverged, so a cache miss says why. The
# previous response is remembered per chat and model, in memory, for this
# many conversations; a restart forgets them all and the next request in each
# opts in afresh with null, which is all a first turn ever sends.
DIAGNOSED_CONVERSATIONS = 512

# How long a cache entry lives after the last request that wrote or read it.
# "5m" is the API's default. "1h" writes at 2x the input price instead of
# 1.25x, and pays for itself when requests sharing a prefix arrive 5 to 60
# minutes apart, which a group chat's replies, and every chime (never within
# ten minutes of the bot's last reply), do. See PROJECT_PLAN.md 5.8.
CacheTTL = Literal["5m", "1h"]

# Dollars per million tokens: input, 5-minute cache write, 1-hour cache write,
# cache read, output. Thinking bills as output. The Messages API returns
# tokens rather than a cost, so this table is the only way to price a call,
# against the rule that cost comes from the response: checked against the
# Console's Cost page on 2026-10-26 ($0.2756 by this table, $0.28 billed).
# Check it again after any model or price change. A model missing here is
# priced as unknown, never as free, and is never offered to a chat. Every
# model the key listed on 2026-12-21 is here, by the ID the API returns.
# scripts/probe.py keeps its own copy; a test holds the two equal.
CLAUDE_PRICES: dict[str, tuple[float, float, float, float, float]] = {
    "claude-opus-5-6": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-opus-5-5": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
    "claude-fable-5-2": (8.0, 10.0, 16.0, 0.20, 40.0),
    "claude-fable-5-1": (10.0, 12.5, 20.0, 0.25, 50.0),
    "claude-fable-5": (10.0, 12.5, 20.0, 1.0, 50.0),
    # Refusal fallbacks ("fallbacks": "default") can answer from these, and
    # sticky routing keeps a conversation there for about an hour: two replies
    # served by claude-opus-4-8 (2026-10-26 and 27) were stored unpriced and
    # counted as $0. Added 2026-12-02 from the price list: writes 1.25x and 2x
    # input, reads 0.1x (Sonnet 5.5's 0.05x).
    "claude-opus-5": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-8": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-sonnet-5-6": (2.0, 2.5, 4.0, 0.10, 10.0),
    "claude-sonnet-5-5": (2.0, 2.5, 4.0, 0.10, 10.0),
    "claude-sonnet-5": (2.0, 2.5, 4.0, 0.20, 10.0),
    "claude-opus-4-7": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-6": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-5-20251101": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-sonnet-4-6": (3.0, 3.75, 6.0, 0.30, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 1.25, 2.0, 0.10, 5.0),
}
# A model that costs more past a prompt size: that size in tokens, cache reads
# and writes included, and what the whole request then costs.
CLAUDE_LONG_PRICES: dict[str, tuple[int, tuple[float, float, float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 0.625, 1.0, 0.05, 2.50)),
}
WEB_SEARCH_FEE = 0.01

# What the bot's finish_reason vocabulary calls each stop_reason, so that
# EmptyCompletion.starved and the logs read the same for either API.
FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "refusal",
    "pause_turn": "pause_turn",
}
# How the 5.6 models end an answer that never came to match the output_schema it
# was held to, with a 200. What did arrive is a fragment, never to be parsed.
SCHEMA_FAILED = "schema_enforcement_failed"

_VARIATION_SELECTORS = "".join(chr(point) for point in range(0xFE00, 0xFE10))
_DATA_URL = re.compile(r"data:(?P<media>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)", re.DOTALL)
# "You will regain access on 2026-09-01 at 00:00 UTC", in both limit messages.
_REGAIN = re.compile(r"(\d{4}-\d{2}-\d{2}) at (\d{2}):(\d{2}) UTC")
# The out-of-credit response, whose status Anthropic's errors page does not
# give. Matched on the documented text, and logged with its raw type.
_CREDIT_GONE = ("credit balance is too low", "reached your specified")


def claude_cost(
    model: str, usage: BetaUsage | BetaMessageIterationUsage | BetaFallbackMessageIterationUsage
) -> float | None:
    """A response's price from CLAUDE_PRICES, or None for a model not in it.

    Cache writes are priced by lifetime from the usage's own breakdown. Any
    write the breakdown does not account for is priced as a 5-minute one,
    which is also what a server tool's automatic write after its results is.
    """
    prices = CLAUDE_PRICES.get(claude_model_id(model))
    if prices is None:
        # Totals count a missing cost as nothing, so say it: the next model a
        # fallback answers from is only caught here.
        log.warning("claude_unpriced", model=model)
        return None
    written = usage.cache_creation_input_tokens or 0
    long = CLAUDE_LONG_PRICES.get(claude_model_id(model))
    if long is not None:
        prompt = (usage.input_tokens or 0) + written + (usage.cache_read_input_tokens or 0)
        prices = long[1] if prompt > long[0] else prices
    rate_in, rate_write_5m, rate_write_1h, rate_read, rate_out = prices
    breakdown = usage.cache_creation
    hour = int(getattr(breakdown, "ephemeral_1h_input_tokens", 0) or 0) if breakdown else 0
    tokens = (
        (usage.input_tokens or 0) * rate_in
        + hour * rate_write_1h
        + max(written - hour, 0) * rate_write_5m
        + (usage.cache_read_input_tokens or 0) * rate_read
        + (usage.output_tokens or 0) * rate_out
    )
    return tokens / 1_000_000 + _searches(usage) * WEB_SEARCH_FEE


def cache_control(ttl: CacheTTL) -> dict[str, str]:
    """The marker for a cache breakpoint with lifetime `ttl`."""
    return {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}


def to_claude(
    messages: Sequence[Message], *, cache_ttl: CacheTTL = "5m"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The bot's chat-completions messages as the Messages API takes them.

    Returns the system blocks and the turns. System messages become the
    top-level system prompt. Image parts become image blocks. A leading
    assistant turn, which a trimmed history can start with, is dropped,
    because a conversation has to open with the user. Empty turns are dropped
    too, because the API refuses an empty text block.

    Two cache breakpoints: the end of the system prompt and the end of stored
    history, the turn before the current one. What rides the current turn
    (the date, kept chatter, recall, facts) sits after both, so it never
    spoils the cache. Both carry `cache_ttl`: the API requires a longer
    lifetime to come before a shorter one, and a server tool's automatic
    5-minute write after its results comes after both.
    """
    marker = cache_control(cache_ttl)
    system_texts: list[str] = []
    turns: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            text = content if isinstance(content, str) else _joined_text(content)
            if text.strip():
                system_texts.append(text)
            continue
        if role not in ("user", "assistant"):
            continue
        blocks = _blocks(content)
        if not blocks or (role == "assistant" and not turns):
            continue
        turns.append({"role": role, "content": blocks})
    if len(turns) >= 2:
        last = turns[-2]["content"][-1]
        turns[-2]["content"][-1] = {**last, "cache_control": marker}
    system = (
        [{"type": "text", "text": "\n\n".join(system_texts), "cache_control": marker}]
        if system_texts
        else []
    )
    return system, turns


def function_names(tools: Sequence[dict[str, Any]]) -> list[str]:
    """The names of the functions in a chain-shaped tool list, order kept."""
    return [str((tool.get("function") or {}).get("name")) for tool in tools]


def claude_tools(
    tools: Sequence[dict[str, Any]],
    *,
    fetch: bool = False,
    location: Mapping[str, str] | None = None,
    code: bool = False,
    blocked: Sequence[str] = (),
    dynamic: bool = True,
) -> list[dict[str, Any]]:
    """The functions the chain offers, as Messages API tools, order kept.

    `web_search` becomes Anthropic's server tool: the model searches and
    answers in one request, rather than asking the bot to search for it. Any
    other function stays a tool the bot runs, such as `generate_image`.
    `fetch` adds the server tool that reads a link, after the rest, so the
    cached front of the request does not move for chats without it.
    `location` is where search takes the asker to be (LLM_WEB_SEARCH_CITY and
    the rest), sent with the search tool when any part of it is set. `code`
    adds code execution last, for the same cache reason as fetch.
    `blocked` is LLM_WEB_SEARCH_BLOCKED_DOMAINS, on search and fetch alike.
    `dynamic` off is for a model that refuses the newer web tools. The newer
    ones are held to direct calls (DIRECT_CALLS); the older know no other kind.
    """
    callers = {"allowed_callers": list(DIRECT_CALLS)} if dynamic else {}
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") or {}
        name = function.get("name")
        if name == SEARCH_TOOL_NAME:
            search: dict[str, Any] = {
                "type": SEARCH_TOOL_TYPE if dynamic else BASIC_SEARCH_TOOL_TYPE,
                "name": SEARCH_TOOL_NAME,
                "max_uses": SEARCH_MAX_USES,
                **callers,
            }
            if location:
                search["user_location"] = {"type": "approximate", **location}
            if blocked:
                search["blocked_domains"] = list(blocked)
            converted.append(search)
        elif isinstance(name, str):
            converted.append(
                {
                    "name": name,
                    "description": function.get("description") or "",
                    "input_schema": function.get("parameters")
                    or {"type": "object", "properties": {}},
                }
            )
    if fetch:
        converted.append(
            {
                "type": FETCH_TOOL_TYPE if dynamic else BASIC_FETCH_TOOL_TYPE,
                "name": FETCH_TOOL_NAME,
                "max_uses": FETCH_MAX_USES,
                "max_content_tokens": FETCH_MAX_CONTENT_TOKENS,
                **callers,
                # Off by default for fetch, unlike search. On, an answer about
                # a posted page can quote it, and _citations credits the page.
                "citations": {"enabled": True},
                **({"blocked_domains": list(blocked)} if blocked else {}),
            }
        )
    if code:
        converted.append({"type": CODE_TOOL_TYPE, "name": CODE_TOOL_NAME})
    return converted


def withdraws_tools(model: str) -> bool:
    """Whether the chain entry `model` can be sent its tools and told they are gone."""
    return is_claude(model) and claude_model_id(model) in WITHDRAWING_MODELS


class ClaudeClient:
    """Wrapper over the Messages API, stateless but for cache diagnostics.

    Owns no retry policy, like OpenRouterClient: deciding what a failure means
    for the turn is the chain's job. `model` is always the chain's entry, with
    its `anthropic:` prefix, and the completion names its model the same way,
    so /retry, /model and the usage table can match it back to the chain.

    The one thing it remembers is the last response id of each chat's reply
    conversation, which only the `diagnostics` object reads. One client is
    shared by every chat and every chain view, and lives as long as the
    process, which is why that small map lives here.
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 120.0,
        web_fetch: bool = False,
        cache_ttl: CacheTTL = "5m",
        search_location: Mapping[str, str] | None = None,
        code_execution: bool = False,
        http_client: httpx2.AsyncClient | None = None,
        blocked_domains: Sequence[str] = (),
        warm_pings: int = 0,
    ) -> None:
        self._timeout = timeout
        self._web_fetch = web_fetch
        self._code_execution = code_execution
        self._cache_ttl: CacheTTL = cache_ttl
        # Fixed for the life of the process, like the rest of the tool list,
        # which rides at the front of the cached prefix.
        self._search_location = dict(search_location or {})
        self._blocked_domains = tuple(blocked_domains)
        # (chat, model id) to the last response id, oldest first.
        self._previous: dict[tuple[int, str], str] = {}
        # (chat, model entry) to the front of its last reply's request, for
        # keep_warm. Empty unless pings are on and the cache lasts an hour.
        self._warm_pings = warm_pings if cache_ttl == "1h" else 0
        self._warm: dict[tuple[int, str], warming.Kept] = {}
        # How many pages each measured PDF link has, None for one that is no
        # PDF or would not open, oldest first.
        self._pdf_pages: dict[str, int | None] = {}
        # Failed tries at a link not measured yet.
        self._pdf_failures: dict[str, int] = {}
        # What the Models API last said, by chain entry. Empty until a read
        # lands, when every request goes out as it did before there was one.
        self._models: dict[str, ClaudeModel] = {}
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, max_retries=0, timeout=timeout, http_client=http_client
        )

    def server_tools(
        self, *, structured: bool = False, functions: Sequence[str] | None = None
    ) -> list[str]:
        """The server tools this client adds to a request that offers tools, in order.

        The one place that decides, so the chain's log line names what was
        actually sent. Neither rides beside structured output (`structured`):
        the fetch tool turns citations on, which the API refuses with an
        output format (400), and a JSON answer has no use for a sandbox.
        `functions` names the functions the request offers: offering only
        set_reminder adds none (`carries_server_tools`). None asks what is
        switched on, whatever a request would offer.
        """
        if structured or (functions is not None and not carries_server_tools(functions)):
            return []
        added = [FETCH_TOOL_NAME] if self._web_fetch else []
        if self._code_execution:
            added.append(CODE_TOOL_NAME)
        return added

    def runs_code(self, model: str) -> bool:
        """Whether a request to `model` may carry code execution: the owner's switch, and it can."""
        known = self._models.get(model)
        return self._code_execution and (known is None or known.dynamic_tools)

    def _sandboxed(
        self,
        model: str,
        tools: Sequence[dict[str, Any]] | None,
        *,
        structured: bool = False,
        withdraw: bool | frozenset[str] = False,
    ) -> bool:
        """Whether this request really carries a code execution tool the model can use.

        Only then may it carry an uploaded file, which is otherwise a 400, or
        name a sandbox. Not an answer whose tools were all taken back.
        """
        if not tools or withdraw is True or not self.runs_code(model):
            return False
        return CODE_TOOL_NAME in self.server_tools(
            structured=structured, functions=function_names(tools)
        )

    @property
    def blocked_domains(self) -> tuple[str, ...]:
        """LLM_WEB_SEARCH_BLOCKED_DOMAINS, which the fetch tool will not read."""
        return self._blocked_domains

    async def aclose(self) -> None:
        await self._client.close()

    async def _within_pdf_limit(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None,
        *,
        structured: bool = False,
    ) -> tuple[Sequence[Message], float]:
        """The messages with every link to an over-long PDF taken out, and what measuring cost.

        Only for a request that carries the fetch tool. All of it is read, not
        only the newest turn: a link in history or in a kept group message can
        be opened too. A link that could not be measured is left alone. Not
        caught: a PDF whose address does not say it is one, and one that a
        search turned up.
        """
        if not tools or FETCH_TOOL_NAME not in self.server_tools(
            structured=structured, functions=function_names(tools)
        ):
            return messages, 0.0
        links = list(
            dict.fromkeys(link for m in reversed(messages) for link in pdf_links.in_message(m))
        )
        unknown = [link for link in links if link not in self._pdf_pages][:MEASURED_PER_REQUEST]
        cost = sum(await asyncio.gather(*(self._measure_pdf(link) for link in unknown)))
        long = {
            link: pages
            for link in links
            if (pages := self._pdf_pages.get(link)) is not None and pages > MAX_LINKED_PDF_PAGES
        }
        if not long:
            return messages, cost
        log.info("linked_pdf_withheld", links=len(long), pages=max(long.values()))
        return [pdf_links.without(m, long) for m in messages], cost

    def _remember_pages(self, link: str, pages: int | None) -> None:
        self._pdf_failures.pop(link, None)
        self._pdf_pages[link] = pages
        while len(self._pdf_pages) > REMEMBERED_PDFS:
            del self._pdf_pages[next(iter(self._pdf_pages))]

    def _not_measured(self, link: str, error: str) -> None:
        tries = self._pdf_failures.get(link, 0) + 1
        log.warning("linked_pdf_unmeasured", error=error, tries=tries)
        if tries >= MEASURE_TRIES:
            self._remember_pages(link, None)
        else:
            self._pdf_failures[link] = tries

    async def _measure_pdf(self, link: str) -> float:
        """Remember how many pages the PDF at `link` has, and return what asking cost.

        Asked of the cheapest model that can run code. Anthropic fetches the
        file, never this host. A link that fails MEASURE_TRIES times is taken
        as unmeasurable, and no failure reaches the turn. The link is never logged: it may
        carry a token.
        """
        able = [m for m in self.offered() if m.dynamic_tools]
        if not able:
            return 0.0
        entry = min(able, key=lambda m: CLAUDE_PRICES[claude_model_id(m.entry)][0]).entry
        fetch: dict[str, Any] = {
            "type": FETCH_TOOL_TYPE,
            "name": FETCH_TOOL_NAME,
            "max_uses": 1,
            "allowed_callers": list(CODE_CALLS),
        }
        if self._blocked_domains:
            fetch["blocked_domains"] = list(self._blocked_domains)
        params: dict[str, Any] = {
            "model": claude_model_id(entry),
            "max_tokens": MEASURE_MAX_TOKENS,
            "timeout": MEASURE_TIMEOUT_SECONDS,
            "tools": [fetch],
            "messages": [{"role": "user", "content": MEASURE_PROMPT.format(link=link)}],
        }
        effort = self.effort_for(entry, "low")
        if effort is not None:
            params["output_config"] = {"effort": effort}
        try:
            response = await self._client.beta.messages.create(**params)
        except anthropic.APIError as exc:
            self._not_measured(link, type(exc).__name__)
            return 0.0
        cost = claude_cost(response.model, response.usage) or 0.0
        fetched = next(
            (b.content for b in response.content if isinstance(b, BetaWebFetchToolResultBlock)),
            None,
        )
        if fetched is None:
            self._not_measured(link, "nothing fetched")
            return cost
        pages = await pdf_links.page_count(fetched)
        self._remember_pages(link, pages)
        log.info("linked_pdf_measured", pages=pages, model=entry, cost_usd=cost)
        return cost

    async def refresh_models(self) -> None:
        """Read which models this key can call. LLMError on failure, keeping the last read.

        Free, and for a job rather than a turn. A listing that comes back
        empty is a failure too: believed, it would undo every chat's pin.
        """
        try:
            listed = [
                model async for model in self._client.beta.models.list(betas=[FALLBACKS_BETA])
            ]
        except anthropic.APIError as exc:
            raise LLMError(f"could not list the Claude models: {type(exc).__name__}") from exc
        models = from_listing(listed)
        if not models:
            raise LLMError("the Claude models listing was empty")
        self._models = models

    @property
    def models_read(self) -> bool:
        """Whether a listing has landed since the process started."""
        return bool(self._models)

    def offered(self) -> list[ClaudeModel]:
        """The models a chat may choose, newest first: listed, and priced here.

        One with no price would be stored at no cost and counted as $0.
        """
        return [m for m in self._models.values() if claude_model_id(m.entry) in CLAUDE_PRICES]

    def unpriced(self) -> list[str]:
        """The listed models left out of `offered` for having no price."""
        return [m for m in self._models if claude_model_id(m) not in CLAUDE_PRICES]

    def effort_for(self, model: str, wanted: str) -> str | None:
        """The effort a request to `model` carries when `wanted` is asked for."""
        known = self._models.get(model)
        return wanted if known is None else known.effort(wanted)

    def _params(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        effort: str,
        tools: Sequence[dict[str, Any]] | None,
        output_schema: dict[str, Any] | None = None,
        chat_id: int | None = None,
        withdraw: bool | frozenset[str] = False,
        container: str | None = None,
    ) -> dict[str, Any]:
        boxed = self._sandboxed(
            model, tools, structured=output_schema is not None, withdraw=withdraw
        )
        if not boxed:
            messages = without_uploads(messages)
        system, turns = to_claude(messages, cache_ttl=self._cache_ttl)
        known = self._models.get(model)
        sent = self.effort_for(model, effort)
        output_config: dict[str, Any] = {} if sent is None else {"effort": sent}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        params: dict[str, Any] = {
            "model": claude_model_id(model),
            "max_tokens": max_tokens,
            "messages": turns,
        }
        if output_config:
            params["output_config"] = output_config
        if known is None or known.falls_back:
            params["betas"] = [FALLBACKS_BETA]
            params["fallbacks"] = "default"
        if known is not None and known.adaptive:
            # What the newer models do unasked. The 4.6 to 4.8 ones do not
            # think at all without it, whatever the effort.
            params["thinking"] = {"type": "adaptive"}
        if system:
            params["system"] = system
        if tools:
            added = self.server_tools(
                structured=output_schema is not None, functions=function_names(tools)
            )
            params["tools"] = claude_tools(
                tools,
                fetch=FETCH_TOOL_NAME in added,
                location=self._search_location,
                # Listed as unable to run code: no sandbox for it either.
                code=CODE_TOOL_NAME in added and self.runs_code(model),
                blocked=self._blocked_domains,
                dynamic=known is None or known.dynamic_tools,
            )
            if system and any(tool["name"] == CODE_TOOL_NAME for tool in params["tools"]):
                # By the tool list alone, as an answer whose tools are taken
                # back must open with the same bytes as the request before it.
                system[0]["text"] += f"\n\n{CODE_RULE}"
            if withdraw:
                # After the last user turn and past both breakpoints, so the
                # request matches the one before it up to the current turn.
                names = [str(tool["name"]) for tool in params["tools"]]
                turns.append(_withdrawal([n for n in names if withdraw is True or n in withdraw]))
                params["betas"] = [*params.get("betas", []), WITHDRAW_BETA]
        if container is not None and boxed:
            # Outside the prompt too: naming it reads the same cache.
            params["container"] = container
        if chat_id is not None:
            # A top-level field, outside the prompt: the cached prefix does
            # not move. Null on a conversation's first request, which opts in.
            previous = self._previous.get((chat_id, claude_model_id(model)))
            params["diagnostics"] = {"previous_message_id": previous}
        return params

    def _diagnosed(
        self, model: str, chat_id: int | None, response: BetaMessage, *, continuation: int
    ) -> None:
        """Remember a diagnosed conversation's newest response, and log a miss it explains.

        Logged only when the API names a reason: the type, its estimate of
        the input tokens past the divergence (on the `*_changed` types), and
        what the cache actually read and wrote, never any content. A reason
        of null means the comparison was still running, and says nothing.
        """
        if chat_id is None:
            return
        key = (chat_id, claude_model_id(model))
        self._previous.pop(key, None)
        self._previous[key] = response.id
        while len(self._previous) > DIAGNOSED_CONVERSATIONS:
            del self._previous[next(iter(self._previous))]
        reason = response.diagnostics.cache_miss_reason if response.diagnostics else None
        if reason is None:
            return
        log.info(
            "claude_cache_diagnosis",
            model=model,
            chat_id=chat_id,
            reason=reason.type,
            missed_tokens=getattr(reason, "cache_missed_input_tokens", None),
            cached_tokens=response.usage.cache_read_input_tokens or 0,
            written_tokens=response.usage.cache_creation_input_tokens or 0,
            continuation=continuation,
        )

    def _keep_prefix(
        self,
        model: str,
        chat_id: int | None,
        params: dict[str, Any],
        response: BetaMessage,
        asked_at: dt.datetime,
    ) -> None:
        """Note the front of a reply's request, for keep_warm to renew.

        Only a request that offered tools, which every ordinary reply's does:
        an answer sent lean, a chime and a /compare have a front no later turn
        reads. Not one whose tools were taken back, a moment after the request
        that is noted. Nor an answer another model gave, whose cache is its own.
        """
        if not self._warm_pings or chat_id is None or "tools" not in params:
            return
        if WITHDRAW_BETA in params.get("betas", []) or response.model != params["model"]:
            return
        key = (chat_id, model)
        kept = warming.ping_params(params)
        if kept is None:
            # A photo's turn leaves the last text turn's entry as it was, still
            # the one the next reads, and the chat in use.
            if key in self._warm:
                self._warm[key].pings = 0
            return
        self._warm.pop(key, None)
        self._warm[key] = warming.Kept(kept, asked_at)
        while len(self._warm) > DIAGNOSED_CONVERSATIONS:
            del self._warm[next(iter(self._warm))]

    def forget_chat(self, chat_id: int) -> None:
        """Drop what is kept of a chat's conversation: it was cleared, or has another ID now."""
        for key in [key for key in self._warm if key[0] == chat_id]:
            del self._warm[key]

    async def keep_warm(self, now: dt.datetime | None = None) -> list[warming.Ping]:
        """Renew every cache entry about to expire, and say what each ping cost.

        Never raises. A ping that fails or reads nothing is that chat's last
        until its next reply: the entry is gone, and renewing it would be
        billed as writing it.
        """
        moment = now or dt.datetime.now(tz=dt.UTC)
        pings: list[warming.Ping] = []
        for key, kept in list(self._warm.items()):
            if warming.over(kept, moment, self._warm_pings):
                self._warm.pop(key, None)
                continue
            if not warming.due(kept, moment):
                continue
            chat_id, model = key
            if warming.day_turned(kept, moment):
                log.info("cache_warm_skipped", chat_id=chat_id, reason="day turned")
                self._warm.pop(key, None)
                continue
            sent_at = now or dt.datetime.now(tz=dt.UTC)
            try:
                response = await self._client.beta.messages.create(**kept.params)
            except anthropic.APIError as exc:
                log.warning("cache_warm_failed", chat_id=chat_id, error=str(exc)[:200])
                if self._warm.get(key) is kept:
                    del self._warm[key]
                continue
            usage = _usage([response])
            read = usage["prompt_tokens_details"]["cached_tokens"]
            wrote = usage["prompt_tokens_details"]["cache_write_tokens"]
            pings.append(
                warming.Ping(chat_id, model, usage["prompt_tokens"], read, wrote, usage["cost"])
            )
            kept.used_at, kept.pings = sent_at, kept.pings + 1
            renewed = read > 0 and wrote == 0
            log.info(
                "cache_warmed" if renewed else "cache_warm_missed",
                chat_id=chat_id,
                model=model,
                ping=kept.pings,
                cached_tokens=read,
                written_tokens=wrote,
                cost_usd=usage["cost"],
            )
            if not renewed and self._warm.get(key) is kept:
                del self._warm[key]
        return pings

    async def complete(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        effort: str,
        tools: Sequence[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        withdraw: bool | frozenset[str] = False,
        container: str | None = None,
    ) -> Completion:
        """One buffered turn, resumed after `pause_turn` until it ends.

        `output_schema` constrains the reply to JSON matching it (structured
        output), for the chime check's answer. `chat_id` names the chat whose
        reply this is, and opts the request into cache diagnostics. `written`
        is the turn's record of every file code execution wrote, added to as
        each response lands, so a file survives in it even when the turn
        then fails: the caller deletes them all. `container` names the
        sandbox of an earlier turn to carry on in. `withdraw` sends `tools`
        and takes them back, for an answer that may call none but should read
        the cache of the request that could (withdraws_tools). A set of names
        takes back only those, and the rest may be called.
        """
        messages, measuring = await self._within_pdf_limit(
            messages, tools, structured=output_schema is not None
        )
        params = self._params(
            model,
            messages,
            max_tokens=max_tokens,
            effort=effort,
            tools=tools,
            output_schema=output_schema,
            chat_id=chat_id,
            withdraw=withdraw,
            container=container,
        )
        named = params.get("container")
        sent = params
        patience = self._patience(max_tokens)
        asked_at = dt.datetime.now(tz=dt.UTC)
        parts: list[BetaMessage] = []
        for _ in range(MAX_CONTINUATIONS + 1):
            try:
                response = await self._client.beta.messages.create(**params, timeout=patience)
            except anthropic.APIError as exc:
                if not parts and _names_container(exc, params):
                    params = sent = _without_container(params)
                    continue
                raise self._error(exc, waited=patience.read) from exc
            _note_written(written, file_ids([response]))
            self._diagnosed(model, chat_id, response, continuation=len(parts))
            if not parts:
                self._keep_prefix(model, chat_id, sent, response, asked_at)
            parts.append(response)
            if response.stop_reason != "pause_turn":
                break
            params = _resumed(params, response)

        _log_tool_failures(model, parts)
        _log_code_runs(model, parts)
        last = parts[-1]
        text = _without_leading_selectors(_passages(parts))
        # A withdrawn function cannot run, so a call to one is no answer.
        calls = _callable(_tool_calls(last), withdraw)
        files = self._to_send(parts)
        if last.stop_reason == "refusal":
            raise _billed(_refusal(last), last, parts, measuring)
        if last.stop_reason == SCHEMA_FAILED:
            # Only here, as stream() is never given a schema.
            cut = LLMCutOff("the answer never matched its schema", chars=len(text))
            raise _billed(cut, last, parts, measuring)
        if not text and not calls and not files:
            # A file with no words is an answer: retried, the code would run
            # again, and no model past this one can make the file at all.
            raise _billed(_empty(last, parts), last, parts, measuring)
        usage = _usage(parts, extra=measuring)
        return Completion(
            text=text,
            # Read from the response: with refusal fallbacks the server may
            # answer from a model other than the one asked.
            model=claude_entry(last.model),
            provider=PROVIDER,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            reasoning_tokens=usage["completion_tokens_details"]["reasoning_tokens"],
            cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
            cache_write_tokens=usage["prompt_tokens_details"]["cache_write_tokens"],
            cost=usage["cost"],
            citations=_citations(parts),
            web_searches=usage["server_tool_use"]["web_search_requests"],
            tool_calls=calls,
            files=files,
            workspace=_workspace(parts, named, refused="container" not in sent),
            finish_reason=FINISH_REASONS.get(str(last.stop_reason), last.stop_reason),
        )

    async def stream(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        effort: str,
        tools: Sequence[dict[str, Any]] | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        withdraw: bool | frozenset[str] = False,
        container: str | None = None,
    ) -> AsyncIterator[ContentDelta | Working | StreamFinished]:
        """Yield the answer as it arrives, then one StreamFinished.

        A Working as each server tool starts says what the silence is. Errors
        are raised, not yielded, as OpenRouterClient's are, so a failure
        before the first fragment is a plain failed request the chain may
        retry elsewhere. Thinking deltas are dropped, never shown. A turn that
        pauses for a server tool is resumed in the same stream: the text so
        far stays on screen and the rest follows it. `chat_id`, `written`,
        `container` and `withdraw` are as for complete(); the diagnosis arrives on
        the stream's first event, and a file is noted the moment its result block starts, since
        a stream cut short never reaches its final message.
        """
        messages, measuring = await self._within_pdf_limit(messages, tools)
        params = self._params(
            model,
            messages,
            max_tokens=max_tokens,
            effort=effort,
            tools=tools,
            chat_id=chat_id,
            withdraw=withdraw,
            container=container,
        )
        named = params.get("container")
        sent = params
        asked_at = dt.datetime.now(tz=dt.UTC)
        parts: list[BetaMessage] = []
        shown = False
        # For the paragraph break complete() puts between passages a server
        # tool separates (_passages): whether one ran since the last text,
        # and the last text shown.
        between = False
        tail = ""
        # The opening of another model's part, held until it has a letter or a
        # digit to judge it by: None when none has taken over.
        opening: str | None = None
        # The pages the text block being written cites. They arrive before its
        # words (probed 2026-12-17), one block to a passage.
        citing: list[Citation] = []
        for _ in range(MAX_CONTINUATIONS + 1):
            try:
                async with self._client.beta.messages.stream(**params) as events:
                    async for event in events:
                        if isinstance(event, BetaRawContentBlockStartEvent):
                            _note_written(written, _block_files(event.content_block))
                            citing = []
                            if isinstance(event.content_block, BetaFallbackBlock):
                                _log_takeover(event.content_block, shown=shown)
                                opening = "" if shown else None
                                between = False
                                continue
                            between = between or _ran_server_tool(event.content_block)
                            if isinstance(event.content_block, BetaServerToolUseBlock):
                                kind = _WORK.get(event.content_block.name)
                                if kind is not None:
                                    yield Working(kind)
                            continue
                        if not isinstance(event, BetaRawContentBlockDeltaEvent):
                            continue
                        if isinstance(event.delta, BetaCitationsDelta):
                            cited = event.delta.citation
                            _add_citation(
                                citing, getattr(cited, "url", None), getattr(cited, "title", None)
                            )
                            continue
                        if not isinstance(event.delta, BetaTextDelta):
                            continue
                        text = event.delta.text
                        if not shown:
                            text = _without_leading_selectors(text)
                        if not text:
                            continue
                        if opening is not None:
                            opening = _without_leading_selectors(opening + text)
                            if not any(char.isalnum() for char in opening):
                                continue
                            tail = opening
                            yield ContentDelta(opening, takes_over=True)
                            opening = None
                            continue
                        if between and _needs_break(tail, text):
                            yield ContentDelta("\n\n")
                        between = False
                        shown = True
                        tail = text
                        yield ContentDelta(text, sources=tuple(dict.fromkeys(citing)))
                    final = await events.get_final_message()
                    if opening:
                        yield ContentDelta(opening, takes_over=True)
                        opening = None
            except anthropic.APIError as exc:
                if not parts and not shown and _names_container(exc, params):
                    params = sent = _without_container(params)
                    continue
                raise self._error(exc) from exc
            _note_written(written, file_ids([final]))
            self._diagnosed(model, chat_id, final, continuation=len(parts))
            if not parts:
                self._keep_prefix(model, chat_id, sent, final, asked_at)
            parts.append(final)
            if final.stop_reason != "pause_turn":
                break
            params = _resumed(params, final)

        _log_tool_failures(model, parts)
        _log_code_runs(model, parts)
        last = parts[-1]
        # A withdrawn function cannot run, so a call to one is no answer.
        calls = _callable(_tool_calls(last), withdraw)
        files = self._to_send(parts)
        if last.stop_reason == "refusal":
            raise _billed(_refusal(last), last, parts, measuring)
        if not shown and not calls and not files:
            # As in complete(): a file with no words is an answer.
            raise _billed(_empty(last, parts), last, parts, measuring)
        yield StreamFinished(
            model=claude_entry(last.model),
            provider=PROVIDER,
            finish_reason=FINISH_REASONS.get(str(last.stop_reason), last.stop_reason),
            usage=_usage(parts, extra=measuring),
            citations=_citations(parts),
            tool_calls=calls,
            files=files,
            workspace=_workspace(parts, named, refused="container" not in sent),
        )

    async def draw(self, model: str, request: ImageRequest, *, written: list[str]) -> Drawn:
        """Draw `request` with code, in a sandbox of its own (llm/drawing.py).

        Nothing of the conversation is sent. Each file is noted in `written`
        as its block arrives, as in stream(), and the caller deletes them all.
        A drawing that came to nothing is returned rather than raised, since
        it was billed; LLMError is for a request that failed, or ran past
        TIMEOUT_SECONDS, and reported no usage.
        """
        params = self._params(
            model,
            [{"role": "user", "content": drawing.instructions(request)}],
            max_tokens=drawing.MAX_TOKENS,
            effort=drawing.EFFORT,
            tools=None,
        )
        params["tools"] = [{"type": CODE_TOOL_TYPE, "name": CODE_TOOL_NAME}]
        parts: list[BetaMessage] = []
        try:
            async with asyncio.timeout(drawing.TIMEOUT_SECONDS):
                for _ in range(MAX_CONTINUATIONS + 1):
                    async with self._client.beta.messages.stream(**params) as events:
                        async for event in events:
                            if isinstance(event, BetaRawContentBlockStartEvent):
                                _note_written(written, _block_files(event.content_block))
                        final = await events.get_final_message()
                    _note_written(written, file_ids([final]))
                    parts.append(final)
                    if final.stop_reason != "pause_turn":
                        break
                    params = _resumed(params, final)
        except anthropic.APIError as exc:
            raise self._error(exc) from exc
        except TimeoutError as exc:
            raise LLMError(f"drawing took over {drawing.TIMEOUT_SECONDS:.0f}s") from exc
        _log_tool_failures(model, parts)
        _log_code_runs(model, parts)
        usage = _usage(parts)
        made = file_ids(parts)
        box = next((part.container for part in reversed(parts) if part.container), None)
        return Drawn(
            model=claude_entry(parts[-1].model),
            # The last: a program fixed and run again writes a better one after.
            file_id=made[-1] if made else None,
            container_id=None if box is None else box.id,
            stopped=parts[-1].stop_reason,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
            cache_write_tokens=usage["prompt_tokens_details"]["cache_write_tokens"],
            cost=usage["cost"],
        )

    def _to_send(self, parts: Sequence[BetaMessage]) -> tuple[str, ...]:
        """The files to send to the chat: none unless code execution is switched on.

        Search and fetch run code of their own to filter pages, and a file
        that code wrote is not the owner's switch being on. It is still in
        the turn's record (`written`), so it is deleted all the same.
        """
        return file_ids(parts) if self._code_execution else ()

    async def upload(self, filename: str, data: bytes) -> str:
        """Put a file someone sent in the store, for the sandbox to open. Its ID; LLMError if not.

        The caller deletes it when the turn ends. It expires after an hour
        (the API's shortest) in case that never happens.
        """
        name = safe_name(filename)
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        try:
            stored = await self._client.files.upload(
                file=(name, data, kind), expires_in_seconds=UPLOAD_EXPIRES_SECONDS
            )
        except anthropic.APIError as exc:
            raise self._files_error(exc) from exc
        return stored.id

    async def download(self, file_id: str) -> SandboxFile:
        """A file code execution wrote, by its Files API ID. LLMError on any failure.

        LLMFileTooBig, before downloading anything, for one over MAX_FILE_BYTES.
        """
        try:
            meta = await self._client.files.retrieve_metadata(file_id)
            if meta.size_bytes > MAX_FILE_BYTES:
                raise LLMFileTooBig(meta.filename, meta.size_bytes, MAX_FILE_BYTES)
            response = await self._client.files.download(file_id)
            data = await response.read()
        except anthropic.APIError as exc:
            raise self._files_error(exc) from exc
        return SandboxFile(name=meta.filename, mime_type=meta.mime_type, data=data)

    async def file_name(self, file_id: str) -> str:
        """The name code execution gave a file. LLMError on any failure."""
        try:
            return (await self._client.files.retrieve_metadata(file_id)).filename
        except anthropic.APIError as exc:
            raise self._files_error(exc) from exc

    async def delete(self, file_id: str) -> None:
        """Remove a file from the store once the turn is over. LLMError on failure."""
        try:
            await self._client.files.delete(file_id)
        except anthropic.APIError as exc:
            raise self._files_error(exc) from exc

    def _files_error(self, exc: anthropic.APIError) -> LLMError:
        """A Files API failure as a plain LLMError, never read as a turn's failure is.

        A 403 here is a file the store will not hand over or delete, not a
        key problem, and nothing about one file says the credit is spent.
        Until 2026-10-27 these went through _error, so a refused delete
        logged claude_auth_failed, which reads as a key failure.
        """
        if isinstance(exc, anthropic.APITimeoutError):
            return LLMError(f"files request timed out after {self._timeout}s")
        if isinstance(exc, anthropic.APIStatusError):
            return LLMError(f"files request refused: {exc.message} (code {exc.status_code})")
        return LLMError(f"files request failed: {exc}")

    def _patience(self, max_tokens: int) -> anthropic.Timeout:
        """How long to wait for a reply that arrives whole, by the room it was given.

        Nothing comes back until the last word is written, so the usual wait,
        which a stream spends on each silence, cut off a long answer: billed,
        never shown, and in no total. Streaming it instead would bring back
        what a declined model wrote before another took over, which a whole
        reply leaves out.
        """
        writing = WHOLE_REPLY_START_SECONDS + max_tokens / SLOWEST_TOKENS_PER_SECOND
        wait = max(self._timeout, min(writing, WHOLE_REPLY_MAX_SECONDS))
        return anthropic.Timeout(wait, connect=min(self._timeout, CONNECT_SECONDS))

    def _error(self, exc: anthropic.APIError, *, waited: float | None = None) -> LLMError:
        """The SDK's exception as the chain's vocabulary. See the failure table in 5.8."""
        if isinstance(exc, anthropic.APITimeoutError):
            return LLMError(f"request timed out after {waited or self._timeout:.0f}s")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMError(f"transport failure: {exc}")
        if not isinstance(exc, anthropic.APIStatusError):
            return LLMError(str(exc))
        # A mid-stream error event arrives as an APIStatusError with status
        # 200, so the body's type is what says what happened.
        body: dict[str, Any] = exc.body if isinstance(exc.body, dict) else {}
        nested = body.get("error")
        error: dict[str, Any] = nested if isinstance(nested, dict) else body
        kind = str(error.get("type") or "")
        message = str(error.get("message") or exc.message)
        raw_details = error.get("details")
        details: dict[str, Any] = raw_details if isinstance(raw_details, dict) else {}
        status = exc.status_code
        lowered = message.lower()
        if (
            details.get("error_code") == "enforced_spend_limit_reached"
            or status == 402
            or any(phrase in lowered for phrase in _CREDIT_GONE)
        ):
            return LLMCreditExhausted(message, until=_regain(message))
        if status == 429 or kind == "rate_limit_error":
            return LLMRateLimited(message, retry_after=_retry_after(exc))
        if status in (401, 403):
            # A key problem, never a turn problem. Logged here because the
            # chain sees only another failed attempt.
            log.warning("claude_auth_failed", status=status, type=kind)
            return LLMError(f"{message} (code {status})")
        if status == 400 or kind == "invalid_request_error":
            return LLMBadRequest(message)
        return LLMError(f"{message} (code {status}, {kind or 'no type'})")


def _blocks(content: object) -> list[dict[str, Any]]:
    """A message's content as Messages API blocks, empty text left out."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    if not isinstance(content, list):
        return []
    blocks: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                blocks.append({"type": "text", "text": text})
        elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url")
            if isinstance(url, str):
                blocks.append(_image_block(url))
        elif part.get("type") == UPLOAD_PART:
            blocks.append({"type": UPLOAD_PART, "file_id": str(part.get("file_id"))})
        elif part.get("type") == "file":
            # A PDF read whole (Phase 25), sent as OpenRouter's file part.
            data = (part.get("file") or {}).get("file_data")
            match = _DATA_URL.fullmatch(data) if isinstance(data, str) else None
            if match is not None and match["media"] == "application/pdf":
                blocks.append(
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": match["data"],
                        },
                    }
                )
    return blocks


def _image_block(url: str) -> dict[str, Any]:
    """An image part: inline when it is a data URL, as the bot sends photos."""
    match = _DATA_URL.fullmatch(url)
    if match is None:
        return {"type": "image", "source": {"type": "url", "url": url}}
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": match["media"], "data": match["data"]},
    }


def _joined_text(content: object) -> str:
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get("text") or "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def _callable(calls: tuple[ToolCall, ...], withdraw: bool | frozenset[str]) -> tuple[ToolCall, ...]:
    """The calls to functions that were not taken back."""
    if withdraw is True:
        return ()
    return tuple(call for call in calls if not withdraw or call.name not in withdraw)


def _withdrawal(names: Sequence[str]) -> dict[str, Any]:
    """The system message that takes back every tool named, server tools included."""
    return {
        "role": "system",
        "content": [
            {"type": "tool_removal", "tool": {"type": "tool_reference", "name": name}}
            for name in names
        ],
    }


def _resumed(params: dict[str, Any], paused: BetaMessage) -> dict[str, Any]:
    """The request again with the paused turn appended, to let it carry on.

    A diagnosed request is compared with the paused response it extends. A
    turn that ran code carries on in the same sandbox, named by its
    container: without it the rest of the turn would get a fresh one, and
    the variables and files the code had made so far would be gone.
    """
    resumed = {
        **params,
        "messages": [*params["messages"], {"role": "assistant", "content": paused.content}],
    }
    if "diagnostics" in params:
        resumed["diagnostics"] = {"previous_message_id": paused.id}
    if paused.container is not None:
        resumed["container"] = paused.container.id
    return resumed


def _names_container(exc: anthropic.APIError, params: dict[str, Any]) -> bool:
    """Whether a refused request named a sandbox and the refusal is about it.

    The documentation says an expired one returns an error; a made-up one did
    not (`_workspace`). Either way the turn goes on without it.
    """
    if "container" not in params or not isinstance(exc, anthropic.APIStatusError):
        return False
    if exc.status_code not in (400, 404, 410) or "container" not in str(exc).lower():
        return False
    log.info("claude_workspace_refused", status=exc.status_code)
    return True


def _without_container(params: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if key != "container"}


def _workspace(
    parts: Sequence[BetaMessage], named: str | None, *, refused: bool
) -> Workspace | None:
    """The sandbox the turn ran code in, or None when it ran none.

    `named` is the earlier one the request asked for, and `refused` that the
    request was turned away for it and went without. Every command failing in
    it means it is gone: probed 2026-12-16, an unknown one is answered with a
    200 and an error for each command. One that failed for a passing reason is
    given up too, which costs a follow-up its file and not every turn its code.
    """
    results = [
        block for part in parts for block in part.content if isinstance(block, _CODE_RESULTS)
    ]
    if (
        named is not None
        and results
        and all(isinstance(block.content, _CODE_ERRORS) for block in results)
    ):
        log.info("claude_workspace_lost")
        return Workspace(container_id=named, lost=True)
    ran = next((part.container for part in reversed(parts) if part.container is not None), None)
    if ran is not None and results:
        return Workspace(container_id=ran.id)
    return Workspace(container_id=named, lost=True) if named is not None and refused else None


def _passages(parts: Sequence[BetaMessage]) -> str:
    """The turn's words, with a paragraph break where a server tool ran between two passages.

    Claude may write a line, run a search or code, and carry on, and the
    text blocks either side carry no whitespace: joined bare, "Let me work
    that out." ran straight into the answer. Text blocks with nothing
    between them stay joined bare, because citations split one passage into
    several blocks.
    """
    joined = ""
    between = False
    for part in parts:
        for block in part.content:
            if isinstance(block, BetaTextBlock) and block.text:
                if between and _needs_break(joined, block.text):
                    joined += "\n\n"
                joined += block.text
                between = False
            elif _ran_server_tool(block):
                between = True
    return joined


def _log_takeover(block: BetaFallbackBlock, *, shown: bool) -> None:
    """Log one Claude model declining a reply and another carrying it on.

    Never the words. `shown` is whether any were on screen by then, which is
    when the join matters.
    """
    log.info(
        "claude_took_over",
        declined=block.from_.model,
        answering=block.to.model,
        category=block.trigger.category,
        shown=shown,
    )


def _ran_server_tool(block: object) -> bool:
    """Whether `block` is a server tool's call or its result."""
    kind = str(getattr(block, "type", ""))
    return kind == "server_tool_use" or kind.endswith("_tool_result")


def _needs_break(before: str, after: str) -> bool:
    """Whether passages either side of a server tool would otherwise run together."""
    return bool(before) and not before[-1].isspace() and not after[0].isspace()


def _without_leading_selectors(text: str) -> str:
    return text.lstrip(_VARIATION_SELECTORS)


def _tool_calls(message: BetaMessage) -> tuple[ToolCall, ...]:
    """Calls to the bot's own tools. A server tool's call is the server's to run."""
    return tuple(
        ToolCall(id=block.id, name=block.name, arguments=json.dumps(block.input))
        for block in message.content
        if isinstance(block, BetaToolUseBlock)
    )


def _citations(parts: Sequence[BetaMessage]) -> tuple[Citation, ...]:
    """The pages a searched or fetched answer drew on, for the sources footer.

    The ones the answer actually cited, when it cited any; otherwise every
    page the search returned. Only web URLs, since each becomes a link.

    A search citation carries its page's URL. A citation of a fetched page
    (`char_location`, or `page_location` for a PDF) carries none, only the
    index of the document it quotes, so the URL is the one the server
    fetched, looked up by that index among the turn's fetched pages; an
    index that lands on none is dropped. A fetched page the answer did not
    cite is not listed: whoever posted the link has it already. A
    `search_result` citation names a source rather than a URL, and so never
    reaches the footer.
    """
    fetched = _fetched_pages(parts)
    cited: list[Citation] = []
    found: list[Citation] = []
    for part in parts:
        for block in part.content:
            if isinstance(block, BetaTextBlock):
                for citation in block.citations or []:
                    if isinstance(citation, BetaCitationCharLocation | BetaCitationPageLocation):
                        if 0 <= citation.document_index < len(fetched):
                            _add_citation(cited, *fetched[citation.document_index])
                        continue
                    _add_citation(
                        cited, getattr(citation, "url", None), getattr(citation, "title", None)
                    )
            elif isinstance(block, BetaWebSearchToolResultBlock) and isinstance(
                block.content, list
            ):
                for result in block.content:
                    _add_citation(found, result.url, result.title)
    return tuple(dict.fromkeys(cited or found))


def file_ids(parts: Sequence[BetaMessage]) -> tuple[str, ...]:
    """The Files API IDs of what code execution wrote this turn, oldest first, each once.

    Every one, however many: the handler sends at most MAX_FILES and deletes
    them all. Until 2026-10-27 this cut the list at MAX_FILES, and a fifth
    file was neither sent nor deleted.
    """
    return tuple(
        dict.fromkeys(
            file_id for part in parts for block in part.content for file_id in _block_files(block)
        )
    )


def _block_files(block: object) -> list[str]:
    """The Files API IDs one result block carries; none for any other block.

    Three result shapes carry them: `bash_code_execution_tool_result`, and
    `code_execution_tool_result` holding a plain or an encrypted
    `code_execution_result`. Probed 2026-10-26, the shipped version answered
    in the second, not the first the documentation's examples show. Each
    holds a list of outputs with a `file_id`.
    """
    if getattr(block, "type", None) not in _FILE_RESULTS:
        return []
    outputs = getattr(getattr(block, "content", None), "content", None)
    found: list[str] = []
    for output in outputs if isinstance(outputs, list) else []:
        file_id = getattr(output, "file_id", None)
        if isinstance(file_id, str) and file_id:
            found.append(file_id)
    return found


def _note_written(written: list[str] | None, found: Sequence[str]) -> None:
    """Add to the turn's record of written files each one not already in it."""
    if written is None:
        return
    written.extend(file_id for file_id in dict.fromkeys(found) if file_id not in written)


def _fetched_pages(parts: Sequence[BetaMessage]) -> list[tuple[str, str | None]]:
    """Each page the fetch tool read this turn, as (URL fetched, title), in order.

    In order of appearance, which is how a fetched document's citation
    numbers it. A failed fetch is no document and is not counted.
    """
    return [
        (block.content.url, block.content.content.title)
        for part in parts
        for block in part.content
        if isinstance(block, BetaWebFetchToolResultBlock)
        and isinstance(block.content, BetaWebFetchBlock)
    ]


def _add_citation(into: list[Citation], url: object, title: object) -> None:
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return
    clean = title.strip() if isinstance(title, str) else ""
    into.append(Citation(url=url, title=clean or None))


def _tool_failures(parts: Sequence[BetaMessage]) -> list[tuple[str, str]]:
    """Each server tool call that came back as an error, as (tool, error code).

    Code execution's too, in any of its result shapes: a sandbox that timed
    out reads to the model like any failed tool, and until 2026-10-27 the
    log showed nothing but an ordinary reply. So is a run stopped for calling
    a server tool past its cap, which comes back as an ordinary result whose
    code failed: until 2026-12-16 that logged nothing either. Any other
    failing exit is the model's own code, which it reads and mends.
    """
    failures: list[tuple[str, str]] = []
    for part in parts:
        for block in part.content:
            if isinstance(block, BetaWebSearchToolResultBlock) and isinstance(
                block.content, BetaWebSearchToolResultError
            ):
                failures.append((SEARCH_TOOL_NAME, block.content.error_code))
            elif isinstance(block, BetaWebFetchToolResultBlock) and isinstance(
                block.content, BetaWebFetchToolResultErrorBlock
            ):
                failures.append((FETCH_TOOL_NAME, block.content.error_code))
            elif isinstance(block, _CODE_RESULTS) and isinstance(block.content, _CODE_ERRORS):
                failures.append((CODE_TOOL_NAME, block.content.error_code))
            elif isinstance(block, _CODE_RESULTS) and _hit_a_limit(block.content):
                failures.append((CODE_TOOL_NAME, LIMIT_IN_CODE))
    return failures


def _hit_a_limit(result: object) -> bool:
    """Whether a code run was stopped for calling a server tool past its cap."""
    return bool(getattr(result, "return_code", 0)) and _LIMIT_MESSAGE in str(
        getattr(result, "stderr", "")
    )


def _log_tool_failures(model: str, parts: Sequence[BetaMessage]) -> None:
    """One line per failed server tool call, naming the code and never the query.

    The model reads the error and words it for the chat itself ("hit my search
    limit"), and without this the reply line shows only `web_searches=0`, which
    a search the model never asked for also shows.
    """
    failures = _tool_failures(parts)
    if not failures:
        return
    uses = sum(
        isinstance(block, BetaServerToolUseBlock) for part in parts for block in part.content
    )
    for tool, code in failures:
        log.warning(
            "claude_server_tool_failed",
            model=model,
            tool=tool,
            error_code=code,
            tool_uses=uses,
            searches=sum(_searches(part.usage) for part in parts),
            continuations=len(parts) - 1,
        )


def _log_code_runs(model: str, parts: Sequence[BetaMessage]) -> None:
    """One line for a turn that ran code: which tool each result came from, and its size.

    Never a command, a file name or a word of what came back. Everything a run
    prints is read again by every step after it, and a follow-up on 2026-12-17
    read over a million tokens with nothing in the log to say what they were.
    `largest` is the biggest results, as "tool:command:file type=characters",
    the last two for the file editor alone. A picture opened there says
    "view:image", and comes back as base64, not as anything the model sees.
    """
    asked = {
        block.id: block
        for part in parts
        for block in part.content
        if isinstance(block, BetaServerToolUseBlock)
    }
    runs: list[tuple[int, str]] = []
    for part in parts:
        for block in part.content:
            if not isinstance(block, _CODE_RESULTS):
                continue
            use = asked.get(block.tool_use_id)
            labels = [use.name if use else block.type.removesuffix("_tool_result")]
            command = use.input.get("command") if use else None
            if command in _EDITOR_COMMANDS:
                labels.append(str(command))
            file_type = getattr(block.content, "file_type", None)
            if file_type in _VIEWED_TYPES:
                labels.append(str(file_type))
            runs.append((_characters(block.content.model_dump(warnings=False)), ":".join(labels)))
    if not runs:
        return
    largest = sorted(runs, key=lambda run: run[0], reverse=True)[:LOGGED_RUNS]
    log.info(
        "claude_code_ran",
        model=model,
        runs=len(runs),
        result_chars=sum(size for size, _ in runs),
        largest=[f"{label}={size}" for size, label in largest],
        steps=sum(len(part.usage.iterations or ()) for part in parts),
        continuations=len(parts) - 1,
    )


def _characters(value: object) -> int:
    """How many characters of text are anywhere inside a result."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_characters(one) for one in value.values())
    if isinstance(value, list):
        return sum(_characters(one) for one in value)
    return 0


def _searches(usage: object) -> int:
    server = getattr(usage, "server_tool_use", None)
    return int(getattr(server, "web_search_requests", 0) or 0) if server is not None else 0


def _thinking(usage: BetaUsage) -> int:
    details = usage.output_tokens_details
    return int(getattr(details, "thinking_tokens", 0) or 0) if details is not None else 0


def _usage(parts: Sequence[BetaMessage], *, extra: float = 0.0) -> dict[str, Any]:
    """Every request of the turn added together, in the shape TokenUsage reads.

    Prompt tokens count cache writes and reads as well as fresh input, as
    OpenRouter's do. Cost is None if any part was of a model not priced,
    rather than a total that silently leaves it out. `extra` is what
    measuring a linked PDF cost before the turn. A model that declined before
    another took over adds its cost and no tokens: those are the other's.
    """
    prompt = completion = thinking = cached = written = searches = 0
    cost: float | None = extra
    for part in parts:
        usage = part.usage
        prompt += (
            (usage.input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0)
        )
        completion += usage.output_tokens or 0
        thinking += _thinking(usage)
        cached += usage.cache_read_input_tokens or 0
        written += usage.cache_creation_input_tokens or 0
        searches += _searches(usage)
        priced = 0.0 if _unbilled(part) else claude_cost(part.model, usage)
        declined = _declined_cost(part)
        cost = None if cost is None or priced is None else cost + priced + declined
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "completion_tokens_details": {"reasoning_tokens": thinking},
        "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
        "cost": cost,
        "server_tool_use": {"web_search_requests": searches},
    }


def _unbilled(message: BetaMessage) -> bool:
    """Whether a response is a refusal nothing was charged for."""
    return (
        message.stop_reason == "refusal"
        and not message.usage.output_tokens
        and getattr(message.stop_details, "category", None) not in BILLED_REFUSALS
    )


def _declined_cost(message: BetaMessage) -> float:
    """What the models that declined this reply, before the one that gave it, cost.

    The response's own usage is the answering attempt's alone. `iterations`
    holds every attempt, and one by another model is a decline, since a hop's
    own entries all name its model. One that had written nothing is charged
    only in some categories, which the reply's `fallback` block names.
    """
    categories = {
        claude_model_id(block.from_.model): block.trigger.category
        for block in message.content
        if isinstance(block, BetaFallbackBlock)
    }
    serving = claude_model_id(message.model)
    total = 0.0
    for attempt in message.usage.iterations or []:
        if not isinstance(attempt, BetaMessageIterationUsage | BetaFallbackMessageIterationUsage):
            continue
        model = attempt.model
        if model is None or claude_model_id(model) == serving:
            continue
        category = categories.get(claude_model_id(model))
        if not attempt.output_tokens and category not in BILLED_REFUSALS:
            continue
        cost = claude_cost(model, attempt) or 0.0
        log.info("claude_decline_billed", model=model, category=category, cost_usd=cost)
        total += cost
    return total


def _billed[E: LLMError](
    exc: E, last: BetaMessage, parts: Sequence[BetaMessage], extra: float
) -> E:
    """`exc` carrying what the request that failed cost."""
    return with_bill(exc, claude_entry(last.model), PROVIDER, _usage(parts, extra=extra))


def _refusal(message: BetaMessage) -> LLMRefused:
    category = getattr(message.stop_details, "category", None)
    return LLMRefused(
        f"declined (category={category})", category=category if isinstance(category, str) else None
    )


def _empty(last: BetaMessage, parts: Sequence[BetaMessage]) -> EmptyCompletion:
    finish = FINISH_REASONS.get(str(last.stop_reason), last.stop_reason)
    return EmptyCompletion(
        f"model returned no content (stop_reason={last.stop_reason})",
        finish_reason=finish,
        reasoning_tokens=sum(_thinking(part.usage) for part in parts),
    )


def _retry_after(exc: anthropic.APIStatusError) -> float | None:
    header = exc.response.headers.get("retry-after")
    if not header:
        return None
    try:
        return float(header)
    except ValueError:
        return None


def _regain(message: str) -> dt.datetime | None:
    """When a limit message says access returns, if it says."""
    match = _REGAIN.search(message)
    if match is None:
        return None
    try:
        day = dt.date.fromisoformat(match[1])
    except ValueError:
        return None
    return dt.datetime(day.year, day.month, day.day, int(match[2]), int(match[3]), tzinfo=dt.UTC)
