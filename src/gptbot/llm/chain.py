"""The retry-then-fallback policy.

The ordering here is the one design decision in this repository that is worth
arguing about, so the reasoning is written down rather than implied.

The intuitive policy is to fall straight to the next model on a 429. That is
wrong for free models on OpenRouter, because they draw on a shared upstream
pool that congests globally and briefly rather than per model. Measured twice
by scripts/probe.py: a whole chain failed at once, while the primary alone
answered after an eight second backoff. Falling through immediately converts a
recoverable two second delay into several failed upstream calls and a worse
model answering the user.

So: retry the primary, honouring the server's own retry-after, and only then
walk the rest of the chain in batches.

Since Phase 17 (PROJECT_PLAN.md 5.8) an entry written `anthropic:<model id>`
is asked through the Claude API instead, always as an attempt of its own, at
its own effort. The policy around it is the same, with three Claude failures
that hand the turn on at once rather than retrying: a refusal, spent credit
(which also stands a wall that skips Claude for every chat until it clears),
and a bad request, which on Claude says nothing about the other entries.

OpenRouter refusing to pay (HTTP 402) is the same kind of failure on that
side: it hands the turn on at once, with the tools still offered, and the
models it refused are skipped for every chat for an hour (FundsWall).
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from gptbot.chat.defuse import defuse
from gptbot.core.markup import MarkError, mark_up
from gptbot.llm import drawing, generations, markup
from gptbot.llm.billed import Billed, SpendSink
from gptbot.llm.budget import CLAUDE_MAX_TOKENS_CEILING, clamp, widen
from gptbot.llm.changelog import (
    CHANGELOG_TOOL,
    CHANGELOG_TOOL_NAME,
    ChangelogReader,
    changelog_topic,
    read_block,
    unread_block,
)
from gptbot.llm.claude import ClaudeClient, withdraws_tools
from gptbot.llm.claude_models import EFFORT_LEVELS
from gptbot.llm.client import (
    Completion,
    Message,
    OpenRouterClient,
    ReasoningEffort,
    session_id,
)
from gptbot.llm.documents import has_document, without_documents
from gptbot.llm.drawing import Drawer
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCreditExhausted,
    LLMError,
    LLMOutOfFunds,
    LLMPaymentRequired,
    LLMQuotaExhausted,
    LLMRateLimited,
    LLMRefused,
    LLMUnavailable,
)
from gptbot.llm.flex import FlexRoutes
from gptbot.llm.history import (
    HISTORY_TOOL,
    HISTORY_TOOL_NAME,
    HISTORY_TOOL_WHOLE,
    NOTHING_NEWER,
    HistoryRequest,
    HistorySearch,
    found_block,
    history_request,
    nothing_block,
)
from gptbot.llm.image import (
    IMAGE_TOOL_NAME,
    GeneratedImage,
    ImageGeneration,
    ImageReady,
    ImageRequest,
    Withheld,
    image_request,
    made_block,
    reference_from,
    withheld_block,
)
from gptbot.llm.image import failed_block as image_failed_block
from gptbot.llm.limits import batch_models
from gptbot.llm.markup import MARK_TOOL, MARK_TOOL_NAME
from gptbot.llm.providers import is_claude
from gptbot.llm.reminder import (
    REMINDER_TOOL,
    REMINDER_TOOL_NAME,
    ReminderOutcome,
    ReminderSetter,
    outcome_block,
    reminder_request,
)
from gptbot.llm.search import (
    SEARCH_TOOL_NAME,
    Citation,
    ToolCall,
    WebSearch,
    interleaved,
    last_user_text,
    might_be_textual_search,
    recent_history,
    search_queries,
    searched_block,
    textual_call,
    with_results,
    without_parts,
)
from gptbot.llm.spend import CreditWall, FundsWall
from gptbot.llm.stream import ContentDelta, StreamFinished, TokenUsage, Working, combined_usage
from gptbot.llm.workspace import without_uploads
from gptbot.log import get_logger

log = get_logger(__name__)

# Three, not two. Measured on the live pool: a 429 from the primary is
# rejected in under 1.5s, so an extra attempt is cheap to discover, while
# giving up hands the turn to a weaker model. Of four rate-limited turns
# sampled, one recovered on attempt 2 and three exhausted the budget, so the
# question this answers is whether a third recovers too. Worst case time to
# fallback goes from about 12s to about 21s, and only on turns that were
# already going to fall back.
PRIMARY_ATTEMPTS = 3

# How many times a primary that ends its turn with no content is retried
# before the chain takes over. Widening cannot help a voluntary stop, so the
# only reason to retry at all is that the shared pool glitches; once is enough
# to find out, and a third generation is billed for nothing.
EMPTY_STOP_ATTEMPTS = 2
# A 429 whose limit resets further away than this is a wall, not congestion.
# OpenRouter sends the same status and the same "Rate limit exceeded" text for
# a per-minute limit and an exhausted daily quota, so the reset horizon in the
# X-RateLimit-Reset header is the only thing separating them. Congestion clears
# in seconds, so anything past five minutes is the daily cap or something like
# it, and sleeping through it would hold the handler open for hours.
QUOTA_WALL_SECONDS = 300.0
# Backoff for attempt 0 and 1, used only when the server sends no retry-after.
# Derived from the probe: the pool recovered inside ten seconds.
BACKOFF_SECONDS = (2.0, 8.0)
JITTER_SECONDS = 2.0

Sleeper = Callable[[float], Awaitable[None]]

# History the answer after a search or a picture carries, in estimated tokens,
# unless LLM_TOOL_ANSWER_HISTORY_TOKENS says otherwise. See ModelChain._lean.
DEFAULT_ANSWER_HISTORY_TOKENS = 4000


def _drop_last(text: str, part: str) -> str:
    head, found, tail = text.rpartition(part)
    return head + tail if found else text


def without_last_copies(messages: list[Message], parts: tuple[str, ...]) -> list[Message]:
    """A copy of `messages` with each of `parts` taken out of the last user message.

    Unlike search.without_parts, the last copy of each, in a string content
    or in its text parts: the turn ends with the message and what the bot put
    after it, while recalled conversation earlier in the turn could hold an
    older copy. The input is untouched.
    """
    at = next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index]["role"] == "user"),
        None,
    )
    if at is None:
        return messages
    content = messages[at]["content"]
    if isinstance(content, str):
        for part in parts:
            content = _drop_last(content, part)
        changed: Any = content
    elif isinstance(content, list):
        changed = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", ""))
                for part in parts:
                    text = _drop_last(text, part)
                item = {**item, "text": text}
            changed.append(item)
    else:
        return messages
    copied = list(messages)
    copied[at] = {**messages[at], "content": changed}
    return copied


@dataclass(frozen=True)
class _Kept:
    """The answer as the Claude entry that called the function should be sent it.

    It wrote the cache a moment ago with the whole window and the tool list,
    which leads the cached prefix. Sent both again with the tools withdrawn,
    it reads all of that back at a twentieth or less of the input rate; sent
    no tools it reads none, and even the newest few thousand tokens of history
    are written again at twice it. Any other entry has no such cache.
    """

    model: str
    messages: list[Message]


@dataclass(frozen=True)
class _ToolOutcome:
    """What the searches or a picture leave for the answer that follows them."""

    # The turn again, with the pages or the note about the picture appended,
    # and after a search only the newest history.
    messages: list[Message]
    # The searches' own usage, folded into the answer's. A picture's is not:
    # it is recorded under its own kind, which is what the daily cap counts.
    spent: TokenUsage | None = None
    citations: tuple[Citation, ...] = ()
    image: GeneratedImage | None = None
    # Set when the entry that called the function can be sent _Kept.
    kept: _Kept | None = None
    # The function that was only a look-up, so the model may still call one of
    # the others. None when the answer comes next.
    looked_up: str | None = None
    # The reply itself, when the call carried it: nothing is asked after it.
    said: str | None = None
    # What in `messages` only a Claude attempt may be sent (for_claude_only):
    # a find from the chat's archive (Phase 51).
    claude_only: tuple[str, ...] = ()


class ModelChain:
    """Turns a list of messages into a reply, or gives up honestly."""

    def __init__(
        self,
        client: OpenRouterClient,
        *,
        chain: list[str],
        max_tokens: int,
        reasoning_effort: ReasoningEffort = "low",
        sleep: Sleeper | None = None,
        search: WebSearch | None = None,
        tool_capable: frozenset[str] = frozenset(),
        images: ImageGeneration | None = None,
        withheld: Withheld | None = None,
        claude: ClaudeClient | None = None,
        claude_effort: str = "medium",
        claude_max_tokens: int | None = None,
        credit: CreditWall | None = None,
        funds: FundsWall | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        background: tuple[str, ...] = (),
        answer_history_tokens: int = DEFAULT_ANSWER_HISTORY_TOKENS,
        flex: FlexRoutes | None = None,
        history: HistorySearch | None = None,
        archive: HistorySearch | None = None,
        file_capable: frozenset[str] = frozenset(),
        reminders: ReminderSetter | None = None,
        claude_only: tuple[str, ...] = (),
        changelog: ChangelogReader | None = None,
        workspace: str | None = None,
        drawer: Drawer | None = None,
        used: frozenset[str] = frozenset(),
        marks: bool = False,
        spend: SpendSink | None = None,
    ) -> None:
        if not chain:
            raise ValueError("chain must not be empty")
        self._client = client
        self._chain = chain
        self._base_chain = chain
        self._max_tokens = clamp(max_tokens)
        self._reasoning_effort = reasoning_effort
        # Claude entries (Phase 17): their client, their effort, and the wall
        # every view shares, so a turn that finds the credit spent skips Claude
        # for every chat until it clears.
        self._claude = claude
        self._claude_effort = claude_effort
        # A reply's own budget on Claude, when it is the larger: see
        # _budget_for. None on a view with a size of its own (with_max_tokens,
        # checked_by).
        self._claude_max_tokens = claude_max_tokens
        own = clamp(claude_max_tokens or 0, CLAUDE_MAX_TOKENS_CEILING)
        self._claude_budget = own if own > self._max_tokens else None
        self._credit = credit if credit is not None else CreditWall()
        # The same for OpenRouter's side, by model: those the account could
        # not pay for, skipped by every view for a while.
        self._funds = funds if funds is not None else FundsWall()
        # Injected so tests do not spend real seconds asleep.
        self._sleep: Sleeper = sleep or asyncio.sleep
        # Off unless with_search turned it on for this view. See _tools_for.
        self._search = search
        self._tool_capable = tool_capable
        # Off unless with_images turned it on. `withheld` says the function is
        # offered but no picture may be made this turn, and why.
        self._images = images
        self._withheld = withheld
        # The chat a reply view answers, for Claude's cache diagnostics and
        # OpenRouter's session_id. None on the shared chain and on every view
        # that is not a reply.
        self._chat_id = chat_id
        # The turn's record of every file code execution writes, on a view
        # from recording_files. None everywhere else.
        self._written = written
        # Text in the current turn the answer after a search or a picture
        # leaves out, on a view from with_background. Empty everywhere else.
        self._background = background
        # History that answer carries, in estimated tokens. See _lean.
        self._answer_history_tokens = answer_history_tokens
        # Each model's flex tier, shared by every view and kept by a job
        # (llm/flex.py). None, or switched off, routes as OpenRouter chooses.
        self._flex = flex
        # Off unless with_history turned it on for this turn: the search of
        # this chat's older messages the model may ask for (llm/history.py).
        self._history = history
        # Models that may be sent a PDF whole, on a view from reading_files.
        # Empty everywhere else, so a stray file part reaches only Claude.
        self._file_capable = file_capable
        # Off unless with_reminders turned it on for this turn: setting a
        # reminder the model asks for (llm/reminder.py, Phase 33).
        self._reminders = reminders
        # Text in the current turn meant for Claude alone, on a view from
        # for_claude_only: any other attempt is sent the turn without it.
        self._claude_only = claude_only
        # Searches what the chat keeps for good, on a Claude entry's call to
        # search_history alone (Phase 51). See with_history.
        self._archive = archive
        # Off unless with_changelog turned it on for this turn: what changed
        # in the bot, for the model that asks (llm/changelog.py, Phase 36).
        self._changelog = changelog
        # The sandbox of an earlier turn, on a view from in_workspace, for
        # Claude attempts that run code (Phase 43).
        self._workspace = workspace
        # Starts a drawing by code when the image model cannot be paid for, on a
        # view from with_drawing (llm/drawing.py, Phase 45).
        self._drawer = drawer
        # Functions this turn has already run, so offers no more: history
        # search, on the view that goes on after it (_having_used).
        self._used = used
        # Whether Claude entries may mark up a photo (llm/markup.py, Phase 49).
        self._marks = marks
        # Told what each attempt that gave no answer cost (llm/billed.py).
        # Shared by every view, like the walls.
        self._spend = spend

    @property
    def primary(self) -> str:
        return self._chain[0]

    def _provider_order(self, models: list[str]) -> tuple[str, ...]:
        """The flex-first provider order for a request over `models`, or () for none.

        Any model the job found a same-quality flex tier for, configured or
        pinned (llm/flex.py). Never a Claude entry: that API has no tiers here.
        """
        if self._flex is None or any(is_claude(model) for model in models):
            return ()
        return self._flex.order_for(models)

    @property
    def _session(self) -> str | None:
        """The session an OpenRouter request names, on a reply view only."""
        return session_id(self._chat_id) if self._chat_id is not None else None

    @property
    def chain(self) -> list[str]:
        """A copy, so a caller cannot reorder the live chain by accident."""
        return list(self._chain)

    @property
    def reasoning_effort(self) -> ReasoningEffort:
        return self._reasoning_effort

    @property
    def claude_effort(self) -> str:
        """The effort sent to Claude entries, which LLM_REASONING_EFFORT does not govern."""
        return self._claude_effort

    @property
    def credit(self) -> CreditWall:
        return self._credit

    @property
    def funds(self) -> FundsWall:
        return self._funds

    @property
    def has_backup(self) -> bool:
        """Whether anything but Claude could answer now, as far as paying for it goes."""
        return any(not is_claude(m) and not self._funds.stands(m) for m in self._chain)

    @property
    def max_tokens(self) -> int:
        """The clamped budget, which is what is actually sent, not the raw setting."""
        return self._max_tokens

    def led_by(self, model: str) -> ModelChain:
        """A view of this chain with `model` at the head, order otherwise kept.

        Mirrors `restricted_to`, including why it returns a new object rather
        than mutating: one chain is shared across concurrent chats, and
        re-heading it in place would reorder somebody else's turn mid-flight.
        It is a list reorder, so the client and its connection pool are shared
        rather than rebuilt.

        A model that is not in the chain returns the chain unchanged rather
        than raising. Whether a stale pin is worth telling the user about is
        the caller's decision, not this layer's.
        """
        if model not in self._base_chain:
            return self
        reordered = [model, *(entry for entry in self._base_chain if entry != model)]
        return self._derive(reordered)

    def headed_by(self, model: str, fallbacks: list[str]) -> ModelChain:
        """A chain led by `model`, over `fallbacks` and nothing else.

        For a pin that is not in the configured chain at all, which `led_by`
        deliberately leaves alone. The caller passes the free entries, so a
        turn makes at most one paid attempt: leaving the paid primary in
        second place would mean a turn that is already going badly pays twice,
        and 1.3 shows the free chain carrying everything when the primary is
        down, so the fallback quality is known rather than hoped for. Beneath a
        Claude pin it passes the whole chain instead: the credit pays for the
        pin, so there is still at most one attempt paid in cash.
        """
        beneath = [entry for entry in fallbacks if entry != model]
        return self._derive([model, *beneath])

    def restricted_to(self, models: list[str]) -> ModelChain:
        """A view of this chain limited to `models`, order preserved.

        Used when an attachment needs a capability only some models have, such
        as image input. Returns a new chain rather than mutating this one, so
        concurrent chats are unaffected.
        """
        limited = [model for model in self._base_chain if model in set(models)]
        if not limited:
            raise ValueError("no model in the chain has the required capability")
        return self._derive(limited)

    def without_walled(self) -> ModelChain:
        """A view without the models OpenRouter just refused to pay for.

        For the handler, before it decides anything from the head: with the
        paid head gone a Claude entry really leads, so its tools, its link
        reading and the notes meant for it all apply. The chain skips them by
        itself too (_live_chain), but only once the turn is already composed.
        Claude entries stay whatever the credit wall says: what reads the head
        asks that wall itself. Unchanged when nothing would be left, since an
        attempt has to be made for the failure to be reported.
        """
        kept = [entry for entry in self._chain if not self._funds.stands(entry)]
        if not kept or len(kept) == len(self._chain):
            return self
        log.info("unfunded_skipped", models=[m for m in self._chain if m not in kept])
        return self._derive(kept)

    def excluding(self, model: str) -> ModelChain:
        """A view of this chain without `model`, for asking someone else.

        For /retry, which wants a different answer from the one on screen.
        Matched on the exact ID: the served model is read from the response,
        and for a configured entry that is the ID requested (checked against
        the live usage table). A router such as openrouter/free reports what it
        routed to instead, so it cannot be excluded this way and the chain
        comes back unchanged. So does a chain that would be left empty, since
        the same model answering again beats nobody answering.
        """
        kept = [entry for entry in self._chain if entry != model]
        if not kept or len(kept) == len(self._chain):
            return self
        return self._derive(kept)

    def checked_by(self, model: str, *, effort: ReasoningEffort, max_tokens: int) -> ModelChain:
        """A chain for a small decision, the chime check, led by `model` at `effort`.

        Beneath a Claude `model` sits the first OpenRouter entry of the
        configured chain, so a check fails over as a reply does, and one walled
        off by spent credit runs there instead: the credit wall is shared, so
        a refused reply stops the check trying Claude too. Never the free
        chain beyond that one entry, whose daily cap is account-wide and kept
        for replies people asked for. A check on an OpenRouter model is that
        model alone, as the check on the primary always was. No search and no
        pictures, which a check never offers.
        """
        beneath = (
            next((entry for entry in self._base_chain if not is_claude(entry)), None)
            if is_claude(model)
            else None
        )
        return ModelChain(
            self._client,
            chain=[model, *([beneath] if beneath is not None and beneath != model else [])],
            max_tokens=max_tokens,
            reasoning_effort=effort,
            sleep=self._sleep,
            claude=self._claude,
            claude_effort=effort,
            credit=self._credit,
            funds=self._funds,
            flex=self._flex,
            spend=self._spend,
        )

    def with_search(self, search: WebSearch, tool_capable: frozenset[str]) -> ModelChain:
        """A view of this chain that lets the model ask for a web search.

        `tool_capable` is the set of models that can call functions, from the
        catalogue. Only an attempt whose every model is in it is offered the
        web_search function: a models array with one entry outside it could be
        routed to exactly that entry, which would reject or ignore the tool.
        Withholding search past the budget is the caller's decision, not this
        layer's. See stream() for what happens when the model asks.

        A new object like every other view, because the chain is shared.
        """
        return self._derive(self._chain, search=search, tool_capable=frozenset(tool_capable))

    def with_images(
        self,
        images: ImageGeneration,
        tool_capable: frozenset[str],
        *,
        withheld: Withheld | None = None,
    ) -> ModelChain:
        """A view of this chain that lets the model ask for a picture.

        Offered on the same attempts as search, those whose every model can
        call functions. `withheld` keeps the function offered while making no
        picture: past the daily cap or the budget, the model is told why and
        says so, rather than being left to claim it cannot draw at all, or to
        describe a picture nobody made. Deciding either is the caller's job.
        """
        return self._derive(
            self._chain, tool_capable=frozenset(tool_capable), images=images, withheld=withheld
        )

    def with_drawing(self, drawer: Drawer) -> ModelChain:
        """A view of this chain that has Claude draw what the image model cannot be paid for."""
        return self._derive(self._chain, drawer=drawer)

    def for_chat(self, chat_id: int) -> ModelChain:
        """A view of this chain answering `chat_id`, for the prompt cache on either API.

        Each Claude request through it names the chat's previous one, and the
        API says why the cache missed (llm/claude.py). Each OpenRouter request
        names the chat's session (client.session_id), which keeps it on the
        provider holding the chat's cache. For replies only, chime replies
        included: a chime check or a reminder read sends a prompt of its own,
        and compared with a reply would report a change every time.
        """
        return self._derive(self._chain, chat_id=chat_id)

    def with_history(
        self,
        search: HistorySearch,
        tool_capable: frozenset[str],
        *,
        archive: HistorySearch | None = None,
    ) -> ModelChain:
        """A view that lets the model ask to search this chat's older messages.

        `search` is the handler's, bound to the chat and to where this turn's
        window starts. Offered on the same attempts as web_search, those whose
        every model can call tools. `archive` searches what the chat keeps for
        good (Phase 51): run beside it when a Claude entry asks, and what it
        finds is sent to Claude attempts only.
        """
        return self._derive(
            self._chain, tool_capable=frozenset(tool_capable), history=search, archive=archive
        )

    def with_reminders(self, setter: ReminderSetter, tool_capable: frozenset[str]) -> ModelChain:
        """A view that lets the model ask for a reminder to be set (Phase 33).

        `setter` is the handler's, bound to the chat, the person asking and
        their message. Offered on the same attempts as the other functions,
        last of them, so the ones before keep their bytes at the front.
        """
        return self._derive(self._chain, tool_capable=frozenset(tool_capable), reminders=setter)

    def with_changelog(self, reader: ChangelogReader, tool_capable: frozenset[str]) -> ModelChain:
        """A view that lets the model read what changed in the bot (Phase 36).

        Offered on the same attempts as the other functions, after
        search_history and before set_reminder, so set_reminder stays last.
        """
        return self._derive(self._chain, tool_capable=frozenset(tool_capable), changelog=reader)

    def with_marks(self) -> ModelChain:
        """A view that lets a Claude entry mark up a photo in the turn (Phase 49).

        Offered last, so every other function keeps its place in the cached
        prefix, and photo or not, so the list does not change between turns.
        """
        return self._derive(self._chain, marks=True)

    def reading_files(self, file_capable: frozenset[str]) -> ModelChain:
        """A view that sends a PDF on the turn whole to the models that can read one.

        `file_capable` is the catalogue's list of models taking file input.
        An attempt whose every model is on it, or is Claude, keeps the file
        part; any other gets UNSEEN_NOTE in its place and reads the extracted
        text the turn carries anyway (Phase 25).
        """
        return self._derive(self._chain, file_capable=frozenset(file_capable))

    def reads_files(self) -> bool:
        """Whether any model in this chain may be sent a PDF whole."""
        return any(is_claude(m) or m in self._file_capable for m in self._chain)

    def _shown_to(self, models: list[str], messages: list[Message]) -> list[Message]:
        """`messages` as an attempt over `models` may see them.

        A PDF only if all can read it, and the Claude-only text
        (for_claude_only) only on a Claude attempt.
        """
        if self._claude_only and not is_claude(models[0]):
            messages = without_last_copies(messages, self._claude_only)
        if not is_claude(models[0]):
            # A Claude attempt that runs no code drops them itself.
            messages = without_uploads(messages)
        if not has_document(messages):
            return messages
        if all(is_claude(model) or model in self._file_capable for model in models):
            return messages
        log.info("document_withheld", requested=models)
        return without_documents(messages)

    def with_background(self, parts: tuple[str, ...]) -> ModelChain:
        """A view whose answer after a web search leaves `parts` out of the current turn.

        `parts` are the recalled exchanges and the kept group messages, exactly
        as session.compose put them in. The request that asked to search
        carried them and wrote its queries with them; the answer resends the
        whole turn uncached, and needs the question and the pages. Everything
        else in the turn stays, the date, the remembered facts and any image
        included. Nothing changes on a turn that does not search.
        """
        return self._derive(self._chain, background=tuple(parts))

    def for_claude_only(self, parts: tuple[str, ...]) -> ModelChain:
        """A view that sends `parts` of the current turn to Claude attempts only.

        Each is text exactly as it sits in the last user message, such as the
        links note a turn Claude reads for its links carries (Phase 29). An
        attempt on any other model, the failover after Claude refuses or
        fails included, is sent that turn with each part's last copy taken
        out: the note is a cue for Claude's fetch tool, and a link hidden
        behind a word stays hidden from every other model.
        """
        return self._derive(self._chain, claude_only=(*self._claude_only, *parts))

    def in_workspace(self, container_id: str) -> ModelChain:
        """A view whose Claude attempts run code in the sandbox of an earlier turn (Phase 43)."""
        return self._derive(self._chain, workspace=container_id)

    @property
    def opens_files(self) -> str | None:
        """The first entry that would run code this turn, so can open a file, or None.

        Claude alone, with LLM_CODE_EXECUTION on, the credit there, and a
        function offered that carries the server tools.
        """
        if self._claude is None or self._credit.stands() or not self.carries_server_tools:
            return None
        claude = self._claude
        return next((m for m in self._chain if is_claude(m) and claude.runs_code(m)), None)

    def recording_files(self, written: list[str]) -> ModelChain:
        """A view of this chain that adds every file code execution writes to `written`.

        Every attempt's, the moment its response or result block arrives:
        one that is refused, comes back empty, or is cut off mid-stream wrote
        its files all the same, and they sit in the Files API until deleted.
        The caller deletes everything in `written` once the turn is over. The
        answer still carries only its own files, which are the ones to send.
        """
        return self._derive(self._chain, written=written)

    def with_max_tokens(self, max_tokens: int) -> ModelChain:
        """A view of this chain with its own output budget, clamped to the floor like any.

        For a job whose answer has a size of its own, such as /catchup's
        summary on the chime check's chain, whose budget fits a few tokens of
        JSON rather than a summary.
        """
        return self._derive(self._chain, max_tokens=max_tokens)

    def with_claude_effort(self, effort: str) -> ModelChain:
        """A view of this chain that asks Claude entries for `effort`.

        A chat's own /effort, for its replies (Phase 42). A model that does
        not take the level is sent the nearest it does (ClaudeClient). The
        prompt cache is read whatever the level (probed 2026-12-17).
        """
        return self._derive(self._chain, claude_effort=effort)

    def thinking_hard(self, effort: str) -> ModelChain:
        """A view for one turn somebody asked to have thought through (chat/depth.py).

        Claude entries get `effort` and all the room there is, since the
        thinking is spent from it: a scheduling puzzle took 8,000 to 10,600
        tokens of it at every level (2026-12-17), past an ordinary reply's
        whole budget. Unchanged when they already have that effort or more.
        """
        if EFFORT_LEVELS.index(effort) <= EFFORT_LEVELS.index(self._claude_effort):
            return self
        return self._derive(
            self._chain, claude_effort=effort, claude_max_tokens=CLAUDE_MAX_TOKENS_CEILING
        )

    def _derive(
        self,
        chain: list[str],
        *,
        max_tokens: int | None = None,
        claude_effort: str | None = None,
        claude_max_tokens: int | None = None,
        search: WebSearch | None = None,
        tool_capable: frozenset[str] | None = None,
        images: ImageGeneration | None = None,
        withheld: Withheld | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        background: tuple[str, ...] | None = None,
        history: HistorySearch | None = None,
        archive: HistorySearch | None = None,
        file_capable: frozenset[str] | None = None,
        reminders: ReminderSetter | None = None,
        claude_only: tuple[str, ...] | None = None,
        changelog: ChangelogReader | None = None,
        workspace: str | None = None,
        drawer: Drawer | None = None,
        used: frozenset[str] | None = None,
        marks: bool | None = None,
    ) -> ModelChain:
        """A sibling over `chain`, sharing the client and carrying every setting.

        Search and pictures included, so no view can drop either depending on
        the order a caller happens to compose them in. `withheld` travels with
        the picture setting it qualifies, and the chat and the record of
        written files travel like the rest.
        """
        return ModelChain(
            self._client,
            chain=chain,
            max_tokens=max_tokens if max_tokens is not None else self._max_tokens,
            reasoning_effort=self._reasoning_effort,
            sleep=self._sleep,
            search=search if search is not None else self._search,
            tool_capable=tool_capable if tool_capable is not None else self._tool_capable,
            images=images if images is not None else self._images,
            withheld=withheld if images is not None else self._withheld,
            claude=self._claude,
            claude_effort=claude_effort if claude_effort is not None else self._claude_effort,
            # A view given a size of its own keeps it on Claude too.
            claude_max_tokens=claude_max_tokens
            or (self._claude_max_tokens if max_tokens is None else None),
            credit=self._credit,
            funds=self._funds,
            chat_id=chat_id if chat_id is not None else self._chat_id,
            written=written if written is not None else self._written,
            background=background if background is not None else self._background,
            answer_history_tokens=self._answer_history_tokens,
            flex=self._flex,
            history=history if history is not None else self._history,
            archive=archive if archive is not None else self._archive,
            file_capable=file_capable if file_capable is not None else self._file_capable,
            reminders=reminders if reminders is not None else self._reminders,
            claude_only=claude_only if claude_only is not None else self._claude_only,
            changelog=changelog if changelog is not None else self._changelog,
            workspace=workspace if workspace is not None else self._workspace,
            drawer=drawer if drawer is not None else self._drawer,
            used=used if used is not None else self._used,
            marks=marks if marks is not None else self._marks,
            spend=self._spend,
        )

    @property
    def _offers_tools(self) -> bool:
        return bool(self._offered_names())

    @property
    def offers_tools(self) -> bool:
        """Whether a function is offered at all."""
        return self._offers_tools

    @property
    def carries_server_tools(self) -> bool:
        """Whether a function is offered that carries Claude's server tools.

        A Claude attempt adds web_fetch and code execution only to a request
        offering a function other than set_reminder or read_changelog
        (llm/claude.py, `carries_server_tools`), so a turn led by Claude to
        read a link needs this true (Phase 29). Search, pictures and history
        search carry them.
        """
        return self._search is not None or self._images is not None or self._history is not None

    def _having_used(self, name: str) -> ModelChain:
        """A view for the rest of a turn that has run the function `name`: it is offered no more."""
        return self._derive(self._chain, used=self._used | {name})

    def _tools_for(
        self, models: list[str], *, active: bool, whole: bool = False
    ) -> list[dict[str, Any]] | None:
        """The functions for an attempt over `models`, or None if none are offered.

        Search first, then pictures, always in that order: the list rides at
        the front of the request, so a shifting order would miss the cache.
        A Claude entry always counts as able to call them: the catalogue that
        says which models can is OpenRouter's, and does not list it. `whole`
        includes those the turn has used, for a request that must match the
        one before it and take them back.
        """
        if not active or not self._offers_tools:
            return None
        if not all(is_claude(model) or model in self._tool_capable for model in models):
            return None
        tools = [self._search.tool()] if self._search is not None else []
        if self._images is not None:
            tools.append(self._images.tool())
        if self._history is not None:
            # After the two that came first, so they keep their bytes at the front.
            whole_history = self._archive is not None and all(is_claude(m) for m in models)
            tools.append(HISTORY_TOOL_WHOLE if whole_history else HISTORY_TOOL)
        if self._changelog is not None:
            # After those, before set_reminder (Phase 36).
            tools.append(CHANGELOG_TOOL)
        if self._reminders is not None:
            # Last of those, for the same reason (Phase 33).
            tools.append(REMINDER_TOOL)
        if self._marks and all(is_claude(model) for model in models):
            # After even that (Phase 49).
            tools.append(MARK_TOOL)
        if whole:
            return tools
        return [tool for tool in tools if tool["function"]["name"] not in self._used]

    async def complete(
        self, messages: list[Message], *, output_schema: dict[str, Any] | None = None
    ) -> Completion:
        """The whole buffered turn: an answer, or searches or a picture and then an answer.

        The same round trip as stream(), without the streaming. The completion
        returned is the answer, carrying every chat request's tokens and cost,
        so the budget counts the searches and the call that asked for them. A
        picture rides on it as `image`, with its cost kept apart.

        `output_schema` asks a Claude attempt for JSON in that shape
        (structured output), for the chime check. An OpenRouter attempt is sent
        as before and its answer read the old way.
        """
        return await self._complete_turn(messages, output_schema=output_schema)

    async def _complete_turn(
        self,
        messages: list[Message],
        *,
        output_schema: dict[str, Any] | None = None,
        kept: _Kept | None = None,
    ) -> Completion:
        """One request offering the functions, what it asked for, and the answer after it.

        `kept` is set when this is the rest of a turn that looked something up.
        """
        first = await self._complete_attempts(
            messages, offer_tools=self._offers_tools, output_schema=output_schema, kept=kept
        )
        if self._offers_tools:
            call = self._textual_call(
                first.text,
                first.tool_calls,
                model=first.model,
                provider=first.provider,
                finish_reason=first.finish_reason,
                usage_reported=first.tokens is not None,
            )
            if call is not None:
                first = replace(first, text="", tool_calls=(call,))
        outcome = await self._act_on(
            first.tool_calls, messages, model=first.model, provider=first.provider
        )
        if outcome is None:
            return first
        if outcome.said is not None:
            return replace(
                first,
                text="\n\n".join(part for part in (first.text, outcome.said) if part),
                tool_calls=(),
                image=outcome.image,
                finish_reason="stop",
            )

        view = self.for_claude_only(outcome.claude_only) if outcome.claude_only else self
        rest = view._having_used(outcome.looked_up) if outcome.looked_up else None
        try:
            if rest is not None and rest._offers_tools:
                answer = await rest._complete_turn(outcome.messages, kept=outcome.kept)
            else:
                answer = await view._complete_attempts(
                    outcome.messages, offer_tools=False, kept=outcome.kept
                )
        except LLMError:
            self._unanswered(first.model, first.provider, first.tokens, outcome.spent)
            raise
        # The first response can run code before it calls the bot's tool, and
        # that code's files are part of the turn as much as the answer's.
        answer = replace(
            answer,
            image=outcome.image or answer.image,
            files=first.files + answer.files,
            workspace=answer.workspace or first.workspace,
        )
        citations = outcome.citations or (answer.citations if outcome.looked_up else ())
        extra = combined_usage(first.tokens, outcome.spent)
        if extra is None:
            return replace(answer, citations=tuple(citations))
        costs = [cost for cost in (answer.cost, extra.cost) if cost is not None]
        return replace(
            answer,
            prompt_tokens=answer.prompt_tokens + extra.prompt,
            completion_tokens=answer.completion_tokens + extra.completion,
            reasoning_tokens=answer.reasoning_tokens + extra.reasoning,
            cached_tokens=answer.cached_tokens + extra.cached,
            cache_write_tokens=answer.cache_write_tokens + extra.cache_write,
            cost=sum(costs) if costs else None,
            citations=tuple(citations),
            web_searches=answer.web_searches + extra.web_searches,
        )

    async def _complete_attempts(
        self,
        messages: list[Message],
        *,
        offer_tools: bool,
        output_schema: dict[str, Any] | None = None,
        kept: _Kept | None = None,
    ) -> Completion:
        """Stage 1: the primary, with backoff. Stage 2: the rest, in batches.

        `kept` is what its own entry is sent in place of `messages`, until
        that is refused or comes back empty.
        """
        budget = self._max_tokens
        last_error: LLMError | None = None
        # See _stream_attempts(): the primary draws on no daily free-model
        # budget, the fallback entries all draw on the same one.
        primary_wall: float | None = None
        fallback_wall: float | None = None
        # The entries that daily budget refused, or would have.
        capped: set[str] = set()
        empty_stops = 0
        # See _stream_attempts(): an attempt whose tools are rejected turns
        # them off for the rest of the call.
        tools_active = offer_tools and self._offers_tools
        # Without Claude entries while the credit wall stands, so the next
        # entry leads, retries and all.
        chain = self._live_chain()
        primary = chain[0]

        for attempt in range(PRIMARY_ATTEMPTS):
            tools = self._tools_for([primary], active=tools_active)
            try:
                return await self._call(
                    [primary],
                    messages,
                    budget,
                    stage="primary",
                    tools=tools,
                    output_schema=output_schema,
                    kept=kept,
                )
            except (LLMCreditExhausted, LLMRefused) as exc:
                # Neither clears on a retry. Hand the turn on.
                last_error = exc
                self._claude_declined(exc, stage="primary", model=primary)
                break
            except LLMPaymentRequired as exc:
                # About the account, so neither a retry nor dropping the tools
                # helps. Until 2026-12-15 it did both, and the Claude entry
                # beneath answered with no tools.
                last_error = exc
                self._unfunded(exc, stage="primary", models=[primary])
                break
            except LLMRateLimited as exc:
                last_error = exc
                resets_in = self._wall(exc)
                if resets_in is not None:
                    # Retrying into a wall wastes a call and holds the handler
                    # open. The rest of the chain is still worth trying: these
                    # are different models and the limit may not be shared.
                    primary_wall = resets_in
                    log.warning(
                        "quota_exhausted",
                        stage="primary",
                        model=primary,
                        resets_in=round(resets_in),
                    )
                    break
                # Backoff gives the primary time to recover, so it is only
                # worth paying while a primary attempt remains. After the last
                # one the next call is a different batch of models.
                #
                # Whether that pause also lets the shared pool recover is the
                # open question: finding #4 says congestion is global. The
                # fallback stage's elapsed_ms measures exactly that, so if the
                # batch gets slower without this sleep, the number says so.
                more_attempts = attempt + 1 < PRIMARY_ATTEMPTS
                delay = self._delay(attempt, exc.retry_after) if more_attempts else 0.0
                log.info(
                    "primary_rate_limited",
                    attempt=attempt + 1,
                    retry_after=exc.retry_after,
                    sleeping=round(delay, 1),
                )
                if more_attempts:
                    await self._sleep(delay)
            except EmptyCompletion as exc:
                last_error = exc
                # See stream(): a larger budget answers a starved completion,
                # never a voluntary stop.
                widened = self._widened([primary], budget) if exc.starved else budget
                if not exc.starved:
                    empty_stops += 1
                log.info(
                    "primary_empty_completion",
                    attempt=attempt + 1,
                    finish_reason=exc.finish_reason,
                    starved=exc.starved,
                    reasoning_chars=exc.reasoning_chars,
                    reasoning_tokens=exc.reasoning_tokens,
                    budget=self._budget_for([primary], budget),
                    widened_to=self._budget_for([primary], widened),
                )
                if not exc.starved:
                    kept = self._without_kept(kept, [primary], exc)
                    if empty_stops >= EMPTY_STOP_ATTEMPTS:
                        break
                    continue
                if widened == budget:
                    # No more room to give, so retrying changes nothing.
                    break
                budget = widened
            except LLMBadRequest as exc:
                if tools is None and not is_claude(primary):
                    # The request is malformed. Every model will reject it too, so
                    # failing now beats burning the chain to prove it.
                    raise
                last_error = exc
                if self._keeps(kept, [primary]):
                    # The withdrawal is the likeliest thing refused, so the
                    # same model is asked again as every other one is.
                    kept = self._without_kept(kept, [primary], exc)
                    continue
                if tools is None:
                    # On Claude a 400 says nothing about the OpenRouter entries:
                    # the request was translated for one API, not built for all.
                    log.warning("claude_bad_request", model=primary, error=str(exc)[:200])
                    break
                # Carrying the tool, the tool is the likeliest thing malformed.
                tools_active = self._tools_dropped("primary", [primary], exc)
            except LLMError as exc:
                last_error = exc
                if tools is not None:
                    # Carrying the tool, the tool is the likeliest thing at fault,
                    # same as a bad request above. Try again without it.
                    tools_active = self._tools_dropped("primary", [primary], exc)
                    continue
                # A timeout, a transport failure, or any upstream error other
                # than a 429, a 400 or a 402 (a 5xx, a 403 or 404 for a model
                # withdrawn or gated) is not congestion, and asking the same model
                # again fixes none of them. The free chain draws on a different
                # budget, so it gets the turn.
                # Until 2026-09-22 this raised instead, and a primary that
                # timed out or returned a 502 failed the whole turn without
                # trying one free model; in production that was /remind, the
                # one caller of the buffered path. The streaming path now makes
                # the same move (primary_failed below).
                log.info(
                    "primary_failed",
                    attempt=attempt + 1,
                    error=str(exc)[:200],
                    tried=exc.tried,
                )
                break

        # A list that can grow: a batch refused for payment is asked again one
        # model at a time (_split).
        batches = batch_models(chain[1:])
        for position, batch in enumerate(batches):
            if fallback_wall is not None:
                # One refused batch means the account's daily free-model budget
                # is spent, so every remaining batch would be refused too.
                log.info("fallback_batch_skipped", batch=batch)
                capped.update(batch)
                continue
            if self._credit.stands() and all(is_claude(model) for model in batch):
                # Walled during this very turn, by an earlier attempt.
                continue
            tools = self._tools_for(batch, active=tools_active)
            try:
                return await self._call(
                    batch,
                    messages,
                    budget,
                    stage="fallback",
                    tools=tools,
                    output_schema=output_schema,
                    kept=kept,
                )
            except LLMError as exc:
                # Every failure mode is worth trying the next batch for.
                # LLMBadRequest is the exception, and stage 1 already raised it.
                last_error = exc
                if isinstance(exc, LLMCreditExhausted | LLMRefused):
                    self._claude_declined(exc, stage="fallback", model=batch[0])
                elif self._keeps(kept, batch) and isinstance(exc, LLMBadRequest | EmptyCompletion):
                    kept = self._without_kept(kept, batch, exc)
                    batches.insert(position + 1, batch)
                elif isinstance(exc, LLMPaymentRequired):
                    if len(batch) > 1:
                        batches[position + 1 : position + 1] = self._split(batch)
                    else:
                        self._unfunded(exc, stage="fallback", models=batch)
                elif tools is not None and not isinstance(exc, LLMRateLimited | EmptyCompletion):
                    tools_active = self._tools_dropped("fallback", batch, exc)
                resets_in = self._wall(exc)
                if resets_in is not None:
                    log.warning(
                        "quota_exhausted", stage="fallback", batch=batch, resets_in=round(resets_in)
                    )
                    fallback_wall = resets_in
                    capped.update(batch)
                log.info(
                    "fallback_batch_failed",
                    batch=batch,
                    error=str(exc)[:200],
                    # Which entries of this batch the server burned before
                    # giving up. Without it a three-model batch failing looks
                    # identical to one model failing.
                    tried=exc.tried,
                )

        if primary_wall is not None:
            raise self._quota_exhausted(primary_wall, last_error)
        if all(self._walled(model) for model in self._chain):
            raise self._out_of_funds(last_error)
        if fallback_wall is not None and self._only_capped_left(capped):
            raise self._quota_exhausted(fallback_wall, last_error)
        if fallback_wall is not None:
            log.warning(
                "fallback_quota_exhausted", resets_in=round(fallback_wall), primary_walled=False
            )

        log.warning("chain_exhausted", chain=self._chain, last_error=str(last_error)[:200])
        raise LLMUnavailable(
            f"every model in the chain failed, last error: {last_error}"
        ) from last_error

    async def stream(
        self, messages: list[Message]
    ) -> AsyncIterator[ContentDelta | Working | ImageReady | StreamFinished]:
        """The whole streamed turn: an answer, or searches or a picture and then an answer.

        When search or pictures are on, the first request offers the model
        their functions. Most turns it simply answers, and that answer is the
        turn. When it asks for one instead, nothing has reached the user yet:
        the bot runs the searches (up to three, at once) or draws the picture
        as requests of their own, then asks again with a note in the current
        turn and no tool it can use, so the second answer cannot ask again. A
        history search is the exception: the others are still offered once. After
        a search that answer carries only the newest history. A picture is yielded as
        ImageReady the moment it exists, before that answer starts. A failed
        search or picture is still answered, and the model is told to say so.
        The final event carries the whole turn's chat usage, so the budget
        counts every chat request; a picture's cost rides on the picture.
        """
        async for event in self._stream_turn(messages):
            yield event

    async def _stream_turn(
        self, messages: list[Message], *, kept: _Kept | None = None
    ) -> AsyncIterator[ContentDelta | Working | ImageReady | StreamFinished]:
        """As _complete_turn, streamed."""
        offered = self._offers_tools
        first: StreamFinished | None = None
        # Claude may write a line before calling a tool (OpenRouter's models
        # measured none), and it is on screen before the call is known.
        said_first = False
        async for event in self._stream_attempts(messages, offer_tools=offered, kept=kept):
            if isinstance(event, StreamFinished):
                first = event
            else:
                said_first = said_first or isinstance(event, ContentDelta)
                yield event
        if first is None:
            return

        if offered and self._wanted_kind(first.tool_calls) == SEARCH_TOOL_NAME:
            yield Working("search")
        elif (
            offered
            and self._archive is not None
            and (self._wanted_kind(first.tool_calls) == HISTORY_TOOL_NAME)
        ):
            # A year in review reads for 10 to 20 seconds (llm/lookback.py).
            yield Working("history")
        outcome = (
            await self._act_on(
                first.tool_calls, messages, model=first.model, provider=first.provider
            )
            if offered
            else None
        )
        if outcome is None:
            yield first
            return

        if outcome.image is not None:
            yield ImageReady(outcome.image)
        if said_first:
            # The answer continues the same message, so it starts a paragraph
            # rather than running on from the line before the call.
            yield ContentDelta("\n\n")
        if outcome.said is not None:
            yield ContentDelta(outcome.said)
            yield replace(first, tool_calls=(), finish_reason="stop")
            return
        prior = combined_usage(first.tokens, outcome.spent)
        view = self.for_claude_only(outcome.claude_only) if outcome.claude_only else self
        rest = view._having_used(outcome.looked_up) if outcome.looked_up else None
        following: AsyncIterator[ContentDelta | Working | ImageReady | StreamFinished] = (
            rest._stream_turn(outcome.messages, kept=outcome.kept)
            if rest is not None and rest._offers_tools
            else view._stream_attempts(outcome.messages, offer_tools=False, kept=outcome.kept)
        )
        try:
            async for later in following:
                if isinstance(later, StreamFinished):
                    # As in complete(): code run before the call wrote files too.
                    yield replace(
                        later,
                        # The rest of a turn that looked something up has its own.
                        prior=combined_usage(prior, later.prior),
                        citations=outcome.citations
                        or (later.citations if outcome.looked_up else ()),
                        files=first.files + later.files,
                        workspace=later.workspace or first.workspace,
                    )
                else:
                    yield later
        except LLMError:
            self._unanswered(first.model, first.provider, first.tokens, outcome.spent)
            raise

    async def _stream_attempts(
        self, messages: list[Message], *, offer_tools: bool, kept: _Kept | None = None
    ) -> AsyncIterator[ContentDelta | Working | StreamFinished]:
        """The same policy as `complete`, with one hard extra constraint.

        Retrying is only safe before the first fragment reaches the user. Once
        text has been shown, falling back to another model would either
        duplicate what is on screen or splice two different answers together,
        so any failure after that point is final and the caller keeps whatever
        arrived. In practice this costs little: a 429 is decided server side
        before the stream opens, which is exactly when retrying still works.
        `kept` is as for _complete_attempts.
        """
        budget = self._max_tokens
        last_error: LLMError | None = None
        # Tracked apart because they mean different things to the user. The
        # primary is paid and draws on no daily free-model budget; every
        # fallback entry does, and that budget is per account, so one refused
        # batch means all of them are refused. This split is the reason a paid
        # head is worth having: when the free pool walls, it walls entirely.
        primary_wall: float | None = None
        fallback_wall: float | None = None
        # The fallback entries that budget refused, or would have.
        capped: set[str] = set()
        # A primary that keeps ending its turn with no content, as distinct
        # from one that ran out of room. See EmptyCompletion.
        empty_stops = 0
        primary_empty = False
        # A primary that hard failed: a timeout, a transport failure, or an
        # upstream 5xx, none of which a same-model retry can fix. Set in the
        # LLMError branch below. 2026-09-22: before this flag existed, stages
        # being [primary] * PRIMARY_ATTEMPTS meant the next stage after a hard
        # failure was another primary attempt, so a timeout was retried up to
        # PRIMARY_ATTEMPTS times, about 6 minutes at the 120s client timeout,
        # before the healthy free chain ever got a turn.
        primary_failed = False
        # The tools stay offered until an attempt carrying them fails for a
        # reason other than congestion or an empty answer. Then they are off
        # for the rest of the call, and the next attempt runs without them: a
        # rejected tool costs the reply its search or picture, never the reply.
        tools_active = offer_tools and self._offers_tools
        # Without Claude entries while the credit wall stands, so the next
        # entry leads, retries and all.
        chain = self._live_chain()
        primary = chain[0]

        stages: list[tuple[list[str], str]] = [([primary], "primary")] * PRIMARY_ATTEMPTS
        # Can grow as it is walked: a batch refused for payment is asked again
        # one model at a time (_split).
        stages += [(batch, "fallback") for batch in batch_models(chain[1:])]

        for attempt, (models, stage) in enumerate(stages):
            if self._credit.stands() and all(is_claude(model) for model in models):
                # Walled during this very turn, by an earlier attempt.
                continue
            if stage == "primary" and primary_wall is not None:
                # Its quota is gone. A second attempt would spend a request to
                # be told so again.
                continue
            if stage == "primary" and primary_empty:
                # It answered with reasoning and no content, twice. A third
                # attempt is a third generation billed for nothing.
                continue
            if stage == "primary" and primary_failed:
                # It hard failed with no tool to blame (see the LLMError branch
                # below). Retrying the same model would just repeat the wait.
                continue
            if stage == "fallback" and fallback_wall is not None:
                capped.update(models)
                if primary_wall is not None or primary_empty or primary_failed:
                    continue
                # The batch is certain to be refused, and the primary is not
                # subject to that budget, so spend the attempt where it can
                # still produce an answer. But only when the primary is itself
                # still usable: one that is already walled, empty twice, or
                # hard failed would just fail again, so there is nothing left
                # to spend this attempt on.
                models, stage = [primary], "primary"
            tools = self._tools_for(models, active=tools_active)
            started = False
            # The opening of a reply that could still be a search written as
            # text (search.textual_search), held until it is clearly not one so
            # a raw "call:web_search{...}" never reaches the chat. Held here,
            # before `started`, so a failure while holding retries and falls
            # back like any failure before output: nothing is on screen.
            holding = bool(tools) and (
                self._search is not None
                or self._history is not None
                or self._reminders is not None
                or self._changelog is not None
            )
            held: list[str] = []
            # Per stage, so the log separates "the model thought for two
            # minutes" from "the pool made us wait". Nothing else measured it,
            # and reading it off timestamps by hand is how this went unnoticed.
            began = time.monotonic()
            first_text_ms: int | None = None
            try:
                async for raw in self._open_stream(models, messages, budget, tools, kept):
                    event: ContentDelta | Working | StreamFinished = raw
                    if holding and isinstance(event, ContentDelta):
                        if event.takes_over:
                            # Nothing held reached the chat, so the model that
                            # took over simply has the reply to itself.
                            held = []
                        held.append(event.text)
                        if might_be_textual_search("".join(held)):
                            continue
                        holding = False
                        event = replace(event, text="".join(held), takes_over=False)
                        held = []
                    if isinstance(event, StreamFinished) and held:
                        call = self._textual_call(
                            "".join(held),
                            event.tool_calls,
                            model=event.model,
                            provider=event.provider,
                            finish_reason=event.finish_reason,
                            usage_reported=event.tokens is not None,
                        )
                        if call is not None:
                            yield replace(event, tool_calls=(call,))
                            continue
                        # Held to the end and not a call: the whole reply.
                        if not started:
                            started = True
                            first_text_ms = self._elapsed_ms(began)
                            log.info(
                                "stream_started",
                                stage=stage,
                                requested=models,
                                budget=self._budget_for(models, budget),
                                reasoning_effort=self._effort_for(models),
                                tools=self._offered(models, tools),
                                tools_withdrawn=self._keeps(kept, models),
                                elapsed_ms=self._elapsed_ms(began),
                            )
                        yield ContentDelta("".join(held))
                        held = []
                    if isinstance(event, ContentDelta) and not started:
                        started = True
                        first_text_ms = self._elapsed_ms(began)
                        log.info(
                            "stream_started",
                            stage=stage,
                            requested=models,
                            budget=self._budget_for(models, budget),
                            # Logged per call, not just at startup: reasoning is
                            # spent before content, so when an answer comes back
                            # empty this line says what was asked for.
                            reasoning_effort=self._effort_for(models),
                            # Which functions this attempt was offered.
                            tools=self._offered(models, tools),
                            tools_withdrawn=self._keeps(kept, models),
                            elapsed_ms=self._elapsed_ms(began),
                        )
                    if isinstance(event, StreamFinished):
                        self._look_up(
                            models, messages, event.generation_id, event.provider, first_text_ms
                        )
                    yield event
                return

            except (LLMCreditExhausted, LLMRefused) as exc:
                if started:
                    # Text is on screen; a refusal after it is final.
                    raise
                last_error = exc
                self._claude_declined(exc, stage=stage, model=models[0])
                if stage == "primary":
                    # Neither clears on a retry, so no more primary attempts.
                    primary_failed = True

            except LLMPaymentRequired as exc:
                if started:
                    raise
                last_error = exc
                # About the account: the tools stay, and nothing is retried.
                if len(models) > 1:
                    stages[attempt + 1 : attempt + 1] = [
                        (alone, stage) for alone in self._split(models)
                    ]
                else:
                    self._unfunded(exc, stage=stage, models=models)
                if stage == "primary":
                    primary_failed = True

            except LLMBadRequest as exc:
                if started or (tools is None and not is_claude(models[0])):
                    raise
                last_error = exc
                if self._keeps(kept, models):
                    # As in _complete_attempts: the same model again, without it.
                    kept = self._without_kept(kept, models, exc)
                    if stage == "fallback":
                        stages.insert(attempt + 1, (models, stage))
                    continue
                if tools is None:
                    # On Claude a 400 says nothing about the OpenRouter entries:
                    # the request was translated for one API, not built for all.
                    log.warning("claude_bad_request", model=models[0], error=str(exc)[:200])
                    if stage == "primary":
                        primary_failed = True
                    continue
                # Without the tool a 400 fails the turn at once, since every
                # model would reject the same request. With it, the tool is the
                # one thing an ordinary turn does not send, so it goes first.
                tools_active = self._tools_dropped(stage, models, exc)

            except EmptyCompletion as exc:
                if started:
                    raise
                last_error = exc
                # Only a starved completion is worth more room. A model that
                # ended its own turn stops in the same place at twice the
                # budget, so widening there buys a second identical failure.
                widened = self._widened(models, budget) if exc.starved else budget
                if not exc.starved:
                    empty_stops += 1
                log.info(
                    "stream_empty",
                    attempt=attempt + 1,
                    stage=stage,
                    requested=models,
                    finish_reason=exc.finish_reason,
                    starved=exc.starved,
                    reasoning_chars=exc.reasoning_chars,
                    reasoning_tokens=exc.reasoning_tokens,
                    budget=self._budget_for(models, budget),
                    widened_to=self._budget_for(models, widened),
                    tried=exc.tried,
                    elapsed_ms=self._elapsed_ms(began),
                )
                if not exc.starved:
                    if stage == "fallback" and self._keeps(kept, models):
                        stages.insert(attempt + 1, (models, stage))
                    kept = self._without_kept(kept, models, exc)
                    if stage == "primary" and empty_stops >= EMPTY_STOP_ATTEMPTS:
                        # Twice is enough to tell a glitch from a model that
                        # will not answer this prompt. Let the chain have it.
                        primary_empty = True
                    continue
                if widened == budget and stage == "primary":
                    # No more room to give. Until 2026-12-17 the same budget
                    # was asked for again, up to PRIMARY_ATTEMPTS times.
                    primary_empty = True
                    continue
                budget = widened

            except LLMRateLimited as exc:
                if started:
                    # Text is already on screen. Nothing safe left to do.
                    raise
                last_error = exc
                resets_in = self._wall(exc)
                if resets_in is not None:
                    if stage == "primary":
                        primary_wall = resets_in
                    else:
                        fallback_wall = resets_in
                        capped.update(models)
                    log.warning(
                        "quota_exhausted", stage=stage, models=models, resets_in=round(resets_in)
                    )
                elif stage == "primary":
                    more_attempts = self._primary_follows(
                        stages, attempt, primary_wall, fallback_wall
                    )
                    delay = self._delay(attempt, exc.retry_after) if more_attempts else 0.0
                    log.info(
                        "stream_rate_limited",
                        attempt=attempt + 1,
                        stage=stage,
                        requested=models,
                        # Both None means the server sent no headers at all,
                        # which is the difference between our backoff guessing
                        # and the server telling us when to come back.
                        retry_after=exc.retry_after,
                        resets_in=exc.resets_in,
                        tried=exc.tried,
                        sleeping=round(delay, 1),
                        elapsed_ms=self._elapsed_ms(began),
                    )
                    if more_attempts:
                        await self._sleep(delay)

            except LLMError as exc:
                if started:
                    raise
                last_error = exc
                log.info(
                    "stream_failed",
                    stage=stage,
                    models=models,
                    error=str(exc)[:200],
                    tried=exc.tried,
                    elapsed_ms=self._elapsed_ms(began),
                )
                if tools is not None:
                    # Carrying the tool, the tool is the likeliest thing at
                    # fault, so only it comes off: the next primary attempt
                    # still runs. Without one there is nothing left to blame
                    # on the request, and the next stage should be a fallback,
                    # not the same model again (2026-09-22, see primary_failed
                    # above).
                    tools_active = self._tools_dropped(stage, models, exc)
                elif stage == "primary":
                    primary_failed = True

        if primary_wall is not None:
            raise self._quota_exhausted(primary_wall, last_error)
        if all(self._walled(model) for model in self._chain):
            raise self._out_of_funds(last_error)
        if fallback_wall is not None and self._only_capped_left(capped):
            raise self._quota_exhausted(fallback_wall, last_error)
        if fallback_wall is not None:
            # Measured: the primary answered a different message ten seconds
            # after a turn reported "try again in about 21 hours". Only the
            # primary's own wall justifies that reply; a spent fallback budget
            # with a merely congested primary means shortly, not tomorrow.
            log.warning(
                "fallback_quota_exhausted",
                resets_in=round(fallback_wall),
                primary_walled=False,
            )

        log.warning("stream_chain_exhausted", chain=self._chain)
        raise LLMUnavailable(
            f"every model in the chain failed, last error: {last_error}"
        ) from last_error

    async def _call(
        self,
        models: list[str],
        messages: list[Message],
        budget: int,
        *,
        stage: str,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        kept: _Kept | None = None,
    ) -> Completion:
        """One buffered request, reporting what it was billed if it gave no answer."""
        try:
            return await self._call_once(
                models,
                messages,
                budget,
                stage=stage,
                tools=tools,
                output_schema=output_schema,
                kept=kept,
            )
        except LLMError as exc:
            self._note_billed(exc)
            raise

    async def _call_once(
        self,
        models: list[str],
        messages: list[Message],
        budget: int,
        *,
        stage: str,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        kept: _Kept | None = None,
    ) -> Completion:
        began = time.monotonic()
        withdraw = self._withdrawn(kept, models, tools)
        sent = tools
        if kept is not None and withdraw is not False:
            messages, sent = kept.messages, self._tools_for(models, active=True, whole=True)
        messages = self._shown_to(models, messages)
        budget = self._budget_for(models, budget)
        if is_claude(models[0]):
            completion = await self._claude_client().complete(
                models[0],
                messages,
                max_tokens=budget,
                effort=self._claude_effort,
                tools=sent,
                output_schema=output_schema,
                chat_id=self._chat_id,
                written=self._written,
                withdraw=withdraw,
                container=self._workspace,
            )
        else:
            completion = await self._client.complete(
                models,
                messages,
                max_tokens=budget,
                reasoning_effort=self._reasoning_effort,
                tools=tools,
                session=self._session,
                provider_order=self._provider_order(models),
            )
        log.info(
            "completion",
            stage=stage,
            elapsed_ms=self._elapsed_ms(began),
            # The serving model comes from the response: with a models array
            # the server decides, and the request is only a preference.
            served_by=completion.model,
            provider=completion.provider,
            requested=models,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            reasoning_tokens=completion.reasoning_tokens,
            reasoning_effort=self._effort_for(models),
            cached_tokens=completion.cached_tokens,
            cache_write_tokens=completion.cache_write_tokens,
            budget=budget,
            tools=self._offered(models, tools, structured=output_schema is not None),
            tools_withdrawn=withdraw is not False,
            web_searches=completion.web_searches,
            finish_reason=completion.finish_reason,
        )
        self._look_up(models, messages, completion.generation_id, completion.provider, None)
        return completion

    def _note_billed(self, exc: LLMError) -> None:
        """Report what an attempt that gave no answer was billed, if it was."""
        if exc.billed is None or exc.billed.tokens.cost == 0:
            return
        log.info(
            "unanswered_billed",
            model=exc.billed.model,
            failure=type(exc).__name__,
            completion_tokens=exc.billed.tokens.completion,
            cost_usd=exc.billed.tokens.cost,
        )
        if self._spend is not None:
            self._spend(self._chat_id, exc.billed)

    def _unanswered(
        self, model: str | None, provider: str | None, *spent: TokenUsage | None
    ) -> None:
        """The same for a request that asked for a function, when the answer after it failed."""
        tokens = combined_usage(*spent)
        if tokens is None:
            return
        failed = LLMError("the answer after a function failed")
        failed.billed = Billed(model or self.primary, tokens, provider)
        self._note_billed(failed)

    def _look_up(
        self,
        models: list[str],
        messages: list[Message],
        generation_id: str | None,
        provider: str | None,
        first_text_ms: int | None,
    ) -> None:
        """Look up an OpenRouter reply that left flex or was slow, in the background."""
        if generation_id is None or is_claude(models[0]):
            return
        # A request carrying a file sends no flex order (see the client).
        flex_preferred = bool(self._provider_order(models)) and not has_document(messages)
        reason = generations.reason_to_look(
            flex_preferred=flex_preferred, provider=provider, first_text_ms=first_text_ms
        )
        if reason is not None:
            generations.look_up_later(
                self._client,
                generation_id,
                reason=reason,
                model=models[0],
                first_text_ms=first_text_ms,
            )

    async def _open_stream(
        self,
        models: list[str],
        messages: list[Message],
        budget: int,
        tools: list[dict[str, Any]] | None,
        kept: _Kept | None = None,
    ) -> AsyncIterator[ContentDelta | Working | StreamFinished]:
        """One streamed request, reporting what it was billed if it gave no answer."""
        try:
            async for event in self._open_once(models, messages, budget, tools, kept):
                yield event
        except LLMError as exc:
            self._note_billed(exc)
            raise

    def _open_once(
        self,
        models: list[str],
        messages: list[Message],
        budget: int,
        tools: list[dict[str, Any]] | None,
        kept: _Kept | None = None,
    ) -> AsyncIterator[ContentDelta | Working | StreamFinished]:
        """One streamed request, through whichever API the attempt's models belong to."""
        withdraw = self._withdrawn(kept, models, tools)
        if kept is not None and withdraw is not False:
            messages = kept.messages
            tools = self._tools_for(models, active=True, whole=True)
        messages = self._shown_to(models, messages)
        budget = self._budget_for(models, budget)
        if is_claude(models[0]):
            return self._claude_client().stream(
                models[0],
                messages,
                max_tokens=budget,
                effort=self._claude_effort,
                tools=tools,
                chat_id=self._chat_id,
                written=self._written,
                withdraw=withdraw,
                container=self._workspace,
            )
        return self._client.stream(
            models,
            messages,
            max_tokens=budget,
            reasoning_effort=self._reasoning_effort,
            tools=tools,
            session=self._session,
            provider_order=self._provider_order(models),
        )

    def _budget_for(self, models: list[str], budget: int) -> int:
        """What an attempt is sent: on Claude, LLM_CLAUDE_MAX_TOKENS, doubled once widened.

        `budget` is the shared one, which every attempt of a turn widens from.
        """
        if self._claude_budget is None or not is_claude(models[0]):
            return budget
        if budget <= self._max_tokens:
            return self._claude_budget
        return clamp(self._claude_budget * 2, CLAUDE_MAX_TOKENS_CEILING)

    def _widened(self, models: list[str], budget: int) -> int:
        """The shared budget for the attempt after a starved one; the same when there is no more.

        Claude's own budget is doubled once, not twice: each try can run a
        whole sandbox turn again, at around $0.30. Until 2026-12-17 the room
        was an offset under MAX_TOKENS_CEILING, so 6,000 went to 8,000 and
        then 8,192, and the last try was paid for and all but the same.
        """
        widened = widen(budget)
        grew = self._budget_for(models, widened) > self._budget_for(models, budget)
        return widened if grew else budget

    def _claude_client(self) -> ClaudeClient:
        """The Claude client, which settings guarantee whenever a Claude entry exists."""
        if self._claude is None:
            # Settings refuse to start with a Claude entry and no key, so this
            # is a wiring fault. Raised as a failure, so the chain moves on.
            raise LLMError("a Claude entry is configured but no Claude client was given")
        return self._claude

    def _effort_for(self, models: list[str]) -> str:
        """The effort an attempt over `models` asks for, for the log lines that say so."""
        return self._claude_effort if is_claude(models[0]) else self._reasoning_effort

    def _walled(self, model: str) -> bool:
        """Whether asking `model` now would only be refused for payment again."""
        return self._credit.stands() if is_claude(model) else self._funds.stands(model)

    def _live_chain(self) -> list[str]:
        """The chain without the entries that cannot be paid for just now.

        Claude entries while the credit wall stands, and each OpenRouter model
        the account was refused. So the next entry leads, with the primary's
        retries. A chain of Claude entries alone, such as a chime check on one,
        has nothing left, and is told when the credit is back rather than tried
        into the wall.
        """
        live = [model for model in self._chain if not self._walled(model)]
        if not live:
            raise self._out_of_funds(None)
        skipped = [model for model in self._chain if model not in live]
        if any(is_claude(model) for model in skipped):
            log.info(
                "claude_skipped",
                reason="credit",
                until=self._credit.until.isoformat() if self._credit.until else None,
            )
        unfunded = [model for model in skipped if not is_claude(model)]
        if unfunded:
            log.info("unfunded_skipped", models=unfunded)
        return live

    def _only_capped_left(self, capped: set[str]) -> bool:
        """Whether all that can be paid for is out of its daily budget.

        Then the turn is out until that budget resets. With a paid entry that
        merely failed still there, it is not: that one may answer in a moment.
        """
        return all(model in capped or self._walled(model) for model in self._chain)

    def _out_of_funds(self, cause: LLMError | None) -> LLMOutOfFunds:
        """Give up because nothing in the chain can be paid for, before a call or after."""
        claude = any(is_claude(model) for model in self._chain)
        resets_in = min(
            self._credit.resets_in() if is_claude(model) else self._funds.resets_in(model)
            for model in self._chain
        )
        log.warning(
            "chain_out_of_funds", chain=self._chain, credit=claude, asked_again_in=round(resets_in)
        )
        error = LLMOutOfFunds("nothing in the chain can be paid for", resets_in, credit=claude)
        error.__cause__ = cause
        return error

    def _unfunded(self, exc: LLMPaymentRequired, *, stage: str, models: list[str]) -> None:
        """Log a 402, skipping `models` for a while unless it clears by itself."""
        until = None
        if not exc.transient:
            until = max(self._funds.refuse(model) for model in models)
        log.warning(
            "payment_required",
            stage=stage,
            models=models,
            limit_source=exc.limit_source,
            retry_after=exc.retry_after,
            until=until.isoformat() if until else None,
            error=str(exc)[:200],
        )

    @staticmethod
    def _split(batch: list[str]) -> list[list[str]]:
        """A batch refused for payment, as one attempt per model.

        The refusal does not say which model it was for, and a free entry
        beside a paid one may well be answerable. Each is asked by itself, so
        only its own refusal skips it; one is fast and bills nothing.
        """
        log.info("unfunded_batch_split", batch=batch)
        return [[model] for model in batch]

    def _claude_declined(self, exc: LLMError, *, stage: str, model: str) -> None:
        """Log a refusal or spent credit, standing the credit wall for the latter."""
        if isinstance(exc, LLMCreditExhausted):
            until = self._credit.raise_until(exc.until)
            log.warning(
                "credit_exhausted",
                stage=stage,
                model=model,
                until=until.isoformat(),
                named_by_api=exc.until is not None,
                error=str(exc)[:200],
            )
        elif isinstance(exc, LLMRefused):
            log.warning("claude_refused", stage=stage, model=model, category=exc.category)

    def _offered(
        self,
        models: list[str],
        tools: list[dict[str, Any]] | None,
        *,
        structured: bool = False,
    ) -> list[str] | None:
        """What an attempt was offered, for the log, including what the Claude client adds.

        Link reading and code execution ride a Claude request that offers
        tools when they are switched on, added by the client rather than the
        chain, so the chain's own list would never show them. The client says
        which, `structured` meaning the attempt asked for structured output:
        until 2026-10-27 this copied the client's switches, missed code
        execution once, and never knew neither rides beside a JSON answer.
        """
        names = self._tool_names(tools)
        claude = self._claude
        if names is not None and is_claude(models[0]) and claude is not None:
            names.extend(claude.server_tools(structured=structured, functions=list(names)))
        return names

    @staticmethod
    def _tool_names(tools: list[dict[str, Any]] | None) -> list[str] | None:
        """The names of the functions offered, for the log, or None for none."""
        if not tools:
            return None
        return [str((tool.get("function") or {}).get("name")) for tool in tools]

    def _tools_dropped(self, stage: str, models: list[str], exc: LLMError) -> bool:
        """Log that the tools are off for the rest of this call, and return that state.

        Not classified on the error text. An attempt that offered them failed
        for a reason other than congestion or an empty answer, and they are
        the one thing in the request an ordinary turn does not send, so they
        go first. The failure arrives before any text, which is exactly the
        window in which retrying is still safe. Named tools_dropped since
        2026-10-06, when pictures joined search; web_search_dropped before.
        """
        log.warning(
            "tools_dropped",
            stage=stage,
            requested=models,
            offered=self._offered(models, self._tools_for(models, active=True)),
            error=str(exc)[:200],
            tried=exc.tried,
        )
        return False

    def _textual_call(
        self,
        text: str,
        calls: Sequence[ToolCall],
        *,
        model: str | None,
        provider: str | None,
        finish_reason: str | None,
        usage_reported: bool,
    ) -> ToolCall | None:
        """The search a reply wrote out as text instead of calling, or None.

        Only for a function this view offers, when the model made no real
        call and the whole reply is the call (search.textual_call). Seven such
        web_search replies reached the group as the answer before 2026-11-24.
        """
        if calls:
            return None
        call = textual_call(text)
        if call is None or call.name not in self._offered_names():
            return None
        # A search's query or a reminder's request, whichever the function takes.
        query = str(next(iter(json.loads(call.arguments).values())))
        # A length, never the text: a query is made of what people said.
        log.info(
            "textual_tool_call",
            model=model,
            provider=provider,
            function=call.name,
            query_chars=len(query),
            # The open question from 2026-11-23: how such a reply ends, and
            # whether it reports usage (the four read had none).
            finish_reason=finish_reason,
            usage_reported=usage_reported,
        )
        return call

    def _offered_names(self) -> set[str]:
        """The functions this view offers, by name."""
        offered = set()
        if self._search is not None:
            offered.add(SEARCH_TOOL_NAME)
        if self._images is not None:
            offered.add(IMAGE_TOOL_NAME)
        if self._history is not None:
            offered.add(HISTORY_TOOL_NAME)
        if self._changelog is not None:
            offered.add(CHANGELOG_TOOL_NAME)
        if self._reminders is not None:
            offered.add(REMINDER_TOOL_NAME)
        if self._marks and any(is_claude(model) for model in self._chain):
            offered.add(MARK_TOOL_NAME)
        return offered - self._used

    def _wanted_kind(self, calls: Sequence[ToolCall]) -> str | None:
        """Which function this turn acts on, None for none (see _wanted_calls)."""
        offered = self._offered_names()
        names = [call.name for call in calls if call.name in offered]
        if REMINDER_TOOL_NAME in names:
            return REMINDER_TOOL_NAME
        return names[0] if names else None

    def _wanted_calls(self, calls: Sequence[ToolCall]) -> list[ToolCall]:
        """The calls this turn acts on: one function, whichever the model called first.

        Every call to it if that is search, which `search_queries` then caps,
        or a reminder, whose note says how many were not set, and only the
        first if it is a picture. A call to the other function is dropped, and
        logged so a turn that asked to search and draw at once does not read
        as a search alone. A reminder wins wherever it comes (Phase 33):
        dropped, the answer would be told nothing about it and could say it
        was set.
        """
        offered = self._offered_names()
        wanted = [call for call in calls if call.name in offered]
        kind = self._wanted_kind(calls)
        if kind is None:
            return []
        kept = (
            [call for call in wanted if call.name == kind]
            if kind in (SEARCH_TOOL_NAME, REMINDER_TOOL_NAME)
            else [next(call for call in wanted if call.name == kind)]
        )
        if len(kept) < len(wanted):
            log.info("tool_calls_dropped", kept=kind, dropped=len(wanted) - len(kept))
        return kept

    async def _act_on(
        self,
        calls: Sequence[ToolCall],
        messages: list[Message],
        *,
        model: str | None,
        provider: str | None,
    ) -> _ToolOutcome | None:
        """Run the searches or draw the picture the model asked for, or None if it answered.

        Never raises: a failed search or picture is a note to the answer, not
        a failed turn. `model` is the one that asked, which runs its own
        searches, up to MAX_SEARCHES of them at once; a picture always comes
        from the configured image model. After a search the answer carries
        only the newest history (llm/search.py, point 6).
        """
        wanted = self._wanted_calls(calls)
        if not wanted:
            return None
        if wanted[0].name == SEARCH_TOOL_NAME and self._search is not None:
            queries = self._requested_searches(wanted, messages, provider=provider)
            if not queries:
                return None
            # Together, not one after another: a search takes 3 to 12 seconds.
            searched = await asyncio.gather(
                *(self._run_search(model or self.primary, query) for query in queries)
            )
            found = [(query, pages) for query, (pages, _) in zip(queries, searched, strict=True)]
            block = searched_block(found, self._search.turn_pages)
            # Leaner only when there are pages to answer from. With none the
            # model answers from what it knows, which is the whole conversation.
            answer = self._lean(messages) if any(pages for _, pages in found) else messages
            return _ToolOutcome(
                messages=with_results(answer, block),
                spent=combined_usage(*(spent for _, spent in searched)),
                citations=tuple(
                    interleaved([pages for _, pages in found], self._search.turn_pages)
                ),
                kept=self._kept(messages, block, model, lean=any(pages for _, pages in found)),
            )
        if wanted[0].name == HISTORY_TOOL_NAME and self._history is not None:
            return await self._search_history(wanted, messages, model=model, provider=provider)
        if wanted[0].name == REMINDER_TOOL_NAME and self._reminders is not None:
            return await self._set_reminder(wanted, messages, model=model, provider=provider)
        if wanted[0].name == CHANGELOG_TOOL_NAME and self._changelog is not None:
            return self._read_changelog(wanted, messages, model=model, provider=provider)
        if wanted[0].name == MARK_TOOL_NAME:
            return await self._mark_photo(wanted, messages, model=model)
        request = image_request(wanted)
        if request is None:
            return None
        image, block = await self._run_image(request, messages, provider=provider)
        # Lean whether or not a picture was made: the answer is a line about
        # the picture, or about why there is none, never one that needs the
        # whole conversation again.
        return _ToolOutcome(
            messages=with_results(self._lean(messages), block),
            image=image,
            kept=self._kept(messages, block, model),
        )

    @staticmethod
    def _keeps(kept: _Kept | None, models: list[str]) -> bool:
        """Whether an attempt over `models` is sent `kept`: only its own entry, alone."""
        return kept is not None and models == [kept.model]

    def _withdrawn(
        self, kept: _Kept | None, models: list[str], tools: list[dict[str, Any]] | None
    ) -> bool | frozenset[str]:
        """What an attempt takes back of the tool list it is sent for the cache.

        Nothing (False) unless it is `kept`'s own. Every tool (True) for an
        answer, offered none; only those already used while the rest are.
        """
        if not self._keeps(kept, models):
            return False
        return True if tools is None else self._used

    def _without_kept(self, kept: _Kept | None, models: list[str], exc: LLMError) -> _Kept | None:
        """What is left of `kept` after an attempt over `models` failed: None if it was sent."""
        if not self._keeps(kept, models):
            return kept
        log.warning("withdrawn_tools_failed", model=models[0], error=str(exc)[:200])
        return None

    def _kept(
        self, messages: list[Message], block: str, model: str | None, *, lean: bool = True
    ) -> _Kept | None:
        """The answer for the entry that called the function, or None if it has no cache to read.

        `model` is the one that served the call. A turn one of Claude's own
        fallbacks answered names a model that leads no attempt, and goes out
        as before. The recalled exchanges and kept group messages sit past
        the cached part, so a lean answer still leaves them out.
        """
        if model is None or not withdraws_tools(model):
            return None
        turn = without_parts(messages, self._background) if lean else messages
        return _Kept(model=model, messages=with_results(turn, block))

    def _lean(self, messages: list[Message]) -> list[Message]:
        """The turn again for the answer after a tool, without what the asking request carried.

        For every entry but the Claude one that asked, which reads the whole
        window from its cache (_Kept). The asking request sent that window,
        and the answer resends it uncached: searched turns logged no cache
        hits across the two. So only the newest `answer_history_tokens` of history go again,
        starting on a user row, and the current turn loses the recalled
        exchanges and kept group messages (with_background). The system
        prompt, the date, remembered facts, the question and any image stay.
        """
        return without_parts(
            recent_history(messages, self._answer_history_tokens), self._background
        )

    async def _search_history(
        self,
        calls: Sequence[ToolCall],
        messages: list[Message],
        *,
        model: str | None,
        provider: str | None,
    ) -> _ToolOutcome:
        """Search the chat's older messages as asked, and say what was found. Never raises.

        Not lean, unlike the answer after a web search: the search covers only
        what lies before the window, so cutting the window too would leave the
        rows in between in neither, and the model asked because it lacked
        context. A malformed request is answered as one that found nothing.

        Nor the turn's one function, since 2026-12-16 (`looked_up`): asked to
        draw "this", the model looked up what "this" was, was then offered
        nothing, and told the chat it could not draw.
        """
        request = history_request(calls)
        found: str | None = None
        if request is not None and self._history is not None:
            # Lengths and flags, never the words: they are what people said.
            log.info(
                "history_search_requested",
                query_chars=len(request.query),
                period=request.since is not None or request.until is not None,
                provider=provider,
            )
            try:
                found = await self._history(request)
            except Exception:
                log.exception("history_search_failed")
        older: str | None = None
        # What it found, or how far back it looked when it found nothing.
        # Only a Claude entry's call: no other API is sent what the chat keeps
        # for good (Phase 51, the owner's choice).
        if request is not None and self._archive is not None and model and is_claude(model):
            try:
                older = await self._archive(request)
            except Exception:
                log.exception("archive_search_failed")
        if older:
            found = found or NOTHING_NEWER
        block = (
            found_block(request, found)
            if request is not None and found
            else nothing_block(request or HistoryRequest(query=""))
        )
        if older:
            block = f"{block}\n{older}"
        log.info(
            "history_searched", found=bool(found), chars=len(found or ""), older=len(older or "")
        )
        return _ToolOutcome(
            messages=with_results(messages, block),
            kept=self._kept(messages, block, model, lean=False),
            looked_up=HISTORY_TOOL_NAME,
            claude_only=(older,) if older else (),
        )

    async def _set_reminder(
        self,
        calls: Sequence[ToolCall],
        messages: list[Message],
        *,
        model: str | None,
        provider: str | None,
    ) -> _ToolOutcome:
        """Set the reminder asked for, and tell the answer it was set or why not. Never raises.

        The handler's setter reads the request (a completion of its own,
        recorded under its own kind like a picture's, never folded into the
        reply's), stores it and posts the confirmation. Lean, like the answer
        after a picture: it is a line about the reminder.

        One reminder per message: the first call is set, and the note says
        how many more were asked for and not set, so the answer cannot claim
        them.
        """
        request = reminder_request(calls)
        skipped = sum(1 for call in calls if call.name == REMINDER_TOOL_NAME) - 1
        # A length, never the words: they are what people said.
        log.info(
            "reminder_tool_requested",
            request_chars=len(request or ""),
            skipped=skipped,
            provider=provider,
        )
        outcome = ReminderOutcome(reason="unreadable")
        if request is not None and self._reminders is not None:
            try:
                outcome = await self._reminders(request)
            except Exception:
                log.exception("reminder_tool_failed")
                outcome = ReminderOutcome(reason="unavailable")
        log.info("reminder_tool_done", set=outcome.when is not None, reason=outcome.reason)
        block = outcome_block(outcome, skipped=skipped)
        return _ToolOutcome(
            messages=with_results(self._lean(messages), block),
            kept=self._kept(messages, block, model),
        )

    def _read_changelog(
        self,
        calls: Sequence[ToolCall],
        messages: list[Message],
        *,
        model: str | None,
        provider: str | None,
    ) -> _ToolOutcome:
        """Hand the answer what changed in the bot (Phase 36). Never raises.

        Lean, like the answer after a picture or a reminder: it is about the
        bot, not the conversation, and the asking request already sent that.
        """
        topic = changelog_topic(calls) or ""
        text: str | None = None
        if self._changelog is not None:
            try:
                text = self._changelog(topic)
            except Exception:
                log.exception("changelog_read_failed")
        # A length, never the words: a topic is made of what people said.
        log.info(
            "changelog_read",
            topic_chars=len(topic),
            chars=len(text or ""),
            provider=provider,
        )
        block = read_block(text) if text else unread_block()
        return _ToolOutcome(
            messages=with_results(self._lean(messages), block),
            kept=self._kept(messages, block, model),
        )

    def _requested_searches(
        self, calls: Sequence[ToolCall], messages: list[Message], *, provider: str | None
    ) -> list[str]:
        """What the model asked to search for, or nothing if it answered instead.

        `provider` is where the asking request ran, logged beside the answering
        request's on the replied line: the answer resends the same history
        seconds later, and whether it reuses the cache depends on landing on
        the same provider.
        """
        if self._search is None:
            return []
        # The turn stands in for a call with no query, and the search runs on
        # OpenRouter whoever asked, so never with the Claude-only text in it:
        # `messages` here is the turn before _shown_to took it out.
        turn = without_last_copies(messages, self._claude_only) if self._claude_only else messages
        queries = search_queries(calls, fallback=last_user_text(turn))
        if queries:
            # Lengths, never the text: a query is made of what people said.
            log.info(
                "search_requested",
                query_chars=[len(query) for query in queries],
                calls=len(calls),
                searches=len(queries),
                provider=provider,
            )
        return queries

    async def _run_search(self, model: str, query: str) -> tuple[list[Citation], TokenUsage | None]:
        """One search through `model`: its pages and its cost, or nothing. Never raises.

        A failed search is not a failed turn. The model is asked again without
        pages and told the search did not work, which it is asked to say. The
        model that asked runs its own search, so no second model has to be
        configured, and a free model's search costs only the engine's fee.
        """
        if self._search is None:
            return [], None
        if is_claude(model):
            # Claude searches inside its own request and never asks the bot
            # to. Should it ever, the search is OpenRouter's, run through the
            # first OpenRouter entry, which is how a failover turn searches.
            searcher = next(
                (m for m in self._chain if not is_claude(m) and not self._walled(m)), None
            )
            if searcher is None:
                return [], None
            model = searcher
        began = time.monotonic()
        try:
            citations, usage = await self._client.search(
                model,
                query,
                search=self._search,
                max_tokens=clamp(0),
                provider_order=self._provider_order([model]),
            )
        except LLMError as exc:
            log.warning(
                "web_search_failed",
                model=model,
                engine=self._search.engine,
                error=str(exc)[:200],
                tried=exc.tried,
                elapsed_ms=self._elapsed_ms(began),
            )
            return [], None
        log.info(
            "web_search",
            model=model,
            engine=self._search.engine,
            results=len(citations),
            query_chars=len(query),
            cost_usd=None if usage is None else usage.cost,
            elapsed_ms=self._elapsed_ms(began),
        )
        if usage is not None and citations:
            usage = replace(usage, web_searches=1)
        return citations, usage

    async def _run_image(
        self, request: ImageRequest, messages: list[Message], *, provider: str | None
    ) -> tuple[GeneratedImage | None, str]:
        """Draw the picture asked for: it, or None, and the note for the answer. Never raises.

        No fallback image model, by the owner's choice: a picture that fails is
        answered in words, unless it is money that stops it and Claude can draw
        it instead (_drawn_by_code). The photo in the current turn, if any, goes along
        as the picture to edit.
        """
        reference = reference_from(messages)
        withheld = self._withheld
        if (
            withheld is None
            and self._images is not None
            and (not self._images.model or self._walled(self._images.model))
        ):
            withheld = "funds"
        # Lengths and flags, never the prompt: it is made of what people said.
        log.info(
            "image_requested",
            prompt_chars=len(request.prompt),
            aspect_ratio=request.aspect_ratio,
            edit=reference is not None,
            withheld=withheld,
            provider=provider,
        )
        if self._images is None:
            return None, image_failed_block()
        if withheld is not None:
            return None, self._drawn_by_code(request, withheld, edit=reference is not None)
        if not request.prompt:
            log.warning("image_failed", model=self._images.model, error="no usable prompt")
            return None, image_failed_block()
        began = time.monotonic()
        try:
            image = await self._client.generate_image(self._images, request, reference=reference)
        except LLMError as exc:
            log.warning(
                "image_failed",
                model=self._images.model,
                edit=reference is not None,
                error=str(exc)[:200],
                tried=exc.tried,
                elapsed_ms=self._elapsed_ms(began),
            )
            if isinstance(exc, LLMPaymentRequired):
                self._unfunded(exc, stage="image", models=[self._images.model])
                return None, self._drawn_by_code(request, "funds", edit=reference is not None)
            return None, image_failed_block()
        log.info(
            "image_generated",
            model=image.model,
            edit=image.edited,
            media_type=image.media_type,
            size_bytes=len(image.data),
            completion_tokens=image.completion_tokens,
            cost_usd=image.cost,
            elapsed_ms=self._elapsed_ms(began),
        )
        return image, made_block()

    async def _mark_photo(
        self, calls: Sequence[ToolCall], messages: list[Message], *, model: str | None
    ) -> _ToolOutcome:
        """Draw what the model pointed at on the photo it was shown (Phase 49). Never raises.

        The call carries the reply, so a marked photo ends the turn. Anything
        else is asked about again, as a picture that failed is.
        """
        request = markup.mark_request(calls)
        photos = markup.photos_in(messages)
        url = photos.get(request.photo) if request is not None else None
        if url is None and len(photos) == 1:
            url = next(iter(photos.values()))
        image: GeneratedImage | None = None
        block = markup.failed_block()
        if request is not None and url is not None and request.marks:
            try:
                data = await asyncio.to_thread(
                    mark_up,
                    markup.photo_bytes(url),
                    request.marks,
                    partial(markup.seen_size, model=model or self.primary),
                )
            except (MarkError, ValueError) as exc:
                log.warning("photo_not_marked", error=str(exc)[:200])
            else:
                image = GeneratedImage(
                    data=data,
                    media_type="image/jpeg",
                    model=model or self.primary,
                    prompt=defuse(markup.described(request)),
                    edited=True,
                    marked=True,
                )
                block = markup.sent_block()
        # Counts, never what was marked: it is made of what people said.
        log.info(
            "photo_marked",
            drawn=image is not None,
            marks=len(request.marks) if request is not None else 0,
            photos=len(photos),
        )
        return _ToolOutcome(
            messages=with_results(self._lean(messages), block),
            image=image,
            kept=self._kept(messages, block, model),
            said=request.caption or None if request is not None and image is not None else None,
        )

    def _drawn_by_code(self, request: ImageRequest, withheld: Withheld, *, edit: bool) -> str:
        """Have Claude draw what the image model cannot be paid for; the note for the answer.

        Only where it is money that stops the image model: a chat past its
        daily pictures has had them. Never an edit, since a photo cannot be
        redrawn as shapes, and not while the Claude credit is spent.
        """
        if (
            self._drawer is None
            or withheld == "limit"
            or edit
            or not request.prompt
            or self._credit.stands()
        ):
            return withheld_block(withheld)
        started = self._drawer(request)
        log.info("drawing_requested", outcome=started, prompt_chars=len(request.prompt))
        return drawing.block(started)

    def _quota_exhausted(self, resets_in: float, cause: LLMError | None) -> LLMQuotaExhausted:
        """Give up on a wall, saying when it clears rather than 'try shortly'."""
        log.warning("chain_quota_exhausted", chain=self._chain, resets_in=round(resets_in))
        error = LLMQuotaExhausted(
            f"rate limit does not reset for {round(resets_in)}s", resets_in=resets_in
        )
        error.__cause__ = cause
        return error

    @staticmethod
    def _wall(exc: LLMError) -> float | None:
        """Seconds until reset, when a 429 is too far out to wait for."""
        if not isinstance(exc, LLMRateLimited) or exc.resets_in is None:
            return None
        return exc.resets_in if exc.resets_in > QUOTA_WALL_SECONDS else None

    @staticmethod
    def _primary_follows(
        stages: list[tuple[list[str], str]],
        index: int,
        primary_wall: float | None,
        fallback_wall: float | None,
    ) -> bool:
        """Will the next stage that actually runs be another primary attempt?

        Backoff exists to give the primary time to recover, so it is worth
        paying only when the primary is what comes next. A fallback batch is a
        different set of models and does not benefit, and once the fallback
        budget is spent its stages are substituted for primary attempts, which
        do.
        """
        if primary_wall is not None:
            return False
        for _, stage in stages[index + 1 :]:
            if stage == "primary":
                return True
            # A live fallback batch runs as itself; a walled one is
            # substituted for a primary attempt by the loop above.
            return fallback_wall is not None
        return False

    @staticmethod
    def _elapsed_ms(began: float) -> int:
        return round((time.monotonic() - began) * 1000)

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        """Prefer the server's hint. Jitter so concurrent chats do not sync up."""
        if retry_after is not None:
            base = retry_after
        else:
            # Clamped rather than indexed, so raising PRIMARY_ATTEMPTS cannot
            # turn a rate limit into an IndexError.
            base = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
        return base + random.uniform(0, JITTER_SECONDS)  # noqa: S311
