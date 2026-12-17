"""Web search: the model asks, the bot searches, the model answers from the results.

Measured 2026-09-15 (scripts/probe.py, PROJECT_PLAN.md 5.3). Every part of this
module follows from what that found rather than from the documentation:

1. OpenRouter's `openrouter:web_search` server tool worked only with native
   Google search on Gemini, where a reply cost $0.028 to $0.056 in search fees
   and the search timed out twice in five calls. Through it every other engine
   failed with "Server tool request failed", even after each was enabled in
   the account's settings.
2. The older `web` plugin works with Exa, Parallel and Perplexity on any model.
   Exa returned five pages with their text for $0.007 and gave the best answer
   of the three. But a plugin searches on every request it rides on, so on its
   own the model cannot decide when to.
3. So the model decides through an ordinary function, `web_search`, and the bot
   runs the search as a request of its own carrying the plugin.
4. The results cannot go back as a tool result. Handed a `tool` message, Gemini
   asked to search again every time: with and without its reasoning details,
   and even with tool_choice none. Appended to the current user turn instead,
   it answered at once, and so did GLM. That is what `with_results` does.
5. A question needing two lookups gets two calls in one response, not one call
   and a second round: probed 2026-11-24 on gemini-4-carbon, two `web_search`
   calls at indices 0 and 1. So a turn runs up to MAX_SEARCHES of them at once
   and answers from all their pages, still two chat requests in all. A loop
   offering the tool again would resend the whole prompt each round, and point
   4 is what happened the one time results and an open tool met.
6. The answer request resends the conversation the asking request carried, and
   searched turns logged no cached tokens across the two (2026-11-23 and 24),
   so the second copy is paid in full. So the answer carries only the newest
   `LLM_TOOL_ANSWER_HISTORY_TOKENS` of history (`ModelChain`, which does the
   same after a picture), and its current turn leaves out the
   recalled exchanges and kept group messages (`without_parts`), which the
   asking request carried and wrote its queries from. The system prompt, the
   date, remembered facts, the question and any image always stay. When no
   search found anything nothing is cut: with no pages to answer from, the
   model answers from what it knows, and needs the whole conversation. A
   Claude entry that asked keeps the whole history too, with its tools
   withdrawn, because it reads both from its cache (`chain._Kept`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from gptbot.chat.defuse import defuse
from gptbot.chat.tokens import estimate_message_tokens

SEARCH_TOOL_NAME = "web_search"

# Byte-stable, like the system prompt: it rides at the front of every request
# that offers search, so rewording it is a prompt-cache miss for every chat.
SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": (
            "Search the web for current information: news, prices, scores, schedules, "
            "releases, or anything that may have changed recently. Returns the most "
            "relevant pages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A short, specific web search query."}
            },
            "required": ["query"],
        },
    },
}

Engine = Literal["exa", "parallel", "perplexity"]

# Each page's text is clipped to this before it reaches the model. Exa's
# snippets measured 192 to 998 characters, so it rarely bites, and it bounds
# what a search can add to the prompt that answers.
MAX_SNIPPET_CHARS = 1200
MAX_QUERY_CHARS = 300

# Searches a turn may run, the same cap Claude's own search tool has. Beyond it
# a call is dropped and logged: each search is a request of its own, about a
# cent on the paid primary.
MAX_SEARCHES = 3
# Pages a whole turn may hand the answer, whatever the number of searches: at
# MAX_SNIPPET_CHARS each, three searches of five would add about 7,500 tokens.
# Never fewer than one search's worth, so a single search loses nothing.
MAX_TURN_PAGES = 8

# What the search request itself says. Its reply is thrown away and only the
# plugin's annotations are used. Measured, GLM ignored this and wrote a summary
# anyway, so it saves nothing; it is here to say what the request is for.
SEARCH_STEP_PROMPT = "Reply with only: OK"


@dataclass(frozen=True)
class WebSearch:
    """How the bot searches. One per process, built from settings."""

    engine: Engine = "exa"
    max_results: int = 5
    # Domains the engine never returns (LLM_WEB_SEARCH_BLOCKED_DOMAINS).
    blocked_domains: tuple[str, ...] = ()

    def tool(self) -> dict[str, Any]:
        return SEARCH_TOOL

    @property
    def turn_pages(self) -> int:
        """The most pages one turn hands the answer, across all its searches."""
        return max(MAX_TURN_PAGES, self.max_results)

    def plugin(self) -> dict[str, Any]:
        plugin: dict[str, Any] = {
            "id": "web",
            "engine": self.engine,
            "max_results": self.max_results,
        }
        if self.blocked_domains:
            # The plugin's name for it. Exa, Parallel and Perplexity all honour
            # it (OpenRouter's docs, read 2026-11-25).
            plugin["exclude_domains"] = list(self.blocked_domains)
        return plugin


@dataclass(frozen=True)
class Citation:
    """One page a search returned."""

    url: str
    title: str | None = None
    # The page text the engine returned, which is what the model answers from.
    # Never shown in a chat: the footer shows only a link.
    content: str | None = None


@dataclass(frozen=True)
class ToolCall:
    """A function call the model asked for, with its arguments as it sent them."""

    id: str | None
    name: str | None
    arguments: str = ""


def citations_from(annotations: object) -> list[Citation]:
    """The URL citations in an `annotations` list, skipping anything else.

    Read defensively. Whatever survives here is sent to a chat as a link, so an
    entry that is not a citation with a web URL is dropped rather than trusted.
    """
    if not isinstance(annotations, list):
        return []
    found: list[Citation] = []
    for item in annotations:
        if not isinstance(item, dict) or item.get("type") != "url_citation":
            continue
        detail = item.get("url_citation")
        if not isinstance(detail, dict):
            continue
        url = detail.get("url")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        title = detail.get("title")
        content = detail.get("content")
        clean_title = title.strip() if isinstance(title, str) else ""
        clean_content = content.strip() if isinstance(content, str) else ""
        found.append(Citation(url=url, title=clean_title or None, content=clean_content or None))
    return found


def tool_calls_from(raw: object) -> tuple[ToolCall, ...]:
    """Function calls from a buffered message's `tool_calls`, skipping malformed ones."""
    if not isinstance(raw, list):
        return ()
    calls: list[ToolCall] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
            continue
        function = item["function"]
        name, arguments, call_id = function.get("name"), function.get("arguments"), item.get("id")
        calls.append(
            ToolCall(
                id=call_id if isinstance(call_id, str) else None,
                name=name if isinstance(name, str) else None,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
            )
        )
    return tuple(calls)


def last_user_text(messages: Sequence[dict[str, Any]]) -> str:
    """The text of the newest user turn, image parts left out."""
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""
    return ""


def search_queries(calls: Sequence[ToolCall], fallback: str) -> list[str]:
    """What to search for, in the order asked, or nothing if the model did not ask.

    One query per web_search call, folded, clipped, and each asked once, up to
    MAX_SEARCHES (point 5 above). A call whose arguments do not parse, or carry
    no query, is skipped. Only when no call yields a query does the newest user
    turn stand in, once: the model asked to search, and searching on what the
    user said beats not.
    """
    asked = [call for call in calls if call.name == SEARCH_TOOL_NAME]
    if not asked:
        return []
    queries: list[str] = []
    for call in asked:
        query = _folded(_query_of(call))
        if query and query.casefold() not in (seen.casefold() for seen in queries):
            queries.append(query)
    if not queries:
        query = _folded(fallback)
        return [query] if query else []
    return queries[:MAX_SEARCHES]


def _query_of(call: ToolCall) -> str:
    try:
        parsed = json.loads(call.arguments) if call.arguments else None
    except ValueError:
        return ""
    query = parsed.get("query") if isinstance(parsed, dict) else None
    return query if isinstance(query, str) else ""


def _folded(text: str) -> str:
    return " ".join(text.split())[:MAX_QUERY_CHARS]


def interleaved(found: Sequence[Sequence[Citation]], limit: int) -> list[Citation]:
    """Every search's pages, best first from each in turn, each URL once, at most `limit`.

    Taken in turn rather than one search after another, so a second search's
    best page is not crowded out by the first's fifth, in the answer or in the
    footer, which shows the first few.
    """
    pages: list[Citation] = []
    seen: set[str] = set()
    for rank in range(max((len(group) for group in found), default=0)):
        for group in found:
            if rank < len(group) and group[rank].url not in seen:
                seen.add(group[rank].url)
                pages.append(group[rank])
    return pages[:limit]


def _quoted(queries: Sequence[str]) -> str:
    """The queries quoted for a note: "a", or "a" and "b", or "a", "b" and "c"."""
    quoted = [f'"{query}"' for query in queries]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def results_block(queries: Sequence[str], citations: Sequence[Citation]) -> str:
    """The pages every search found, worded to be appended to the current user turn.

    A page's title and text are a stranger's, on the same turn as the bot's own
    notes, so they are defused like a member's words (chat/defuse.py). Until
    2026-12-17 they were not.
    """
    parts = [
        f"[Web search results for {_quoted(queries)}. The search is already done: answer "
        "from these and from what you know, and do not ask to search again. Sources are "
        "listed under your reply automatically.]"
    ]
    for number, citation in enumerate(citations, start=1):
        snippet = defuse((citation.content or "")[:MAX_SNIPPET_CHARS])
        title = defuse(" ".join((citation.title or citation.url).split()))
        parts.append(f"[{number}] {title}\n{citation.url}\n{snippet}".strip())
    return "\n\n".join(parts)


def failed_block(queries: Sequence[str]) -> str:
    """What the model is told about searches that produced nothing."""
    if len(queries) == 1:
        return (
            f"[A web search for {_quoted(queries)} was attempted and returned nothing usable. "
            "Answer from what you already know, and say plainly that you could not check "
            "current sources.]"
        )
    return (
        f"[Web searches for {_quoted(queries)} were attempted and returned nothing usable. "
        "Answer from what you already know, and say plainly that you could not check "
        "current sources for that.]"
    )


def searched_block(found: Sequence[tuple[str, Sequence[Citation]]], limit: int) -> str:
    """The note on the answer's turn: the pages found, and any search that found none."""
    hits = [query for query, pages in found if pages]
    misses = [query for query, pages in found if not pages]
    if not hits:
        return failed_block(misses)
    block = results_block(hits, interleaved([pages for _, pages in found], limit))
    return f"{block}\n\n{failed_block(misses)}" if misses else block


def recent_history(messages: Sequence[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """`messages` with the history between the system prompt and the current turn cut.

    Keeps the newest history rows whose estimated tokens fit `budget`, starting
    on a user row so the model never sees a reply to something missing. The
    system prompt and the current turn, the last message, are always kept.
    """
    if len(messages) < 2:
        return list(messages)
    head = [messages[0]] if messages[0].get("role") == "system" else []
    history = list(messages[len(head) : -1])
    kept: list[dict[str, Any]] = []
    spent = 0
    for message in reversed(history):
        content = message.get("content")
        cost = estimate_message_tokens(content if isinstance(content, str) else json.dumps(content))
        if spent + cost > budget:
            break
        spent += cost
        kept.append(message)
    kept.reverse()
    while kept and kept[0].get("role") != "user":
        kept.pop(0)
    return [*head, *kept, messages[-1]]


def with_results(messages: Sequence[dict[str, Any]], block: str) -> list[dict[str, Any]]:
    """A copy of `messages` whose newest user turn ends with `block`.

    The current turn rather than a tool result, because handed a tool result
    Gemini asked to search again every time (point 4 above). A copy, so the
    turn the handler stores is the one the user actually wrote.
    """
    copied = [dict(message) for message in messages]
    for message in reversed(copied):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [*content, {"type": "text", "text": block}]
        else:
            message["content"] = f"{content or ''}\n\n{block}"
        break
    return copied


def without_parts(messages: Sequence[dict[str, Any]], parts: Sequence[str]) -> list[dict[str, Any]]:
    """A copy of `messages` with each of `parts` taken out of the newest user turn.

    `parts` are text the bot itself put there (session.compose joins the
    turn's pieces with newlines), so each is removed by exact match, once,
    with the newline that followed it. Text and image turns alike; the input
    is untouched, like with_results.
    """
    copied = [dict(message) for message in messages]
    wanted = [part for part in parts if part]
    if not wanted:
        return copied

    def strip(text: str) -> str:
        for part in wanted:
            if f"{part}\n" in text:
                text = text.replace(f"{part}\n", "", 1)
            else:
                text = text.replace(part, "", 1)
        return text

    for message in reversed(copied):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = strip(content)
        elif isinstance(content, list):
            message["content"] = [
                {**item, "text": strip(str(item.get("text", "")))}
                if isinstance(item, dict) and item.get("type") == "text"
                else item
                for item in content
            ]
        break
    return copied


# A search the model wrote out as text instead of calling. Seen 2026-11-24
# in four live replies: Gemini 4 Argon and Carbon, with web_search offered,
# streamed (the queries here are invented)
#     call:web_search{query:Harbor Ferry November 2026 timetable change}
#     {[web_search: "folding camp chair reviews quality reddit"]}
# as content, with no tool call and no usage frame. Only the whole reply on
# one line counts: a sentence that mentions web_search is an answer.
# set_reminder (llm/reminder.py, Phase 33) is caught the same way, its one
# argument being "request" rather than "query", and read_changelog
# (llm/changelog.py, Phase 36), whose "topic" may be empty.
TEXTUAL_SEARCH = re.compile(
    r"""^[\s{\[(]*(?:call\s*:\s*)?"""
    r"""(?P<name>web_search|search_history|set_reminder|read_changelog)"""
    r"""\s*[:({\[]+\s*(?:["']?(?:query|request|topic)["']?\s*[:=]\s*)?(?P<query>[^\n]*?)"""
    r"""[\s})\]]*$"""
)
# What such a reply can open with, once leading brackets and spaces are set
# aside. While the text so far could still become one, a stream holds it back.
# search_history (llm/history.py, Phase 22) and set_reminder (llm/reminder.py,
# Phase 33) by name: those modules import this one.
_TEXTUAL_HEADS = (
    "call:web_search",
    "web_search",
    "call:search_history",
    "search_history",
    "call:set_reminder",
    "set_reminder",
    "call:read_changelog",
    "read_changelog",
)
# The written-out functions whose argument is not a query, by what it is.
_ARGUMENTS = {"set_reminder": "request", "read_changelog": "topic"}
# The one written-out function that means something with no argument at all.
_ARGUMENTLESS = ("read_changelog",)
# A held reply longer than this is not a call: a query is at most
# MAX_QUERY_CHARS, so it is let through rather than held to the end.
MAX_TEXTUAL_SEARCH_CHARS = MAX_QUERY_CHARS + 60


def might_be_textual_search(text: str) -> bool:
    """Whether a reply's opening could still turn out to be a search written as text."""
    if len(text) > MAX_TEXTUAL_SEARCH_CHARS:
        return False
    core = text.lstrip(" \t\r\n{[(").replace(" ", "").lower()
    for head in _TEXTUAL_HEADS:
        if head.startswith(core):
            return True
        if core.startswith(head):
            # "web_search is a tool" is a sentence: a call opens a bracket or a colon.
            rest = core[len(head) :]
            return not rest or rest[0] in ":({["
    return False


def textual_search(text: str) -> str | None:
    """The query of a reply that is only a search written as text, or None.

    Quotes around the whole query are dropped; quotes inside it are the
    model's search syntax and stay. Either search, the web's or the chat's.
    A written-out read_changelog may carry no topic and reads "", so test the
    result against None, never for truth.
    """
    call = textual_call(text)
    if call is None:
        return None
    return str(next(iter(json.loads(call.arguments).values())))


def textual_call(text: str) -> ToolCall | None:
    """The function call a reply that is only a search written as text meant, or None."""
    match = TEXTUAL_SEARCH.match(text.strip())
    if match is None:
        return None
    query = match.group("query").strip()
    if (
        len(query) >= 2
        and query[0] == query[-1]
        and query[0] in "\"'"
        and query.count(query[0]) == 2
    ):
        query = query[1:-1].strip()
    query = " ".join(query.split())[:MAX_QUERY_CHARS]
    name = match.group("name")
    if not query and name not in _ARGUMENTLESS:
        return None
    argument = _ARGUMENTS.get(name, "query")
    return ToolCall(id=None, name=name, arguments=json.dumps({argument: query}))


def supports_tools(entry: dict[str, Any]) -> bool:
    """Whether a catalogue entry says the model can call functions."""
    parameters = entry.get("supported_parameters")
    return isinstance(parameters, list) and "tools" in parameters
