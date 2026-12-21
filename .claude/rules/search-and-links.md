---
paths:
  - "src/gptbot/llm/{search,pdf_links}.py"
  - "src/gptbot/core/beside.py"
  - "tests/unit/test_{search,search_chain,search_handler,search_toggle,link_turns,pdf_links,beside}.py"
---

# Web search, reading links, and sources

The detail behind finding 5 in `CLAUDE.md` (PROJECT_PLAN.md 5.3, 5.5, 5.18).

## Search on OpenRouter

- The model is offered an ordinary `web_search` function. When it calls it, the
  bot runs the search as a request of its own carrying the `web` plugin, reads
  the pages from `annotations`, and asks again with the results appended to the
  current user turn and no tool offered. The server tool
  (`openrouter:web_search`) worked only with native Google search, at $0.028 to
  $0.056 a reply; the plugin searches on every request it rides on, at $0.005 to
  $0.007.
- **Never hand the results back as a `tool` message:** Gemini asked to search
  again every time, even with `tool_choice: none`.
- Up to `MAX_SEARCHES` (3, Claude's cap too) calls in one response run at once,
  sharing `MAX_TURN_PAGES` pages taken from each in turn. Never a loop offering
  the tool again, which resends the whole prompt each round.
- The answer is lean: the newest `LLM_TOOL_ANSWER_HISTORY_TOKENS` of history,
  starting on a user row, without the recalled exchanges and kept group messages
  (`Composed.background`, `ModelChain.with_background`). The Claude entry that
  called is the exception: see `prompt-cache.md`.
- The plugin's fee lands in `usage.cost`, and the chain adds every request's
  usage together, so the budget counts the whole turn.

## Offered, never forced

- Offered only on an attempt whose every model can call tools per the catalogue
  (`Catalogue.tool_models`, refreshed hourly by a job, never on a turn).
- Composed last, after pin, budget and vision. Not at all past the budget, since
  a search is spend even when a free model asks, or in a chat that turned it off
  with `/search`, which narrows `LLM_WEB_SEARCH` and never widens it.
- The search runs through the model that asked; the answer goes through normal
  chain policy. A failed search is still answered, the model told to say it could
  not check. An attempt whose tool is rejected before any text drops it for the
  rest of that call.
- Neither the sources footer nor the page text is stored. Today's date opens the
  current turn only, never the system prompt.

## Search on Claude

- Anthropic's server tool (`web_search_20260318`, `max_uses: 3`), translated from
  the same function by `llm/claude.py`: one request, sources from its result
  blocks, about $0.05 a search live. At a cap of 1, one errored search left the
  model telling the chat it had hit its limit.
- `LLM_WEB_SEARCH_CITY` and its siblings ride it as `user_location`: deployment
  config, never a literal. A country that is not two letters stops startup, since
  the API's 400 would drop search from every Claude turn
  (`probe.py::check_search_location`).
- The note after a picture or a look-up stays appended to the turn on Claude too:
  a real `tool_result` works there but would not survive failing over.

## Reading a link

- **On OpenRouter it is unavailable.** `openrouter:web_fetch` is refused for
  every shape while `openrouter:web_search` works in the same envelope, so the
  bot reads a link's text and nothing behind it.
  `probe.py::check_web_fetch` would notice that change and carries the search
  control. The bot never fetches a page itself: its own IP would request every
  link posted in a group (`IDEAS.md`).
- **On Claude** it is `web_fetch_20260318`, behind `LLM_WEB_FETCH`, off by
  default and the owner's switch, since a posted link, token in its query string
  and all, reaches a third party.
- Three links a turn, 10,000 tokens of each. A failed fetch counts toward the
  cap, so at one a dead link left the good one beside it unread.
- Citations are on. A fetched page is cited by document index and no URL, so
  `_citations` credits the URL the server fetched, by that index, and nothing else
  (`probe.py::check_fetch_citations`). The footer rarely gets one. The fetch tool
  never rides beside structured output, which refuses citations.

### A linked PDF is measured before it can be opened (`llm/pdf_links.py`)

- `max_content_tokens` caps text only: a PDF is read whole and nothing limits it.
  `ClaudeClient._measure_pdf` has the cheapest listed model that runs code fetch
  it from code, and the pages are counted here ($0.001, 4 to 5 seconds, once a
  link, added to the turn's cost).
- Over `MAX_LINKED_PDF_PAGES` (100) the link is replaced in everything sent,
  history and kept messages included, by words saying so, since the fetch tool
  opens only a URL it can see. Stored text keeps the link. The words must say the
  link arrived and apply only if asked.
- A link that fails `MEASURE_TRIES` times is left alone. Not caught: a PDF whose
  address does not say so, and one a search turned up. So Anthropic fetches every
  PDF-looking link in a Claude turn's window.

## A turn carrying a link is led by Claude

- When `LLM_WEB_FETCH` is on and a url or text_link entity on the message, or on
  the one it replies to, points at an http(s) link outside the blocked domains.
  Never when the replied message is the bot's own, whose footers are links.
- Applied by `_link_lead` in `_answer`, once the turn's functions are known.
  Skipped when the chat has a pin, the message named a model, the credit wall
  stands, the chain has no Claude entry, or no function offered carries the
  server tools (`ModelChain.carries_server_tools`: search, pictures and history
  search do; `set_reminder` and `read_changelog` do not).
- A link the text does not show is written on the turn as `[Links in this message
  and the one it replies to: ...]`, defused, only when Claude reads the turn
  (`chat.claude_reads`). It is never stored, and no OpenRouter model ever sees
  it, the failover included (`ModelChain.for_claude_only`, applied in
  `_shown_to`). Counted in the history budget either way.
- Logged `link_turn` with the count, `led` and the reason, never the link. Count
  by `led=True`.

## A source beside its claim (PROJECT_PLAN.md 5.37, `SOURCES_BESIDE`)

- Off by default, `core/beside.py`, streamed Claude replies only.
  `ContentDelta.sources` names the pages a fragment was drawn from and
  `SourceLinks` writes the link.
- The links are in what is shown, a rich upgrade and a fold included, and cut out
  by position (`without_links`) before the answer is returned, so they are never
  stored, or the model would learn to write them. Anything that rewrites `answer`
  mid-stream must trim `links` with it, as the takeover does.
- It leans on citations arriving before the passage's words. If that changes, the
  sources go back to the footer and `links_beside` in `stream_rendered` reads 0.
