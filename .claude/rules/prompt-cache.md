---
paths:
  - "src/gptbot/chat/{session,tokens}.py"
  - "src/gptbot/llm/warming.py"
  - "src/gptbot/handlers/cache_warm.py"
  - "tests/unit/test_{cache_warm,conversation,tokens,history}.py"
---

# The prompt cache and the history window

A shifting prefix throws the cache away. On Claude a written token costs 40 times
a read one on Opus 5.5 and 80 on Fable 5.2. So the system prompt is byte-stable,
and the date, attribution, chatter and recall ride the current turn.

## OpenRouter

- A cache lives with one provider. Every reply names the chat's `session_id`
  (`client.session_id`, a keyed hash, never the chat ID), which keeps the chat on
  one provider. **It does nothing while a request carries a `provider.order`**,
  which `LLM_PREFER_FLEX` sends to every model with a flex tier. It still applies
  to a model with none, to a request carrying a file, and with flex off. Judge by
  the live hit rate (`probe.py::check_session_stickiness`).

## Claude

- Two breakpoints, the end of the system prompt and the end of stored history,
  both at `LLM_CLAUDE_CACHE_TTL`, an hour by default. An hour's write costs 2x
  input rather than 1.25x and pays for itself when requests come 5 to 60 minutes
  apart. Chimes never read it (0 of 63), hence `CHIME_HISTORY_TOKENS`.
- A photo in the turn costs the stored history its cache: tools and system prompt
  are read, the history is written again. The answer after it reads all of it.
- A change of effort costs no cache (probed on Opus 5.5, Fable 5.2 and Haiku 5.5,
  though the docs say to expect otherwise). A change of voice does.
- **The search tool carries the date** of the zone in its `user_location`, at the
  front of the prefix, so at that zone's midnight every chat's cache is gone.
  Read that before calling a first reply of the day an unexplained miss. With no
  zone it still states a date, so dropping the setting avoids nothing.
- Every Claude reply opts into cache diagnostics, naming the previous response of
  the same chat and model (`ModelChain.for_chat`), logged
  `claude_cache_diagnosis`. Read it before guessing. Replies only: a chime check
  or reminder read has its own prompt and would always report a change.

### The answer after a bot function keeps the tool list (`chain._Kept`)

- Tools lead the cached prefix, so an answer sent with none reads nothing. The
  Claude entry that called the function is sent the same tools and the whole
  window again, with a closing system message of `tool_removal` blocks naming
  every tool, server tools included, or only `search_history` after a history
  search (beta `inline-tools-2026-09-15`). $0.008 against $0.039 over 13,000
  tokens on Opus.
- So `LLM_TOOL_ANSWER_HISTORY_TOKENS` does not apply to it. Any other entry, the
  failover included, gets the lean answer with no tools.
- The models that take it are in `claude.WITHDRAWING_MODELS`, since the Models
  API does not say (`probe.py::check_withdrawing_models` asks each, free).
- A 400 or an empty answer asks the same model again the old way
  (`withdrawn_tools_failed`), and a call to a withdrawn tool is no answer. Logged
  `tools_withdrawn=True`.

### Keeping a quiet chat warm (PROJECT_PLAN.md 5.30, `LLM_CLAUDE_CACHE_WARM_PINGS`)

- Off by default. At 50 minutes the front of the last reply's request goes again
  with `max_tokens: 0`, the one request below the 600 floor, as it asks for no
  answer.
- It must read and never write: a ping with no cache left is billed as the whole
  write, so none goes past 58 minutes, one that read nothing is the last, and none
  crosses the search tool's midnight (`warming.day_turned`, logged
  `cache_warm_skipped`). Two pings saved most, replayed over real gaps.
- What is kept is conversation, in memory: anything that clears a chat's history
  calls `ClaudeClient.forget_chat`. The `usage` row is kind `cache_warm`, never a
  reply.

## The window

- **It holds its start and is cut to half when it overflows**
  (`session._window_start`). Each chat's start is a row ID in memory
  (`chat.WINDOW_STARTS_KEY`), held while the rows from it fit, so a restart costs
  each busy chat one cold cache. `_floor` and `_compose` must be given the same
  one.
- Trim by estimated tokens, not message count, and never send everything because
  it fits: latency and pool pressure scale with prompt size.
- Estimate with `chat/tokens.py`, never `tiktoken` and never "4 characters per
  token". These models run about 2.5, so 4 undercounts by 40 percent. The
  constant errs low on purpose: overestimating tokens trims early,
  underestimating overflows the budget.
- What rides the turn is charged whether or not it is there
  (`HISTORY_RECALL_TOKENS`, `chat/chatter.py::TOKEN_CAP` in a monitored chat), so
  the history cut does not move with it.
