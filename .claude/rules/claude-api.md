---
paths:
  - "src/gptbot/llm/{claude,claude_models}.py"
  - "tests/unit/test_{claude_client,claude_chain,claude_models,takeover}.py"
  - "tests/unit/claude_listing.py"
---

# The Claude API, where it differs from OpenRouter

A chain entry `anthropic:<model id>` goes through `llm/claude.py` (PROJECT_PLAN.md
5.8), paid from subscription credit. Caching is in `prompt-cache.md`, search and
fetch in `search-and-links.md`, code execution in `files.md`.

## What a request carries

- It follows the model (`llm/claude_models.py`, PROJECT_PLAN.md 5.27), read
  hourly from the free Models API: effort lowered to the nearest level taken or
  left out, `thinking: adaptive` wherever it is taken (Opus 4.6 to 4.8 and Sonnet
  4.6 do not think without it), `fallbacks` only where the model has some, and
  for Haiku 4.5 the older web tools and no code execution. Before the first read lands,
  every model is sent the effort asked for, `fallbacks` and the newer tools, and no
  `thinking`.
- Effort is `LLM_CLAUDE_EFFORT`, always sent: Opus 5.5 and 5.6 reject disabled
  thinking, so effort is its only control. Default medium.
- Thinking blocks go back only in `_resumed`, which appends. Opus 5.6 answers 400 to
  one sent back after any edit to what came before it, so never store or replay them.
- The SDK's own retries are off (`max_retries=0`), so they never stack on the
  chain's.

## Room for a reply

- `LLM_CLAUDE_MAX_TOKENS` gives a reply more room on Claude than the OpenRouter
  cash backstop allows: at high effort Opus has spent a whole 2,000 on thinking.
  Unset, `LLM_MAX_TOKENS` serves both.
- A starved attempt is asked again once with double (`ModelChain._budget_for`,
  `_widened`) under `CLAUDE_MAX_TOKENS_CEILING` (16,384), then handed on, since
  each try can run a whole sandbox turn again. As a fallback it has one try, at
  double if the head starved first. A view with a size of its own
  (`with_max_tokens`, `checked_by`) keeps that size.
- **A whole reply is waited for by its room** (`ClaudeClient._patience`): 60
  seconds plus `max_tokens` at 30 a second, 600 at most. A flat 120 loses a long
  `/compare` answer, billed and in no total. Do not stream those instead: a
  stream carries what a declined model wrote before another took over.

## Empties, refusals and takeovers

- The two empties are `stop_reason` `max_tokens` and `end_turn`. Thinking is
  never returned, so `reasoning_chars` reads 0 and the empty carries
  `reasoning_tokens`.
- `stop_reason: "refusal"` is `LLMRefused`, handed to the chain at once: a retry
  would pay for the same decline twice.
- `stop_reason: "schema_enforcement_failed"` (the 5.6 models, HTTP 200) is an answer
  that never matched its `output_schema`: raised as a billed `LLMCutOff` and handed
  on, since what arrived can be half of a JSON object. Only `complete` takes a schema.
- **A reply can change model part way.** With `fallbacks: "default"`, a model
  that declines mid-reply is followed in the same stream by another, marked by a
  `fallback` block and joined on mid-word. Its first words arrive as
  `ContentDelta(takes_over=True)`, and `core/streaming.py::taken_over` cuts back
  to the last whole sentence and starts a paragraph, or joins them when the reply
  simply carries on or is inside code. Logged `claude_took_over`. A buffered
  reply needs none of this. Tested against the documented shape only: no decline
  has been seen live, and none should be provoked.

## Server tools

- **Called directly, never from code** (`claude.DIRECT_CALLS`,
  `allowed_callers: ["direct"]` on search and fetch). By default they run inside
  a script the model writes, where one call past `max_uses` fails the whole run
  and nothing comes back. Directly, only the calls past the cap fail. The price
  is unfiltered pages in the prompt. Raising the cap instead leaves a larger
  script to lose the same way.
- A failed server tool is a block the model reads, not an exception, so the
  chain never sees it: `claude_server_tool_failed` logs its `error_code`, never
  the query. A limit hit inside code logs `tool_limit_exceeded_in_code`.
- `ClaudeClient.server_tools` decides what rides. Search, pictures and history
  search carry fetch and code execution; the bare functions
  (`claude._BARE_FUNCTIONS`, `claude.carries_server_tools`) carry neither, as
  they ride nearly every turn.

## Prices

- The API returns tokens and no cost. `CLAUDE_PRICES` holds the rates, refusal
  fallback targets included, since a fallback answers at its own rates and stays
  sticky for about an hour. A model missing from it is stored with no cost, which
  every total counts as $0, so it logs `claude_unpriced`. The table enforces nothing: the
  API refusing is the credit's limit.
- Check the table against the Console's Cost page after any Claude model or
  price change. `scripts/probe.py` keeps a copy a test holds equal.
- A reply another model took over costs more than its `usage`, which is the
  answering attempt's alone. `claude._declined_cost` adds the earlier attempts
  from `usage.iterations`, told apart by model. A decline before any output is
  charged only in `BILLED_REFUSALS`, a list Anthropic says may change.
