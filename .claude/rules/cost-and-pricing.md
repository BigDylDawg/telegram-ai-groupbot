---
paths:
  - "src/gptbot/llm/{flex,generations,pricewatch,spend}.py"
  - "src/gptbot/db/{usage,prices}.py"
  - "tests/unit/test_{flex,generations,pricewatch,usage}.py"
---

# Money: what is paid for, and how it is counted

Also read this before changing the model chain in `.env.example` or the budget.
Claude's price table is in `claude-api.md`, 402s and billed failures in
`llm-chain.md`. What this deployment spends is in `LOCAL_NOTES.md`.

## The chain's economics

- The OpenRouter primary is paid and everything under it is free. A free-only
  chain fails all at once when the account-wide daily cap is reached, and three
  free primaries in a row were withdrawn, gated or silently useless. Cost is not a
  reason to go back: the spread between candidates was six dollars a month.
- A Claude entry may lead over it, paid from credit rather than cash, so a turn
  still makes at most one cash-paid attempt.
- Spend is capped by `LLM_MONTHLY_BUDGET_USD`, counted from `usage.cost` across
  every chat, OpenRouter rows only. Past it every cash-paid model stops and the
  free chain answers. A row whose model starts `anthropic:` was paid from the
  credit, which `/stats` reports apart and which still answers past the wall.
- Judge cost by `/stats` and live `usage.cost`, never the chain or a figure in a
  document: one recorded price was half the real one, and every estimate built on
  it was wrong by two. `gemini-3.8-flash` bills $0.75/$3.75 per MTok, cache read
  $0.075.

## Models come and go

- A free listing can be withdrawn, repriced or gated without notice. One primary
  left the free tier the day it was named, one is restricted to apps on
  openrouter.ai/apps (403), and one fallback sat dead for two months unnoticed.
  Nothing may depend on any specific model being present.
- **Callable can still be useless.** One primary answered 200 with reasoning and
  no content so often that the fallback served every reply. `served_by` in the
  `replied` line is the only thing that shows it.
- Listed and free does not mean callable: `make probe` settles it before a model
  goes in the chain. Read the failure text rather than assuming a 429.

## Flex tiers (`LLM_PREFER_FLEX`, `llm/flex.py::flex_order`)

- A model can have a cheaper tier: `gemini-4-carbon`'s flex endpoint billed about
  0.6 of its standard one and was no slower (`probe.py::check_flex_tier`).
- An hourly job reads each reachable model's endpoints (the chain and every pin)
  and keeps the flex tags whose own provider also serves the standard tier and
  which are quantised no lower than the model's others. A model pinned from
  `/modellist` is read at once (`flex.read_soon`).
- They ride as `provider.order`, flex then standard, fallbacks on, a batch
  carrying the union. **Never `service_tier: "flex"`:** it falls back only to
  endpoints priced at or below flex, so a busy tier would fail the request. The
  order switches off `session_id` stickiness: see `prompt-cache.md`.
- A reply that asked for flex and was served off it, or reached first text after
  12 seconds, is looked up in the background on `GET /generation` (free,
  `llm/generations.py`), logged `generation_stats`. Never raises, never changes
  routing. `usage` stores the provider and cache writes.

## The price watch (`llm/pricewatch.py`)

- After each hourly listing read, with no request of its own, the chain's
  OpenRouter entries and every stored pin are compared with `model_prices`, kept
  in the database so a deploy never re-baselines. Logged `model_repriced`,
  `chain_model_unlisted` (two reads running, once) and `chain_model_relisted`, and
  listed in the owner's weekly summary.
- A first sighting says nothing, a Claude entry is never watched, and a reprice of
  one endpoint alone is not seen. Never raises.
