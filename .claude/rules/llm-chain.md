---
paths:
  - "src/gptbot/llm/{chain,client,budget,errors,limits,providers,stream,billed}.py"
  - "src/gptbot/db/failed_spend.py"
  - "scripts/probe.py"
  - "tests/unit/test_{llm_chain,llm_client,stream_chain,stream_parser,claude_chain,unfunded,quota,limits,budget,budget_wall,failed_spend}.py"
---

# The chain: budgets, empties, retries and walls

The detail behind findings 1 to 4 in `CLAUDE.md`. Measured against the live
API; `scripts/probe.py` re-verifies it. Where Claude differs, see
`claude-api.md`.

`llm/chain.py` also holds code other topics govern. Before changing it, read:
`prompt-cache.md` for `_Kept`, `for_chat` and `with_background`; `pictures.md` for
`_drawn_by_code` and `_lean`; `files.md` for `_shown_to`, `in_workspace` and
`recording_files`; `history-and-recall.md` for `_having_used` and what is
`claude_only`; `search-and-links.md` for `for_claude_only` and the search calls;
`group-watching.md` for `checked_by`; `model-choice.md` for `led_by`, `headed_by` and
`excluding`.

## Reasoning and the output budget (finding 1)

- Reasoning bills at the completion rate, five times input, and is invisible:
  it is in neither `chars` nor the estimated `completion_tokens`. Always send an
  explicit `reasoning_effort`. The shipped setting is "low".
- Effort is a cost dial and does not scale smoothly. On `gemini-3.7-flash`, high
  spent 914 reasoning tokens on a 169-token reply, medium 456, low and minimal
  none. That cliff belongs to the model: on four prompts at "low" 3.8 emitted
  none, while 3.7 leaked 70 and 718 on two of them. Check `reasoning_tokens` in
  the `replied` line after any change of primary.
- Whether reasoning can be switched off belongs to the model too.
  `gemini-3.8-flash` refuses `enabled: false` with HTTP 400 "Reasoning is
  mandatory"; another primary took it. `probe.py` records
  `reasoning_switchable` and fails in neither direction. Never rely on it.
- OpenRouter drops `reasoning_effort` for a model that does not list it (gemma)
  rather than rejecting it, so `LLM_REASONING_EFFORT` bites on the primary and
  `openrouter/free` and is ignored in between.

## Empty and cut-off replies (finding 2)

- `EmptyCompletion` comes in two kinds, told apart only by `finish_reason`.
  `"length"` is starved: widen the budget. `"stop"` is the model ending its turn
  having only reasoned: retry once in case the pool glitched, then hand it to
  the chain. More room cannot fix a `stop` (three widened tries were all empty,
  and all billed), and one is not proof the model is broken.
- Log `reasoning_chars` on every empty: 8,000 characters of thinking and nothing
  at all are different failures. OpenRouter's activity log shows reasoning as
  output, so a completion with text there can still be empty here.
- A reply with text that stops on `"length"` is an answer but not a whole one:
  shown with `RAN_OUT` under it, which is never stored, never folded or sent
  rich, logged `reply_ran_out`. Replies, chimes and `/compare` alike.
- `finish_reason: "error"` means whatever arrived is a fragment: `LLMCutOff`.
  With no text it is an empty. With text, a buffered call hands the turn on, and
  a stream, its text already on screen, ends marked "[reply cut short]". A
  stream that stops with no final frame is not caught; `completion` and
  `replied` log `finish_reason`, so a reply with `usage_unreported` says which.
- Some models write their search call as content (`call:web_search{query:...}`,
  `{[web_search: "..."]}`). A reply that is only that is run as the search it
  meant (`search.textual_search`, `ModelChain._textual_call`, logged
  `textual_tool_call`), only with search on and no real call made.
- A stream holds its opening back while it could still be one
  (`might_be_textual_search`, at most 360 characters), so the raw call never
  reaches the chat. The hold is in `_stream_attempts`, before the attempt counts
  as started, so a failure while holding still retries and falls back.
- **Retrying a stream is only safe before the first fragment is shown.** After
  that another model would duplicate or splice, so the failure is final and the
  partial answer is kept. It costs little: a 429 is decided before the stream
  opens.

## Batches (finding 3)

- Derive the batch size from `MODELS_ARRAY_CAP`, never a hardcoded slice. The
  Claude API has no such array: `batch_models` always makes a Claude entry a
  batch of its own.

## Retries and falling back (finding 4)

- Only a 429 is retried on the primary: honour `retry-after`, `PRIMARY_ATTEMPTS`
  (three), then the chain. Free models share a pool that congests briefly and
  all at once, so falling straight to them turns a two second delay into five
  failed calls and a worse answer.
- A timeout, a transport failure or any other upstream error goes straight to
  the chain, streamed or buffered. The one exception is an attempt carrying the
  search tool, retried once without it.
- Three Claude failures hand the turn on at once: a refusal, a 400 (about the
  request as translated for one API), and spent credit, `LLMCreditExhausted`,
  which stands a `CreditWall` shared by every view of the chain for an hour or
  until the time the API named. A Claude 429 is retried like any head.
- **A 429 is two failures and the message cannot tell them apart.** OpenRouter
  sends the same status and text for a per-minute limit and the daily free cap.
  Classify on the horizon in `X-RateLimit-Reset`, never the text: past
  `QUOTA_WALL_SECONDS` stop retrying that model, still try the rest, and tell
  the user when it clears. The header has been seen as epoch milliseconds, epoch
  seconds and a delta, so all three are accepted.
- Rate limits protect the upstream pool, never ration access or upsell. A
  refused message must not reach the model or be stored.

## 402: the account, never the tools or the model

(PROJECT_PLAN.md 5.27.) OpenRouter refuses before anything runs, on the prompt
plus `max_tokens` against the balance, so a small positive balance refuses a paid
model and still runs a free one.

- It is `LLMPaymentRequired`, never `LLMCreditExhausted`, which would wall
  Claude. One call, the tools stay offered, and the refused model is skipped in
  every chat for `FUNDS_RECHECK` (an hour) in a shared `FundsWall`, so a top-up
  is noticed within the hour or on a restart.
- What stands no wall: a refusal that clears by itself (`limit_source`
  `openrouter_in_flight_budget`, or a Retry-After), and a search's own 402, whose
  fee is the engine's. A refused batch is asked again one model at a time, since
  the refusal names no model.
- The handler takes walled models out before composing (`without_walled`, last in
  `_prepare`), so Claude is the real head for the link rule and its notes. It
  stands in for a walled catalogue pin, and the stored pin is never cleared.
- A picture is withheld ("funds"), not withdrawn.
- With nothing left to pay for, the chain raises `LLMOutOfFunds`. The chat is
  told when the credit renews, never "try again shortly" and never the error's
  text, which holds a URL.
- Logged `payment_required`, `unfunded_skipped`, `chain_out_of_funds`.

## Billed and unanswered

- A request that was billed and gave no answer is a `usage` row of its own, kind
  `failed` (`llm/billed.py`, `db/failed_spend.py`). The client puts the usage on
  the error (`LLMError.billed`) and the chain reports every such attempt, and a
  lookup whose answer then failed. Never add it to the reply that follows, which
  may come from the other API: cash and credit are told apart by the row's
  model. Chat 0 where the chain named none. Nothing that counts replies counts
  these.
