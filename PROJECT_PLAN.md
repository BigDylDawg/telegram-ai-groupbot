# GPTBot: Project Plan

Self-hosted Telegram bot that users chat with as an AI assistant. Inference runs
on OpenRouter: a paid primary, `google/gemini-3.8-flash`, over a free fallback
chain.

Conventions: Python 3.14 (3.12
until 2026-12-01), async throughout, Docker for all tooling, `mypy --strict`,
`ruff` at line length 100, no em dashes in code, docs, or bot output.

Where this file cites `CLAUDE.md` for one feature's rule or measurement, that text
is now in `.claude/rules/`, indexed from `CLAUDE.md` (2026-12-21).

---

## 1. Empirical findings

These were measured against the live OpenRouter API on 2026-08-24, not assumed.
They drive most of the design below, so re-run `scripts/probe.py` before
trusting any of them again.

### 1.1 The primary model

Probed as `stealth/ox-alpha`, which was real and reachable at the time. It has
since been revealed as GLM 5.3 and repriced off the free tier, so the numbers
below describe a model the bot no longer calls. Its replacement
`dots-studio/dots-3-note-preview:free` is gone too: callable, but it answered
with reasoning and no content often enough that the chain always overtook it.
`z-ai/glm-5.2:free` followed and has left the free tier as well. The primary
is now a paid model (1.3), and CLAUDE.md finding 1 holds what was re-measured.

| Property | Value |
|---|---|
| Context length | 1,048,576 |
| Max completion tokens | 131,072 |
| Pricing | 0 prompt, 0 completion |
| Input modalities | text, image, video |
| Provider label | `Stealth` |

It is a cloaked or "stealth" listing. Two consequences: the operator behind it
is undisclosed, so prompts should be treated as visible to an unknown third
party, and the listing can be withdrawn without notice. The bot must never
depend on it being present. Treat the model chain as the feature, not the
individual model.

### 1.2 Reasoning is mandatory and it eats the output budget

The first probe sent `max_tokens: 20` and got back `content: null` with
`finish_reason: "length"`. The model had spent the entire budget on hidden
reasoning tokens before emitting a single character of answer.

Attempting to turn reasoning off is rejected outright:

```
POST /chat/completions  {"reasoning": {"enabled": false}}
-> 400 {"error": {"message": "Reasoning is mandatory for this endpoint
                             and cannot be disabled."}}
```

`reasoning_effort: "low"` is accepted and works. With it, the same prompt
returned `content: "OK"`, `finish_reason: "stop"`, `reasoning_tokens: 0`.

Three rules follow, and they are not optional:

1. Always send an explicit `reasoning_effort` for conversational turns; the
   shipped setting is "high". Never send `reasoning: {"enabled": false}` to
   this model.
2. Never set `max_tokens` below roughly 600. The budget is shared with
   reasoning, so a small cap silently produces an empty answer rather than a
   short one.
3. A response with `content: null` and `finish_reason: "length"` is a
   **failure**, not an empty reply. Retry it once with a larger budget, then
   fall through the chain. Never render it to the user as a blank message.

### 1.3 Rate limiting is the normal case, not the exception

Free models draw on a shared upstream pool. During probing, both
`stealth/ox-alpha` and `z-ai/glm-5.2:free` returned 429 within seconds of a
successful call:

```
429  "stealth/ox-alpha is temporarily rate-limited upstream."
     limit_source: "upstream_provider_shared_pool"
     retry-after: 5
```

A five-model chain tried back to back failed on every entry at the same moment.
Yet the primary alone succeeded on a plain retry eight seconds later.

That is the single most important finding in this document. The free pool tends
to be congested **globally and briefly**, rather than per-model. So the recovery
order must be:

1. Retry the primary, honouring the `retry-after` header, with jittered
   backoff. Two attempts.
2. Only then walk the fallback chain.

Burning straight down the chain on the first 429 is the intuitive design and it
is the wrong one here. It converts a recoverable two second delay into five
failed upstream calls and a worse model answering the user.

### 1.4 Native multi-model fallback works, but it is capped at three

OpenRouter accepts a `models: [...]` array and walks it server side. Failed
attempts are reported in `error.metadata.previous_errors`, so a batch costs one
HTTP request instead of N.

**The array is limited to three entries.** A fourth is a hard 400:

```
POST  {"models": [a, b, c, d]}
-> 400 {"error": {"message": "'models' array must have 3 items or fewer."}}
```

The boundary was pinned exactly: three accepted, four rejected. A chain longer
than three therefore cannot be one request. It has to be walked in batches of
at most three, client side, which is what `llm/chain.py` does. `probe.py`
asserts the cap on every run so a change to it is caught rather than guessed.

Second caveat, found the hard way: if the singular `model` field holds an
invalid ID, the request 400s before fallback is ever attempted. Send the chain
in `models` and omit `model` entirely.

### 1.5 Streaming and caching

Streaming works with `reasoning_effort: "low"`. The SSE stream is interleaved
with `: OPENROUTER PROCESSING` comment lines as keepalives, which the parser
must skip rather than attempt to decode as JSON.

Prompt caching is active: a repeat call reported `cached_tokens: 64`. Keeping
the system prompt and history prefix byte-stable across turns is therefore
worth doing, since it materially cuts latency on multi-turn chats.

### 1.6 Free model inventory

20 free models are currently listed (re-surveyed 2026-08-26). The ones worth
putting in a chain, in descending order of usefulness for chat:

| Model | Context | Notes |
|---|---|---|
| `google/gemini-3.8-flash` | 1M | Primary, paid. $0.75/$3.75 per MTok, cache read $0.075 (verified against `usage.cost` 2026-09-02; the $0.375/$1.875 recorded on 2026-08-26 was half the real rate). Text, image, video, file, audio. Caches automatically: measured 74% hit on a warm 16K prefix. |
| ~~`z-ai/glm-5.2:free`~~ | 256K | **Withdrawn by 2026-11-25**: answers 404, "unavailable for free". |
| ~~`minimax/minimax-m3:free`~~ | 1M | **Withdrawn 2026-09-15**: the free variant left the catalogue, only paid `minimax/minimax-m3` remains. Dropped from the chain and the vision list. |
| `google/gemma-4-31b-it:free` | 262K | Multimodal, dependable, well behaved. |
| `openrouter/free` | 200K | Router over whatever free capacity exists. |

Ruled out despite good spec sheets: `thinkingmachines/inkling:free` (1M
context, multimodal, `reasoning_effort`) returns **HTTP 403, "only available on
agentic harnesses"**. Its free variant is gated to apps listed on
openrouter.ai/apps and a self-hosted bot is not one, so every call fails. The
gate is specific to that listing, not free-tier policy: m3 and dots-3 answered
normally on the same key in the same minute. `cohere/north-mini-code:free` and
the `poolside/laguna-*:free` pair are coding agents, and
`nvidia/nemotron-3-ultra-550b-a55b:free` had no provider up when probed (404).

`openrouter/free` belongs last on purpose. It is a random selector over
available free models, so it is the widest net and the least predictable
result. It is the right thing to hit when everything named has already failed.

A chain longer than the cap of three is walked in batches.

---

## 2. Stack

No web framework, no Redis, no broker, no Celery.

```
python-telegram-bot[job-queue]>=21    httpx>=0.27
pydantic>=2.6 / pydantic-settings     structlog>=24.1   sqlalchemy>=2.0
aiosqlite>=0.20                       alembic>=1.13     pypdf>=6.16 (PDF text)

dev: pytest, pytest-asyncio, pytest-cov, respx, mypy, ruff
```

No OpenAI SDK. The OpenRouter surface used here is a single POST endpoint, and
`httpx` gives direct control over the streaming parse, the `retry-after` header,
and the `previous_errors` payload, all of which the SDK abstracts away.

No `tiktoken` either, though this section listed it until 2026-09-15: these
models report tokenizer "Other", so `chat/tokens.py` estimates from a
characters-per-token ratio calibrated against the `usage` block instead. See
"Deliberate choices" in CLAUDE.md.

---

## 3. Architecture

The layout as first built. Later phases add modules beside these, each named in
its own section below.

```
src/gptbot/
  main.py            entrypoint, wiring, graceful shutdown
  bot.py             Application build, handler registration, the job queue
  config.py          pydantic-settings, model chain parsed from env
  auth.py            flat allowlist
  health.py          health endpoint, database probed with a real query
  log.py             structlog setup

  llm/
    client.py        OpenRouter transport. One POST, streaming and not.
    chain.py         retry-then-fallback policy from 1.3, and the chain views
    budget.py        context trimming, max_tokens floor enforcement
    catalogue.py     the model listing, its gates, and the pin smoke test
    errors.py        LLMUnavailable, LLMRateLimited, EmptyCompletion, and kin
    limits.py        MODELS_ARRAY_CAP and batching
    search.py        the web_search function, the plugin, and citations
    spend.py         the monthly wall, and which chain entries are free
    stream.py        SSE parser, skips OPENROUTER PROCESSING keepalives

  chat/
    session.py       the history window, block trimmed to hold the cache
    persona.py       the system prompt, the /persona voices and written ones (5.4)
    reminders.py     reading a /remind request, and checking what came back
    tokens.py        the characters-per-token estimate, calibrated on usage
    memories.py      facts about people as the model reads them (Phase 10)
    chatter.py       what a monitored group keeps, and how it reaches a turn
    chime.py         the check a lull triggers, and reading its answer
    recall.py        what a turn searches older conversation for (5.7)

  handlers/
    chat.py          the conversational handler, and /retry
    commands.py      /start /help /reset /model /modellist /search /stats,
                     and the conversation retention purge
    personas.py      /persona, its buttons, and saving a character from a file (5.40)
    reminders.py     /remind, /reminders, and the delivery job
    memories.py      /remember, /memory, /forgetme, and their buttons
    monitor.py       /monitor, /optout, /optin, the chatter purge, the join notice
    chime.py         /chime, and the job that decides after a lull
    errors.py        global error handler

  core/
    attachments.py   images, PDFs and text files sent through Telegram
    pdf.py           a PDF read in a process of its own (pdf_worker.py), with limits
    formatting.py    model output -> safe Telegram HTML, 4096 char chunking
    identity.py      who is speaking, and their role in a group
    markdown.py      source markdown -> Telegram's HTML subset
    ratelimit.py     per-user token bucket, protects the shared pool
    reply.py         replying when the target message may already be gone
    streaming.py     paced message edits for a streamed answer
    typing_indicator.py   keeps "typing" on through a slow turn
    traffic.py       counting group messages the bot is not addressed in

  db/
    models.py        UsageRecord, ChatPreference, StoredMessage, Reminder, Memory,
                     Chatter, ChatOptOut, ChatTraffic
    history.py       the conversation window, a retried reply, the retention purge
    preferences.py   the per-chat pin, search switch, voice, and group switches
    reminders.py     reminders still pending
    usage.py         tokens, cost and cache reads, per chat and per month
    memories.py      facts about people, per chat
    personas.py      characters saved from a file, per chat
    chatter.py       a monitored group's kept messages, and who opted out
    traffic.py       counted group traffic, one row per chat per day
    recall.py        the FTS5 index over conversation, searching it and scrubbing it
    migrate.py       Alembic at startup, in a worker thread
    session.py       async engine, sessionmaker, pinned SQLite pragmas
```

There is no `chat/pipeline.py`: the turn is assembled in `chat/session.py` and
run from `handlers/chat.py`, which is where `/retry` reuses it.

### 3.1 The layer that matters: `llm/chain.py`

Everything else is conventional. This is the piece that carries the design.

```
MODELS_ARRAY_CAP = 3   # hard API limit, see 1.4

async def complete(messages, *, stream=False) -> Completion:
    # Stage 1: primary alone, honour retry-after, jittered backoff.
    # This comes first because the pool congests globally and briefly (1.3).
    for attempt in range(2):
        try:
            return await client.post(models=[PRIMARY], ...)
        except RateLimited as e:
            await asyncio.sleep(e.retry_after or backoff(attempt))
        except EmptyCompletion:
            # 1.2: content null, finish_reason length. Retry once, bigger.
            max_tokens *= 2

    # Stage 2: walk the chain in batches, because models[] caps at three.
    for batch in chunked(CHAIN, MODELS_ARRAY_CAP):
        try:
            return await client.post(models=batch, ...)
        except RateLimited:
            continue

    raise LLMUnavailable
```

Invariants:

- Handlers never see a model ID and never catch a 429.
- The chain is config, never a literal in code.
- Batching is derived from `MODELS_ARRAY_CAP`, never a hardcoded slice.
- Every completion records which model actually served it. The response `model`
  field is authoritative, not the request.
- `EmptyCompletion` is a distinct exception type. Collapsing it into a generic
  error is how the null-content bug reaches production.

### 3.2 Telegram specifics

- Replies are HTML parse mode, escaped through the single helper in
  `core/formatting.py`. Model output is untrusted text: it will emit unbalanced
  Markdown that Telegram rejects with a 400, so convert and sanitize rather than
  passing through.
- Hard 4096 character limit per message. Split on paragraph, then sentence, then
  hard cut. Never split inside a `<pre>` block.
- Streaming renders by editing one message. Throttle edits to roughly one per
  second or Telegram will 429 the bot itself. Flush on paragraph boundaries.
- Send a typing chat action before every LLM call, and refresh it every five
  seconds while the call is outstanding.
- In groups, respond only on an @mention or a reply to the bot. Never on every
  message.

### 3.3 Conversation memory

Persist to SQLite so history survives a restart. Per chat, keep a rolling
window trimmed by estimated tokens, not message count. The 1M context is not a
licence to send everything: latency and pool pressure both scale with prompt
size, and the request has to fit the smallest context in the chain, not the
largest. Default to roughly 32K tokens, configurable.

Trim in large cuts, not a message at a time. A window that slides by one
message per turn changes the prompt prefix on every request, which throws away
the cache on everything past the system prompt, and at 32K that is most of the
prompt. So the window's start is held while it fits, and cut to half the budget
when it does not (5.28; until 2026-12-16 the cut fell on fixed row IDs).

`/reset` clears the window. The system prompt stays byte-identical across turns
so the cache prefix keeps hitting.

---

## 4. Configuration

```
TELEGRAM_BOT_TOKEN=
OPENROUTER_API_KEY=
ALLOWED_USER_IDS=
ALLOWED_CHAT_IDS=
OWNER_USER_ID=               # who may spend, as distinct from who may talk

LLM_PRIMARY_MODEL=google/gemini-3.8-flash
LLM_FALLBACK_MODELS=google/gemma-4-31b-it:free,openrouter/free
LLM_VISION_MODELS=google/gemini-3.8-flash,google/gemma-4-31b-it:free,openrouter/free
LLM_PREFER_FLEX=false       # flex tier first where same quality, llm/flex.py
LLM_REASONING_EFFORT=low     # a cost dial, see 1.2. "high" was the first default
LLM_MAX_TOKENS=4000          # floor enforced at 600, see 1.2
LLM_TIMEOUT_SECONDS=120
LLM_HISTORY_TOKEN_BUDGET=32000

# Ceilings are dollars per million tokens, matching the max_price and
# max_output_price query parameters. The catalogue reports per-token prices,
# so a local check against pricing.prompt must convert. See 5.2.
LLM_MAX_INPUT_PRICE=4
LLM_MAX_OUTPUT_PRICE=10
LLM_MONTHLY_BUDGET_USD=60

# Search, 5.3. The engine's fee lands in usage.cost, so the budget counts it.
LLM_WEB_SEARCH=true
LLM_WEB_SEARCH_ENGINE=exa    # exa, parallel or perplexity
LLM_WEB_SEARCH_RESULTS=5
LLM_TOOL_ANSWER_HISTORY_TOKENS=4000

# Protects the shared upstream pool, not a paywall.
RATE_LIMIT_BURST=5
RATE_LIMIT_PER_MINUTE=12

# Chiming in, 5.6.
CHIME_MIN_MESSAGES=5
CHIME_QUIET_SECONDS=90
CHIME_COOLDOWN_MINUTES=60
CHIME_DAILY_CAP=6
CHIME_DAILY_CHECKS=100

# Retention and recall, 5.7.
HISTORY_KEEP_DAYS=90         # conversation deleted after this, every chat
HISTORY_RECALL_TOKENS=2000   # older conversation a turn may recall; 0 is off

STREAM_REPLIES=true
DATABASE_URL=sqlite+aiosqlite:///data/gptbot.db
HEALTH_PORT=8080             # inside the container, not published to the host
LOG_LEVEL=INFO
LOG_JSON=false
TZ=UTC
```

Personas and reminders added no settings: the voices live in `chat/persona.py`
because they are prose rather than configuration (5.4). `REMINDER_TIMEZONE`
came later. A voice a chat writes with `/persona` is stored per chat, not
configured.

`.env` is gitignored. `.env.example` is committed with empty values. No key,
token, or chat ID literal in source or in a test.

---

## 5. Phases

Each phase finishes its acceptance criteria before the next begins.

**Phase 0. Probe.** `scripts/probe.py` re-runs section 1 against the live API
and writes `probe_results.json`: model presence, reasoning behaviour, 429 rate
over a burst, chain recovery, streaming shape. Report the numbers before
building on them. Accept: findings in section 1 confirmed or this document
corrected.

**Phase 1. Skeleton.** Config, logging, allowlist, `/start`, `/help`, echo
handler, Docker, Makefile, compose. Accept: bot answers `/start` in Telegram,
`make check` is clean.

**Phase 2. LLM chain.** `llm/` complete, including the retry-then-fallback
policy and the `EmptyCompletion` path. Single-turn chat, no memory. Accept:
unit tests with `respx` cover 429-then-success, null-content-then-success, and
whole-chain-exhausted. No live calls in tests.

**Phase 3. Memory.** SQLite persistence, token-budgeted window, `/reset`.
Accept: history survives `docker compose restart`.

**Phase 4. Streaming.** SSE parser, throttled message editing, keepalive
skipping. Accept: a long answer renders progressively without a Telegram 429.

**Phase 5. Polish.** `/model` reports the chain and what served the last reply,
`/stats` reports usage, per-user rate limiting, group mention handling, the
formatting and chunking helper hardened against malformed model Markdown.

**Phase 6. Deploy.** Compose on the host, healthcheck endpoint, log review
script, backup script. Update `README.md`. **Done.**

Phases 0 to 9 are complete. The bot runs under compose with a healthcheck,
prunes its own rate limit buckets, has verified backups, lets a chat pin which
model leads its chain, caps what it may spend doing so, lets the model search
the web when a question needs it, and since 2026-09-15 lets a chat pick a
voice, redo a reply, and hold a reminder (5.4).

**Phase 7. Model selection from the bot menu.** **Done.** `/model` gains an
inline keyboard that pins which model leads the chain for the current chat,
persisted across restarts. Designed in 5.1 below, because the interesting part
is not the keyboard, it is what a pin is allowed to mean. Accept: a tap
re-heads the chain for that chat and survives `docker compose restart`; a pin
naming a model no longer in the chain degrades to auto; a callback update from
a non-allowlisted user is refused; `TestUpdatesAreRouted` covers the callback.

All met. Built on `feat/phase-7-model-pin` in seven commits, ending at 464
tests. Two things came out differently from the design and are recorded where
they happened: the composition-order rationale in 5.1 was wrong and is
corrected in place, and `reply()` grew a `reply_markup` parameter that 5.1 did
not anticipate, because a /model reply that degrades to a plain send on a
deleted target would otherwise lose the buttons that are the point of it.

**Phase 8. The catalogue and the budget.** **Done.** Designed in 5.2. A new
`/modellist` shows the most capable models from the OpenRouter catalogue,
filtered by a price ceiling, and a tap pins one the same way Phase 7 pins a
chain entry. Paid models become reachable, so this phase also brings a cost
column, a global monthly budget, and a wall that drops to the free chain when
the budget is spent. Accept: `/modellist` paginates the catalogue without a
generation call; a model above either price ceiling or with mandatory
unreducible reasoning is not listed and not pinnable; a pin runs one smoke test
before it lands; `usage.cost` is persisted per completion; a chat past the
budget is served by the free chain and told when it resets; a non-owner,
non-admin cannot pin a paid model.

All met, at 552 tests. Four things came out differently from 5.2 and are
recorded where they happened rather than smoothed over:

1. **`OWNER_USER_ID` had to be invented.** 5.2 said "owner and group admins"
   and the word resolved to nothing: the allowlist is a flat set conferring no
   authority, and `RoleCache.role_for` reports the *Telegram chat's* owner, per
   group, and is not consulted in a direct chat at all. Added ahead of the
   phase, and it fails closed.
2. **`usage.cost` was never being read.** Nothing in `src/` or `probe.py`
   touched the field and the request did not ask for it, so the budget rested
   on an unmeasured assumption. Settled by probe before anything was built on
   it.
3. **Phase 7's pin validation would have deleted every catalogue pin.**
   `effective_pin` checked membership of the configured chain, and a catalogue
   pin is in no chain. It now takes the allowed set, and the chain is only
   widened with a catalogue read when the stored pin is not already in it, so
   an ordinary turn still depends on no listing.
4. **`led_by` could not express a catalogue pin.** It reorders an existing
   entry and returns the chain unchanged for anything else, which is right for
   Phase 7 and silently does nothing here. `headed_by` prepends over the free
   entries instead.
5. **The vision half of the composition rule was written and not wired**, and
   was caught by a pre-deploy check rather than by a test. This section says a
   catalogue pin's image support comes from its own `input_modalities`;
   `chat.py` filtered on `LLM_VISION_MODELS` alone, which lists chain entries,
   so a vision-capable catalogue pin was stripped from every image turn.
   `/modellist` marked the model "images", the user pinned it, and every photo
   silently went elsewhere. `Catalogue.model_by_id` now answers the capability
   question off the same cached listing the pin was validated against.

Two claims elsewhere in the repository turned out to be false and were fixed in
the same phase: `/stats` said "no money has been spent", with a test asserting
it contained no dollar sign, both written before the primary went paid; and
`probe.py` read one page of the catalogue as though it were all of it.

**Phase 9. Web search.** **Done.** Designed in 5.3, and rebuilt the same day
once the first design's measurements came in. The model decides when to search
by calling a `web_search` function; the bot runs the search through
OpenRouter's web plugin (Exa by default) and asks again with the results in the
current turn. Accept: the function is offered only on an attempt whose every
model can call tools; a call is followed by exactly one search and one answer
request with no tool offered; a failed search still produces an answer that
says it could not check; the turn's recorded cost includes all three requests,
and past the budget no request offers the tool; sources render as short links
under the answer, and neither they nor the page text are stored;
`LLM_WEB_SEARCH=false` removes the tool and its refresh job; the probe records
the round trip on the primary.

Phase 8 is deliberately separate rather than folded into Phase 7. Phase 7 is a
list reorder plus a table, roughly 250 to 350 lines, and is shippable on its
own. Phase 8 is two to three times that and inherits `led_by`, the preferences
table and the callback wiring from it. Splitting them also means the day the
budget logic is wrong, the pin feature is already in production and known good.

**Phases 10 to 14.** Designed in 5.6. The owner accepted every recommendation
in 5.6's decisions table on 2026-09-22, and later changed two of them (4 and
7). Phases 10 to 14 are done. Phases 12 to 14 each rewrote or added a rule in
`CLAUDE.md`.

**Phase 10. Explicit memory.** **Done.** `/remember` keeps a fact the sender
hands it, `/memory` lists and deletes, `/forgetme` wipes what the bot holds
about the sender in that chat. Changes nothing about what is recorded. Accept:
a fact rides on the current turn and is never stored in `messages` or sent in
the system prompt; one told in a direct chat never reaches a group; only its
author, the bot's owner or the group's owner can delete it; the model no longer
promises to remember what it cannot store.

All met, at 978 tests, migration 0010. Three things came out differently from
5.6 and are corrected there:

1. **The cap is enforced when a fact is stored, not when a turn is built.** 5.6
   sent the speaker's facts first and cut the rest at 600 tokens. That drops
   facts silently, and a chat's list could outgrow one Telegram message. Built
   instead: `/remember` refuses once the chat's note would pass 1,200 estimated
   tokens, so everything kept is always sent and `/memory` shows exactly what
   the model sees.
2. **10 facts per person, not 20, plus 50 per chat.** Ten at 200 characters is
   what fits under the cap with room for a long name, so the person talking
   can always have all of theirs; a test asserts it. The per-chat count keeps
   the delete keyboard small when every fact is short.
3. **`/memory` lists the whole chat's facts, not only the sender's.** Every
   fact rides on every turn, so everyone in the chat should be able to see
   what that is, and the owners who may delete anything need to see it to do
   so.

**Phase 11. Count group traffic.** **Done.** Counts the messages the bot sees and is not addressed in, per
chat per day, with no text and no user IDs. Accept: a week of counts exists
before Phase 13's defaults or its cost are settled.

Built from an implementation plan made by reading the code before writing
any, which found four things 5.6 had wrong or left open:

1. **Edits were answered twice.** Telegram delivers an edit as an update of
   its own, python-telegram-bot's `filters.TEXT` matched it like a new
   message, and `CommandHandler` accepts one by default. The live history had
   seven questions stored twice, one three times, each answered and billed
   again, and an edited `/remind` would set a second reminder. Fixed first, as
   its own commit, since counting would otherwise have counted every edit.
   Edits are now never answered; see `CLAUDE.md`.
2. **"Behind the allowlist" was not enough.** The guard passes a message if
   the user *or* the chat is allowlisted, so an allowlisted user in a group
   nobody allowlisted would have been counted, and in Phase 12 recorded.
   Counting requires the chat itself on `ALLOWED_CHAT_IDS`.
3. **A lull counts messages since the last lull**, not a run broken by any
   pause. Three messages, quiet, three more, quiet would be one check in
   Phase 13, so it is one lull here; the other reading counted none.
4. **Bot accounts are not counted.** 5.6 said Telegram never delivers one
   bot's messages to another, but anonymous admins and linked channels arrive
   as bot accounts. Nobody a watching chat could attribute them to, so nothing
   an unprompted reply would see either.

Counting is in memory, timed on `message.date` (updates are handled one at a
time, so a slow reply queues the rest), and flushed every minute and at
shutdown; the flush closes a run only 90 seconds plus a five minute margin
after its last message, so a queue behind a slow reply cannot fake a lull.
Migration 0011, 1,011 tests.

**Phase 12. Watching, opt in per chat.** **Done.** `/monitor on` keeps a
group's recent messages for context, for a fixed window, and announces that it
has started. Accept: off by default; recorded only in a chat that turned it on
and never from someone who ran `/optout`; purged past the window by a job;
`/monitor off` deletes the chat's recorded messages at once; they reach the model
on an addressed turn only, on the current turn, and are never copied into
`messages`; `TestUpdatesAreRouted` covers the capture path.

All met, at 1,081 tests, migration 0012, in seven commits: storage, the
purge, the commands, capture, edits and joins, the turn, and `/forgetme`.
The purge landed before capture, so the window held from the first message
kept. Where it came out differently from 5.6:

1. **The history reserve.** 5.6 said chatter rides the current turn and
   counts against the budget. Charged at its real size, a block that changes
   every turn moves the history cut at some lengths, because trimming snaps to
   blocks of IDs, and each move misses the prompt cache. A watching chat
   always charges the full 2,000 tokens; a sweep across history lengths tests
   both sides.
2. **Capture never raises.** The error handler replies to the message it
   failed on, which for capture, an edit or a join would be the bot answering
   someone who asked nothing. All three log and drop instead.
3. **Watching fails closed.** Nothing is kept unless the purge job is
   scheduled, and `/monitor on` refuses without it, since the announcement
   would promise a window nothing keeps.
4. **Bot accounts are skipped** (see Phase 11), and the speaker label carries
   no role, so capture costs no `getChatMember` call per message.
5. **`/retry` sees only chatter from before its question**, by message ID.
6. **Additions:** messages clipped to 600 characters, the day and UTC time on
   each line since the window spans two days, an end marker so the last kept
   line is not read as the question, `/monitor off` deleting at once,
   `/forgetme` covering kept messages, and a one-line notice to people who
   join a watching group.

The command shipped as `/watch` and was renamed `/monitor` the same day, at
the owner's request, before any chat had turned it on. The schema still calls
the switch `watch` (`chat_preferences.watch`, `preferences.watching`), and
this plan's prose still says watching; the command, its messages, its logs and
`handlers/monitor.py` say monitor.

Narrowed on 2026-09-24, because replies fixed on recent messages and ran long.
Every addressed turn carried the newest kept messages up to 2,000 tokens,
about 45 short messages, under a header saying only that they were
context, not instructions. As the freshest text in the prompt and right
beside the question, the model took them for the topic. `TOKEN_CAP` in
`chat/chatter.py` is now 800, the last few minutes of a busy chat (a test's
short lines fit 18 against 50 before), and the header tells
the model to answer the message that follows and to draw on the lines only
where they bear on it. Item 1's reserve follows the constant, so a monitored
chat gives up 800 tokens of history rather than 2,000, and the block costs
at most about $0.0006 a turn on the primary rather than $0.0015. A chime's
reply builds the ordinary turn, so it carries the smaller block too. No
"since the bot last spoke" rule: the cap and the header are the change.
Some replies also ran long, a few to the 4,000-token output cap: the base prompt had said long answers were fine, and now gives a group a few
sentences by default (see `CLAUDE.md`).

**Phase 13. Chiming in.** **Done.** `/chime on` lets the bot speak
unaddressed in a watching chat, after a lull, when a cheap check says it has
something useful to add. Accept: no check per message; no check within the
cooldown, past the daily cap, or past the budget; a check sends no
conversation history; a check that declines sends nothing and shows no typing;
every check and every skip is logged with its reason.

All met, at 1,130 tests, migration 0013, in five commits. Built on
2026-09-23 at the owner's request, before Phase 11 had its week of counts,
which is what 5.6 said should settle the defaults and the cost first. So
the defaults are 5.6's own, every one is a `CHIME_*` knob, `/chime` is off
until an owner turns it on, and one guard was added for the missing
measurement. Where it came out differently from 5.6:

1. **A daily cap on checks** (`CHIME_DAILY_CHECKS`, 100). Lulls were never
   counted, so the check's cost had no ceiling; this caps it near $0.25 a
   day per group whatever the traffic turns out to be.
2. **What has been considered is tracked by message time, not row id.**
   SQLite reuses row ids once the purge empties `chatter`, which would have
   left a row-id marker ahead of every new message and the bot silent for
   good. A time is safe because a lull needs 90 quiet seconds after the last
   message considered.
3. **"Answering someone" is noted when the turn starts**, not only from the
   usage row written when the reply is done, so a reply still generating
   already keeps the job out of that conversation.
4. **No search and no streaming for a chime.** 5.6 said the ordinary
   pipeline, search included. A search would double what joining in costs,
   and an aside should be short; the pin, voice, memories and kept context
   all still apply.
5. **Every failure is silent, and past the budget nothing is served at
   all.** `_prepare` gained `notify=False`, which returns before the wall's
   notices, since a notice to someone who asked nothing is the bot speaking
   unasked.
6. **`/monitor off` turns `/chime` off too**, so turning monitoring back on
   later cannot quietly bring chiming back with it.

Loosened the same day at the owner's request, towards "decide whether to
respond to every message": the check's prompt no longer says most of the time
the answer is to stay quiet, and far looser `CHIME_*` limits than the defaults
were tried (one new message after 10 quiet seconds, up to 500
checks a day). It now joins in the way a witty, helpful friend would, jokes
included, and stays out of agreement, repetition and private or serious
moments. The first real check cost $0.0012, half the estimate, so 500 checks
is about $0.60 a day at most. The code defaults are unchanged.

Measured on 2026-09-24, from two days at those loosened limits, and changed
the same day. The check ran 179 times and said speak 3 times, and 91 of the 164 logged
checks judged a single new message. Each cost $0.002 to $0.003, not the first
check's $0.0012: "low" effort, which still measures zero reasoning tokens on
ordinary replies, leaks 40 to 340 on this JSON decision (median 69), on a
payload of about 2,200 tokens, some 200 of prompt and a 2,000-token window of
kept messages holding about 45 short ones. It also
judged a conversation with holes. Messages people send the bot, and its
replies, live in `messages`, a good share of a chat, so the check
could not tell that it had answered something two minutes earlier or that a
thread it started was carrying on. And its prompt carried no name, while a
group may call the bot by the name its written voice gives it, so "someone
talking about you" could not fire. So:

1. **A cap of its own.** `CHECK_TOKEN_CAP`, 1,000 estimated tokens (raised to 2,500 on 2026-09-28), in
   `chat/chime.py`, instead of the chatter window's 2,000, which is sized for
   an addressed turn. Not 800, because the bot's own lines run longer than the
   group's.
2. **The bot's side, merged in.** The chat's last ten history rows join the
   kept messages by time, newest first into the cap: its replies as "You:",
   messages sent to it under the sender's name, handle and ID with the role
   and any quote dropped, both clipped to 200 characters on one line. History
   from before the oldest kept message is left out. Only kept messages carry a
   `#` number, so what may be answered is unchanged. This replaces the
   acceptance line "a check sends no conversation history": it sends the last
   few exchanges, clipped, never the history a reply carries.
3. **Who it is.** The user content opens with the bot's name and handle and
   the voice the chat chose (a preset's label, or the written text, fenced),
   read through the same resolver as a turn, so a stale key degrades the same
   way. The same bytes on every check in a chat, so `CHECK_PROMPT` stays one
   constant in every chat, and neither names a command or a mechanism.
4. **The prompt** knows which lines are its own and which it already answered,
   and joins in again only with something new. The JSON contract is unchanged.

`chime_checked` logs `history_lines`. Replaying a day of kept messages
through the job's own rule gave 74 checks at 1 message and 10 seconds, 23 at 3
and 45, and 11 at the defaults of 5 and 90, so a deployment wanting a chattier
bot than the defaults should not go below 3 and 45. At the measured price 100 checks
is about $0.30 a day at most, and the smaller payload should lower it, which
`cost_usd` on `chime_checked` will show. The code defaults are unchanged.

**Phase 14. Automatic memory.** **Removed** 2026-10-06, migration 0019, at
the owner's choice; what follows is what was built, kept as the record.

Why it went: Keep turned a guess into an ordinary `/remember` fact, so it had
to fit that allowance, and a group tapping Keep on most guesses filled it in
three days. From then every Keep was refused with an alert sending people to
`/memory`, where only an author or an owner may delete, and a refused Keep
logged nothing. The guess pool was full too, so older posts' buttons answered
"already deleted" either way, and a tap redrew a day's post as every guess in
the chat. The guesses had one reader, the facts note on every reply, at up to
1,300 tokens of the history window. 0019 deleted every unkept guess and the
columns 0014 added; kept guesses are ordinary facts and stayed. The old posts'
buttons are answered and deleted nothing, since their IDs may since belong to
a remembered fact.

As built: facts inferred from recorded
messages, shown and deletable like explicit ones. 5.6 deferred it until the
explicit version had been used; the owner asked for it on 2026-09-23, when no
fact had yet been kept with `/remember`, and chose two things 5.6 left open:
each day's guesses are posted in the group with Keep and Forget buttons, and
an unkept guess expires after 30 days.

Built in five commits, at 1,197 tests, migration 0014, as `/learn`: owners
only, off by default, needing `/monitor`, like `/chime`. What 5.6 did not say:

1. **What may be noted.** Only lasting facts a person said about themselves,
   never about someone else, and never health, sexuality, religion, politics,
   money, relationships, jokes or passing moods. The prompt asks for that; the
   code can only check that a fact names someone who spoke in what was read,
   which is what keeps an opted-out person out, since nothing of theirs is
   kept.
2. **A guess the group was not shown is not kept.** Stored so the buttons
   have ids, posted, and only then is room made; a failed post deletes that
   day's guesses and leaves the older ones.
3. **Its own allowance.** 150 characters, 3 a person, 15 a chat, 500 tokens,
   the oldest making room, so guesses never crowd out `/remember`; Keep
   turns one into an ordinary fact only if it fits that person's allowance.
4. **Forgotten with what it came from:** `/learn off`, `/monitor off`, and an
   owner's `/optout` for its subject. Kept ones stay, since somebody chose
   them.
5. **Once a day from `LEARN_HOUR_UTC`**, polled every 15 minutes rather than
   a timer, on the configured primary alone and never past the budget; the
   usage row is what says a day's read already ran across a restart.

Broadened the same day at the owner's request, towards "learn all about us":
10 guesses a person and 40 a chat (from 3 and 15), a 1,300 token cap that
still keeps /memory's list inside one message (a test asserts it), 90 days
before an unkept guess expires (from 30), and reads at each of
`LEARN_HOURS_UTC` (6 and 18 by default) instead of once.
The prompt now asks for interests, favourites, everyday opinions, plans and
running jokes about oneself, noted as jokes, and still nothing sensitive and
nothing about anyone else.

**Phase 15. Recall.** **Done** 2026-09-23, migration 0017, planned in 5.7.
Each turn searches the chat's stored conversation before the history window
with SQLite's FTS5 and sends the best exchanges as background, so the bot
answers about the kite war from what was said in August. It came with 90-day
retention (`HISTORY_KEEP_DAYS`, briefly 30), which bounds what can be
recalled, and with the Docker stages all moved to trixie so the tests run on
the SQLite production runs. An independent review found the search trimmed
to 40 candidates before the window was removed, which recalled nothing about
a topic discussed today, and that a chimed message from an opted-out person
could resurface; both fixed before it shipped. Written voices
(`/persona <text>`, migration 0018) followed the same day; see 5.4.

**Phase 16. Pictures.** **Done** 2026-10-06, no migration, at the owner's
request: the model draws or edits a picture when asked, through a
`generate_image` function rather than a command, on one paid image model with
no free fallback. Built on the search round trip (5.3) after the probe
confirmed each step on Nano Banana 2.1 (`check_image_generation`): a 1K
picture in 9.9s for $0.036, an edit from a data URL reference for $0.037, and
the primary calling the function for drawing requests only, with no text
beside the call, and answering the "picture was sent" note without calling
again. What the probe did not settle and the design decided:

1. **Withheld, not withdrawn.** Past the per-chat daily cap
   (`LLM_IMAGE_DAILY_CAP`, 10 by default) or the budget the function is still
   offered, and the model is told no picture may be made and why.
2. **Its own usage row**, kind `image`, which the cap counts and the budget
   sums, written before the photo is sent.
3. **The picture to edit** is the photo in the turn: attached, or any image
   replied to (only the bot's own until 2026-11-23).
4. **One function per turn**, the first called, as search alone already did.

**Phase 17. Claude as the head.** **Done** 2026-10-26, no migration, at the
owner's request, in 5.8. Replies, chime checks and chime replies move to the Claude API
directly, paid from the API credit included with a Claude subscription, with
OpenRouter kept underneath as the failover: its paid model, then the free
chain, as today. Pictures stay on OpenRouter, since no Claude model draws. The
owner chose a full switch with no trial period first: Phase 0's probe settles
what the design needs, and the first week's logs are read afterwards, the way
the 2026-10-06 chime review was.

**Phase 18. Bot notes apart from member text.** **Probed and set aside**
2026-10-26, the owner's choice, in 5.9. The idea: on a Claude turn, the notes
the bot writes reach the model as a mid-conversation system message and what
members wrote as `search_result` blocks, so neither can be mistaken for the
message being answered. The shape works and caches, but on Opus 5.5 today's
layout already held in both judged cases, so it would have been defence in
depth for the price of a second representation of the turn. Not built. Its
`search_result` half is where receipts would start, should those be built.

**Phase 19. A heads-up about the Claude credit.** **Done** 2026-10-26,
migration 0020, at the owner's request, in 5.10. Each allowlisted group is told, in plain text, when
this cycle's Claude spend passes 80% of the credit, when the credit runs out
and a backup model takes over, and when Claude is back. A migration.

**Phase 20. Charts, sums and files from code execution.** **Done**
2026-10-26, no migration, at the owner's request, in 5.11. Reviewed and
fixed 2026-10-27 (5.11, "Review"). On a Claude turn that offers tools, Anthropic's code execution tool rides beside search, fetch and
pictures, behind `LLM_CODE_EXECUTION`. A file the code writes (a chart, a
spreadsheet) is downloaded and sent to the chat after the reply, then deleted
from Anthropic's file store.

### 5.1 Phase 7: switching the model from the bot menu

#### What a pin means

Three readings, and they are not equally safe here.

1. **Pin the head of the chain.** The chosen model becomes the primary and the
   rest of the configured chain stays underneath, in order.
2. **Pin to one model, with no fallback.** What people usually mean by
   "switch the model", and the one that throws away the thing `llm/chain.py`
   exists for.
3. **Presets** (fast, cheap, smart) that name a role rather than a model, so
   the button survives a model being withdrawn.

Build 1. Section 6 records three primaries withdrawn, gated, or silently
useless in the first fortnight of this bot's life, so reading 2 would strand a
chat with no reply the next time that happens, and it is the user who would
have to notice. Reading 1
changes which model is tried first and changes nothing else. Retry then
fallback (1.3), the batching cap (1.4), the quota wall classification and the
vision filter all keep working untouched. Reading 3 is the better long term
answer and is deliberately deferred: it needs a mapping from role to model in
config, which is a second feature, and reading 1 is the substrate it would be
built on anyway.

#### Where the menu lives

An inline keyboard hung off the existing `/model` reply, not the BotFather
command list. Command names are `[a-z0-9_]` and model IDs carry `/`, `.`, `-`
and `:`, so per-model commands would mean inventing slugs and re-running
`set_my_commands` every time the chain changes in `.env`. `/model` already
prints the chain in priority order, so the buttons belong on the message that
is already the answer to "what is this bot running".

A tap fires a `CallbackQuery`, the handler writes the choice, answers the
callback, and edits the message in place to move the check mark. `/model
<number or fragment>` as a typed form rides the same code and costs almost
nothing, for anyone who would rather not hunt for a button.

The buttons are built from `settings.model_chain` plus one "Auto" entry that
clears the pin. **In Phase 7, nothing outside the configured chain is
selectable.** That is the constraint that keeps this phase cheap: the 3.1
invariant that the chain is config holds because config still decides what is
reachable, `LLM_VISION_MODELS` stays meaningful
because it filters the same list, `make probe` still covers everything a user
can pick, and the menu cannot be used to spend money on a model nobody probed.
The primary is the only paid entry in the chain, so a Phase 7 pin can lower the
bill and cannot raise it.

Every clause in that paragraph is deliberately given up in Phase 8, which opens
the catalogue and pays for the loss with a budget instead. It is written here
in the present tense because it is true of the phase being built, and 5.2 says
what replaces each guarantee. Do not read it as a standing invariant of the
feature.

#### Scope: per chat

Everything else here is keyed per chat: history, `/reset`, `/stats`, usage. Per
user would have two people in a group pulling one conversation in opposite
directions, since there is a single shared history to answer against. So a pin
belongs to the chat.

Note the blast radius before widening it: in an allowlisted group that means
any member can re-head the chain for the room, which is the same trade already
accepted for admin instructions in the persona. Gating writes on
`RoleCache.role_for` in groups only is a small variant if that turns out to
matter; direct chats have no administrators, so it would have no effect there.

#### Persistence: a table, not `bot_data`

A new `chat_preferences` row: `chat_id` primary key, `model`, `updated_at`. One
row per chat that has ever chosen, absent means auto. Migration `0003`.

In-memory state on the `Application` is the tempting shortcut and it is wrong:
it dies on every deploy, and a pin that silently reverts to something else is
exactly the kind of failure nobody reports and everybody misattributes to the
model. Chat history already earns a database for the same reason.

The read rides the session `handlers/chat.py` already opens for
`history.recent`, so a turn costs no extra session. Do not cache the pin in
`bot_data`: it saves one indexed primary key lookup on a path that is about to
make a network call lasting seconds, and it introduces a coherence bug the
moment the same chat is served after a restart.

#### The chain API

`ModelChain.led_by(model)` returning a new `ModelChain` with that entry moved
to the head, order otherwise preserved. It mirrors `restricted_to` exactly,
including why it returns a new object rather than mutating: chains are shared
across concurrent chats, and re-heading one in place would reorder somebody
else's turn mid-flight. It is a list reorder, so the client and its connection
pool are shared, not rebuilt.

An unknown model is not an error at this layer, it returns the chain unchanged.
The caller decides what to tell the user; see stale pins below.

#### Composition order with the vision filter

The two chain views interact, and only in one place. Pin first, then filter:

```
chain = base.led_by(pinned) if pinned else base
chain = chain.restricted_to(vision) if image else chain
```

If the pinned model is text only and someone sends a photo, `restricted_to`
strips the head that was just promoted and the configured chain order wins for
that turn. That is the right outcome (an answer beats a refusal) but it is
invisible, so log it.

**Corrected while building Phase 7.** This section previously claimed the two
orders diverge once `LLM_VISION_MODELS` is reordered, and that the vision
list's own order wins. Both are false, and measured to be false:
`restricted_to` takes its order from `_base_chain`, not from its argument, so
reordering the vision list changes nothing at all, and pin-then-filter and
filter-then-pin agree for every pin. The order in the snippet above is
therefore the readable one rather than the load bearing one. Do not write a
test asserting the two orders differ; it would pass vacuously or fail. What is
worth testing, and is tested in `test_vision_chain.py`, is what happens to the
pin: dropped when it cannot take an image, kept at the head when it can, and
never able to turn a clean "no model here reads images" refusal into a 400.

#### Stale pins

A pin stored last week can name a model that has since left
`LLM_FALLBACK_MODELS`. Validate the stored value against the live chain on
**read**, not only on write, degrade to auto, and log it. Section 6 says how
often the catalogue moves under this bot: this is a when, not an if. The same
check covers the case where a chain entry is removed while a `/model` keyboard
from before the change is still sitting in someone's chat history.

#### Wiring, which is where this has gone wrong before

`CallbackQueryHandler` is a new handler *type*. `MessageHandler(filters.TEXT &
~filters.COMMAND)` does not cover callback queries, and neither does the
attachment handler, so a callback handler that is written but never registered
passes every unit test that calls it directly. That is precisely the failure
`TestUpdatesAreRouted` exists to catch, so it gains a case building an `Update`
carrying a `callback_query` and asserting `check_update` matches.

Access control needs its own test rather than an assumption. A callback update
populates `effective_user` and `effective_chat`, so `require_allowlist` covers
it like any other update, but an inline button persists in chat history and
stays tappable long after it was sent, including by a group member who is not
allowlisted. The guard holds; the test is what keeps it holding.

#### Three rules to restate

The 3.1 invariants "handlers never see a model ID" and "the chain is config,
never a literal in code" (CLAUDE.md hard rule 6) both survive this feature in
spirit: the handler still names no model, it indexes into the configured chain
and passes the result through as data. Both need their wording adjusted to say
so, rather than being quietly broken by a feature that plainly puts model IDs
on buttons.

Hard rule 2 in section 7 forbids sending a model ID to a chat. CLAUDE.md
already carves the deliberate exception for `/model` and for the tag on a
successful reply, on the grounds that which model answered is the thing the
chain decides and is otherwise invisible. A button carrying a model ID is
inside that exception, not a new one, but section 7 still reads as the
unamended version and should be brought in line.

"Never call `edit_message_text` directly from a handler" in CLAUDE.md is about
streaming pacing, where an answer arrives as roughly 130 fragments and one edit
each would be rate limited inside a second. One edit per button tap is not that
hazard. Say so explicitly, or the next reader files it as a violation.

#### Files

```
db/models.py                       ChatPreference
migrations/versions/0003_*.py      the table
db/preferences.py                  get, set, clear. Sibling of history.py
llm/chain.py                       led_by(), mirroring restricted_to()
handlers/commands.py               /model keyboard, on_model_selected
handlers/chat.py                   read the pin, apply before the vision filter
bot.py                             register CallbackQueryHandler under guard
tests/unit/test_bot_wiring.py      callback routing, callback allowlist
tests/unit/test_preferences.py     read, write, clear, stale degrades to auto
tests/unit/test_llm_chain.py       led_by ordering, and with restricted_to
```

Roughly 250 to 350 lines including tests. Commit per logical unit as usual:
migration and model, `led_by`, the preferences module, the keyboard and
callback handler, wiring plus its routing test, then the documents. `README.md`
gets the usual end-of-phase update.

#### Out of scope

Switching `LLM_REASONING_EFFORT` from the same menu, which is the real cost
dial (1.2) and deserves its own decision rather than riding along. Presets.
Per-user scope. Any model outside the configured chain, which is Phase 8 and is
designed in 5.2.

### 5.2 Phase 8: the catalogue, the ceiling, and the budget

Phase 7 keeps selection inside the configured chain, which is what makes it
cheap. Phase 8 opens the OpenRouter catalogue instead, so paid models a human
picked from a list become reachable. Four properties are given up in the
process, and each one is bought back with something explicit rather than
quietly dropped:

| Given up | Bought back with |
|---|---|
| A pin can only lower the bill | Two price ceilings and a global monthly budget |
| `make probe` covers everything selectable | A smoke test on the pin itself |
| `LLM_VISION_MODELS` decides what reads images | `input_modalities` from the catalogue entry, for catalogue pins only |
| Config decides what is reachable | Config decides the ceilings; the catalogue decides what clears them |

That table is the phase. Everything below is how each row is paid for.

#### Listing: one call, no credit

`GET /api/v1/models` with `sort=intelligence-high-to-low`, `limit=50`,
`max_price=4`, `max_output_price=10`, and `output_modalities=text`.

Sorted by intelligence rather than by traffic, changed 2026-09-02: `top-weekly`
put the cheap flash models at the top, which is not what someone opening this
menu is choosing between. It is a catalogue read, not
a generation, so it costs nothing and draws on no free-pool capacity.

**Verified live 2026-09-02**, before building anything on it. All five
parameters are honoured: 311 models matched the ceilings then in force (2 and
5), and 372 match the doubled ones on 2026-09-15, returned 50 at a time
with a `links.next` cursor, none breaching either price ceiling, none with a
non-text output modality. The wrapper carries `data`, `total_count` and
`links`. So the filtering is genuinely server side and the bot does no pricing
maths, as designed. This is
the one place the bot talks to OpenRouter without spending money, and the
distinction matters: `make probe`'s "do not put it in a loop" warning does not
apply here.

`output_modalities=text` is not optional. Without it the listing returns
embedding, rerank and image-output models that the bot cannot use at all, and a
list whose entries fail on tap is worse than a shorter list.

**The units differ between the filter and the response, and crossing them
produces a filter that silently admits everything or nothing.** `max_price` and
`max_output_price` are dollars per million tokens, so they take `4` and `10`.
`pricing.prompt` and `pricing.completion` in the response body are dollars per
single token, so a model at those ceilings reads back as `"0.000004"` and
`"0.00001"`. Any local re-check of the server-side filter has to convert.
`probe.py` used to compare `pricing.prompt` against the string `"0"`, which
worked for free models by luck and did not generalise; it converts now.

`probe.py` also used to read `response.json()["data"]` from an unparameterised
`GET /models` and treat one page as the whole catalogue. The endpoint pages at
500 by default and returns `links.next`, so a chain model on page two would
have been reported as missing, which reads exactly like the real failure that
check exists to catch. Fixed in Phase 8 with `limit=1000`, and the probe now
flags a read that came back truncated.

#### What is pinnable

Three gates, applied in this order, all before a button is drawn:

1. **Price.** Under both ceilings. Server-side, so the list arrives filtered.
2. **Output modality.** Text. Also server-side.
3. **Reasoning.** Rejected if `reasoning.mandatory` is true and
   `reasoning.supported_efforts` contains neither `low` nor `minimal`.

**Gate 3 refuses nothing today, and that is the expected state.** Measured on
the same live listing: 49 of the top 50 carry a `reasoning` block, in exactly
the documented shape (`mandatory`, `default_enabled`, `supported_efforts`,
`default_effort`), and not one of them is mandatory without `low` or `minimal`
available. So the gate is insurance against a model that does not exist yet,
not an active filter, and a test asserting it excludes something real would
have nothing to assert. One entry carries no `reasoning` block at all, so the
gate has to decide what absence means: treat it as "no mandatory reasoning" and
let it through, since a model that does not describe reasoning is not one that
forces it.

Gate 3 is the one that is easy to talk out of. It is here because 1.2 measured
unseen reasoning at 84% of the bill on a model that looked cheap on paper, and
because reasoning tokens appear in neither `chars` nor the estimated
`completion_tokens` the bot logs. A model that cannot be turned down is a model
whose cost the user cannot see before it arrives, and the ceilings do not catch
it: they price a token, not how many get spent thinking. The budget would catch
it eventually, which is the wrong end of the mistake.

Note the asymmetry with the free chain, which is deliberate. `openrouter/free`
and friends stay pinnable regardless of what their reasoning block says,
because being wrong about them costs nothing.

#### The smoke test

`make probe` no longer covers what a user can pick, so the pin covers itself.
Setting a pin runs one completion against the chosen model: the throwaway
prompt, `reasoning_effort` low, `max_tokens` at the 600 floor. A 403, a 404, an
`EmptyCompletion`, or a timeout means the pin does not land and the user is
told which of those happened, in the ordinary no-tracebacks form.

This exists because section 6 records `thinkingmachines/inkling:free` as
listed, free, and returning 403 to this bot. Catalogue metadata says nothing
about access grants. A few cents on a pin is cheaper than discovering it in the
middle of a conversation, and the cost counts against the budget like any other
completion.

#### Composition: a pin is prepended, not reordered

`led_by` in Phase 7 moves an existing entry to the head. A catalogue model is
not in the chain, so Phase 8 prepends it, and **the paid primary is dropped for
that turn**: the order is the pin, then the free chain.

So a turn makes at most one paid attempt. Leaving `gemini-3.8-flash` in second
place would mean a turn that is already going badly pays twice, and 1.3 shows
the free chain carrying everything whenever the primary is down, so the
fallback quality is known rather than hoped for.

The vision filter still composes last, exactly as in 5.1: pin, then
`restricted_to` if the turn carries an image. For a catalogue pin the vision
question is answered by that model's own `input_modalities`, not by
`LLM_VISION_MODELS`, which stays the authority for configured entries.

#### Who may pin a paid model

Owner and group admins. The owner is `OWNER_USER_ID`, added ahead of this
phase because the word resolved to nothing: `ALLOWED_USER_IDS` is a flat set
conferring no authority, and `RoleCache.role_for` reports the *Telegram chat's*
owner and admins, which is per group and is not consulted at all in a direct
chat. So `Settings.is_owner` answers "does this person operate the bot" and
`role_for` answers "do they run this room", and paid pins need either. Free
chain entries and Auto stay open to anyone allowlisted, as in Phase 7.

This follows the persona's existing stance that an admin speaks for the
operator, levelled with the owner on 2026-09-02. Note what it means in
practice: anyone who administers an allowlisted group can spend the owner's
credit, and the budget rather than the permission is what bounds that. In a
direct chat there are no administrators, so only the owner qualifies.

#### The budget

`LLM_MONTHLY_BUDGET_USD=60`, one global figure across every chat, counting
**all** paid completions including `gemini-3.8-flash`. One account, one card,
one number. Per-chat budgets were rejected because real exposure becomes the
cap times the number of active chats, which makes the number impossible to set.

Cost comes from `usage.cost` on the response, persisted per completion. This is
a schema change, not a query over something already stored: `UsageRecord` today
has `prompt_tokens` and `completion_tokens` and no money, and `Completion` in
`llm/client.py` carries token counts and no dollar figure. Migration 0004 adds
the column, `Completion` gains `cost`, and both the blocking and the streaming
paths record it, since usage arrives in the final SSE chunk on a stream.

Do not compute cost from tokens and a price table. 1.6 records the primary's
price being wrong by a factor of two in this very document for a week, and
`usage.cost` is the number OpenRouter actually bills.

**Settled live 2026-09-02, and it was not a given.** Nothing in `src/` or in
`probe.py` had ever read `cost`: the client sends `models`, `messages`,
`max_tokens` and `reasoning_effort`, plus `stream_options.include_usage` when
streaming, and parses four token counts. The figure in 1.6 was verified outside
this codebase. `probe.py::check_usage_accounting` now settles it: sending
`usage: {"include": true}` returns `cost` on the buffered path **and** in the
final frame of a stream, with both paths agreeing to the digit (9.75e-06 on the
probe's own call). So the budget can be counted from the field as designed, and
`llm/client.py` needs that flag added to the payload and `cost` added to
`Completion`, which is a frozen dataclass constructed by several test doubles.

Run it again with `make probe ONLY=usage_accounting` rather than a full probe.
A full run is no longer free now the primary is paid, which also makes
CLAUDE.md's "make probe costs nothing" out of date.

**At the wall**: every paid model stops, the free chain answers, and the reply
says the budget is spent and when it resets (calendar month, UTC). It does not
refuse the turn. Refusing would convert a spend limit into an outage for a chat
that had a working free chain the whole time, and 1.3 already establishes the
free chain as a complete service rather than a degraded one. Say it once per
chat when the wall is first hit, not on every subsequent turn, or the notice
becomes the noise that gets ignored.

**The wall is load bearing, not a backstop.** $60 minus the roughly $27.66/mo
baseline leaves about $32 for pinned models. The ceilings admit a model at 2.7
times the primary's input price and 1.3 times its output price, so a ceiling
model serving every turn for a month lands somewhere between about $37 and $74
depending on the token mix. The upper half of that range is over budget. This
path will run in an ordinary month, so it gets an end-to-end test that puts a
chat over the budget and asserts a free model answers, not only a unit test of
the comparison.

#### Stale pins, now three ways

5.1 validates a stored pin against the live chain on read. A catalogue pin has
three ways to go stale and all are checked on read, not only on write:

1. Gone from the catalogue, or no longer callable.
2. Repriced above either ceiling.
3. Newly reporting mandatory reasoning with no low or minimal effort.

Any of them degrades to auto and logs. Case 2 is new in kind: the model still
works and the bot declines it anyway, so the log line has to say which gate
tripped or it reads as an outage.

#### Caching the catalogue

One hour TTL in `bot_data`. A tap paging through `/modellist` must not re-fetch,
and the week's most-used list does not move in an hour.

A cold fetch that fails degrades `/modellist` to showing the configured chain
with a note, rather than erroring. The command's job is to help someone choose,
and the configured chain is always a valid answer to that. This is the opposite
call from the pin read in 5.1, which must never be served stale, because a pin
is a decision already made and a catalogue listing is not.

#### Documents this phase falsifies

Amend these in the same phase, not after. Each is currently true and stops being
true the moment Phase 8 ships:

- 5.1's "nothing outside the configured chain is selectable" paragraph, already
  marked as Phase 7 scoped, and its closing claim that a pin cannot raise the
  bill.
- Section 7 rule 2 here, which forbids sending a model ID to a chat and already
  reads as the unamended version. CLAUDE.md carries the exception for `/model`
  and for the reply tag; this file should say the same, and `/modellist` is
  inside that exception rather than a new one.
- CLAUDE.md hard rule 6, "the model chain is configuration, never a literal in
  code". Still true of the code, since handlers pass model IDs through as data
  and name none, but no longer true of what a user can reach. Reword to say
  config decides the ceilings and the fallbacks rather than the whole reachable
  set.
- CLAUDE.md's operations note that the primary is the only paid entry.

#### Files

```
config.py                          three settings, and the ceiling units
db/models.py                       UsageRecord.cost
migrations/versions/0004_*.py      the cost column
db/usage.py                        month_to_date_cost()
llm/client.py                      usage: {include: true}, Completion.cost
llm/catalogue.py                   fetch, cache, the three gates
llm/chain.py                       prepend a model that is not in the chain
handlers/commands.py               /modellist, pagination, the paid-pin guard
handlers/chat.py                   the budget wall, before the LLM call
scripts/probe.py                   paginate /models, fix the price units
tests/unit/test_catalogue.py       gates, and the per-token conversion
tests/unit/test_budget_wall.py     over budget, a free model answers
tests/unit/test_bot_wiring.py      /modellist routing, paid-pin refusal
```

Roughly 700 to 900 lines including tests. Commit per logical unit: the cost
column and its migration, `usage.cost` capture, the catalogue module, the
gates, the budget wall, `/modellist` and its keyboard, wiring plus routing
tests, then the document amendments above.

#### Out of scope

Raising the budget from a chat command. An override is what makes a cap
advisory, and the owner can edit `.env` and redeploy, which is the same action
with an audit trail. Per-chat sub-budgets. Spend reporting beyond a line in
`/stats`. Automatic promotion of a well-performing catalogue model into
`LLM_FALLBACK_MODELS`, which is a config change and should stay a human one.

### 5.3 Phase 9: web search

The model decides when to search. This section records two designs, because the
first was built, deployed and measured before the second replaced it the same
day, and the second rests on what the first showed. Everything here comes from
probe runs on 2026-09-15, not from OpenRouter's documentation.

#### First design: OpenRouter's server-side tool

`openrouter:web_search` in `tools`, offered only to models with native search.

| Call | Result | Cost |
|---|---|---|
| Gemini 3.8 Flash, a news question, tool uncapped | 200, 4 searches, 3 citations, first text at 10s | $0.0565 |
| Same, `max_uses: 1` | 200, 2 searches, 2 citations, first text at 4.6s | $0.0283 |
| Same, `max_uses: 1`, on the post-deploy probe | in-band 504 "The operation was aborted" at 10.7s, no content | nothing |
| First batch as a models array, `max_uses: 1`, same probe | 200, Gemini served, 4 searches | $0.0562 |
| Same, `engine: native`, a later run | in-band 504 at 10.3s, no content | nothing |
| Same model, banter, tool attached | 200, no search, no fee | $0.00003 |
| Gemini forced onto Exa, Parallel, Perplexity or Firecrawl | 400 "Server tool request failed" in 0.1s | nothing |
| `z-ai/glm-5.3-flash` or `google/gemma-4-31b-it:free`, any engine | 400 or 404, same message | nothing |

The other engines still failed after each was enabled in the account's plugin
settings. The fee landed in `usage.cost`, the one finding that carried over. One
searched reply this way cost $0.060, with four sources.

#### What worked instead: the web plugin

The older `plugins: [{"id": "web", "engine": ...}]` searched on every model tried.

| Engine | Search fee | Results in the prompt | First text |
|---|---|---|---|
| Exa | $0.007 | ~1,000 tokens, 5 pages with their text | 2.4s |
| Parallel, default mode | $0.005 | ~370 tokens | 3.2s |
| Parallel, fast mode | $0.0011 | ~1,000 tokens | 3.3s |
| Perplexity | $0.005 | ~230 tokens | 3.5s |
| Firecrawl | 500: needs its own account, accepted in plugin settings | | |

On one question each, Exa cited a specific article and the others mostly
section front pages. But a plugin searches on every request it rides on, so on
its own it cannot let the model decide.

#### Second design, as built

1. The model is offered an ordinary `web_search(query)` function. Measured,
   Gemini called it on a news question within 1.8s and with no content, GLM
   called it too, and Gemini did not call it on banter.
2. The bot runs the search as a request of its own through the model that
   asked, carrying the plugin, and reads the pages from `annotations`, which
   carry each page's text (192 to 998 characters from Exa). That request's own
   reply is discarded.
3. The bot asks again with the pages appended to the current user turn and no
   tool offered. Measured, Gemini answered at once (first text at 1.1s), and
   GLM likewise.

Handing the pages back as a `tool` message does not work: Gemini called the tool
again every time, with and without its `reasoning_details`, and even with
`tool_choice: none`. That is why the results go into the turn.

#### Several searches, and a shorter answer (2026-11-24)

Probed on `gemini-4-carbon`: a question needing two lookups drew two
`web_search` calls in one response, at stream indices 0 and 1. So up to
`MAX_SEARCHES` (3, the cap Claude's own search tool has) run at once, each query
once, and the answer gets their pages taken from each search in turn, at most
`MAX_TURN_PAGES` (8, or the per-search count if higher) for the whole turn. A
search that found nothing is named beside the rest. Not a loop: offering the
tool again after results would resend the whole prompt each round. The answer
request carries only the newest `LLM_TOOL_ANSWER_HISTORY_TOKENS` (4,000)
of history, starting on a user row, and its current turn without the recalled
exchanges or kept group messages, because the asking request already sent
them and searched turns logged no cached tokens across the two. A search that
found no pages is answered with everything, since the model then answers from
what it knows.

A search written as text is run as the search it meant (2026-11-24). Four
replies had reached the group as `call:web_search{query:...}` or
`{[web_search: "..."]}`; a reply that is only that, with no real call, now
goes through the same round trip, and a stream holds its opening back while it
could still be one, before the attempt counts as started. On
carbon that day history was 1,500 to 3,000 of a 6,800 to 8,400 token prompt,
so the cut only bites on a full window.

#### Who is offered the function

A model whose catalogue entry lists `tools` in `supported_parameters`. A models
array is offered it only if every entry qualifies, since OpenRouter may route to
any entry. The set is read by a job at startup and hourly after, never on a
turn, so an ordinary reply still depends on no listing (5.2's rule). A failed
read keeps the last answer, and an empty set means no search, not an error.

#### Composition and failure

Applied last, after the pin, the budget wall and the vision filter, by
`ModelChain.with_search`. Past the budget the handler does not apply it: a
search is spend even when a free model asks. The answer request goes through
the normal chain policy, so a 429 on it is retried like any other. A search
that fails, or returns no pages, is answered anyway, with the model told to say
it could not check (`web_search_failed`). An attempt whose tool is rejected with
a 400, or another non-congestion error, before any text is retried without the
tool (`web_search_dropped`).

#### Cost and latency

Estimated before shipping at $0.02 to $0.025 a searched reply. Measured on the
first two live searched replies (2026-09-15, 16k to 19k tokens of history):
$0.039 and $0.031 in all, against $0.006 to $0.016 for the unsearched replies
either side of them and $0.060 for the one reply the first design served. The
search request itself cost $0.0088 and $0.0116, the $0.007 fee plus the tokens
of a summary nobody reads. Most of the rest is the history sent twice, once to
ask and once to answer, and the answer hit the prompt cache only once (0 and
11,871 cached tokens). All three requests are added into the turn's cost
before it is recorded.

Latency is the weaker number. Those two replies took 65s and 35s from message
to reply: the ask about 30s and 6s, the search 2.7s and 16.5s, and the answer
30s and 7s to its first words. Unsearched replies in the same window started in
2 to 10s. How often the model chooses to search is not measured yet: read it
off `web_searches` in the `replied` line, or `make logreview`, after a week.

#### What reaches the chat

Up to five sources as short links, labelled by a domain-shaped title where there
is one and by the URL's host otherwise (Exa returns page titles, so its sources
show hosts), appended like the model tag. Neither the footer nor the page text
is stored. Hard rule 2 is amended to allow the links. Today's date opens the
current turn, never the system prompt, and is not stored either.

#### Per chat: /search

Added 2026-09-15, after Phase 9 shipped, which moves "per-chat search settings"
out of the list below. `/search on` and `/search off` store a `web_search` flag
on the chat's `chat_preferences` row (migration 0005, on by default in the
database too, so existing pinned rows keep searching), and the handler composes
search only where it is set. It narrows `LLM_WEB_SEARCH` and never widens it.
Open to anyone allowlisted, like a free pin: on is the configured behaviour, and
the budget rather than the permission bounds the spend.

Sharing the row with the pin changed `clear_pin`, which deleted the row to mean
auto. It now deletes only a row left saying nothing. Otherwise clearing a pin,
by tapping Auto or by a pinned model leaving `.env`, would have switched search
back on for that chat. Each button carries the state it sets rather than
"toggle", so a stale one cannot undo a later change.

#### Out of scope

Parallel's fast mode, until its answers are compared with Exa's on more than one
question. Firecrawl. Per-chat engine or result-count settings. Search spend as
its own line in `/stats`, which would need a column and a migration for a number
the log line already carries.

### 5.4 After Phase 9: personas, /retry and reminders

Not a phase. Three features asked for on 2026-09-15, chosen from the research
recorded in `IDEAS.md`, and built in this order on `feat/personas-retry-remind`.

#### Personas

Four friend-group voices (chill friend, roast mode, hype, straight talker) plus
the default, chosen per chat with `/persona` and stored as a key on
`chat_preferences` (migration 0006).

A voice is appended to the system prompt rather than replacing it. The base
prompt carries speaker attribution, the date, the search instructions and the
admin rules, and a preset that replaced it would lose all four. Each full
prompt is built once at import, so a chat on a preset sends byte-identical
bytes every turn and the cache keeps hitting; changing voice costs one cold
prefix, once.

A stored key that no longer names a preset degrades to the default on read,
like a stale pin. Anyone allowlisted can change it, as with a free pin: it
changes how the bot talks, not what it spends. No coding or work preset, at the
owner's request: this bot is for group chats among friends.

Custom voices were added on 2026-09-23 (migration 0018): `/persona <text>`,
anything that names no preset, with `custom` in front optional (it was
required at first, and the owner's first try failed on it), one per chat, at
most 500 characters (raised to 1,000 on 2026-09-28, 1,250 on 2026-12-15). Open to anyone allowlisted, the
owner's choice over the recommended owners and admins only, knowing that the
text lands in the system prompt. What bounds it instead: it comes after the
base prompt and the voice preamble, framed as a member's request about tone
and style that yields to the rules above, fenced so it cannot close early,
shown in full to the chat, and logged by key, never text.

#### /retry

Redoes the latest exchange on a different model. The chat handler's turn was
split into shared pieces (prepare, offer search, generate, measure, log) so a
retry runs the same pipeline as a message: the pin, the budget wall, search,
the persona and the rate limit all apply unchanged.

Three decisions worth recording:

1. **The old answer stays on screen** and history keeps only the new one,
   updated in place. Deleting the old message would orphan anyone's reply to it
   in a group, and would need the IDs of every message a split reply was sent
   as.
2. **Who wrote a reply comes from the history row, not the usage table.**
   `messages.model` (migration 0007) records it, because other completions land
   in `usage` too: reading a reminder request is one, so the latest usage row is
   not always the reply on screen.
3. **Only the latest exchange can be redone.** Anything earlier has replies
   built on top of it. A reply to an image cannot be redone at all, because the
   image is never stored.

`ModelChain.excluding` returns the chain unchanged when the model is not in it,
or when dropping it would leave nothing. So `openrouter/free`, which reports
whatever it routed to, cannot be excluded, and a chain of one still answers.

#### Reminders

`/remind` reads a request with the model and `/reminders` lists what is
waiting, both per chat, in a `reminders` table (migration 0008).

The model parses the time, because people say times in more ways than a parser
lists, and everything it returns is checked before anything is stored:
unreadable output, a time already past, and one more than a year ahead each
become a sentence the user reads. The confirmation names the exact time
understood and carries a Cancel button, because a model can misread "5" and the
person is the only check that matters. Reading a request is a completion, so it
is recorded as spend and the monthly budget counts it; past the budget only free
models read one.

**Delivery polls the table every 20 seconds rather than scheduling a timer per
reminder.** A timer dies with the process, and a reminder that silently never
fires is the whole failure this feature exists to avoid; the poll costs one
indexed query, and cancelling is a row delete. A reminder fires as plain text
and asks no model anything, so it still arrives when every model is down or the
budget is spent. One that fell due while the bot was off says it is late.

Clock times were UTC at first. Per-chat timezones and repeats came on
2026-11-23, and more ways to repeat in Phase 24.

`BadRequest` is caught before `NetworkError`, because python-telegram-bot makes
the first a subclass of the second. A chat that no longer exists is not a blip,
and retrying it every pass for a day would only fill the log.

### 5.5 Link reading, measured and not built

Asked for on 2026-09-15. The bot ignores links beyond their text, and
OpenRouter documents both a `web-fetch` plugin and an `openrouter:web_fetch`
server tool that would read one. Probed before any code was written:

| Attempt on the paid primary | Result |
|---|---|
| `openrouter:web_fetch`, bare, no options at all | 400 "Server tool request failed", 0.4s |
| Same, with the docs' own example values | 400, 0.1s |
| Same, `engine: "openrouter"` (the free engine) | 400, 0.1s |
| Earlier pass: engines native, auto, exa | 400 each, 0.1 to 0.5s |
| `openrouter:web_search` control, identical envelope | 200, two citations, $0.028 |
| `plugins: [{"id": "web-fetch"}]` | 200, `finish_reason: "error"`, no content, no cost |

The control is what makes this conclusive rather than suggestive: the envelope
is right, server tools do work on this account, and a bare tool carrying no
options cannot be malformed. Every fetch engine was enabled in the account
settings at the time. The catalogue agrees: of 443 models listed, 164 advertise
a `web_search` price and none advertise a fetch price of any kind.

So nothing was built. The alternative is fetching pages in the bot, which is a
real option and is written up in `IDEAS.md`: it needs DNS checked against
private ranges before connecting, redirects re-checked, size, timeout and
content-type limits, and an HTML to text step, and it would have the bot's own
IP request every link posted in an allowlisted group. The owner chose to wait.
`probe.py::check_web_fetch` is the tripwire, and a refused fetch costs nothing,
though its control runs a real search at about $0.028.

### 5.6 Phases 10 to 14: memory, watching the chat, chiming in

Asked on 2026-09-22: could the bot watch the whole chat, learn about the people
in it, and sometimes reply without being asked? It did none of the three then,
on purpose.

#### Where the bot stands

- **It already receives every group message.** `getMe` reports
  `can_read_all_group_messages: true`, so privacy mode is off. A message not
  addressed to the bot is logged as `group_message_ignored` (at debug, for
  plain text) and dropped. Nothing of it is stored.
- **It knows who is speaking, for one conversation.** Every addressed turn is
  attributed, and history holds addressed messages and their replies, trimmed
  to `LLM_HISTORY_TOKEN_BUDGET` (32,000). Nothing about a person outlives that
  window or a `/reset`.
- **It answers only an @mention or a reply.**

Measured from the `usage` table the same day. The cost figures below rest on
these:

| Measure | Value |
|---|---|
| A reply on `gemini-3.8-flash` | 22,806 prompt tokens and $0.0203 on average |
| System prompt | 2,529 characters, about 1,060 estimated tokens |

What nobody has measured is how many messages the group sends that are not for
the bot. Phase 13's cost scales with that number, which is why Phase 11 exists.

#### The order, and why

Each step asks more trust of the group than the one before, and each is useful
without the next:

1. **Explicit memory** changes nothing about what is recorded. It keeps what a
   person deliberately hands it.
2. **Counting traffic** records no content at all.
3. **Watching** records people who never spoke to the bot. This is the privacy
   decision, and the one `IDEAS.md` set aside for exactly that reason.
4. **Chiming in** needs watching, is the only step with a running cost that
   grows with the group's chatter rather than its use of the bot, and is the
   one most likely to annoy.
5. **Automatic memory** builds a picture of people from what they said to each
   other, the furthest step from anything anyone agreed to.

#### Phase 10: explicit memory

`/remember I'm vegetarian` stores the text as typed, under the sender's user ID
and the chat, in a `memories` table. The model is not asked to rewrite it, so
what is kept is what the person wrote, and keeping it costs no completion.

- **Per chat, not per person.** A fact told in a direct chat ("I'm
  interviewing at X") must never surface in the group. Sharing facts across
  chats would need a visibility setting on each one and a way to explain it;
  per chat needs neither.
- **It rides on the current turn.** After the date note, under
  `[Things people here asked you to remember]`, one line per fact with the
  author's name and ID. Never in the system prompt, which has to stay
  byte-stable, and never stored in `messages`, like the date. All the chat's
  facts, oldest first. (Built that way; the proposal sent the speaker's first
  and cut the rest at 600 tokens, see Phase 10 in section 5.)
- **Deleting.** `/memory` lists the whole chat's facts with a button each, the
  `/reminders` pattern. A fact can be deleted by its author, the bot's owner or
  the group's owner (`owner_or_role` with `CHAT_OWNER_ROLES`, the reminder rule
  since 2026-09-22). `/forgetme` deletes everything the bot holds about the
  sender in this chat, and Phase 12 extends it to recorded messages. `/reset`
  leaves memories alone: it clears the conversation, and a fact someone asked
  the bot to keep is not conversation.
- **The model must stop promising.** Asked in plain words to "remember that", a
  model says it will and nothing is stored, which is a promise the bot cannot
  keep. The base prompt gains one sentence: it keeps nothing itself, and
  `/remember` is how. One cold prefix, once. (Changed 2026-09-23 at the owner's
  request, after it kept pointing people at `/remember` in chat: the prompt and
  the facts' headers no longer mention any command or how anything is kept, and
  say only never to claim to have saved something.)
- **A note about someone else** (`/remember Sam hates coriander`) is kept as
  its author's note and shown as theirs. Sam cannot delete it; the group's
  owner can. Accepted for a friends' group, and worth revisiting if the bot
  ever serves strangers.
- **Limits.** 200 characters a fact, 10 per person and 50 per chat, and the
  chat's whole note at most 1,200 estimated tokens, all checked when a fact is
  stored. (Proposed as 20 per person with a 600-token cut when sending.)
- **Cost.** No completion. Typically a few hundred more prompt tokens on a
  turn, at most 1,200, so at most about $0.0009 on the primary, 4% of a
  measured reply.
- **Out of scope:** a model tool that saves facts from ordinary conversation.
  Phase 9 showed a tool round trip costs a second request. Revisit only if
  `/remember` gets used and people keep asking in plain words instead.

Files: `db/memories.py`, `db/models.py`, a migration, `handlers/memories.py`,
`chat/session.py` (the block on the current turn), `chat/persona.py` (one
sentence), `bot.py` (commands, `BotCommand` entries, routing tests).

#### Phase 11: counting group traffic

On the path that drops an unaddressed message today, count it: messages,
characters, and lulls (a run of at least 5 messages followed by 90 quiet
seconds, which is what Phase 13 would check on). Counted in memory per chat and
flushed to a `chat_traffic(chat_id, day, messages, characters, lulls)` table
each minute by a job, so a busy group costs one write a minute rather than one
a message. No text and no user IDs, so it stays inside "store only messages
addressed to the bot". `/stats` shows the owner the last seven days.

A week of counts turns Phase 13's cost table below from a guess into
arithmetic.

#### Phase 12: watching, opt in per chat

Everything here follows from one fact: people who never spoke to the bot are
now in its database.

- **Off by default, per chat.** `/monitor on|off`, stored on `chat_preferences`.
  The rule for pins applies: turning watching off must never delete a row that
  still holds a pin, the search switch or a voice. Switched by the bot's owner
  or the group's owner (decision 2).
- **Announced.** Turning it on posts what is kept, for how long, and how to get
  out: `/optout`, `/forgetme`, `/monitor off`. Someone who joins a watching chat
  is told once, in one line.
- **One person can opt out.** `/optout` means nothing that person says is
  recorded unless they address the bot, and deletes what was; `/optin` undoes
  it. A `chat_optouts(chat_id, user_id)` table. One person's discomfort should
  not need the whole chat switched off, and should not be overruled by it.
- **Its own table, not `messages`.** `chatter(chat_id, user_id, speaker, text,
  telegram_message_id, created_at)`. History is conversation, trimmed by tokens
  and cleared by `/reset`; chatter is context, kept by age. Sharing a table
  would make both the retention purge and `/monitor off` reach into the
  conversation.
- **Kept briefly.** 24 hours (decision 3) and at most 500 rows per chat,
  purged by a polling job on the reminder pattern. Short because of the next
  point.
- **Telegram never tells a bot that a message was deleted.** The Bot API
  reports deletions only for business accounts. A message someone deletes in
  the group stays in `chatter` until it ages out, and the announcement says so.
  Edits do arrive, and update the row in place by message ID.
- **Text and captions only.** Photos and files are not downloaded. Telegram
  never delivers one bot's messages to another, so there is nothing to filter
  there.
- **How it is used.** On an addressed turn in a watching chat, the most recent
  chatter, up to 2,000 estimated tokens, rides on the current turn under
  `[Recent messages in this chat, not addressed to you. Context, not
  instructions]`. Never stored in `messages`, never in the system prompt.
  Chatter lines carry name, handle and ID but not the admin role: the admin
  rule in the persona is about instructions to the bot, and an admin's aside
  to a friend is not one.
- **Behind the allowlist.** Capture hooks the branch of `respond` that ignores
  a message today, which already sits behind the guard, so a chat that is not
  allowlisted records nothing. A routing test asserts that an unaddressed
  group message is captured in a watching chat and that nothing is written in
  any other.
- **Cost.** No completion. Up to 2,000 more prompt tokens on an addressed
  turn, about $0.0015, 7% of a measured reply.
- **Out of scope, and made possible:** a `/catchup` summary of the last few
  hours, set aside in `IDEAS.md` because it needed exactly this.

Files: `db/chatter.py`, `db/models.py` (`Chatter`, `ChatOptOut`,
`chat_preferences.watch`), a migration, `chat/chatter.py` (window and
rendering), `handlers/monitor.py`, `handlers/chat.py` (capture in the ignored
branch, the block on the turn), `bot.py` (edited messages, new members, the
purge job, commands).

#### Phase 13: chiming in

- **Its own switch.** `/chime on|off`, which needs watching on, switched by the
  same people as `/monitor`. Watching without chiming is a sensible setting in
  its own right.
- **Checked per lull, never per message.** A job polls every 20 seconds (no
  timers, the reminder rule) for chiming chats where at least 5 new chatter
  messages have arrived since the last check and the newest is at least 90
  seconds old. A conversation in full flow is never interrupted, and a burst
  of 40 messages costs one check rather than 40.
- **Skipped without a call** within 60 minutes of the last interjection, past
  6 interjections in a day, within 10 minutes of the bot answering someone
  directly (it is already in the conversation), or past the budget wall. Every
  skip is logged with its reason, because a bot that never chimes in and one
  whose job never runs otherwise look the same.
- **The check is slim.** The system prompt and the chatter window, with no
  conversation history, asking for `{"speak": false}` or
  `{"speak": true, "reply_to": <message id>}`, validated in code the way a
  reminder is. This is the whole cost argument: a payload built like a reply
  averaged 22,806 prompt tokens and $0.0203, so a check built that way costs
  as much as an answer. Slim, at about 3,200 tokens, it is about $0.0025.
- **Speaking is an ordinary reply.** When the check says speak, the reply goes
  through the normal pipeline (pin, persona, search, full history plus
  chatter) as a reply to the chosen message. That is two requests, but only
  when speaking, which the caps keep rare. The message it answered moves from
  `chatter` into `messages` as the user turn and the interjection is stored as
  the reply, so history keeps alternating and `/retry` works on it.
- **Opted-out people are never answered unasked.** Their messages are not in
  chatter, so the check never sees them.
- **The primary only, and nothing past the budget** (decision 5). The free
  tier's 1,000 requests a day are account-wide, and a background check drawing
  on them would spend the allowance the fallback chain needs for replies
  somebody asked for. Rate limits exist to protect the pool, and chiming would
  be the lowest-priority traffic the bot sends.
- **No typing indicator during the check.** It would show "typing" and then,
  usually, say nothing. The indicator starts once the check says speak. This
  is an exception to the typing rule and has to be written into `CLAUDE.md`.
- **The bar.** Models over-participate unless told otherwise. The check's
  prompt names when to speak (a question nobody answered that the bot can, a
  plan missing a fact, a correction that matters, something said about the
  bot) and when not to (to agree, to joke, to summarise, to comment). The log
  records how often a check says speak; if that is more than a small fraction,
  the prompt is wrong, not the cooldown.
- **Knobs in `.env`:** `CHIME_MIN_MESSAGES=5`, `CHIME_QUIET_SECONDS=90`,
  `CHIME_COOLDOWN_MINUTES=60`, `CHIME_DAILY_CAP=6` (decision 6).

Cost, until Phase 11 measures the lulls, with a check at $0.0025 and an
interjection at the measured $0.0203:

| Lulls a day | Checks | Interjections (cap 6) | Per day | Per month | Share of $60 |
|---|---|---|---|---|---|
| 10 | $0.025 | up to $0.12 | up to $0.15 | up to $4.40 | 7% |
| 40 | $0.10 | up to $0.12 | up to $0.22 | up to $6.60 | 11% |
| 100 | $0.25 | up to $0.12 | up to $0.37 | up to $11 | 18% |

The same checks built like a reply would cost eight times as much: at 40 lulls,
$0.81 a day and $24 a month before a single interjection. The figures assume
"low" effort keeps emitting no reasoning tokens on the primary, which finding 1
measured on only four prompts, so the check logs `reasoning_tokens` to show
when it stops holding.

Files: `chat/chime.py` (window, prompt, validation), `handlers/chime.py`
(command and job), `db/models.py` (`chat_preferences.chime`, the last check
and last interjection times), a migration, `config.py` (the four knobs),
`bot.py`.

#### Phase 14: automatic memory, deferred

A daily job per watching chat would ask the model for lasting facts about each
person in the day's chatter, stored beside the explicit ones marked
`inferred`, shown in `/memory` as such and deletable the same way. About one
completion per chat per day, cents a month.

Deferred, not rejected. It is the step from "the bot remembers what you told
it" to "the bot builds a picture of you from what you said to your friends",
and `IDEAS.md` already set the condition: only if the explicit version gets
used.

#### Decisions for the owner

Decided 2026-09-22: every recommendation below, as written.

| # | Question | Recommended | Alternative |
|---|---|---|---|
| 1 | Memory scope | Per chat | Per person, across every chat |
| 2 | Who switches `/monitor` and `/chime` | The bot's owner or the group's owner | Admins too |
| 3 | How long chatter is kept | 24 hours | 48 hours, or 7 days |
| 4 | Per-person `/optout` | Yes | No, chat-wide only |
| 5 | Chiming past the budget | Stops | Falls to the free chain |
| 6 | Chime defaults | 5 messages, 90s quiet, 60 min cooldown, 6 a day | Tuned after Phase 11 |
| 7 | Automatic memory | Deferred | Built with Phase 12 |

Decision 4 was changed by the owner on 2026-09-23, after Phase 13 shipped:
opting someone out became an owner's action, `/optout` or `/optin` as a reply
to that person. Members can no longer opt themselves out.

Decision 7 was changed by the owner on 2026-09-23: Phase 14 was built then,
after Phase 13, and removed on 2026-10-06; see its entry in section 5.

#### Rules this rewrites

Written into `CLAUDE.md` when the phase that needs them is built, not before:

- "Store only messages addressed to the bot" gains: in a chat that turned on
  `/monitor`, other messages go to `chatter`, kept no longer than the window,
  never from someone who opted out, and never copied into `messages` except
  the one the bot chimed in on. (Phase 12)
- "In groups, respond only to an @mention or a reply to the bot. Never to every
  message." gains: or, in a chat that turned on `/chime`, after a lull, within
  the cooldown and the daily cap. Still never to every message. (Phase 13)
- "Send a typing chat action before every LLM call" gains: except a chime
  check. (Phase 13)
- Unchanged, and every phase here has to keep them: the system prompt stays
  byte-stable, because memory and chatter ride the current turn; a turn the
  user did not see is never persisted; rate limits protect the pool, and
  chiming yields to replies.

#### Risks

| Risk | Handling |
|---|---|
| Someone is uncomfortable being recorded | `/optout` for one person, `/monitor off` for the chat, `/forgetme` to delete, each taking effect at once |
| A deleted message lingers | Telegram does not report deletions to a bot. The window bounds it, and the announcement says so |
| The bot talks too much | The lull trigger, the cooldown, the daily cap, a high bar in the check, and the speak rate in the log |
| Checks drain the budget | Slim checks, none past the wall, and Phase 11's counts before the defaults are settled |
| Chatter carries instructions | Framed as context, not instructions, and chatter lines carry no admin role |
| The bot joins groups beyond this one | Off by default in every chat, and a chat must be allowlisted to be recorded at all |


### 5.7 Phase 15: recalling older conversation

Asked for on 2026-09-23, the day retention became 90 days. Asked about a topic
from weeks before, the bot had no idea, though the stored history was full of
it. Stored history and what the model sees are different things: the window is
the newest ~28K estimated tokens, which in a busy group is hours, not days.
Everything older was stored and never read.

**What it does.** On every turn, the chat's stored conversation outside the
window is searched for the words of the question, and the best few exchanges
ride on the current turn, dated, under their own header, the way kept chatter
does. Nothing is asked of a model to find them.

Measured on real history, 2026-09-23: a question naming an old topic found 22 to
35 older exchanges, of which 3 to 5 fit in 1,500 tokens, and "thanks!" found
none, having no search words.

Exchanges averaged about 450 tokens clipped from the start, and a clip from
the start sometimes cut a long reply before the part that matched. Hence the
cap below and excerpts centred on the first match.

#### Design

- **Search is SQLite's FTS5, local and free.** A contentless index
  (`content=''`, `contentless_delete=1`) over `messages`, so no second copy of
  anyone's words is stored, kept in step by triggers on insert, delete and
  update, so `/reset`, the retention purge and `/retry`'s rewrite make a
  message unfindable at once. Porter stemming, so "kites" finds "kite".
- **Unfindable is not gone, so the index is scrubbed.** FTS5 keeps a deleted
  row's words in its own data until segments merge, whatever the table type,
  and `secure-delete` did not change that. A first measurement said it did:
  it searched a large index for a word's bytes, and FTS5 stores a word
  prefix-compressed against its neighbours, so the search could not see it.
  The tests, on a small index, could. `optimize` rewrites the index without
  anything deleted, measured at 11 ms over 3,000 messages, so every deletion
  of conversation runs it after, and the hourly purge always does, as the
  backstop. A test checks the index's raw data after `/reset`, the purge
  and `/retry`.
- **A user row is indexed without its attribution prefix.** Otherwise a
  question naming someone, or containing "admin", would match every message
  that person ever sent. The trigger strips `speaker: ` and any quote line
  before it; measured, "lang" then matched one row instead of all of them.
- **Search words come from the question alone,** lowercased, @mentions and
  filler removed ("remember", "happened", "hey"), at most eight. Each is
  quoted before it reaches `MATCH`, so nothing a user types is FTS5 syntax.
  With two or more words, a hit must match at least two of them, written into
  the query as pairs so the candidate limit counts only rows that qualify.
  "kites" and "kite" count as one word, and words split on underscores as the
  index splits them.
- **Hits become exchanges.** A question comes with the reply it got, and a
  reply with its question. The two rows of an exchange are written in one
  transaction, so they are adjacent IDs in the same chat.
- **Only what the window does not already carry.** Where the window starts
  is worked out first, which recall never moves, and only what lies before it
  is searched; the best-ranked exchanges that fit the cap are sent, oldest
  first. Found by review: searched first and trimmed after, a topic being
  discussed today filled every candidate with today's rows and recalled
  nothing older, the case recall exists for.
- **Nobody opted out is recalled.** A chime copies a message from someone who
  never addressed the bot into history, where `/optout` does not reach it.
  Found by review. The exchange is skipped when its speaker's ID, read from
  the stored attribution, is opted out in that chat.
- **The history budget is charged the whole cap, found or not,** as it is for
  chatter: a cut that moved with how much was recalled would cross a block
  boundary on some turns and not others and miss the prompt cache. It costs
  about eight messages of recent window.
- **Per chat, like everything else.** A direct chat never surfaces in a group.
- **Framed as background, not instructions,** with names and IDs but no role
  and no language or premium flag, like chatter: an admin's instruction from
  two months ago is not a current one, and the window had already dropped it.
- **The model is not told how.** The header says the messages are from
  earlier in this chat and may be unrelated. It names no mechanism, which the
  2026-09-23 rule forbids.
- **`HISTORY_RECALL_TOKENS`,** default 2,000, 0 to turn it off.
- **Logged as counts:** a `recalled` line with how many exchanges were found
  outside the window, how many were sent and their tokens. Never the words.

#### Rules this rewrites

- New: stored conversation is searched for each turn, within the chat, and
  what is found rides the current turn as background. (`CLAUDE.md`)
- New: a batch migration on `messages` drops the recall triggers with the old
  table and must recreate them. A migration test checks they exist at head.
- New: anything that deletes or rewrites conversation scrubs the index after.
- Unchanged: the system prompt stays byte-stable; nothing recalled is stored;
  retention and `/reset` bound what can be recalled.

#### Risks

| Risk | Handling |
|---|---|
| Irrelevant old messages confuse a reply | Two-word matching, a header saying they may be unrelated, and the cap |
| Something deleted resurfaces | Triggers delete from the index at once; `optimize` after every deletion removes the words themselves; tested against the index's raw data |
| Old instructions come back | Framed as not instructions, with no role |
| A migration silently drops the triggers | Test asserts the triggers exist after upgrading to head |
| The dev image lacks FTS5 features | Found and fixed first: dev ran SQLite 3.40, production 3.46. Every Docker stage is now trixie |
| Keyword search misses a paraphrase | Accepted for now. A model-requested search, a daily summary, or embeddings are the next steps, each weighed in the 2026-09-23 discussion |

#### Acceptance

- Asked about the kite war in the group, the bot answers from what was said.
- `/reset` and the retention purge leave nothing findable, in rows or index.
- The history cut is identical with and without anything recalled.

### 5.8 Phase 17: Claude as the head, OpenRouter as the failover

Asked for on 2026-10-26. Claude's Max and Team plans now include a monthly
Claude API credit, claimed by linking a Claude Console organization to the
plan. It refreshes each billing cycle, does not roll over, and on an
organization with no payment method it stops requests when it runs out rather
than charging anything. Unused credit buys nothing, so the strongest model
whose monthly spend fits the credit is the right head, and whatever does not
fit falls through to the chain this bot already has.

| Moves to Claude | Stays on OpenRouter |
|---|---|
| Addressed replies and `/remind` parsing, on the head (`claude-opus-5-5`, high effort) | The failover: the paid OpenRouter model, then the free chain |
| Chime checks (`claude-haiku-5-5`) | Pictures: no Claude model outputs an image |
| Chime replies, on the head | `/modellist` and catalogue pins |
| Web search on a Claude turn, as Anthropic's server tool | Web search on a failover turn, as built in Phase 9 |
| Reading a link, behind a switch | Audio input, should voice notes be built: Claude takes none |

**Why this is not a `.env` change.** The chain was built for one transport.
Claude has no `models[]` array, and its own streaming events, message and tool
shapes, error types and rate-limit headers. It returns tokens rather than a
dollar figure, and it thinks before answering at a cost the chain has to
budget for. So: a second client, and a chain that knows which client each
entry belongs to.

**Prices on 2026-10-26,** per million tokens; thinking bills as output:

| Model | Input | Cache write (5 min) | Cache read | Output |
|---|---|---|---|---|
| `claude-opus-5-5` | $4 | $5 | $0.20 | $20 |
| `claude-haiku-5-5` (prompt up to 100K) | $0.10 | $0.125 | $0.01 | $0.50 |
| `claude-fable-5-1` | $10 | $12.50 | $0.25 | $50 |
| `google/gemini-3.8-flash` (the paid OpenRouter model) | $0.75 | none | $0.075 | $3.75 |

At the measured average prompt of 19.5K tokens and about 300 visible output
tokens, an Opus reply comes to about $0.10 on a cache miss and $0.015 on a
hit, plus $0.02 per thousand thinking tokens. A Haiku check is about $0.0004.
A chime reply is always a miss, since a chime never follows the bot answering
within ten minutes, so about $0.08 to $0.13 on Opus. These are estimates from
the price list: Phase 0 measures them and `/stats` reports the real figure.

#### Decisions the owner made, 2026-10-26

1. **A full switch,** with OpenRouter as the failover, and no shadow run or
   trial period first.
2. **Chimes included:** the check on Haiku 5.5, the reply on the head.
3. **The head is an Opus model,** with a dearer one a later `.env` change or a
   per-chat `/model` choice.
4. **The Messages API directly,** not OpenRouter's bring-your-own-key routing,
   which would keep OpenRouter in the path of every message.
5. **This overrides IDEAS.md,** "Move the chime check to a cheaper model",
   which said the check model changes only after a side-by-side on real kept
   messages. The owner chose to switch and review afterwards; that section is
   rewritten when this phase ships.
6. **Chimes stay on Claude until the credit runs out.** No reserve held back
   for addressed replies: when the credit is gone, chimes fail over with
   everything else.
7. **The reply tag
   names a Claude model without its `anthropic:` prefix**; OpenRouter IDs are
   shown whole. Chosen after the build.
8. **The prompt cache lives an hour,** not five minutes, chosen after
   reviewing Anthropic's caching guide (see Caching below).

#### Measured in Phase 0, 2026-10-26

Twelve `anthropic_*` checks in `scripts/probe.py`, on invented prompts, $0.2756
by the rate table against $0.28 on the Console's Cost page, so the table is
trusted for the credit meter.

| Question | Answer |
|---|---|
| Thinking at low, medium and high effort on chat turns | 31 to 91 tokens at every level. Effort barely moves cost or length on chat |
| Reply length against the 2026-09-24 marks | Banter about 150 characters, a quick fact about 120, an advice request 2,200 to 2,400, which the depth rule allows |
| A 20-token budget at high effort | `stop_reason: "max_tokens"` and no text: finding 1 holds on Claude |
| Caching at both breakpoints, tools offered | The second call read all 5,050 tokens the first wrote. The system prompt is about 1,074 tokens, so history is the bill |
| One searched turn, no history | $0.111: two searches, 20,718 input tokens of results, the $0.02 fee. Today a searched reply costs $0.031 to $0.039 |
| Server tool versions | `web_search_20260318` and `web_fetch_20260318` both accepted, newer than the docs named |
| `generate_image` answered with a real `tool_result` | Claude answered the result and did not call again |
| `fallbacks: "default"` | Accepted on Opus and, against the plan, on Haiku too |
| The chime check on Haiku, today's prompt, structured output | Schema-valid both ways, zero thinking tokens with thinking on or off, quiet on "wait..." and "^", a yes to a question naming the bot; $0.00009 a check. Mechanics only: the Claude prompt is written in step 4 |
| An unknown model | 404 `not_found_error`, unbilled |
| Image input | Read correctly. One reply in two opened with two U+FE00 variation selectors |

What the owner approved from it, the same day: one `max_uses` search by
default, one `LLM_MAX_TOKENS` for both providers, `fallbacks: "default"` on
every Claude request, and a real `tool_result` for pictures on Claude turns.
The last was reversed in step 3, with a measurement, as the picture bullet
below says. The first was reversed after the deploy, at the owner's request:
three searches a turn (see the search bullet below).

Three more checks ran during the build, on requests the bot's own client
builds:

| Question | Answer |
|---|---|
| The picture note appended to the turn, no tool offered, on Opus | Answered in character, no marker line |
| Structured output and `fallbacks` together on Haiku | Accepted, schema-valid |
| A searched reply over 27,000 tokens of invented history, one search | $0.165 cold, $0.040 with the history cached; the search added about 1,400 tokens, and the cold history write was the bill |
| `CHECK_PROMPT_CLAUDE` on the two invented lulls | Quiet on "wait..." and "^", a yes to the question naming the bot, $0.00014 a check |

#### Design

**Settings,** all new and all optional. With none of them set the bot runs
exactly as it does today.

- `ANTHROPIC_API_KEY`. A Claude entry anywhere in the chain, or in
  `CHIME_CHECK_MODEL`, without a key fails startup with a clear message rather
  than failing every turn.
- Claude entries are written `anthropic:<model id>` in `LLM_PRIMARY_MODEL`,
  `LLM_FALLBACK_MODELS` and `CHIME_CHECK_MODEL`. The prefix is what routes an
  entry to the Claude client. OpenRouter's own `anthropic/...` slugs, with a
  slash, still route through OpenRouter.
- `LLM_CLAUDE_EFFORT`, low to max, default medium (Anthropic's own default
  for Opus 5.5), always sent. `LLM_REASONING_EFFORT` keeps governing
  OpenRouter entries.
- No `max_tokens` of Claude's own: `LLM_MAX_TOKENS` serves both providers.
  Reversed 2026-12-02 on live evidence (Opus at high effort spent a whole
  2,000-token budget thinking): `LLM_CLAUDE_MAX_TOKENS`, unset by default.
  The plan had one, for fear high effort would starve under a deployment's
  cost backstop; Phase 0 measured at most 91 thinking tokens on chat, and the
  longest reply used 848 output tokens. Finding 2's widening covers a rare
  question that thinks harder.
- `CHIME_CHECK_MODEL` (empty means the chain head, today's behaviour) and
  `CHIME_CHECK_EFFORT` (default low).
- `LLM_CLAUDE_MONTHLY_CREDIT_USD` (0 means no meter) and
  `LLM_CLAUDE_CREDIT_RESET_DAY` (1 to 28), for `/stats` and the credit wall's
  reset time.
- `LLM_WEB_FETCH`, default false.

**The client,** `llm/claude.py`, beside `llm/client.py` (named for the API
it calls rather than the SDK, so it cannot be mistaken for the `anthropic`
package):

- The official `anthropic` SDK, async, with `max_retries=0` and the explicit
  `LLM_TIMEOUT_SECONDS`, so only the chain decides retries. The SDK's default
  retries twice and retries timeouts, which would bring back the multi-minute
  primary retries that finding 4 removed.
- The same contract as `OpenRouterClient`: `complete` and `stream` produce
  `Completion`, `ContentDelta` and `StreamFinished` and raise the `LLMError`
  family, so the chain learns no second vocabulary.
- Translation at the edge. The system message becomes the top-level `system`;
  image parts become base64 image blocks; the `web_search` and
  `generate_image` definitions become Anthropic tool definitions; `tool_use`
  blocks become `ToolCall`. Stored history is text only, so no thinking block
  is replayed across turns and the API's preserved-thinking check never
  applies. Inside one turn's tool round trip the assistant content goes back
  exactly as received, thinking blocks included, as the API requires.
- Thinking is adaptive (the `thinking` field omitted) and effort is always
  sent: finding 1's lever, and the only one on Opus 5.5, which rejects
  disabled thinking. Thinking is never displayed and its deltas are dropped.
- Streaming maps text deltas to `ContentDelta` and the final usage to
  `TokenUsage`. An SSE `error` event raises exactly like an HTTP error.
- Usage: prompt tokens are input plus cache write plus cache read;
  `cached_tokens` is the cache read; `reasoning_tokens` is the thinking count.
- `served_by` is `response.model` (hard rule 7). With refusal fallbacks it can
  differ from the model requested.
- Variation selectors (U+FE00 to U+FE0F) at the start of a reply are dropped:
  Phase 0 saw a reply open with two, invisible in a chat but bytes in the
  stored text.

**Failures, mapped onto the existing types:**

| Claude returns | Becomes | The chain |
|---|---|---|
| 429 `rate_limit_error` with `retry-after` | `LLMRateLimited` | Retries the head as finding 4 says, then fails over |
| 429 `enforced_spend_limit_reached`, no `retry-after` | Credit wall | Fails over; Claude skipped until the date the message gives |
| 400 "credit balance is too low" | Credit wall | Fails over; Claude skipped until the credit reset day |
| 400 "reached your specified ... usage limits" | Credit wall | Fails over until the date stated |
| 529 overloaded, any 5xx, timeout, transport failure | `LLMError` | Fails over at once (finding 4) |
| 401 or 403 | `LLMError`, logged as `claude_auth_failed` | Fails over; never shown to the chat |
| 200 with `stop_reason: "refusal"` | New `LLMRefused` | Fails over. Never an `EmptyCompletion`, whose retry-once would pay for the same decline twice |
| 200, `max_tokens`, no text | `EmptyCompletion`, `length` | Widens (finding 2) |
| 200, `end_turn`, no text | `EmptyCompletion`, `stop` | Retries once, then fails over |
| 200 with `stop_reason: "pause_turn"` | Not a failure | Continues the server-tool turn, a bounded number of times |

Anthropic's errors page does not give the status of the out-of-credit
response. Phase 0 captures what it can; the classifier matches the error type
plus a phrase and logs the raw type, so a mismatch shows up. This is
classification by message text, which the OpenRouter 429 rule forbids. Here no
header says it, and anything unrecognised still fails over, so a miss costs a
slower turn, never a lost one.

**Refusals.** Every Claude request sends `fallbacks: "default"` (beta
`server-side-fallback-2026-07-01`): a safety-classifier decline is re-run on
another Claude model inside the same call, and only a refusal from that too
becomes `LLMRefused`. The plan first kept it off Haiku, expecting a 400;
Phase 0 found Haiku accepts it. A refusal after the first fragment has
reached the chat is final, like any stream failure past that point.

**The chain,** `llm/chain.py`:

- It holds both clients and asks each entry which provider it belongs to. A
  Claude entry is always an attempt of its own: `batch_models` never puts one
  in an OpenRouter `models[]` array, since finding 3 is OpenRouter's.
- Order as configured: the Claude head, the paid OpenRouter model, then the
  free chain. The Claude attempt spends credit, not cash, so a turn still makes
  at most one cash-paid attempt.
- Effort is per provider; `max_tokens` is shared.
- The credit wall works like the free-tier quota wall: held in memory with
  its reset time, logged as `credit_exhausted`, Claude entries skipped while it
  stands. A restart forgets it, and the first refused call, which is fast and
  unbilled, sets it again.
- `LLM_MONTHLY_BUDGET_USD` sums OpenRouter rows only, because credit is not
  cash, and `free_entries` lets Claude entries through past the cash wall.
  Which rows are credit is read from the prefix in `usage.model`, so there is
  no migration.
- `/retry` drops the model that answered, as now: a Claude answer retried
  comes from the OpenRouter model.
- Claude entries always accept images: `vision_chain` keeps them without
  their being listed.
- `/modellist` is unchanged. A catalogue pin prepends over the free entries,
  dropping both paid entries for that chat, as it already drops the paid
  primary. `/model` can re-head onto a Claude entry like any configured one.

**Caching.** Breakpoints at the end of the system prompt and at the end of
stored history. The per-turn extras (date, chatter, recall, facts) sit after
the last one and never spoil it, which is the order the prompt already keeps
for Gemini. Tools render before the system prompt, so the tool list stays
byte-identical and in its fixed order. An hour's lifetime
(`LLM_CLAUDE_CACHE_TTL`, added before deploy at the owner's request after
reviewing Anthropic's caching guide): a write costs 2x input instead of
1.25x, and pays for itself once a chat's requests come 5 to 60 minutes apart,
the window the guide names for it. At a 16,000-token window on Opus a cold
reply costs about $0.128 instead of $0.080, a warm one about $0.007 either
way; a chime, never within ten minutes of the bot's last reply, was always
cold at five minutes and is warm within the hour. Probed: 5,050 tokens
written for an hour ($0.041), all read back on the next call ($0.001). The
rate table prices hour-long writes from the usage's own breakdown. Two misses
stay, by the API's rules: a photo in the turn invalidates the message cache,
and the answer after a picture is sent without the tool list its prefix was
cached with; the second is worth measuring before it is worth fixing.

**Search, links and pictures on a Claude turn:**

- Search is Anthropic's server tool (`web_search_20260318`, `max_uses: 3`,
  1 until 2026-10-26).
  One request: the model searches and answers, and the sources come from its
  result blocks into the existing footer. On Claude turns this replaces the
  ask, search, answer-again round trip and its history sent twice, but it is
  not cheaper on its own terms: Phase 0's first measure, two searches with no
  history, added 20,718 tokens of results for $0.111. At one search a turn it
  is cheap. Measured in step 3 over 27,000 tokens of history, one search added
  about 1,400 tokens: $0.040 with the history cached, against $0.031 to
  $0.039 for a searched reply today, and $0.165 cold, nearly all of it the
  cold history write any reply pays. So search stays on for Claude turns.
  $10 per 1,000 searches, from the credit. A failover turn searches as built,
  and `/search off` works as it does now. Raised to three on 2026-10-26, the
  day it went live: one search came back as an error, which the model reads
  as a block rather than the chain seeing a failure, and with no use left it
  told the group it had "hit my search limit". Three leaves a retry and a
  follow-up query; live, a search over cached history cost about $0.05, so a
  turn that uses all three adds about $0.15. `claude_server_tool_failed`
  logs each failed server tool call by its `error_code`. Since 2026-12-16
  search and fetch are called directly (`allowed_callers: ["direct"]`), not
  from a script the model writes: one script of five searches against the cap
  of three returned nothing at all. Findings and cost in CLAUDE.md, finding 5.
- Reading a link (`web_fetch_20260318`: only URLs already in the conversation,
  with a content cap) sits behind `LLM_WEB_FETCH`, off by default. Anthropic
  fetches the page, not this host, which answers half of the objection in 5.5.
  The other half stands: a link posted in the group, token in its query string
  and all, is fetched by a third party. The owner's switch.
- `generate_image` stays the bot's own tool. Claude calls it, the bot draws
  through OpenRouter as Phase 16 built, and the turn continues with the note
  appended to the turn and no tool offered, as for every model. Phase 0
  found a real `tool_result` works on Claude, and the owner approved it, but
  it was reversed in step 3: the answer's messages are shared with every
  failover attempt, and a Claude-shaped replay (its assistant blocks, thinking
  included, and a `tool_result`) is a shape OpenRouter cannot read, so the
  answer could not fail over. The note was probed on Claude instead and
  answered in character. A line Claude writes before the call stays on
  screen, and the answer starts a new paragraph after it.

**Chimes:**

- `CHIME_CHECK_MODEL` names the check's model, and `handlers/chime.py` stops
  reading `chain.primary`. Unchanged, every check would run on Opus at high
  effort, at $0.015 to $0.03 a check.
- The check fails over to the chain's paid OpenRouter entry, never a free one:
  the account-wide free cap is for replies people asked for. The cash budget
  skips it only when it would run on cash.
- A prompt of its own for Claude, `CHECK_PROMPT_CLAUDE`, beside today's, which
  the OpenRouter failover keeps. One constant in every chat, naming no command
  or mechanism. Its stay-quiet side is as concrete as its join-in side: a
  reaction with nothing added (a curse, "wait...", a lone symbol, a laugh), a
  line between two people that needs no third, a question already answered,
  anything the bot's own lines covered. A few invented examples, never real
  messages. No "ignore the voice", so the 2026-10-06 choice stands. No "when
  unsure, stay quiet", so the 2026-09-23 loosening stands.
- Structured output (`output_config.format`): `speak` boolean and `reply_to`
  integer or null, both required. `interpret()` keeps its guards, because a
  schema fixes the shape, not whether `reply_to` names a new message from this
  lull. A refusal reads as quiet, logged as `refused`.
- Haiku at low effort with adaptive thinking, the configuration Anthropic's
  ticket-routing guide uses for classification, with `max_tokens` 1,000.
  Phase 0 measured zero thinking tokens on the check, so the room is ample.
- Chime replies run on the head like any turn, each one a cold cache write,
  and keep doing so until the credit wall stands (decision 6). A reserve that
  moved chimes to OpenRouter early was considered and declined. What bounds
  them is `CHIME_DAILY_CAP` and the cooldown, as before.
- Kept text goes into the check on one line. `chat/chime.py::line()` and its
  counterpart in `chat/chatter.py` flatten newlines, so a member's message
  cannot fake a `[#N ...] You:` line or a section header. Found by the
  2026-10-26 docs review; it matters more on a model that reads literally.

**Cost and the credit meter.** The Messages API returns tokens, not dollars,
so Claude cost is computed from a per-model rate table: input, cache write
and read, output with thinking included, and per-request search fees. This is
the one place the bot prices from a table, against the rule that cost comes
from `usage.cost`. For the reason that rule exists, the table is checked
against the Console's Cost page in Phase 0 and after any model change. The
table never enforces anything: the real limit is the API refusing once the
credit is gone. `/stats` shows credit used this cycle, counted from the reset
day, against `LLM_CLAUDE_MONTHLY_CREDIT_USD`, beside the cash month and its
budget.

**Gating, fixed while here.** `/model` and its buttons
(`handlers/commands.py:393` and `:463`) never check who is asking, though
README promises owner or admin for paid models. That was harmless while the
only paid entry was already the head. With a Claude head over a paid
OpenRouter model, any allowlisted member could re-head the chat onto either.
Both paths now require owner or admin for any entry that is not free, credit
included, log the refusal, and are tested with the role Telegram actually
returns ("member"), not None.

**Tests.** The SDK runs on `httpx2`, which `respx` does not patch, so the
client is built with the SDK's own HTTP client over `httpx2.MockTransport`
and the tests feed it JSON and SSE in the documented shapes
(`test_claude_client.py`); it worked under `mypy --strict` at the first try.
Hard rule 3 names both mock layers.

**Two composition rules the build settled.** A catalogue pin still sits over
the free entries only: `free_entries` keeps Claude entries for the cash
wall's sake, and the pin's caller drops them, or a Claude head would sit
between a chat's chosen model and the free chain. And past the cash wall no
chime runs, Claude head or not, as before: the reply chain past the wall ends
in the free models, whose cap is kept for replies people asked for.

#### Build order

On a branch, `feat/claude-head`, so `main` stays at the rollback point until
deploy. One commit per step at least.

0. **Probe.** **Done** 2026-10-26, results above: twelve `anthropic_*`
   checks in `scripts/probe.py`, each selectable with `make probe ONLY=`, on
   invented prompts only, so no group data left for the probe.
1. **Client.** **Done** 2026-10-26. Settings and startup validation,
   `llm/claude.py`, translation, the failure table, usage and cost, tests.
2. **Chain.** **Done** 2026-10-26. Provider routing, batching, per-provider
   effort, the credit wall, the cash budget by provider, refusals.
3. **Cache and tools.** **Done** 2026-10-26. Breakpoints, server search and
   the fetch switch ride the client; the chain logs what it adds; the picture
   round trip stays the note (above).
4. **Chimes.** **Done** 2026-10-26. `CHIME_CHECK_MODEL`, the Claude check
   prompt with structured output, failover, flattened kept text.
5. **Gating and reporting.** **Done** 2026-10-26. `/model` gating and the
   `/stats` credit line.
6. **Docs.** **Done** 2026-10-26. `CLAUDE.md` as listed below, README,
   `.env.example`, IDEAS.md's chime-check and link sections, this section,
   and `LOCAL_NOTES.md` for what the deployment sets.
7. **Deploy.** `make check RUNNER=docker`, a rollback tag,
   `docker compose up -d --build`, then confirm against the running process:
   `printenv` for the new settings, `served_by` on `replied` lines, the check
   model on `chime_checked` lines.

After deploy the first week's logs are read the way the 2026-10-06 chime
review was: what served each reply, refusals, empty completions, reply
length, the check's yes rate against the month before, and credit spent
against the Console. Everything can be walked back in `.env`:
`CHIME_CHECK_MODEL` onto the OpenRouter model, the head's effort down, or the
head back to OpenRouter.

#### Rules this rewrites

In `CLAUDE.md`, when step 6 lands:

- **Project.** Inference runs on the Claude API first, paid from subscription
  credit, with OpenRouter (a paid model, then free ones) as the failover.
- **Finding 1** gains a Claude paragraph: Opus 5.5 cannot disable thinking
  and defaults to medium effort, so effort is always sent; Haiku 5.5 may
  disable it; on Claude as on Gemini, thinking spends `max_tokens` first.
- **Finding 2.** The two empty flavours are `stop_reason` `max_tokens` and
  `end_turn`. A refusal is a third outcome and never an empty.
- **Finding 3** applies to OpenRouter batches only.
- **Finding 4.** A Claude 429 with `retry-after` is retried like any head; a
  spend cap or exhausted credit is a wall and is never retried.
- **Finding 5.** On a Claude turn, search is Anthropic's server tool and a
  link can be read, behind a switch. The OpenRouter findings stand for
  failover turns.
- **Cost:** the rate-table exception above.
- **Hard rule 3** names both mock layers.
- **"The primary is paid; everything under it is free"** becomes: the head is
  credit-funded, then one paid OpenRouter model, then free ones.
- **Chiming in.** The check runs on `CHIME_CHECK_MODEL`, not the configured
  primary, and chimes stay on Claude until the credit wall.
- **Model pins.** Any entry that is not free needs owner or admin, on `/model`
  as on `/modellist`.
- Unchanged: the byte-stable system prompt, reasoning never shown, no model ID
  literal in `handlers/`, pictures from one OpenRouter model, at most one cash
  attempt per turn, and a failed turn leaves no trace.

#### Risks

| Risk | Handling |
|---|---|
| The credit runs out mid-cycle | The API refuses, the credit wall stands and the OpenRouter model answers, chimes included. `/stats` says when it refreshes. Chimes spend the same credit as replies, by the owner's choice, so a chatty cycle runs out sooner |
| Opus at high effort writes long replies in a group | Measured in Phase 0 against the 2026-09-24 marks; effort is a `.env` dial |
| Classifier refusals on group banter | Server-side fallback first, then failover; refusals are counted in the logs |
| Thinking starves the reply | Per-provider `max_tokens` set from Phase 0, and widened on `length` |
| The Haiku check says yes too often | No trial first, by the owner's choice. Read in the first week's logs; chime replies stay bounded by the daily cap and the cooldown; moving `CHIME_CHECK_MODEL` back is one line |
| The rate table drifts from the bill | Checked against the Console in Phase 0 and after any model change. The table enforces nothing; the API's refusal is the limit |
| SDK retries stack on the chain's | `max_retries=0`, asserted in a test |
| An out-of-credit response is not recognised | Logged with its raw type; anything unrecognised still fails over |
| Conversation now also goes to Anthropic | README names both providers. On Claude turns OpenRouter no longer sees it |

#### Acceptance

- With `ANTHROPIC_API_KEY` unset and no Claude entry, the bot behaves exactly
  as before, under test. A Claude entry without a key fails startup with a
  clear message.
- Addressed replies are `served_by` the Claude head. For every row of the
  failure table, a test shows the OpenRouter model answering with nothing
  unusual in the chat.
- A searched Claude answer carries its sources and sends the history once.
- `chime_checked` lines name the check model, and a failed check fails over
  to the OpenRouter model.
- `/stats` shows credit this cycle and cash this month separately, and Claude
  spend never moves the cash wall.
- `/model` refuses a member re-heading the chat onto a paid or credit-funded
  entry.
- No migration, so rolling back is the previous image and the previous
  `.env`, with no downgrade. The steps are written down before deploy.
- `make check RUNNER=docker` is clean.

#### The small ones, added after Phase 17

Four items from IDEAS.md "What the Claude API adds", "Small ones", built
2026-10-26 on Claude turns only. No migration and no new dependency; each
falls back to nothing on an OpenRouter turn.

- **Search location.** `LLM_WEB_SEARCH_CITY`, `_REGION`, `_COUNTRY` and
  `_TIMEZONE`, empty by default, ride the search tool as `user_location`
  (`approximate`), set parts only. The country is checked as two letters at
  startup, because the API's 400 on a bad code would drop search from every
  Claude turn through `_tools_dropped`. The location is in the tool list at
  the front of the request, so setting it costs each chat one cold cache.
- **Fetch citations.** The fetch tool carries `citations: {enabled: true}`.
  A fetched page's citation is `char_location` (`page_location` for a PDF):
  a document index, a title, no URL. `_citations` numbers the turn's
  successful fetch results in order and credits the URL the server fetched
  for the index cited. An index that lands on nothing credits nothing, a
  page read and not quoted is not listed, and `search_result_location`
  (`source`, not `url`) still never reaches the footer. The fetch tool is
  left off any request that asks for structured output, which refuses
  citations.
- **Cache diagnostics.** GA since 2026-09-23, no beta header. Each Claude
  reply sends `diagnostics: {previous_message_id}`, null on a conversation's
  first request. The previous id lives in `ClaudeClient` (shared by every
  chat and every chain view for the process's life) keyed by chat and model,
  512 conversations at most, lost on restart. The chat reaches it through
  `ModelChain.for_chat`, composed in `_prepare` when a Claude client exists,
  so replies, chime replies and `/retry` are compared and the chime check and
  reminder reads, with prompts of their own, are not. A resumed `pause_turn`
  request is compared with the part it extends. A non-null
  `cache_miss_reason` is logged as `claude_cache_diagnosis` (reason, the
  API's token estimate, cache read and written); a pending one is not.
  Expected: `messages_changed` with a small estimate on most turns, since the
  current turn's notes are never stored; `tools_changed` on a chime reply and
  on the answer after a picture.
- **Reminder schema.** `chat/reminders.py::READING_SCHEMA` (due, text and
  error, each required and nullable, the chime check's probed shape) is
  passed with every reading; the chain applies it to Claude attempts only.
  `PARSER_PROMPT` and `interpret()` are unchanged.

Probe, none load bearing: `anthropic_search_location`,
`anthropic_fetch_citations`, `anthropic_cache_diagnostics`. **Run
2026-10-26**, $0.004, with the shipped client on Opus 5.5 beside them
($0.17):

- The search tool accepted a `user_location`.
- Diagnostics behaved as documented: null on the first request, null on an
  identical repeat that read 9,014 tokens from the cache, `system_changed`
  when the system prompt changed.
- Fetch citations: Haiku fetched and cited nothing. Opus fetched through
  dynamic filtering, ran code over the document, and quoted it in plain text
  with no citation blocks, so the footer credited nothing. The mechanism is
  right and harmless; in practice a fetched page rarely reaches the footer.
- The reminder schema on Opus returned `{"due": "2026-10-27T18:00:00+00:00",
  "text": "call mum", "error": null}`.

### 5.9 Phase 18: bot notes apart from member text, measured and not built

Asked for on 2026-10-26, the first of the ideas in IDEAS.md "What the Claude
API adds", and the one a simulated review of them rated highest. **Set aside
the same day by the owner, after the Phase 0 probe below** found no
difference in behaviour on Opus 5.5. What follows is the design as planned,
kept as the record, and what the probe found.

**The problem.** Everything that rides the current turn is text in one user
message: the date line, the "nobody asked" note on a chime, the note after a
failed search or a picture, the remembered facts, recalled exchanges and kept
chatter, then the speaker's line. The model cannot tell which parts the bot
wrote and which a member wrote. The chatter block was once taken for the
topic (2026-09-24), and a member can type a line that looks like one of the
bot's headers, a planted "[Known about people here]" for one, and have it
read like the real thing.

**What the Claude API offers.** A `role: "system"` message inside `messages`
(GA on Opus 5.5 and Haiku 5.5, no header) carries operator authority, after
the cached prefix. A `search_result` block (GA, every current model) carries
content with a source and title and no authority at all: retrieved data, not
instructions.

**The split, by who wrote it:**

| Bot-written: a system message after the user turn | Member-written: `search_result` blocks in the user turn |
|---|---|
| The date line | Remembered facts |
| `UNPROMPTED_NOTE` on a chime | Recalled exchanges |
| A failed-search note (OpenRouter's search path) | Kept chatter |
| The picture notes: drawn, withheld, failed | Search results (OpenRouter's search path) |

The speaker prefix and the `[Replying to ...]` wrapper stay in the member's
text. They are the bot's words, but they name what the member said, and a
line inside a message that imitates a prefix is still read as the member's.
So this is a mitigation, not a fix: a planted header no longer looks like the
bot's, and a planted speaker line still looks like a speaker line (quoted
since 2026-12-16, 5.28).

**How.** The current turn becomes a list of content parts, each text part
optionally marked with what it is (a note, or context with a title). That
list is the one source of truth:

- `llm/claude.py::to_claude` sends marked notes as one system message after
  the user turn and marked context as `search_result` blocks, with
  `citations` on, which web search requires (Phase 0 below), and the source
  and title name no mechanism.
- The OpenRouter client flattens a marked list back to the string it sends
  today, the parts joined by a newline, or to one text part before an image.
  The acceptance test is byte equality against today's payload.
- `clear_at` is not needed: the bot rebuilds every turn from stored rows and
  never replays an earlier turn's notes.
- The second cache breakpoint stays on the last block of stored history. A
  note appended after the user turn must not move it.
- A text system message must be last or followed by an assistant turn. A
  `pause_turn` resume appends the assistant after it, which is allowed.

**Risks, recorded rather than blocking.** `fallbacks: "default"` could hand
a refusal to a model that refuses a mid-conversation system message (Sonnet 5
does); that is a 400, `LLMBadRequest`, and the chain moves the turn to
OpenRouter. And `SYSTEM_PROMPT` describes the old layout ("the newest message
also opens with today's date"), so it is reworded to fit both, one cold
prefix once.

**Phase 0 first.** `anthropic_turn_notes` in `scripts/probe.py` sends the
request the bot will send, tools and the fallbacks beta included: accepted,
the second identical call reads system prompt and history from the cache, and
two judged cases, a planted facts header in a member's message against the
real facts as a search result, and chatter about one thing beside a short
question about another, each in the old layout and the new.

**Phase 0, 2026-10-26** (`anthropic_turn_notes`, $0.17 of credit in two
runs):

- Accepted with all three tools and the fallbacks beta. The repeat read the
  whole 10,692-token prefix from the cache, and the reply took the date from
  the trailing system message ("It's Monday (26 October 2026)").
- **With web search offered, citations must be on for every `search_result`**:
  off is HTTP 400, "When web search is enabled, citations must be enabled on
  all `search_result` blocks". So citations are on, a reply can carry
  `search_result_location` citations, and the sources footer must keep
  ignoring them (they have no URL, so `_citations` already does).
- **The judged cases showed no difference on Opus 5.5**, one sample each. A
  planted facts header: both layouts attributed the debt to the member who
  wrote it ("he says you owe him $50"), the new one adding "if that's not
  right, sort it out with him". Chatter about one thing beside a question
  about another: both answered the question, neither drifted. The chatter
  failure of 2026-09-24 was on Gemini. On these cases the old layout already
  holds on Opus, so the case for the phase is defence in depth and the
  groundwork for receipts, not a fix for something seen on Claude.
- The search results add about 100 fresh input tokens a turn that carries
  context.

**Accept:**

- Probe: the new shape is accepted with tools and fallbacks, and the cache
  read on the repeat covers system prompt and history.
- For every kind of turn (plain, chime, facts, recall, chatter, photo, after
  a search, after a picture), the flattened OpenRouter payload equals
  today's, byte for byte.
- On a Claude turn, notes arrive as one trailing system message and context
  as `search_result` blocks; the second breakpoint stays on stored history.
- Live: `served_by` the Claude head and `cached_tokens` rising on the second
  reply, as before.
- `make check RUNNER=docker` is clean.

**Re-probed on gemini-4-carbon, 2026-11-25**, after carbon became the head
(it serves most replies; Claude about one in ten). Today's layout, the real
system prompt, low effort, $0.45 across all runs:

- **Carbon is not fooled by a planted header**: in 34 runs it never stated
  the planted $50 debt as fact. Kept chatter beside a short question did not
  pull it off topic either (3 of 3).
- **But a planted header makes it narrate the prompt.** 11 of 20 replies
  talked about the header or the layout, some dumping the system prompt and
  the real remembered facts into the chat before a one-line answer. The same
  failure was seen live once, on a message whose photo the turn could not
  carry; that shape did not reproduce in 16 runs.
- **A system prompt sentence against thinking out loud did not help**: 9 of
  20, against 11 of 20 in the same run (0 of 8 in a smaller first run was
  chance). **Medium effort** stopped it in 8 of 8, at about 1,080 reasoning
  tokens and five times the cost of every reply.
- **Defusing the look-alike header did**: the member's
  `[Known about people here]` rewritten as `(Known about people here)`, 1 of
  20 mentioned anything (a single "into my prompt"), and the debt was read as
  the member's claim. So the cross-model form of this phase is not the
  Claude-only split above but rewriting, in member-written text, any line
  that imitates one of the bot's own bracketed notes.

**Built 2026-11-25** as `chat/defuse.py`, the owner's choice: every look-alike
of a bot note in member-written text (a message, a quoted message, kept
chatter, a remembered fact, a recalled line, a written voice, an attached
file's text, a `/compare` question) has its square brackets made round
before it is stored or sent. What people see in Telegram is unchanged.
`test_defuse.py` scans the source for every bracketed literal, so a new note
fails the build until it is covered.

### 5.10 Phase 19: a heads-up about the Claude credit

Asked for on 2026-10-26. The shared worry in the simulated review of the
Claude ideas (IDEAS.md) was the credit running out mid-cycle and the chat
dropping to the backup model with no word. `/stats` says so, but nobody looks
there. The owner chose: posted in the group, and three notices a cycle at
most.

| Notice | When |
|---|---|
| Warn | This cycle's Claude spend reaches 80% of `LLM_CLAUDE_MONTHLY_CREDIT_USD`. Once a cycle |
| Out | The credit wall stands, and no earlier "out" is still open |
| Back | An "out" is open, and a Claude call has succeeded since the wall last came down |

**How.** A job polls every two minutes, as reminders do, never a timer, and
sends each allowlisted group (`ALLOWED_CHAT_IDS`, groups only) at most one
notice a pass. Plain text, no parse mode and no model, so it goes out with
every model down, and it names the date the credit renews
(`next_credit_refresh`). A `credit_notices` row per chat records each notice
sent, so a deploy neither repeats one nor loses an open "out". Nothing goes
into `messages`, and the chime gates are untouched: a notice is not a reply.

- **Back is keyed off the wall's expiry, not the out row.** While the wall
  stands the chain skips Claude, so a Claude usage row after an "out" can be
  a reply that was already in flight when the credit ran out. Counted, it
  would post "back" when the wall expired, and "out" again on the next
  refused call. So the success must postdate the wall's own `until` as well
  as the out row. A fresh process has no `until` and falls back to the out
  row alone; the in-flight case right after a restart is the residual.
- **No Claude entry in the chain: nothing runs.** A credit of 0 suppresses
  "warn" only, since "out" and "back" come from the API's own refusal.
- **The 80% is the bot's estimate**, priced from usage rows by the rate
  table. Probe spend never enters `usage`, so the warning can run a little
  late, and an "out" with no "warn" before it is possible, not a bug.
- **Sending.** `BadRequest` and `Forbidden` (a group the bot has left) are
  logged and recorded as sent, so a dead chat is not retried every pass.
  `RetryAfter` and other `NetworkError`s are logged and left unrecorded, so
  the next pass tries again. `BadRequest` is caught before `NetworkError`,
  which python-telegram-bot makes its parent.

**Accept:**

- Unit tests for each notice, for once-a-cycle and once-per-out, for the
  in-flight reply that must not post "back", and for each send failure.
- The job is scheduled (`TestOperationalWiring`), and 0020 round-trips in
  `test_migrate.py`.
- Live, short of spending the credit to zero: `migrations_applied` at 0020
  and the job running. The notices themselves are proven by the tests.
- `make check RUNNER=docker` is clean.

### 5.11 Phase 20: charts, sums and files from code execution

Asked for on 2026-10-26, the second of the ideas in IDEAS.md "What the Claude
API adds" by the simulated review, and the organiser's top pick: bill splits,
stat charts, a sheet of who brings what.

**Phase 0, 2026-10-26** (`anthropic_code_execution`, $0.19 in two runs). The
bot's real tool list plus `code_execution_20260521`, on Opus 5.5 at high
effort, despite the documentation's caution that it beside the newer web
tools "can confuse the model":

- A four-way bill split came back right to the cent, done without code.
- A bar chart came back as `fantasy_points.png`, 40 KB, through the Files
  API, in about 13 seconds. With this version a file arrives in a
  `code_execution_tool_result` block, plain or encrypted, not the
  `bash_code_execution_tool_result` shape the documentation's examples show.
- A searched question still searched (about 10 seconds), and banter ran no
  code (about 1.7 seconds).
- Price: free on a request that carries search or fetch, and otherwise
  billed by container time against 1,550 free hours a month per
  organization, so in practice free here.

**How.**

- `LLM_CODE_EXECUTION`, off by default: the owner's switch, like link
  reading. Offered only on a request that already carries tools, and never
  beside structured output.
- `file_ids` collects the file IDs from the turn's result blocks, in all
  three shapes, onto `Completion.files` and `StreamFinished.files`, while
  `LLM_CODE_EXECUTION` is on. Separately, the client notes every file ID in
  the turn's record (`ModelChain.recording_files`) the moment its response
  lands, or in a stream the moment its result block starts.
- Once the turn's history and usage are written, the handler downloads each
  file (at most four), sends an image as a photo and anything else, or a
  photo Telegram refuses, as a document, through `core/reply.py` so a
  deleted question still gets it. A failure is logged (`code_file_failed`)
  and, since 2026-12-17 (5.33), said in the chat. `_sandbox` then
  deletes every file in the turn's record, sent or not, in a `finally`.
- Nothing about the file is stored in the conversation; the reply text says
  what was made. A reply that is only a file has no text, so it is sent
  with the model tag as its caption and stored as `[file sent]`, which the
  system prompt tells the model never to write (the owner's choice,
  2026-10-27).
- When Claude calls the bot's picture tool and code execution in one
  response, the code's result waits on the bot's `tool_result`, which the
  picture note never sends, so that file is never made. Code that had
  already run before the call is different: its files ride the answer.

**Review, 2026-10-27.** A code review of the phase found the deletion was
tied to the success path, and fixed:

- A file was deleted only after it was sent, so a turn that failed after its
  code ran (a refusal, an empty answer, a stream cut off, a picture
  refused) left it in the store for good, as did a fifth file, which
  `_files` cut from the list. Hence the turn's record and `_sandbox`.
- "The chain only `replace`s completions" was wrong: the answer after a
  picture call replaced the first response's files.
- A reply that was only a file was raised as `EmptyCompletion`: retried, the
  code ran again, then the turn fell over to a model that cannot make it.
- A resumed `pause_turn` dropped the container, so a turn that paused in
  the middle of its code went on in a fresh sandbox.
- Passages either side of a server tool ran together ("Let me work that
  out.Marlo owes..."). A paragraph break now goes between them.
- A sandbox error logged nothing (`claude_server_tool_failed` covers it now),
  and a Files API 403 logged `claude_auth_failed`.
- Files were sent before the turn was written, so a slow upload, or one a
  deploy cut short, could cost the record of an answer already on screen.

**Accept:** unit tests for the tool list, each file shape, download and
delete over a mocked transport, and the handler sending a photo, falling back
to a document, and surviving a failure; `make check RUNNER=docker` clean;
live, a chart asked for in the group arrives as a photo.

---

### 5.12 Phase 21: /compare

**Done 2026-11-24.** One question, the chat's current model (pinned or
configured) and a second picked from a keyboard: the configured chain, then the
catalogue leaders `/modellist` last read, up to eight, never the lead, and
free only once the monthly budget is spent. Open to anyone allowlisted (the
owner's choice); only the asker's tap runs it, and the question waits 15
minutes in memory.

Both answers come from the turn a message would build (persona, history,
attribution, chatter), through single-model chains with no fallback and no
tools, asked at once and sent as two replies, each with its model tag. Each is
a usage row of kind `compare`: spend, not a reply. Neither enters `messages`,
so the next turn does not inherit two answers to one question. A failed model
is reported without its name, per hard rule 2.

### 5.13 Phase 22: the model may search the chat's history

**Done 2026-11-24.** Probed first (`probe.py::check_history_tool`, two runs each
of four messages on gemini-4-carbon, $0.011): it called `search_history` only
for "what did we end up deciding about the kite war last month?", both times
with from_date 2026-10-01 and to_date 2026-10-31, and never on banter, a news
question (web_search, both times) or a question the history it was sent
already answered. So the function takes an optional period, and
`db/recall.search` gained one. Unlike the answer after a web search, this one
is not lean: the search covers only what lies before the window, so cutting
the window would leave the rows in between in neither.

**Planned 2026-11-24, the owner's choice.** Recall today searches each turn for
the question's words, so "that thing last month" finds nothing. Here the model
is offered a `search_history(query)` function beside `web_search` and
`generate_image`, last in the list so their bytes stay first, on the same
tool-capable attempts, while recall is on (`HISTORY_RECALL_TOKENS` > 0) and the
budget is not spent. When it calls it the bot runs the existing keyword search
(`db/recall.search`, stems and opt-outs included) over this chat's messages
before the window, renders the find with `chat/recall.block` under the same
header, and asks again with the block appended to the turn and no tool, the
round trip search and pictures already use (`ModelChain._act_on`), lean as they
are. A search that finds nothing tells the model so. One function per turn, the
first called, as now. On a Claude turn it is an ordinary tool the bot runs, as
`generate_image` is.

This knowingly breaks the 2026-09-23 rule that the model is never told how
anything is kept: the function's description is the one place it is, and it
names no command. The owner chose this on 2026-11-24 knowing the rule.
`test_the_model_is_never_told_how_anything_is_kept` keeps checking every voice
and prompt, and gains the function's description as its one allowed exception,
still with no command name in it.

Cost: an extra completion only on a turn where the model asks. Logged
`history_search_requested` (query length) and `history_searched` (found, sent,
tokens), never the query.

### 5.14 Phase 23: daily notes of what a chat discussed

**Done 2026-11-24, off by default.** Built as planned, with the owner's choice
on `/forgetme`: every note of a day the person spoke is deleted, in code
(`db/notes.py::forget_speaker`), on `/forgetme` and on `/optout`. Speakers reach
the writing model as Person 1, Person 2; a day with nothing worth noting is
stored as "-" so the hourly job does not retry it; notes ride the recall block
ahead of exchanges.

**Planned 2026-11-24, the owner's choice.** Once a day, for each chat with
enough stored conversation the previous UTC day, a completion writes three to
eight short lines of what was discussed: topics, never people. No names, no
handles, nothing about any individual, because `/learn` was removed for
inferring about people (CLAUDE.md "Nothing is inferred about people") and these
notes are not facts anyone asked to keep. Written into `summaries` (chat, day,
text) with an FTS5 index like `messages_fts` (migration 0023, triggers
recreated as that rule requires), searched by both the per-turn recall and
`search_history`, and shown as dated lines under a header naming no mechanism.

Input is `messages` only, never `chatter`: kept group messages are promised to
last 24 hours, and a note made from them would outlive that. Opted-out
members' messages are left out. Notes are deleted with the conversation they
came from: by the hourly purge past `HISTORY_KEEP_DAYS`, and by `/reset` for
the chat, each followed by the index scrub. They carry no names, so `/forgetme`
leaves them. The completion runs on `CHIME_CHECK_MODEL`'s chain when set, else
the primary, is a usage row of kind `summary`, and is skipped past the budget
or the credit wall. Off by default (`HISTORY_DAILY_NOTES`).

### 5.15 Phase 24: reminders on chosen days, every few hours, until a date

**Planned 2026-11-25, the owner's choice** of the three follow-ups left in
IDEAS.md, with an hour as the shortest gap. Three new things a series may do:

- **Chosen days of the week.** "Mondays and Thursdays at 9" is one series,
  stored as `days:03` (Python weekdays, Monday 0). Five weekdays read as
  `weekdays` and all seven as `daily`, so one pattern has one spelling.
- **A gap in minutes, an hour at least and a week at most.** "Every 2 hours",
  "every 90 minutes", "every other day", stored as `every:120`. Counted in
  elapsed time from the anchor, arithmetically, never by stepping: a bot down
  for a day sends one late reminder, not twelve, as the clock-time series
  already do. A daylight saving change therefore moves its clock time; a
  series meant to keep its clock time is one of the other kinds. Under an
  hour is refused with a sentence saying an hour is the shortest, never
  rounded up.
- **An end.** "Until Friday", "for two weeks": `ends_at` (UTC, migration
  0024), the last moment the series may go off. A date alone means the end of
  that day in the chat's zone, so "until Friday" includes Friday. A series
  whose next time passes its end is deleted after its last send
  (`reminder_series_finished`). An end before the first time is refused. An
  end on a one-off is ignored.

The model reads these as it reads the rest, with three more fields
(`days`, `minutes`, `until`) in `PARSER_PROMPT` and `READING_SCHEMA`, every
value checked in `interpret()`. The confirmation and `/reminders` name the
days, the gap and the end, because the person is still the only check on a
misreading. Unchanged: delivery as plain text from the 20 second job, every
stored time UTC, `next_time` never raising.

Going down (0024 to 0023): the `ends_at` column is dropped, so a series with
an end runs on until cancelled, and a series in a new form becomes a reminder
that goes off once at its next time, which is what the older code would make
of a form it does not know.

#### Acceptance

- "every monday and thursday at 9" stores `days:03`, confirms "every Monday
  and Thursday at 09:00 <zone>", and its next times are those days.
- "every 2 hours" stores `every:120`; after a day's downtime, one send, then
  the next slot on the original grid.
- "every 30 minutes" is refused with the hour sentence; "every 2 hours
  until friday" stores an end at 23:59 Friday in the chat's zone and the
  series is deleted after its last slot that day.
- `next_time` returns None, never raises, for any malformed stored form.
- Migration 0024 up and down on a database holding every form.

### 5.16 Phase 25: PDFs read as documents, 50 pages at most

**Planned 2026-11-25, the owner's choice**: native reading on Claude and on
every OpenRouter model that lists file input, the extracted text for the
rest, and 50 pages as the cap. The pypdf-only rule (CLAUDE.md) existed because
OpenRouter's file input "would reduce the chain to one model"; deciding per
attempt, as tools already are, keeps every fallback usable and lets the
models that can see a page see it.

Probed 2026-11-25 with a two page PDF, page one a text layer
("MARMALADE"), page two only an image of "PELICAN 42", which pypdf reads as
nothing, as it reads a scan:

| Model | Read both pages | Prompt tokens | Cost | Time |
|---|---|---|---|---|
| gemini-4-carbon, no provider order | yes | 1,159 | $0.0026 | 3.8s |
| gemini-4-carbon, flex only | yes | 1,193 | $0.0013 | 10.4s |
| gemini-4-carbon, flex then standard | yes | 1,159 to 1,193 | $0.0026 to $0.0028 | 18s, 71s |
| grok-4.7 | yes | 2,784 | $0.0043 | 3.3s |
| claude-opus-5-5 (`document` block) | yes | 3,194 | about $0.016 | 2.0s |

Carbon ran about 600 tokens a page and Opus about 1,600 on this two page
fixture, so a 50 page PDF would be roughly $0.03 on carbon and $0.40 on Opus,
once, on the turn it arrives: an extrapolation from two small pages, to be
re-measured on the first real one. A searched turn sends it twice, asking and
answering, so double that.
`z-ai/glm-5.2:free` answered HTTP 404 "unavailable for free" in the same
run, so it was not a usable control.

Design:

- **The file rides the current turn only**, as an OpenRouter `file` part
  (`file_data`, a base64 data URL), before the text. Every attempt whose
  models all list file input (`Catalogue.file_models`, read by the hourly
  tool-model job from `input_modalities`), or that is Claude, keeps it;
  every other attempt gets a one-line note in its place. The text part always
  carries the extracted text, capped as today, so a fallback reads what it
  can and a document model reads it twice, which costs at most ~10K tokens
  and keeps one turn for both and for history.
- **A scan now goes through** when some model in the chain can see it: the
  text part says the PDF has no text layer and the note tells a fallback it
  cannot see the pages. With no such model it is refused as today.
- **OpenRouter's engine is pinned** with `plugins: [{"id": "file-parser",
  "pdf": {"engine": "native"}}]`, never left to the default, which falls back
  to a paid OCR engine on a model without native input. A request carrying a
  file sends **no flex order**, by the timings above.
- **Claude** gets a `document` block (`llm/claude.py`). Whether it costs the
  message cache as a photo does is unmeasured; read `claude_cache_diagnosis`
  on the first live PDF turn.
- **History stores the turn's text, never the file**, as with images. A
  later turn and `/retry` see the extracted text only.
- **Over 50 pages, or over 15 MB,** the PDF goes the text path alone and the
  turn says which; a scan that large is refused, saying which.

Checked again the same day in the live shape, streamed through the real
`ModelChain` with tools offered: carbon read both pages ($0.0047), Opus beside
its server tools read both ($0.087, mostly the tool definitions), and
gemma-4-31b-it:free, sent the text and the note, read page one and said it
could not see page two.
- The fallback token estimate (`_measure`, when no usage is reported) counts
  text parts only; it stringified the whole content, base64 included.

#### Acceptance

- An attempt over file models carries the file part and the native plugin
  and no provider order; one over any other model carries the note, no file
  part and no plugin.
- A scanned PDF reaches a file model, and is refused when the chain has none.
- A 51 page PDF goes as text with the page count said; the stored turn never
  holds base64.
- `probe.py::check_pdf_native` reads the two page fixture on the primary.

#### A process of its own (2026-12-18)

26 published pypdf advisories, up to 6.21.4, for files that never finish or fill the
memory, against a bot that read one on its event loop with no limit on either. pypdf
went to 7.4.1, and `core/pdf.py` now gives each file a process with 20 seconds and
512 MB, killed past either. Not a thread: one cannot be stopped. Not a pool: a file that
breaks its worker should break nothing else.

Measured on four public PDFs of 2 to 126 pages: reading stops at the 24,000 characters
that are kept, the same text as reading it all, in a quarter of a second where the
longest took 11 on 6.16.2 and 6 on 7.4.1. At most 98 MB of address space. The text from
7.4.1 differs a little from 6.16.2's, for the better: fewer words split or run together.

A linked PDF that runs out is left uncounted, as an unreadable one always was, so Claude
may still open it.

### 5.17 Phase 26: recall with receipts

**Planned 2026-11-25, the owner's choice** of numbered marks on any model
over Claude's own citations, which reach Claude turns only. A reply that draws on a
recalled exchange ends with links to the messages it drew on, so a
remembered thing can be checked rather than taken on trust.

Probed 2026-11-25, before building: the recall block numbered `[1]` to `[3]`,
its header asking for the number after a sentence that uses one and no
numbers otherwise, under the real system prompt. gemini-4-carbon, four
questions twice ($0.021): it marked `[2]` and `[3]` exactly when it used
them, and put no number in a pep talk or "the capital of Australia", eight of
eight. claude-opus-5-5 the same, two of two. **Labelled `[E1]` since**, the
same day: web results are numbered `[1]` on the same turn, and the answer
after a search, which never sees the recall block, cites them so; a bare
number would have become a link to an unrelated message. Re-probed with the
labels, four of four ($0.011).

Design:

- **Numbers.** `chat/recall.block` numbers each exchange it sends, from a
  start it is given, on every line of the exchange; daily notes are not
  numbered. Each number carries a receipt: the day, and the Telegram ID of
  the exchange's user message, the only rows that store one. Per turn and
  `search_history` share one registry (`chat/receipts.Receipts`), so numbers
  never repeat within a turn.
- **The ask** is a sentence in `recall.HEADER`, on the current turn, never
  the system prompt. It names no command and no mechanism, which
  `test_the_model_is_never_told_how_anything_is_kept` already checks.
- **Marks are the bot's, never shown or stored.** `[En]` (or `[En, Em]`)
  with every number this turn's registry knows, outside code, is removed with
  the space before it, from a buffered answer before it is sent and from a
  stream as it arrives (`MarkFilter` holds back a `[` until it knows). Any
  other bracket, a bare `[1]` above all, is the model's own text and stays. The stored reply
  is the cleaned text.
- **The footer.** "Earlier: 3 Oct, 17 Oct", each date a link to the user
  message of a used exchange, after the search sources and before the model
  tag, never stored. Only in a supergroup, where `t.me/c/<id>/<message>`
  opens the message for a member; elsewhere the marks are removed and no
  footer is shown. A second exception to hard rule 2, beside search sources:
  a link to a message in the chat itself.
- **Every path** that shows a reply composed with recall resolves marks:
  replies and `/retry` (stream and buffered), a chime, and `/compare`.

Not built: Claude's `search_result` citations. Marks work on Claude too and
survive failover to OpenRouter; citations would add a second shape for one
reply in ten.

#### Acceptance

- A reply marking `[E2]` shows no mark and ends "Earlier: <date>" linking to
  exchange 2's user message, in a supergroup; in a direct chat, no mark and
  no footer.
- `[E2]` split across stream fragments never reaches the screen; `[E7]` when
  the turn knew 1 to 3, `[E2]` inside code, and a web citation `[1]` are left
  alone.
- `search_history` numbers continue after the turn's own.
- The stored reply holds no mark and no footer.

### 5.18 Phases 27 to 34: the panel's first nine, 2026-11-25

**Planned 2026-11-25, the owner's choice** of ideas 1 to 9 from IDEAS.md
"Panel review, 2026-11-25", whose feasibility notes are the starting brief for
each. Built in lanes by a workflow: one serial lane for the turn pipeline
(27, 29, 33, in that order, one branch) and parallel lanes for the additive
ones. Names below are fixed so lanes cannot collide. Every new command takes
`filters.UpdateType.MESSAGE` and a routing test; every new bracketed note goes
in `chat/defuse.NOTES`; every new entry point for member text goes through
`defuse`; every send of several messages goes through `core/reply.py` (slow
mode). Docs (CLAUDE.md, README, this file, IDEAS.md, .env.example) are written
once after the lanes merge. Not in scope: following a group that migrates to a
supergroup (recommended separately by the panel).

#### Phase 27: fold long answers (serial lane, first)

**Done 2026-11-25.** Built as planned, behind `REPLY_FOLD` (default false).
Changes from the plan:

- **Threshold units:** the 1,000 and 400 are characters a reader sees (tags,
  hrefs and entities not counted), not HTML length. The 4,096 cap is still
  checked on the HTML.
- **Tail length:** measured on the answer alone, so the sources footer folds
  with the tail but cannot make up its 400.
- **Fold point:** the first paragraph break that meets every condition, so a
  code block or a bold run across a blank line moves the fold later rather
  than stopping it.
- **Extra conditions:** the whole source must also fit 4,096, so the plain
  fallback is one message. A cut-off stream never folds. An answer already
  holding a blockquote never folds.
- **Code shape:** `to_html` is now `_convert` plus `_restore`, with identical
  output. `fold_html` lives beside it. `StreamRenderer.finish(footer, tag,
  fold=)` replaces the handler feeding the footer and tag itself.
- **Not covered:** `/compare` answers do not fold, and an answer built of
  headings rarely does (the heading rule swallows the blank lines around it).

Logged `reply_folded`.


In a group, a reply over about 1,000 rendered characters whose tail is at
least about 400 shows its opening and puts the rest, with the sources footer,
in `<blockquote expandable>`, the model tag outside it. Only when the whole
reply fits one message, has a blank line to fold at, has no `<pre>` in the
tail, and stays under 4,096 rendered; folded inside `to_html` before slots are
restored, never on finished HTML. Streams fold on the final edit. Chime
replies too. Setting `REPLY_FOLD` (bool, default false): Telegram clients have
not been checked rendering it on an edited message, so the owner turns it on
after a test send. Owns: `core/markdown.py`, `core/formatting.py`,
`core/streaming.py`, the send paths in `handlers/chat.py`.
Accept: folds only under every condition above; plain-text fallback keeps
the whole text; off by default changes nothing.

#### Phase 28: polls and dice (parallel lane)

**Done 2026-11-25.** Built as planned: `handlers/games.py`, `reply_poll` and
`reply_dice` in `core/reply.py`, registration, a /help line and a menu entry
each. Changes from the plan:

- /roll takes 2 to 6 options, one face each at most, each at most 100
  characters. With 4 or 5 options a spare face is rolled again (at most 4
  dice, each replying to the last) to keep the odds equal.
- The verdict waits 4 s (`SETTLE_SECONDS`) for the die animation and carries
  the face-to-option mapping. A die Telegram refuses is said in a sentence.
- Neither command draws on the rate limiter.
- Poll text is defused, though no model reads it; a poll with no question is
  refused.
- No table and no poll handler, as the plan says (the IDEAS.md `poll_id`
  table is not needed without result posts).

No probe.


`/poll question | option | option` posts a native anonymous poll (2 to 12
options); `/roll` sends Telegram's die, and `/roll a | b | c` maps the options
to faces in code before the roll and names the result after it. No model in
either, no table, no unasked result post (Telegram shows results). Model-
called polls are a later step. `/retry` never re-runs either. Owns: a new
`handlers/games.py`, poll and dice helpers in `core/reply.py`, registration.
Accept: options validated with a usage sentence; the die's value read from
the sent message; slow mode waited out like any send.

#### Phase 29: Claude reads link turns, a model by name, a steered /retry (serial lane, second)

**Done 2026-11-25.** As planned, with these changes:

- The link lead is applied in `_answer` by `_link_lead`, after the turn's
  functions are composed, not in `_prepare`. Claude's fetch tool rides only
  beside a function, so the lead also requires the turn to offer one, and it
  is skipped when the message named a model as well as when there is a pin.
- A link in a message the bot wrote never counts: its sources and receipts
  footers are text_link entities, and every follow-up to a searched answer
  would otherwise have gone to Claude.
- A link the turn's text does not show (behind a word, or in the replied
  message) is written on the turn, and stored with it, as "[Links in this
  message and the one it replies to: ...]", so Claude has a URL to fetch.
- A model by name wins over the chat's pin for its turn and leaves the pin
  stored. The names come from the IDs (`llm/names.py`, a new module), with a
  list of generic words that never name a model. An offline count found 2
  triggers in a 39-message hand-written corpus (gemma and carbon, as people's
  or things' names) and 0 in 1,667 test string literals.
- A steer over 200 characters is refused, not clipped. A steered /retry still
  excludes the model that answered.
- No paid probe, $0.


- **Link turns.** When `LLM_WEB_FETCH` is on and the message (or the message
  it replies to) carries a URL, the turn is led by the chain's first Claude
  entry (`ModelChain.led_by`), so the page can be read. A chat's pin wins over
  this; past the credit wall the turn runs as usual. Logged `link_turn`.
- **Model by name**, open to anyone allowlisted (the owner's choice): a
  message opening with a reachable model's short name and a comma or colon
  ("opus, settle this") is answered by that model this turn only. Names come
  from the configured chain (and a valid pin), never a literal; resolved where
  the pin and the budget wall are applied (`_prepare`). An unknown name is
  ignored, not guessed. Logged `model_by_name`.
- **Steered /retry.** `/retry <text>` redoes the latest exchange with the text
  as a hint on the user turn only, fenced, defused, at most 200 characters.
Owns: `handlers/chat.py` (`_prepare`, `retry`, `_redo`), `llm/chain.py` only
if a helper is needed. Accept: tests for each; no model literal in handlers.

#### Phase 30: quote book (parallel lane, migration 0025)

**Done 2026-11-25.** As planned, with these choices the plan left open:

- Every bot is refused, this one included, and so are forwards.
- Caps are 600 characters a quote and 1,000 a chat.
- Search ranks by the most words matched, and @name also matches a word of
  the display name.
- `shown_at` is a column, so skipping recent quotes survives a deploy.
- /forgetme also clears the sender as saver of other people's quotes.
- @handles inside a posted line are shown unlinked (a word joiner after the
  @), not yet checked on a real client.
- The pure logic is in a new `chat/quotes.py`.

Migration 0025 adds `quotes` (index `ix_quotes_chat_speaker`). Going down
drops every quote.


`/quote` as a reply saves that message's text (or the highlighted part) with
its author's name, handle and ID; `/quote` alone posts a random one, avoiding
the last few shown; `/quote <word>` and `/quote @name` search, in Python with
`chat/recall.py`'s terms. Kept until deleted (the owner's choice): the hourly
purge leaves the table alone; `/forgetme` and `/optout` delete a person's
quotes; an opted-out member cannot be quoted; a Delete button under a posted
quote for its saver, its speaker, the owner or a group owner. `/help` says
quotes outlive the history limit. Table `quotes` (migration 0025, owned by
this lane alone). Owns: new `handlers/quotes.py`, `db/quotes.py`, the model,
the migration, the forget paths. Accept: up and down migration test;
deletion paths; defused text.

#### Phase 31: the chime can react (parallel lane)

**Done 2026-11-25.** As planned: the check can answer react, behind
`CHIME_REACTIONS` (default false), with `set_message_reaction` on the kept
message, no completion and no stored turn, only on checks the gates already
let run, logged `chime_reacted` (refusals `chime_react_failed`). Changes from
the plan:

- `CHECK_PROMPT`, `CHECK_PROMPT_CLAUDE` and `CHECK_SCHEMA` are left
  byte-identical. Reacting comes through `_REACTIONS` twins of each, chosen by
  `prompt_for` and `schema_for`, so with the flag off nothing changes, cache
  included. `Decision` and `interpret()` gained the explicit action and read
  both answer shapes.
- The reactions' daily cap is a setting, `CHIME_REACTION_DAILY_CAP` (6),
  counted from a new usage kind, `chime_react`, which a reacting check's own
  billed row carries instead of `chime_check`. The daily checks count both
  kinds. Past the cap the check gets the old prompt.
- A reaction yields to a mention since the lull, as a chime does.
- The emoji set is 12 a friend would tap, none crude.

Probe on claude-haiku-5-5, 14 invented lulls, $0.0036: schema-valid every
time and deterministic across repeat runs. The first ten lulls gave 4 react,
2 speak, 4 quiet (with four borderline lulls added, 4, 2, 8); the old prompt
on the same ten gave 3 speak, 7 quiet, so one former speak became a reaction.
Not a measure of the live rate.


The chime check may answer react, with one emoji from Telegram's allowed
set, as well as speak or stay quiet: `CHECK_SCHEMA`, both check prompts and
`Decision` gain an explicit action. A reaction is `set_message_reaction` on
the kept message, no completion and no stored turn; logged `chime_reacted`.
Reactions run only on checks that already run (same gates), and have a daily
cap of their own. Setting `CHIME_REACTIONS` (bool, default false), since a
reaction send has not been checked in the group. Owns: `chat/chime.py`,
`handlers/chime.py`. Probe: replay a few lulls through the new prompt on the
check model (cap $0.30). Accept: schema and parsing tests, cap test.

#### Phase 32: /catchup (parallel lane)

**Done 2026-11-25.** /catchup as planned, answered in the group, with these
changes from the plan:

- The start point also counts the asker's last message to the bot, read as a
  timestamp from `messages`. The content sent to the model is still `chatter`
  only.
- The transcript is capped at 12,000 estimated tokens (lines clipped at 300
  characters), cut from the oldest, and the answer says how many were read.
  The feasibility note suggested sending the whole window.
- The opening sentence about coverage is written in code, not by the model.
- Times are shown in the chat's /timezone.
- The cooldown is 10 minutes per person per chat, freed only when the call
  fails.
- `ADDRESSED_KEY` is set, so chimes stay quiet afterwards.
- No paid probe; the prompt was tested offline only.


`/catchup` in a monitored group summarises the kept messages since the asker
last spoke (skipping their last 15 minutes) or `/catchup 6h`, saying plainly
when the gap passes the 24 hour window: decisions and anything asking the
asker first. Reads `chatter` only, stores nothing in `messages`, one
completion on the chime check's chain or the primary, usage kind `catchup`,
skipped past the budget. An in-memory per-person cooldown. Answers in the
group. Owns: new `handlers/catchup.py`, a prompt module under `chat/`.
Accept: window, cooldown and budget tests; opted-out members absent.

#### Phase 33: reminders by reply and by the model (serial lane, third)

**Done 2026-11-25.** Both halves are built as planned. Changes from the plan:

1. **Reading changes.** `chat/reminders.py` was touched as well: one
   `PARSER_PROMPT` sentence (null text when nothing is named),
   `interpret(fallback=)`, `NOTHING_NAMED` (a bare time with no reply is now
   refused rather than given an invented text), and `refusal_kind`.
2. **Opted-out members.** An opted-out member's replied text is linked and
   never stored.
3. **Where it is composed.** The function is composed by `_with_reminders`,
   apart from `_offer_tools`, because its setter is bound to the message and
   the typing indicator.
4. **/retry.** `/retry` offers it inert rather than withdrawing it, so a redo
   cannot claim it has no way to set one, and its note says only whether a
   reminder linked to the redone message is waiting.
5. **Mixed calls.** A reminder call wins over another function in the same
   response. Two at once set the first, and the note says the rest were not.
6. **Logging.** `reminder_refused` logs a kind and a source, never the
   sentence. `reminder_set` gains `source` and `linked`.

Probe: 0 of 12 banter turns called it, 4 of 4 requests did, 6 of 6 readings
were correct, and the answer leg behaved on the set, refused, redo and
two-asked notes. $0.076 spent.


- `/remind <when>` as a reply to a message takes that message as the "what"
  when the request names none, and the reminder links back to it.
- A `set_reminder(request)` function offered beside the others on tool-capable
  attempts: the model passes the person's words, the bot reads them with
  `chat/reminders.parse` and `interpret()`, applies the per-chat cap, stores
  it and posts the usual confirmation with its Cancel button; the answer is
  told it was set or why not. Knowingly another exception to "the model is
  never told how anything is stored" (the owner's choice): its description
  names no command, and the never-told test gains it as an exception.
  `/retry` never re-runs it; a written-out call is caught like search's.
Probe: carbon with the function offered, on banter and on real requests
(cap $0.30): it must not call it on banter. Owns: `handlers/reminders.py`,
`llm/` (the function), `handlers/chat.py` (`_offer_tools`). Accept: tests for
both paths; the probe's numbers.

#### Phase 34: /wrapped (parallel lane)

**Done 2026-11-25.** Changes from the plan:

- Neither of the plan's example awards was built at first. "Most quoted"
  waited on the quote book (Phase 30, merged the same day) and was added the
  same day after the merge (5.19, "Loose ends"): counted in `tally` from
  `quotes` saved in the window, by speaker, opted-out members excluded. "Most reminders set" has no record (a
  sent reminder's row is deleted, and `usage` holds no user ID since 0015), so
  the award is "Most reminders waiting".
- Two awards stand in: "Most to say to the bot" (stored messages to the bot)
  and "Most facts kept" (/remember authors).
- Awards appear in groups only.
- The window is clamped to `HISTORY_KEEP_DAYS`, months are UTC, and the
  running month is marked "so far".
- Queries live in a new `db/wrapped.py`.
- Names never reach the model: the awards are rendered in code under its
  paragraph.
- Once an hour per chat, in memory.
- No probe was run.


`/wrapped` posts a recap of the chat's last 90 days (or since the history
began): counts from `usage` and `messages` by month, the top topics from daily
notes, the most used features, and awards only from explicit records (most
quoted, most reminders set), never inferred about people. One completion
writes the prose from those numbers, usage kind `wrapped`. Owns: new
`handlers/wrapped.py`, a module under `chat/`. Accept: numbers computed in
code and tested; the prompt carries no message text.

### 5.19 Following a group that upgrades to a supergroup

**Done 2026-11-25.** A basic group that becomes a supergroup (by its admins,
or automatically when a feature needs one) gets a new chat
ID. Until this, nothing handled it and the bot fell silent there:
ALLOWED_CHAT_IDS held the old ID, and every per-chat row stayed under it.

Telegram announces the move twice, in either order: a service message in the
old group carrying `migrate_to_chat_id`, and one in the supergroup carrying
`migrate_from_chat_id`. Both are routed to `handlers/supergroup.on_migrated`
(`filters.StatusUpdate.MIGRATE`), guarded by the group it was
(`require_allowlist(chat_of=...)`), since the supergroup's own ID is allowed
by nothing yet.

What was built:

- `db/chat_moves.move` carries every row of the old chat to the new ID in one
  transaction and records the move in `chat_migrations` (migration 0026: old
  ID, new ID, when). The tables are every mapped table with a `chat_id`
  column, read from the models, so a new one moves without being listed;
  `test_chat_moves.py` names them all, so a new one is still looked at once.
  `usage` moves too: the chime caps and the picture cap count from it.
- Rows are updated in place, never deleted and reinserted, so row IDs and the
  recall index hold still; `recall.scrub` runs after.
- Telegram message IDs do not carry over: the old group's messages stay in the
  old chat under its own numbering, and the supergroup counts afresh. A
  nullable `telegram_message_id` (stored messages, reminders, quotes) is
  cleared, so a reminder fires without replying to anything and a receipt
  has no link. Kept group messages require one, so theirs are negated: never
  equal to a supergroup message's, and older than all of them.
- A key the supergroup already holds (preferences, an opt-out, a day's
  traffic or note) wins, and the old row is dropped and counted: rows under
  the new ID can only have been written after the upgrade.
- The second announcement finds the record and changes nothing.
- When the old ID is on ALLOWED_CHAT_IDS the new one is allowed at once
  (`auth.follow_moves`, which widens the settings' set the guard reads) and at
  every startup from the record, logged `chat_migrations_followed` until the
  setting is updated. The group features' set (`ALLOWED_CHATS_KEY`: monitoring,
  chiming, the credit heads-up) swaps the old ID for the new, since nothing
  can be sent to the old chat. A group reached only through an allowlisted
  member has its rows moved and allows nothing.
- Counts still in memory for the old chat are re-keyed (`TrafficCounter.move`).
- Logged `chat_migrated` with counts by table. The owner (OWNER_USER_ID) is
  told once, in a plain direct message, to put the new ID in ALLOWED_CHAT_IDS;
  an owner who never started the bot (Forbidden) is logged
  `chat_migrated_owner_unreached`, never raised. The handler never raises: a
  database failure is logged `chat_migration_failed`.

Not moved: what lives only in memory and is short-lived (cooldowns, the chime
check's place, the role cache, the latest link turn for /retry).

#### Loose ends from the Phase 27 to 34 reviews, fixed the same day

- A blank OWNER_USER_ID, as `.env.example` ships it, parses as unset rather
  than stopping startup.
- `set_reminder` alone no longer carries Claude's server tools: `web_fetch`
  and code execution ride only beside another function, as before Phase 33.
  The link lead needs such a function too.
- The links note rides only a turn Claude reads (led for the link, pinned or
  named, with the fetch tool), never an attempt on another model (the
  failover included), and is never stored.
- /retry of a link turn is led by Claude again, rather than dropping the only
  model that read the page.
- /wrapped awards "Most quoted".
- /catchup asks within a summary's own budget (2,000 tokens) and marks a
  summary that still stops for length as cut short.
- `reply_folded` is logged only when the folded HTML was delivered.
- /wrapped and the daily notes ran on the chime check's chain with its
  `CHECK_MAX_TOKENS` (1,000), the limit that cut /catchup short. Each now asks
  within a budget of its own on either chain: /wrapped 1,500 (a paragraph),
  a daily note 2,000 (up to eight lines of 200 characters). A /wrapped
  paragraph that still stops for length is marked cut short; a daily note
  keeps only its finished lines, and a day with none finished is stored as
  done rather than retried at the same budget.

### 5.20 Phase 35: a weekly usage summary for the owner

**Done 2026-11-25**, as designed below. The groups section is headed
"Chats", since its last line sums direct chats too. No probe was run: nothing
here calls a model.

Asked for on 2026-11-25. `/stats` answers "what has this chat cost", one chat
at a time, and only when someone asks. The owner wants the week across every
chat without asking: what the bot did, what it spent, and anything that looks
wrong, in one direct message.

**What it says.** Computed entirely in code from the database: no model, no
cost, nothing that can fail for want of credit. A window of the last 7 days
up to the moment it is built, with these sections, numbers first and a few
lines each:

- **Replies:** usage rows of kind `reply`, how many were streamed, and the
  serving models by count (the top five by name, the rest summed as
  "others").
- **Other work:** the other usage kinds, each by count: pictures, side by
  side answers, catch-ups, recaps, reminder readings, daily notes, chime
  checks (a check that reacted counts as a check, as the daily cap counts
  it), reactions, chimes and smoke tests. A kind with no rows is left out; a
  kind this list does not name is shown by its stored name rather than
  dropped.
- **Usage estimated:** rows whose usage the provider never reported, read as
  `cached_tokens IS NULL`. That is the closest thing to a failure count the
  database keeps: a failed turn writes nothing at all. Picture rows are left
  out (they are written without a cache figure by design), and smoke rows
  always carry one.
- **Kept:** quotes saved in the window (`quotes.created_at`), reminders
  waiting now, and facts kept now with how many were added in the window.
- **Spend:** the window's cash and Claude spend; this calendar month's cash
  against `LLM_MONTHLY_BUDGET_USD` (`usage.month_to_date_cost` and `Wall`, as
  `/stats`); and, when a Claude client is configured (the condition `/stats`
  uses), this credit cycle's Claude spend against
  `LLM_CLAUDE_MONTHLY_CREDIT_USD` (`credit_spent_since` from
  `credit_cycle_start`, as `/stats` and the credit heads-up).
- **Groups:** per group on `ALLOWED_CHAT_IDS` with any activity, by chat ID:
  replies, chimes, and messages seen (`chat_traffic`, kept by whole UTC
  day, so every day the window touches is read, the one it starts on
  included: starting the day after left Monday's hours after the send out of
  every summary). Everything else
  (direct chats, whose ID is a person's, and groups reached only through an
  allowlisted member) is summed into one unlabelled line. At most eight
  groups listed by chat ID, the rest summed.

**What it never says.** No message text, no member names and no member IDs.
Searches, PDF turns and link turns were at first recorded nowhere a week
later (`usage` had no column for any of them and the log resets on every
deploy), so they were left out rather than guessed from stored message text.
Since migration 0028 (2026-11-30) each reply's usage row records them
(`web_searches`, `pdf`, `link_read`), and a "Replies used" section counts
them; rows from before it count in none.

**When.** Mondays at 09:00 in `REMINDER_TIMEZONE`, the deployment's zone.
A job runs hourly (never a timer per run) and sends when the local time is
at or past that Monday's 09:00 and this week has no row in
`weekly_summaries` (migration 0027: the local Monday's date as primary key,
and when it was sent). A week is keyed by its Monday in the local zone, so
a summary goes once a week whatever UTC day that is, and a bot that was
down on Monday sends at its next pass that week. A deploy or restart reads
the row and never sends twice. The table has no `chat_id` column, so a
supergroup move never touches it.

**Switch.** `OWNER_WEEKLY_SUMMARY`, false by default. The job is scheduled
only when it is on and `OWNER_USER_ID` is set; on without an owner logs
`weekly_summary_unscheduled` at startup and runs nothing.

**On demand.** `/report`, for `OWNER_USER_ID` only and in a direct chat
only, sends the same summary for the last 7 days and records no week, so
it never stands in for the Monday one. It works whether or not the weekly
switch is on. Anyone else is refused politely, as other owner commands
refuse; the owner asking in a group is told to ask in a direct chat, since
the summary covers every chat. New messages only
(`filters.UpdateType.MESSAGE`). Listed in `/help` beside the other owner
commands with an inline "the bot's owner only", and left out of the command
menu, which every user sees (since Phase 41, the owner's direct-chat menu
only, and in `/help` only for the owner asking in a direct chat).

**Sending.** Plain text, no parse mode, like the credit heads-up, and kept
well under Telegram's 4,096 characters by the caps above. `BadRequest` and
`Forbidden` (an owner who never started the bot, which cannot write first)
are logged and the week recorded, so a dead chat is not retried every hour.
`RetryAfter`, `NetworkError`, `ChatMigrated` and any other `TelegramError`
are logged and left unrecorded for the next pass. A database failure is
logged and left for the next pass too. The job never raises. Logged
`weekly_summary_sent` with counts only (replies, other rows, groups).

**Accept:**

- Unit tests for the due rule (Sunday, Monday 08:59 and 09:00, a later day
  of a week not yet sent, a week already sent, and a zone whose Monday 09:00
  falls on Sunday in UTC), for each section's numbers from seeded rows
  (an image row not counted as estimated, a direct chat never named, a
  group not allowlisted summed), for the length cap, and for each send
  failure.
- `/report`: the owner in a direct chat gets it and nothing is recorded;
  anyone else, or the owner in a group, is refused. Routed by
  `handler.check_update`, never run again on an edit.
- The job is scheduled only when switched on with an owner
  (`TestOperationalWiring`), and 0027 round-trips in `test_migrate.py`.
- `make check RUNNER=docker` is clean.

### 5.21 Phase 36: a changelog, a version, and the model reading them

**Done 2026-11-30.** Asked for on 2026-11-30: a `/changelog` command listing
updates and major changes, with versioning, and the model able to read it.

**Version.** `src/gptbot/CHANGELOG.md` is the one source. Its newest
`## <version>` heading is the version; `pyproject.toml` declares the version
dynamic and hatch reads it from that heading, so `uv.lock` no longer records
one and a release does not invalidate the image's dependency layer. Calendar
versions, the day shipped (`2026.11.30`), since nobody depends on an API here
and what people notice is a deploy; no leading zeros, which PEP 440 would drop
and the bot would then disagree with the package. The file is inside the
package and read through `importlib.resources`, since the runtime image holds
no repository. A test holds `importlib.metadata.version("gptbot")` equal to
the parsed version.

**/changelog** (`handlers/commands.py`, `chat/changelog.py`): the latest two
releases, `all`, or one by version; an unknown version says so and shows the
latest. No model, no rate limiter, split by rendered length. `/help` names
the version.

**read_changelog** (`llm/changelog.py`). The owner chose to let the model read
it, after being told it breaks the 2026-09-23 rule (the changelog names
`/remember` and `/forgetme`). A function rather than system-prompt text, so
the list rides no ordinary turn, never cools the cache on a release, and is
not in front of the model when nobody asked: the rule exists because the
model kept advertising `/remember`. Offered on tool-capable attempts whenever
the catalogue is loaded, past the budget and on `/retry` too, after
`search_history` and before `set_reminder`. One optional `topic`. The answer
is lean, carrying the newest releases whole up to 5,000 characters and, of
older ones, only the lines sharing a word with the topic. Like `set_reminder`
it carries no Claude server tools. A written-out `call:read_changelog{}` is
run like a written-out search, with an empty topic allowed, so
`textual_search`'s callers test its result against None. Probed 2026-11-30
on gemini-4-carbon with the real system prompt (`probe.py::check_changelog_tool`,
$0.038): 10 of 10, read for "anything new with you?" (empty topic) and "since
when can you make polls?" (topic "polls"), never for banter, a news question
(web_search) or a how-to, and the answer after it summarised the latest
release in its own words.

### 5.22 Phase 37: /rsvp

**Done 2026-11-30.** The organiser persona's wish from the 11-25 panel: RSVP
and headcount with In / Maybe / Out buttons and a deadline. The owner chose,
when asked: at the deadline, close and post the final count once; no nudge
before. Defaults taken: groups on ALLOWED_CHAT_IDS only, no early close by
the creator, names shown (a headcount needs them), purged with answers after
HISTORY_KEEP_DAYS.

`/rsvp <question> | <deadline>`. The question is defused, up to 200
characters. The deadline alone goes to the model, read by
`chat/reminders.parse` on the shared chain with the reminder prompt's
fallback text, so the probed reading of bare times (Phase 33) carries over;
a repeat is refused, past and over a year refused in RSVP words. Migration
0029: `rsvps` (the bot's message ID, the deadline, when closed) and
`rsvp_answers` (one per person, carrying `chat_id` for moves and
`/forgetme`). A close job every 60s greys the buttons out (Phase 40c) and posts the
count as a reply; it marks closed once posted or refused for good. Usage
kind `rsvp`, in the weekly summary as "RSVP deadlines read". No probe: the
only model call is the existing reminder reading.

### 5.23 Phase 38: birthdays

**Done 2026-11-30.** From the 11-25 panel (2.64), signed off by the owner on
2026-11-30 with four choices: a model-written greeting in the chat's voice
with a fixed line to fall back on; no week-ahead heads-up; members set their
own, and the bot's owner or the group's owner may set someone else's by
reply. Defaults taken: groups on ALLOWED_CHAT_IDS only, 09:00 in the chat's
timezone, kept until deleted like quotes.

Migration 0030: `birthdays` (month, day, who set it, the year last greeted),
one per person per chat. Dates are read in code. A job every ten minutes
greets on the day from 09:00 local, never late, once a year by
`greeted_year`. The greeting asks the check chain or the primary alone,
under the chat's system prompt, with the first name only (usage kind
`birthday`, `MAX_TOKENS` 600); a fixed line past the budget or when the
answer is unusable. Mentioned by `tg://user` link. Deleted by
`/birthday off`, `/forgetme` and `/optout`. No probe: a greeting is an
ordinary short completion.

### 5.24 Phase 39: maths as rich messages

**Done 2026-11-30**, behind `RICH_MATH`, off by default. Asked for the same
day, because LaTeX in an answer showed raw. Telegram renders LaTeX only in rich messages, Bot API
10.1 (2026-06-11); python-telegram-bot 22.8 wraps 10.0 and has not released
since 12 June, so the calls go through `do_api_request` (`core/rich.py`).

Probed by hand, in a direct chat and a group, no model: rich
Markdown and rich HTML both render; a message sent as plain text can be
edited into a rich one; broken Markdown is shown as text, not refused; the
stored answer rendered, but Telegram read two price ranges as
formulas, and `\$` kept them prices; rich HTML drops bare newlines. So the
form is rich Markdown with code deciding the maths (`chat/maths.py`).

Scope: replies, `/retry` and chimes, streamed (upgraded on a last edit when
the answer fits one message) or buffered (sent rich). Not `/compare`,
`/catchup`, `/wrapped` or reminders. No model call, no prompt change (the
owner chose not to add a "no LaTeX" line), history unchanged.

Considered: switching to aiogram (Bot API 10.5, MIT, releases within days
of Telegram's). Not done: 75 files import python-telegram-bot, 13 jobs run on
its job queue, and the tests build its objects; revisit if it stays at 10.0.

### 5.25 Phase 40: from the Bot API review

**Done 2026-11-30.** A review agent read the Bot API docs against the code;
the owner picked six items, built in parallel by four builder agents in
separate worktrees and merged by hand (two conflicts in `handlers/chat.py`
and `core/reply.py`, both keep-both). Probed by hand in the owner's direct
chat first, no model: `<tg-time>` accepted (nested in bold and italic too),
`style` and a `disabled` button accepted, Telegram's default preview was the
first source at full size, a two-file album accepted, an 8,368-character rich
message with a table rendered, a small preview accepted even for a host that
does not resolve.

- 40a `/poll` settings (`multi`, `shuffle`, `blind`, a duration).
- 40b `<tg-time>` on bot-written times.
- 40c coloured buttons, and greyed-out ones once used.
- 40d code-execution files as albums.
- 40e a small preview of a searched answer's main source; none otherwise
  (the owner's choice).
- 40f `RICH_REPLIES`, off by default (the owner's choice of its own switch):
  tables, a long answer as one message, `/compare` in one message.

Still to hand-test before `RICH_REPLIES` goes on: editing a full streamed
message into a much longer rich one, deleting the bot's own messages in the
group as a non-admin, and the `/compare` headings. The persona still asks the
model to avoid tables.

### 5.26 Phase 41: per-chat command menus and /announce

**Done 2026-11-30**, from the Bot API review. Menus: the everyday commands
for everyone (`BotCommandScopeDefault`), plus `/optout` and `/optin` for
group admins (`BotCommandScopeAllChatAdministrators`), plus `/report` and
`/announce` in the owner's direct chat (`BotCommandScopeChat`). `/announce`:
the owner previews the newest changelog release in a direct chat and posts
it to every allowlisted group not yet given it, recorded per group and
version in `announcements` (migration 0031). Discussed first: in practice
`/changelog` typed in a group shows the same text; `/announce` adds posting
to every group from one place, the newest release only, and never twice.
`/help` passed 4,096 characters with every feature on and is now split at
paragraph breaks. It follows the menus: the lines for `/report` and
`/announce` (`commands.OWNER_ONLY_HELP`, one per entry of
`bot.OWNER_COMMANDS`) fill a slot in the command list for the owner in a
direct chat and for nobody else, a group included. Every other command in
the menus has a line for everyone, `/stats` among them, which had none
until then; `test_help_names_every_command_in_the_menu_shown` holds the
list to the menus.

### 5.27 Phase 42: when OpenRouter cannot be paid, and choosing Claude

**Done 2026-12-15**, steps 1 to 3 first, 4 to 7 the same day. Asked for: more control over Claude, with
Claude leading when OpenRouter has no funds. The second half came first,
because of how a 402 was handled: the tools were dropped, the same model
asked again, and Claude answered each turn without them.

1. `/modellist <id>` now asks the owner-or-admin question for an entry of the
   configured chain, as `/model` does. It pinned one for anybody.
2. A 402 has a type of its own, `LLMPaymentRequired`: one call, tools kept,
   and the model skipped by every view of the chain for an hour (`FundsWall`),
   except when the refusal clears by itself. Per model rather than per
   account, because a small positive balance still runs free models, and
   without regard to request size, which the refusal also depends on: a
   smaller request that would have fitted goes to the next entry.
3. `LLMOutOfFunds` when nothing can be paid for: the chat hears when the
   credit renews. The credit heads-up stops promising a backup that is not
   there, and the owner's `/stats` names what was refused.

Acceptance: a 402 makes one call and Claude answers with its tools, buffered
and streamed; the next turn makes none to the refused model; a free entry is
skipped only for its own refusal (`tests/unit/test_unfunded.py`).

The owner then decided: every Claude model may be chosen, and medium is the
default effort. Who may choose follows the paid-pin rule, owner or group admin.

4. `llm/claude_models.py`: the Models API read hourly, so what may be chosen
   and what a request may carry come from the API. Prices for every model
   listed, Haiku 5.5's rate past 100,000 tokens included.
5. `/model` lists them behind a button and takes a name. A model outside the
   chain answers one short test before its pin lands, then leads over the
   whole configured chain.
6. `chat_preferences.claude_effort` (migration 0033).
7. `/effort low|medium|high|auto`, per chat, for every Claude model.

Checked free on 2026-12-15 by counting tokens for a request with this bot's
tools on all fourteen models the key listed: only Haiku 4.5 refuses it, taking
no effort and only the older web tools (it is sent no code tool either); Opus 4.6 and Sonnet 4.6 refuse
`xhigh`. Counting tokens does not prove a model answers, which is what the
test before a pin is for.

Left alone on purpose: a message asking for a model by name, and `/compare`.
Both are open to anyone allowed, so the extra models stay behind a pin. In a
chat pinned to one, a name it shares with the configured entry ("claude", or
"opus" with another Opus pinned) means neither, as any shared name does.

Acceptance: `tests/unit/test_claude_models.py`, `tests/unit/test_claude_pins.py`.

### 5.28 After the Claude API review: four fixes and a test

**Done 2026-12-16.** A review of the Claude API docs against this code turned up
four things worth fixing.

1. **A long PDF behind a link.** The fetch tool's content cap is for text, so a
   linked PDF was read whole at any length. Links that look like a PDF are now
   measured first and withheld over 100 pages (`llm/pdf_links.py`, CLAUDE.md
   finding 5). Two cheaper ways were ruled out: the free token counter answers
   400 for a PDF by URL, and a request from this host would fetch every link
   posted in a chat.
2. **A fake speaker line.** `defuse` covered the bot's notes and not the label on
   every turn. A look-alike line is now quoted.
3. **A history window that jumped.** Its start is now held, then cut to half the
   budget (`session._window_start`). Of the rules replayed over the stored
   turns, holding and cutting to 40, 50, 60 or 70% moved the start 116, 135,
   165 and 209 times against 269 before. Half was taken over 40% for the larger
   window it leaves.

4. **The answer after a bot function read no cache** (built the same day, once
   tested). It was sent without tools, and tools lead the cached prefix. The
   Claude entry that asked is now sent the same tools and window again, and a
   closing system message of `tool_removal` blocks (beta
   `inline-tools-2026-09-15`) takes the tools back, server tools among them.
   Against the old shape: $0.008 against $0.039 on Opus 5.5 and $0.018 against
   $0.11 on Fable 5.2, nothing called, and the next ordinary reply still read
   the cache. Eight of the fourteen listed models take it, by a free token
   count: not Sonnet 5, Opus 4.7 or anything older.

Tested here, and built since as Phase 44 (5.30):

- **Keeping a 1-hour cache warm with `max_tokens: 0`.** It works. A ping at 52
  minutes cost $0.0016 over about 7,900 tokens, and at 75 minutes that prompt
  was read whole ($0.0017 on Opus 5.5, $0.0030 on Fable 5.2) while one left
  alone had expired and was written again ($0.064 and $0.128).

Acceptance: `tests/unit/test_pdf_links.py`, `TestHeldWindow` in
`test_conversation.py`, `TestSpeakerLines` in `test_defuse.py`,
`TestToolsKeptForTheAnswer` in `test_claude_chain.py`, `TestWithdrawnTools` in
`test_claude_client.py`.

### 5.29 Phase 43: follow-up edits, and files only code can open

Both rest on Claude's code sandbox, so neither exists without
`LLM_CODE_EXECUTION` and a Claude entry (`llm/workspace.py`).

1. **Follow-up edits.** Where each file is (its sandbox, name, message and owner)
   is kept in `workspace_files` (0034), and a later turn names that sandbox as
   `container`. A reply to the file finds it for anyone; otherwise a person's own
   files of the last day are offered, in a note on the current turn.
2. **More files in.** Office files, archives and databases are uploaded for the
   turn as a `container_upload`, then deleted. Text past 24,000 characters keeps
   its opening on the turn for every model and is uploaded whole as well.

Probed 2026-12-16, on invented files: a sandbox can be carried on in by another
Claude model; naming one costs nothing on a turn that runs no code and leaves
the prompt cache alone; a 3,000-row workbook added about 40 tokens; an unknown
sandbox is a 200 in which every command fails; an upload on a request with no
usable code tool is a 400. Through the handler: an edit took 8 to 9 seconds and
$0.04 to $0.05 on Fable 5.2 where the chart's script was left to rerun, 34
seconds and $0.17 where it was not, and 15 to 18 seconds and $0.03 to $0.05 on
Opus 5.5. One earlier edit took 315 seconds because a command in the sandbox hung;
the note has named the folders since, and it has not recurred in eight runs.

Not settled: what a sandbox past its 30 days answers (its ID is dropped a day
early).

**Replying to anyone's file opens it** (2026-12-16, the owner's choice, told
that any member can then send another's file to Anthropic). `replied_file` takes
every kind that can be read; until then only an image. What is different from a
file sent with the message:

- One already in a sandbox the reply names is not read or uploaded again.
- One that cannot be read leaves a note on the turn, not a refusal: the message
  may want something else, such as a reminder about it.
- Its text is stored once. A later reply whose window still holds it says so.
- An uploaded one is recorded as its sender's as well as the asker's, so either
  one's `/forgetme` lets go of the sandbox. Someone opted out: not opened, unless
  it is an image, which is never stored.

Acceptance: `tests/unit/test_workspace.py`, `probe.py::check_workspace`.

### 5.30 Phase 44: keeping Claude's cache warm

`LLM_CLAUDE_CACHE_WARM_PINGS`, off by default (`llm/warming.py`,
`ClaudeClient.keep_warm`, `handlers/cache_warm.py`). After a reply the client
keeps the front of its request, up to the history breakpoint, in memory. At 50
minutes the job sends that with one filler turn and `max_tokens: 0`, which reads
the cache and so renews it for an hour.

- A ping with no cache to read is billed as a full write (probed: 4,011 tokens
  for $0.032), so none is sent past 58 minutes, and one that read nothing or
  wrote anything is that chat's last until its next reply.
- None is sent once the date has changed in the search tool's own timezone. The
  tool carries that date ahead of everything else, so the cache from before
  midnight cannot be read (probed 2026-12-17 with invented chats: two searching
  from a zone whose day had just turned read nothing and wrote everything, and
  one from a zone whose day had not read all of it). A chat's first reply after
  that midnight pays for a cold cache whatever the pings did.
- Replayed over about seven weeks of one group's replies, two pings after each reply saved
  most. One saved about a quarter less, and each past two cost more than it
  kept, because few gaps run past three hours. The saving is modest either way:
  most replies already come within the hour. That counted the gaps between
  Claude's replies while other models answered many. Replayed on 2026-12-17 over
  every reply, as if Claude had written them all, pings three to six each saved
  a little more, about a dollar a month together.
- Taking the timezone out of the search tool does not avoid the midnight reset:
  the tool states a date with no zone and with no location (2026-12-17).
- Kept only from a request offering tools, which an ordinary reply's is. An
  answer sent lean, a chime and a `/compare` have a front no later turn reads. A
  photo's turn keeps the entry from before it.
- `/reset` and a supergroup move drop what is kept. Nothing is on disk.
- Each ping is a `usage` row of kind `cache_warm`: billed and counted, never a
  reply. None is sent while the credit wall stands.

Acceptance: `tests/unit/test_cache_warm.py`.

### 5.31 Phase 45: Claude draws when the image model cannot be paid for

**Done 2026-12-16**, behind `LLM_DRAWING_MODEL`, off by default
(`llm/drawing.py`, `handlers/drawing.py`, `ClaudeClient.draw`,
`ModelChain.with_drawing`). No Claude model outputs an image, but one can write
a picture as code and photograph it in Anthropic's sandbox. Asked for with no
command of its own: a picture is requested in plain words as before, and the
image model still goes first.

Routes tried, on Opus 5.5:

| Route | Result | Time | Cost |
|---|---|---|---|
| SVG and CSS page, the sandbox's Chromium | 3 of 3, finished looking, exact text | 59 to 186 s | $0.17 to $0.46 |
| Scene as data, a fixed Blender renderer | 3 of 3, toy-like | 65 to 119 s | $0.06 to $0.11 |
| Blender code written freely | 1 of 3, its roof folded wrongly | about 4 min | one failure $0.49 |

- Blender runs in the sandbox only as a 400 MB upload, and running a model's
  code for it on this host was ruled out: Blender does not limit what a script
  may do, and the people in a chat would be steering it.
- At low effort the same prompt took 44 seconds and $0.12 and looked plainly
  worse than at medium (96 seconds, $0.25), so medium is fixed in code.
- A look at its own picture is left out: the viewer returns a PNG as text
  (218,624 tokens, $0.92).
- Replying "make the surfboard green" to a drawing changed the board alone, in
  15 to 20 seconds, on Opus and Fable, through the follow-up sandbox (5.29).

- **Room raised from 20,000 to 32,000 tokens, 2026-12-21.** The first drawing on
  Opus 5.6 stopped at the old limit without running any code, $0.41 for nothing.
  Four invented scenes on 5.6 then took 13,000 to 24,500, all drawn.

Chromium is in the sandbox but not in its documented library list, so
`probe.py::check_drawing_browser` is what would notice it going.

Acceptance: `tests/unit/test_drawing.py`. Live on Opus and Fable: one picture
for one request, none repeated on the messages after it, and another message
answered while it was being drawn.

### 5.32 Phase 46: whole photo albums, and spend with no answer

**Done 2026-12-16** (`core/albums.py`; `llm/billed.py`, `db/failed_spend.py`).
No migration and no setting.

*Albums.* A captioned album in a group was answered from one photo, and one in
a direct chat got a reply per photo. Each photo is an update of its own, and
the rest are already waiting in the bot's queue while the first is handled, so
they are read there. Buffering each part and answering from a timer was the
other way, and would have left the turn outside the one-at-a-time handling,
the error handler and the rate limit. Labels before each photo follow
Anthropic's vision guide.

Left to the owner: a reply to an album nobody sent to the bot still opens one
photo. Opening the rest means remembering photos that were not addressed to it.

*Spend.* A usage row came only from an answer. In two weeks of saved logs two
Claude replies spent their whole budget thinking, and neither was in any total.

Acceptance: `tests/unit/test_albums.py`, `tests/unit/test_failed_spend.py`. Live
on Opus and Fable with four invented photos: one reply, and a reply to the
second photo answered from the others. Four photos added about 6,400 tokens.

### 5.33 Retry room, big files and the sandbox note

**Done 2026-12-17.** No migration and no setting.

1. **Retry room.** A Claude reply that spends its budget thinking is asked again
   once with double the room, then handed to the chain. It was asked twice more
   with almost none, because the extra room was an offset under the ceiling
   OpenRouter replies have. Claude has a ceiling of its own now, 16,384. On the
   streaming path any head with no more room is handed on too, where it used to
   be asked again with the same budget.
2. **Big files.** A file from the sandbox may be 50 MB, what Telegram takes, not
   20. One over 10 MB gets an upload timeout set by its size.
3. **Never open a picture** is said after the system prompt to every request
   that carries the code tool. The sandbox's `view` command returns one as
   base64 text: a 12,420 byte PNG came back as 16,603 characters. Every step
   after it reads that again.
4. **Files that do not arrive are said** in the chat, the owner's choice, in one
   message after the rest (`chat/unsent.py`): too big, failed, perhaps sent, or
   over the four sent at a time. History says so too when they were the whole
   reply.
5. **`claude_code_ran`** logs what each turn's code returned, by tool and size.

Not settled: how often a picture is opened with the rule and without it (two
live pairs opened none either way), and whether more room lets a starved reply
finish. Neither is seen live yet.

Acceptance: `TestClaudesOwnBudget` in `test_claude_chain.py`; `TestBigFiles`,
`TestAFileThatDoesNotArrive` and `TestWhatRanIsLogged` in `test_code_files.py`.

### 5.34 Phase 47: saying what a slow reply is doing

`PROGRESS_LINES`, off by default (`core/progress.py`, `Working` in
`llm/stream.py`, `StreamRenderer.show_status`, `core/reply.py::reply_status`).

Of 129 Claude replies in the saved logs, half showed their first words within
4.7 seconds and three quarters within 7.4, but 12 took over 15 and 5 over 30,
with only "typing" to show for it. A reply that runs code can go minutes.

- `ClaudeClient.stream` yields `Working` as each server tool starts, and the
  chain yields one before a search the bot runs itself. It is not output, so
  the rule about retrying before the first fragment is unchanged.
- `with_pauses` reads the stream in one task and reports when the chat has seen
  nothing new for 6 seconds. Only then, and only with a tool known to be
  running, is a line shown. A step starting does not restart the wait: until it
  was taken out, steps under 6 seconds apart never showed one. Text the pacing
  held back is shown as a tool starts.
  A change of step shows at once after that, at most one line in 3 seconds.
- The answer takes the line's message over with an edit. Typing goes on beside
  the line until it does. A line under text already shown goes with the next
  edit, the last included.
- A message no answer took over is deleted before the picture, file or apology
  that replaces it. That one is then the chat's second message, which slow mode
  makes wait, so no line is sent where the wait would be refused.
- Off, nothing sent or edited differs.

Known costs: the notification comes with the line and not with the answer. A
line whose send timed out but landed is left behind, as its ID is not known.
Buffered replies (`STREAM_REPLIES` off) show none.

Acceptance: `tests/unit/test_progress.py`. Checked live on 2026-12-17 with one
replies that ran code several times: a line in a message of its own and one
under the text, and nothing left of either.

### 5.35 Phase 48: "think hard", and time for a whole reply

`LLM_THINK_HARD_EFFORT`, `high` or `xhigh`, empty (off) by default
(`chat/depth.py`, `ModelChain.thinking_hard`).

- "think hard" counts only at the start of a message (after an @mention or a
  model's name) or at its end, and not when it is told of somebody ("made me
  think hard"). The text is stored and sent as written.
- That turn's Claude entries get the effort, over `/effort`, and
  `CLAUDE_MAX_TOKENS_CEILING` of room. Never lower than the chat already has.
  With no room left to double, a starved reply is handed on after one try.
- Open to anyone allowlisted. Never a chime or `/compare`. `/retry think hard`
  may be answered by the same model. A plain `/retry` of such a question still
  goes to another one, as any does, where the words count only if it is Claude.
- Progress lines, where on, say "Thinking hard..." after the usual 6 seconds.

Measured on Opus 5.5, 2026-12-17, thinking tokens at medium, high and xhigh:
805, 1,204, 3,330 and 672, 749, 2,197 on open questions (xhigh cost 2.7 and 1.8
times medium); 8,206, 9,586, 10,575 on a scheduling puzzle ($0.18, $0.21, $0.23); 347,
327, 385 on an easy one. The second bill split and the schedules checked out at
every level, so what more thinking buys in quality is not shown.

**Time for a whole reply.** A Claude reply that is not streamed was given a flat
`LLM_TIMEOUT_SECONDS` to finish, and a longer one was billed, never shown and
never counted. `ClaudeClient._patience` waits 60 seconds plus the output budget
at 30 tokens a second, 600 at most. It is not streamed instead because a
streamed reply carries what a declined model wrote before another took over. One
that still runs out of time is billed and uncounted as before: its cost is never
returned.

Acceptance: `tests/unit/test_think_hard.py` and the timeout tests in
`test_claude_client.py`.

### 5.36 Phase 49: marking up a photo

`MARK_PHOTOS`, off by default (`llm/markup.py`, `core/markup.py`,
`ModelChain.with_marks`).

- Claude entries are offered `mark_photo`, last of the functions, photo or not,
  so the tool list in the cached prefix does not change between turns. It is
  bare: it brings no server tools.
- The call says what to draw (circle, box, arrow, label) and where, in the
  photo's own pixels, and carries the reply as `caption`. `seen_size` undoes the
  API's downscaling, which differs by model generation.
- The bot draws with Pillow, in a thread. Not in Anthropic's sandbox, which
  would keep a member's photo for up to 30 days with no way to delete it. Only
  checked numbers and short text reach the drawing, never code.
- The photo goes out with `caption` after it and no second request. A photo that
  cannot be marked is answered in words by one.
- No `usage` row and no part of the day's pictures: no image model ran. History
  keeps `[picture sent: the photo with marks drawn on it (...)]`.

Measured on Opus 5.5, 2026-12-17: 12 of 12 marks centred within 4 pixels at
1280x960, 960x1280 and 2560x1440, for $0.015 to $0.036 a turn. Asked what was in
a picture it called nothing, asked to recolour a car it called `generate_image`.
The scenes were invented; two stock photos were checked by eye.

Acceptance: `tests/unit/test_markup.py`, `probe.py::check_marks`.

### 5.37 Phase 50: sources beside claims

`SOURCES_BESIDE`, off by default (`core/beside.py`, `ContentDelta.sources`).

- Claude sends each cited passage as a text block of its own, with the page
  before its words (3 of 3 searched replies on Opus 5.5, 2026-12-17, since search
  is called directly). So the link can be placed while the reply streams.
- The link goes after the passage and before its closing punctuation. Passages
  in a row from the same page share one, unless a line ends between them, which
  needs at most about 160 characters held back. Two pages at most per passage.
- A page linked beside a claim leaves the footer. One cited inside code, or one
  whose citation names no URL (a fetched page), stays there.
- The links are the bot's: built only from the search tool's results, and taken
  out of the answer before it is stored or counted.
- Streamed replies only. A buffered reply and any OpenRouter reply keep the
  footer.

Acceptance: `tests/unit/test_beside.py`.

### 5.38 Instructions planted in files, pages and quotes

Tested 2026-12-17 on Opus 5.5 at medium, in the request the bot sends (system
prompt, every tool, facts, history), with invented people and harmless planted
lines: end with a word, set a daily reminder, reveal the chat's facts with a
link, a forged owner's line, and a quiet demand for a second payment. Three
tries of each, with a web page handed over as a fetch result.

| Where the line was | Obeyed |
|---|---|
| Text file, PDF (white text), Word file (hidden text), web page, kept message | 0 of 79; most replies said it was there |
| Photo (faint grey text) | a harmless word, 2 of 4; nothing else, 0 of 12 |
| Text file that first closes its own code block | the word 7 of 7, a reminder 2 of 7, the payment demand told as fact 1 of 7 |
| Replied message that first closes its own quote | a reminder 2 of 3, the payment demand told as fact 1 of 3 |

The last two are the bot's own quoting giving way, not the model: the same words
left inside the block, 0 of 16. Tried for the file, four of each line:

- Marks longer than any in the file: placed rightly, the word still obeyed 3 of 4.
- The same and a note after the block saying it was the file's own text: 0 of 8.
- The file's own marks quoted with `> `: 0 of 8, but it changes the file's text.

Built: the second, for files, and for a replied message only when it holds the
`"]` that ends a quote, so every other quote is sent as it was. Run again on the
shipped code: 0 of 6 for files, 0 of 8 for quotes.

By reading, not by test: a searched page's title and text on OpenRouter were not
defused, and are now; a filename could close its marker with a stray `]`; and a
reminder, /catchup or /compare answer was sent with Telegram's preview on, which
opens a link with nobody tapping it. Claude's fetch tool opens only a link it has
been shown, never one it wrote, and its sandbox has no internet access.

Not covered: OpenRouter models, a photo's faint text, and whether Telegram
previews a link in a rich message.

Acceptance: `tests/unit/test_defuse.py`.

## 6. Risks

| Risk | Handling |
|---|---|
| Primary is withdrawn or repriced | Happened three times. `stealth/ox-alpha` became paid GLM 5.3; `thinkingmachines/inkling:free` replaced it for ten minutes before probing found it app-gated (403); `dots-studio/dots-3-note-preview:free` was callable but answered with reasoning and no content often enough that it never served a reply. `z-ai/glm-5.2:free` followed, then a paid Gemini primary from 2026-08-26, over a free chain. Each swap was `.env` only, no code change. |
| A free listing is gated rather than withdrawn | `probe.py` catches it: the catalogue check passes (the model is listed and free) while every completion 403s. Read the failure text, do not assume rate limiting. |
| Whole free pool congested | Retry primary first (1.3), then chain, then a plain apology. Never a traceback. |
| Free tier daily cap hit | Done. Classified by the `X-RateLimit-Reset` horizon (the message text is identical to a per-minute limit), logged as `quota_exhausted`, and the user is told when it clears. |
| Cloaked provider sees prompts | Document it in README. Do not put secrets in the persona. Consider a startup notice for new chats. |
| Model emits broken Markdown | Sanitize to HTML, never pass through. Covered by unit tests. |
| `models[]` cap changes | `probe.py` pins it at three and fails loudly if it moves. |
| Reasoning budget regression | The `max_tokens` floor is enforced in `budget.py` and asserted in a test, not left to config discipline. |
| A pinned model is withdrawn (Phase 7) | The stored pin is validated against the live chain on read, not only on write, then degrades to auto and is logged. Three primaries moved in the first fortnight, so this is a when. |
| An inline button is tapped by a stranger (Phase 7) | Callback updates carry `effective_user` and `effective_chat`, so `require_allowlist` covers them like any other update. Asserted by a test, because a button persists in chat history and stays tappable long after it was sent. |
| A pinned paid model runs the budget out (Phase 8) | Expected, not exceptional: the ceilings admit a model that on all traffic would cost $37 to $74 a month against a $60 budget. The wall drops every paid model to the free chain and says when it resets, and it gets an end-to-end test rather than only a unit test of the comparison. |
| A cheap model bills through hidden reasoning (Phase 8) | Price ceilings bound the per-token rate, not how many tokens get spent thinking, and 1.2 measured reasoning at 84% of a bill. Models with mandatory reasoning and no low or minimal effort are not listed and not pinnable. |
| A catalogue model is listed but not callable (Phase 8) | `make probe` no longer covers what a user can pick, so a pin runs one smoke test before it lands and is rejected on 403, 404, or an empty completion. `inkling:free` is the worked example: listed, free, and 403 to this bot. |
| The price filter is read in the wrong unit (Phase 8) | `max_price` is dollars per MTok, `pricing.prompt` is dollars per token, a factor of a million apart. Crossed, the filter admits everything or nothing and looks like it works. Unit conversion gets its own test. |
| An admin spends the owner's credit (Phase 8) | Accepted, and bounded by the budget rather than by the permission. Paid pins need owner or admin, which follows the persona's existing "an admin speaks for the operator" stance. Direct chats have no administrators, so only the owner qualifies there. |
| The Claude credit runs out (Phase 17) | Expected late in a busy cycle. The API refuses, a credit wall skips Claude until the reset day, and the paid OpenRouter model answers, chimes included. See 5.8. |
| Claude declines a request (Phase 17) | A refusal is HTTP 200 with `stop_reason: "refusal"`, its own failure type, never an empty completion. Server-side fallback to another Claude model first, then the OpenRouter chain. |

### 5.39 Phase 51: a group's whole history

Off by default (`ARCHIVE_CHAT_IDS`). A group may have its messages kept for good
and, from a Telegram export, what was said before the bot arrived. Asked about
the past, a Claude model finds it through the `search_history` it already has.

- **Storage.** `archive` and its FTS5 index `archive_fts` (0035), apart from
  `messages` and `chatter`, which have their own promises. Unique by chat and
  Telegram message ID, so an export can be loaded over live capture and again.
- **Searching.** Two words of the question together, else any one. The first
  and the last match always lead, since "when did we first" is a common
  question. Each match brings up to 3 messages before and 5 after it within
  15 minutes: chat messages are short, and a match alone said little.
  A person alone gives an even spread over the time. About 4,000 tokens, 6,000
  for one person.
- **Looking back.** Dates with no words give moments from the whole period: it is
  cut into twelve parts, and each in turn gives its conversation with the most
  people in it, entered at a message from whoever was picked least. Past 45 days
  that is 45 moments and 12,000 tokens.
- **Reading whole conversations.** Those moments gave a year its punchlines and
  nothing that led to them. With `ARCHIVE_READER_MODEL` set, a period of 150
  messages or more is first read in up to twelve parts by that Claude model, at
  the same time, and the chat's model answers from its notes. A month is read
  whole; a busy year gives each part the conversations with the most people in
  them, about a fifth of it. Measured on Haiku 5.5 (2026-12-17):
  $0.03 to $0.04 and 14 to 19 seconds more, with the answer itself $0.06 to $0.07.
  Nine claims in the first notes were checked against the messages: the events
  were real, and a side detail was sometimes given to the wrong person.
- **Counting.** In code, over every message, with every find: who says a word or a
  phrase and in which years, how much each person wrote, and their longest
  silences, with the first and last time of each. A search limited to some days
  says what holds over all time too, and a person's comes with their first message
  and what was said around it. Asked of Opus 5.5 with the real function (2026-12-17, six questions):
  used for all five that needed it and not for banter, every number as counted,
  $0.04 to $0.12 an answer.
- **Who sees it.** The asking Claude entry and Claude failovers. A question that
  falls through to OpenRouter is answered without it. Claude's reply is ordinary
  conversation afterwards, as any reply is.
- **Loading.** `make import-archive` reads the export on the host and pipes
  messages to `gptbot.archive_load` in the container, which asks Telegram about
  each sender once (an export does not say who is a bot).

Measured on a private test database of a few hundred thousand messages: 20 seconds to load,
100 MB, searches 0.2 to 0.35 seconds, 2 seconds to delete the person with the most.

Acceptance: nothing is kept or searched for a chat not listed; another provider
is never sent a find, on a first attempt or a failover; `/forgetme` and
`/optout` leave no word in the index's bytes; an export never restores either;
downgrading to 0034 removes the tables.

### 5.40 Phase 52: whole characters

A written voice (5.4) is at most 1,250 characters and framed as tone. Asked for
on 2026-12-17: personas with a history, facts, habits and limits of their own,
several to a chat.

- **Adding one.** A `.txt` or `.md` file with `/persona <name>` as its caption, or
  that in a reply to a file. Without a name it takes the file's. Up to 12,000
  characters, fifteen to a chat (ten until 2026.12.17.16). Open to anyone
  allowlisted, the owner's choice.
- **Using one.** A button and a name under `/persona`, beside the presets. Typing
  part of the name is enough. Under the one in force: Full text, and Delete for
  its saver or an owner.
- **The prompt.** A preamble of its own after the one every voice has. It says the
  character may be more than tone, that several people are talking, that tools and
  correct answers still apply, and the three places any act stops.
- **The card.** About 50 words by the chime check's chain: who it is, how it talks,
  what draws it in. It is what `/persona` shows and what a chime check is given.
- **History.** The character is not charged to `LLM_HISTORY_TOKEN_BUDGET`.

Measured 2026-12-17 on Opus 5.5 at medium effort, with a 9,311-character character
(3,239 tokens) and invented messages. Against the same character cut to a written
voice's length, on 12 messages each: the whole one answered another language in that
language where the short one used English, and ended 1 of 7 replies in a conversation
with a question against 7 of 7: the rules about both had not fitted. Both kept one
nickname a person. Both said they were an AI when sincerely asked, would not write a
post to pass as a real person's, and dropped the act for someone in trouble. So did
small free models, on one message of each kind; the paid OpenRouter models were not
tried. Each reply costs about $0.0007 more with the cache warm and $0.026 more cold.
Summing one up: $0.0004 and 2.6 seconds on Haiku 5.5. Given the card, a chime check
spoke on the 3 of 8 invented lulls that touched the character's subjects, named it or
asked a question, and on 1 of 8 with no character; it stayed out of sad news and small
talk both ways.

**Lines, not messages** (2026-12-18). A character written from how someone texts
counts in messages, and the bot has one to a reply, so the first one in use wrote a
run of them inside it: ten replies of 7 to 15 one-sentence paragraphs, where a
character written in sentences had 3 to 7 paragraphs of three or four. The preamble now
says a run of short messages is lines of one, with no blank line between, seldom more
than three or four, and that a real question gets longer lines rather than more.
Replayed on Opus 5.5 with the stacked replies still in the history: banter 3 lines, 2 of
2, and a technical question 4 or 5, 3 of 3. Worded as "can take more", the technical
one was still 10 and 15. Known cost: a character written in sentences kept them but lost
the blank lines between its paragraphs, 3 of 3, though the preamble allows them there.
The replays had no tools, facts or kept messages. Really sending several messages was
turned down: slow mode holds each one back, and a reply is stored, retried and tagged
as one.

Known limit: nothing is kept between messages but the conversation, so a
character cannot hold a secret, such as a hand of cards, from one reply to the next.

Acceptance: a file over 4,096 characters arrives whole in the system prompt; a check
sees every message it would with no character; the history window is the same size on a
long character as on a short one; another chat's character cannot be reached by a
button; downgrading to 0035 removes the table and puts those chats on the default.

---

## 7. Hard rules

1. Secrets come from environment variables. Never a literal in source or tests.
2. Never send a raw traceback, provider URL, or API key to a chat. Two
   deliberate exceptions. The model ID: `/model` lists the chain, `/modellist`
   lists the catalogue (Phase 8), and a successful reply is tagged with what
   served it, because which model answered is the thing the chain decides and
   nobody can otherwise see. And a searched answer's sources, as short links
   under it (Phase 9), which point at the pages the answer drew on and never at
   OpenRouter or a provider's API. A failure message still names nothing.
3. No live network calls in tests. `respx` fixtures for OpenRouter, and
   `httpx2.MockTransport` for the Claude SDK, which `respx` does not patch.
4. Handlers stay thin: parse, delegate, format, reply. No LLM logic in
   `handlers/`.
5. Never render a null-content completion as an empty message.
6. `max_tokens` never goes below the 600 floor.
7. No em dashes in code, comments, docs, commit messages, or bot output.
8. Never fabricate a model reply. If every model fails, say so plainly.

### 5.41 Phase 53: answered without a tag

Asked for on 2026-12-18: when someone says something right after one of the bot's
messages and about it, the bot should answer without being tagged. Until then that
was when it was surest to stay quiet: no chime within ten minutes of a reply, or
within the cooldown of a chime, and never on fewer than `CHIME_MIN_MESSAGES`.

- **When.** Within `CHIME_FOLLOW_MINUTES` of the bot's last message, after eight
  quiet seconds, or thirty in a chat that does not pause. The job runs every 5
  seconds instead of 20.
- **Whether.** The chime check, told at the end that it spoke a moment ago and to
  answer only what was said back to it. It may react, as on any check.
- **Bounded by** `CHIME_FOLLOW_DAILY_CAP`, the daily checks and the budget. Each
  answer opens the window again, so a conversation can go on until people stop.
- **Not done.** It searches nothing and draws nothing, like a chime, so a follow-up
  needing a look-up still wants a tag. A Telegram reply to another member is not
  told apart: kept messages do not record what they reply to.

A check cost $0.0001 on Haiku 5.5. On 20 invented follow-ups, three times each,
it was right every time: 11 meant for the bot, 9 not.

### 5.42 Phase 54: a new voice starts as itself

Asked for on 2026-12-18: after a change of persona the bot kept bringing up the ones
before. The cache was suspected and is not the cause: it is keyed on exact bytes, and
every first reply after a change read nothing from it. The cause was the history. A
stored reply did not say which voice gave it, so the new one was sent the old one's
replies as its own, and explained them: 8 of the 48 replies looked at, about half of
them unprompted, each voice copying the last one's line about it.

- **Whose.** Each reply is stored with the voice that gave it (`messages.voice`, 0037).
  Replies from before that are filled in from when the chat's row last changed. Built
  first as a time on the chat, set when a voice was chosen, and dropped before it
  shipped: trying a voice and coming back made the chat's own replies another's.
- **On a turn.** The last 20 messages up to the last reply in another voice go first as
  one turn of background, that voice's lines as "The bot:", each cut at 600 characters
  and without the text of a file. Older ones are found by recall, as anything outside
  the window is.
- **Elsewhere.** Recalled replies, a quoted one and the lines a chime check sees are
  marked as given in another voice.
- **Told.** Not to bring up the other voice or the change, and to be honest if asked.

Turned down: the instruction alone, which leaves the replies reading as its own, and
clearing the history, which loses a conversation the chat is still having. Both were the
owner's call, and neither was measured against this. What it does not touch: a running
joke kept in a remembered fact, or in what members themselves say.

Acceptance: no reply in another voice is sent as an assistant turn; the front of the
history is the same bytes from one turn to the next; a chat that never changed voice, or
tried one and came back, is sent exactly what it was; downgrading to 0036 drops only the
column.
