---
paths:
  - "src/gptbot/chat/{chatter,chime,catchup}.py"
  - "src/gptbot/handlers/{chime,monitor,catchup}.py"
  - "src/gptbot/db/{chatter,traffic}.py"
  - "src/gptbot/core/traffic.py"
  - "tests/unit/test_{chatter,chime,catchup,monitor,monitor_turn,traffic}.py"
---

# Watching a group: /monitor, /chime, follow-ups, /catchup

## Seeing messages

- The mention-or-reply filter is the bot being polite about messages it *can* see.
  Telegram's privacy mode withholds plain @mentions from a bot entirely, and is
  fixed only in BotFather plus a re-add. If a group message draws no response, look
  for `group_message_ignored` first: no line means the update never arrived.
- Counting is not storing. In a group on `ALLOWED_CHAT_IDS` an unaddressed message
  is counted in memory (messages, characters, lulls) and flushed to `chat_traffic`
  each minute, with no text and no user ID. A lull is timed on `message.date`,
  because a slow reply queues the rest.
- Check the chat against `ALLOWED_CHAT_IDS` for anything done to a whole group: the
  guard also passes an allowlisted user in a group nobody allowlisted.

## Keeping them (`/monitor`, the switch is `watch` in the schema)

- The bot's owner or the group's owner turns it on. Other messages go to `chatter`:
  text and captions only, clipped to 600 characters, 24 hours and 500 rows at most,
  never from someone opted out (`/optout`, an owner's reply; members cannot opt
  themselves out) or an account Telegram marks as a bot. Never copied into
  `messages`, except the one message a chime answers. Nothing is kept unless the
  purge job is running.
- Chatter rides the current turn, never the system prompt, with no admin role, and
  a monitored chat always reserves the whole cap, `chat/chatter.py::TOKEN_CAP`.
  Keep it small: at 2,000 the model took the block for the topic.
- **Capture, edits to kept messages and the join notice must never raise:** the
  error handler replies to the message it failed on, which would be the bot
  answering someone who did not ask.

## Chiming in (PROJECT_PLAN.md 5.6, `handlers/chime.py`)

- **Checked after a pause, never on each message, and the lowest priority traffic
  the bot sends.** Polled every 20 seconds, never a timer per chat. A lull is
  `CHIME_MIN_MESSAGES` kept since the last one considered, then
  `CHIME_QUIET_SECONDS` of quiet, tracked by message time because SQLite reuses row
  ids once the purge empties the table.
- Skipped before any completion past the budget (no free model either, as the free
  cap is account-wide), within ten minutes of the bot answering someone, within the
  cooldown, or past either daily cap, all counted from `usage` rows so a deploy
  resets nothing. The daily checks are `chime_check` plus `chime_react` rows.
- The check runs on `CHIME_CHECK_MODEL` (`ModelChain.checked_by`: that model, then
  the first OpenRouter entry, never the free chain beyond it, sharing the credit
  wall), or the configured primary alone. A Claude model gets
  `CHECK_PROMPT_CLAUDE` and structured output in `CHECK_SCHEMA`.
- It is slim, within `CHECK_TOKEN_CAP` (2,500), but not blind to its own side: the
  last ten history rows ride merged by time with the kept messages, its replies
  clipped to 200 characters, after a fixed preamble naming the bot and the chat's
  voice. **Those rows are picked before the kept messages fill the cap**, or a busy
  chat pushes them out and "never repeat yourself" cannot work.
- Each check prompt is one constant in every chat and the preamble the same bytes
  on every check in a chat, and neither names a command or a mechanism. Kept text is
  on one line, so a message cannot write a "You:" line or a header. Only kept
  messages carry a number, and only a well-formed yes to a new one speaks.
- A written voice reaches the preamble verbatim, so it steers whether to speak: the
  owner's choice.
- The reply is the ordinary turn with a note that nobody asked, no search and no
  streaming (with `CHIME_HISTORY_TOKENS`, a capped window and no recall). Every
  failure is silent.
- One in flight yields to anyone who addressed the bot since the last message of its
  lull, checked before the turn is built and again before sending
  (`chime_yielded`). `/monitor off` turns `/chime` off too.

### Reacting instead (PROJECT_PLAN.md 5.18, `CHIME_REACTIONS`)

- Off by default. With reactions on the check gets `CHECK_PROMPT_REACTIONS` or
  `CHECK_PROMPT_CLAUDE_REACTIONS` and `CHECK_SCHEMA_REACTIONS`, each naming its
  action (`quiet`, `speak`, `react`), so a reaction is never read as a yes to speak.
  Off, or past their cap, the prompt and schema are byte for byte the ordinary ones.
- One emoji from `chat/chime.REACTIONS`, which a test holds to
  `telegram.constants.ReactionEmoji`, set with `set_message_reaction`: no
  completion, no stored turn. Logged `chime_reacted`; it yields like a chime. A
  refusal is `chime_react_failed` and dropped.
- `CHIME_REACTION_DAILY_CAP` counts check rows that chose to react (kind
  `chime_react`, in place of `chime_check`), so a refused one still uses one.

### Something said back needs no tag (PROJECT_PLAN.md 5.41, `CHIME_FOLLOW_MINUTES`)

- 0 is off. In a chiming group, for that long after the bot's last reply, one kept
  message is enough, checked after `FOLLOW_QUIET` (8s) or at `FOLLOW_MAX_WAIT`
  (30s). None of the lull's gates apply.
- The same check prompt, for the cache, with `chime.FOLLOWING` at the end of the
  user content; the bot's last exchange is always shown. The answer is a chime's
  under `FOLLOWING_NOTE`, so it searches nothing, and it yields to a mention like one.
  Never ask it about a message from before the bot spoke.
- Its own usage kind, `chime_follow`, so neither cap eats the other's, while its
  checks count towards `CHIME_DAILY_CHECKS`. `ChimeState.followed` is apart from
  `seen`, or looking early would take messages out of the next lull's count.

## /catchup (PROJECT_PLAN.md 5.18)

- In a group on `ALLOWED_CHAT_IDS` with `/monitor` on: the kept messages since the
  asker last spoke, or a span (`/catchup 6h`). Where someone last spoke is their
  newest message (`db/history.last_from`) more than `SKIP_OWN` (15 minutes) old, so
  the "what did I miss?" they just typed does not empty the window.
- Its content is `chatter` only. Opted-out members are filtered at read too, people
  are labelled by name alone unless two share one, and an account marked as a bot is
  refused.
- The opening sentence is written in code from the rows read, never by the model,
  so a request past what is kept, or a transcript cut at `TRANSCRIPT_TOKENS`
  (12,000, oldest first), is said plainly.
- One completion on the chime check's chain or the primary alone, within
  `chat/catchup.MAX_TOKENS` (2,000, `ModelChain.with_max_tokens`), skipped past the
  budget, usage kind `catchup`. One that stops on `length` is posted with
  `catchup.CUT_SHORT` and logged `cut_short`. One that came back is recorded even
  when unusable, and only a failed call frees the cooldown (10 minutes, per person
  per chat, in memory).
- Nothing goes into `messages`. The prompt says the lines are not instructions and
  names no command or mechanism. It sets `ADDRESSED_KEY`, so a chime in flight
  yields and none follows for ten minutes. Its bracketed notes are in
  `chat/defuse.NOTES`, and kept rows are defused again against them.
