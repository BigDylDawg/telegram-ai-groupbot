---
paths:
  - "src/gptbot/handlers/{announce,weekly,credit_notice,supergroup}.py"
  - "src/gptbot/chat/{weekly,credit_notice,changelog}.py"
  - "src/gptbot/db/{announcements,weekly,credit_notices,chat_moves}.py"
  - "src/gptbot/llm/changelog.py"
  - "src/gptbot/CHANGELOG.md"
  - "tests/unit/test_{announce,weekly,credit_notice,chat_moves,changelog,changelog_tool}.py"
---

# Menus, releases, unasked posts, the owner's summary, supergroups

## The changelog is the version (PROJECT_PLAN.md 5.21)

- `src/gptbot/CHANGELOG.md` ships inside the package (`importlib.resources`), and its
  newest `## <version>` heading is the version, read by the build too
  (`[tool.hatch.version]`), so `pyproject.toml` and `uv.lock` never carry one. Calendar
  versions, no leading zeros, `.1` for a second release that day.
- Lines are for the people in the chat: no costs, no deployment settings, nothing about a
  group. The bot reads it aloud.
- `/changelog` uses no model. `read_changelog` is offered after `search_history` and
  before `set_reminder`, whenever the catalogue is loaded, and is bare
  (`claude._BARE_FUNCTIONS`). Its answer is lean and bounded
  (`chat/changelog.MODEL_CHARS`).

## Menus and /help (PROJECT_PLAN.md 5.26, `bot.menus`, `bot.set_menus`)

- The default scope gets the everyday commands, chat administrators also `/optout` and
  `/optin`, and `OWNER_USER_ID`'s own chat `/report` and `/announce`. A refused menu is
  logged `command_menu_failed`, never a failed startup.
- `/help` shows the owner-only lines (`commands.OWNER_ONLY_HELP`, one per entry of
  `bot.OWNER_COMMANDS`) only to the bot's owner in a direct chat. It lists every other
  command in the menus (`test_help_names_every_command_in_the_menu_shown`), and is split at
  paragraph breaks (`commands.help_parts`), never trimmed: no test may cap its length.

## Posts nobody asked for in the moment

The credit heads-up, an `/rsvp`'s count, a birthday greeting and an `/announce`, and, where
switched on, `/chime` with its follow-ups (`group-watching.md`) and the owner's weekly
summary (below). Anything else posted unasked needs the owner's sign-off the same way.

- **/announce** (PROJECT_PLAN.md 5.26): the bot's owner only, in a direct chat. It previews
  the newest numbered release with Post and Cancel; Post sends it to every group on
  `ALLOWED_CHAT_IDS` not yet given that version, waiting out slow mode. A group is recorded
  in `announcements` only once its post went out. A preview for a version no longer newest
  posts nothing. No model.
- **The credit heads-up** (PROJECT_PLAN.md 5.10): a job every two minutes tells each
  allowlisted group, never a direct chat, when this cycle's Claude spend passes 80% of the
  credit, when the wall stands, and when Claude has answered since. Plain text, no model,
  nothing in `messages`. It promises a backup only when one can be paid for
  (`ModelChain.has_backup`).
- `credit_notices` rows stop a deploy repeating or losing one, since the wall lives in
  memory. "Back" counts only a Claude success after the wall's own expiry, or a reply in
  flight posts "back" and then "out" again.
- Sending from a job: catch `BadRequest` and `Forbidden` (recorded, not retried) before
  `NetworkError` (retried next pass).

## The owner's weekly summary (PROJECT_PLAN.md 5.20, `OWNER_WEEKLY_SUMMARY`)

- **Counted by code, sent plain, and names no member.** Off by default, only with
  `OWNER_USER_ID` set. From Monday 09:00 in `REMINDER_TIMEZONE`, once per week, keyed by
  local Monday in `weekly_summaries`, so a deploy never sends twice and a bot down on Monday
  sends later that week. `/report` is the same on demand, recording no week.
- Counted from `usage`, `quotes`, `reminders`, `memories`, `chat_traffic` and
  `model_prices`, and the money read with `/stats`'s own functions
  (`month_to_date_cost`, `credit_spent_since`, `credit_cycle_start`, `Wall`), never
  recomputed.
- The OpenRouter balance (`OpenRouterClient.balance`, `GET /credits`) is read live and goes
  only here, never `/stats` or anything a group sees, the owner's choice;
  `test_only_the_owner_summary_reads_it` holds that. A failed read is a line saying so
  (`openrouter_balance_unreadable`).
- "Usage estimated" is `cached_tokens IS NULL`, picture rows left out. What replies used
  comes from the reply's own row (`web_searches`, `pdf`, `link_read`), never guessed from
  text.
- Allowlisted groups are named by chat ID; direct chats, whose ID is a person's, and groups
  nobody listed are only summed. Models and groups are capped (five and eight named), or a
  "message is too long" would be recorded as told and lose the week. `BadRequest` and
  `Forbidden` are recorded; any other `TelegramError` and any `SQLAlchemyError` wait for
  the next pass. Never raises.

## A group that becomes a supergroup (PROJECT_PLAN.md 5.19)

- **Followed, not lost** (`handlers/supergroup.py`, `db/chat_moves.py`). Telegram announces
  the new chat ID in both chats, in either order. The first moves every row of every table
  with a `chat_id` column to it in one transaction, by UPDATE so row IDs and the recall index
  hold still, scrubs the index, and records the move in `chat_migrations`; the second does
  nothing.
- Telegram message IDs do not carry over: a nullable one is cleared and a kept group
  message's is negated, never left pointing at some other message. So a moved RSVP's
  final count stands alone. A key the supergroup already holds wins. `weekly_summaries` has
  no `chat_id`, so a move leaves it alone.
- The handler is guarded by the old chat (`require_allowlist(chat_of=...)`), and never
  raises. A move whose old ID is on `ALLOWED_CHAT_IDS` allows the new one
  (`auth.follow_moves`, at once and at every startup, logged `chat_migrations_followed`),
  and the group features' set swaps the old ID for it.
  Logged `chat_migrated`; the owner is told once to update `ALLOWED_CHAT_IDS`.
- Until then a send to the old ID raises `ChatMigrated`, a bare `TelegramError`, so
  reminders and credit notices wait for the next pass.
- **A new table keyed by chat moves by itself, but fails `test_chat_moves.py`** until someone
  decides whether it holds a Telegram message ID.
