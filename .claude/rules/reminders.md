---
paths:
  - "src/gptbot/chat/{reminders,clock}.py"
  - "src/gptbot/db/reminders.py"
  - "src/gptbot/llm/reminder.py"
  - "src/gptbot/handlers/reminders.py"
  - "tests/unit/test_{reminders,reminder_tool,reader_times}.py"
---

# Reminders

(PROJECT_PLAN.md 5.4, 5.15, 5.18.)

## Read by the model, checked in code

- `chat/reminders.py` validates the JSON, the tense and the horizon before anything
  is stored, whether a Claude attempt was held to `READING_SCHEMA` or an OpenRouter
  one was only asked for the shape. The confirmation names the time understood and
  carries a Cancel button, because a misread "5" is only catchable by the person.
- The model writes a wall-clock time with no offset and code localises it: asked for
  an offset it would have to know daylight saving months off. Clock times are the
  chat's (`/timezone`, defaulting to `REMINDER_TIMEZONE`), and a stored zone is
  validated on read. Every stored time is UTC, since SQLite drops an offset without
  converting and `due()` compares text.
- Repeats (`REPEATS`, `days:03` for weekdays, `every:120` for minutes, 60 at least and
  refused under, never rounded): after each send it moves to `next_time` strictly after
  now, from its anchor in the zone it was set in, so a bot down a week sends one, not
  seven. `ends_at` stops a series. `next_time` never raises, and a series it cannot
  place ends alone: the job walks every chat's rows in one pass.

## Delivery

- A job polling the table every 20 seconds, never a timer per reminder: only the row
  survives a deploy. Plain text, so it arrives with every model down or the budget
  spent.
- Catch `BadRequest` before `NetworkError` when sending: python-telegram-bot makes the
  first a subclass of the second, and a chat that is gone must be dropped, not retried
  every pass.

## Set by reply

- `/remind <when>` as a reply links back: `telegram_message_id` is the replied message.
  A request naming only a time takes the replied text (defused, one line, the
  highlighted part if any). Code puts it in after reading (`interpret(fallback=...)`),
  never the reading model, because the text's own time words would be read. A bare time
  with no reply is refused with `NOTHING_NAMED`.
- A forum topic's opening service message is no anchor. An opted-out member's replied
  words are linked and never kept (`handlers/reminders.py::anchor_for`).

## Set by the model (`set_reminder(request)`, `llm/reminder.py`)

- Offered after every function but `mark_photo`, on tool-capable attempts whenever the
  catalogue is loaded, past the budget too. The setter (`setter_for`) runs `/remind`'s own
  core and posts the usual confirmation before the answer. A stored reminder whose
  confirmation cannot be posted is deleted.
- The answer is lean, with a note saying it was set or why not. The why is a
  code-written phrase (`chat/reminders.refusal_kind`, `llm/reminder.REASONS`), never
  `/remind`'s sentence, which names commands and can quote the reading model.
- The stored question ends with what became of it (`llm/reminder.asked_note`): with no
  sign in history that it was dealt with, models set it again on every later message. On
  the question, not the answer, where a model would learn to write the line instead.
- It wins over any other function in the same response, or the answer could claim it was
  set. Two calls set the first, and the note says the rest were not.
- `/retry` offers it inert ("redo"), and its note states only what the table shows. A
  written-out `call:set_reminder{...}` is caught like a search.
