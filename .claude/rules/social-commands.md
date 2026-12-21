---
paths:
  - "src/gptbot/handlers/{games,quotes,rsvp,birthdays,wrapped}.py"
  - "src/gptbot/chat/{quotes,rsvp,birthdays,wrapped}.py"
  - "src/gptbot/db/{quotes,rsvps,birthdays,wrapped}.py"
  - "tests/unit/test_{games,quotes,rsvp,birthdays,wrapped}.py"
---

# /poll, /roll, /quote, /rsvp, /birthday, /wrapped

## /poll and /roll (PROJECT_PLAN.md 5.18, `handlers/games.py`)

- **Telegram's own, with no model in either.** A native anonymous poll of 2 to 12
  options, every limit read from PTB's `PollLimit`. The question is always the first
  segment, so a missing one is refused rather than promoting an option. It stays
  anonymous, so `allow_adding_options` is never sent. No table, no poll handler, no
  result post, which would be a notice nobody asked for.
- Settings are a last segment of settings words only (`read_poll`): `multi`, `shuffle`,
  `blind` and one duration (`30m`, `2h`, `3d`). Any other word keeps the segment an
  option, and so do fewer than two options left, or another option itself
  settings-shaped (`How long? | 1h | 2h | 3h`). `blind` needs a duration, because nothing
  in the bot closes a poll, and a duration outside `PollLimit.MIN_OPEN_PERIOD` and
  `MAX_OPEN_PERIOD` is refused. `reply_poll` sends only the settings given.
- `/roll a | b | c` (2 to 6 options, `MAX_ROLL_OPTION_LENGTH` each) maps options to faces
  before the roll, from count and order alone (`faces_for`): equal runs from 1, a spare
  face rolled again up to `MAX_ROLLS`. Never a remainder, which favours the first
  options. The face is read from the message Telegram returned (`dice.value`), and the
  verdict waits `SETTLE_SECONDS`.
- Both send through `core/reply.py` (`reply_poll`, `reply_dice`). Neither draws on the
  rate limiter or is stored. Text goes through `defuse` before any check. Logs
  (`poll_posted`, `poll_refused` with a `reason`, `dice_rolled`, `dice_refused`) carry
  counts, faces and setting names, never the words.

## The quote book (PROJECT_PLAN.md 5.18)

- **Kept until deleted, and holds members' own words**, the owner's choice: the purge and
  `/reset` leave it, and `/help` says so. The ways out are the Delete button (saver,
  speaker, the bot's owner or the group's owner, never a group admin), `/forgetme` (the
  sender's quotes, and their ID as the saver of others'), and an owner's `/optout`.
- `/quote` as a reply saves that text, or the part highlighted. Alone it posts one,
  skipping the last five shown. `/quote <words>` and `/quote @name` search in Python with
  recall's `terms` and `_same_word`, never FTS.
- Refused in so many words (`quote_refused` with a reason, never the text): no person
  behind it, any bot, a forward, no text, over 600 characters, someone opted out, a repeat
  from the same speaker, a full book (1,000), a group not allowlisted as a whole.
- Text and name are defused before they are stored. A posted quote never prints the
  speaker's @handle, and one inside the line gets a word joiner after the @, or every
  random draw would ping someone. No model reads the book.

## /rsvp (PROJECT_PLAN.md 5.22)

- **The creator's, and closes once.** `/rsvp <question> | <deadline>`, only in a group on
  `ALLOWED_CHAT_IDS`, checked with `allowlisted_group`, never just the guard. Names are
  shown; the same tap again takes an answer back; a change of mind keeps the place.
- Only the deadline goes to a model, read like `/remind` (`reading.parse`, the budget wall,
  the rate limit, usage kind `rsvp`). A repeat is refused, and refusals are worded from
  `refusal_kind`, never `/remind`'s sentences.
- A tap is judged against the deadline itself, not the close job's mark. The job (every
  60s) greys the buttons and posts the final count once, as a reply, the owner's choice.
  Marked closed only once posted or refused for good (`BadRequest` before `NetworkError`;
  a day of failures gives up). A redraw that meets flood control is skipped, never slept.
- The row is stored before the send and deleted if the send fails. Purged with its answers
  `HISTORY_KEEP_DAYS` after it was made, or at a later deadline. `/forgetme` and `/optout`
  take answers back.

## /birthday (PROJECT_PLAN.md 5.23)

- **Greeted once, on the day, in the group.** Your own, in a group on
  `ALLOWED_CHAT_IDS`; the bot's or group's owner sets someone else's by replying. Read in
  code, never a model: day and month only, and a numeric date that reads either way round
  is refused. Kept until deleted (`/birthday off`, `/forgetme`, `/optout`), and `/help` says
  so.
- A job every ten minutes greets from `GREET_HOUR` in the chat's timezone, never late; 29
  February on the 28th in other years. `greeted_year` is on the row, so a deploy never
  greets twice.
- Written by the check chain or the primary alone, in the chat's voice, from the first name
  and nothing else (usage kind `birthday`). Past the budget, on an `LLMError`, or for an
  empty, written-out or cut answer, a fixed line. A written one is kept in memory until
  sent, so a retry pays once. It mentions by `tg://user` link, never the ID. Nothing enters
  `messages`.

## /wrapped (PROJECT_PLAN.md 5.18)

- **Counted in code, and written by a model that sees no one.** The last 90 days, clamped
  to `HISTORY_KEEP_DAYS` (`usage` is never purged, so it must not count months whose
  messages are gone).
- Numbers come from `messages` (when and who, never the text), `usage` by kind (a whitelist
  in `chat/wrapped.FEATURES`), the daily notes and, in groups, the awards. Awards come only
  from explicit records: messages to the bot, facts kept, reminders waiting, quotes saved.
  Never "most reminders set", since a sent reminder's row is gone. Never anyone in
  `chat_optouts`.
- The one completion, on the chime check's chain or the primary alone, gets counts and
  defused topic lines only. `chat/wrapped.MAX_TOKENS` (1,500), usage kind `wrapped`, shown
  with `wrapped.CUT_SHORT` when it stops on `length` (`cut_short` on `wrapped_posted`). Past
  the budget, or when the write-up fails, the numbers go out alone and say so.
- Once an hour per chat, in memory, released when nothing was posted. Known gaps: a
  chime-promoted message counts toward "messages to the bot", and only `/optout`, not
  `/forgetme`, keeps someone out of the awards.
