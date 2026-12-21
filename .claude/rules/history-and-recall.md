---
paths:
  - "src/gptbot/chat/{recall,receipts,notes,memories,archive}.py"
  - "src/gptbot/db/{history,recall,notes,memories,archive}.py"
  - "src/gptbot/llm/{history,lookback}.py"
  - "src/gptbot/handlers/{memories,notes,archive}.py"
  - "src/gptbot/archive_load.py"
  - "scripts/import_archive.py"
  - "tests/unit/test_{recall,receipts,daily_notes,memories,memory_integration,archive,history,history_tool}.py"
---

# What is kept, found again, and forgotten

## Retention

- `messages` are kept `HISTORY_KEEP_DAYS` (90, the owner's choice), then deleted by
  an hourly job (`commands.purge_history`) across every chat. Anything that tells
  people how long reads the number through `commands.keep_days`, never a literal.
- Deliberately left alone by the purge: `usage` (spend per chat, nobody's ID),
  `quotes`, `birthdays`, `saved_personas` and `archive`. It does take `rsvps` and
  their answers, once past their deadline as well.
- **Deleting conversation must scrub the recall index.** Triggers make a deleted row
  unfindable, but FTS5 keeps its words until segments merge, and `secure-delete` did
  not change that. Anything that deletes or rewrites `messages` calls
  `db/recall.py::scrub`, which runs `optimize`. The tests check the index's raw
  bytes, because a byte search of a large index misses prefix-compressed words.
- **A batch migration on `messages` drops the recall triggers** with the old table.
  Recreate all three in the same migration;
  `test_the_recall_triggers_exist_at_head` fails otherwise.

## Facts (`/remember`)

- **Nothing is inferred about people: a fact is kept only when someone asks.**
  `/learn`, which guessed, was removed by the owner's choice. Anything that brings
  inference back needs a kept pile with its own allowance, a way out members can
  use, and a log line on every refusal.
- Old posts' `mem:keep:` and `mem:forget:` buttons may name an ID a remembered fact
  now holds, so `handlers/memories.py` answers them, deletes nothing and removes the
  buttons.

## Recall, every turn (PROJECT_PLAN.md 5.7)

- Each turn searches `messages_fts` for the words of the question, and the best
  exchanges from before the window ride the current turn as background: never the
  system prompt, never stored, no role on the speaker, a header that names no
  mechanism. The window is charged `HISTORY_RECALL_TOKENS` found or not.
- Search only below `window_floor`, never filter after a LIMIT: a topic discussed
  today otherwise fills every candidate. Nobody opted out is recalled.
- **Receipts** (PROJECT_PLAN.md 5.17, `chat/receipts.py`): the header asks for `[E2]`
  after a sentence that uses one, never a bare `[2]`, which is how web results are
  numbered. Every known mark is taken out outside code before anything is shown or
  stored (`MarkFilter` holds a stream's `[` until it knows), and the used ones become
  the "Earlier:" footer. Per-turn recall and `search_history` share one registry.
  Every path showing a reply composed with recall resolves them: replies, `/retry`,
  a chime and `/compare`.

## search_history (PROJECT_PLAN.md 5.13, `llm/history.py`)

- `search_history(query, from_date, to_date, person)`, offered after `web_search`
  and `generate_image` and before `set_reminder`, while recall is on and the budget
  is not spent. Composed after the turn (`handlers/chat.py::_with_history`) because
  it finds only what lies before the window, so its answer is never lean.
- **It is a look-up, not the turn's one function** (`_ToolOutcome.looked_up`,
  `ModelChain._having_used`): the request after it still offers the others, so a turn
  is three requests at most and never searches history twice. Offered nothing, the
  model looked up what "this" was and then said it could not draw it.
- It runs `db/recall.search`: stems, opt-outs, a period of days, or a period alone. A
  written-out call is caught like a search (`probe.py::check_history_tool`).
- **`person`** is a name, @handle or ID, matched against every stored label that
  person has had (`recall.labels_for`). Anyone may ask about anyone, the owner's
  choice; someone opted out is never found. With no words, or none found, it gives
  what they said spread over the whole time (`said_block`, `PERSON_TOKEN_CAP`). A
  search for just a member's name brings that too (`recall.named_by`). Logged
  `history_search_person`, counts only.

## Daily notes (PROJECT_PLAN.md 5.14, `HISTORY_DAILY_NOTES`)

- **Topics, never people, and they go with what they summarise.** Off by default. An
  hourly job writes yesterday's for each chat with `HISTORY_NOTES_MIN_MESSAGES`
  stored that UTC day, on the chime check's chain or the primary alone, skipped past
  the budget, usage kind `note`, within `chat/notes.MAX_TOKENS` (2,000).
- It reads `messages` only, never `chatter`, which was promised 24 hours, leaves out
  opted-out members, and labels speakers Person 1, Person 2.
- Only "- " lines are kept; an empty day is stored as "-" so it is not retried. One
  that stops on `length` keeps only its finished lines (`cut_short` on
  `note_written`), and with none finished is stored as "-", since a retry would most
  likely stop again, billed.
- They ride the recall block first, from `notes_fts` (built in `create_all` too,
  excluded from autogenerate, optimised by `recall.scrub`).
- Deleted by the purge and `/reset` with their conversation, and every note of a day a
  person spoke goes on their `/forgetme` or `/optout` (`notes.forget_speaker`): in
  code, not trust in the prompt. `/help` says so while they are on.

## The archive (PROJECT_PLAN.md 5.39, `ARCHIVE_CHAT_IDS`)

**A group's whole history can be kept for good, and only Claude is shown it.** Empty
by default. The owner's choices: everyone's messages, people who left included;
Claude only; the group told before it starts. The group must also be on
`ALLOWED_CHAT_IDS` with `/monitor` on.

- When a Claude entry calls `search_history` the archive is searched too, and what it
  finds is `_ToolOutcome.claude_only`, so `_shown_to` takes it out of any other
  attempt. **Never put it in anything stored, a job's prompt, recall or the chatter
  block:** those reach every model. Only a Claude entry that can search one is offered
  `HISTORY_TOOL_WHOLE`; everyone else's `HISTORY_TOOL` keeps its bytes.
- `/reset` and the 90 days leave it alone. `/forgetme` and `/optout` delete that
  person's and write `archive_forgotten`, in every chat, so an export loaded later does
  not bring them back. Both scrub `archive_fts`.
- Every find opens with how far back the search looked, and a miss is that alone
  (`chat/archive.COVERED`): told nothing, the model asked for the export again.
- **Numbers are counted in code and ride every find** (`counts` in
  `handlers/archive.py`). Never let the model count from what it read. **Dates narrow
  what is read, never what is known:** a search with dates also gives the counts over
  all time and the first of all (`first_of`), since the model guesses at a year and
  told someone they had never written.
- With dates and no words, `moments` shares what is read over twelve parts of the time
  and the people in them. Evenly spaced messages made a year out of whoever wrote most.
- **A look back is read whole first** (`ARCHIVE_READER_MODEL`, off by default,
  `llm/lookback.py`): up to twelve readings at once, 20,000 tokens each, write notes,
  and the chat's model answers from those beside a few moments. The reader is Claude
  with nothing beneath it, at low effort in 8,000 tokens (at 3,000 and medium, 8 of 12
  stopped part way). Its notes are never stored, and a reading that fails leaves the
  moments. It sometimes puts a detail on the wrong person, which the header says.
  `TELLING` stands last in the block: in the header it was ignored. One `usage` row of
  kind `lookback` for all the readings.
- Dropped before storing: bots, inline bots' words, anything key-shaped
  (`chat/archive.kept_text`). An export is read by `date_unixtime`, never `date`, which
  is the exporter's local time.
- **Join it to its index with CROSS JOIN, index first:** left to choose, SQLite took 46
  seconds against 0.2. Time any change to a query here on a table of a few hundred
  thousand rows, since no test would notice.
- Log counts, and a database error by its kind only: its text quotes the message.
