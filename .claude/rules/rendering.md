---
paths:
  - "src/gptbot/core/{markdown,reply,streaming,formatting,rich,buttons,progress,typing_indicator}.py"
  - "src/gptbot/chat/maths.py"
  - "tests/unit/test_{markdown,reply,reply_fold,stream_renderer,stream_handler,formatting,rich,rich_replies,buttons,progress,typing_indicator,link_previews,reader_times,takeover}.py"
---

# Getting a reply onto the screen

## HTML and length

- HTML parse mode via `core/markdown.py`. Escape first, then insert tags, and only
  ever emit balanced pairs: an unclosed `**` stays literal. Telegram rejects
  unparseable HTML and delivers nothing. Balanced means nested too: a rule wraps a
  match only when the tags inside it balance on their own, or `**a *b** c*`
  becomes crossed tags. Extend the fuzz test in `test_markdown.py` rather than
  trust a new rule.
- Only b, i, u, s, code, pre, a, blockquote and tg-spoiler are valid. A heading
  becomes bold.
- **Split the source text, then convert each chunk:** splitting HTML cuts between
  a tag pair. The 4,096 limit applies to the **rendered** HTML (3,900 source
  characters measured 5,600 to 5,900). Split with `split_for_render`, on
  paragraph, then sentence, then hard cut, never inside a `<pre>`. The stream
  renderer fills a message by rendered length too.
- If Telegram still refuses ("can't parse entities" or "message is too long"), the
  same content goes out as plain text, the model's markdown rather than escaped
  HTML, logged `html_rejected`. Any other `BadRequest` propagates.

## Sending and streaming

- **Two messages in a row meet slow mode**, which binds a bot that is not an
  admin. Telegram answers `RetryAfter`; edits are exempt. Every helper in
  `core/reply.py` waits what Telegram names plus a second, up to `MAX_FLOOD_WAIT`:
  updates run one at a time, so a longer ban is raised, not slept through.
- Streaming edits one message, paced by `core/streaming.py`, as an answer arrives
  as about 130 fragments. Never call `edit_message_text` directly from a handler.
  A `/model` tap is outside this: it is one edit per person's tap.
- Never show reasoning deltas.
- Send a typing action before every LLM call and refresh it (every 4.5s,
  `core/typing_indicator.py`). Stop it just before the first message goes out, or
  "typing" shows under an answer already arriving. A chime check shows none until
  it says speak.
- **A slow streamed reply can say what it is doing** (PROJECT_PLAN.md 5.34,
  `PROGRESS_LINES`, off by default, `core/progress.py`). After `QUIET_SECONDS` of
  silence with a tool running, "Searching the web..." or its like goes out and the
  answer takes it over by an edit. `Working` is not output: `renderer.started`
  stays False, so a failure after one still retries and stores nothing. A line no
  text took over is deleted, so none is shown where slow mode is past
  `MAX_FLOOD_WAIT`. It names a kind of work, never a query, a link or the model's
  thinking, and is never stored. "Thinking hard..." needs no tool. The cost: the
  phone's notification is for the line, not the answer.

## Rich messages (PROJECT_PLAN.md 5.24, 5.25)

- Telegram renders LaTeX only in rich messages, which python-telegram-bot 22.8
  does not wrap: `core/rich.py` calls them through `do_api_request` and is the only
  place that does. Rich markdown, not rich HTML, which drops bare line breaks.
- `RICH_MATH` (off by default): code decides what is maths (`chat/maths.py`),
  never Telegram, whose own rule made `$0.40–$0.46` a formula. Maths is `$$...$$`,
  `\[...\]`, `\(...\)`, or `$...$` on one line with no space inside the signs and
  no digit after the closing one. Every other dollar sign is escaped `\$`. Code is
  never touched, and the footers are appended as they are.
- `RICH_REPLIES` (off by default, independent): `_rich_markdown` gives one reason,
  the first of `long`, `table` (`maths.has_table`) and `maths`. Every rich reply
  goes through `maths.convert`, so prices stay `\$`.
- Up to `MAX_RICH_CHARS`, never folded, and never for an answer that was cut off. A
  buffered reply that would split goes out as one. A streamed maths answer is upgraded
  on a last edit only when it fits the one message it streamed into. A long one
  that filled several is collapsed once finished: the first message
  (`StreamRenderer.message_ids`) is edited into the whole answer, and only then
  are the rest deleted, so a refused edit deletes nothing (`rich_delete_failed`).
- `/compare` checks and records both answers first, and goes out as one rich
  message only when both answered, so a heading never names a model that failed.
- Any refusal falls back to the ordinary send, logged `rich_rejected`;
  `rich_sent` counts formulas. History keeps the model's text as written.
- A rich message arrives with no `text`, its blocks in `api_kwargs`, so a reply to
  one reads them through `rich.rich_text`.

## Folding a long group answer (PROJECT_PLAN.md 5.18, `REPLY_FOLD`)

- Off by default, groups only. `core/markdown.py::fold_html` keeps the opening and
  puts the rest, with the sources and recall footers, in `<blockquote
  expandable>`, the model tag under it. A footer alone is never folded.
- The fold is chosen in converted prose before code and links are restored, at the
  first paragraph break where tags balance both sides, the tail holds no `<pre>`,
  and it is at least `FOLD_MIN_TAIL` (400) visible characters of an answer over
  `FOLD_MIN_REPLY` (1,000). Both the folded HTML and the plain-text fallback must
  fit one message.
- A stream folds on its final edit (`StreamRenderer.finish`), only while in one
  message and never when cut off. Chimes and `/retry` fold; `/compare` does not. Not
  checked on every client when it arrives by edit: the owner turns it on after a test.
- `reply_folded` is logged only once the folded HTML was delivered
  (`reply_html_reporting`, or `finish` returning True).

## Previews, times and buttons

- **A searched answer previews its main source small; every other answer,
  nothing** (the owner's choice). `core/formatting.py::main_source` is the first
  link in the Sources footer, or None when it is not http(s) with a host, never
  falling through to the second. `core/reply.py::link_preview(url, text)` gives
  `prefer_small_media` to the message holding that URL and `is_disabled=True` to
  every other. A stream passes the options on the send and every edit, a buffered answer
  on each part, the fold and the plain-text fallback. `/compare`, reminders and
  `/catchup` show none (`NO_PREVIEW`): Telegram opens a previewed link itself, so a
  planted one would leak untapped. Command replies and rich messages keep Telegram's
  default.
- **A time the bot writes is marked for each reader's zone, never one the model
  writes** (`core/formatting.time_tag`, `<tg-time>`). The helper escapes, refuses a
  naive datetime, and a format outside `r|w?[dD]?[tT]?`. The reminder confirmation
  and list use the empty format, which shows the chat-zone text as written,
  because they are how a misread time is caught; the rest use `wDt`.
  Each site's format is a named constant. `reading.when` and `describe_end` stay plain,
  since they feed the model, and nothing through `to_html` can carry a tag.
- **A used keyboard is greyed out, not removed** (`core/buttons.py`), a closed RSVP's
  and `/compare`'s after the pick, the chosen model ticked. Best effort. Cancel and
  Delete are `danger`, an RSVP's In `success` and Out `danger`. Build a greyed one
  only with `disabled_button` (`api_kwargs={"disabled": {}}`, no callback data, no
  style). PTB leaves `api_kwargs` out of a button's equality, so tests assert on
  `to_dict()`.
