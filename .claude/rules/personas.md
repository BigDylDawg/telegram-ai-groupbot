---
paths:
  - "src/gptbot/chat/persona.py"
  - "src/gptbot/handlers/personas.py"
  - "src/gptbot/db/personas.py"
  - "tests/unit/test_{persona_presets,saved_personas,voice_change}.py"
---

# The system prompt and the voices

## The base prompt

- **In a group, a reply is a few sentences unless someone asked for more.** The
  depth paragraph of `SYSTEM_PROMPT` makes that the default and keeps a long reply
  for someone who asked for substance. A chosen voice sets length where it says so
  (`VOICE_PREAMBLE`). Keep the sentence saying Telegram's limit is handled by
  splitting. `test_a_group_gets_a_few_sentences_unless_someone_asked_for_more`
  pins it.
- **The model is never told how anything is stored or remembered:** no command
  names and no mechanism, in the prompt, any voice, or the header on the facts
  ("[Known about people here]"). It is told only never to claim it has saved or
  will remember something. Told more, it advertised `/remember` in chat.
  `test_the_model_is_never_told_how_anything_is_kept` checks every voice.
- Three exceptions, each the owner's choice knowing this rule: `search_history`
  says older messages can be searched, `set_reminder` says a reminder can be set,
  and `read_changelog` hands over a changelog that names commands, only when the
  model asks. No description or note of theirs names a command, and the test checks
  them too.

## A chat's voice (`/persona`)

- A key in `chat_preferences`; `chat/persona.py` appends the voice to the system
  prompt rather than replacing it. Every preset's full prompt is built once at
  import, so a preset is as byte-stable as the default. Validate a stored key on
  read, degrading to the default and logging `persona_stale`. There is no coding
  or work preset on purpose.
- A written one, `/persona <text>` (anything naming no preset, `custom` optional),
  is open to anyone allowlisted, stored in `persona_text`, 1,250 characters at
  most. A member put it in the system prompt, so it goes after the base prompt and
  the preamble, framed as a member's request and fenced (`clean_custom` strips the
  markers). Log it as `persona=custom`, never its text, and show it escaped. A row
  holding only written text is still a choice (`_drop_if_empty`).

## A whole character, saved from a file (PROJECT_PLAN.md 5.40)

- `/persona <name>` as a text file's caption, or as a reply to one, saves up to
  12,000 characters, fifteen a chat, and puts it in force. It needs a
  `MessageHandler` of its own, because a `CommandHandler` reads no caption. Anyone
  allowlisted may add, switch to and read one; only its saver or an owner replaces
  or deletes it.
- It is a `Character`, a kind of `Custom`, under `CHARACTER_PREAMBLE`, which says
  where any act stops: an AI when sincerely asked, plain with someone in trouble, a
  parody never passed off as a real person. Keep that there: the file's author may
  not have written it. It also says a run of short messages is lines of one reply.
- **Only its card goes everywhere.** Whole in a chime check it left room for no
  messages, so the check gets its name and `card` (50 words, usage kind `persona`),
  or its opening when no model can write one. Whether to chime follows the card, the
  owner's choice. Charged to the history budget it cost
  a third of the window (`uncharged_tokens`). `/persona` shows the card and Full
  text sends the file.
- `chat_preferences.persona` holds `saved:<id>`, read with the chat's own ID, and
  the table is `sqlite_autoincrement`, so an old button never names a later
  character. Kept until deleted: the purge and `/reset` leave it, `/forgetme` and
  `/optout` clear only whose it was. Logged `persona=saved`, never its name.
- Never commit one about a real person, in a test, an example or a doc.

## A reply given in another voice (PROJECT_PLAN.md 5.42)

- Sent as `assistant` turns, replies in an old voice are taken by the new one for
  its own. So every reply is stored with `messages.voice` (`persona.voice_id`), and
  one with none reads as the voice in force. Anything new that stores a reply says
  whose it is.
- Up to the last reply in another voice, `compose` sends the newest `BEFORE_ROWS`
  (20) messages as one user turn (`_as_background`), those replies as "The bot:"
  and its own as "You:", and leaves the rest to recall. It goes first and is the
  same bytes every turn, so it is cached. Read from the replies, not from when a
  button was tapped, so trying a voice and coming back changes nothing.
- Each of those messages is one line with its speaker's role on it, so a file's text is
  left out: nothing would keep it apart from its sender's words. What became of a
  reminder or a picture outlives the cut.
- Anything new that shows a stored reply to a model asks
  `recall.in_another_voice`. Recall and a quote say so, and a chime check says
  `YOU_BEFORE`, since it must still know what the bot has said. Those rows go
  shortened, so nothing may be called already in the history for being in one
  (`chat._sent_whole`).
- The preamble and header say not to bring the change up, and to be honest if
  asked. Logged `voice_changed_before`, a count.
