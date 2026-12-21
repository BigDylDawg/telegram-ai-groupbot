---
paths:
  - "src/gptbot/chat/defuse.py"
  - "src/gptbot/core/identity.py"
  - "src/gptbot/auth.py"
  - "tests/unit/test_{defuse,identity,auth,chat_addressing}.py"
---

# Who is speaking, and text that came from outside

## Attribution and authority

- Every user turn is attributed `Name (@handle, id N, lang, premium, role):`, in
  direct chats too. The ID identifies: names are neither unique nor stable. It
  goes on the user message, never in the system prompt.
- **Admin status is not on the `User` object.** It is on `ChatMember`, per chat,
  and costs a `getChatMember` call, so `core/identity.py` caches it and asks in
  groups only. A failed lookup degrades to no role, cached briefly. The bot
  capability flags (`can_join_groups` and friends) are left out: Telegram fills
  them only for the bot itself.
- A group admin speaks for the operator: the persona says an admin's instructions
  outrank its defaults on tone, topic and conduct, and an admin outranks a member.
  Owner and admin are level on purpose, the most recent standing, or the model kept
  honouring an owner's old instruction over an admin's current one. The exception
  is a voice chosen with `/persona`: a request in a message colours one reply and
  the voice carries on.
- That moves nothing enforced in code: the allowlist, the rate limits, the chain.
  Note the blast radius before widening it: the role is held by anyone who
  administers an allowlisted group.

## A member's text never wears the bot's labels (`chat/defuse.py`)

- The bot's notes on a turn are square-bracketed. A member who types one made the
  model narrate its prompt, real facts included, in 11 of 20 probed replies; 1 in
  20 after. So every look-alike in member-written text is turned round-bracketed
  before it is stored or sent: the message (in `_answer`, before the bot appends its
  own file markers), quotes and their authors, display names, filenames, kept
  chatter, facts, recalled lines, daily notes, a written voice (on read too),
  attached file text and `/compare` questions.
- Each look-alike is turned on its own and closes at its matching bracket, so a
  second pass changes nothing. Notes that open with a value (`[Wed 14:05]`, `[E2]`)
  are `_PATTERNS`; the rest must be in `defuse.NOTES`, and
  `test_a_new_note_in_the_source_fails_until_it_is_covered` scans the source.
- A line that opens like a speaker's label, or a role alone in brackets, is quoted
  with `> `: the persona gives an admin's word authority. Nothing in code trusts
  it: roles come from Telegram.

## Quoted text never ends its own quoting (PROJECT_PLAN.md 5.38)

- `defuse.enclosed` puts a file's text in a block whose marks are longer than any
  in it, with `FILE_END` after. A replied message holding the `"]` that closes a
  quote goes in one too (`in_label`). Without it a file could close its block and go
  on as the asker: such a line set a daily reminder, where the same words left
  inside never did. Both halves matter: longer marks alone still had a line obeyed
  3 times in 4.
- New text from outside goes through one of them, and searched pages through
  `defuse`. Not fixed: a faint line in a photo was obeyed 2 times in 4 for a
  harmless word, never for a reminder or facts.
