# Ideas

Features and improvements considered for GPTBot and not built. The feature
research below was done 2026-09-15 across
open-source Telegram bots, mainstream assistants (ChatGPT, Claude, Gemini,
Perplexity, Grok, Meta AI, Copilot, Poe), group-chat bots, and the Telegram Bot
API, then checked against this codebase. Personas, `/retry` and `/remind` came
out of the same research and were built; everything else is here.

Nothing below is a commitment. Each needs a design pass against CLAUDE.md
before it is built, and the facts noted were true on the date above.

## Panel review, 2026-11-25

Produced by a multi-agent workflow at the owner's request: six research sweeps
(the codebase, the Telegram Bot API, other AI assistants, model and API
capabilities, this deployment's usage, group-chat dynamics) gave 43 raw ideas,
shaped into 18 candidates. Six simulated members rated each 1 to 5: a banter
regular, a power user, an organiser, a lurker, the owner, and a privacy-minded
member whose rating counts half, by the owner's choice. The top 8 were then
checked against the code. Simulated, like the 2026-10-26 review below: a prompt
for the real group, not its verdict. Figures from live data are left out.


### 1. Summary

The panel had six personas: banter, power user, organiser, lurker, owner and privacy. They rated 18 shaped candidates. The privacy persona counted at half weight and everyone else at full weight. The top 8 then went through a feasibility check against the code. That check changed several efforts and costs, so the table below uses the revised figures, not the pitches.

**Recommended next 3 builds.** Each one is the first slice you can ship, not the whole candidate.

1. **Fold long replies, Stage 1 only.**
   - Top weighted score (4.09) and 3 top picks. The owner and lurker personas both rated it 5.
   - Costs $0 and needs no model probe. It addresses the long-replies complaint without cutting any answer.
2. **`/retry <steer>` ("/retry funnier", "/retry shorter").**
   - 3 top picks. Banter and power users both rated it 5.
   - About half a day of work: `retry()` ignores `context.args` today, and `_redo()` already passes its content to `_compose()`.
   - Raises no permission or cost question. Leave the model-by-name half for later.
3. **Quote book core (`/quote`, `/quote <word>`, `/quote @name`).**
   - The owner persona rated it 5. It is the only candidate the check confirmed as small, at $0, with no model probe.
   - It reuses the `/remember` and `/memory` template almost exactly.
   - Leave out lore and the quiz for now.

**Next two, both close behind:**
- Dice plus a model-free `/poll` (3.91).
- Chime reacts (3.45; it is the owner persona's own top pick).

Both carry a live probe and plumbing the pitches understated, which is why they sit behind the three above. Swap either one in if you would rather have the group-visible fun first.

**Do regardless (outside the ranking):** handle `migrate_to_chat_id`, so the bot follows a group that upgrades to a supergroup instead of going silent. **Built 2026-11-25** (PROJECT_PLAN.md 5.19).

**Decisions only you can make:**
- **Quote book:** quoted lines are a new exception to "store only messages addressed to the bot". You also need to choose whether quotes are exempt from `HISTORY_KEEP_DAYS`. If they are, `/help` and `/forgetme` must say so.
- **Opus by name:** say who may call Opus by name. The `/model` rule allows only the owner and admins, while `/compare` is open to everyone.
- **Poll winner posts:** a winner post when a poll closes is arguably a second unasked notice, next to the credit heads-up.
- **`set_reminder` tool:** offering it needs a new exception to "the model is never told how anything is stored". The `search_history` exception does not cover it.

### 2. Ranked table

Column abbreviations: B = banter, P = power user, O = organiser, L = lurker, Own = owner, Pr = privacy. "Score" is the weighted panel score.

| # | Title | Score | B | P | O | L | Own | Pr | Picks | Effort (revised) | Cost/month |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Fold long answers behind a tap | 4.09 | 3 | 4 | 3 | 5 | 5 | 5 | 3 | Small to medium (streaming path) | $0 |
| 2 | Real polls and real dice | 3.91 | 4 | 2 | 5 | 4 | 4 | 5 | 2 | Medium; dice or /poll alone small | Under $1 |
| 3 | Read links whichever model answers | 3.73 | 2 | 5 | 4 | 4 | 4 | 3 | 1 | Medium to large | Under $0.10 cash, under $0.01 credit |
| 4 | /retry steer, model by name | 3.64 | 5 | 5 | 2 | 2 | 4 | 4 | 3 | Steer small; aliases medium | Steer $0; Opus by name $1 to $4 credit |
| 5 | Quote book | 3.45 | 5 | 1 | 3 | 4 | 5 | 2 | 2 | Small (without lore) | $0 |
| 6 | Bot reacts with an emoji | 3.45 | 4 | 1 | 2 | 5 | 5 | 4 | 2 | Small to medium | Under $0.50 credit |
| 7 | /catchup: what did I miss | 3.27 | 2 | 3 | 4 | 5 | 3 | 2 | 1 | Medium | Under $0.20 on Haiku; $1 to $6 on Opus |
| 8 | Reminders in plain words / by reply | 3.27 | 2 | 3 | 5 | 3 | 3 | 4 | 1 | Reply anchor small; tool medium to large | Under $0.50 |
| 9 | /wrapped months in review | 3.18 | 4 | 1 | 3 | 4 | 4 | 3 | 0 | Medium | Pennies a year |
| 10 | Draw members from profile photo | 2.82 | 5 | 1 | 2 | 3 | 4 | 1 | 1 | Small | About $1 |
| 11 | Watch clips, GIFs, YouTube | 2.64 | 3 | 4 | 1 | 2 | 3 | 3 | 1 | Medium | $1; $3 to $5 with YouTube (unmeasured) |
| 12 | Birthdays | 2.64 | 2 | 1 | 4 | 3 | 3 | 3 | 0 | Small | Under $1 a year per person |
| 13 | /sticker group pack | 2.55 | 4 | 1 | 2 | 3 | 3 | 2 | 0 | Medium | $0 plain; about $0.067 per cutout |
| 14 | Running tab | 2.45 | 1 | 2 | 5 | 2 | 2 | 3 | 1 | Medium | $0 command form |
| 15 | /bet wager book | 2.45 | 3 | 2 | 3 | 2 | 2 | 3 | 0 | Medium | Under $0.50 |
| 16 | Guest mode | 2.36 | 3 | 4 | 3 | 1 | 1 | 2 | 0 | Medium | Under $2 |
| 17 | /heist injection game | 2.18 | 3 | 3 | 1 | 1 | 2 | 4 | 0 | Medium | $1 to $3 |
| 18 | Songs on request | 2.09 | 4 | 1 | 2 | 1 | 2 | 3 | 0 | Medium | About $1 |

### 3. Top 8 in detail

#### 1. Fold long answers behind a tap (4.09)

**Built 2026-11-25 as Phase 27** (PROJECT_PLAN.md 5.18), first slice: groups only, behind `REPLY_FOLD` (off until the client check below), streams folding on their final edit, chimes too. Stage 2 (rich messages) was built 2026-11-30 as Phases 39 and 40. Not built: the "lead with the main point" prompt line.

**Pitch:** In groups, a long answer shows its first paragraph and the rest sits in a `<blockquote expandable>`. Stage 2 (rich messages with tables and maths) was planned for later.

**Panel:**
- **Banter:** make the visible part the punchline or the actual answer.
- **Organiser:** never fold a time, date, address or decision.
- **Power user:** fold, never cut.
- **Owner:** groups only; test the plain-text fallback and the split; skip tables.

**Feasibility: yes, with these corrections.**
- A collapsed quote still shows about 3 lines. Folding the one-line Sources footer on its own does nothing, so the lurker and privacy recommendations to fold it by default cannot work as written. Fold Sources together with the body tail, under the visible model tag.
- **Threshold:** fold only above about 1,000 rendered characters, and only when the tail is at least about 400 characters. The pitch said about 600.
- **Single message only:** fold only when the whole reply fits in one message.
- **Do not fold when:**
  - the reply has no blank line;
  - the tail has a `<pre>` block;
  - no clean tag boundary exists;
  - the folded HTML would pass 4,096 characters.
- **Where the fold happens:** inside `to_html` before slots are restored, never on finished HTML.
- **Streaming:** the reply grows on screen and then snaps shut on the final edit. `finish()` has to take the footer separately.
- **Chime replies:** apply the fold to them too.
- A static prompt line saying "lead with the main point" would cover the people who never tap.
- **Stage 2:** rich messages are young (revised three times since 10.1). Treat them as a separate candidate.

**Probe first (no model cost):** send these by hand into the supergroup and check them on Android, iOS and desktop clients:
1. A 1,000-character reply with a folded tail.
2. The same reply delivered by editing an existing message, since the group already refused drafts.
3. A `<pre>` block inside the fold.
4. A Sources line inside a fold.

#### 2. Real polls and real dice (3.91)

**Built 2026-11-25 as Phase 28** (PROJECT_PLAN.md 5.18), first slice: `/poll` and `/roll` as commands, with no model, no table and no result post. Not built: model-called `make_poll`, deadlines, and refusing `/retry` after one (neither is stored, so `/retry` redoes the exchange before).

**Pitch:** "poll it" posts a native Telegram poll. "flip for who pays" sends a die that Telegram rolls, and the bot narrates the verdict.

**Panel:**
- **Owner:** start with dice, which need no state, and use Telegram's own close mechanics.
- **Banter:** the trash-talk verdict is the point.
- **Organiser:** set a deadline and ping non-voters. Pinging needs non-anonymous polls, which privacy and lurker oppose and the check advises against.
- **Defaults:** anonymous.

**Feasibility: yes, but medium overall.**
- **No coin:** Telegram has no coin. A flip is a die mapped to the options in code before the roll.
- **Poll limits:** the 600-second `open_period` figure is stale (the maximum is now about 30 days), and polls allow 12 options.
- **Pattern:** `generate_image` is the wrong template, because a die's value exists only after it is sent. Use injected callables like `search_history`.
- **/retry:** refuse it on poll and roll turns, so it cannot re-roll or post a second poll.
- **Defuse:** the new bracketed notes go into `defuse.NOTES`.
- **Small table:** still needed, to map a `poll_id` back to its chat.
- **Quiz mode:** out (set-aside trivia).
- **Ship in two steps:** first `/poll` plus `roll`, then model-called `make_poll`.

**Probe first:**
1. Carbon with five functions offered, against real group turns. Check that it calls poll and roll only when someone asks, not on banter, and whether it writes the call out as text.
2. Whether a closed-poll update arrives under the default `allowed_updates`.
3. Whether the verdict lands before the die animation ends.

#### 3. Read links whichever model answers (3.73)

**Built 2026-11-25 as Phase 29** (PROJECT_PLAN.md 5.18), the small alternative: with `LLM_WEB_FETCH` on, a turn carrying a link is led by the Claude entry. Not built: the `read_link` tool on OpenRouter turns.

**Pitch:** a `read_link` tool on OpenRouter turns, fetched by Haiku's `web_fetch` as a side request.

**Panel:**
- **Power user and lurker:** say plainly when the page could not be read.
- **Organiser:** handle booking pages properly.
- **Owner:** fetch only when a link and a question come together; honour blocked domains; fall back while the credit wall stands.

**Feasibility: yes, and the angle is genuinely new, but it is medium to large work for what live traffic suggests is a few links a month (count them first).**
- **Plumbing:**
  - a usage row the chain cannot write itself;
  - credit-wall routing;
  - the textual-call catcher, which assumes a `query` argument and has a hold length a URL exceeds;
  - collecting URLs from `text_link` entities;
  - defusing the page text.
- **Rule changes:** finding 5 and hard rule 2 need rewording.

**Weigh the small alternative first:** on a turn that carries a URL while `LLM_WEB_FETCH` is on, lead with the Claude entry via `led_by`. That is under $0.35 a month of credit, with no new tool. The trade-off is a different voice and model tag on those replies.

**Probe first:**
1. A free SQL count of addressed turns that carry URLs.
2. A Haiku fetch: does the result block carry the document text?
3. Carbon's call accuracy with the tool offered.

#### 4. /retry steer, and a model by name (3.64)

**Built 2026-11-25 as Phase 29** (PROJECT_PLAN.md 5.18), first slice: `/retry <hint>`, and a model by name from the reachable chain, open to anyone allowlisted (the owner's choice), Opus included. Not built: listing valid names on a miss, `model_alias_stale`, catalogue aliases, and editing the answer in place.

**Pitch:** "/retry funnier" or "/retry shorter" redoes the last answer with that hint. Separately, "opus, settle this" makes Opus answer that one turn.

**Panel:**
- **Owner:** steer first; accept only reachable model names; Opus by name behind the owner-or-admin rule.
- **Power user:** an unknown name should list the valid names, not fall back silently.
- **Privacy:** trigger only on the comma or colon form at the start of a message.
- **Lurker:** edit the original answer in place. This conflicts with the current rule that the old message stays on screen.

**Feasibility: yes.**
- **Steer:** about half a day. It is fenced, run through `defuse`, capped near 200 characters, and goes on the user turn only.
- **Aliases (medium):**
  - the parser must skip the leading @mention;
  - validate on read, like a pin, logging `model_alias_stale`;
  - apply the lead inside `_prepare()` where the pin is applied, or the budget wall is bypassed;
  - a catalogue alias needs a pin-style smoke test.
- **Opus cost was too low:** a cold Opus turn is $0.10 to $0.25, a warm one $0.03 to $0.06. If "opus," became a habit at 10 a day, that is $30 to $75 a month of the Claude credit.
- **Steer with a chosen voice:** a steer only colours the reply lightly.

**Probe first (all free and local):**
1. Run the alias parser offline over stored messages to count false triggers.
2. Read real Opus reply costs from `usage`, cold against warm.

#### 5. Quote book (3.45)

**Built 2026-11-25 as Phase 30** (PROJECT_PLAN.md 5.18), first slice: `/quote` save, random draw and search, kept until deleted, with Delete, `/forgetme` and `/optout` as the ways out. Not built: the quiz, `/lore`, and notifying the quoted person.

**Pitch:** reply with `/quote` to save a line. `/quote` alone posts a random one; `/quote <word>` and `/quote @name` search. The pitch also offered a "who said it" quiz and `/lore`.

**Panel:**
- **Owner:** ship `/quote`, search and `@name` with `/forgetme` deletion; hold lore and the quiz.
- **Banter:** make the quiz the main event.
- **Privacy:** notify the quoted person with a one-tap Remove.
- **Power user:** keep it at $0.

**Feasibility: yes, small.**
- **Template:** `handlers/memories.py` and `extract_quote` already do most of it.
- **Search:** skip FTS5, which brings triggers, scrubbing and migration overhead for a few hundred rows. Match in Python with the `terms()` and `_same_word` helpers from `chat/recall.py`.
- **Usernames:** store the username at save time.
- **Edge cases to define:** channel and anonymous senders, forwards, other bots, duplicates, and opted-out speakers.
- **Random picks:** prefer quotes not shown recently.
- **Quiz:** the Bot API cannot list a group's members, so the wrong answers must come from other speakers in the book.
- **Lore:** drop it. `/remember` already does that job. At most, widen the header to "[Known about people and things here]".
- **Deletion:** `/forgetme` and `/optout` delete the person's quotes.
- **Privacy:** members' verbatim lines are kept indefinitely. Acceptable at this owner's weighting, given the deletion paths.

**Probe first:**
1. In a real group, `/quote` as a reply to an old message: confirm `reply_to_message` and `message.quote` arrive.
2. Confirm the bot can send a quiz poll there.

#### 6. The bot reacts with an emoji (3.45)

**Built 2026-11-25 as Phase 31** (PROJECT_PLAN.md 5.18), first slice: the chime check may react, only on checks that already run, behind `CHIME_REACTIONS` with a daily cap of its own. Not built: a per-group switch, and the live reaction sends the probe asked for (still the owner's step before turning it on).

**Pitch:** the chime check can choose react instead of speak or stay quiet.

**Panel:**
- **Owner:** use only the allowed reaction set; a daily cap; log `reacted` separately from spoke and silent; change `CHECK_PROMPT` once, deliberately.
- **Lurker:** make reactions the default way it joins in, and keep them rare.
- **Power user:** a per-group off switch.

**Feasibility: yes, small to medium.**
- **Prompt:** the live `CHECK_PROMPT_CLAUDE` currently lists a laugh or "lol" as a reason to stay quiet, so both prompts and `CHECK_SCHEMA` need rewriting into three outcomes.
- **Plumbing:** `Decision` needs an explicit action, or every react becomes a full chime.
- **Gates:** they run before the check, so nothing can react inside the speak cooldown or past the speak cap. Version one should react only on checks that already run.
- **Emoji:** build `ReactionTypeEmoji` explicitly, and test the enum against `ReactionEmoji`.
- **Scope:** drop the "thanks/lol gets a reaction, no reply" extra.
- **Cost:** the check runs on Haiku, so this is close to zero and paid from credit.

**Probe first:**
1. One live `set_message_reaction` per planned emoji in the supergroup.
2. A week of `chime_skipped` reasons.
3. A day of lulls replayed through the new prompt.

#### 7. /catchup: what did I miss (3.27)

**Built 2026-11-25 as Phase 32** (PROJECT_PLAN.md 5.18), first slice: `/catchup` and `/catchup 6h` from kept chatter, answered in the group, with a per-person cooldown in memory. Not built: DM delivery, daily notes as a source, and `read_recent_chat`.

**Pitch:** an on-demand summary of the kept chatter since you last spoke, sent privately where possible.

**Panel:**
- **Organiser and power user:** put "Decided" and "Asked you" at the top.
- **Lurker:** it must work for someone who never opened a DM with the bot.
- **Owner:** build it on daily notes plus today's messages. Daily notes cover only messages addressed to the bot, so that alone misses the chatter this feature exists for. Keep chatter as the main source.

**Feasibility: yes, medium.**
- **Coverage:** a 4k to 6k token cap holds only 100 to 190 messages. Send the whole window instead (about $0.003 on Haiku) and shorten speaker labels.
- **Start point:** "since you last spoke" is fragile. Skip the asker's last 15 minutes, allow `/catchup 6h`, and say plainly when the gap passes the 24-hour window.
- **Cooldown:** a per-person cooldown cannot come from `usage`, which has stored no user ID since 0015. Use an in-memory one.
- **DM delivery:** `Forbidden` for anyone who never started the bot, and follow-ups in the DM fail for members not on `ALLOWED_USER_IDS`.
- **Defusing:** chatter is already defused at capture.
- **Leave out for now:** the `read_recent_chat` tool.
- **Ephemeral delivery:** unverified against PTB 22.8.

**Probe first:**
1. Messages per day in the monitored group. Above about 500, the window is shorter than 24 hours.
2. How many members have started the bot in a DM.

#### 8. Reminders in plain words, or by reply (3.27)

**Built 2026-11-25 as Phase 33** (PROJECT_PLAN.md 5.18): both the reply anchor and the `set_reminder` function, the latter another exception to the never-told rule by the owner's choice. `<tg-time>` per-reader times followed on 2026-11-30 (Phase 40b).

**Pitch:** a reply anchor (`/remind` as a reply to a message), a `set_reminder` tool, and per-reader time display.

**Panel:**
- **Owner:** ship only the reply-anchored `/remind`.
- **Organiser:** quote the original message in full when the reminder fires.
- **Power user and lurker:** link back to the original.

**Feasibility: yes.**
- **Reply anchor: nearly free.**
  - `telegram_message_id` already exists, and `_deliver` already replies to it, so no migration is needed.
  - Telegram already shows the original message as a quote.
  - The gap: a bare "/remind tomorrow 9am" sent as a reply needs the replied message's text as its "what".
- **Tool: medium to large.**
  - It does not save the reading call, because the turn carries no time of day or zone.
  - It needs an exception to the "never told how anything is stored" rule.
  - `/retry` would set a second reminder.
  - The textual-call catcher assumes a `query` argument.
- **`<tg-time>`:** small, but it cannot go into the plain-text credit notice.
- **Demand:** reminder use looks low and is unverified in live traffic.

**Probe first:** a free SQL count of "remind me/us" in addressed messages and how the bot answered them, before any work on the tool.

### 4. The rest, one line each

- **/wrapped (3.18):** on-demand recap from notes and counts. Timely for December. Awards only from explicit records. Limited to 90 days. **Built 2026-11-25 as Phase 34** (PROJECT_PLAN.md 5.18): counts and awards in code, one paragraph by a model that sees no names; "most quoted" added the same day once the quote book merged (PROJECT_PLAN.md 5.19).
- **Draw members from profile photo (2.82):** banter rated it 5, privacy 1. Small. Multi-reference likeness is unmeasured; probe with one and two photos.
- **Watch clips, GIFs, YouTube (2.64):** short clips first, with a 60-second cap. Per-second cost is unmeasured, and YouTube needs a duration gate.
- **Birthdays (2.64):** needs a yearly repeat. It is an unasked post, so it needs your sign-off. Organiser wants a week's notice. **Built 2026-11-30 as Phase 38** (PROJECT_PLAN.md 5.23), signed off by the owner: a greeting on the day, no week's notice.
- **/sticker (2.55):** adds a Pillow dependency. Plain path first; the owner's account must own the pack.
- **Running tab (2.45):** organiser rated it 5, everyone else low. Command form only, exact cents. Drop it if unused within a month.
- **/bet (2.45):** owner suggests folding a minimal version into reminders. The bot never judges the winner.
- **Guest mode (2.36):** the owner persona says don't build it; forwarding covers the need.
- **/heist (2.18):** only as a time-boxed, isolated weekend event.
- **Songs (2.09):** the Lyria request shape is unknown; owner says skip for now.

### 5. Panel wishes worth considering

- **Owner: a weekly DM of real usage** (feature counts, serving models, failures, spend against budget). **Built 2026-11-25 as Phase 35** (PROJECT_PLAN.md 5.20): Mondays 09:00 in REMINDER_TIMEZONE behind OWNER_WEEKLY_SUMMARY, and /report on demand. Searches, PDF reads and link turns are counted since 2026-11-30 (migration 0028).
  - Cheap: code over `usage` and the logs, no model.
  - It goes to the owner, not a group, so it sits outside the "only unasked notice" rule.
  - Strongest wish: it would ground every later ranking in real use.
- **Organiser: RSVP and headcount** with In / Maybe / Out buttons and a deadline nudge. **Built 2026-11-30 as Phase 37** (PROJECT_PLAN.md 5.22): closes at the deadline with a final count; no nudge, the owner's choice.
  - Natural step two of polls, using inline buttons rather than a poll.
  - Needs names, so it is not anonymous.
- **Banter: roast battle plus consistent nicknames.** Builds on the quote book once it exists. Nicknames fit `/remember`.
- **Privacy: a tap-to-see "what left the group" receipt per reply** (provider, and whether chatter, a photo or a link was sent).
  - Small, code-only, using data the chain already knows.
  - Fold it behind the same expandable quote as Sources.
- **Power user: page-level PDF citations and a /deep mode.** The real gap is page numbers in local `pypdf` extraction; that is the smallest slice.
- **Lurker: a weekly pinned digest edited in place.** It collides with dropped feeds and the unasked-notice rule. `/catchup week` covers it on demand.

### 6. Notable drops

- **Supergroup migration handling:** not a feature, so it was not rated. Build it anyway (see summary). **Built 2026-11-25** (PROJECT_PLAN.md 5.19).
- **/compare "continue with this one":** it reverses the 2026-11-24 rule that `/compare` is never conversation. Live use so far has been testing.
- **Whisper (ephemeral answers):** depends on Bot API 10.2, which PTB 22.8 does not support and which is unprobed in a group that refused drafts. Kept as an optional later step inside `/catchup`.
- **Recall by meaning (embeddings):** wait for a week of `recalled` and `search_history` logs first.
- **/say dramatic readings:** voice is a low priority, it needs an Opus encoder, and Songs fills the audio-toy slot.
- **Animated clips:** large effort (job table, polling) at $0.12 to $0.20 a clip. Revisit if picture use recovers.

## Worth doing

### Reading links people send

Asked for on 2026-09-15, probed the same day, and deliberately not built. See
PROJECT_PLAN.md 5.5 for the measurements.

**Partly overtaken by Phase 17 (2026-10-26).** A turn served by a Claude entry
can read a link through Anthropic's own fetch tool, behind `LLM_WEB_FETCH`
(off by default), which Phase 0 probed working. Anthropic fetches the page,
not the bot's host. What follows still holds for OpenRouter turns, and the
privacy point holds for both: a posted link reaches a third party either way.

- **OpenRouter's fetch does not work here.** `openrouter:web_fetch` is refused
  for every shape tried, including a bare tool with no options, with HTTP 400
  "Server tool request failed" in under half a second, with every engine
  enabled in the account settings. An `openrouter:web_search` control in the
  identical envelope answered normally in the same run, so neither the request
  nor the account is at fault. Of 443 catalogue models, 164 advertise a
  `web_search` price and none advertise a fetch price. The `web-fetch` plugin
  returns 200 with `finish_reason: "error"` and no content.
  `scripts/probe.py::check_web_fetch` re-checks this, and a refused fetch is
  free.
- **The alternative is fetching in the bot.** It needs: DNS resolved and
  checked against private, loopback and link-local ranges before connecting,
  with every redirect re-checked; a size cap, a timeout, and a content-type
  allowlist of HTML, plain text and PDF; an HTML to text step, which the
  standard library can do in about 40 lines; and the existing pypdf path for
  PDFs.
- **The privacy cost is why it was not simply done.** The bot's own IP would
  request every link it reads, including one a group member posted, and a link
  carrying a token in its query string would be fetched by the server.
- Only a model that can call tools could ask for a fetch, so a chat pinned to a
  free model, or any turn past the budget, would not read links anyway.
- Effort: medium.

### Voice notes

Accept Telegram voice messages and answer them.

- **No separate transcription service needed.** The paid primary,
  `google/gemini-3.8-flash`, lists `audio` in its catalogue
  `input_modalities`. OpenRouter takes audio as a base64 `input_audio` content
  part and lists `ogg` among its formats.
- **Settle by probe first.** Telegram voice notes are OGG/Opus and OpenRouter's
  docs do not name Opus, so it is unknown whether they pass as-is or need
  transcoding. Audio token cost is also unmeasured: read it off `usage.cost`.
- **Only the primary can hear.** No free chain model accepts audio
  (`glm-5.2:free` is text only, `gemma-4-31b-it:free` takes image and video,
  `openrouter/free` takes image). Treat it like image input: a filtered chain,
  a clear refusal when nothing can hear it, and no voice past the budget.
- **Not on a Claude turn.** The Claude API takes no audio (nothing in its
  release notes through 2026-10-23), so with a Claude entry at the head a
  voice note has to be routed to an OpenRouter model that hears, the way a
  photo is routed by the vision filter.
- Effort: medium.

### Long-term memory

Facts the bot keeps about people beyond the rolling history window ("remember
I'm vegetarian").

- Start explicit: a "remember" request plus `/memory` to list and delete.
  Automatic extraction only if the explicit version gets used.
- Facts ride on the user turn, never the system prompt, which has to stay
  byte-stable for the cache.
- Key by Telegram user ID, since display names are not unique.
- Decide the privacy scope: per person across every chat they use, or per chat.
- Effort: medium.
- Built: explicit as Phase 10 (`/remember`, 2026-09-22) and automatic as
  Phase 14 (`/learn`, 2026-09-23, removed 2026-10-06). See `PROJECT_PLAN.md`
  5.6 and Phase 14.

### Telegram's native streaming drafts

`sendMessageDraft`: Bot API 9.3 (2025-12-31), opened to all bots in 9.5
(2026-03-01). python-telegram-bot 22.8 has it as `send_message_draft`.

- A draft is an ephemeral 30-second preview. The finished reply still has to be
  sent with `send_message`.
- Could replace the paced `edit_message_text` loop in `core/streaming.py`, and
  the edit rate limiting that comes with it.
- Unverified in groups: it launched for private chats only. Try a direct chat
  first.
- Effort: medium.
- **Tested live 2026-11-24 and set aside by the owner.** In the owner's direct
  chat, 20 drafts at four a second all went through with no rate limit. In
  a group Telegram refused it: `BadRequest: Textdraft_peer_invalid`
  (python-telegram-bot 22.8, Bot API 10.0, whose docs also say "the target
  private chat"). The group is where the bot is used, so drafts would only
  ever show in direct chats; not worth a second streaming path. Revisit if
  Telegram opens drafts to groups.

### Reaction feedback

Log a thumbs up or down on a bot reply next to the model that served it, as a
quality signal for which chain entries earn their place.

**Tabled by the owner, 2026-11-23**, after this write-up. Checked that day:

- python-telegram-bot 22.8 has `MessageReactionHandler`; each update names the
  message, the old and new reactions, and the person.
- `main.py` polls without `allowed_updates`, and Telegram's default leaves
  reactions out, so nothing arrives today: one line to change.
- In a group the bot has to be an administrator to receive them (one with
  every right switched off will do); a direct chat needs nothing. Reactions
  by bots never arrive.
- Assistant rows in `messages` store no Telegram message ID, and a long reply
  is several messages, so a migration has to record the IDs the renderer
  sends before a reaction can be traced to a model.
- Open choices: store no user ID (emoji, model and time only, as `/stats`
  keeps nobody's); a laugh often means funny rather than right, so it
  measures how a voice lands more than accuracy.
- Effort: small to medium.

### Partial quotes

**Built 2026-11-23.** When someone highlights part of a message to reply to,
Telegram sends that span as `message.quote`, and `extract_quote` now uses it,
marked as a part, instead of the whole message cut at 600 characters. A span
is sent even when its message is already in the history window, since which
part was meant is the new information.

### /compare

One prompt to two models, both answers shown and labelled.

- Doubles the cost of that turn. Decide whether it needs the owner or an admin
  when either model is paid, as paid pins do.
- Effort: small to medium.
- Built 2026-11-24 (`handlers/compare.py`, PROJECT_PLAN.md 5.12). The owner
  chose the chat's model plus one picked from buttons, open to anyone
  allowlisted.

### Reminder follow-ups

**Built 2026-11-23** (migration 0021): repeating reminders (every day,
weekday, week or month) and a timezone per chat (`/timezone`, defaulting to
`REMINDER_TIMEZONE`), the owner's choice over a timezone per person. Repeats
on several days, intervals down to an hour, and an end date followed on
2026-11-25 (Phase 24).

### Recall, next steps

Recall (Phase 15, `PROJECT_PLAN.md` 5.7) matches the question's words, so
"the kite war" finds the kite war and "that thing last month" finds nothing
useful. Weighed on 2026-09-23 and not built, in the order worth trying:

- **Let the model ask.** A search-history function offered like `web_search`,
  so the model writes the query and searches only when it lacks context. An
  extra completion each time, and it tells the model a mechanism exists,
  which the 2026-09-23 rule on never describing storage forbids: the owner's
  call.
- **A daily summary.** Like the removed `/learn`, a daily read writing short dated notes
  of what the chat discussed, searched the same way. Finds a topic when the
  question's words differ; a completion a day, and the notes are the model's
  and can be wrong.
- **Built 2026-11-24, the owner's choice of the first two.** "Let the model
  ask" is `search_history` (Phase 22, PROJECT_PLAN.md 5.13), with a date
  range, knowingly breaking the never-describe-storage rule; probed 8 of 8 on
  carbon. "A daily summary" is daily notes (Phase 23, 5.14): topics never
  people, deleted on `/forgetme` or `/optout` for every day that person
  spoke.
- **Search by meaning.** Embeddings catch paraphrase, but need an outside
  service to see all the history or a local model heavy enough to change the
  image. Only if keyword recall proves too weak in practice.

Watch the `recalled` log line first: how often a turn finds anything, and
whether replies use it.

### Inline mode

From comparing make.com's Telegram integration, 2026-10-26. Typing
`@thebot question` in any chat, a direct chat with a friend or a group the bot
is not in, offers the answer as a result the person sends as their own
message. The bot need not be a member of that chat.

- Telegram sends an `InlineQuery` as the person types, so answering every one
  would be a model call per keystroke. Answer only after a pause or on a
  closing `?`, and let `cache_time` absorb repeats.
- The query names the person (`from_user`) but not the chat, so the allowlist
  check is by user ID, and there is no history, persona or chatter: a single
  turn, stored nowhere, since it was not said in a chat the bot keeps.
- The answer has to come back within seconds, which suits a short reply and
  not a search.
- Turned on in BotFather (`/setinline`), and counts against the credit and the
  budget like any reply.
- Effort: small to medium.

### Feeds pushed into the chat

From the same comparison. Today the bot speaks when addressed or when it
chimes. A feed would post what happens elsewhere: an RSS or Atom feed of game
patch notes, security advisories, a blog, as each new item appears.

- No model needed: a title and a link as plain text, the way a reminder
  fires, so it works with every model down. A one-line summary from the model
  is an option, not the default.
- A job polling every few minutes, never a timer per feed, with a table of
  feeds per chat and the items already posted, so a deploy reposts nothing.
  A migration.
- The bot's host fetches each feed, so the link-reading checks apply: no
  private or loopback addresses, a size cap, a timeout. An owner or admin adds
  a feed, which narrows who can point the host anywhere.
- A daily cap per feed, or a busy feed buries the chat.
- Effort: medium.

### TFT stats and match analysis

**Dropped by the owner, 2026-11-30.** Kept below for the record only.

The owner's idea, 2026-11-25: let the bot pull members' Teamfight Tactics
stats and matches from Riot's official API and analyse them in the chat.
Not built. Probed the same day with a development key (24 hours), so the
data shape below is measured, not assumed.

- **The API.** Riot's developer API is the only sanctioned source; the big
  stats sites (MetaTFT, tactics.tools) offer no public API. Account-V1 turns
  a Riot ID (`Name#TAG`) into a PUUID, the permanent player ID every other
  call uses. TFT-Match-V1 lists a player's match IDs and returns each match.
  TFT-League-V1 gives rank, LP, wins and losses by PUUID, and the ranked
  ladders. Match and account calls go to a regional host (`americas`,
  `europe`, `asia`, `sea`), ranked calls to a platform host (`na1`, `euw1`);
  both would be settings.
- **What a match holds** (probed on a Set 18 ranked game, queue 1100): per
  player, placement, level, gold left, damage to players, last round, time
  eliminated, traits (current and maximum tier), units (star level, rarity,
  items) and their Riot ID, so naming a lobby costs no extra calls. Ranked
  ladder entries now carry the PUUID directly.
- **Two surprises.** The probed match had no `augments` field but a
  `missions` field, so how augments appear this set needs checking on more
  matches. Units and traits arrive as codes like `DA_18_Rakan` and
  `DA_18_Coven`, with an empty display name, so a code-to-name lookup from
  Riot's or CommunityDragon's static data is needed; confirm one exists for
  the new codes.
- **Keys and limits.** A development key expires every 24 hours. A personal
  key, for a project used by its owner or a small group, is the fit; Riot
  treats TFT as a separate game, so the registration must include it. A
  public app needs a production key. The development key measured 100
  requests per 2 minutes and 20 per second, plenty when finished matches are
  stored once (a match never changes). The key would be `RIOT_API_KEY` in
  `.env`.
- **Shape in the bot.** `/tft link Name#TAG` saves a person's own Riot ID
  against their Telegram account, only when they choose to. `/tft` computes
  their last 20 games in code (average placement, top-4 and win rate, most
  played traits, units and items, rank) and the model writes the commentary;
  `/tft last` breaks down the latest game; a model tool could answer "how did
  I do in TFT tonight?" in chat. About 22 requests the first time, only new
  matches after. Medium, one phase: a small Riot client with backoff on its
  rate limits, tables for linked IDs and stored matches, the name lookup, the
  commands.
- **Before building.** A personal key with TFT; the owner's Riot ID for a dry
  run of the summary; the augments and name-lookup questions above.

## What the Claude API adds

Read 2026-10-26 against the Claude API documentation (release notes through
2026-10-23), after Phase 17 put a Claude entry at the head of the chain. Each
of these works on a Claude turn only, so each needs an OpenRouter shape for
failover, kept in `llm/claude.py` the way the picture note is.

### Bot notes apart from member text

**Built in its cross-model form, 2026-11-25** (`chat/defuse.py`, PROJECT_PLAN.md
5.9): re-probed on gemini-4-carbon, a planted header made it narrate its
prompt in 11 of 20 replies, and defusing members' look-alike headers cut that
to 1 in 20. The Claude-only split below stays unbuilt.

**Probed and set aside, 2026-10-26 (PROJECT_PLAN.md 5.9).** The shape works
and caches, but on Opus 5.5 today's layout already held in both judged cases
(a planted facts header, off-topic chatter), so it would be defence in depth
for the price of a second representation of the turn. The `search_result`
half comes back with receipts, below, if those are built. What follows is the
idea as proposed.

Today the date line, the chime note, a failed-search note, the chatter block,
recalled exchanges and remembered facts all ride the user turn, where the
model cannot tell them from what a member typed. That is how the chatter block
was taken for the topic (2026-09-24), and a member can type a header of their
own that looks like one of the bot's.

- **Notes the bot writes go in as a mid-conversation `system` message** (GA,
  no header). `clear_at` is not needed: the bot rebuilds each turn from
  stored rows and never replays an earlier turn's notes. It sits after the
  history breakpoint, so the cached prefix holds. A text system message must
  follow a user message and be last or followed by an assistant turn.
- **Text members wrote must not.** A `system` message carries operator
  authority, and a member's "ignore your voice" inside one would be obeyed.
  Chatter, recalled messages and facts go in as `search_result` blocks
  instead: labelled as sources, with provenance, and no authority.
- **Failover.** The shared message list carries a marker and `to_claude`
  translates it; the OpenRouter path folds it into the user turn as now.
- Effort: medium. The strongest of these, because it touches every reply.

### Recall with receipts

**Built as Phase 26 (PROJECT_PLAN.md 5.17), 2026-11-25**, as numbered marks
on any model, the owner's choice, rather than `search_result` citations,
which reach Claude turns only (one reply in ten here). Probed 8 of 8 on
carbon. What follows is the idea as proposed.

Recalled exchanges sent as `search_result` blocks come back cited: each
citation names the result's `source` and the exact text (`cited_text`, not
billed as output). With a link to the original message as the source, a
footer can point at what the reply drew on, the way search sources do, so a
remembered exchange is checkable rather than a paraphrase.

- A link to the chat's own message is not a provider URL, but a new footer
  is the owner's call.
- The source label must name no mechanism, by the rule that the model is
  never told how anything is kept.
- Citations cannot be combined with structured output (a 400).
- **Citations are not optional while search is offered.** Probed 2026-10-26:
  with web search in the request, any `search_result` with citations off is
  a 400. So the context blocks Phase 18 planned would cite anyway, and
  receipts are mostly the footer.
- Effort: small to medium.

### Charts, sums and files from code execution

**Built as Phase 20 (PROJECT_PLAN.md 5.11), 2026-10-26**, behind
`LLM_CODE_EXECUTION`. The probe it called for passed: with code execution
beside search, fetch and pictures, a chart came back as a file and search and
banter were unaffected. The free-only-beside-search worry below turned out
moot: otherwise it draws on 1,550 free sandbox hours a month. What follows is
the idea as proposed.

Anthropic's sandbox runs Python (matplotlib and pandas installed). The model
writes the code, the result is exact rather than estimated, and a file it
makes comes back as a Files API ID the bot downloads and sends as a photo or
document: a chart, a split bill, a spreadsheet.

- **Probe first.** The newer web search versions run code internally for
  dynamic filtering, and the documentation warns that declaring
  `code_execution` beside them confuses the model. The bot sends one of those
  versions. One probe with both tools declared settles whether this works.
- **Free only beside search or fetch.** A request carrying either pays no
  container time. A chat with `/search off`, or a turn past the budget,
  would.
- The sandbox has no internet. Generated files stay in the Files API (not
  ZDR eligible) until deleted: set `expires_in_seconds`, or delete after
  sending.
- Effort: medium.

### PDFs read natively

**Built as Phase 25 (PROJECT_PLAN.md 5.16), 2026-11-25**, wider than written
here: OpenRouter models that list file input read the PDF whole too, decided
per attempt, so carbon (most turns) reads scans as well as Claude. 50 pages at
most. Citations naming the page are not built. What follows is the idea as
proposed.

The pypdf extraction exists because OpenRouter's file input would have shrunk
the chain to one model. On a Claude turn a PDF can go in as a `document`
block: scans, charts and tables are read, and with `citations` enabled an
answer can name the page. Keep pypdf for failover.

- Roughly 1,500 to 3,000 tokens a page, so a 20-page PDF is about $0.10 to
  $0.25 on Opus 5.5 at its 2026-10-26 price. Cap the pages.
- Effort: small to medium.

### Fast mode

GA for Opus 5.5 since 2026-10-15, no beta header: up to 2.5 times the output
speed at twice the price ($8/$40 per million tokens). Thinking is generated
faster too, so the wait before the first text, measured at 4.5 to 5 seconds
on unsearched replies on 2026-10-26, should shrink.

- Per chat, never per turn: changing `speed` invalidates the cache.
- It has its own rate limit. A fast-mode 429 should drop `speed` and retry
  rather than walk the chain.
- Effort: small. The cost is the question, against the credit in `/stats`.

### Effort per reply

A mid-conversation system message can change effort for one turn without
resetting the cache (beta `mid-conversation-output-config-2026-07-01`): low
for banter, high for a real question. The cost case is weak, since replies
measured 64 to 467 thinking tokens on 2026-10-26, under a cent each. The case
would be latency, which is unmeasured. The release notes list the beta for
Fable 5.1, Mythos 5.1 and Opus 5, the SDK guidance adds Opus 5.5 and Haiku
5.5: a one-cent probe settles which.

- Effort: small, after the probe and a rule for telling banter from a
  question.

### Small ones

**Built 2026-10-26 (PROJECT_PLAN.md 5.8, "The small ones"), except
`blocked_domains`.** Not yet probed live: `make probe
ONLY=anthropic_search_location,anthropic_fetch_citations,anthropic_cache_diagnostics`.

- `user_location` on the search tool, so local questions (weather, opening
  hours, events) default to the right place, and `blocked_domains` for spam
  sources. The location is deployment config: `.env`, never a literal.
  **Built** as `LLM_WEB_SEARCH_CITY`, `_REGION`, `_COUNTRY`, `_TIMEZONE`.
  `blocked_domains` too, since 2026-11-25, as `LLM_WEB_SEARCH_BLOCKED_DOMAINS`, empty by
  default: on Claude's search and fetch tools and OpenRouter's web plugin
  (`exclude_domains`), both checked live accepting it.
- `citations` on the fetch tool, so an answer about a posted page quotes it.
  **Built**, and a page Claude cites formally joins the sources footer by its
  fetched URL. Probed 2026-10-26, Opus quoted the page in plain text instead,
  through dynamic filtering, so the footer credit is rare in practice.
- Cache diagnostics went GA on 2026-09-23: no beta header, only a
  `diagnostics` object naming the previous message. It reports why a turn
  missed the cache, which turns the known follow-up into a small change.
  **Built** for replies: `claude_cache_diagnosis` in the logs.
- Structured output (`output_config.format`) for reading a reminder request,
  as the chime check already uses, instead of finding JSON in free text.
  **Built** as `READING_SCHEMA`; the checks in code are unchanged.

### What a simulated review said

On 2026-10-26 five invented group members, each given the ideas above in
plain language and no ranking, scored them from 1 (don't care) to 5 (want it
now): a banter regular, a power user who posts PDFs and security questions, a
privacy-minded member, the group's organiser, and a lurker who mostly sees
what the bot posts. Simulated, so read it as a prompt for the real group, not
as its verdict.

| Idea | Banter | Power user | Privacy | Organiser | Lurker | Mean |
|---|---|---|---|---|---|---|
| Bot notes apart from member text | 4 | 5 | 5 | 3 | 4 | 4.2 |
| Charts, sums and files | 3 | 4 | 3 | 5 | 3 | 3.6 |
| Effort per reply | 5 | 3 | 3 | 3 | 3 | 3.4 |
| Recall with receipts | 3 | 3 | 3 | 4 | 3 | 3.2 |
| Small ones | 3 | 3 | 2 | 4 | 4 | 3.2 |
| PDFs read natively | 1 | 5 | 2 | 3 | 2 | 2.6 |
| Fast mode | 2 | 1 | 1 | 1 | 1 | 1.2 |

- **Fast mode: nobody wanted it.** A five-second wait was fine to all five,
  and double the price was not.
- **The shared worry is the credit.** Four of five feared PDFs, files or fast
  mode spending the monthly Claude credit and leaving the chat on the
  fallback for the rest of the month. `/stats` reports the credit, but
  nobody would look there.
- **Clutter.** Receipts only as one small link, never a second footer stacked
  on the sources.
- **Bot notes apart is a mitigation, not a fix**, as the power user put it:
  it makes a planted header harder to pass off, not impossible.
- **Effort per reply turns on the classifier.** A roast judged low effort
  comes back lazy, and a real question judged banter comes back thin.
- **Native PDFs send scans.** Extracted text already reaches the model; what
  is new is the page images, so a scanned document with no text layer, which
  sends nothing today, would be sent whole. Cap it, or make it opt-in.
- **A search location needs an owner.** Who set it and where it lives should
  be answerable: one `.env` line, city-level, sent with each search.

Asked for in the review, not yet designed:

- **A credit heads-up.** **Built as Phase 19** (PROJECT_PLAN.md 5.10),
  2026-10-26: a warning at 80% of the cycle's credit, a notice when it runs
  out, and another when Claude is back, posted in each allowlisted group.
- **A running tab.** "I paid 84 for pizza, split four ways", balances kept,
  "who owes who" on request. Data people enter on purpose, so within the
  rules, and it pairs with exact sums from code execution.
- **Citations beside the sentence they support**, rather than a list at the
  bottom. Claude returns citations attached to the text block they back, so a
  Claude turn could mark them inline.
- **A private catch-up.** "What did I miss", sent to the person alone. Direct
  chats are open to the allowlist only, and digests are set aside below.
- **"Show me what you have on me"**, across kept chatter, remembered facts and
  recall, with a way out a member can use. `/memory` and `/forgetme` cover
  part; members lost self opt-out on 2026-09-23 by the owner's choice.
- **A scoreboard of settled arguments.** It would mean the bot judging
  people, which CLAUDE.md rules out, unless wins are recorded explicitly.

### /announce: post the latest changelog entry to the groups

**Built 2026-11-30 as Phase 41** (PROJECT_PLAN.md 5.26), with a preview and
Post and Cancel buttons.

### A bot answering another bot (tabled, 2026-11-30)

A concern rather than a feature, tabled by the owner. Since Bot API 10.0 a
bot in bot-to-bot mode can reach this one, for example by replying to it.
`handlers/chat.py::respond` never checks `from_user.is_bot` (the only checks
are the traffic counter and `/monitor` capture), and in an allowlisted group
the guard passes on the chat, so two AI bots could answer each other until
the rate limit or the budget stopped them. Unconfirmed: whether another
bot's messages reach this one unless it opts in (`setMySettings`,
`can_communicate_with_bots`). The fix is small: ignore a message from a bot
before deciding to answer, logged as `group_message_ignored` with the
reason, with a test for a reply and a mention. It would also stop answering
anonymous admins, who post as Telegram's own bot, as /quote and /catchup do.

## Efficiency and cost

Swept 2026-09-15 against real usage and the catalogue, measured rather than
estimated, and noted here rather than acted on. The
figures will age: re-measure with the queries at the end before deciding
anything on them.

**Input is 65 times output.** The bill is what the bot sends, not what
the model writes, so everything below is really about prompt size or prompt
price.

### Move the paid head to a cheaper capable model

The biggest lever by a wide margin, and it is a `.env` change.

| Model | Avg cost | Avg prompt |
|---|---|---|
| `google/gemini-3.8-flash` (the primary) | $0.0234 | 19,457 |
| `z-ai/glm-5.3-flash` (a fallback) | $0.00105 | 16,603 |

Similar prompt sizes, 22 times the price.

`glm-5.3-flash` listed $0.075/$0.250 per MTok on the day of the sweep against
the primary's $0.75/$3.75, with 1.31M context, image and video input, tool
calling, and `reasoning_effort`, which is the cost dial finding 1 in CLAUDE.md
rests on. **Repriced by 2026-09-23 to $0.15/$0.50**, double: still five times
cheaper on input, so the saving below roughly halves rather than disappears.
`qwen/qwen3.7-flash` is cheaper still at $0.030/$0.130, and by 2026-09-23 lists
`reasoning_effort`, which it did not at the sweep. Against the $27.66/mo
CLAUDE.md projects for the primary serving every turn, this was roughly $2/mo
at the sweep's prices, so about $4/mo now.

Two caveats. Reply quality is a judgement, not a number, and none of this
measures it. And the current primary is the only chain entry that accepts
**audio**, which the voice notes idea above depends on, so switching the head
closes that door until another audio model joins the chain. `make probe` before
any primary change, per the working rules.

### Move the chime check to a cheaper model: measured, not worth it

**Overtaken by the owner's choice, 2026-10-26.** Phase 17 (PROJECT_PLAN.md
5.8) moved the check to Claude Haiku 5.5 through `CHIME_CHECK_MODEL`, without
the fresh side-by-side this section ends by asking for: the owner chose to
switch and review afterwards, from the first week's `chime_checked` lines,
the way the 2026-10-06 chime review was done. What was done instead of the
side-by-side: a prompt written for the new model (`CHECK_PROMPT_CLAUDE`,
staying quiet spelled out, invented examples), structured output, and a probe
smoke test on two invented lulls, where it stayed quiet on "wait..." and "^"
and answered a question naming the bot, at $0.00014 a check. If the first
week shows it saying yes too easily, `CHIME_CHECK_MODEL` back to an OpenRouter
model is one line. The measurements below are kept as they were.

Tested 2026-09-23 after `/chime` was loosened to consider nearly every message
(see Phase 13 in `PROJECT_PLAN.md`), when the check looked like the fastest
growing cost. A throwaway script replayed 28 kept messages the way
the job sees them live, a check at every pause of 10 seconds or more (19
checks), and sent each identical check to two models through the bot's own
client, chain policy, `max_tokens` and `reasoning_effort` (low). Two runs, about
4 cents in all:

| Model | Would speak | Cost per check | Time per check |
|---|---|---|---|
| `google/gemini-3.8-flash` (primary) | 6/19, then 5/19 | $0.00098 to $0.00099 | 2.3 to 2.5 s |
| `qwen/qwen3.7-flash` | 16/19 | $0.00020 | 20.9 s |
| `z-ai/glm-5.3-flash` | 15/19 | $0.00013 | 1.9 s |

- **Both cheap models read the loosened prompt far more literally.** Every
  moment the primary chose, they chose too, mostly on the same message. On top
  of that they wanted to answer bare outbursts (a curse, "wait...", a lone
  "^"): exactly what a friend lets pass. Agreement with the primary
  on whether to speak was 9/19 (Qwen) and 8/19 (GLM).
- **Qwen's saving is 5 times, not the 25 the price list implies**, and it is 9
  times slower: it reasons heavily even at low effort, which also bills.
- **A cheap model as a pre-filter does not pay.** It says yes about 80 percent
  of the time, so the primary is still asked on most checks and the total
  saving is under 10 percent.
- **All answers were well-formed JSON** from all three: the format is not the
  problem, the judgement is.
- **The primary is cheaper than first projected:** about $0.001 a check with
  the kept window this size, rising towards $0.002 as it fills. At 100 checks
  a day that is roughly $3 a month; at a `CHIME_DAILY_CHECKS=500` cap, $15 to
  $30. Lowering that cap is the cheap way to bound it.
- The primary also varied between the two runs (one borderline message
  flipped), so a single run is not a precise measure of any model.

In use, checks ran on nearly every pause and almost never said yes. Tuning the
check prompt, not the model, is the lever if more are wanted.

Revisit only with a stricter prompt written for the cheap model and a fresh
side-by-side on real kept messages, never on price alone. The script sent the
kept messages to each model's provider; Qwen was a provider the bot does not
otherwise use.

### Cut the history budget

Halving `LLM_HISTORY_TOKEN_BUDGET` roughly halves the per-reply bill, because
input is the bill: the priciest replies measured carried 37K to 40K prompts.

What it costs is context, which is the point of the window. Worth deciding
together with the next item, since a cached prefix is ten times cheaper than a
fresh one.

- Measured 2026-09-24, once `cached_tokens` was stored (next item): the hit
  rate follows timing, not prompt shape. 41 of 52 replies within two minutes
  of the previous one hit, 7 of 20 otherwise, which is the provider's cache
  lifetime and nothing the bot can change. So the window is the lever that
  remains: 16,000 instead of 32,000 cuts the uncached price by about 40%.

### Persist `cached_tokens`

Cache reads cost $0.075 against $0.75 per MTok on the primary, a tenfold
discount, so the hit rate decides whether trimming history matters at all. It
is logged on every reply and stored nowhere, and the container's json-file log
resets on each deploy: during this sweep it held nine lines, so the hit rate
could not be measured. One column and a migration would make it answerable, and
visible in `/stats`.

- Built 2026-09-23: `usage.cached_tokens` (migration 0016), and `/stats` shows
  the share of tokens in read from cache since then. The two items around
  this one wait on that number, so give it a week of traffic first, then
  re-measure with the queries at the end of this section.

### Stop sending the history twice on a searched turn

Measured: searched replies cost $0.031 to $0.039 against $0.006 to $0.016
unsearched. The request that asks and the request that answers each carry the
whole window. Capping the answer request's history, or sending the results with
only the last few turns, would remove most of that gap.

- Built 2026-11-24, with up to three searches a turn. The answer request
  carries the newest `LLM_TOOL_ANSWER_HISTORY_TOKENS` (4,000) of
  history; the system prompt is never cut. Re-measured
  first, and the saving is smaller than the figures above suggest: on
  gemini-4-carbon an unsearched reply sent 6,800 to 8,400 prompt tokens with
  18 to 34 history rows, so history was only 1,500 to 3,000 of it, and the
  rest (system prompt, voice, facts, recall, chatter, tools) is still sent
  twice. At today's window sizes the cut rarely bites; it caps a full 16K
  window. Searched turns logged no cached tokens, so the second pass was not
  reading the first's cache either.
- Also built 2026-11-24: the answer's current turn leaves out the recalled
  exchanges (up to 2,000 tokens) and the kept group messages (up to 800),
  which the asking request carried. The date, remembered facts, the question
  and any image stay.

### Store the provider, and try the primary's flex tier

- Built 2026-11-24. `usage` keeps the provider and the cache writes of each
  completion (migration 0022): twice in one day a deploy wiped the only log
  that said where a reply ran.
- Probed the same day: `gemini-4-carbon` on Google AI Studio's flex tier cost
  half the standard endpoint ($0.0054 against $0.0110 a call, three each,
  interleaved) with first text in 3.7s against 3.4s.
  `LLM_PREFER_FLEX` asks for it on any model with a same-quality flex tier,
  the chain's and pinned ones alike, flex first and the standard endpoint as
  the fallback (`llm/flex.py`). Off by default; turning it on is a
  deployment choice. Of the models used by 2026-11-24, Gemini 3.8 Flash,
  4 Argon and 4 Carbon qualified, and DeepSeek V4.1 Flash through a
  third-party host (Particle AI); GLM 5.3's flex was a four-bit copy.

### Smaller, cheap tidying

- **Six database reads per turn where three would do.** `handlers/chat.py`
  reads the same `chat_preferences` row four times (the pin, the pin again
  inside `effective_pin`, the search switch, the voice), plus history and the
  month's spend. One `session.get` would replace four. No money in it, just
  less work per turn.
  - Done 2026-11-24, in `db/preferences.py` rather than the handler: every
    getter reads the row through `session.get`, kept alive in
    `session.info`, so a turn's five reads are one query.
- **`history.recent` loads up to 800 rows to use about 190.** Local SQLite, so
  cheap, but four times the work needed.
  - Left as it is (2026-11-24): `MAX_ROWS` is a ceiling for a chat of
    thousands of one-word messages, not a target, and the read is
    milliseconds. Paging until the budget fills would add code to save none.
- **The `/modellist` smoke test spends a completion and records no usage row**,
  so the budget cannot see it. Trivial now that `usage.kind` exists.
  - Done 2026-11-24: a row of kind `smoke`, which the budget counts and
    `/stats` does not show as a reply.
- **The reminder delivery job polls every 20 seconds**, roughly 4,300 queries a
  day, for a feature that tolerates a minute of lateness.
  - Left as it is (2026-11-24): an indexed query on a small table costs
    nothing measurable, and at 60 seconds "remind me at 9" could arrive at
    9:00:59, which a person notices.

### Checked during the sweep and fine

- **The budget is not blind.** All 667 null-cost rows predate the cost column;
  every row since 2026-09-03 carries a real cost.
- **Passing images to the model as Telegram file URLs** rather than base64
  would cut the upload, but those URLs embed the bot token, so it would hand a
  secret to OpenRouter. Rejected.

### How to re-measure

Spend by model, from the running bot's database:

```bash
docker exec gptbot python3 -c "import sqlite3; c = sqlite3.connect('/app/data/gptbot.db'); \
print(list(c.execute('select model, count(*), round(sum(cost),4), round(avg(prompt_tokens)) \
from usage where kind = \"reply\" group by model order by 3 desc')))"
```

Cache reads by model, measured replies only (a null `cached_tokens` is a row
from before 2026-09-23 or an estimate, not a miss):

```bash
docker exec gptbot python3 -c "import sqlite3; c = sqlite3.connect('/app/data/gptbot.db'); \
print(list(c.execute('select model, count(*), round(100.0 * sum(cached_tokens) / sum(prompt_tokens)) \
from usage where kind = \"reply\" and cached_tokens is not null group by model order by 2 desc')))"
```

`/stats` reports the month against the budget and the chat's cache share, and
`make logreview` counts searches, retries and reminders.

## Left for later, 2026-12-02

From the 2026-12-02 optimisation review, after its first six items shipped.
The owner chose to note these and come back to them. Re-measure before acting:
prices and traffic have moved twice in a month.

### Spending the Claude credit on replies, not side jobs

The review proposed moving daily notes, /catchup, /wrapped and birthdays to a
stronger "summary model" to use the subscription credit. That saves no cash:
with `CHIME_CHECK_MODEL` on a Claude model those jobs already run on the
credit, and they cost very little. Cash is almost all replies. So the credit cuts cash only if
Claude writes replies. Three ways, smallest first:

1. **Chime replies on Claude** (Haiku or Sonnet), built like
   `ModelChain.checked_by`. Small. A chime speaks in the chat's voice, which
   Claude plays along with less readily than Gemini.
2. **Sonnet in the chain, reachable by name** ("sonnet, ..." and /compare),
   so the group can judge it at no cash cost. Saves nothing by itself. Needs
   one billed check that it takes `web_search_20260318` and
   `web_fetch_20260318`. Side effect: "claude, ..."
   would name two models and so neither (`llm/names.py`).
3. **A Claude head** (Sonnet, or Opus as before 2026-11-23) over the Gemini
   one: moves nearly all reply spend onto the credit. The
   two sound different, so this is a voice decision first;
   option 2 is how to inform it.

### Explicit Gemini cache markers

OpenRouter documents `cache_control` breakpoints for Gemini: only the last
counts, a write lives 5 minutes and costs input plus storage (about +9% on
flex), reads cost a twentieth, and Gemini 4 needs 4,096 tokens to cache.
Place one on the last history row before a multiple of 10 row IDs, never on
the newest row (a write every turn, never read). Medium effort: Gemini-only content blocks, a
placement helper, a billed probe (does flex accept a write, and does the next
call read it), and tests that Claude and non-Gemini batches are untouched.

### Smaller ones

- **Keep pinned models off 4-bit hosts:** send `provider.quantizations` on
  single-model requests, always allowing `unknown`, skipped when it would
  leave no endpoint. Guards future pins.
- **Let the picture call write its own reply line,** skipping the second
  completion (about 9 seconds) after every picture.
- **Schema-held reminder readings on OpenRouter** (`response_format` with
  `READING_SCHEMA`), as Claude attempts already are. Preventive.

## Considered and set aside

- **Group catch-up and daily digests.** They need the bot to record group
  chatter it was not addressed in, which CLAUDE.md rules out. The Bot API has no
  method to read past messages, so even a one-off "summarise the last 50
  messages" means buffering chatter. Revisit only as a deliberate, opt-in
  privacy decision. That decision was made with Phase 12
  (`/monitor`, 2026-09-22), and `/catchup` was built over what it keeps on
  2026-11-25 (Phase 32).
- **Checklists.** `sendChecklist` works only on behalf of a connected Telegram
  Business account.
- **Spoken replies.** A text-to-speech pipeline for a text-first chat bot.
- **Rolling summaries of old history.** An extra call per trim, and it would
  break the block trimming that keeps the history prefix cached. Old history
  is reached by recall instead (Phase 15), which costs no call; a daily
  summary is under "Recall, next steps".
- **Quiet hours for /chime.** A `.env` window in which it never chimes.
  Dropped by the owner on 2026-11-23.
- **Daily briefing.** Standing spend every day whether or not anyone reads it.
- **Deep research mode.** Many searches and a long paid completion per request,
  against a $60 monthly budget.
- **General plugin framework.** Web search is the tool that matters; more tools
  are more spend and more surface.
- **Local model fallback (Ollama).** A hardware dependency to cover an
  OpenRouter-wide outage.
- **Calendar and email connectors.** OAuth, token storage and upkeep for a hobby
  bot.
- **Answering the owner's personal DMs** through a Telegram Business
  connection. A large privacy and scope change.
- **Moderation, trivia games, event planning.** They solve problems a small
  friend group does not have, or drift from being an assistant.
- **A collaborative document editor.** Telegram has no surface for it.
- **Follow-up suggestion buttons.** Clutter under every reply for little gain.
- **The Claude memory tool.** The model decides what to store about people,
  which is the inference CLAUDE.md rules out and `/learn` was removed for.
- **Claude compaction.** A server-side summary of older turns would keep what
  the history purge and `/forgetme` delete, and the compaction block would
  have to be stored.
- **Recaps through the Batch API.** Half price, but it means sending kept
  chatter off to be summarised, against the 24-hour promise on chatter and the
  direction to send less personal data.
- **The MCP connector and the advisor tool.** Neither fits a chat bot: no
  remote MCP server answers what the group asks, and the advisor is built for
  long agentic runs.
