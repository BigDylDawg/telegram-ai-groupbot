---
paths:
  - "src/gptbot/llm/{catalogue,names}.py"
  - "src/gptbot/db/preferences.py"
  - "src/gptbot/handlers/{compare,effort}.py"
  - "src/gptbot/chat/depth.py"
  - "tests/unit/test_{catalogue,model_menu,model_names,modellist,claude_pins,preferences,compare,retry,retry_steer,think_hard}.py"
---

# Which model answers: pins, menus, names, /effort, /compare, /retry

Also read this before changing `/model` or `/modellist` in
`handlers/commands.py`, or `current_pin`, `_prepare` or `/retry` in
`handlers/chat.py`.

## Pins

- `/model` writes a row in `chat_preferences`, and `ModelChain.led_by` returns a
  re-headed copy, never mutating the shared chain. Compose as pin, then vision
  filter.
- **Validate a stored pin on read**, not only on write, through
  `handlers/chat.py::current_pin`, against the whole listing and never the menu.
  A pin that has gone degrades to auto, is cleared, and logs `model_pin_stale`.
- The search switch, the voice, the effort and `/monitor` share the pin's row.
  Delete the row only when the chat has chosen nothing else on it
  (`_drop_if_empty`), or those silently reset.
- **Who may pin:** any entry that is not free needs `OWNER_USER_ID` or a group
  admin, meaning getChatMember's owner or administrator and nothing else
  (`core/identity.py::ADMIN_ROLES`). A Claude entry always does. Auto and the
  configured primary need nobody. In tests stub the role Telegram returns
  ("member"), never None: that hid this check passing everyone.
- A pinned catalogue model is prepended over the *free* entries, so a turn makes
  at most one cash-paid attempt.
- `/model`'s own edit per button tap is not what the streaming rule guards
  against: a tap is a person, not a stream.

## The catalogue (`/modellist`, PROJECT_PLAN.md 5.2)

- It offers the most capable models within `LLM_MAX_INPUT_PRICE` and
  `LLM_MAX_OUTPUT_PRICE`. Being listed, free and priced does not make a model
  callable, so a pin smoke tests itself first (a `usage` row of kind `smoke`), and
  a failure says which kind it was without naming a URL.
- **`:batch` ids are listed and uncallable** (HTTP 404) and cheaper than their
  parents, so any ranking puts them first. `llm/catalogue.py` filters them after
  the server has counted, so the menu reads the whole ranked list and keeps the
  first fifty that clear the gates.
- OpenRouter sorts every unscored model below every scored one, so a new release
  is never in the fifty. `/modellist <id>` finds it in the whole text-output
  listing (`Catalogue.lookup`) under the same gates (`catalogue.refusal`), the
  same who-may-pin rule and the same smoke test.
- A negative price is not a cheap one: OpenRouter's routers list -1 because the
  bill depends on the route.

## Claude pins (PROJECT_PLAN.md 5.27)

- Any Claude model the key can call may be pinned, by an owner or group admin,
  the owner's choice. `/model` lists what `ClaudeClient.offered` gives: listed by
  the Models API and priced in `CLAUDE_PRICES`, since one without a price counts
  as $0. A whole name beats a fragment of the chain.
- One outside the chain is smoke tested first (`smoke_test_claude`): a 400 hands
  the turn on, so a broken pin would look as if it worked.
- It leads over the **whole** configured chain, not the free entries alone. It is
  validated against the Claude listing, never the OpenRouter catalogue, and kept
  while that listing is unread. Past the cash budget it still leads.
- A name in a message and `/compare` do not reach these models: both are open to
  anyone allowlisted.

## /effort and "think hard"

- `/effort` (`handlers/effort.py`, `chat_preferences.claude_effort`) is low,
  medium, high, or auto for `LLM_CLAUDE_EFFORT`; owner or group admin. Never
  `xhigh` or `max`, which spend a reply's room on thinking. Applied in `_prepare`
  as a view (`with_claude_effort`), so jobs and the chime check keep their own.
- **"think hard"** raises one reply (PROJECT_PLAN.md 5.35,
  `LLM_THINK_HARD_EFFORT`, off by default, `chat/depth.py`). At the start or end
  of a message only. It may be `xhigh`, being one reply somebody asked for, and
  gets `CLAUDE_MAX_TOKENS_CEILING` of room. Open to anyone allowlisted, Claude
  entries only, never a chime or `/compare`. Logged `think_hard`, never the text.

## Asking for a model by name (`llm/names.py`)

- "opus, settle this" (comma or colon form, at the very start, after the bot's
  own @mention) is answered by that model this turn only. Names come from the
  chain's IDs and the chat's valid pin, never a literal. Words in `names.GENERIC`
  name nothing, a name two reachable models share means neither, and a word that
  names nothing reachable is ordinary text.
- Resolved in `_prepare` after the budget wall: past it a paid model asked for is
  logged (`model_by_name applied=False reason=budget`) and the turn runs as
  usual. It wins over the pin for its turn and leaves the stored pin alone.
- Open to anyone allowlisted, Opus included, the owner's choice. Only a message's
  own turn reads a name, never `/retry`, a chime or `/compare`.

## /compare is a side by side, never conversation (`handlers/compare.py`)

- Buttons offer a second model: the chain, then the catalogue's leaders, never
  the chat's own, free ones only past the budget, checked again at the tap.
  Anyone allowlisted, Opus included, but only the asker's tap counts.
- Both models get the turn a message would send, through `headed_by(model, [])`:
  no fallback, which would compare something the buttons did not name, and no
  tools. An answer that is a search written as text is said, not shown.
- Each answer is a `usage` row of kind `compare`, counted by the budget and not a
  reply. Neither is stored in `messages`. A model that fails is said to have
  failed without being named. The question waits in memory for 15 minutes.

## /retry redoes the latest exchange, never an older one

- The same pipeline, dropping the model that answered (`ModelChain.excluding`,
  unchanged when that would leave nothing). The new answer replaces the old row in
  place, so row IDs and trim boundaries hold, and the old message stays on screen.
- Who wrote a reply comes from `messages.model`, never the latest `usage` row.
- A link turn is led by Claude again (`_link_lead`, logged `link_turn
  retry=True`), since only Claude read the page. It is known by the record of the
  newest answered message, in memory (`LINK_TURNS_KEY`); only with no record at
  all, after a restart, is it guessed from links written out in the stored words.
- A reply to an image cannot be retried, because the image is never stored. A
  failed retry leaves the old answer exactly as it was.
- **`/retry <text>` steers it.** The hint goes after the question on that turn
  only, between `[Steer for this answer: ...]` and `[End of steer]`, defused, on
  one line, never stored. Over `MAX_STEER_CHARS` (200) is refused, not clipped,
  before the rate limit. Logged `steered` and `steer_chars`, never the text.
