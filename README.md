# GPTBot

A self-hosted Telegram bot you chat with as an AI assistant, in a direct chat or
in a group of friends. It runs in Docker on your own machine, keeps its data in
SQLite, and gets its answers from [OpenRouter](https://openrouter.ai): a paid
primary model (`google/gemini-3.8-flash` as shipped) with a chain of free models
underneath that take over whenever the primary is busy or down.

Optionally, a Claude model can lead instead, called through the
[Claude API](https://platform.claude.com) directly and paid from the API credit
included with Claude's Max and Team plans (or any funded Claude Console
organization), with the OpenRouter chain underneath as the failover. See
[Claude at the head](#claude-at-the-head).

It is built for one operator and a small allowlist of people, not as a public
service. Nobody can talk to it until you add them.

**What it can do**

- Answer in any chat you allow, streaming the reply as it is written, with
  proper formatting (bold, code blocks, links, quotes).
- Remember each chat's conversation, and recall older exchanges when a question
  mentions them.
- Read photos, PDFs and text files you send it, and, with Claude set up,
  spreadsheets, Office files and zips.
- Search the web when a question needs current information, and cite sources.
- Fall back through a chain of models when one is rate limited, and tell you
  which model answered.
- Let a chat pick its model, its voice (`/persona`), and switch search off.
- Set reminders, by command, by reply or in plain words, and keep facts people
  ask it to remember.
- Post polls and RSVPs, roll dice, greet birthdays, keep a quote book, catch you
  up on what a group said, and look back over a chat's last few months
  (`/wrapped`).
- Optionally, draw pictures, and with Claude run code to make charts and files
  (both off by default).
- In a group, optionally follow the conversation and join in now and then (both
  off by default).
- Stay inside a monthly spending cap you set.
- Send its owner a weekly summary of what it did and spent (optional).

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Using it in a group](#using-it-in-a-group)
- [Bot commands](#bot-commands)
- [Configuration](#configuration)
- [Cost](#cost)
- [What is stored, and for how long](#what-is-stored-and-for-how-long)
- [How it works](#how-it-works)
- [Running and maintaining it](#running-and-maintaining-it)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [What the probe established](#what-the-probe-established)
- [Further reading](#further-reading)
- [License](#license)

## Requirements

- **A machine that stays on**, since the bot only answers while it runs. It
  is light: one small container and a SQLite file. Anything that runs Linux
  Docker images will do.
- **Docker** with the Compose plugin (`docker compose`), **git** and **make**.
  The scripts behind `make` need `bash`, backups and the log summary also need
  `python3`, and the daily backup job uses `cron`.
- **A Telegram bot token**, from [@BotFather](https://t.me/BotFather)
  (`/newbot`).
- **An OpenRouter API key**, from [openrouter.ai/keys](https://openrouter.ai/keys),
  with some credit on the account. The primary model is paid; a few dollars
  lasts a long time for personal use (see [Cost](#cost)).
  Credit also raises OpenRouter's daily cap on free models, which is shared by
  every free model on your account.
- **Your numeric Telegram user ID**, from [@userinfobot](https://t.me/userinfobot).
- Optional: **a Claude API key**, from the [Claude Console](https://platform.claude.com),
  only if a Claude model is to lead the chain.
- Optional: [uv](https://docs.astral.sh/uv/) and Python 3.14, only if you want
  to run the tests without Docker.

## Quick start

```bash
git clone https://github.com/BigDylDawg/telegram-ai-groupbot.git
cd telegram-ai-groupbot
cp .env.example .env
```

Open `.env` and fill in four values:

| Variable | What to put there |
|---|---|
| `TELEGRAM_BOT_TOKEN` | The token BotFather gave you |
| `OPENROUTER_API_KEY` | Your OpenRouter key |
| `ALLOWED_USER_IDS` | Your Telegram ID, plus anyone else who may use the bot, comma separated |
| `OWNER_USER_ID` | Your Telegram ID. The owner can pin paid models and switch group features on and off. If it is unset, only a group's admins can pin one there, and only its creator can switch its features |

Everything else has a working default, with one worth choosing yourself:
`LLM_MONTHLY_BUDGET_USD`, the most the bot may spend on paid models in a month,
is **60** out of the box. Set it to what you are comfortable with (the bot keeps
answering on free models once it is reached). Then start it:

```bash
make run
```

This builds the image, starts the container in the background, and follows its
logs (Ctrl+C stops following; the bot keeps running). The database is created
and migrated automatically on first start, in a Docker volume named
`gptbot-data`, so it survives rebuilds.

You should see a `handlers_registered` line listing your model chain and how
many users are allowlisted. Then open a direct chat with your bot in Telegram
and send `/start`: it replies with what it can do. Send it any question to
check a model answers.

**The allowlist is not optional.** With `ALLOWED_USER_IDS` and
`ALLOWED_CHAT_IDS` both empty the bot answers nobody, on purpose: a missing
setting should never be what opens your bot, and your OpenRouter bill, to all of
Telegram. Someone who is not allowed gets no reply, and the bot logs
`access_denied`.

## Using it in a group

Two things to set up. Do the first **before** adding the bot to the group, or
you will have to add it twice.

### 1. Turn off privacy mode, or @mentions will not work

Telegram bots have **privacy mode on by default**, and it hides ordinary group
messages from the bot entirely. With it on, a bot only receives:

- commands aimed at it explicitly, like `/help@YourBot`
- replies to the bot's own messages
- service messages

So a plain `@YourBot what is X` never reaches the bot, and nothing the bot does
can change that. To fix it:

1. [@BotFather](https://t.me/BotFather) -> `/setprivacy` -> pick the bot -> **Disable**
2. Then add the bot to the group. **If it was already in the group, remove it
   and add it again.** Telegram caches the old setting against the existing
   membership, so without the re-add nothing changes.

With privacy mode off the bot sees every group message but still only answers
an @mention or a reply to one of its own messages. It does not keep or answer
ordinary chatter unless the group turns on `/monitor` or `/chime` (below).

### 2. Allow the group

`ALLOWED_USER_IDS` lets those people use the bot anywhere, including in groups.
To let **everyone** in a group use it, add the group's chat ID to
`ALLOWED_CHAT_IDS`. Group IDs are negative, for example `-1001234567890`.

To find it, send `/changelog@YourBot` in the group (this works even with privacy
mode on), then look in the logs for a `chat_id` that is a negative number:

```bash
docker compose logs | grep chat_id=-
```

Add it to `.env` and apply the change with `docker compose up -d` (see
[Running and maintaining it](#running-and-maintaining-it) for why not
`restart`). The group features (`/monitor`, `/chime`, `/catchup`), `/rsvp`,
`/birthday`, a group's quote book and the traffic counts only work in a group
listed here.

If the group is later upgraded to a supergroup, Telegram gives it a new chat ID.
The bot follows it: it moves the group's history, settings, reminders, quotes
and the rest to the new ID, keeps answering there as long as the old ID is
listed, and sends the owner (`OWNER_USER_ID`) a direct message naming the new
ID to put in `ALLOWED_CHAT_IDS` in place of the old one. That message needs the
owner to have started a chat with the bot; otherwise it is only logged
(`chat_migrated`).

## Bot commands

Anyone allowed to use the bot can use a command unless the last column says
otherwise. Three roles appear there:

- **The bot's owner** is `OWNER_USER_ID`, you.
- **Owners** means the bot's owner, or the creator of the group the command is
  sent in.
- **A group admin** is anyone Telegram lists as an administrator of that group.

Note what that means for money: **any admin of an allowlisted group can pin a
paid model**, which spends from your monthly budget. Only allowlist groups
whose admins you trust with that, or keep the budget low.

**Everyday**

| Command | What it does | Who |
|---|---|---|
| `/start`, `/help` | What the bot does and how to use it | |
| `/reset` | Forget this chat's conversation history (keeps remembered facts, quotes and birthdays) | |
| `/retry` | Answer the last question again, on a different model. Add a hint to steer it: `/retry shorter`, `/retry funnier` | |
| `/stats` | Replies, tokens, cache hits, and this month's spend against the budget (and the Claude credit used this cycle, when Claude is on) | |
| `/wrapped` | A look back at the chat's last few months: counts by month, the most used features, a paragraph, and in groups a few awards | |
| `/changelog` | What changed in the bot lately: `/changelog all` for every release, `/changelog 2026.11.25` for one | |

**Polls, dice and quotes**

| Command | What it does | Who |
|---|---|---|
| `/poll` | Post a native anonymous poll: `/poll Where tonight? \| pizza \| tacos \| curry` (2 to 12 options) | |
| `/roll` | Roll Telegram's die, or let it pick: `/roll pizza \| tacos \| curry` (2 to 6 options) | |
| `/rsvp` | Ask who's coming, with In, Maybe and Out buttons and everyone's name under their answer: `/rsvp Dinner Friday 7pm`. Add a deadline after a `\|` and it closes then with a final count: `/rsvp Dinner Friday 7pm \| Thursday 6pm` | Anyone, in an allowlisted group |
| `/birthday` | Set your birthday for this group, day and month: `/birthday 14 March`. `/birthday` alone shows it, `/birthday off` removes it. On the day the bot wishes you happy birthday in the group | Your own; the bot's owner or the group's owner can set someone else's by replying to them |
| `/birthdays` | Everyone's birthday in this group, soonest first | |
| `/quote` | As a reply, save that line (or the part you highlighted) to the chat's quote book; alone, post a saved one at random; `/quote word` or `/quote @name` finds one | |

**Models, voice and search**

| Command | What it does | Who |
|---|---|---|
| `/model` | Show the model chain and what answered last. Tap a button, or `/model 2`, `/model gemma`, `/model auto`, to choose which model leads in this chat. With Claude on, a button lists every Claude model, and `/model sonnet 5.5` picks one by name | Anyone for free models, Auto and the configured primary; owner or a group admin for other paid ones |
| `/effort` | Show or set how hard Claude thinks before it answers in this chat: `/effort low`, `medium`, `high`, or `auto` for `LLM_CLAUDE_EFFORT` | Anyone to see it; owner or a group admin to change it |
| `/modellist` | Browse the most capable models on OpenRouter within your price ceilings, or pin one by exact ID: `/modellist vendor/model` | Same as `/model` |
| `/compare` | Ask this chat's model and a second one, picked from buttons, the same question: `/compare what's the best pizza topping?`. Both answers are shown with their model tag and neither is kept as conversation | Anyone allowed; past the monthly budget, free models only |
| `/persona` | Pick a voice for this chat: chill friend, roast mode, hype, straight talker, or default. Or write your own: `/persona talk like a 1920s radio announcer`. Or save a whole character: send a `.txt` or `.md` file with `/persona Name` as the caption | |
| `/search` | Show or change whether the bot may search the web in this chat: `/search on`, `/search off` | |

**Reminders and memory**

| Command | What it does | Who |
|---|---|---|
| `/remind` | Set a reminder in plain language: `/remind tomorrow at 5pm to call mum`, or a repeating one: `/remind every weekday at 9am to stretch`, `/remind every 2 hours until 6pm to drink water`. Times are in the chat's timezone | |
| `/timezone` | Show or set the timezone this chat's reminders read times in, by IANA name: `/timezone Europe/London`, `/timezone default` | |
| `/reminders` | List this chat's pending reminders, with cancel buttons | |
| `/remember` | Keep a fact for this chat: `/remember I'm vegetarian` | |
| `/memory` | List what the bot keeps in this chat, with delete buttons | |
| `/forgetme` | Delete your remembered facts, kept group messages, quotes, RSVP answers and birthday in this chat | |

**Group features** (all off by default, groups on `ALLOWED_CHAT_IDS` only)

| Command | What it does | Who |
|---|---|---|
| `/monitor on` / `off` | Keep the group's recent messages (24 hours) so the bot can follow the conversation when asked something | Owners to change; anyone to view |
| `/chime on` / `off` | Let the bot join the conversation unasked now and then. Needs `/monitor` | Owners to change; anyone to view |
| `/catchup` | A short summary of what was said since you last spoke, or over a span: `/catchup 6h`. Needs `/monitor` | Anyone, once every 10 minutes |
| `/optout` / `/optin` | Sent as a reply to someone's message: stop (or resume) keeping that person's messages. `/optout` also deletes their kept messages, quotes, RSVP answers and birthday | Owners |

**For the bot's owner**

The command menu shows each person what they can use: everyday commands for everyone, `/optout` and `/optin` for group admins too, and `/report` and `/announce` in the owner's own direct chat. `/help` follows the same rule: it lists every command, except that the lines for `/report` and `/announce` appear only when the owner asks in a direct chat.

| Command | What it does | Who |
|---|---|---|
| `/announce` | Preview the newest changelog release, then post it to every allowlisted group that hasn't had it. A release never goes to a group twice | The bot's owner, in a direct chat |
| `/report` | The last 7 days across every chat, in a direct chat: replies by model, other work by kind, what is kept, spend against the budget, the OpenRouter balance and the Claude credit, and a line per allowlisted group. The same summary the weekly one sends (see [The weekly summary](#the-weekly-summary)) | The bot's owner, in a direct chat |

## Configuration

All settings live in `.env`. `.env.example` lists every one with a comment
explaining it and why its default was chosen; this table is the short version.
The defaults shown are the values `.env.example` ships. Keep its three model
lines (`LLM_PRIMARY_MODEL`, `LLM_FALLBACK_MODELS`, `LLM_VISION_MODELS`): with
them removed the bot runs on a single free model and reads no images.

| Setting | Default | What it controls |
|---|---|---|
| **Access** | | |
| `TELEGRAM_BOT_TOKEN` | (required) | The bot's Telegram token |
| `OPENROUTER_API_KEY` | (required) | Your OpenRouter key |
| `ALLOWED_USER_IDS` | empty | People who may use the bot anywhere |
| `ALLOWED_CHAT_IDS` | empty | Groups whose every member may use the bot |
| `ARCHIVE_CHAT_IDS` | empty | Groups whose every message is kept for good and can be searched by Claude; see below |
| `ARCHIVE_READER_MODEL` | empty | A Claude model that reads whole conversations from those groups before a year in review is answered, such as `anthropic:claude-haiku-5-5` (about $0.04 each). Empty answers from short moments |
| `OWNER_USER_ID` | empty | The operator, who may spend on paid models and switch group features. Unset means nobody holds it |
| `OWNER_WEEKLY_SUMMARY` | `false` | Send the owner a usage summary of the last 7 days every Monday at 09:00 in `REMINDER_TIMEZONE`. Needs `OWNER_USER_ID` |
| **Models** | | |
| `LLM_PRIMARY_MODEL` | `google/gemini-3.8-flash` | Tried first on every turn (paid) |
| `LLM_FALLBACK_MODELS` | two free models | The chain tried when the primary fails, in order |
| `LLM_VISION_MODELS` | the primary and two free models | Which chain models accept images. `make probe` checks it |
| `LLM_PREFER_FLEX` | `false` | Ask for each model's flex tier first (about half price, lower priority) wherever its own provider offers one at the same quality, falling back to the standard endpoint. Covers the chain and pinned models; an hourly job reads which have one |
| `LLM_REASONING_EFFORT` | `low` | Hidden thinking before each reply: `low`, `medium` or `high`. Mostly a cost setting: see [Cost](#cost) |
| `LLM_MAX_TOKENS` | `4000` | Output budget per reply, in tokens. Never below 600; above 8192 counts as 8192, on Claude too |
| `LLM_TIMEOUT_SECONDS` | `120` | Seconds to wait on a model, search or picture request before giving up on it. A Claude reply that arrives whole rather than streamed is given longer, by its output budget, up to 10 minutes |
| `LLM_HISTORY_TOKEN_BUDGET` | `32000` | How much prompt (history included) each turn may send |
| **Claude** (optional) | | |
| `ANTHROPIC_API_KEY` | empty | Your Claude API key. Needed only when a chain entry or `CHIME_CHECK_MODEL` is written `anthropic:<model id>`; without it such a setting stops startup |
| `LLM_CLAUDE_EFFORT` | `medium` | Effort for Claude entries, `low` to `max`, unless a chat set its own with `/effort`. `LLM_REASONING_EFFORT` keeps governing OpenRouter |
| `LLM_THINK_HARD_EFFORT` | empty | `high` or `xhigh`: the effort Claude uses for one reply when a message starts or ends with "think hard". Empty turns it off |
| `LLM_CLAUDE_MAX_TOKENS` | empty | Output budget per reply on Claude, 600 to 16,384. When Claude leads, a reply that spends it all thinking is tried once more with double. Empty uses `LLM_MAX_TOKENS` |
| `LLM_CLAUDE_CACHE_TTL` | `1h` | How long Claude keeps the conversation cached between replies: `1h` or `5m` |
| `LLM_CLAUDE_CACHE_WARM_PINGS` | `0` | How many times to renew that cache after a chat goes quiet, 50 minutes apart, by reading it. `0` is off; `2` saved most in a replay of one group's replies. Only with the `1h` cache |
| `LLM_CLAUDE_MONTHLY_CREDIT_USD`, `LLM_CLAUDE_CREDIT_RESET_DAY` | `0`, `1` | The monthly credit and the day it refreshes, for `/stats`. `0` shows spend without a ceiling |
| `LLM_WEB_FETCH` | `false` | Lets a Claude turn read a link someone posted. The page is fetched by Anthropic. With it on, a message carrying a link (or replying to one) is answered by the Claude entry |
| `LLM_CODE_EXECUTION` | `false` | Lets a Claude turn run code in Anthropic's sandbox: exact sums, charts and files. Also what opens spreadsheets, Office files and zips people send |
| `CHIME_CHECK_MODEL`, `CHIME_CHECK_EFFORT` | empty, `low` | A model of its own for the chime check. Empty uses the primary |
| **Spending** | | |
| `LLM_MONTHLY_BUDGET_USD` | `60` | Monthly cap across all chats. Past it only free models answer. `0` disables it |
| `LLM_MAX_INPUT_PRICE`, `LLM_MAX_OUTPUT_PRICE` | `4`, `10` | Dollars per million tokens: the most expensive model `/modellist` will offer |
| **Search** | | |
| `LLM_WEB_SEARCH` | `true` | Whether the model may search at all |
| `LLM_WEB_SEARCH_ENGINE` | `exa` | `exa`, `parallel` or `perplexity` |
| `LLM_WEB_SEARCH_RESULTS` | `5` | Pages per search, 1 to 10. Up to three searches a turn share eight pages, or this many if more |
| `LLM_TOOL_ANSWER_HISTORY_TOKENS` | `4000` | History resent with the answer after a search or a picture, in estimated tokens. `0` sends none. A Claude model that asked reads the whole conversation from its cache instead |
| `LLM_WEB_SEARCH_CITY`, `LLM_WEB_SEARCH_REGION`, `LLM_WEB_SEARCH_COUNTRY`, `LLM_WEB_SEARCH_TIMEZONE` | empty | Where a search on a Claude turn takes the asker to be: a city, a region, a two-letter country code, an IANA timezone, any of them. Sent to Anthropic with each search; all empty sends none. A country that is not two letters stops startup |
| `LLM_WEB_SEARCH_BLOCKED_DOMAINS` | empty | Domains search never returns and a link is never fetched from, on every model: bare hostnames, comma separated, subdomains included, at most 64. Anything else stops startup |
| **Pictures** | | |
| `LLM_IMAGE_MODEL` | empty | The model that draws, e.g. `google/gemini-nano-banana-2.1`. Empty means no pictures |
| `LLM_IMAGE_DAILY_CAP` | `10` | Pictures each chat may have per UTC day |
| `LLM_DRAWING_MODEL` | empty | The Claude model that draws with code when the image model cannot be paid for, e.g. `anthropic:claude-opus-5-5`. Empty turns it off |
| `LLM_DRAWING_DAILY_CAP` | `5` | Pictures Claude may draw for each chat per UTC day |
| **Limits** | | |
| `RATE_LIMIT_BURST`, `RATE_LIMIT_PER_MINUTE` | `5`, `12` | Messages per person back to back, then per minute |
| **Group features** | | |
| `CHIME_MIN_MESSAGES`, `CHIME_QUIET_SECONDS` | `5`, `90` | What counts as a pause worth checking |
| `CHIME_COOLDOWN_MINUTES`, `CHIME_DAILY_CAP`, `CHIME_DAILY_CHECKS` | `60`, `6`, `100` | How often it may chime in, and how often it may consider it |
| `CHIME_REACTIONS`, `CHIME_REACTION_DAILY_CAP` | `false`, `6` | Let a chime check react with one emoji instead of speaking, at most this many a day per group |
| `CHIME_FOLLOW_MINUTES`, `CHIME_FOLLOW_DAILY_CAP` | `0`, `20` | Answer something said back to the bot without a tag, for this many minutes after it speaks and at most this often a day per group. 0 is off |
| `CHIME_HISTORY_TOKENS` | empty | Most tokens of history a chime's reply carries, with no older conversation recalled. Empty sends the ordinary window |
| **Reminders** | | |
| `REMINDER_TIMEZONE` | empty (UTC) | The IANA timezone reminders are read in, in a chat that has not set its own with `/timezone`. Also sets when the weekly summary goes out. An unknown name stops startup |
| **Retention** | | |
| `HISTORY_KEEP_DAYS` | `90` | Conversation older than this is deleted |
| `HISTORY_RECALL_TOKENS` | `2000` | Room for older exchanges recalled by search. `0` turns recall off |
| `HISTORY_DAILY_NOTES` | `false` | Once a day, a few lines per chat on what was discussed (topics, never people), searched by recall. Written within an output budget sized for a note; one cut off for length keeps only its finished lines |
| `HISTORY_NOTES_MIN_MESSAGES` | `6` | Messages a chat needs in a UTC day to get a note |
| **Runtime** | | |
| `STREAM_REPLIES` | `true` | Show replies as they are written; `false` sends each one whole |
| `REPLY_FOLD` | `false` | In a group, fold a long answer's tail into a quote collapsed until tapped. Turn on after a test send |
| `RICH_MATH` | `false` | Send a reply that contains maths as a Telegram rich message, so formulas render |
| `RICH_REPLIES` | `false` | Send a reply with a table, or too long for one message, as one rich message, and both `/compare` answers as one |
| `MARK_PHOTOS` | `false` | Let Claude circle, box, label or point at things in a photo somebody sends or replies to, and send it back marked |
| `SOURCES_BESIDE` | `false` | Link each source of a searched Claude reply after the claim it supports, instead of listing them underneath |
| `PROGRESS_LINES` | `false` | Say what a slow streamed reply is doing ("Running code...") once it has been silent for about six seconds |
| `LOG_LEVEL`, `LOG_JSON` | `INFO`, `false` | Logging |
| `DATABASE_URL`, `HEALTH_PORT`, `TZ` | | Leave as shipped when running in Docker |

After changing `.env`, run `docker compose up -d`. Run `make probe` after
changing any model setting (see [Development](#development)).

## Cost

The primary model is paid: `google/gemini-3.8-flash` bills $0.75 per million
input tokens and $3.75 per million output tokens, with cached input at $0.075.
Everything under it in the chain is free. A paid primary is deliberate: the
free tier's daily cap applies to the whole account at once, so a chain of only
free models tends to fail all together.

What keeps the bill predictable:

- **`LLM_MONTHLY_BUDGET_USD`** (default $60) counts every paid request across
  every chat, read from the actual charge OpenRouter reports rather than
  estimated. Past it, paid models stop, a free model answers, and the chat is
  told once. The bot keeps working.
- **`/stats`** shows the month's spend against the budget, attempts that were
  billed and gave no answer included, and `/report` (or
  the weekly summary) the last 7 days across every chat.
- **`LLM_REASONING_EFFORT`** is the biggest lever. Models think before they
  answer, that thinking is billed at the output rate, and you never see it.
  Measured on real conversation, "high" spent 914 hidden tokens to write a
  169-token reply; "low" spent none. Keep it at `low` unless replies get
  shallow.
- **Prompt caching** makes repeated context cheap. The bot keeps the start of
  each prompt identical from turn to turn so OpenRouter's cache keeps hitting
  (`cached_tokens` in the logs).

For scale: a busy group chat where the primary answers every message projected
to roughly $28 a month at "low" effort; a few people chatting now and then
costs a dollar or two a month. Web searches add about $0.007 each, reminders a fraction of a cent, and the group
features a few cents a day at most when switched on.

**With Claude at the head**, replies are paid from the Claude credit, not your
OpenRouter balance. The monthly budget then counts OpenRouter only (pictures,
and turns that fell over to OpenRouter), and `/stats` shows the credit used this
cycle beside it. Claude Opus 5.6 bills $4 per million input tokens, $20 output
and $0.20 for cached input. The conversation stays cached for an hour
between replies (`LLM_CLAUDE_CACHE_TTL`), which costs more to write than the
default five minutes but keeps a group's replies warm across the gaps between
them. A reply costs about $0.13 when the cache is cold
and a cent or two when it is warm; Haiku 5.5, for the chime check, costs about
$0.0001 a check. The Claude API reports tokens rather than a charge, so the bot
prices them from a table in `llm/claude.py`, checked against the Console's own
bill. When the credit runs out the API refuses, and OpenRouter answers until it
refreshes: nothing is ever charged to a card through the bot.

The same holds the other way. When the OpenRouter account cannot pay for a
model, that model is skipped for an hour and the next entry answers with its
own tools, Claude's search and link reading included. Pictures need OpenRouter,
so until then the bot says it cannot make one. So a Claude entry anywhere in the chain leads by itself while OpenRouter is out of funds,
and hands back within an hour of a top-up (a restart does it at once). That is
for replies: jobs that run on the first model alone, such as `/catchup` with no
`CHIME_CHECK_MODEL` set, fail until then. When
neither can be paid for, the bot says so and when the credit renews. In a
direct chat, `/stats` shows the owner which models were refused.

## What is stored, and for how long

Everything is in a SQLite database inside the `gptbot-data` Docker volume.

| What | Kept for | Removed by |
|---|---|---|
| Messages to and from the bot, with the sender's name, @handle and Telegram ID | `HISTORY_KEEP_DAYS` (90) | `/reset` (whole chat), the hourly purge |
| Facts from `/remember` | Until deleted | `/memory` buttons, `/forgetme` |
| Lines saved with `/quote`, with the speaker's name, @handle and Telegram ID and who saved them | Until deleted, longer than `HISTORY_KEEP_DAYS`; `/reset` leaves them | The Delete button under a posted quote (whoever saved it, whoever said it, the bot's owner or the group's creator), `/forgetme`, and `/optout` for that person |
| Daily notes of what a chat discussed, when `HISTORY_DAILY_NOTES` is on (topics, no names) | `HISTORY_KEEP_DAYS` (90) | `/reset`, the hourly purge, and `/forgetme` or `/optout` for every day that person spoke |
| Group messages kept by `/monitor` (text only, clipped to 600 characters) | 24 hours, at most 500 | `/monitor off`, `/optout`, `/forgetme` |
| Every message of a group on `ARCHIVE_CHAT_IDS`, and the older history loaded for it: text only, clipped to 2,000 characters, with the sender's name, @handle and Telegram ID | Until deleted; `/reset` and `HISTORY_KEEP_DAYS` leave them | `/forgetme`, and `/optout` for that person. `/monitor off` stops new ones. Deleting a message in Telegram does not: bots are not told |
| Who had those deleted, and when, so that loading an export again does not bring them back | Indefinitely | |
| Reminders | Until sent or cancelled; a repeating one until cancelled | Cancel buttons |
| `/rsvp` questions, and each answer with the person's first name and Telegram ID | `HISTORY_KEEP_DAYS` (90), or until a later deadline | The hourly purge; `/forgetme` and `/optout` take back that person's answers |
| Birthdays from `/birthday` (day and month, first name, Telegram ID, the year last greeted) | Until deleted; `/reset` leaves them | `/birthday off`, `/forgetme`, and `/optout` for that person |
| A chat's settings: its model, `/effort`, voice (with the text of a written one), search, `/monitor`, `/chime` and `/timezone` | Until changed | The same commands |
| Who an owner opted out (a Telegram ID) | Until opted back in | `/optin` |
| Where a file Claude opened or made is: its name, the Telegram ID of who sent or asked for it, and the sandbox's ID, never its contents | 29 days at most | `/reset`, `/forgetme`, `/optout` for that person, the hourly purge |
| Which changelog releases each group was sent (no text) | Indefinitely | |
| Which credit heads-ups each group was sent (no text) | Indefinitely | |
| Which weeks' usage summaries the owner was sent (a date each, no text) | Indefinitely | |
| Pictures the bot draws | Never stored; the conversation keeps the description it drew from | |
| Group traffic counts (numbers only, no text or names) | Indefinitely | |
| Usage and spend per chat (no user IDs) | Indefinitely | |

Whoever runs the bot can read everything in that database, so tell the people
you allowlist, and especially the groups.

Only messages addressed to the bot are stored as conversation. Ordinary group
chatter is never recorded unless a group turns on `/monitor`, and even then it
is kept apart and for a day at most, except in a group whose operator put it
on `ARCHIVE_CHAT_IDS`, where everything is kept. The other things kept from members are a
line someone saves with `/quote` and a birthday set with `/birthday`, which stay
until deleted, and answers to an `/rsvp`, kept as long as the conversation. Bots,
forwards, anonymous posts and opted-out members cannot be quoted. Messages from people an owner opted out,
and from bot accounts, are never kept.

Backups (`make backup`) hold the conversation too, and keep deleted data until
they rotate out, up to 14 days later. They never contain `/monitor`'s kept
group messages: that table is emptied before the snapshot leaves the container.
They do contain what an `ARCHIVE_CHAT_IDS` group keeps for good.

**Your prompts leave your machine.** Every message the bot answers is sent to
OpenRouter and on to whichever model provider serves it, or, with Claude at the
head, to Anthropic directly, and to OpenRouter only when a turn fails over. Free
model listings in particular can come from providers you have not vetted, so
treat anything said to the bot as visible to a third party.

## How it works

This section is the detail behind each feature, for when you want to know why
the bot behaves as it does.

### The model chain

The primary is tried alone first, up to three times with backoff, because
OpenRouter's rate limits are usually brief: waiting two seconds beats falling
back to a weaker model. That retry is for rate limits only; a timeout or any other
error goes straight to the chain. The rest of the chain is then walked in
batches of three, OpenRouter's limit per request. If every model fails, the bot
says so plainly rather than inventing a reply.

A rate limit that resets hours away (the free tier's daily cap) is recognised
as a wall rather than congestion: the bot stops retrying that model and tells
you when it clears.

Every reply is tagged with the model that served it, because the answer can
come from anywhere in the chain. Each reply also logs what it
cost:

```
replied     served_by=google/gemini-3.7-flash chars=669 prompt_tokens=16007
            completion_tokens=1083 reasoning_tokens=920 cached_tokens=11824
            tokens_estimated=False history_messages=118
```

- `cached_tokens` above zero means the prompt cache is working.
- `reasoning_tokens` is hidden thinking, included in `completion_tokens` and
  billed at the output rate. This example is from the previous primary at a
  higher effort setting, where 85% of the output was invisible. On the current
  primary at `low` it has measured zero; check it after changing models.
- `tokens_estimated=True` means the stream carried no usage figures and the
  counts are approximations that cannot see reasoning. Prefer a measured line
  when reading cost off the logs.

### Claude at the head

Write a chain entry as `anthropic:<model id>`, for example
`LLM_PRIMARY_MODEL=anthropic:claude-opus-5-6`, set `ANTHROPIC_API_KEY`, and that
entry is called through the Claude API instead of OpenRouter. The colon matters:
OpenRouter's own `anthropic/...` models, with a slash, stay OpenRouter models.
A typical chain is Claude first, then the paid OpenRouter model, then the free
ones, so a turn still makes at most one cash-paid attempt. Opus 5.6 needs an
organization that lets Anthropic keep requests for 30 days, the usual setting:
under zero data retention it is refused, and Opus 5.5 is the one to name.

A Claude entry is always tried on its own, at `LLM_CLAUDE_EFFORT`, and retried
on a rate limit like any primary. Three failures hand the turn on at once
instead: Claude declining a request, a request Claude rejects, and the credit
running out. The last also stops the bot trying Claude for every chat until it
clears (an hour, or the time Anthropic names), so a spent credit costs one fast
refusal an hour, not one per message. Every request asks Anthropic to retry a
declined request on another Claude model before giving up (`fallbacks`), where the model has one, and
searching, reading images and drawing pictures all work on Claude turns.

Every Claude reply also names the chat's previous one (Anthropic's cache
diagnostics), and when Anthropic reports why the cache missed, the bot logs
`claude_cache_diagnosis` with the reason (`system_changed`, `tools_changed`,
`messages_changed`, `model_changed`, `previous_message_not_found`,
`unavailable`), its estimate of the tokens lost, and what the cache read and
wrote. Never the content. Some reasons are expected: `messages_changed` with a
small estimate on most turns (the current turn's notes are never stored, so
the next request's copy of it differs; a large one means the start of the
history moved), `tools_changed` on a chime reply (it offers no tools) and, on
older Claude models, on the answer after a picture or another bot function, and
`previous_message_not_found` after a long quiet spell. The chime check and
reading a reminder are not compared, having prompts of their own.

`make probe ONLY=anthropic_auth` checks the key for free; the other
`anthropic_*` checks measure what the design depends on (see
[What the probe established](#what-the-probe-established)).

Each allowlisted group is told about the credit, in plain text, three times a
cycle at most: when the bot's estimate of this cycle's Claude spend passes 80%
of `LLM_CLAUDE_MONTHLY_CREDIT_USD`, when the credit runs out and the backup
model takes over, or that none can (with the date it renews), and when Claude
is answering again. A credit of 0 skips the warning; the other two come from Anthropic's
own refusal. Direct chats are never told.

### Choosing a model

`/model` lists the chain in the order it is tried, marks which models accept
images, and names what answered last. Tapping an entry pins it to lead the chain
in that chat; Auto restores the configured order. A typed fragment has to match
exactly one entry, so `/model free` asks you to be more specific rather than
guessing.

A pin changes only which model is tried first. The rest of the chain stays
underneath, so a pinned model that is rate limited still falls through and a pin
can never leave a chat without a reply. The pin belongs to the chat, not the
person, because a group shares one conversation. If a pinned model is later
removed from `.env`, the chat quietly returns to Auto and the bot logs
`model_pin_stale`.

**Any Claude model.** When Claude is set up, `/model` has a button listing every
Claude model your key can call, read from Anthropic's free Models API at startup
and every hour, so a new one appears by itself once it has a price in
`llm/claude.py` (one without is logged under `unpriced` in `claude_models_read`
and not offered). `/model sonnet 5.5` picks one by name. A model that is not in
`.env` gets one short test call first, then leads over the whole configured
chain. A request carries only what its model accepts: effort is lowered or left
out, and older models get the older web tools. `/effort` sets how hard Claude
thinks in a chat, for whichever Claude model answers there. Changing the model
or the effort costs the chat one reply without its prompt cache.

`/modellist` reaches past `.env` to the OpenRouter catalogue. It ranks models by
a public benchmark score (Artificial Analysis' intelligence index), twelve to a
page, and shows the top fifty that pass four checks: both price ceilings, text
output, reasoning that can be turned down, and not being a `:batch` variant
(OpenRouter lists those, but they only work through its separate batch API). Browsing is free, since listing models is not a generation.

A model too new to have been benchmarked never makes the top fifty, so
`/modellist vendor/model` pins any catalogue model by its exact ID, with the
same checks. Because a catalogue model has never been tested by this bot, it
gets one short test call before the pin lands: being listed does not make a
model callable.

Two rules keep a pin from surprising you. A catalogue pin replaces the paid
primary for that turn rather than adding to it, so a turn makes at most one paid
attempt. And pinning a paid model needs the owner or a group admin (a direct
chat has no admins, so only the owner), on `/model` as on `/modellist`; a
Claude entry counts as paid, since it spends the credit. Free models, Auto and
the configured primary are open to anyone allowed.

On an image turn the chain is filtered to models that accept images, so a
text-only pin is skipped for that turn and logged as `pin_dropped_for_image`.

**Asking for a model by name.** Start a message with a model's name and a comma
or colon, like "gemini, settle this" or "gemma: quick one", and that model
answers this one message, over any pin, which stays as it was. The names come
from the configured models and a pinned one (with the chain `.env.example`
ships: gemini, flash or gemma; an `anthropic:claude-opus-5-6` entry answers to
opus or claude); a word that is not one is just text, and a name two models
share names neither. Anyone allowed can do it, Claude included. Past the
monthly budget a paid model cannot be asked for this way. Only messages
already addressed to the bot are read for a name, so the one surprise is a
friend who shares one: "gemma, you coming?" sent to the bot goes to gemma.

### Memory and recall

Each chat has its own history, stored in SQLite and restored on restart. It is
trimmed by estimated tokens rather than message count, newest first, within
`LLM_HISTORY_TOKEN_BUDGET`. At the default 32,000 a busy chat keeps up to about
190 messages. The window's start stays put until it is full, and then it is cut
to half: that looks wasteful, but a window that slides by one message changes the
start of the prompt on every turn and defeats the cache.

Every turn also searches the chat's older conversation, with SQLite's own
full-text index, for the words of the question, and sends the best matching
exchanges from before the window along as dated background. Asked about
something from three weeks ago, the bot sees what was said about it, and in a
supergroup a reply that used it ends "Earlier: 3 Oct", linking to the message
it drew on, so a remembered thing can be checked. It matches
words, not meaning: "the pizza debate" finds the pizza debate, "that thing last month"
does not. So the model can also ask to search the chat's older messages itself,
by words, by dates ("last month") and by person ("what has Sam said about the
bike?"), when someone mentions something it cannot see or asks about someone.
Anyone in the chat may ask about anyone. It is per chat, never surfaces anyone opted out, and anything
deleted is removed from the index at once.

Replying to a message includes the quoted text as context, whether it came from
the bot or a person. That pulls back something the history window has already
dropped. Highlight part of the message before replying and only that part is
sent, marked as the part meant. Reply to a photo or a file while mentioning the
bot and it opens that too, whoever posted it. So anyone in an allowed group can
have the bot send another member's file to a model provider.

In a group, each message is attributed to whoever sent it, so the bot can follow
a conversation between several people.

### Web search

The model decides when a question needs the web. Models that can call tools are
offered a `web_search` function; when the model uses it, the bot runs the search
through OpenRouter's web plugin (Exa by default), then asks the model again with
the pages' text included. A question needing several lookups can search up to
three times, all at once, sharing eight pages between them. The answer after a
search resends only the newest part of the conversation
(`LLM_TOOL_ANSWER_HISTORY_TOKENS`), and without the recalled older
exchanges or the group's kept messages, since the request that asked already
carried all of it. A search that found nothing is answered with everything. A searched reply lists up to five sources as links under the
answer. Neither sources nor page text are stored. A model that writes its
search out as text instead of calling it (Gemini has, as `call:web_search{...}`)
gets the search it meant, and the raw line never reaches the chat.

If a search fails, the model still answers and says it could not check. Past
the monthly budget nothing searches. The bot reads the text of a link you post
but does not open it: OpenRouter's page-fetching tool refused every request
when tested (see [What the probe established](#what-the-probe-established)).

On a Claude turn, search is Anthropic's own search tool instead: one request,
up to three searches, the model searching and answering together, with the
sources it cited listed the same way ($10 per 1,000 searches, from the credit).
Set `LLM_WEB_SEARCH_CITY` and its siblings and each search there carries that
approximate location, so "what's on tonight" defaults to the right place; the
location goes to Anthropic with every search. Setting or changing it changes
the start of every Claude request, so the next reply in each chat reads
nothing from the cache.
A Claude turn can also open a link someone posted, through Anthropic's fetch
tool, once `LLM_WEB_FETCH=true`. Off by default, because the page is then
fetched by a third party, query string and all. With it on, the answer can quote
the page, and when Claude cites it formally the page is listed under the answer
like a search source, by the address Anthropic fetched (in practice Claude
usually quotes it in plain text instead).

An answer can open up to three links, about 10,000 tokens of each, so it can try
another when one fails or compare two pages.

A linked PDF is measured before it is opened, and one over 100 pages is not: the
bot says so and asks for the pages that matter as a file. Measuring takes about
five seconds and a tenth of a cent, once per link. A PDF whose address does not
look like one, or that a search turned up, is not measured.

With `LLM_WEB_FETCH=true`, a message that carries a link, or replies to one, is
answered by the Claude entry whichever model would otherwise have answered, so
the page can be read. A pinned model, a model asked for by name, or spent
Claude credit keeps the turn as usual, and links in the bot's own answers
(its sources) never count. A link hidden behind a word is written out on the
turn for Claude to fetch, and only when Claude answers it: it is not kept with
the conversation, and no other model sees it. A `/retry` of such an answer is
led by Claude again, so the page is read again (after a restart, only for a
link written out in the message itself).

With `LLM_CODE_EXECUTION=true`, a Claude turn can also run code in Anthropic's
sandbox, which has no internet: exact sums, and charts or files. Ask it to chart
some numbers or make a spreadsheet, and the file arrives in the chat after the
reply (an image as a photo, anything else as a document, several of a kind as one
album), then is deleted from
Anthropic's file store. Free beside search or fetch, and otherwise drawn from
1,550 free sandbox hours a month. Off by default.

A follow-up carries on in the same sandbox, so "make the bars green" changes the
chart it made. It finds your own files of the last day, or anyone's when you
reply to the file. For ten minutes after a file your messages go to Claude even
if another model leads the chat, unless a model is pinned. Only where a file is
gets stored (`workspace_files`), never its contents. Those stay in Anthropic's
sandbox for up to 30 days, with no way to delete them sooner; `/reset`,
`/forgetme` and `/optout` drop the bot's way back to them.

### Pictures

Off until `LLM_IMAGE_MODEL` names a model. Then the model can draw: ask it for
a picture in plain words and it calls a `generate_image` function, the bot
draws through OpenRouter's image API at about 1024 pixels, sends the picture,
and the model adds a line about it. To change a picture, reply to it, the
bot's or anyone's, with what to change, or send a photo with it.

If the image model fails, the bot says so. Each chat gets `LLM_IMAGE_DAILY_CAP` pictures a UTC day, and past the monthly budget
none at all; asked anyway, the model explains why. A picture is never stored:
the conversation keeps only the description it was drawn from.

With `LLM_DRAWING_MODEL` set to a Claude model, such as
`anthropic:claude-opus-5-5`, Claude draws what the image model cannot be paid
for, or everything when no image model is set. People ask in the same words. It
writes the picture as a web page and photographs it in Anthropic's sandbox, so
it is good at cartoons, cards and posters with exact text, and cannot do photos,
likenesses or changes to a photo. The reply comes first and the picture one to
three minutes later. On Opus 5.5 one measured $0.17 to $0.46, so each chat has a
smaller cap of its own, `LLM_DRAWING_DAILY_CAP`. With code execution on too,
reply to a drawing with what to change.

### Personas

`/persona` adds a voice to the system prompt without replacing the base rules,
so attribution, the date and search keep working. A voice someone writes with
`/persona <text>` (up to 1,250 characters) is fenced off and framed as a member's
request about tone, so it cannot switch off the bot's rules. `/persona` shows it
in full so everyone can see what was written. Once a chat has chosen a voice, a
request in a message to "act like" something else colours that one reply and
the chosen voice carries on.

Change the voice and the new one starts as itself: it is shown the last few messages
from before as background, with the bot's replies marked as given in another voice,
so it can follow the conversation without taking them for its own.

For a whole character, with facts, habits and limits of its own, write it in a
`.txt` or `.md` file and send it with `/persona Name` as the caption, or reply to
the file with that. Up to 12,000 characters, fifteen to a chat, each a button under
`/persona` and kept until its saver or an owner deletes it. The bot's own rules
still apply: asked sincerely it says it is an AI, it drops the act for someone
in trouble, and it writes nothing to be passed off as a real person's. With
chiming on, a short summary of the character decides what draws it in. Every
reply carries the whole text, so a long one costs a little more: about 2.6 cents on
the first Claude Opus reply after a quiet hour, and under a tenth of a cent after that.

In a group, replies default to a few sentences, the way a friend in a group
chat answers, unless someone asks for an explanation or other substance.

### /retry

`/retry` answers the latest question again on a different model, by dropping
whichever model wrote the last reply. The old answer stays on screen, history
keeps only the new one, and a retry that fails leaves everything as it was.
Only the most recent exchange can be redone, and not a reply to an image or to
a file only Claude's sandbox can open (neither is kept).

`/retry <hint>`, like `/retry shorter` or `/retry funnier`, redoes it with that
hint, still on a different model. The hint is used once and not kept, and may
be up to 200 characters. `/poll` and `/roll` are not conversation, so a
`/retry` after one redoes the answer before it.

### Reminders

The model reads the request, and the bot confirms the exact time it understood,
with a Cancel button, because a misread "5" is only catchable by the person who
asked. Times are read in the chat's timezone: `/timezone` sets it by IANA name
(`America/New_York`, not `EST`, which several zones share), and
`REMINDER_TIMEZONE` is the default, UTC unless set. A reminder can repeat every
day, every weekday, on chosen days ("every monday and thursday at 9"), every
week, every month, or every so many hours (an hour at least, a week at most),
and may stop at an end ("until friday", "for two weeks"). A clock-time series
keeps its clock time across daylight saving, a monthly one on the 31st goes off
on a short month's last day, a gap is counted in elapsed time, and cancelling it
ends the series. Up to 25 per chat. Whoever set a reminder can cancel it,
and so can the bot's owner or the group's creator. A Claude model reading the
request is held to a fixed JSON shape (structured output); any other model is
asked for the same shape in words. Either answer is checked the same way.

**By reply:** send `/remind tomorrow at 9` as a reply to any message. The
reminder goes off as a reply to that message, and when you name only a time,
it reminds you of that message's text (or the part you highlighted). If an
owner opted that person out, the reminder links to their message without
keeping their words.

**In plain words:** ask the bot directly, e.g. "@bot remind me friday at 6pm to
book the table". The model asks for the reminder in your words, the bot reads
it the same way `/remind` does, and the usual confirmation with its Cancel
button appears before the reply. One reminder per message, and `/retry` never
sets a second one. In testing, remarks like "remind me never to go there
again" were not taken as requests.

Reminders live in the database and a job checks every 20 seconds, so they
survive restarts. Sending one asks no model anything, so it arrives even with
every model down or the budget spent; one that fell due while the bot was off
says it is late.

### The changelog and versions

`src/gptbot/CHANGELOG.md` lists what changed, newest first, in words for the
people using the bot. Its newest numbered heading is the version: the package
build reads it (`[tool.hatch.version]` in `pyproject.toml`), `/help` shows it,
and `/changelog` shows the latest two releases. A version is the day it
shipped, `2026.11.30`, written without leading zeros, with `.1` for a second
release the same day. To release: add a `## <version>` section at the top with
a line per change someone would notice, then deploy.

The model can read it too, through a `read_changelog` function offered beside
the others, so "what's new?" or "since when can you make polls?" is answered
from the list rather than guessed. It is read only when asked: the list never
rides an ordinary turn. Because the list names commands, this is a deliberate
exception to the rule that the model is never told how anything is kept.

### Remembered facts

`/remember` keeps a fact exactly as typed, for the chat it was sent in, under
the name of whoever asked, and every later turn there includes it. Facts are
per chat, so something said privately never comes up in a group. They can be
deleted by whoever added them, the bot's owner or the group's creator. Limits:
200 characters a fact, 10 per person, 50 per chat.

The model is never told how anything is stored, and is told never to claim it
has saved something. So it will not advertise `/remember` in chat; `/help` and
the command menu are where people find it.

`/reset` and `/forgetme` reach different things: `/reset` clears the chat's
conversation and the daily notes made from it, but not facts, quotes, RSVPs or
birthdays; `/forgetme` clears your facts, kept group messages, quotes, RSVP
answers and birthday, and the daily notes of days you spoke, but not the
conversation.

### Polls and dice

`/poll Where tonight? | pizza | tacos | curry` posts a native anonymous Telegram
poll, with 2 to 12 options. Telegram counts the votes and shows the results.
`/roll` rolls Telegram's die, and `/roll pizza | tacos | curry` (2 to 6 options)
lets the die pick: the options are shared across the faces before the roll,
and with 4 or 5 options a spare face rolls again, so the odds stay equal. The
bot then names the result and shows which faces meant what. Neither uses a
model or costs anything, and neither is stored.

A poll can end with a segment of settings: `multi` lets people pick more than
one option, `shuffle` shows the options in random order, `blind` hides the
results until the poll closes, and a time such as `30m`, `2h` or `3d` closes
it then (1 minute to 30 days). For example
`/poll Where tonight? | pizza | tacos | curry | multi shuffle 2h`. A blind poll
needs a time, since nothing else closes it. A last segment holding any other
word is an ordinary option, so `/poll How long? | 1h | 2h | 3h` is still three
choices.

### RSVPs

`/rsvp Dinner at Luigi's, Friday 7pm` posts the question with In, Maybe and Out
buttons, and each person's first name under their answer, so everyone can see
who's coming. Tap a different button to change your mind, or the same one
again to take your answer back. Add a deadline after a `|`
(`/rsvp Dinner Friday 7pm | Thursday 6pm`) and at that time the buttons grey
out with the final counts and the bot posts the final count once, as a reply
to the RSVP. The
deadline is read by a model the way a reminder's time is (a fraction of a
cent); without one, no model is asked. Groups on `ALLOWED_CHAT_IDS` only. An
RSVP and its answers are deleted after `HISTORY_KEEP_DAYS`, and `/forgetme`
takes back your answers.

### Birthdays

`/birthday 14 March` sets your birthday for this group, day and month only, so
no year and no age. `/birthday` alone shows it, `/birthday off` removes it,
and `/birthdays` lists everyone's, soonest first. The bot's owner or the
group's owner can set someone else's by replying to them with `/birthday 2 June`.
On the day, from 09:00 in the chat's timezone (`/timezone`), the bot wishes
the person happy birthday in the group once, mentioning them: a line or two
written by the chat's model in the chat's voice, or a fixed line when past the
budget or no model answers. A birthday is kept until removed (`/birthday off`,
`/forgetme`, or an owner's `/optout`), and `/reset` does not touch it. A
numeric date like `4/3` is refused, since it could be either way round.

### The quote book

Reply to a message with `/quote` to save that line, or the part you
highlighted, to the chat's quote book. `/quote` alone posts a saved one at
random, skipping the last few shown; `/quote word` or `/quote @name` finds one.
Up to 600 characters a quote and 1,000 a chat. Bots, forwards, anonymous posts
and opted-out members cannot be quoted, and it works in direct chats and in
groups on `ALLOWED_CHAT_IDS`. A posted quote names the speaker without their
@handle, so drawing one does not ping them. No model reads the book and it
costs nothing.

Quotes are kept until someone deletes them, longer than conversation
(`HISTORY_KEEP_DAYS`), and `/reset` does not touch them. Each posted quote has
a Delete button for whoever saved it, whoever said it, the bot's owner or the
group's creator. `/forgetme` deletes your quotes and an owner's `/optout`
deletes that person's.

### Group monitoring and chiming in

Both are off by default, need the group on `ALLOWED_CHAT_IDS`, and can be
switched only by the bot's owner or the group's creator.

**`/monitor`** keeps the group's ordinary messages (text and captions, clipped
to 600 characters, for 24 hours, at most 500) so the bot can follow the
conversation when someone asks it something. It still replies only when
mentioned. Turning it on posts what is kept, and anyone joining later is told.
On each turn the newest kept messages, up to about 800 tokens, ride along as
context. An owner can exclude someone by replying to one of their messages with
`/optout`. Telegram does not tell bots about deletions, so a deleted message
stays until it ages out.

**Keeping a group's whole history** is the operator's switch, not a command:
put the group on `ARCHIVE_CHAT_IDS` with `/monitor` on. Every message is then
kept for good, and a Claude model asked about the past can search all of it,
with a few messages around each match. It can also count: who says a word most,
who talks most, the longest someone went quiet, or a look back at a year. With
`ARCHIVE_READER_MODEL` set, a look back has a cheaper Claude model read whole
conversations first, so it can say what led to things and how they ended; it
takes 15 to 20 seconds longer. No other model is sent any of it. Tell
the group first: `/help`, `/monitor` and the welcome to new members say so once
it is on, but people should hear it before it starts. To load what was said
before, export the chat from Telegram Desktop (JSON, no media) and run
`make import-archive FILE=result.zip`, with `DRY=1` first to see the counts and
any senders Telegram says nothing about (`SKIP=id,id` leaves out old bots).
It leaves out bots, anyone opted out, anyone's messages from before their
`/forgetme`, and any message holding something shaped like a key. Running it
again adds only what is new. Supergroups only.

**`/chime`** lets the bot join in unasked. After a pause in the conversation
(by default five new messages, then 90 quiet seconds), the primary model is
shown the recent conversation and asked whether a witty, helpful friend would
say something: an answer, an idea, a correction, or a joke that fits, but not
to repeat itself or intrude on a serious moment. Anything but a clear yes means
silence. It speaks at most once an hour and six times a day by default, never
within ten minutes of answering someone directly, never past the budget, and
fails silently. Each check costs about $0.002. The `chime_checked` and
`chime_skipped` log lines say what each pause did and why.

`CHIME_CHECK_MODEL` gives the check a model of its own, apart from the one that
replies, at `CHIME_CHECK_EFFORT`. A Claude model there (`anthropic:claude-haiku-5-5`,
about $0.0001 a check) gets a prompt written for it, which spells out what a
friend lets pass (a bare laugh or curse, two people making plans, a question
already answered), and answers in a fixed JSON shape. If it fails, the first
OpenRouter model in the chain checks instead, never a free one.

**Reactions** (off by default). Set `CHIME_REACTIONS=true` and the check may
react to one kept message with an emoji instead of speaking, from a small fixed
set: 👍 ❤ 🔥 🤣 😁 👏 🎉 💯 🤔 🤯 😢 👀. A reaction costs nothing beyond the
check that chose it: no reply is written and nothing is stored. Reactions
happen only on checks that already run under the cooldown and caps, and at
most `CHIME_REACTION_DAILY_CAP` (6) a day per group; after that the check goes
back to choosing between speaking and staying quiet. Look for `chime_reacted`
and `chime_react_failed` in the log, and `action=` on `chime_checked`. A group
that restricts its reactions refuses the emoji it does not allow; the bot logs
that and says nothing. Try a reaction in the group before relying on it.

Neither infers facts about people: the bot keeps a fact about someone only when
asked to `/remember` it.

Separately, in any group on `ALLOWED_CHAT_IDS` the bot counts unaddressed
messages per day (numbers only, no text or names), which the owner sees in
`/stats`.

### /catchup

In a group with `/monitor` on, `/catchup` posts a short summary of what was
said since you last spoke, or over a span you name (`/catchup 6h`,
`/catchup 90m`). It puts first anything that asked you something, then what
was decided, then the other topics. It reads only the messages the group keeps
(24 hours, at most 500), says plainly when what you missed reaches past that,
and stores nothing. One completion per ask, on the chime check model if one is
set or the primary otherwise, within an output budget sized for a summary,
counted against the monthly budget as usage kind `catchup` and refused past it.
A summary that still runs out of room is marked as cut short. Each person can ask once every 10 minutes per
chat, and the bot does not chime in for ten minutes after.

### /wrapped

`/wrapped` looks back at the chat's last 90 days, or as far back as history is
kept. Code counts messages to the bot, replies and pictures by month, and the
most used features. In groups it adds awards from what people explicitly did
(messages to the bot, facts kept with `/remember`, reminders still waiting,
lines saved to the quote book),
never anyone opted out. One model call writes a paragraph from those counts and
the daily notes' topics, and it never sees a message or a name. It is recorded
as usage kind `wrapped`, within an output budget sized for a paragraph, and a
paragraph that still runs out of room is marked as cut short. Past the monthly
budget the numbers are posted without the paragraph. Once an hour per chat.

### The weekly summary

With `OWNER_WEEKLY_SUMMARY=true` and `OWNER_USER_ID` set, the bot sends its
owner a direct message every Monday at 09:00 in `REMINDER_TIMEZONE`: the last 7
days in numbers. Replies by the model that served them, how many searched the
web, carried a PDF or had a link read, the other work by kind
(pictures, catch-ups, recaps, daily notes, chime checks and so on), how many
rows had usage the provider never reported, the quotes, reminders and facts
kept, the week's spend, the month's against `LLM_MONTHLY_BUDGET_USD`, the Claude
credit this cycle when Claude is on, the OpenRouter account's remaining
prepaid balance, and a line per allowlisted group. Code counts it all from the
database, apart from the balance, which is read from OpenRouter's free credits
endpoint: no model is asked, so it costs nothing. The balance appears only
here and in `/report`, never in `/stats` or anywhere a group can see it. It
never contains message text, a member's name or a member's ID; direct chats are
only ever summed. A job checks hourly and records each week it sends, so a
restart never sends one twice, and a bot that was down on Monday sends at its
next check that week. The owner has to have started a direct chat with the bot
first, since a bot cannot write to someone who has not. `/report` sends the
same summary at any time, whether or not the weekly one is on.

### Maths

With `RICH_MATH=true`, a reply that contains maths is sent as a Telegram rich
message, so formulas written in LaTeX (`$x^2$`, `$$E = mc^2$$`, `\[...\]`) show
as real maths instead of raw symbols. A streamed reply turns into the rendered
version the moment it finishes. Dollar amounts stay dollar amounts: the bot
decides what is maths itself and escapes every other `$`. Replies without
maths, replies too long for one message, and anything Telegram refuses go out
exactly as they always have. Needs a Telegram app recent enough to show rich
messages (Bot API 10.1, June 2026).

With `RICH_REPLIES=true`, a reply that contains a Markdown table, or is too
long for one ordinary Telegram message, goes out as a single rich message (up
to about 30,000 characters), so tables render and a long answer no longer
arrives in pieces. A streamed answer that filled several messages is collapsed
when it finishes: the first message becomes the whole answer and the rest are
deleted. `/compare` sends both answers in one message, each under a heading
naming its model. Any refusal falls back to the ordinary messages. Off by
default, and either switch works without the other.

With `PROGRESS_LINES=true`, a reply that goes quiet while Claude runs code,
searches or reads a page says so ("Running code (step 2)...") after about six
seconds, in a message the answer then replaces. The trade-off is the
notification: it comes with that line, and the finished answer arrives without
one. Off by default, when a slow reply shows "typing" alone.

### Sources beside claims

With `SOURCES_BESIDE=true`, a searched reply from Claude carries each source as
a small link after the claim it supports, "(news.example)", and the list
underneath keeps only pages not already linked. It applies to streamed replies
(`STREAM_REPLIES=true`); OpenRouter's models do not say which page a sentence
came from, so their replies keep the list. The links are shown, not stored in
the conversation.

### Marking up a photo

With `MARK_PHOTOS=true`, send a photo, or reply to one, and ask for something in
it to be circled, boxed, labelled or pointed at ("circle the typo", "which one
is the fuse? point at it"). Claude says where and the bot draws it, so the photo
is not repainted by an image model and does not count towards the day's
pictures. The marked photo and its reply come from one request. Only Claude is
offered this, so it does nothing when another model leads the reply. Places are
close, not exact: in testing every mark was centred within four pixels of the
thing, on invented scenes up to 2560 pixels wide.

### Asking for more thought

With `LLM_THINK_HARD_EFFORT` set, a message that starts or ends with "think
hard" ("think hard: which flight?", "which flight? think hard") raises Claude's
effort for that one reply and gives it the largest output budget (16,384
tokens). Anyone allowed to use the bot can ask. `/retry think hard` asks the
same Claude model to try the last question again. The words do nothing when
another model leads the reply, or in `/compare`. In testing `high` thought barely
more than `medium`, and `xhigh` up to four times as much, for up to nearly three
times the cost. Whether the answers are better was not measured.

### Buttons, times, previews and files

Cancel and Delete buttons are red, and an RSVP's In is green and Out red. A
closed RSVP keeps its buttons greyed out with the final counts, and a
`/compare` keyboard greys out once the second model is picked, the chosen one
ticked. Times the bot writes itself (reminder confirmations and `/reminders`,
a late reminder's note, an RSVP's deadline, the Claude retry time in `/stats`)
are marked so each reader's Telegram app can show them in that reader's own
timezone; confirmations still show the time in the chat's zone as the bot
understood it, so a misread time can be caught. A searched answer shows a
small preview card of its main source, and other answers show none. When code
execution writes two or more files of a kind, they arrive as one album:
pictures together, documents together.

### Streaming and formatting

Replies appear as they are generated: measured, first text on screen at 2.3
seconds where the full answer took 12.7. A live answer arrives as over a hundred
fragments, and editing the message for each would hit Telegram's rate limit
within a second, so the renderer paces edits to under one a second. An answer
past Telegram's 4,096 character limit continues in a second message.

The model's Markdown is converted to the small HTML subset Telegram accepts.
Headings become bold, since Telegram has no heading tag. The converter
guarantees valid output whatever goes in, because Telegram delivers nothing at
all for a message whose HTML does not parse: it escapes everything first and
only ever emits balanced tag pairs, so an unclosed `**` stays literal. If
Telegram still rejects a message, the same text is sent unformatted.

**Folded long answers** (`REPLY_FOLD`, off by default). In a group, an answer
over about 1,000 characters shows its opening and folds the rest, with its
sources, into a quote collapsed until tapped, the model tag under it. Only when
the whole answer fits one message and the tail is at least about 400
characters. A streamed answer grows on screen as usual and folds on its last
edit. Direct chats never fold. Turn it on after checking a test send in your
group's clients.

### Attachments

Send a file with a caption and the bot reads it.

| Kind | How it is handled |
|---|---|
| Photos and images | Sent to the model as an image. An album is read whole and answered once |
| PDFs | Text extracted locally for every model; up to 50 pages also sent whole to the models that can read a document, so scans, charts and tables are seen |
| Text, code, CSV, JSON, YAML, logs | Decoded and sent as text; past 24,000 characters only the start is, and with `LLM_CODE_EXECUTION=true` the whole file also goes to Claude's sandbox |
| Excel, Word (`.docx`), PowerPoint (`.pptx`), OpenDocument text and sheets, zip, tar and 7z archives, SQLite, Parquet, Jupyter notebooks | Opened with code in Claude's sandbox, with `LLM_CODE_EXECUTION=true`; refused when no Claude model can answer |
| Anything else | Refused by name, not silently ignored |

**Reading an image needs no extra setup; drawing or editing one does.** Ask what
is in a picture, or to read text from it, and that works as shipped. Making one
needs `LLM_IMAGE_MODEL`, a paid model: see [Pictures](#pictures). An image over
8 MB is refused.

Every PDF's text is extracted locally, so every model in the chain can read it.
One of up to 50 pages (and 15 MB) is also sent whole to Claude and to the
OpenRouter models that list file input, which see scanned pages, charts and
tables; the rest of the chain reads the text. A scanned PDF has no text layer,
so it is answered only by a model that can see it, and refused when none in
the chain can. Sent whole, a page measured about 600 tokens on
`google/gemini-4-carbon` and 1,600 on Claude Opus, so 50 pages is about $0.32 on
Opus 5.5 (estimated from a two page test; a searched turn sends it twice). Telegram will not give a bot
a file over 20 MB. An image is part of the turn it arrives on only; follow-up
questions are answered from the conversation, unless they reply to the image.

### Rate limiting and edits

Each person may send `RATE_LIMIT_BURST` messages back to back, then
`RATE_LIMIT_PER_MINUTE` after that. This protects the upstream models, whose
free tier is shared with everyone else on OpenRouter, from one enthusiastic
person degrading the bot for a whole group. A refused
message never reaches the model and is not stored.

Editing a message never gets it answered again, and editing a command never
runs it twice.

## Running and maintaining it

```bash
make deploy           # save the log, then rebuild and recreate the bot
make run              # save the log, start the bot, then follow logs
make savelogs         # save the running container's log to backups/logs
make logs             # follow the logs
make health           # the running bot's health status
make logreview        # summarise the logs; make logreview SINCE=24h
make backup           # snapshot the database; make backup DEST=./backups
make backup-schedule  # install a daily backup cron job, safe to re-run
make help             # every target
```

**Applying changes.** After editing `.env`, run `docker compose up -d`, not
`docker compose restart`: compose bakes the environment in when it creates the
container, so `restart` keeps the old values. To update the code, `git pull`
then `make deploy`. Database migrations run automatically at startup.

**Logs survive a deploy only if saved.** Docker deletes a container's log
with the container, and `up -d` recreates it whenever the image or `.env`
changed. `make deploy` and `make run` save it first, gzipped and with any
token or key redacted, to `backups/logs/`, kept 90 days. Calling
`docker compose up -d` by hand skips that, so run `make savelogs` before it.

**Rolling back** to an older version needs the database downgraded first
(`docker compose exec gptbot alembic downgrade <revision>`, while the newer
version is still running), because an older
image refuses to start against a newer schema. `alembic history` in the same
container lists the revisions. Restoring a backup also works.

**Do not use `docker compose config`** to inspect settings: it prints your API
key and bot token in plain text.

**Health.** The container serves a JSON status on `HEALTH_PORT`, which compose
uses as its healthcheck. It is not published to the host; the bot only makes
outbound connections.

```json
{"status": "ok", "database": "ok", "uptime_seconds": 11.2,
 "seconds_since_last_update": 1.8}
```

`database` is a real query, not a file check. `seconds_since_last_update` is
reported but never makes the bot unhealthy, because a quiet chat is not a
broken bot.

**Backups.** `make backup` uses SQLite's `.backup` command rather than copying
the file, which can produce a corrupt snapshot of a live database. Each
snapshot is integrity checked and row counted before it is compressed, so a
failed backup fails loudly. The newest 14 are kept. `make backup-schedule`
runs it daily at 04:17 local time, logging to `backups/backup.log`, and
`make logreview` warns when the newest backup is over 36 hours old or no job is
scheduled. `backups/` is gitignored.

## Troubleshooting

**The bot does not answer me at all.** Check that your ID is in
`ALLOWED_USER_IDS` and that you ran `docker compose up -d` after editing `.env`.
An `access_denied` line in `make logs` means the bot received your message and
you are not allowlisted.

**The bot ignores a message in a group.** Set `LOG_LEVEL=DEBUG` in `.env` and
run `docker compose up -d`. A `group_message_ignored` line means the bot
received it but it was not addressed to the bot. No line at all means Telegram
never delivered it, so privacy mode is still on: see
[Using it in a group](#using-it-in-a-group).

**"Every model I can reach is busy."** The whole chain was rate limited. The
free models share an upstream pool, so this happens and usually clears in
seconds. "I have used up my quota for now" is different: the account hit
OpenRouter's daily cap on free models, and the reply says when it resets.

**The bot does not know what was just said in the group.** Check that
`/monitor` is on, the group itself is on `ALLOWED_CHAT_IDS`, the speaker has not
been opted out, and the message is under 24 hours old.

**A reminder never arrived.** Delivery runs every 20 seconds, so a reminder is
at most that late. `make logreview` counts reminders sent, dropped and retried;
a `reminder_dropped` line means the chat was gone or sending failed for a day.

**Replies got expensive.** Check `/stats`, then the `reasoning_tokens` and
`cached_tokens` fields on the `replied` log lines. Reasoning has measured zero
on the current primary at `low` effort; if a new primary reasons anyway, the
hidden tokens are the likely cost, so lower the effort or change the model.

## Development

```bash
make install          # set up the local uv environment (only for RUNNER=uv)
make check            # lint + typecheck + tests
make test             # tests only
make test K=cap       # a single test, by pytest -k expression
make fmt              # format and autofix lint
make probe            # re-check the live API findings (costs money, see below)
```

`RUNNER` picks the toolchain: `docker` (the default, and the image the bot ships
in) or `uv` (faster, for iterating), for example `make test RUNNER=uv`. Run
`make check` with the Docker default before committing: the dev image runs with
`--env-file .env` and catches configuration bugs a bare local run cannot see.
So the Docker runner needs a `.env` file to exist.

To autogenerate a database migration, with either runner:

```bash
make revision M="msg"
```

It compares the models with a throwaway database at the newest migration, never
the bot's, and leaves the new file in `migrations/versions`.

Tests never touch the network. `make probe` is the one thing that talks to the
live API: it re-verifies every finding below against OpenRouter and writes
`probe_results.json`, exiting non-zero if a finding the design depends on stops
holding. Since the primary is paid, a full run bills for every call it makes;
`make probe ONLY=<check>` runs one check. Run it before putting any new model in
the chain: a model being listed and free does not mean it is callable.

### Contributing

Pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says how to make one
and what happens to it. Report a security problem privately, as
[SECURITY.md](SECURITY.md) describes.

Code style: Python 3.14, full type hints under `mypy --strict`, `ruff`, async
throughout. `CLAUDE.md` holds the conventions, and `.claude/rules/` the rules for each
feature.

## What the probe established

Measured against the live API, not assumed. These drive the design, and
`make probe` re-checks them.

1. **Reasoning is spent first, and billed.** Models reason before answering,
   and on the current primary it cannot be switched off. So the bot always sends
   an explicit `reasoning_effort`.
2. **A small `max_tokens` yields nothing, not less.** With `max_tokens: 20` the
   model spent the whole budget reasoning and returned no content at all. Hence
   a 600-token floor, and an empty completion being treated as a failure rather
   than an empty reply.
3. **OpenRouter's `models[]` fallback array caps at three.** A fourth is a hard
   400, so a longer chain is walked in batches.
4. **Retry the primary before falling back.** The free pool congests globally
   and briefly. In two probe runs the entire chain failed at once while the
   primary alone answered after an eight second wait.
5. **Search is the model asking and the bot searching.** OpenRouter's
   server-side search tool worked only with Google's search, at $0.028 to
   $0.056 a reply, and timed out twice in five calls. The older web plugin
   works with Exa, Parallel and Perplexity on any model for under a cent.
   Results go into the current message, because handed back as a tool result
   they made Gemini search again. Asked something needing two lookups, the
   primary asks for both in one response, so up to three run together.
6. **Reading a link is not available through OpenRouter.** `openrouter:web_fetch`
   was refused for every request shape tried, while search worked in the same
   request, and no catalogue model advertises a fetch price. So on an OpenRouter
   turn the bot reads a link's text and nothing behind it; a Claude turn can open
   one with `LLM_WEB_FETCH=true`.
7. **Pictures work the way search does.** Offered a `generate_image`
   function, the primary called it for drawing requests and nothing else, with
   no text beside the call. Google's Nano Banana 2.1 drew a 1K picture in about
   10 seconds for $0.036 and edited one from a photo for $0.037. (Another
   image model, `google/gemini-3.1-flash-image`, costs about $0.068 a picture and
   sends a PNG of 1.6 to 1.8 MB.)

Also confirmed: streaming works (the parser skips OpenRouter's keepalive lines),
and prompt caching is active, which is why the system prompt is kept identical
from turn to turn.

**On the Claude API** (the `anthropic_*` checks, 2026-10-26):

- **Effort barely matters on chat.** Opus 5.5 spent 31 to 91 thinking tokens on
  a chat turn at every effort level, and a 20-token budget still came back
  empty, as finding 2 says.
- **The cache holds through stored history.** A repeat call read all 5,050
  cached tokens, with breakpoints at the end of the system prompt and of the
  stored conversation.
- **The history costs more than the search.** One search added about 1,400
  tokens; a searched reply over a long history cost $0.040 with a warm cache,
  where the cold history, not the search, was what made a cold one $0.165.
- **Pictures and the chime check work.** Claude answered the "picture sent"
  note in character, and the Haiku check stayed quiet on "wait..." and "^" and
  answered a question naming the bot.
- **The price table matched the bill.** $0.2756 by the table, $0.28 on the
  Console.

## Further reading

- `PROJECT_PLAN.md`: the design, the phase-by-phase build, and the reasoning
  behind each feature (section 5 onward covers everything after the core bot).
- `IDEAS.md`: what else was considered, and why it was or was not built.
- `CLAUDE.md`: the conventions and rules for changing the code, with an index of
  `.claude/rules/`, which holds the rules and measured findings for each feature.
  Written for AI coding assistants, and just as useful to a person.
- `.env.example`: every setting, with the measurement behind its default.

The model chain is the feature, not any particular model. Free listings get
withdrawn, repriced or restricted without notice, and this project has lived
through it several times: the original primary left the free tier the day its
identity was revealed. Swapping a model is a change to `.env`, not to code. After any such
change, run `make probe` and watch `served_by` in the `replied` log line, which
is the only place that shows which model is actually answering.

## License

MIT. See [LICENSE](LICENSE).
