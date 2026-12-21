"""Application settings, loaded from the environment and .env.

Nothing in this module has a default that would let the bot talk to a stranger:
an empty allowlist denies everyone, which is the safe direction to fail.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from gptbot.llm.limits import MAX_TOKENS_FLOOR, batch_models
from gptbot.llm.providers import is_claude

ReasoningEffort = Literal["low", "medium", "high"]
# The Claude API's own levels, two more than OpenRouter takes.
ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]
# How long a Claude prompt cache entry lives (llm/claude.py, CacheTTL).
ClaudeCacheTTL = Literal["5m", "1h"]


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


# A hostname with at least one dot: what both search APIs take as a domain.
_HOSTNAME = re.compile(r"(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]*")
# The most domains Claude's tools take in one list.
MAX_BLOCKED_DOMAINS = 64


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `model_` is a pydantic-protected prefix and every LLM setting here is
        # named LLM_*, so no field collides with it.
        protected_namespaces=(),
    )

    # Telegram
    telegram_bot_token: SecretStr
    # NoDecode is load bearing. Without it pydantic-settings treats a set or a
    # list as "complex" and tries to JSON-decode the environment value before
    # any validator runs, so ALLOWED_USER_IDS=111,222 raises SettingsError and
    # the bot cannot start. NoDecode hands the raw string to _parse_id_set
    # instead. Covered by test_config.py::test_csv_ids_parse_from_real_env.
    allowed_user_ids: Annotated[set[int], NoDecode] = Field(default_factory=set)
    allowed_chat_ids: Annotated[set[int], NoDecode] = Field(default_factory=set)
    # Groups whose messages are kept for good and searched when Claude is asked
    # about the past (Phase 51). Each must be on ALLOWED_CHAT_IDS and have
    # /monitor on. Tell the people in one before adding it: PROJECT_PLAN.md 5.39.
    archive_chat_ids: Annotated[set[int], NoDecode] = Field(default_factory=set)
    # The Claude model that reads whole conversations from those for a year in
    # review, up to twelve parts of 20,000 tokens, before the chat's own model
    # answers (llm/lookback.py): $0.04 on anthropic:claude-haiku-5-5. Empty, the
    # default, answers from short moments alone.
    archive_reader_model: str = ""

    # Who operates this bot, as distinct from who may talk to it. The allowlist
    # is a flat set and says nothing about authority, and the only other notion
    # of rank the bot has is the "chat owner"/"admin" that getChatMember
    # reports, which is per group and absent in a direct chat. So anything that
    # spends the operator's money needs this rather than either of those.
    # Unset means nobody holds it, which fails closed.
    owner_user_id: int | None = None
    # Phase 35: a plain direct message to the owner every Monday at 09:00 in
    # REMINDER_TIMEZONE, the last 7 days counted from the database by code,
    # no model. Off by default; needs OWNER_USER_ID. /report works either way.
    owner_weekly_summary: bool = False

    # OpenRouter
    openrouter_api_key: SecretStr
    # Deliberately a free model, though the shipped .env names a paid one: a
    # default that spends money if the environment is missing is the wrong way
    # round. Nothing runs on this default anyway, since the API key has to come
    # from the environment regardless.
    llm_primary_model: str = "google/gemma-4-31b-it:free"
    llm_fallback_models: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Reasoning bills at the completion rate, which on a paid primary is five
    # times input, so this is a cost dial as much as a quality one. See .env for
    # the measurement behind the shipped "low". Not every chain entry accepts
    # the parameter; OpenRouter drops it for those rather than rejecting.
    llm_reasoning_effort: ReasoningEffort = "low"
    # Not every model in the chain accepts images. Sending one to a text-only
    # model is a hard 400 ("No endpoints found that support image input"), so
    # the chain is filtered to these when an image is attached. Verified by
    # scripts/probe.py rather than trusted.
    llm_vision_models: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Ask for a model's flex tier first, wherever its own provider offers one
    # at the same quality, falling back to the standard endpoint and then
    # anything else (llm/flex.py). Covers the chain and every pinned model; an
    # hourly job reads which have one. Probed 2026-11-24 on gemini-4-carbon
    # (probe.py::check_flex_tier): half the price, first text no slower.
    llm_prefer_flex: bool = False

    # Phase 17, PROJECT_PLAN.md 5.8. A chain entry written anthropic:<model id>
    # is called through the Claude API directly, paid from the credit included
    # with a Claude subscription; everything else stays on OpenRouter. Unset,
    # with no such entry, the bot runs exactly as before. Set with one, a
    # missing key fails startup (see _claude_needs_a_key) rather than every turn.
    anthropic_api_key: SecretStr | None = None
    # Effort for Claude entries, always sent: on Opus 5.5 and 5.6 it is the only
    # thinking control there is. Phase 0 measured chat turns spending 31 to 91
    # thinking tokens at every level, so it moves cost and length very little.
    # LLM_REASONING_EFFORT keeps governing OpenRouter entries.
    llm_claude_effort: ClaudeEffort = "medium"
    # What "think hard" in a message asks of Claude, for that reply alone, with
    # the most room a reply can have. Unset, the words are only words. "high"
    # was barely more than medium on Opus 5.5 and "xhigh" two to four times the
    # thinking on open questions (2026-12-17).
    llm_think_hard_effort: Literal["high", "xhigh"] | None = None
    # A reply's output budget on a Claude entry, which may be larger than
    # LLM_MAX_TOKENS. That one is a cash backstop for OpenRouter; Claude draws
    # on subscription credit, and live Opus at high effort spent a whole
    # 2,000-token budget thinking (2026-12-01), returning nothing. Unset, Claude
    # gets LLM_MAX_TOKENS as before. A job with a size of its own (a chime
    # check, /catchup, notes) keeps that size on Claude too.
    llm_claude_max_tokens: int | None = Field(default=None, ge=MAX_TOKENS_FLOOR)
    # How long the cached system prompt and conversation stay warm between
    # Claude requests. "1h" writes at 2x the input price rather than 1.25x,
    # and pays for itself when a chat's replies come 5 to 60 minutes apart,
    # as a group's do and every chime does (it never comes within ten minutes
    # of the bot's last reply). Anthropic's guidance and the arithmetic in
    # PROJECT_PLAN.md 5.8; "5m" is the API's own default.
    llm_claude_cache_ttl: ClaudeCacheTTL = "1h"
    # How many times after a reply to renew that chat's cache, 50 minutes
    # apart, by reading it (llm/warming.py). 0 is off, and it does nothing
    # with the "5m" cache. Replayed over a group's replies, 2 saved most: each
    # further ping cost more than it kept (PROJECT_PLAN.md 5.30).
    llm_claude_cache_warm_pings: int = Field(default=0, ge=0, le=6)
    # The monthly credit, for /stats and nothing else: the API refusing is the
    # real limit. 0 means unknown, and /stats shows spend without a ceiling.
    llm_claude_monthly_credit_usd: float = Field(default=0.0, ge=0)
    # The day of the month the credit refreshes, which is the subscription's
    # billing day, not the calendar month the cash budget counts.
    llm_claude_credit_reset_day: int = Field(default=1, ge=1, le=28)
    # Lets a Claude turn read a link someone posted, through Anthropic's fetch
    # tool. Off by default: the page is fetched by a third party, query string
    # and all. PROJECT_PLAN.md 5.5 and 5.8.
    llm_web_fetch: bool = False
    # Lets a Claude turn run code in Anthropic's sandbox (Phase 20): exact sums,
    # and files such as charts, sent to the chat after the reply. Off by
    # default, the owner's switch. PROJECT_PLAN.md 5.11.
    llm_code_execution: bool = False

    # Phase 8. Ceilings on what /modellist will offer, in dollars per million
    # tokens, passed straight through as OpenRouter's max_price and
    # max_output_price so the filtering happens server side and this bot does
    # no pricing maths. Note the units differ from the catalogue's own
    # pricing.prompt, which is dollars per single token: crossing the two
    # produces a filter that admits everything or nothing and looks like it
    # works. See llm/catalogue.py::PER_MILLION.
    llm_max_input_price: float = 4.0
    llm_max_output_price: float = 10.0
    # A ceiling on the rate is not a ceiling on the bill: it prices a token,
    # not how many get spent. This is the actual monthly limit, in USD, across
    # every chat and counting every paid completion including the configured
    # primary. Zero disables the wall entirely.
    llm_monthly_budget_usd: float = 60.0
    # History, in estimated tokens, that the answer after a web search or a
    # picture carries. The request that asked for the tool already sent the
    # whole window, and the answer resends it uncached (ModelChain._lean), so
    # only the newest part goes again. The system prompt is never cut, and a
    # window smaller than this is sent whole. Zero sends no history. A search
    # that found nothing is answered with everything, as before.
    llm_tool_answer_history_tokens: int = Field(default=4000, ge=0, le=200_000)
    # Web search. The model asks through a web_search function, offered to any
    # model that can call tools, and the bot searches with OpenRouter's web
    # plugin: llm/search.py records why it is built that way. The engine's fee
    # lands in usage.cost, so the budget above counts it. False turns it off.
    llm_web_search: bool = True
    # Exa gave the best answer of the engines that worked, at $0.007 a search.
    # Parallel and Perplexity also worked, at $0.005. Firecrawl needs an account
    # of its own and did not, and the server-side tool worked with none of them.
    llm_web_search_engine: Literal["exa", "parallel", "perplexity"] = "exa"
    # Pages per search. Exa prices up to ten into one request, and each page adds
    # up to 1200 characters of text to the prompt that answers.
    llm_web_search_results: int = Field(default=5, ge=1, le=10)
    # Where Claude's search tool takes the asker to be, so "weather tomorrow"
    # or "open now" defaults to the right place: a city, a region, a
    # two-letter ISO 3166-1 country code and an IANA timezone, any of them.
    # Sent with every search on a Claude turn, as the tool's user_location;
    # all empty, the default, sends none. The OpenRouter search ignores them.
    # Deployment config, so never a literal anywhere else.
    llm_web_search_city: str = ""
    llm_web_search_region: str = ""
    llm_web_search_country: str = ""
    llm_web_search_timezone: str = ""
    # Domains no search returns and no fetch reads, on both paths: OpenRouter's
    # web plugin as exclude_domains, Claude's search and fetch tools as
    # blocked_domains. Hostnames only, comma separated (example.com covers its
    # subdomains); empty, the default, blocks nothing. Checked at startup,
    # like the country: Claude answers a bad entry with a 400, which would
    # quietly take search off every Claude turn.
    llm_web_search_blocked_domains: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # The IANA zone /remind reads clock times in, in a chat that has not set
    # its own with /timezone. Checked at startup: a typo would otherwise
    # surface as every reminder in every chat refusing to be read.
    reminder_timezone: str = "UTC"
    # Pictures. The model asks through a generate_image function, offered on
    # the same attempts as search, and the bot draws with this model through
    # OpenRouter's /images endpoint: llm/image.py records why it is built that
    # way. Paid, and no free model can draw, so empty, the default, turns it
    # off. Measured 2026-10-06: google/gemini-nano-banana-2.1, $0.036 a 1K image.
    llm_image_model: str = ""
    # Pictures one chat may have drawn per UTC day. A guard on spend rather than
    # a ration: the budget above still stops them for every chat at once.
    llm_image_daily_cap: int = Field(default=10, ge=0)
    # Claude drawing with code in its sandbox when the image model cannot be
    # paid for, or none is set (llm/drawing.py). A Claude entry, such as
    # anthropic:claude-opus-5-5; empty, the default, turns it off. A drawing
    # takes a minute or three and measured $0.12 to $0.46 on Opus 5.5, so its
    # cap per chat and UTC day is its own, and lower.
    llm_drawing_model: str = ""
    llm_drawing_daily_cap: int = Field(default=5, ge=0)
    # Sized for high effort: reasoning is spent first, so the budget has to
    # cover the thinking and still leave room for a full answer.
    llm_max_tokens: int = Field(default=4000, ge=MAX_TOKENS_FLOOR)
    llm_timeout_seconds: float = 120.0
    # The whole payload, system prompt and current turn included. The ceiling
    # is not this bot's to enforce: the request has to fit the smallest context
    # in the chain, because with a models array any entry may be the one that
    # answers, and that number moves with LLM_FALLBACK_MODELS. As configured
    # the smallest is openrouter/free at 200K. Above the fitting window, cost
    # is latency and pool pressure rather than money.
    llm_history_token_budget: int = Field(default=32000, gt=0)

    # Rate limiting. Protects the shared upstream pool, not a paywall: one
    # enthusiastic user in an allowlisted group can otherwise degrade the bot
    # for the whole room.
    rate_limit_burst: int = Field(default=5, ge=1)
    rate_limit_per_minute: float = Field(default=12.0, gt=0)

    # Chiming in (/chime): after a lull in a monitored group, the primary is
    # asked whether to join in. Never per message, and bounded three ways: a
    # cooldown, a daily cap on joining in, and a daily cap on the checks
    # themselves, since each is a paid completion. PROJECT_PLAN.md 5.6.
    chime_min_messages: int = Field(default=5, ge=1)
    chime_quiet_seconds: int = Field(default=90, ge=10)
    chime_cooldown_minutes: int = Field(default=60, ge=0)
    chime_daily_cap: int = Field(default=6, ge=0)
    chime_daily_checks: int = Field(default=100, ge=0)
    # The model that decides whether to join in, apart from the one that
    # replies. Empty means the chain head, as before Phase 17. Pointed at a
    # small Claude model, a check costs about $0.0001 (Phase 0) instead of a
    # head-model call at the head's effort.
    chime_check_model: str = ""
    # Low or medium or high, which both APIs take.
    chime_check_effort: ReasoningEffort = "low"
    # Phase 31: the check may react to a kept message with one emoji instead
    # of speaking or staying quiet. No completion and no stored turn, only on
    # checks that already run, and at most CHIME_REACTION_DAILY_CAP a day per
    # chat. Off by default: a reaction send has not been checked in the group.
    chime_reactions: bool = False
    chime_reaction_daily_cap: int = Field(default=6, ge=0)
    # Phase 53: for this many minutes after the bot speaks, a message said back
    # to it is answered without a tag, at most CHIME_FOLLOW_DAILY_CAP times a day
    # per chat and apart from CHIME_DAILY_CAP. 0 is off.
    chime_follow_minutes: int = Field(default=0, ge=0, le=60)
    chime_follow_daily_cap: int = Field(default=20, ge=0)
    # The most tokens of history a chime's reply carries, or unset for the
    # ordinary window. A chime never reads the cache (0 of 63 in 30 days to
    # 2026-12-02), so its whole window is paid in full for a reply of a few
    # sentences. A capped chime recalls no older conversation either.
    chime_history_tokens: int | None = Field(default=None, ge=0)

    # Retention: conversation with the bot is deleted this many days after it
    # was said, in every chat, by an hourly job. 90 is the owner's choice of
    # 2026-09-23, first set at 30 "for now" and raised the same day before
    # anything was purged. Messages that old left the history window long
    # before, so what goes is scrollback nobody reads. Facts kept with
    # /remember are not conversation and stay until someone deletes them.
    history_keep_days: int = Field(default=90, ge=1)
    # Recall (Phase 15): the most tokens of older conversation, found by
    # searching the stored history for the words of the question, that one
    # turn may carry. The history window is charged this every turn, found or
    # not, so the cut holds still for the cache. 0 turns recall off.
    history_recall_tokens: int = Field(default=2000, ge=0)
    # Daily notes (Phase 23): once a day a completion writes a few lines on
    # what each chat discussed, topics and never people, searched by recall.
    # Off by default. A chat needs this many stored messages in a UTC day for
    # a note.
    history_daily_notes: bool = False
    history_notes_min_messages: int = Field(default=6, ge=2)

    # Operations
    health_port: int = Field(default=8080, ge=1, le=65535)

    # Behaviour
    stream_replies: bool = True
    # Phase 27: in a group, a long answer shows its opening and folds the rest,
    # with its sources, into a quote collapsed until tapped. Off by default:
    # Telegram clients have not been checked showing one on an edited message.
    reply_fold: bool = False
    # Phase 39: a reply carrying maths goes out as a Telegram rich message, so
    # its LaTeX renders. Off by default, like the fold: on after a test send.
    rich_math: bool = False
    # Phase 40f: a reply carrying a table, or too long for one ordinary
    # message, goes out as one rich message, and /compare sends both answers
    # in one. Independent of RICH_MATH. Off by default until a test send.
    rich_replies: bool = False
    # Say what a slow streamed reply is doing (running code, searching, reading
    # a page) once it has been silent for a few seconds (Phase 47). Off, the
    # chat shows "typing" alone, as before.
    progress_lines: bool = False
    # Let Claude circle, box, label or point at things in a photo somebody sends
    # or replies to (Phase 49). Drawn here, so it costs no more than the reply.
    mark_photos: bool = False
    # Put each source of a searched Claude reply beside the claim it supports,
    # instead of in a list under the reply (Phase 50).
    sources_beside: bool = False
    database_url: str = "sqlite+aiosqlite:///data/gptbot.db"
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("allowed_user_ids", "allowed_chat_ids", "archive_chat_ids", mode="before")
    @classmethod
    def _parse_id_set(cls, value: object) -> object:
        """Accept "1,2,3" from the environment as well as a real collection."""
        if isinstance(value, str):
            return {int(item) for item in _split_csv(value)}
        return value

    @field_validator(
        "owner_user_id",
        "llm_claude_max_tokens",
        "llm_think_hard_effort",
        "chime_history_tokens",
        mode="before",
    )
    @classmethod
    def _blank_owner_is_none(cls, value: object) -> object:
        """A blank optional setting (OWNER_USER_ID=) means unset, as .env.example ships it.

        Without this the empty string reaches int parsing and the bot never starts.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_fallback_models", "llm_vision_models", mode="before")
    @classmethod
    def _parse_model_list(cls, value: object) -> object:
        if isinstance(value, str):
            return _split_csv(value)
        return value

    @field_validator("llm_web_search_blocked_domains", mode="before")
    @classmethod
    def _parse_blocked_domains(cls, value: object) -> object:
        if isinstance(value, str):
            return _split_csv(value)
        return value

    @field_validator("llm_web_search_blocked_domains")
    @classmethod
    def _blocked_domains(cls, value: list[str]) -> list[str]:
        """Bare hostnames, lower case, each once, at most 64.

        No scheme, path or port, and never an IP address: Claude's fetch tool
        refuses all of those, and a refusal would drop search from the turn.
        """
        cleaned: list[str] = []
        for entry in value:
            domain = entry.strip().lower().rstrip(".")
            numeric = domain.replace(".", "").isdigit()
            if numeric or _HOSTNAME.fullmatch(domain) is None:
                raise ValueError(
                    "LLM_WEB_SEARCH_BLOCKED_DOMAINS takes bare hostnames such as "
                    f"example.com, comma separated, got {entry!r}"
                )
            if domain not in cleaned:
                cleaned.append(domain)
        if len(cleaned) > MAX_BLOCKED_DOMAINS:
            raise ValueError(
                f"LLM_WEB_SEARCH_BLOCKED_DOMAINS takes at most {MAX_BLOCKED_DOMAINS} domains, "
                f"got {len(cleaned)}"
            )
        return cleaned

    @field_validator(
        "llm_web_search_city",
        "llm_web_search_region",
        "llm_web_search_country",
        "llm_web_search_timezone",
    )
    @classmethod
    def _strip_location(cls, value: str) -> str:
        return value.strip()

    @field_validator("reminder_timezone")
    @classmethod
    def _reminder_zone(cls, value: str) -> str:
        """A real IANA zone, by its canonical spelling; empty means UTC."""
        from gptbot.chat.clock import resolve

        name = value.strip() or "UTC"
        resolved = resolve(name)
        if resolved is None:
            raise ValueError(
                f"REMINDER_TIMEZONE must be an IANA zone such as Europe/London, got {value!r}"
            )
        return resolved

    @field_validator("llm_web_search_country")
    @classmethod
    def _country_code(cls, value: str) -> str:
        """Two letters or nothing, checked at startup.

        The API refuses an unsupported code with a 400, and a 400 on a turn
        carrying tools drops the tools for that turn, so a typo here would
        quietly take search off every Claude turn rather than fail once.
        """
        if value and not (len(value) == 2 and value.isascii() and value.isalpha()):
            raise ValueError(
                f"LLM_WEB_SEARCH_COUNTRY must be a two-letter ISO 3166-1 code, got {value!r}"
            )
        return value.upper()

    @model_validator(mode="after")
    def _claude_needs_a_key(self) -> Settings:
        """A Claude entry without a key is a startup failure, not a turn failure.

        Otherwise every turn would try the head, fail on authentication and
        fall through, and the bot would look healthy while never using Claude.
        """
        wanted = [model for model in self.model_chain if is_claude(model)]
        if is_claude(self.chime_check_model):
            wanted.append(self.chime_check_model)
        if self.llm_drawing_model:
            if not is_claude(self.llm_drawing_model):
                raise ValueError(
                    f"LLM_DRAWING_MODEL must be a Claude entry such as "
                    f"anthropic:claude-opus-5-5, got {self.llm_drawing_model!r}"
                )
            wanted.append(self.llm_drawing_model)
        if self.archive_reader_model:
            if not is_claude(self.archive_reader_model):
                raise ValueError(
                    f"ARCHIVE_READER_MODEL must be a Claude entry such as "
                    f"anthropic:claude-haiku-5-5, got {self.archive_reader_model!r}"
                )
            wanted.append(self.archive_reader_model)
        has_key = self.anthropic_api_key is not None and bool(
            self.anthropic_api_key.get_secret_value().strip()
        )
        if wanted and not has_key:
            raise ValueError(
                f"ANTHROPIC_API_KEY is not set, but {', '.join(wanted)} "
                "would be called through the Claude API"
            )
        return self

    @property
    def uses_claude(self) -> bool:
        """Whether anything is configured to call the Claude API."""
        return any(
            is_claude(model)
            for model in (
                *self.model_chain,
                self.chime_check_model,
                self.llm_drawing_model,
                self.archive_reader_model,
            )
        )

    @property
    def search_location(self) -> dict[str, str]:
        """The search location parts that are set, by the names the tool takes.

        Empty when none is, and then no location is sent at all.
        """
        parts = {
            "city": self.llm_web_search_city,
            "region": self.llm_web_search_region,
            "country": self.llm_web_search_country,
            "timezone": self.llm_web_search_timezone,
        }
        return {name: value for name, value in parts.items() if value}

    @property
    def model_chain(self) -> list[str]:
        """The primary followed by every fallback, in priority order.

        Deduplicated while preserving order: a fallback that repeats the
        primary would waste a slot in an array capped at three.
        """
        seen: dict[str, None] = {}
        for model in [self.llm_primary_model, *self.llm_fallback_models]:
            seen.setdefault(model, None)
        return list(seen)

    @property
    def model_batches(self) -> list[list[str]]:
        """The chain split into request-sized batches. See llm/limits.py."""
        return batch_models(self.model_chain)

    @property
    def vision_chain(self) -> list[str]:
        """The model chain filtered to models that accept images, order kept.

        Empty means no configured model can see images, and the bot says so
        rather than sending a request that is certain to fail. A Claude entry
        is always kept: every current Claude model reads images (Phase 0's
        anthropic_vision), so it need not be listed.
        """
        allowed = set(self.llm_vision_models)
        return [model for model in self.model_chain if model in allowed or is_claude(model)]

    @property
    def has_allowlist(self) -> bool:
        return bool(self.allowed_user_ids or self.allowed_chat_ids)

    def is_owner(self, user_id: int | None) -> bool:
        """Whether this user operates the bot.

        Fails closed: with OWNER_USER_ID unset nobody is the owner, so a
        feature gated on it is off rather than open to everyone. The owner is
        not implicitly allowlisted either; the two settings answer different
        questions and both are checked.
        """
        return self.owner_user_id is not None and user_id == self.owner_user_id
