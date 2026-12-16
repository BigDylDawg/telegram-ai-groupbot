from __future__ import annotations

import pytest
from pydantic import ValidationError

from gptbot.config import Settings
from gptbot.llm.limits import MAX_TOKENS_FLOOR, MODELS_ARRAY_CAP


def make(**overrides: object) -> Settings:
    """Settings with the required fields filled in.

    _env_file=None keeps the developer's real .env out of the tests. It does
    not stop real environment variables being read, which is what the
    NoDecode regression tests below rely on.
    """
    base: dict[str, object] = {
        "telegram_bot_token": "t",
        "openrouter_api_key": "k",
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_csv_ids_parse_from_environment_strings() -> None:
    s = make(allowed_user_ids="1, 2 ,3", allowed_chat_ids="-100")
    assert s.allowed_user_ids == {1, 2, 3}
    assert s.allowed_chat_ids == {-100}


def test_csv_model_list_parses_and_strips() -> None:
    s = make(llm_fallback_models="a/one , b/two,")
    assert s.llm_fallback_models == ["a/one", "b/two"]


def test_chain_puts_primary_first(settings: Settings) -> None:
    assert settings.model_chain[0] == settings.llm_primary_model


def test_chain_deduplicates_without_reordering() -> None:
    """A fallback repeating the primary would waste a slot in a 3-item array."""
    s = make(llm_primary_model="x/primary", llm_fallback_models="a/one,x/primary,b/two")
    assert s.model_chain == ["x/primary", "a/one", "b/two"]


def test_batches_never_exceed_the_api_cap(settings: Settings) -> None:
    batches = settings.model_batches
    assert sum(len(b) for b in batches) == len(settings.model_chain)
    assert all(len(b) <= MODELS_ARRAY_CAP for b in batches)


def test_batches_preserve_priority_order(settings: Settings) -> None:
    flattened = [model for batch in settings.model_batches for model in batch]
    assert flattened == settings.model_chain


def test_max_tokens_below_the_floor_is_refused() -> None:
    """CLAUDE.md hard rule 4. Below the floor, reasoning starves the content."""
    with pytest.raises(ValidationError):
        make(llm_max_tokens=MAX_TOKENS_FLOOR - 1)


def test_max_tokens_at_the_floor_is_accepted() -> None:
    assert make(llm_max_tokens=MAX_TOKENS_FLOOR).llm_max_tokens == MAX_TOKENS_FLOOR


def test_missing_required_settings_raises() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_secrets_do_not_appear_in_repr() -> None:
    """A settings object gets logged by accident sooner or later."""
    s = make(telegram_bot_token="super-secret-token")
    assert "super-secret-token" not in repr(s)


class TestParsingFromRealEnvironmentVariables:
    """Regression tests for the NoDecode annotations in config.py.

    A set or list field is "complex" to pydantic-settings, which JSON-decodes
    the environment value before any validator runs. Without NoDecode,
    ALLOWED_USER_IDS=111,222 raises SettingsError and the bot never starts.
    These tests set real environment variables, because passing the values as
    keyword arguments bypasses the source that has the bug.
    """

    def test_csv_ids_parse_from_real_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ALLOWED_USER_IDS", "111,222")
        monkeypatch.setenv("ALLOWED_CHAT_IDS", "-100, -200")
        s = make()
        assert s.allowed_user_ids == {111, 222}
        assert s.allowed_chat_ids == {-100, -200}

    def test_blocked_domains_parse_from_real_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            "LLM_WEB_SEARCH_BLOCKED_DOMAINS", "Pinterest.com, spam.example.org,pinterest.com"
        )
        assert make().llm_web_search_blocked_domains == ["pinterest.com", "spam.example.org"]

    def test_blocked_domains_default_to_none(self) -> None:
        assert make().llm_web_search_blocked_domains == []

    @pytest.mark.parametrize(
        "entry", ["https://pinterest.com", "pinterest.com/pin", "localhost", "10.0.0.1", "a b.com"]
    )
    def test_a_blocked_domain_that_is_not_a_hostname_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch, entry: str
    ) -> None:
        """Claude would 400 it, quietly taking search off every Claude turn."""
        monkeypatch.setenv("LLM_WEB_SEARCH_BLOCKED_DOMAINS", entry)
        with pytest.raises(ValueError, match="LLM_WEB_SEARCH_BLOCKED_DOMAINS"):
            make()

    def test_more_than_64_blocked_domains_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        many = ",".join(f"site{n}.example" for n in range(65))
        monkeypatch.setenv("LLM_WEB_SEARCH_BLOCKED_DOMAINS", many)
        with pytest.raises(ValueError, match="at most 64"):
            make()

    def test_csv_models_parse_from_real_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "a/one,b/two")
        assert make().llm_fallback_models == ["a/one", "b/two"]

    def test_empty_env_values_are_empty_not_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """This is exactly how .env.example ships: present but blank."""
        monkeypatch.setenv("ALLOWED_USER_IDS", "")
        monkeypatch.setenv("ALLOWED_CHAT_IDS", "")
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
        s = make()
        assert s.allowed_user_ids == set()
        assert s.llm_fallback_models == []
        assert not s.has_allowlist

    def test_single_id_parses_from_real_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ALLOWED_USER_IDS", "111")
        assert make().allowed_user_ids == {111}

    def test_a_removed_features_settings_do_not_stop_it_starting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """/learn went on 2026-10-06; a .env written before then still sets these."""
        monkeypatch.setenv("LEARN_HOURS_UTC", "14,23")
        monkeypatch.setenv("LEARN_MIN_MESSAGES", "10")
        assert not hasattr(make(), "learn_hours_utc")


class TestOwner:
    """Who operates the bot, as distinct from who may talk to it.

    The allowlist is a flat set and confers no authority, and the only other
    rank the bot knows is the "chat owner"/"admin" getChatMember reports, which
    is per group and absent in a direct chat. Anything that spends money needs
    this instead of either.
    """

    def make(self, **overrides: object) -> Settings:
        base: dict[str, object] = {
            "telegram_bot_token": "t",
            "openrouter_api_key": "k",
            "_env_file": None,
        }
        base.update(overrides)
        return Settings(**base)  # type: ignore[arg-type]

    def test_unset_means_nobody_is_the_owner(self) -> None:
        """Fails closed: a feature gated on this is off, not open to everyone."""
        settings = self.make()
        assert settings.owner_user_id is None
        assert not settings.is_owner(111)

    def test_unset_does_not_make_an_absent_user_the_owner(self) -> None:
        assert not self.make().is_owner(None)

    def test_the_owner_is_recognised(self) -> None:
        assert self.make(owner_user_id=111).is_owner(111)

    def test_someone_else_is_not_the_owner(self) -> None:
        assert not self.make(owner_user_id=111).is_owner(222)

    def test_being_allowlisted_does_not_confer_ownership(self) -> None:
        """The two settings answer different questions and both are checked."""
        settings = self.make(allowed_user_ids={111, 222}, owner_user_id=111)
        assert not settings.is_owner(222)

    def test_it_parses_from_a_real_environment_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Passing it as a keyword bypasses the source that has the bugs."""
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv("OWNER_USER_ID", "456")

        settings = Settings(_env_file=None)  # type: ignore[call-arg]

        assert settings.is_owner(456)

    @pytest.mark.parametrize("blank", ["", "  "])
    def test_a_blank_environment_variable_means_unset(
        self, monkeypatch: pytest.MonkeyPatch, blank: str
    ) -> None:
        """.env.example ships OWNER_USER_ID= blank, and that has to start the bot.

        A real environment variable, because a keyword argument bypasses the
        source that hands the validator an empty string.
        """
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv("OWNER_USER_ID", blank)

        settings = Settings(_env_file=None)  # type: ignore[call-arg]

        assert settings.owner_user_id is None
        assert not settings.is_owner(0)


class TestClaude:
    """Phase 17: entries written anthropic:<model id> go to the Claude API."""

    HEAD = "anthropic:claude-opus-5-5"

    def test_nothing_set_runs_as_before(self) -> None:
        s = make()
        assert not s.uses_claude
        assert s.anthropic_api_key is None

    def test_a_claude_entry_without_a_key_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real environment variable, the way the container is started."""
        monkeypatch.setenv("LLM_PRIMARY_MODEL", self.HEAD)
        with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
            make()

    def test_a_blank_key_counts_as_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """How .env.example ships it: present but empty."""
        monkeypatch.setenv("LLM_PRIMARY_MODEL", self.HEAD)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
        with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
            make()

    def test_a_claude_check_model_needs_the_key_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CHIME_CHECK_MODEL", "anthropic:claude-haiku-5-5")
        with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
            make()

    def test_with_the_key_it_starts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_PRIMARY_MODEL", self.HEAD)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_CLAUDE_EFFORT", "high")
        s = make()
        assert s.uses_claude
        assert s.llm_claude_effort == "high"

    def test_openrouters_anthropic_slug_is_not_a_claude_entry(self) -> None:
        s = make(llm_primary_model="anthropic/claude-opus-5.5")
        assert not s.uses_claude

    def test_a_claude_entry_reads_images_without_being_listed(self) -> None:
        s = make(
            llm_primary_model=self.HEAD,
            anthropic_api_key="sk-test",
            llm_fallback_models=["google/gemini-3.8-flash", "z-ai/glm-5.2:free"],
            llm_vision_models=["google/gemini-3.8-flash"],
        )
        assert s.vision_chain == [self.HEAD, "google/gemini-3.8-flash"]

    def test_the_reset_day_fits_every_month(self) -> None:
        with pytest.raises(ValidationError):
            make(llm_claude_credit_reset_day=29)

    def test_claude_takes_efforts_openrouter_does_not(self) -> None:
        assert make(llm_claude_effort="max").llm_claude_effort == "max"
        with pytest.raises(ValidationError):
            make(llm_reasoning_effort="max")

    def test_the_key_stays_out_of_repr(self) -> None:
        s = make(anthropic_api_key="sk-secret-value")
        assert "sk-secret-value" not in repr(s)


class TestClaudeCacheLifetime:
    def test_an_hour_by_default(self) -> None:
        assert make().llm_claude_cache_ttl == "1h"

    def test_five_minutes_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_CLAUDE_CACHE_TTL", "5m")
        assert make().llm_claude_cache_ttl == "5m"

    def test_nothing_else(self) -> None:
        with pytest.raises(ValidationError):
            make(llm_claude_cache_ttl="2h")


class TestSearchLocation:
    """LLM_WEB_SEARCH_*: where Claude's search takes the asker to be. Invented places only."""

    def test_unset_sends_no_location(self) -> None:
        assert make().search_location == {}

    def test_parts_read_from_real_environment_variables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_WEB_SEARCH_CITY", " Springfield ")
        monkeypatch.setenv("LLM_WEB_SEARCH_COUNTRY", "zz")
        monkeypatch.setenv("LLM_WEB_SEARCH_TIMEZONE", "Etc/UTC")

        assert make().search_location == {
            "city": "Springfield",
            "country": "ZZ",
            "timezone": "Etc/UTC",
        }

    def test_blank_values_are_left_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """How .env.example ships them: present but empty."""
        for name in ("CITY", "REGION", "COUNTRY", "TIMEZONE"):
            monkeypatch.setenv(f"LLM_WEB_SEARCH_{name}", "")
        monkeypatch.setenv("LLM_WEB_SEARCH_REGION", "Northshire")

        assert make().search_location == {"region": "Northshire"}

    @pytest.mark.parametrize("country", ["Freedonia", "Z", "Z1", "ZZZ"])
    def test_a_country_that_is_not_two_letters_stops_startup(self, country: str) -> None:
        """The API 400s a bad code, and on a turn with tools that quietly drops
        search for the turn, every turn. Failing at startup is louder."""
        with pytest.raises(ValidationError, match="two-letter"):
            make(llm_web_search_country=country)


class TestOptionalBudgets:
    """LLM_CLAUDE_MAX_TOKENS and CHIME_HISTORY_TOKENS ship blank in .env.example."""

    @pytest.mark.parametrize("name", ["LLM_CLAUDE_MAX_TOKENS", "CHIME_HISTORY_TOKENS"])
    @pytest.mark.parametrize("blank", ["", "  "])
    def test_blank_means_unset(
        self, monkeypatch: pytest.MonkeyPatch, name: str, blank: str
    ) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv(name, blank)

        settings = Settings(_env_file=None)  # type: ignore[call-arg]

        assert getattr(settings, name.lower()) is None

    def test_set_they_parse(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv("LLM_CLAUDE_MAX_TOKENS", "6000")
        monkeypatch.setenv("CHIME_HISTORY_TOKENS", "4000")

        settings = Settings(_env_file=None)  # type: ignore[call-arg]

        assert settings.llm_claude_max_tokens == 6000
        assert settings.chime_history_tokens == 4000

    def test_claudes_cannot_go_below_the_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv("LLM_CLAUDE_MAX_TOKENS", "100")

        with pytest.raises(ValidationError):
            Settings(_env_file=None)  # type: ignore[call-arg]
