"""Shared fixtures.

No test in this suite makes a network call. scripts/probe.py is the only place
allowed to talk to the live API, and it is not collected by pytest.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from gptbot.config import Settings
from gptbot.db.session import Database

# Every variable Settings reads. Cleared before each test so the suite behaves
# identically whether it runs locally or in the dev container, which is started
# with --env-file .env and therefore has all of these set. A divergence here
# once hid a real startup bug, so the isolation is deliberate.
SETTINGS_ENV_VARS = (
    "TELEGRAM_BOT_TOKEN",
    "ALLOWED_USER_IDS",
    "ALLOWED_CHAT_IDS",
    "OWNER_USER_ID",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_CLAUDE_EFFORT",
    "LLM_CLAUDE_CACHE_TTL",
    "LLM_CLAUDE_MONTHLY_CREDIT_USD",
    "LLM_CLAUDE_CREDIT_RESET_DAY",
    "LLM_WEB_FETCH",
    "LLM_CODE_EXECUTION",
    "CHIME_CHECK_MODEL",
    "CHIME_CHECK_EFFORT",
    "LLM_PRIMARY_MODEL",
    "LLM_FALLBACK_MODELS",
    "LLM_VISION_MODELS",
    "LLM_REASONING_EFFORT",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT_SECONDS",
    "LLM_HISTORY_TOKEN_BUDGET",
    "LLM_MAX_INPUT_PRICE",
    "LLM_MAX_OUTPUT_PRICE",
    "LLM_MONTHLY_BUDGET_USD",
    "LLM_WEB_SEARCH",
    "LLM_WEB_SEARCH_ENGINE",
    "LLM_WEB_SEARCH_RESULTS",
    "LLM_WEB_SEARCH_CITY",
    "LLM_WEB_SEARCH_REGION",
    "LLM_WEB_SEARCH_COUNTRY",
    "LLM_WEB_SEARCH_TIMEZONE",
    "LLM_IMAGE_MODEL",
    "LLM_IMAGE_DAILY_CAP",
    "STREAM_REPLIES",
    "CHIME_MIN_MESSAGES",
    "CHIME_QUIET_SECONDS",
    "CHIME_COOLDOWN_MINUTES",
    "CHIME_DAILY_CAP",
    "CHIME_DAILY_CHECKS",
    "DATABASE_URL",
    "LOG_LEVEL",
    "LOG_JSON",
)
# And every field Settings declares, so a new setting is cleared without
# anyone remembering to list it: LLM_PREFER_FLEX, missing here, failed two
# tests in the dev container the evening it was first set in .env.
SETTINGS_ENV_VARS = tuple(
    sorted({*SETTINGS_ENV_VARS, *(name.upper() for name in Settings.model_fields)})
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # Matches the runtime image, which opts in to python-telegram-bot's
    # timedelta time periods ahead of the version that makes them mandatory.
    monkeypatch.setenv("PTB_TIMEDELTA", "1")
    yield


@pytest.fixture
def settings() -> Settings:
    """Valid settings with an allowlist, built without touching the real .env."""
    return Settings(
        telegram_bot_token="test-token",  # type: ignore[arg-type]
        openrouter_api_key="test-key",  # type: ignore[arg-type]
        allowed_user_ids={111},
        allowed_chat_ids={-100},
        llm_fallback_models=["a/one", "b/two", "c/three", "d/four"],
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
async def database() -> AsyncIterator[Database]:
    """An in-memory database with the schema created.

    StaticPool keeps every connection pointed at the same in-memory database.
    Without it each connection gets its own blank one and nothing persists
    between statements.
    """
    db = Database.__new__(Database)
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    db._engine = engine  # noqa: SLF001
    db._sessionmaker = async_sessionmaker(engine, expire_on_commit=False)  # noqa: SLF001
    await db.create_all()
    yield db
    await db.aclose()
