"""The job that keeps Claude's cache alive for chats in use (Phase 44, PROJECT_PLAN.md 5.30).

Polled each minute. What to send is llm/warming.py's and ClaudeClient's; this
skips it while the credit is spent and records what it cost. Nothing is sent to
a chat, and what is kept is in memory, so a deploy costs each chat one cold
cache, as it did before.
"""

from __future__ import annotations

from sqlalchemy.exc import SQLAlchemyError

from gptbot.db import usage
from gptbot.db.models import CACHE_WARM
from gptbot.db.session import Database
from gptbot.handlers.chat import CHAIN_KEY, CLAUDE_KEY, DB_KEY
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import PROVIDER, ClaudeClient
from gptbot.log import get_logger

log = get_logger(__name__)

INTERVAL_SECONDS = 60


async def keep_warm(context: object) -> None:
    """Ping the caches about to expire, and record each ping's cost. Run by the job queue."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    claude = bot_data.get(CLAUDE_KEY)
    chain = bot_data.get(CHAIN_KEY)
    database = bot_data.get(DB_KEY)
    if not isinstance(claude, ClaudeClient) or not isinstance(database, Database):
        return
    if isinstance(chain, ModelChain) and chain.credit.stands():
        return
    pings = await claude.keep_warm()
    if not pings:
        return
    try:
        async with database.session() as db:
            for ping in pings:
                await usage.record(
                    db,
                    chat_id=ping.chat_id,
                    model=ping.model,
                    prompt_tokens=ping.prompt_tokens,
                    completion_tokens=0,
                    streamed=False,
                    cost=ping.cost,
                    cached_tokens=ping.cached_tokens,
                    cache_write_tokens=ping.cache_write_tokens,
                    provider=PROVIDER,
                    kind=CACHE_WARM,
                )
    except SQLAlchemyError as exc:
        log.warning("cache_warm_unrecorded", pings=len(pings), error=str(exc)[:200])
