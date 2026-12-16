"""Per-chat choices about how a chat is served.

Sibling of history.py and usage.py. Everything here is keyed per chat, like
history, /reset and /stats: a group has one shared conversation, so a per-user
pin would have two people pulling the same conversation in opposite directions.
"""

from __future__ import annotations

from collections.abc import Collection

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ChatPreference, utcnow
from gptbot.log import get_logger

log = get_logger(__name__)


async def _row(session: AsyncSession, chat_id: int) -> ChatPreference | None:
    """The chat's row, read once per session.

    Every getter here goes through session.get, which answers from the
    session's identity map after the first read: a turn asks for the pin, the
    pin again inside effective_pin, the search switch, the voice and the
    monitor switch, and until 2026-11-24 each was a query of its own. Every
    writer here changes the row through the ORM, so the map never goes stale.

    The identity map holds rows weakly, and the getters return a value rather
    than the row, so without the reference kept in `session.info` the row is
    collected between calls and each get queries again (measured: five
    queries for five getters). A missing row is not remembered: a setter may
    add one later in the same session.
    """
    row = await session.get(ChatPreference, chat_id)
    if row is not None:
        kept: dict[int, ChatPreference] = session.info.setdefault("chat_preference_rows", {})
        kept[chat_id] = row
    return row


async def get_pinned_model(session: AsyncSession, chat_id: int) -> str | None:
    """The model this chat has pinned, or None for auto.

    Says nothing about whether that model is still in the chain. Validating a
    stored pin belongs to the caller, which knows the live chain; see
    `handlers/chat.py`.
    """
    row = await _row(session, chat_id)
    return row.model if row is not None else None


async def pinned_models(session: AsyncSession) -> set[str]:
    """Every model some chat has pinned, for the job that reads their flex tiers."""
    result = await session.execute(
        select(ChatPreference.model).where(ChatPreference.model.is_not(None)).distinct()
    )
    return {model for model in result.scalars() if model}


async def pin_model(session: AsyncSession, chat_id: int, model: str) -> None:
    """Pin `model` to the head of the chain for this chat.

    No validation here: this layer stores what it is given. The caller checks
    the model against the configured chain, because that check has to refuse
    with a message a person reads, not an exception.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        session.add(ChatPreference(chat_id=chat_id, model=model))
        return
    existing.model = model
    # onupdate does not fire when the new value equals the old one, and
    # re-pinning the same model is still a deliberate act worth timestamping.
    existing.updated_at = utcnow()


async def clear_pin(session: AsyncSession, chat_id: int) -> bool:
    """Back to auto. True if there was a pin to clear.

    Deletes the row when the pin was the only thing on it. A chat that has gone
    back to auto is indistinguishable from one that never chose, and keeping an
    empty row implies a preference that is not there. When the chat has chosen
    anything else, search off, a voice, monitoring or chiming, only the pin goes: deleting
    the row would undo those as a side effect of choosing a model.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None or existing.model is None:
        return False
    existing.model = None
    await _drop_if_empty(session, existing)
    return True


async def search_enabled(session: AsyncSession, chat_id: int) -> bool:
    """Whether this chat lets the model search the web. True unless it said no.

    Only this chat's side of the question. LLM_WEB_SEARCH, the budget and
    whether the models can call tools all still decide; see `handlers/chat.py`.
    """
    row = await _row(session, chat_id)
    return row is None or row.web_search is not False


async def set_search(session: AsyncSession, chat_id: int, enabled: bool) -> None:
    """Turn web search on or off for this chat.

    Stores the state it is given rather than flipping the current one, so a
    stale button or two people answering at once cannot undo each other.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if not enabled:
            session.add(ChatPreference(chat_id=chat_id, web_search=False))
        return
    existing.web_search = enabled
    await _drop_if_empty(session, existing)


async def get_persona(session: AsyncSession, chat_id: int) -> str | None:
    """This chat's /persona key, or None for the default voice. Unvalidated."""
    row = await _row(session, chat_id)
    return row.persona if row is not None else None


async def set_persona(session: AsyncSession, chat_id: int, persona: str | None) -> None:
    """Choose this chat's voice by key, or None for the default.

    Stores what it is given. Whether the key names a real preset is the
    caller's check, which knows the presets and can say so to a person.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if persona is not None:
            session.add(ChatPreference(chat_id=chat_id, persona=persona))
        return
    existing.persona = persona
    await _drop_if_empty(session, existing)


async def effective_persona(
    session: AsyncSession, chat_id: int, known: Collection[str], *, custom_key: str | None = None
) -> str | None:
    """The chat's voice if the preset still exists, else None, clearing a stale one.

    Validated on read for the same reason as a pin: a preset can be renamed or
    removed long after a chat chose it, and a /persona keyboard from before
    that is still sitting in the chat. `custom_key` is the key meaning the
    chat's own written voice, which is stale without the text to go with it.
    """
    row = await session.get(ChatPreference, chat_id)
    persona = row.persona if row is not None else None
    if persona is None:
        return None
    if persona in known and (persona != custom_key or (row is not None and row.persona_text)):
        return persona
    await set_persona(session, chat_id, None)
    log.info("persona_stale", chat_id=chat_id, persona=persona, detail="no longer defined")
    return None


async def custom_voice(session: AsyncSession, chat_id: int) -> str | None:
    """The voice someone in this chat wrote, whether or not it is the one in force."""
    row = await _row(session, chat_id)
    return row.persona_text if row is not None else None


async def set_custom_voice(session: AsyncSession, chat_id: int, key: str, text: str) -> None:
    """Store a written voice and put it in force, `key` being the one that means it."""
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        session.add(ChatPreference(chat_id=chat_id, persona=key, persona_text=text))
        return
    existing.persona = key
    existing.persona_text = text
    existing.updated_at = utcnow()


async def watching(session: AsyncSession, chat_id: int) -> bool:
    """Whether this chat has /monitor on. False unless it said so."""
    row = await _row(session, chat_id)
    return bool(row is not None and row.watch)


async def set_watch(session: AsyncSession, chat_id: int, enabled: bool) -> None:
    """Turn /monitor on or off for this chat. Stores the state it is given.

    Only the switch. Deleting what was kept when it goes off is the caller's
    job, in the same session, so the two cannot come apart.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if enabled:
            session.add(ChatPreference(chat_id=chat_id, watch=True))
        return
    existing.watch = enabled
    await _drop_if_empty(session, existing)


async def chiming(session: AsyncSession, chat_id: int) -> bool:
    """Whether this chat has /chime on. False unless it said so."""
    row = await _row(session, chat_id)
    return bool(row is not None and row.chime)


async def chiming_chats(session: AsyncSession) -> list[int]:
    """Every chat with /chime on and monitoring on, which it needs to have anything to read."""
    result = await session.execute(
        select(ChatPreference.chat_id).where(
            ChatPreference.chime.is_(True), ChatPreference.watch.is_(True)
        )
    )
    return list(result.scalars().all())


async def set_chime(session: AsyncSession, chat_id: int, enabled: bool) -> None:
    """Turn chiming in on or off for this chat. Stores the state it is given."""
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if enabled:
            session.add(ChatPreference(chat_id=chat_id, chime=True))
        return
    existing.chime = enabled
    await _drop_if_empty(session, existing)


async def get_timezone(session: AsyncSession, chat_id: int) -> str | None:
    """This chat's /timezone, or None for the deployment default. Unvalidated."""
    row = await _row(session, chat_id)
    return row.timezone if row is not None else None


async def set_timezone(session: AsyncSession, chat_id: int, zone: str | None) -> None:
    """Set this chat's reminder timezone by IANA name, or None for the default.

    Whether the name is a real zone is the caller's check, as with a persona.
    """
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if zone is not None:
            session.add(ChatPreference(chat_id=chat_id, timezone=zone))
        return
    existing.timezone = zone
    await _drop_if_empty(session, existing)


async def set_claude_effort(session: AsyncSession, chat_id: int, effort: str | None) -> None:
    """Set how hard Claude thinks in this chat, or None for the deployment's setting."""
    existing = await session.get(ChatPreference, chat_id)
    if existing is None:
        if effort is not None:
            session.add(ChatPreference(chat_id=chat_id, claude_effort=effort))
        return
    existing.claude_effort = effort
    await _drop_if_empty(session, existing)


async def effective_claude_effort(
    session: AsyncSession, chat_id: int, known: Collection[str]
) -> str | None:
    """This chat's /effort if it is still one of `known`, else None, clearing a stale one."""
    row = await _row(session, chat_id)
    effort = row.claude_effort if row is not None else None
    if effort is None or effort in known:
        return effort
    await set_claude_effort(session, chat_id, None)
    log.info("claude_effort_stale", chat_id=chat_id, effort=effort, detail="no longer offered")
    return None


async def _drop_if_empty(session: AsyncSession, row: ChatPreference) -> None:
    """Delete a row that now says only what having no row says, else touch it."""
    # `is not False` rather than truthiness: a row added earlier in this
    # session and not yet flushed still holds None for its default of on. For
    # the same reason watch is tested by truthiness, whose unflushed None is off.
    if (
        row.model is None
        and row.persona is None
        and row.persona_text is None
        and row.web_search is not False
        and not row.watch
        and not row.chime
        and row.timezone is None
        and row.claude_effort is None
    ):
        await session.delete(row)
        return
    # onupdate does not fire when nothing it tracks changed value.
    row.updated_at = utcnow()


async def effective_pin(
    session: AsyncSession, chat_id: int, allowed: Collection[str]
) -> str | None:
    """The chat's pin if it is still allowed, else None, clearing a stale one.

    Validated on read rather than only on write, because a model can leave
    `.env` or the catalogue long after someone pinned it, and a keyboard from
    before that change is still sitting in a chat and still tappable.

    `allowed` is the configured chain in Phase 7 terms, and the chain plus
    whatever the catalogue currently offers once /modellist exists. Three ways
    to go stale collapse into this one check: withdrawn, repriced above a
    ceiling, or newly gated on reasoning that cannot be turned down.

    The stale pin is cleared rather than left in place. Keeping it would make
    /model show a check mark against a model that is not being used, which is
    exactly the silent revert the table exists to prevent. Clearing it leaves
    the chat's search setting alone.
    """
    pinned = await get_pinned_model(session, chat_id)
    if pinned is None or pinned in allowed:
        return pinned

    await clear_pin(session, chat_id)
    log.info("model_pin_stale", chat_id=chat_id, model=pinned, detail="no longer offerable")
    return None
