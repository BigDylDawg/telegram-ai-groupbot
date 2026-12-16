"""What the model is told about who is talking."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import ChatMember, User
from telegram.error import BadRequest

from gptbot.core.identity import ADMIN_ROLES, ROLE_NAMES, RoleCache, as_brief, brief, describe


def member(status: str) -> MagicMock:
    result = MagicMock()
    result.status = status
    return result


def bot_returning(status: str) -> MagicMock:
    bot = MagicMock()
    bot.get_chat_member = AsyncMock(return_value=member(status))
    return bot


class TestDescribe:
    def test_name_handle_and_id(self) -> None:
        user = User(id=7, first_name="Alex", last_name="P", username="alexp", is_bot=False)
        assert describe(user) == "Alex P (@alexp, id 7)"

    def test_no_username_still_carries_the_id(self) -> None:
        assert describe(User(id=7, first_name="Alex", is_bot=False)) == "Alex (id 7)"

    def test_the_handle_is_not_repeated_when_it_is_the_name(self) -> None:
        user = User(id=7, first_name="", username="alexp", is_bot=False)
        assert describe(user) == "alexp (id 7)"

    def test_language_and_premium_are_carried(self) -> None:
        user = User(id=7, first_name="Alex", is_bot=False, language_code="en", is_premium=True)
        assert describe(user) == "Alex (id 7, lang en, premium)"

    def test_the_role_goes_last(self) -> None:
        user = User(id=7, first_name="Alex", username="alexp", is_bot=False)
        assert describe(user, "admin") == "Alex (@alexp, id 7, admin)"

    def test_no_user_means_no_label(self) -> None:
        """A channel post has no from_user, and inventing one would be a lie."""
        assert describe(None) is None


class TestAsBrief:
    """A stored turn's label, read back as context, with no role to carry."""

    @pytest.mark.parametrize(
        "user",
        [
            User(id=7, first_name="Alex", last_name="P", username="alexp", is_bot=False),
            User(id=7, first_name="Alex", is_bot=False, language_code="en", is_premium=True),
            User(id=7, first_name="", username="alexp", is_bot=False, language_code="en"),
            User(id=7, first_name="Sam (work)", username="sam", is_bot=False),
        ],
    )
    @pytest.mark.parametrize("role", [None, "admin", "chat owner", "member"])
    def test_it_matches_what_a_kept_message_carries(self, user: User, role: str | None) -> None:
        label = describe(user, role)
        assert label is not None

        assert as_brief(label) == brief(user)

    def test_anything_else_is_left_alone(self) -> None:
        assert as_brief("Someone") == "Someone"


class TestRoleCache:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (ChatMember.OWNER, "chat owner"),
            (ChatMember.ADMINISTRATOR, "admin"),
            (ChatMember.MEMBER, "member"),
            (ChatMember.RESTRICTED, "restricted"),
        ],
    )
    async def test_statuses_are_read_in_plain_words(self, status: str, expected: str) -> None:
        cache = RoleCache()
        assert await cache.role_for(bot_returning(status), -100, 7) == expected

    async def test_a_second_message_does_not_ask_again(self) -> None:
        """Admin rights change rarely. A lookup per message would be a call per turn."""
        bot = bot_returning(ChatMember.ADMINISTRATOR)
        cache = RoleCache()

        await cache.role_for(bot, -100, 7)
        await cache.role_for(bot, -100, 7)

        bot.get_chat_member.assert_awaited_once()

    async def test_different_chats_are_cached_apart(self) -> None:
        """Someone can be an admin in one group and an ordinary member in another."""
        bot = MagicMock()
        bot.get_chat_member = AsyncMock(
            side_effect=[member(ChatMember.ADMINISTRATOR), member(ChatMember.MEMBER)]
        )
        cache = RoleCache()

        assert await cache.role_for(bot, -100, 7) == "admin"
        assert await cache.role_for(bot, -200, 7) == "member"

    async def test_a_failed_lookup_is_not_fatal(self) -> None:
        """Not knowing whether someone is an admin must not fail their message."""
        bot = MagicMock()
        bot.get_chat_member = AsyncMock(side_effect=BadRequest("not enough rights"))
        cache = RoleCache()

        assert await cache.role_for(bot, -100, 7) is None

    async def test_a_failure_is_not_retried_on_every_message(self) -> None:
        bot = MagicMock()
        bot.get_chat_member = AsyncMock(side_effect=BadRequest("not enough rights"))
        cache = RoleCache()

        await cache.role_for(bot, -100, 7)
        await cache.role_for(bot, -100, 7)

        bot.get_chat_member.assert_awaited_once()

    async def test_an_expired_entry_is_looked_up_again(self) -> None:
        bot = bot_returning(ChatMember.MEMBER)
        cache = RoleCache(ttl=-1.0)

        await cache.role_for(bot, -100, 7)
        await cache.role_for(bot, -100, 7)

        assert bot.get_chat_member.await_count == 2

    async def test_pruning_drops_only_the_expired(self) -> None:
        fresh = RoleCache()
        await fresh.role_for(bot_returning(ChatMember.MEMBER), -100, 7)
        assert fresh.prune() == 0
        assert fresh.tracked == 1

        stale = RoleCache(ttl=-1.0)
        await stale.role_for(bot_returning(ChatMember.MEMBER), -100, 7)
        assert stale.prune() == 1
        assert stale.tracked == 0


class TestWhoSpeaksForTheOperator:
    """Owner and admin only. Everyone else in the group is asking, not deciding.

    Until 2026-09-22 this set was every role name, so any member of an
    allowlisted group could spend the operator's money on a paid pin.
    """

    def test_owner_and_admin_do(self) -> None:
        assert frozenset({"chat owner", "admin"}) == ADMIN_ROLES

    @pytest.mark.parametrize("status", [ChatMember.MEMBER, ChatMember.RESTRICTED])
    def test_a_member_or_restricted_user_does_not(self, status: str) -> None:
        """Checked on the label role_for returns, which is what the gate compares."""
        assert ROLE_NAMES[status] not in ADMIN_ROLES
