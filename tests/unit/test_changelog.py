"""The changelog (Phase 36): the packaged file, the version it carries, and /changelog."""

from __future__ import annotations

import importlib.metadata
import re
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from gptbot.chat import changelog
from gptbot.chat.changelog import Release, command_text, model_text, parse
from gptbot.chat.defuse import defuse
from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.core.markdown import to_html
from gptbot.handlers import commands

ROOT = Path(__file__).resolve().parents[2]

SAMPLE = """# Changelog

Preamble that is not a release.

## 2026.12.1.1

- Second release that day.

## 2026.12.1

- Polls can be anonymous.
- Something else.

## Before 2026.12.1

- Where things stood.
- Polls existed already.
"""


class TestTheFile:
    def test_it_ships_inside_the_package(self) -> None:
        """Read through importlib.resources: the runtime image has no repository."""
        assert (ROOT / "src" / "gptbot" / "CHANGELOG.md").read_text() == changelog.TEXT

    def test_the_newest_release_is_numbered(self) -> None:
        assert changelog.RELEASES[0].version == changelog.VERSION

    def test_the_package_version_is_the_changelogs(self) -> None:
        """pyproject reads it at build time, so the two cannot drift; this checks the wiring."""
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert "version" in project["dynamic"]
        assert importlib.metadata.version("gptbot") == changelog.VERSION

    def test_versions_are_written_as_the_build_reads_them(self) -> None:
        """No leading zeros: the build would drop them and the two would differ."""
        for release in changelog.RELEASES:
            if release.version is not None:
                parts = release.version.split(".")
                assert all(part == str(int(part)) for part in parts), release.version

    def test_newest_first(self) -> None:
        versions = [
            tuple(int(part) for part in release.version.split("."))
            for release in changelog.RELEASES
            if release.version is not None
        ]
        assert versions == sorted(versions, reverse=True)
        assert len(set(versions)) == len(versions)

    def test_no_em_dashes_and_no_look_alike_notes(self) -> None:
        """It reaches the chat and the model: no em dash, and nothing a bot note could be."""
        assert "—" not in changelog.TEXT
        assert defuse(changelog.TEXT) == changelog.TEXT

    def test_every_release_has_lines(self) -> None:
        for release in changelog.RELEASES:
            assert any(line.startswith("- ") for line in release.body.splitlines()), release.title


class TestParsing:
    def test_sections_in_order_and_the_preamble_left_out(self) -> None:
        releases = parse(SAMPLE)

        assert [r.title for r in releases] == ["2026.12.1.1", "2026.12.1", "Before 2026.12.1"]
        assert releases[1].body == "- Polls can be anonymous.\n- Something else."

    def test_a_heading_that_is_not_a_version(self) -> None:
        releases = parse(SAMPLE)

        assert releases[2].version is None
        assert changelog.current_version(releases) == "2026.12.1.1"

    def test_no_numbered_release_reads_unknown(self) -> None:
        assert changelog.current_version(parse("## Before\n- x")) == "unknown"


class TestTheCommand:
    def test_the_latest_two_by_default(self) -> None:
        text = command_text("", parse(SAMPLE))

        assert text.startswith("**GPTBot 2026.12.1.1**")
        assert "Second release that day." in text
        assert "Polls can be anonymous." in text
        assert "Where things stood." not in text
        assert text.endswith("/changelog all shows every release.")

    def test_all(self) -> None:
        text = command_text("ALL", parse(SAMPLE))

        assert "Where things stood." in text
        assert "/changelog all shows" not in text

    def test_one_by_version(self) -> None:
        text = command_text("2026.12.1", parse(SAMPLE))

        assert "Polls can be anonymous." in text
        assert "Second release that day." not in text

    def test_an_unknown_one_says_so_and_shows_the_latest(self) -> None:
        text = command_text("1.0", parse(SAMPLE))

        assert "There is no release `1.0`. The latest:" in text
        assert "Second release that day." in text

    def test_an_unknown_one_is_shown_as_typed_never_as_markup(self) -> None:
        html = to_html(command_text("[click](https://example.com) **x** `y", parse(SAMPLE)))

        assert "<a " not in html
        assert "<b>x</b>" not in html

    def test_a_long_argument_is_clipped(self) -> None:
        text = command_text("x" * 500, parse(SAMPLE))

        assert "x" * (changelog.MAX_ARGUMENT_CHARS + 1) not in text

    def test_nothing_listed(self) -> None:
        assert "No changes are listed yet." in command_text("", ())

    async def test_all_is_sent_in_messages_that_fit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        message = MagicMock()
        message.chat_id = 7
        message.reply_text = AsyncMock()
        update = MagicMock(effective_message=message)
        context = MagicMock(args=["all"])
        many = tuple(
            Release(title=f"2026.1.{day}", body="\n".join(f"- line {n} " * 8 for n in range(20)))
            for day in range(28, 0, -1)
        )
        monkeypatch.setattr(changelog, "RELEASES", many)

        await commands.changelog(update, context)

        sent = [call.args[0] for call in message.reply_text.await_args_list]
        assert len(sent) > 1
        assert all(len(html) <= TELEGRAM_MAX_MESSAGE for html in sent)
        assert all(
            call.kwargs["parse_mode"] == "HTML" for call in message.reply_text.await_args_list
        )

    def test_help_names_the_version_and_the_command(self) -> None:
        said = " ".join(commands.help_text({}).split())

        assert f"<b>GPTBot</b> {changelog.VERSION}" in said
        assert "/changelog" in said

    def test_help_goes_out_in_messages_that_fit_with_everything_on(self) -> None:
        """/help goes out through plain reply, with no fallback for a message too long,
        so it is split at paragraph breaks (Phase 41), never trimmed."""
        from gptbot.handlers import chat as chat_handler
        from gptbot.llm.image import ImageGeneration

        everything = {
            chat_handler.IMAGES_KEY: ImageGeneration.__new__(ImageGeneration),
            chat_handler.IMAGE_CAP_KEY: 20,
            commands.NOTES_ON_KEY: True,
        }
        # Whoever asks: how many messages it takes is no rule, only that each fits
        # and nothing is lost, so a new line in /help never has to be paid for
        # by trimming another.
        for owner in (False, True):
            text = commands.help_text(everything, owner=owner)
            assert "Ask for a picture" in text
            assert "topics only" in text
            parts = commands.help_parts(text)
            assert all(len(part) <= TELEGRAM_MAX_MESSAGE for part in parts)
            assert "\n\n".join(parts) == text
            assert all(part.count("<b>") == part.count("</b>") for part in parts)

    def test_a_help_too_long_for_one_message_is_split_not_trimmed(self) -> None:
        text = "\n\n".join(f"<b>{n}</b> " + "word " * 150 for n in range(12))
        assert len(text) > TELEGRAM_MAX_MESSAGE

        parts = commands.help_parts(text)

        assert len(parts) > 1
        assert all(len(part) <= TELEGRAM_MAX_MESSAGE for part in parts)
        assert "\n\n".join(parts) == text

    def test_the_real_changelog_renders(self) -> None:
        assert to_html(command_text("all"))


class TestForTheModel:
    def test_the_newest_release_always_comes_whole(self) -> None:
        huge = Release(title="2026.12.2", body="- " + "x" * (changelog.MODEL_CHARS * 2))

        text = model_text("", (huge, *parse(SAMPLE)))

        assert huge.body in text
        assert "Older releases are not shown." in text

    def test_everything_while_it_fits(self) -> None:
        text = model_text("", parse(SAMPLE))

        assert "Where things stood." in text
        assert "not shown" not in text

    def test_older_lines_matching_the_topic_follow(self) -> None:
        filler = Release(title="2026.12.2", body="- " + "y" * (changelog.MODEL_CHARS - 20))

        text = model_text("since when are there polls?", (filler, *parse(SAMPLE)))

        assert "- Polls can be anonymous." in text
        assert "- Polls existed already." in text
        assert "Something else." not in text
        assert "(matching lines only)" in text
        assert "Other lines of older releases are not shown." in text

    def test_the_real_one_is_bounded(self) -> None:
        assert (
            len(model_text("everything"))
            <= changelog.MODEL_CHARS + changelog.MODEL_MATCHED_CHARS + 200
        )


class TestHelpForTheOwner:
    def test_owner_lines_only_for_the_owner(self) -> None:
        everyone = commands.help_text({})
        owner = commands.help_text({}, owner=True)
        assert "/report " not in everyone and "/announce " not in everyone
        assert "/report " in owner and "/announce " in owner
        assert "/optout " in everyone

    def test_the_owner_lines_are_the_owner_menu(self) -> None:
        """Two hand-written lists of the owner's commands: a command added to the
        menu alone would have no line in /help, and a line added alone would
        describe a command the menu hides."""
        from gptbot import bot

        lines = commands.OWNER_ONLY_HELP.splitlines()
        named = [line.split()[0] for line in lines]

        assert named == [f"/{command.command}" for command in bot.OWNER_COMMANDS]
        assert all("owner only" in line for line in lines)

    def test_everyone_else_loses_those_lines_and_nothing_more(self) -> None:
        """The owner's lines fill a slot in the command list. Nothing is matched
        against the finished text, so a line of prose that happens to open with
        one of the commands stays for everyone."""
        everyone = commands.help_text({})
        owner = commands.help_text({}, owner=True)

        assert owner.replace(commands.OWNER_ONLY_HELP, "") == everyone
        assert "{owner}" not in everyone

    @pytest.mark.parametrize("owner", [False, True])
    def test_help_names_every_command_in_the_menu_shown(self, owner: bool) -> None:
        from gptbot import bot

        shown = bot.COMMANDS + bot.ADMIN_COMMANDS + (bot.OWNER_COMMANDS if owner else [])
        text = commands.help_text({}, owner=owner)

        # /birthdays shares /birthday's line, so a command is looked for
        # anywhere, as a whole word.
        missing = [
            command.command
            for command in shown
            if not re.search(rf"(?<!\w)/{command.command}(?!\w)", text)
        ]
        assert missing == []

    @pytest.mark.parametrize(
        ("chat_type", "sender", "shown"),
        [("private", 555, True), ("supergroup", 555, False), ("private", 7, False)],
    )
    async def test_the_owner_sees_them_in_a_direct_chat_only(
        self, monkeypatch: pytest.MonkeyPatch, chat_type: str, sender: int, shown: bool
    ) -> None:
        from gptbot.handlers import chat as chat_handler

        message = MagicMock()
        message.chat.type = chat_type
        update = MagicMock(effective_message=message)
        update.effective_user.id = sender
        context = MagicMock()
        context.application.bot_data = {chat_handler.OWNER_KEY: 555}
        sent = AsyncMock()
        monkeypatch.setattr(commands, "reply", sent)

        await commands.start(update, context)

        said = "".join(call.args[1] for call in sent.await_args_list)
        assert ("/announce " in said) is shown
