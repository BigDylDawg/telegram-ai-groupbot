"""The changelog: what changed in the bot, read from the CHANGELOG.md shipped in the package.

Phase 36, the owner's choice on 2026-11-30. One file is the source of the
version too: its newest numbered heading is what /help and /changelog show,
and what the package build reads (`[tool.hatch.version]` in pyproject.toml),
so a release cannot ship without an entry.

Read once at import through importlib.resources, never a path relative to the
repository: the runtime image holds the installed package and nothing else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources

# A version is the day it shipped, a second release that day adding ".1".
# Written without leading zeros, which the package build would drop anyway.
VERSION_PATTERN = re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}(?:\.\d+)?")
_HEADING = re.compile(r"^## +(?P<title>.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Release:
    """One `## ` section: its heading and the lines under it."""

    title: str
    body: str

    @property
    def version(self) -> str | None:
        """The heading as a version, or None for one that is not (such as "Before ...")."""
        return self.title if VERSION_PATTERN.fullmatch(self.title) else None

    def markdown(self) -> str:
        """The release as the command shows it: a bold heading, then its lines."""
        return f"**{self.title}**\n{self.body}"


def parse(text: str) -> tuple[Release, ...]:
    """Every `## ` section in order, newest first as written. The preamble is not one."""
    headings = list(_HEADING.finditer(text))
    releases = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[heading.end() : end].strip()
        releases.append(Release(title=heading.group("title"), body=body))
    return tuple(releases)


def _load() -> str:
    return resources.files("gptbot").joinpath("CHANGELOG.md").read_text(encoding="utf-8")


TEXT = _load()
RELEASES = parse(TEXT)


def current_version(releases: tuple[Release, ...] = RELEASES) -> str:
    """The newest numbered release, or "unknown" in a changelog with none."""
    return next((r.version for r in releases if r.version is not None), "unknown")


VERSION = current_version()

# The command's default: the newest release, and the one before it so a
# second release the same week does not hide the first.
LATEST_SHOWN = 2
# An argument naming no release is echoed back, clipped to this.
MAX_ARGUMENT_CHARS = 40


def find(version: str, releases: tuple[Release, ...] = RELEASES) -> Release | None:
    """The release with exactly this version, or None."""
    return next((r for r in releases if r.version == version), None)


def command_text(argument: str, releases: tuple[Release, ...] | None = None) -> str:
    """What /changelog sends, as markdown: the latest, every release, or one named.

    An argument naming no release says so and shows the latest, rather than
    guessing what was meant.
    """
    releases = RELEASES if releases is None else releases
    header = f"**GPTBot {current_version(releases)}**"
    if not releases:
        return f"{header}\n\nNo changes are listed yet."
    wanted = " ".join(argument.split())[:MAX_ARGUMENT_CHARS]
    if wanted.lower() == "all":
        return "\n\n".join([header, *(r.markdown() for r in releases)])
    if wanted and (named := find(wanted, releases)) is not None:
        return "\n\n".join([header, named.markdown()])
    parts = [header]
    if wanted:
        # In code formatting, so what a member typed shows as typed and
        # never becomes a link or a tag the bot appears to have written.
        shown = wanted.replace("`", "'")
        parts.append(f"There is no release `{shown}`. The latest:")
    parts.extend(r.markdown() for r in releases[:LATEST_SHOWN])
    if len(releases) > LATEST_SHOWN:
        parts.append("/changelog all shows every release.")
    return "\n\n".join(parts)


# What the model is handed when it asks (llm/changelog.py), in characters.
# The newest releases come whole up to this; older ones only by the lines
# matching what was asked about, up to MODEL_MATCHED_CHARS more.
MODEL_CHARS = 5000
MODEL_MATCHED_CHARS = 1500
_WORD = re.compile(r"[0-9a-z]{3,}")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def model_text(topic: str = "", releases: tuple[Release, ...] | None = None) -> str:
    """The changelog for the model: the newest releases whole, older lines that match.

    Bounded, so the file can grow for years without growing a turn. A release
    is never cut partway: the newest one always comes whole, and each after it
    only if it still fits. Of the releases left out, the bullet lines sharing a
    word of three letters or more with `topic` follow under their headings, so
    "since when can it do polls?" finds the answer however old it is.
    """
    releases = RELEASES if releases is None else releases
    if not releases:
        return "No changes are listed yet."
    kept: list[str] = []
    used = 0
    rest: list[Release] = []
    for release in releases:
        block = release.markdown()
        if not kept or (not rest and used + len(block) <= MODEL_CHARS):
            kept.append(block)
            used += len(block) + 2
        else:
            rest.append(release)
    asked = _words(topic)
    matched: list[str] = []
    budget = MODEL_MATCHED_CHARS
    for release in rest if asked else ():
        lines = [
            line
            for line in release.body.splitlines()
            if line.startswith("- ") and asked & _words(line)
        ]
        if not lines:
            continue
        block = "\n".join([f"**{release.title}** (matching lines only)", *lines])
        if len(block) > budget:
            break
        matched.append(block)
        budget -= len(block) + 2
    text = "\n\n".join([*kept, *matched])
    if rest and not matched:
        text += "\n\nOlder releases are not shown."
    elif rest:
        text += "\n\nOther lines of older releases are not shown."
    return text
