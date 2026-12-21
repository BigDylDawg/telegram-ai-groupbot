#!/usr/bin/env python3
"""Publish this private repo to its public copy, and bring merged pull requests back.

The private repo holds the whole history, which names people, so the public one
shares none of it: each publish is one new commit holding the files as they are
at HEAD. Nothing goes out unless the privacy check passes, and a check that
cannot run is a failed check.

    make publish          show what would go out, then publish it
    make publish DRY=1    show it and stop
    make pull-public      bring pull requests merged on GitHub into this repo

Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = Path(os.environ.get("PUBLIC_DIR", ROOT.parent / "telegram-ai-groupbot"))
# Tracked here and never published: the review set points at commits only this
# repo has. The rules are part of CLAUDE.md, so they are the one folder that goes.
LEFT_OUT = ".claude/"
SHARED = ".claude/rules/"
# Display names that are also ordinary words, one a line. Gitignored.
ALLOWED = ROOT / ".publish-allow"
# The public commit this repo last matched. Gitignored.
SEEN = ROOT / ".publish-state"
# A setting whose value is private, by the end of its name.
PRIVATE_SETTING = re.compile(r"(KEY|TOKEN|SECRET|_IDS?|CITY|REGION)$")
PATTERNS = {
    "an Anthropic key": re.compile(r"sk-ant-[\w-]{16,}"),
    "an OpenRouter key": re.compile(r"sk-or-[\w-]{16,}"),
    "a GitHub token": re.compile(r"\bgh[pousr]_\w{30,}|\bgithub_pat_\w{30,}"),
    "a Telegram token": re.compile(r"\b\d{8,10}:(?!AAFake)[\w-]{35}\b"),
    "a home folder": re.compile(r"/home/(?!user\b|you\b|runner\b)\w+"),
    "a personal email": re.compile(r"[\w.+-]+@(?:gmail|outlook|hotmail|yahoo|icloud)\.\w+"),
}
# Read inside the container, since only it can open the database. Names, handles
# and numeric IDs of everyone the bot knows; never their words.
ASK_THE_BOT = r"""
import re, sqlite3
from gptbot.config import Settings
path = re.sub(r"^.*?:///", "", Settings().database_url)
db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
found = set()
for sql in (
    "select distinct speaker from messages where speaker is not null",
    "select distinct speaker from chatter",
    # Everyone in a group's kept history, people who left long ago included.
    "select distinct speaker from archive where speaker not like 'Deleted account (%'",
):
    if "from archive" in sql and not db.execute(
        "select 1 from sqlite_master where name = 'archive'"
    ).fetchone():
        continue  # A running bot from before the table was added.
    for (label,) in db.execute(sql):
        name, _, rest = label.partition(" (")
        found.add("name\t" + name)
        found.update("handle\t" + h for h in re.findall(r"@(\w+)", rest))
        found.update("id\t" + n for n in re.findall(r"id (\d+)", rest))
for sql in ("select name from memories", "select name from quotes", "select name from birthdays",
            "select name from reminders", "select name from rsvp_answers"):
    found.update("name\t" + str(name) for (name,) in db.execute(sql) if name)
found.update("handle\t" + h for (h,) in db.execute("select username from quotes") if h)
for (chat,) in db.execute("select distinct chat_id from messages"):
    found.add("id\t" + str(chat).lstrip("-"))
print("\n".join(sorted(found)))
"""


class Refused(Exception):
    """Nothing was published, and why."""


def git(*args: str, at: Path = ROOT, data: bytes | None = None) -> str:
    done = subprocess.run(["git", *args], cwd=at, input=data, capture_output=True, check=False)
    if done.returncode:
        raise Refused(f"git {args[0]} failed in {at}:\n{done.stderr.decode().strip()}")
    return done.stdout.decode("utf-8", "replace").strip()


def private_settings(env: str) -> dict[str, str]:
    """Each private value in a .env, and the setting holding it."""
    found: dict[str, str] = {}
    for line in env.splitlines():
        name, equals, value = line.partition("=")
        name = name.strip()
        if not equals or name.startswith("#") or not PRIVATE_SETTING.search(name):
            continue
        for part in re.split(r"[,\s]+", value.strip().strip("\"'")):
            if len(part) >= 5:
                found[part.lstrip("-")] = name
    return found


def people(listing: str, allowed: set[str]) -> dict[str, str]:
    """Each name, handle and ID to look for, and what it is."""
    found: dict[str, str] = {}
    for line in listing.splitlines():
        kind, _, value = line.partition("\t")
        value = value.strip()
        if len(value) < 3 or (kind == "id" and len(value) < 5):
            continue
        if kind == "name":
            # Each word of it too: "Sam Lee" is usually written "Sam". Only a
            # name can be an ordinary word, so only a name can be allowed.
            for word in {value, *re.findall(r"\w{3,}", value)}:
                if word.casefold() not in allowed:
                    found[word] = "a name"
            continue
        found[value] = {"handle": "a handle", "id": "an ID"}[kind]
    return found


def problems(text: str, settings: dict[str, str], known: dict[str, str]) -> list[str]:
    """What private things `text` holds, described without repeating a secret."""
    found = [what for what, pattern in PATTERNS.items() if pattern.search(text)]
    found += [f"the value of {name}" for value, name in settings.items() if value in text]
    for value, what in known.items():
        # A name as written, or "Will" would stop every "will".
        flags = re.IGNORECASE if what == "a handle" else 0
        if re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, flags):
            found.append(f"{what} from the live chat")
    return sorted(set(found))


def known_people() -> dict[str, str]:
    done = subprocess.run(
        ["docker", "exec", "-i", "gptbot", "python", "-"],
        input=ASK_THE_BOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise Refused("The bot is not running, so names from the chat cannot be checked.")
    allowed = ALLOWED.read_text().casefold().splitlines() if ALLOWED.exists() else []
    return people(done.stdout, {word.strip() for word in allowed})


def check(files: dict[str, bytes], message: str) -> None:
    env = ROOT / ".env"
    if not env.exists():
        raise Refused("No .env here, so its values cannot be checked for.")
    settings, known = private_settings(env.read_text()), known_people()
    bad = []
    for path, data in files.items():
        for what in problems(f"{path}\n{data.decode('utf-8', 'replace')}", settings, known):
            bad.append(f"  {path}: {what}")
    bad += [f"  the commit message: {what}" for what in problems(message, settings, known)]
    if bad:
        raise Refused("Private things found, nothing published:\n" + "\n".join(bad))
    print(
        f"Privacy check passed: {len(files)} files, {len(settings)} settings, {len(known)} people."
    )


def goes_out(name: str) -> bool:
    """Whether a file or folder is published. A folder's name has no slash."""
    return f"{name}/".startswith(SHARED) or not f"{name}/".startswith(LEFT_OUT)


def files_at_head() -> dict[str, bytes]:
    raw = subprocess.run(
        ["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=BytesIO(raw)) as tar:
        return {
            member.name: source.read()
            for member in tar
            if goes_out(member.name) and (source := tar.extractfile(member)) is not None
        }


def release_notes() -> str:
    """The newest release, as the commit message."""
    text = (ROOT / "src/gptbot/CHANGELOG.md").read_text()
    version, _, rest = text.partition("\n## ")[2].partition("\n")
    return f"Release {version.strip()}\n\n{rest.partition(chr(10) + '## ')[0].strip()}\n"


def ready() -> None:
    """Both copies in step, or a merged pull request would be undone."""
    if not (PUBLIC / ".git").exists():
        raise Refused(f"No public copy at {PUBLIC}. Clone it there, or set PUBLIC_DIR.")
    if git("status", "--porcelain"):
        raise Refused("Commit your changes first: only what is committed is published.")
    if git("status", "--porcelain", at=PUBLIC):
        raise Refused(f"{PUBLIC} has changes of its own. It is only ever written by this script.")
    git("fetch", "--quiet", "origin", at=PUBLIC)


def publish(*, dry: bool, message: str | None) -> None:
    ready()
    theirs = git("rev-parse", "origin/main", at=PUBLIC)
    if SEEN.exists() and SEEN.read_text().strip() != theirs:
        raise Refused("The public repo has commits this one lacks. Run `make pull-public` first.")
    files, note = files_at_head(), message or release_notes()
    check(files, note)
    git("checkout", "--quiet", "-B", "main", "origin/main", at=PUBLIC)
    git("rm", "-r", "--quiet", "--ignore-unmatch", ".", at=PUBLIC)
    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder) / "tree.tar"
        git("archive", "--output", str(saved), "HEAD")
        with tarfile.open(saved) as tar:
            keep = [m for m in tar if goes_out(m.name)]
            tar.extractall(PUBLIC, members=keep, filter="data")
    git("add", "--all", at=PUBLIC)
    changed = git("diff", "--cached", "--stat", at=PUBLIC)
    if not changed:
        print("The public copy already matches.")
        SEEN.write_text(theirs + "\n")
        return
    print(changed)
    if dry:
        shown = ROOT / ".git" / "publish.diff"
        shown.write_text(git("diff", "--cached", at=PUBLIC) + "\n")
        git("reset", "--quiet", "--hard", "origin/main", at=PUBLIC)
        print(f"\nDry run, nothing published. The whole change is in {shown}")
        return
    git("commit", "--quiet", "--file", "-", at=PUBLIC, data=note.encode())
    author = git("log", "-1", "--format=%ae %ce", at=PUBLIC)
    if any(not address.endswith("@users.noreply.github.com") for address in author.split()):
        git("reset", "--quiet", "--hard", "origin/main", at=PUBLIC)
        raise Refused("The public copy would show a real email. Set its user.email to noreply.")
    git("push", "--quiet", "origin", "main", at=PUBLIC)
    SEEN.write_text(git("rev-parse", "HEAD", at=PUBLIC) + "\n")
    print("Published.")


def pull() -> None:
    ready()
    if not SEEN.exists():
        raise Refused("Nothing has been published from here yet.")
    seen, theirs = SEEN.read_text().strip(), git("rev-parse", "origin/main", at=PUBLIC)
    if seen == theirs:
        print("Nothing new was merged.")
        return
    patches = git("format-patch", "--stdout", "--binary", f"{seen}..{theirs}", at=PUBLIC)
    try:
        git("am", "--3way", data=patches.encode() + b"\n")
    except Refused as exc:
        git("am", "--abort")
        raise Refused(f"These do not apply cleanly, nothing changed here.\n{exc}") from exc
    SEEN.write_text(theirs + "\n")
    print(
        git(
            "log",
            "--format=%h %an: %s",
            "-n",
            git("rev-list", "--count", f"{seen}..{theirs}", "--no-merges", at=PUBLIC),
        )
    )
    print("Brought in. Run `make check` before deploying them.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish to the public repo, privately.")
    parser.add_argument("action", choices=["publish", "pull"])
    parser.add_argument("--dry", action="store_true", help="show what would go out and stop")
    parser.add_argument("--message", help="the commit message, instead of the newest release")
    asked = parser.parse_args()
    try:
        if asked.action == "pull":
            pull()
        else:
            publish(dry=asked.dry, message=asked.message)
    except Refused as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
