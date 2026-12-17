"""What the chat is told when a file made for it did not arrive.

The owner's choice, 2026-12-17: until then a failure was only logged, and
somebody who had waited minutes for a file was never told there was one. It
says nothing about why beyond the size, as every failure message here does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Unsent:
    """One file that did not arrive.

    `name` is None when not even that could be read, and `size` is set only
    when size is the reason. `unsure` is for a send that failed on the way,
    which may have landed all the same. `left_out` is one over the number sent
    at a time, never tried.
    """

    name: str | None = None
    size: int | None = None
    unsure: bool = False
    left_out: bool = False


def _megabytes(size: int) -> str:
    return f"{math.ceil(size / 1_000_000)} MB"


def notice(files: Sequence[Unsent], limit: int, at_once: int) -> str:
    """The message for `files`, one sentence or two per reason.

    `limit` is the biggest file Telegram takes, in bytes, and `at_once` how
    many are sent for one reply.
    """
    left = sum(one.left_out for one in files)
    files = [one for one in files if not one.left_out]
    big = [one.size for one in files if one.size is not None]
    unsure = sum(one.unsure for one in files if one.size is None)
    failed = len(files) - len(big) - unsure
    lines: list[str] = []
    if big:
        what = "a file that is" if len(big) == 1 else f"{len(big)} files that are"
        sizes = " and ".join(_megabytes(size) for size in big)
        smaller = "it" if len(big) == 1 else "them"
        lines.append(
            f"I made {what} too big to send here: {sizes}, and the limit is "
            f"{_megabytes(limit)}. Ask and I will try to make {smaller} smaller."
        )
    if failed == 1:
        lines.append("I made a file but could not send it. Ask me for it again.")
    elif failed:
        lines.append(f"I made {failed} files but could not send them. Ask me for them again.")
    if unsure == 1:
        lines.append(
            "A file I made may not have arrived. If you do not see it, ask me for it again."
        )
    elif unsure:
        lines.append(
            f"{unsure} files I made may not have arrived. If you do not see them, "
            "ask me for them again."
        )
    if left:
        them = "it" if left == 1 else "them"
        lines.append(
            f"I can send {at_once} files at a time, so I left out {left} more that I made. "
            f"Ask me for {them}."
        )
    return "\n".join(lines)
