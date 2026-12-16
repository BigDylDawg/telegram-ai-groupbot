"""Finding the maths in an answer, and writing it as Telegram rich Markdown (Phase 39).

Phase 40f adds `has_table`: a Markdown pipe table renders only in a rich
message too, so an answer carrying one goes out rich under RICH_REPLIES.

PROJECT_PLAN.md 5.24. Telegram's rich Markdown reads `$...$` and `$$...$$` as
LaTeX, but its own rule for a dollar sign is loose: probed 2026-11-30 on a
real stored answer, `$0.40–$0.46` and `$12.49–$13.99` both became formulas.
So code decides what is maths, and every other dollar sign is escaped as `\\$`,
which the same probe showed stays a dollar sign.

What counts as maths, the convention Markdown-with-maths tools share:
- `$$...$$`, `\\[...\\]` (display) and `\\(...\\)` (inline);
- `$...$` on one line, whose opening `$` is not followed by a space, whose
  closing `$` is not preceded by one and not followed by a digit. So `$V$`,
  `$N_e$` and `$\\text{Cost}_A = N \\times V$` are maths, and `$0.40–$0.46`
  (closing `$` before a digit) and "$5 and $10" (a space before the second)
  are prices.

Nothing inside code, fenced or inline, is touched: a dollar sign there is
literal in rich Markdown already, and a backslash added would show.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A fenced block, then an inline code span: both kept exactly as written.
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)
_DISPLAY_DOLLARS = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_DISPLAY_BRACKETS = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_PARENS = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
# Opening `$` not escaped and not part of `$$`, followed by a non-space;
# closing `$` after a non-space, not followed by a digit or another `$`.
_INLINE_DOLLARS = re.compile(r"(?<![\\$])\$(?=[^\s$])([^\n$]*?[^\s\\$])\$(?![\d$])")


@dataclass(frozen=True)
class Converted:
    """An answer in rich Markdown, and how many formulas it carries."""

    markdown: str
    formulas: int


def _escape_dollars(text: str) -> str:
    """Every dollar sign not already escaped, as `\\$`."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def _prose(text: str) -> tuple[str, int]:
    """One stretch of prose outside code: maths kept, everything else's `$` escaped."""
    pieces: list[str] = []
    formulas = 0
    position = 0
    patterns = (
        (_DISPLAY_DOLLARS, "$$", "$$"),
        (_DISPLAY_BRACKETS, "$$", "$$"),
        (_INLINE_PARENS, "$", "$"),
        (_INLINE_DOLLARS, "$", "$"),
    )
    while position < len(text):
        found = None
        for pattern, opening, closing in patterns:
            match = pattern.search(text, position)
            if match is None or not match.group(1).strip():
                continue
            if found is None or match.start() < found[0].start():
                found = (match, opening, closing)
        if found is None:
            break
        match, opening, closing = found
        pieces.append(_escape_dollars(text[position : match.start()]))
        pieces.append(f"{opening}{match.group(1).strip()}{closing}")
        formulas += 1
        position = match.end()
    pieces.append(_escape_dollars(text[position:]))
    return "".join(pieces), formulas


def convert(text: str) -> Converted:
    """The answer as rich Markdown: its maths as formulas, every price a dollar sign."""
    pieces: list[str] = []
    formulas = 0
    position = 0
    for code in _CODE.finditer(text):
        converted, found = _prose(text[position : code.start()])
        pieces.append(converted)
        formulas += found
        pieces.append(code.group(0))
        position = code.end()
    converted, found = _prose(text[position:])
    pieces.append(converted)
    formulas += found
    return Converted(markdown="".join(pieces), formulas=formulas)


def has_maths(text: str) -> bool:
    """Whether the answer carries a formula by the rule above. Prices alone do not count."""
    return convert(text).formulas > 0


# A table row: a line holding a pipe. The separator under the header: cells of
# dashes, colons for alignment, divided by pipes, at least one pipe present so
# a bare `---` (a rule) is never read as one.
_SEPARATOR_CELL = re.compile(r"^\s*:?-+:?\s*$")


def _is_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = line.strip().strip("|").split("|")
    return all(_SEPARATOR_CELL.match(cell) for cell in cells)


def has_table(text: str) -> bool:
    """Whether the answer carries a Markdown pipe table outside code.

    A header row holding a pipe, then a separator line like `|---|:--:|`.
    A pipe in prose, or a table inside a code block, is not one.
    """
    prose = _CODE.sub("", text)
    lines = prose.splitlines()
    return any(
        "|" in header and not _is_separator(header) and _is_separator(separator)
        for header, separator in zip(lines, lines[1:], strict=False)
    )
