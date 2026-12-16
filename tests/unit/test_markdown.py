"""Markdown to Telegram HTML.

The absolute requirement: whatever goes in, valid HTML comes out. Telegram
rejects a message whose HTML does not parse and delivers nothing, so a
malformed conversion is a lost reply, not a cosmetic problem.
"""

from __future__ import annotations

import random
from html.parser import HTMLParser

import pytest

from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.core.markdown import FOLD_CLOSE, FOLD_OPEN, fold_html, to_html

# Telegram's permitted subset. Anything else must not be emitted.
ALLOWED = {"b", "i", "u", "s", "code", "pre", "a", "blockquote", "tg-spoiler"}


class Validator(HTMLParser):
    """Checks tags are balanced, properly nested, and all permitted."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.problems: list[str] = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag not in ALLOWED:
            self.problems.append(f"disallowed tag <{tag}>")
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack:
            self.problems.append(f"</{tag}> with nothing open")
        elif self.stack[-1] != tag:
            self.problems.append(f"</{tag}> closes <{self.stack[-1]}>")
            self.stack.pop()
        else:
            self.stack.pop()

    def finish(self) -> list[str]:
        if self.stack:
            self.problems.append(f"never closed: {self.stack}")
        return self.problems


def assert_valid(html: str) -> None:
    validator = Validator()
    validator.feed(html)
    problems = validator.finish()
    assert not problems, f"invalid HTML {html!r}: {problems}"


class TestConversion:
    def test_bold(self) -> None:
        assert to_html("**loud**") == "<b>loud</b>"

    def test_italic(self) -> None:
        assert to_html("*soft*") == "<i>soft</i>"

    def test_underscore_italic(self) -> None:
        assert to_html("_soft_") == "<i>soft</i>"

    def test_strikethrough(self) -> None:
        assert to_html("~~gone~~") == "<s>gone</s>"

    def test_inline_code(self) -> None:
        assert to_html("run `ls -la` now") == "run <code>ls -la</code> now"

    def test_fenced_code(self) -> None:
        assert to_html("```\nx = 1\n```") == "<pre>x = 1</pre>"

    def test_fenced_code_with_language(self) -> None:
        result = to_html("```python\nx = 1\n```")
        assert 'class="language-python"' in result
        assert "<pre><code" in result

    def test_heading_becomes_bold(self) -> None:
        """Telegram has no heading tag, so <h1> would be rejected outright."""
        assert to_html("## Title") == "<b>Title</b>"

    def test_link(self) -> None:
        assert to_html("[docs](https://example.com)") == '<a href="https://example.com">docs</a>'

    def test_bullets_become_dots(self) -> None:
        assert "•" in to_html("- first\n- second")

    def test_bold_inside_a_sentence(self) -> None:
        assert to_html("a **b** c") == "a <b>b</b> c"


class TestSafety:
    def test_angle_brackets_are_escaped(self) -> None:
        assert to_html("a < b > c") == "a &lt; b &gt; c"

    def test_html_in_model_output_is_inert(self) -> None:
        """The model writing a tag must not produce a tag."""
        result = to_html("<script>alert(1)</script>")
        assert "<script>" not in result
        assert "&lt;script&gt;" in result

    def test_ampersand_is_escaped(self) -> None:
        assert to_html("Tom & Jerry") == "Tom &amp; Jerry"

    def test_html_inside_code_is_escaped(self) -> None:
        result = to_html("`<b>not bold</b>`")
        assert "<code>&lt;b&gt;" in result

    def test_markdown_inside_code_is_not_converted(self) -> None:
        """Asterisks in a code block are code, not emphasis."""
        assert to_html("```\na * b * c\n```") == "<pre>a * b * c</pre>"

    def test_a_forged_placeholder_cannot_inject_markup(self) -> None:
        result = to_html("\x00SLOT0\x00 and `real`")
        assert_valid(result)
        assert "<code>real</code>" in result


class TestMalformedInput:
    """Models emit unbalanced markers constantly, and streaming guarantees it."""

    @pytest.mark.parametrize(
        "text",
        [
            "**unclosed bold",
            "*unclosed italic",
            "`unclosed code",
            "```\nunclosed fence",
            "~~unclosed strike",
            "[unclosed link](http",
            "***",
            "____",
            "```",
            "`",
            "**",
            "> quote with **unclosed",
            "a ** b ** c ** d",
            "_ _ _ _",
            "```python\nprint('*hi*')\n",
        ],
    )
    def test_malformed_still_produces_valid_html(self, text: str) -> None:
        assert_valid(to_html(text))

    def test_unclosed_bold_is_left_as_text(self) -> None:
        assert "<b>" not in to_html("**unclosed")

    def test_unclosed_fence_is_left_as_text(self) -> None:
        assert "<pre>" not in to_html("```\nstill typing")

    def test_empty_input(self) -> None:
        assert to_html("") == ""


class TestStreamingPartials:
    """Every prefix of an answer is rendered as the stream grows."""

    @pytest.mark.parametrize(
        "full",
        [
            "Here is **bold** and `code` and a [link](https://x.com).",
            "```python\ndef f():\n    return 1\n```\nDone.",
            "1. one\n2. two\n\n- bullet\n- another\n\n## Heading\n\n> quoted",
            "Mixed **bold with `code` inside** and ~~strike~~.",
        ],
    )
    def test_every_prefix_is_valid_html(self, full: str) -> None:
        for index in range(len(full) + 1):
            assert_valid(to_html(full[:index]))


class TestRealisticOutput:
    def test_a_typical_answer_converts_cleanly(self) -> None:
        text = (
            "Here are the **three** options:\n\n"
            "1. Use `pathlib` for paths\n"
            "2. Use *os.path* for legacy code\n\n"
            "```python\nfrom pathlib import Path\nprint(Path.cwd())\n```\n\n"
            "See [the docs](https://docs.python.org/3/library/pathlib.html).\n"
            "> Note: 5 > 3 & 2 < 4"
        )
        result = to_html(text)
        assert_valid(result)
        assert "<b>three</b>" in result
        assert "<pre><code" in result
        assert "&gt;" in result
        assert "&amp;" in result


class TestNoCrossedTags:
    """Applying the emphasis regexes one after another over already-tagged
    text is how a later rule opens a tag inside an earlier one and closes it
    outside. Telegram rejects that outright ("can't parse entities"), so a
    crossed pair is exactly as bad as an unbalanced one: a lost reply.

    Reproduced 2026-09-22 on the pre-fix code:
      to_html("**a *b** c*")  -> "<b>a <i>b</b> c</i>"
      to_html("__x _y__ z_")  -> "<b>x <i>y</b> z</i>"
      to_html("*a **b* c**")  -> "<i>a <b>b</i> c</b>"
    """

    @pytest.mark.parametrize(
        "text",
        [
            "**a *b** c*",
            "__x _y__ z_",
            "*a **b* c**",
        ],
    )
    def test_interleaved_emphasis_markers_stay_balanced(self, text: str) -> None:
        assert_valid(to_html(text))

    def test_no_tag_opens_in_one_construct_and_closes_in_another(self) -> None:
        """The specific shape of a crossed pair: not just "some tag left
        open", but a <b> that a later rule's <i> straddles."""
        result = to_html("**a *b** c*")
        assert "<i>b</b>" not in result
        assert "<b>a <i>b" not in result


# A few thousand strings built only from characters and fragments the
# emphasis, fence, link and escaping rules key off, so a fixed seed keeps
# hitting the interactions between rules rather than mostly plain prose.
_FUZZ_ALPHABET = list("*_~#`[]()><&\n\r ") + list("abcXYZ019") + ["https://x.y"] * 3


def _fuzz_strings(seed: int, count: int, max_len: int) -> list[str]:
    rng = random.Random(seed)  # noqa: S311 (a deterministic test fixture, not crypto)
    strings = []
    for _ in range(count):
        length = rng.randint(0, max_len)
        strings.append("".join(rng.choice(_FUZZ_ALPHABET) for _ in range(length)))
    return strings


class TestFuzzedInputIsAlwaysBalanced:
    """Deterministic (fixed seed), so a failure is reproducible rather than a
    one-off flake, and broad enough to catch interactions the handwritten
    cases above do not: three or more markers layered together, markers
    mixed with links and fences, and so on.
    """

    def test_a_few_thousand_random_strings_produce_balanced_allowed_html(self) -> None:
        # 5000 at this seed is enough to hit the crossed-tag bug (A) on the
        # pre-fix code (first bad string was index 3836, measured 2026-09-22);
        # fewer strings sometimes missed it by chance.
        for text in _fuzz_strings(seed=20260922, count=5000, max_len=60):
            result = to_html(text)
            validator = Validator()
            validator.feed(result)
            problems = validator.finish()
            assert not problems, f"input {text!r} produced invalid html {result!r}: {problems}"


# Phase 27: folding a long group answer's tail behind a tap.

_OPENING = "Short answer: yes, book the Friday train."
# About 500 visible characters a paragraph, so two of them pass FOLD_MIN_REPLY.
_PARA = "The Friday train is cheaper and the walk from the station is short. " * 8
_FOOTER = "\n\nSources: [example.com](https://example.com/a?b=1&c=2)"
_TAG = "\n\nvia `p/primary`"


def _long_answer(*paragraphs: str) -> str:
    return "\n\n".join([_OPENING, *paragraphs])


class TestFold:
    def test_a_long_answer_folds_its_tail_after_the_opening(self) -> None:
        folded = fold_html(_long_answer(_PARA, _PARA), _FOOTER, _TAG)

        assert folded is not None
        head, rest = folded.split(f"\n{FOLD_OPEN}", 1)
        assert head == _OPENING
        assert rest.count(FOLD_CLOSE) == 1
        assert_valid(folded)

    def test_the_sources_fold_with_the_tail_and_the_tag_stays_under_it(self) -> None:
        folded = fold_html(_long_answer(_PARA, _PARA), _FOOTER, _TAG)

        assert folded is not None
        inside, after = folded.split(FOLD_CLOSE)
        assert 'Sources: <a href="https://example.com/a?b=1&amp;c=2">example.com</a>' in inside
        assert after == "\nvia <code>p/primary</code>"

    def test_a_short_answer_is_not_folded(self) -> None:
        assert fold_html(_long_answer(_PARA), _FOOTER, _TAG) is None

    def test_an_answer_with_no_blank_line_is_not_folded(self) -> None:
        assert fold_html(_PARA * 3, _FOOTER, _TAG) is None

    def test_a_tail_under_the_minimum_is_not_folded(self) -> None:
        """A long opening and a short last paragraph: the quote would hide one line."""
        answer = f"{_PARA}{_PARA}{_PARA}\n\nThat is all."
        assert fold_html(answer, _FOOTER, _TAG) is None

    def test_the_footer_does_not_count_toward_the_tail(self) -> None:
        """A footer folded with a tail too short to fold alone still does nothing.

        The minimum sits between the tail and the tail with the footer, so
        only leaving the footer out of the measure keeps this whole.
        """
        answer = f"{_PARA}{_PARA}{_PARA}\n\nThat is all."
        footer = "\n\nSources: " + ", ".join(
            f"[site{n}.example.com](https://s{n}.t)" for n in range(5)
        )
        tail = len("That is all.")
        assert fold_html(answer, footer, _TAG, min_tail=tail + 20) is None
        assert fold_html(answer, footer, _TAG, min_tail=tail) is not None

    def test_a_code_block_in_the_tail_is_not_folded(self) -> None:
        """Ending on code, every break leaves it in the tail, so nothing folds."""
        answer = _long_answer(_PARA, _PARA, "```python\nprint('hi')\n```")
        assert fold_html(answer, "", _TAG) is None

    def test_a_code_block_moves_the_fold_past_it_when_enough_follows(self) -> None:
        answer = _long_answer(_PARA, "```python\nprint('hi')\n```\n\n" + _PARA)
        folded = fold_html(answer, "", _TAG)

        assert folded is not None
        head, tail = folded.split(FOLD_OPEN)
        assert "<pre>" in head
        assert "<pre>" not in tail

    def test_a_code_block_in_the_opening_moves_the_fold_after_it(self) -> None:
        answer = "Run this:\n\n```\nmake check\n```\n\n" + _PARA + "\n\n" + _PARA
        folded = fold_html(answer, "", _TAG)

        assert folded is not None
        head, tail = folded.split(FOLD_OPEN)
        assert "<pre>make check</pre>" in head
        assert "<pre>" not in tail

    def test_a_blank_line_inside_a_code_block_is_not_a_fold_point(self) -> None:
        """The opening ends inside the fence's blank line, so the only break is after it."""
        answer = "```\nfirst\n\nsecond\n```\n\n" + _PARA + "\n\n" + _PARA
        folded = fold_html(answer, "", "")

        assert folded is not None
        head = folded.split(f"\n{FOLD_OPEN}")[0]
        assert head == "<pre>first\n\nsecond</pre>"

    def test_bold_across_a_blank_line_moves_the_fold_to_a_clean_boundary(self) -> None:
        answer = f"**{_OPENING}\n\nstill bold** {_PARA}\n\n{_PARA}"
        folded = fold_html(answer, "", "")

        assert folded is not None
        head = folded.split(f"\n{FOLD_OPEN}")[0]
        assert head.startswith("<b>") and head.endswith(_PARA.rstrip())
        assert_valid(folded)

    def test_no_clean_boundary_is_not_folded(self) -> None:
        answer = f"**{_OPENING}\n\n{_PARA}\n\n{_PARA}**"
        assert fold_html(answer, "", "") is None

    def test_a_fold_that_would_pass_the_limit_is_not_folded(self) -> None:
        """The quote's own tags count: a source that fits can fold past the limit."""
        answer = _long_answer(_PARA, _PARA)
        assert fold_html(answer, "", "", limit=len(answer) + 10) is None
        assert fold_html(answer, "", "", limit=len(answer) + len(FOLD_OPEN) + 20) is not None

    def test_a_source_past_the_limit_is_not_folded(self) -> None:
        """The plain-text fallback is the whole source, so it has to fit one message too."""
        answer = _long_answer(*([_PARA] * 9))
        assert len(answer) > TELEGRAM_MAX_MESSAGE
        assert fold_html(answer, "", "") is None

    def test_a_source_longer_than_its_fold_is_still_held_to_the_limit(self) -> None:
        """Blank lines at the fold vanish from the HTML but not from the plain fallback.

        A limit between the two catches the source check alone: refused as
        HTML, a source past it would be refused as plain text too, and lost.
        """
        answer = _OPENING + "\n\n" + "\n" * 300 + _PARA + "\n\n" + _PARA
        folded = fold_html(answer, "", "")
        assert folded is not None
        assert len(folded) < len(answer)
        assert fold_html(answer, "", "", limit=len(answer) - 1) is None

    def test_an_answer_whose_html_grows_past_the_limit_is_not_folded(self) -> None:
        """Escaping grows '&' fivefold: the source fits, the folded HTML does not."""
        answer = _OPENING + "\n\n" + "& " * 1500
        assert len(answer) < TELEGRAM_MAX_MESSAGE
        assert fold_html(answer, "", "") is None

    def test_nothing_is_not_folded(self) -> None:
        assert fold_html("", _FOOTER, _TAG) is None

    def test_a_link_heavy_answer_is_measured_by_what_a_reader_sees(self) -> None:
        """Long hrefs are not text: an answer short to read stays whole however long its URLs."""
        link = f"[here](https://example.com/{'x' * 200})"
        answer = f"{_OPENING}\n\n" + " ".join([link] * 12) + "\n\nThat is all of it, really."
        assert len(to_html(answer)) > 2000
        assert fold_html(answer, "", "") is None

    def test_to_html_is_unchanged_by_the_split(self) -> None:
        """The fold shares the conversion; to_html must give exactly what it did.

        Checked against the pre-split converter over 20,000 random strings on
        2026-11-25, identical on every one; this pins one mixed case.
        """
        text = "# T\n\n```py\nx = 1\n```\n\n[a](https://a.b?c=1&d=2) **b** `c` & <i>"
        assert to_html(text) == (
            '<b>T</b>\n<pre><code class="language-py">x = 1</code></pre>\n\n'
            '<a href="https://a.b?c=1&amp;d=2">a</a> <b>b</b> <code>c</code> &amp; &lt;i&gt;'
        )

    def test_random_answers_fold_into_balanced_allowed_html(self) -> None:
        """The fuzz above, through the fold, with thresholds small enough to reach it."""
        rng = random.Random(20261125)  # noqa: S311 (a deterministic test fixture)
        folds = 0
        for text in _fuzz_strings(seed=20261125, count=3000, max_len=80):
            answer = text.replace("\r", "\n\n") if rng.random() < 0.5 else text
            result = fold_html(answer, " [s](https://s.t)", "\n\nvia `m`", min_reply=4, min_tail=2)
            if result is None:
                continue
            folds += 1
            validator = Validator()
            validator.feed(result)
            problems = validator.finish()
            assert not problems, f"input {answer!r} folded to invalid html {result!r}: {problems}"
            assert result.count(FOLD_OPEN) == 1
        assert folds > 100, "the fuzz never reached the fold"
