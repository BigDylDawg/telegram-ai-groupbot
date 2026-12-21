"""The privacy check that stands between this repo and its public copy (scripts/publish.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "publish.py"


@pytest.fixture(scope="module")
def publish() -> ModuleType:
    spec = importlib.util.spec_from_file_location("publish", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENV = """
# OPENROUTER_API_KEY=commented-out
OPENROUTER_API_KEY=abcdef123456
ALLOWED_CHAT_IDS=-1001234567890,-1009876543210
LLM_WEB_SEARCH_CITY="Springfield"
LLM_PRIMARY_MODEL=google/gemini-3.8-flash
OWNER_USER_ID=
"""
PEOPLE = "name\tWill\nname\tTamsin\nhandle\tt4mmy\nid\t55512345\nname\tJo"


class TestWhatItLooksFor:
    def test_private_settings_and_nothing_else(self, publish: ModuleType) -> None:
        assert publish.private_settings(ENV) == {
            "abcdef123456": "OPENROUTER_API_KEY",
            "1001234567890": "ALLOWED_CHAT_IDS",
            "1009876543210": "ALLOWED_CHAT_IDS",
            "Springfield": "LLM_WEB_SEARCH_CITY",
        }

    def test_only_a_name_can_be_allowed_as_an_ordinary_word(self, publish: ModuleType) -> None:
        known = publish.people(PEOPLE, {"will", "t4mmy", "55512345"})

        assert known == {"Tamsin": "a name", "t4mmy": "a handle", "55512345": "an ID"}


class TestWhatGoesOut:
    @pytest.mark.parametrize(
        ("name", "goes"),
        [
            ("CLAUDE.md", True),
            (".claude/rules", True),
            (".claude/rules/reminders.md", True),
            (".claude", False),
            (".claude/code-review/eval/cases.yaml", False),
            (".claude/settings.json", False),
        ],
    )
    def test_the_rules_and_nothing_else_of_that_folder(
        self, publish: ModuleType, name: str, goes: bool
    ) -> None:
        assert publish.goes_out(name) is goes


class TestTheCheck:
    @pytest.mark.parametrize(
        ("text", "found"),
        [
            ("key = 'abcdef123456'", "the value of OPENROUTER_API_KEY"),
            ("chat -1001234567890", "the value of ALLOWED_CHAT_IDS"),
            ("ask Tamsin", "a name from the live chat"),
            ("cc @T4MMY", "a handle from the live chat"),
            ("id 55512345", "an ID from the live chat"),
            ("sk-" + "ant-api03-aaaaaaaaaaaaaaaaaaaa", "an Anthropic key"),
            ("/home/" + "sam/code", "a home folder"),
            ("sam@" + "gmail.com", "a personal email"),
        ],
    )
    def test_it_is_caught_and_never_repeated(
        self, publish: ModuleType, text: str, found: str
    ) -> None:
        said = publish.problems(text, publish.private_settings(ENV), publish.people(PEOPLE, set()))

        assert said == [found]

    def test_ordinary_text_passes(self, publish: ModuleType) -> None:
        text = "It will run as 123456789:AAFakeTokenForTestingPurposesOnly1234567 in tests."

        known = publish.people(PEOPLE, set())
        assert publish.problems(text, publish.private_settings(ENV), known) == []
