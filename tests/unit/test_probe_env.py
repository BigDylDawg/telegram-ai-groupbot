"""Tests for the probe's .env parser.

The probe deliberately parses .env by hand rather than depending on the
application's settings layer, so that a broken config module cannot stop you
from diagnosing the API. That hand-rolled parser needs its own tests.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_probe() -> ModuleType:
    """Import scripts/probe.py, which is a script rather than a package module.

    The module has to be registered in sys.modules before exec_module runs:
    @dataclass resolves its own module during class creation, and without the
    registration that lookup yields None and the import dies in dataclasses.
    """
    spec = importlib.util.spec_from_file_location("probe", ROOT / "scripts" / "probe.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def probe() -> Iterator[ModuleType]:
    """A fresh module per test, because the tests monkeypatch module state."""
    module = load_probe()
    yield module
    sys.modules.pop("probe", None)


def test_parses_plain_assignments(probe: ModuleType, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=abc123\nLLM_MAX_TOKENS=2048\n")
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    env = probe.load_env()

    assert env["OPENROUTER_API_KEY"] == "abc123"
    assert env["LLM_MAX_TOKENS"] == "2048"


def test_skips_comments_and_blank_lines(probe: ModuleType, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("# a comment\n\n  \nLLM_REASONING_EFFORT=low\n")
    monkeypatch.setattr(probe, "ROOT", tmp_path)

    env = probe.load_env()

    assert env == {"LLM_REASONING_EFFORT": "low"}


def test_keeps_equals_signs_inside_values(probe: ModuleType, tmp_path: Path, monkeypatch) -> None:
    """Tokens and connection strings routinely contain '='. Split on the first only."""
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite+aiosqlite:///data/x.db?mode=rw\n")
    monkeypatch.setattr(probe, "ROOT", tmp_path)

    env = probe.load_env()

    assert env["DATABASE_URL"] == "sqlite+aiosqlite:///data/x.db?mode=rw"


def test_real_environment_overrides_dotenv(probe: ModuleType, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("LLM_PRIMARY_MODEL=from-file\n")
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setenv("LLM_PRIMARY_MODEL", "from-environment")

    assert probe.load_env()["LLM_PRIMARY_MODEL"] == "from-environment"


def test_missing_dotenv_is_not_an_error(probe: ModuleType, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert probe.load_env().get("OPENROUTER_API_KEY") is None


def test_models_array_cap_is_pinned(probe: ModuleType) -> None:
    """The cap is a hard API limit. Changing it needs a probe run, not a guess."""
    assert probe.MODELS_ARRAY_CAP == 3


def test_safe_max_tokens_clears_the_floor(probe: ModuleType) -> None:
    """CLAUDE.md hard rule 4: never below 600, or reasoning starves the content."""
    assert probe.SAFE_MAX_TOKENS >= 600
    assert probe.TINY_MAX_TOKENS < 600
