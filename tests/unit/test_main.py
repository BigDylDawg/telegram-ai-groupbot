from __future__ import annotations

import pytest

from gptbot.main import run


def test_missing_config_exits_nonzero_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    """A misconfigured deploy should say what is missing, not dump a stack."""
    monkeypatch.chdir(tmp_path)  # no .env here
    for var in ("TELEGRAM_BOT_TOKEN", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    assert run() == 1

    err = capsys.readouterr().err
    assert "TELEGRAM_BOT_TOKEN" in err
    assert "OPENROUTER_API_KEY" in err
    assert "Traceback" not in err


def test_invalid_token_exits_nonzero_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A rejected token is a misconfiguration, so it reads like one."""
    from telegram.error import InvalidToken

    import gptbot.main as main_module

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456789:AAFakeTokenForTestingPurposes1234567")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("ALLOWED_USER_IDS", "111")

    class Rejecting:
        def run_polling(self, **kwargs: object) -> None:
            raise InvalidToken("rejected")

    monkeypatch.setattr(main_module.bot, "build", lambda settings: Rejecting())

    assert run() == 1

    err = capsys.readouterr().err
    assert "TELEGRAM_BOT_TOKEN" in err
    assert "BotFather" in err
    assert "Traceback" not in err
