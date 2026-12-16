"""Entrypoint. `python -m gptbot.main` or the `gptbot` console script."""

from __future__ import annotations

import sys

from pydantic import ValidationError
from telegram.error import InvalidToken

from gptbot import bot, log


def run() -> int:
    try:
        from gptbot.config import Settings

        settings = Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        # Before logging is configured, so this goes to stderr plainly. The
        # message names the missing variables without printing any value.
        missing = ", ".join(str(error["loc"][0]).upper() for error in exc.errors())
        print(f"Configuration error. Check these environment variables: {missing}", file=sys.stderr)
        print("Copy .env.example to .env and fill it in.", file=sys.stderr)
        return 1

    log.configure(level=settings.log_level, json_output=settings.log_json)
    logger = log.get_logger(__name__)
    logger.info("starting", log_level=settings.log_level)

    application = bot.build(settings)
    try:
        # run_polling installs its own signal handlers and blocks until shutdown.
        application.run_polling(drop_pending_updates=True)
    except InvalidToken:
        # Same class of problem as a missing variable, so it gets the same
        # treatment: say what is wrong, exit 1, do not dump a stack trace at
        # whoever is reading `docker compose logs`.
        logger.error("invalid_telegram_token")
        print(
            "TELEGRAM_BOT_TOKEN was rejected by Telegram. Check it against @BotFather.",
            file=sys.stderr,
        )
        return 1

    logger.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(run())
