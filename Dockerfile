# syntax=docker/dockerfile:1

# uv rather than pip, so the image is built from uv.lock and matches what the
# local RUNNER=uv toolchain resolves. pip would ignore the lock file.
#
# Every stage names the same Debian release, trixie. The builder and dev
# stages were bookworm while the runtime's unpinned python:3.12-slim had moved
# to trixie, so `make check` tested SQLite 3.40 against 3.46 in production
# until 2026-09-23. SQLite is the database, and FTS5's contentless_delete
# (3.43) and secure-delete (3.44), which recall needs, did not exist in the
# version the tests ran on. Move all three together or not at all.
#
# The same goes for the Python minor version: the runtime copies the builder's
# venv, whose interpreter link and compiled wheels are for one minor only.
# Moved from 3.12 to 3.14 together on 2026-12-01.
FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Dependency layer first, so editing source does not invalidate it.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --no-editable

COPY src/ ./src/
COPY README.md ./
# --no-editable matters: the default editable install writes a path pointing at
# /build/src, which the runtime stage does not copy, so the package would be
# unimportable there. This copies the package into the venv instead.
RUN uv sync --frozen --no-dev --no-editable

# --- Dev: the same environment plus pytest, ruff, and mypy ---
# Used by `make test RUNNER=docker`. Never part of the runtime image.
FROM builder AS dev

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
# The migration tests run a real upgrade, so the dev image needs what the
# runtime image has for that.
COPY migrations/ ./migrations/
COPY alembic.ini ./
# --extra dev, not --dev: pytest, ruff, and mypy live in
# [project.optional-dependencies], which uv treats as an extra. uv's own --dev
# flag refers to dependency-groups instead and would install none of them.
RUN uv sync --frozen --extra dev

ENV PATH="/opt/venv/bin:$PATH"
CMD ["pytest"]

# --- Runtime: interpreter, venv, and nothing else ---
FROM python:3.14-slim-trixie AS runtime

# PTB_TIMEDELTA opts in to python-telegram-bot's timedelta time periods, such
# as RetryAfter.retry_after, ahead of the major version that makes them the
# only form. core/streaming.py accepts both, so this only silences the warning.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PTB_TIMEDELTA=1 \
    PATH="/opt/venv/bin:$PATH"

# tini gives the bot a real init, so SIGTERM from `docker compose down`
# reaches Python instead of being swallowed by PID 1.
RUN apt-get update \
    && apt-get install --no-install-recommends -y tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 gptbot

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# Alembic runs at startup, so the scripts have to ship with the runtime image.
COPY --chown=gptbot:gptbot migrations/ ./migrations/
COPY --chown=gptbot:gptbot alembic.ini ./

# The named volume mounts here. Created owned by the app user so SQLite can
# write on first boot, which it cannot do into a root-owned directory.
RUN mkdir -p /app/data && chown gptbot:gptbot /app/data

USER gptbot

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "gptbot.main"]
