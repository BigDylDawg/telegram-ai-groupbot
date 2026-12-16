#!/usr/bin/env bash
# Save the bot container's log before it is recreated.
#
# Docker keeps a container's json-file log only as long as the container, so
# every `docker compose up -d` that recreates it throws the log away. On
# 2026-11-30 a deploy took five days of it, from the 11-25 releases on, before
# anyone had reviewed them: the warnings (failed searches, provider errors,
# slow-mode waits, refused reactions) were gone, and the database keeps none
# of them. `make deploy` and `make run` call this first.
#
#   scripts/savelogs.sh [destination-directory]     default ./backups/logs
#
# Read a saved one with: zcat backups/logs/<file>.log.gz | less

set -euo pipefail

# Owner only, like a database backup: the log names chats and users by ID.
umask 077

DEST="${1:-./backups/logs}"
CONTAINER="${CONTAINER:-gptbot}"
# Saved logs older than this are deleted. The conversation they describe is
# kept HISTORY_KEEP_DAYS (90 by default), and a log need not outlive it.
KEEP_DAYS="${KEEP_DAYS:-90}"

# No container is nothing to save (a first start, or after `compose down`),
# not a failure: the deploy that follows must still run.
if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "savelogs: no container named $CONTAINER, nothing to save."
  exit 0
fi

started="$(docker inspect --format '{{.State.StartedAt}}' "$CONTAINER" | cut -c1-19 | tr -d ':-')"
stamp="$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$DEST"
target="$DEST/$CONTAINER-${started}Z-to-${stamp}Z.log.gz"

# Secrets never belong in the log, and none has been seen there. Redacted
# anyway, since a saved log outlives the container by months: a Telegram bot
# token (as in an api.telegram.org/bot<token>/ URL) and an OpenRouter or
# Anthropic key.
docker logs "$CONTAINER" 2>&1 \
  | sed -E \
      -e 's/[0-9]{8,10}:[A-Za-z0-9_-]{35}/[redacted-token]/g' \
      -e 's/sk-(or|ant)-[A-Za-z0-9_-]{16,}/[redacted-key]/g' \
  | gzip -9 >"$target"

# Checked, not assumed: an empty or broken file is worse than none, because it
# reads as a quiet stretch.
if ! gzip -t "$target" 2>/dev/null; then
  echo "savelogs: $target is not a valid gzip file." >&2
  exit 1
fi
lines="$(zcat "$target" | wc -l)"
if [[ "$lines" -eq 0 ]]; then
  rm -f "$target"
  echo "savelogs: the container's log was empty, nothing saved."
  exit 0
fi
echo "savelogs: $lines lines to $target"

find "$DEST" -maxdepth 1 -name "$CONTAINER-*.log.gz" -mtime +"$KEEP_DAYS" -print -delete \
  | sed 's/^/savelogs: deleted old /' || true
