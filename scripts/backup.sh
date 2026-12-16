#!/usr/bin/env bash
# Back up the bot's database.
#
# Uses sqlite3's .backup, not cp. Copying a live SQLite file is the classic way
# to produce a backup that restores into a corrupt database: a write can land
# between reading the header and reading the pages, and with WAL the file on
# disk is not the whole story anyway. .backup takes a consistent snapshot of a
# database that is being written to.
#
#   scripts/backup.sh [destination-directory]

set -euo pipefail

# Owner only. A backup is the whole conversation history; until 2026-09-23
# they were written world-readable and only the home directory's mode kept
# anyone else out. The umask covers what this script creates, the chmod what
# `docker compose cp` creates, since it keeps the mode the file had inside the
# container.
umask 077

DEST="${1:-./backups}"
CONTAINER="${CONTAINER:-gptbot}"
DB_PATH="${DB_PATH:-/app/data/gptbot.db}"
KEEP="${KEEP:-14}"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$DEST"
target="$DEST/gptbot-$stamp.db"

if ! docker compose ps --status running --format '{{.Service}}' | grep -qx "$CONTAINER"; then
  echo "Container '$CONTAINER' is not running." >&2
  exit 1
fi

echo "Backing up $DB_PATH from $CONTAINER"
# Written inside the container first, then copied out: .backup needs a path the
# sqlite3 process can write to, and it must be on the same filesystem.
#
# Kept group messages (`chatter`) are emptied from the snapshot before it
# leaves the container. The group is told they are kept 24 hours; a nightly
# backup kept for $KEEP days made that two weeks, and nothing would ever
# restore them. VACUUM rewrites the file so no deleted page survives either.
docker compose exec -T "$CONTAINER" python - "$DB_PATH" <<'PY'
import sqlite3, sys
source = sqlite3.connect(sys.argv[1])
target = sqlite3.connect("/tmp/backup.db")
with target:
    source.backup(target)
source.close()
tables = {row[0] for row in target.execute("select name from sqlite_master where type='table'")}
if "chatter" in tables:
    with target:
        target.execute("delete from chatter")
    target.execute("vacuum")
target.close()
print("snapshot taken")
PY

docker compose cp "$CONTAINER:/tmp/backup.db" "$target"
chmod 600 "$target"
docker compose exec -T "$CONTAINER" rm -f /tmp/backup.db

# Verify before claiming success. A backup nobody has opened is a hope.
#
# Verified with python3 rather than the sqlite3 CLI, which is not installed
# everywhere. The first version of this script skipped the check when the CLI
# was missing and still reported success, which is the exact failure it exists
# to prevent. python3 is a hard requirement of the project, so it is always here.
status=0
summary="$(python3 - "$target" <<'PY'
import sqlite3, sys
path = sys.argv[1]
db = sqlite3.connect(path)
if list(db.execute("pragma integrity_check"))[0][0] != "ok":
    print("INTEGRITY CHECK FAILED", file=sys.stderr)
    raise SystemExit(1)
counts = []
for table in ("messages", "usage"):
    try:
        counts.append(f"{list(db.execute(f'select count(*) from {table}'))[0][0]} {table}")
    except sqlite3.Error:
        print(f"table {table} missing from backup", file=sys.stderr)
        raise SystemExit(1) from None
tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
if "chatter" in tables and list(db.execute("select count(*) from chatter"))[0][0]:
    print("kept group messages reached the backup", file=sys.stderr)
    raise SystemExit(3)
version = list(db.execute("select version_num from alembic_version"))[0][0]
print(f"{', '.join(counts)}, schema {version}")
PY
)" || status=$?
if [ "$status" -eq 3 ]; then
  # Not kept for inspection: it holds exactly what the snapshot must not.
  rm -f "$target"
  echo "Backup verification FAILED: kept group messages reached it, so it was deleted" >&2
  exit 1
elif [ "$status" -ne 0 ]; then
  echo "Backup verification FAILED, keeping $target for inspection" >&2
  exit 1
fi

gzip -f "$target"
echo "Wrote $target.gz ($summary)"

# Retention. Keeps the newest $KEEP, deletes the rest.
ls -1t "$DEST"/gptbot-*.db.gz 2>/dev/null | tail -n "+$((KEEP + 1))" | while read -r old; do
  echo "Removing old backup $old"
  rm -f "$old"
done
