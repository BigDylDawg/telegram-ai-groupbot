#!/usr/bin/env bash
# Install the daily database backup as a cron job for the current user.
#
#   scripts/schedule-backup.sh
#
# Idempotent: the job line is tagged, and an earlier copy is replaced rather
# than duplicated. Cron rather than a systemd user timer, because a user timer
# stops when the user logs out unless lingering is enabled, and a backup that
# runs only while someone is logged in is not a schedule.
#
# Exists because twelve days once passed with no backup at all: `make backup`
# worked every time it was run, and nothing ever ran it.

set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tag="# gptbot-backup"

# 04:17 local, when the group is quiet. `date -u` stamps each run in the log,
# since backup.sh's own failure lines carry no time. There must be no `%`
# anywhere in the line: cron reads it as a newline. The umask is here as well
# as in backup.sh because cron, not the script, creates backup.log.
job="17 4 * * * cd '$project' && umask 077 && mkdir -p backups && { date -u; scripts/backup.sh ./backups; } >> backups/backup.log 2>&1 $tag"

{ crontab -l 2>/dev/null | grep -vF "$tag" || true; echo "$job"; } | crontab -

echo "Installed for $(id -un):"
crontab -l | grep -F "$tag"
