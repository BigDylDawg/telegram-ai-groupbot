#!/bin/sh
# Autogenerate a migration against a throwaway database, never the bot's.
#
# Autogenerate compares the models with a database at the newest migration, and
# there is not one on a fresh checkout or in the dev container. So build one in
# a temporary folder, compare, and leave only the new file in
# migrations/versions. Run it through `make revision M="add usage"`.
set -eu

if [ -z "${1:-}" ]; then
    echo 'Say what it adds: make revision M="add usage"' >&2
    exit 2
fi

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export DATABASE_URL="sqlite+aiosqlite:///$scratch/revision.db"

alembic upgrade head
alembic revision --autogenerate -m "$1"
