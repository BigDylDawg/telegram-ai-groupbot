# Contributing

Bug reports, fixes and small features are welcome. For anything large, open an
issue first: this is a personal bot that is shared, and some things are left out
on purpose. `CLAUDE.md` and the files in `.claude/rules/` say why most things are the
way they are, and
`IDEAS.md` lists what was considered and dropped.

## Making a change

You need [uv](https://docs.astral.sh/uv/) and `make`. No keys are needed: the
tests never touch the network.

```bash
make install
make check RUNNER=uv   # lint, types and tests, the same as CI
```

- Keep a pull request to one change, with a test for it.
- A change to the database needs an Alembic migration: people's history has to
  survive an upgrade.
- Never commit a key, a chat ID, a real person's name or handle, or a real
  message, in tests and examples too. Invent them.

## What happens to a pull request

CI runs the checks, and a first-time contributor's run waits for approval. The
maintainer reads every change before merging it. The bot is run and developed
from a private copy, which merged changes are brought into and which is published
here, so most commits here are whole releases. A merged pull request keeps its
author.

By contributing you agree that your work is under the [MIT licence](LICENSE).
