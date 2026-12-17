# Development tasks.
#
# uv is fast to iterate against, Docker matches the image the bot actually ships in.
#
#   make test RUNNER=uv       # fast, local
#   make test RUNNER=docker   # against the shipping image
#
# It is uv or Docker, nothing else: the project does not use pip.
#
# The docker default is not ceremony. The dev image runs with --env-file .env,
# so it catches configuration bugs that a bare local run cannot see. One such
# bug (settings that parse locally but crash on a real environment variable)
# reached main before this default was flipped.

DEV_IMAGE := gptbot-dev
RUNNER ?= docker

ifeq ($(filter $(RUNNER),docker uv),)
$(error RUNNER must be docker or uv, got "$(RUNNER)")
endif

ifeq ($(RUNNER),uv)
RUN_DEV := uv run
RUN_BAKED := uv run
RUN_PROBE := uv run
RUN_REVISION := uv run
DEV_IMAGE_DEP :=
else
RUN_DEV := docker run --rm --env-file .env -v $(CURDIR)/src:/app/src -v $(CURDIR)/tests:/app/tests -v $(CURDIR)/scripts:/app/scripts $(DEV_IMAGE)
RUN_BAKED := docker run --rm --env-file .env $(DEV_IMAGE)
# Like RUN_BAKED (no source mounts, so the shipping image is what runs) except
# that probe_results.json is bind mounted back out. Without it the probe writes
# its record inside the container and --rm discards it, leaving a stale file on
# disk that reads as a fresh result.
RUN_PROBE := docker run --rm --env-file .env -v $(CURDIR)/probe_results.json:/app/probe_results.json $(DEV_IMAGE)
# The new file has to land in the checkout, owned by whoever asked for it. No
# .env: the database it compares against is a throwaway (scripts/revision.sh).
RUN_REVISION := docker run --rm --user $(shell id -u):$(shell id -g) -v $(CURDIR)/src:/app/src:ro -v $(CURDIR)/scripts:/app/scripts:ro -v $(CURDIR)/migrations:/app/migrations $(DEV_IMAGE)
DEV_IMAGE_DEP := dev-image
endif

.PHONY: help install import-archive dev-image build run deploy savelogs probe test lint fmt typecheck migrate revision check publish pull-public clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## Sync the local virtualenv from pyproject.toml
	uv sync --extra dev

dev-image: ## Build the image that carries pytest, ruff, and mypy
	docker build --target dev -t $(DEV_IMAGE) .

build: ## Build the runtime image
	docker compose build

run: ## Start the bot with docker compose
	scripts/savelogs.sh
	docker compose up -d
	docker compose logs -f

# Recreating the container throws its log away, so the log is saved first.
deploy: ## Save the log, then rebuild and recreate the bot
	scripts/savelogs.sh
	docker compose up -d --build

savelogs: ## Save the running container's log to backups/logs
	scripts/savelogs.sh

probe: $(DEV_IMAGE_DEP) ## Re-verify every live API finding, writes probe_results.json
	@touch probe_results.json  # the bind mount below needs the file to exist
	$(RUN_PROBE) python scripts/probe.py $(if $(ONLY),--only $(ONLY))

test: $(DEV_IMAGE_DEP) ## Run the test suite. Single test: make test K=rate_limited
	$(RUN_DEV) pytest $(if $(K),-k "$(K)",)

lint: $(DEV_IMAGE_DEP) ## Check formatting and lint rules
	$(RUN_DEV) ruff check src tests scripts
	$(RUN_DEV) ruff format --check src tests scripts

fmt: $(DEV_IMAGE_DEP) ## Apply formatting and autofixable lint rules
	$(RUN_DEV) ruff format src tests scripts
	$(RUN_DEV) ruff check --fix src tests scripts

typecheck: $(DEV_IMAGE_DEP) ## Run mypy in strict mode
	$(RUN_DEV) mypy

migrate: ## Apply database migrations inside the running container
	docker compose exec gptbot alembic upgrade head

revision: $(DEV_IMAGE_DEP) ## Autogenerate a migration, for example: make revision M="add usage"
	$(RUN_REVISION) scripts/revision.sh "$(M)"

health: ## Show the running bot's health JSON
	@docker compose exec -T gptbot python -c \
		"import os,urllib.request;print(urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('HEALTH_PORT','8080')+'/',timeout=5).read().decode())"

logs: ## Follow the logs
	docker compose logs -f

import-archive: ## Load a Telegram export into a group's kept history. FILE=result.zip, DRY=1 only counts, SKIP=id,id
	python3 scripts/import_archive.py "$(FILE)" $(if $(DRY),--dry) $(if $(SKIP),--skip "$(SKIP)")

logreview: ## Summarise the logs. make logreview SINCE=24h
	scripts/logreview.sh $(or $(SINCE),24h)

backup: ## Snapshot the database. make backup DEST=./backups
	scripts/backup.sh $(or $(DEST),./backups)

backup-schedule: ## Install the daily backup cron job (safe to re-run)
	scripts/schedule-backup.sh

check: lint typecheck test ## Lint, typecheck and tests

publish: ## Copy this repo to the public one, after a privacy check. DRY=1 only shows it
	python3 scripts/publish.py publish $(if $(DRY),--dry) $(if $(M),--message "$(M)")

pull-public: ## Bring pull requests merged on the public repo into this one
	python3 scripts/publish.py pull

clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
