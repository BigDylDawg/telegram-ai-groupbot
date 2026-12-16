"""Hard limits of the OpenRouter API.

These are not tuning knobs. Each one was measured by `scripts/probe.py` against
the live API, and the probe re-asserts them on every run. Changing a value here
without a probe run that justifies it will break the bot in a way the type
checker cannot catch.
"""

from __future__ import annotations

from gptbot.llm.providers import is_claude

# OpenRouter rejects a `models` array longer than this with HTTP 400:
# "'models' array must have 3 items or fewer." The boundary was pinned exactly
# (three accepted, four rejected), so a chain longer than the cap must be
# walked in batches rather than sent as one request.
MODELS_ARRAY_CAP = 3

# Reasoning tokens are spent before content on the primary model, and reasoning
# cannot be disabled. Below roughly this budget the response comes back with
# content null and finish_reason "length": an empty answer rather than a short
# one. See PROJECT_PLAN.md 1.2.
MAX_TOKENS_FLOOR = 600


def batch_models(chain: list[str], cap: int = MODELS_ARRAY_CAP) -> list[list[str]]:
    """Split a model chain into request-sized batches.

    Derived from the cap rather than hardcoded, so raising the cap after a
    probe run needs no change here.

    A Claude entry is always a batch of its own. The Claude API has no models
    array, so one inside an OpenRouter batch would be sent to OpenRouter by a
    name it does not know. The OpenRouter entries around it batch as before,
    order kept.
    """
    if cap < 1:
        raise ValueError(f"cap must be at least 1, got {cap}")
    batches: list[list[str]] = []
    run: list[str] = []
    for model in chain:
        if is_claude(model):
            if run:
                batches += [run[i : i + cap] for i in range(0, len(run), cap)]
                run = []
            batches.append([model])
        else:
            run.append(model)
    batches += [run[i : i + cap] for i in range(0, len(run), cap)]
    return batches
