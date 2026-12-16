"""The picture round trip through the chain: the model asks, the bot draws, the model answers.

respx only, in the shapes scripts/probe.py recorded on 2026-10-06: the call
arrives as tool_calls fragments with no content, the picture is a buffered
request to /images, and the answer is asked for with a note on the current
user turn and nothing offered.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.image import (
    IMAGE_TOOL,
    ImageGeneration,
    ImageReady,
    Withheld,
    failed_block,
    made_block,
    withheld_block,
)
from gptbot.llm.search import SEARCH_TOOL, WebSearch
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit.test_image import PICTURE, drawn
from tests.unit.test_search_chain import (
    CHAIN,
    ENDPOINT,
    answer,
    asks_to_search,
    body_of,
    data,
    last_turn,
    no_sleep,
    search_found,
    sse,
)

IMAGES = f"{BASE_URL}/images"
DRAWING = ImageGeneration(model="draw/model")
REQUEST = [
    {"role": "system", "content": "persona"},
    {"role": "user", "content": "draw me a cat in a pirate hat"},
]


def make_chain(
    tool_capable: set[str] | None = None,
    *,
    search: bool = False,
    withheld: Withheld | None = None,
) -> ModelChain:
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
    )
    capable = frozenset(tool_capable or {"tools/primary"})
    if search:
        chain = chain.with_search(WebSearch(), capable)
    return chain.with_images(DRAWING, capable, withheld=withheld)


def calls(*called: tuple[str, dict[str, Any]], cost: float = 0.0018) -> httpx.Response:
    """As Gemini streamed it: call fragments, finish_reason tool_calls, no content."""
    fragments = [
        {
            "index": index,
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        for index, (name, arguments) in enumerate(called)
    ]
    return sse(
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {"role": "assistant", "tool_calls": fragments}}],
            }
        ),
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 1301, "completion_tokens": 230, "cost": cost},
            }
        ),
        "data: [DONE]",
    )


def asks_to_draw(prompt: str = "A cat in a pirate hat", ratio: str = "1:1") -> httpx.Response:
    return calls(("generate_image", {"prompt": prompt, "aspect_ratio": ratio}))


async def drain(chain: ModelChain, messages: list[dict[str, Any]] | None = None) -> list[object]:
    return [event async for event in chain.stream(messages or REQUEST)]


def ready(events: list[object]) -> list[ImageReady]:
    return [event for event in events if isinstance(event, ImageReady)]


def finished(events: list[object]) -> StreamFinished:
    return next(event for event in events if isinstance(event, StreamFinished))


class TestWhatIsOffered:
    @respx.mock
    async def test_a_tool_capable_primary_is_offered_the_function(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain())

        assert body_of(route.calls.last)["tools"] == [IMAGE_TOOL]

    @respx.mock
    async def test_search_and_pictures_together_always_in_that_order(self) -> None:
        """The list rides at the front of the request: a shifting order misses the cache."""
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain(search=True))

        assert body_of(route.calls.last)["tools"] == [SEARCH_TOOL, IMAGE_TOOL]

    @respx.mock
    async def test_a_primary_that_cannot_call_tools_is_offered_nothing(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain({"some/other"}))

        assert "tools" not in body_of(route.calls.last)

    @respx.mock
    async def test_withheld_it_is_still_offered(self) -> None:
        """So the model can say why, rather than claim it cannot draw."""
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain(withheld="limit"))

        assert body_of(route.calls.last)["tools"] == [IMAGE_TOOL]

    @respx.mock
    async def test_a_view_of_the_chain_keeps_pictures_on(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer(model="free/one"))

        await drain(make_chain({"free/one", "free/two"}).led_by("free/one"))

        assert body_of(route.calls.last)["tools"] == [IMAGE_TOOL]


class TestTheRoundTrip:
    @respx.mock
    async def test_ask_then_draw_then_answer(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_to_draw("A cat in a pirate hat", "16:9"), answer("Ahoy!")]
        images = respx.post(IMAGES).mock(return_value=drawn())

        await drain(make_chain())

        assert json.loads(images.calls.last.request.content) == {
            "model": "draw/model",
            "prompt": "A cat in a pirate hat",
            "resolution": "1K",
            "aspect_ratio": "16:9",
            "n": 1,
        }
        asked, answered = (body_of(call) for call in chat.calls)
        assert asked["tools"] == [IMAGE_TOOL]
        assert "tools" not in answered
        turn = last_turn(chat.calls[1])
        assert turn["content"] == f"draw me a cat in a pirate hat\n\n{made_block()}"
        messages = answered["messages"]
        assert isinstance(messages, list)
        assert all(message["role"] != "tool" for message in messages)

    @respx.mock
    async def test_the_answer_resends_only_recent_history_and_no_background(self) -> None:
        """The asking request carried the whole window; the answer is a line about a picture."""
        history: list[dict[str, Any]] = []
        for n in range(60):
            history.append({"role": "user", "content": f"q{n} " + "x" * 400})
            history.append({"role": "assistant", "content": f"a{n} " + "y" * 400})
        kept = "[Lately in the group]\nchatter"
        current = {"role": "user", "content": f"{kept}\ndraw me a cat in a pirate hat"}
        messages = [{"role": "system", "content": "persona"}, *history, current]
        chain = (
            ModelChain(
                OpenRouterClient("k", client=httpx.AsyncClient()),
                chain=CHAIN,
                max_tokens=2048,
                sleep=no_sleep,
                answer_history_tokens=1000,
            )
            .with_images(DRAWING, frozenset({"tools/primary"}))
            .with_background((kept,))
        )
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_to_draw(), answer("Ahoy!")]
        respx.post(IMAGES).mock(return_value=drawn())

        await drain(chain, messages)

        asked, answered = (body_of(call) for call in chat.calls)
        assert asked["messages"] == messages
        sent = answered["messages"]
        assert isinstance(sent, list)
        middle = sent[1:-1]
        assert 0 < len(middle) < len(history)
        assert middle == history[-len(middle) :]
        assert sent[-1]["content"] == f"draw me a cat in a pirate hat\n\n{made_block()}"

    @respx.mock
    async def test_the_picture_arrives_before_any_text(self) -> None:
        respx.post(ENDPOINT).mock(side_effect=[asks_to_draw(), answer("Ahoy!")])
        respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain())

        kinds = [type(event) for event in events]
        assert kinds[0] is ImageReady
        assert kinds.index(ContentDelta) > 0
        image = ready(events)[0].image
        assert (image.data, image.model, image.prompt) == (
            PICTURE,
            "draw/model",
            "A cat in a pirate hat",
        )

    @respx.mock
    async def test_the_pictures_cost_stays_on_the_picture(self) -> None:
        """Recorded under its own kind, which the day's cap counts: never twice."""
        respx.post(ENDPOINT).mock(side_effect=[asks_to_draw(), answer(cost=0.004)])
        respx.post(IMAGES).mock(return_value=drawn(cost=0.0357))

        events = await drain(make_chain())

        tokens = finished(events).tokens
        assert tokens is not None
        assert tokens.cost == pytest.approx(0.0018 + 0.004)
        assert ready(events)[0].image.cost == pytest.approx(0.0357)

    @respx.mock
    async def test_a_photo_in_the_turn_goes_along_to_be_edited(self) -> None:
        url = "data:image/jpeg;base64,AAA"
        with_photo = [
            {"role": "system", "content": "persona"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "make this a watercolour"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            },
        ]
        respx.post(ENDPOINT).mock(side_effect=[asks_to_draw("a watercolour"), answer()])
        images = respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain(), with_photo)

        sent = json.loads(images.calls.last.request.content)
        assert sent["input_references"] == [{"type": "image_url", "image_url": {"url": url}}]
        assert ready(events)[0].image.edited is True


class TestNoPicture:
    @respx.mock
    async def test_a_failed_picture_is_still_answered_and_told_to_say_so(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_to_draw(), answer("I could not draw that.")]
        respx.post(IMAGES).mock(
            return_value=httpx.Response(
                502, json={"error": {"message": "Provider returned error", "code": 502}}
            )
        )

        events = await drain(make_chain())

        assert ready(events) == []
        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["I could not draw that."]
        assert last_turn(chat.calls[1])["content"].endswith(failed_block())
        assert "Provider returned error" not in json.dumps(body_of(chat.calls[1]))

    @pytest.mark.parametrize("reason", ["limit", "budget"])
    @respx.mock
    async def test_withheld_nothing_is_drawn_and_the_model_is_told_why(
        self, reason: Withheld
    ) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_to_draw(), answer("No more today.")]
        images = respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain(withheld=reason))

        assert not images.called
        assert ready(events) == []
        assert last_turn(chat.calls[1])["content"].endswith(withheld_block(reason))

    @respx.mock
    async def test_a_call_with_no_usable_prompt_draws_nothing_and_is_answered(self) -> None:
        """Never the user's turn as the prompt: it carries the date, names and chatter."""
        chat = respx.post(ENDPOINT)
        chat.side_effect = [calls(("generate_image", {"aspect_ratio": "1:1"})), answer("Sorry.")]
        images = respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain())

        assert not images.called
        assert ready(events) == []
        assert last_turn(chat.calls[1])["content"].endswith(failed_block())

    @respx.mock
    async def test_a_call_to_a_function_not_offered_draws_nothing(self) -> None:
        """A chain with pictures off ignores a generate_image call it never offered."""
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            sleep=no_sleep,
        )
        respx.post(ENDPOINT).mock(return_value=asks_to_draw())
        images = respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(chain)

        assert not images.called
        assert finished(events).tool_calls


class TestOneFunctionPerTurn:
    @respx.mock
    async def test_the_first_call_wins_across_functions(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [
            calls(("web_search", {"query": "pirates"}), ("generate_image", {"prompt": "a cat"})),
            search_found(),
            answer(),
        ]
        images = respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain(search=True))

        assert not images.called
        assert ready(events) == []
        assert body_of(chat.calls[1])["plugins"]

    @respx.mock
    async def test_a_drawing_call_first_draws_and_searches_nothing(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [
            calls(("generate_image", {"prompt": "a cat"}), ("web_search", {"query": "pirates"})),
            answer(),
        ]
        respx.post(IMAGES).mock(return_value=drawn())

        events = await drain(make_chain(search=True))

        assert len(ready(events)) == 1
        assert len(chat.calls) == 2

    @respx.mock
    async def test_search_alone_still_works_with_pictures_on(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_to_search(), search_found(), answer()]

        events = await drain(make_chain(search=True))

        assert ready(events) == []
        assert finished(events).citations


class TestTheBufferedPath:
    @respx.mock
    async def test_the_picture_rides_on_the_completion(self) -> None:
        chat = respx.post(ENDPOINT)
        chat.side_effect = [
            httpx.Response(
                200,
                json={
                    "model": "tools/primary",
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "generate_image",
                                            "arguments": json.dumps({"prompt": "a cat"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 1301, "completion_tokens": 230, "cost": 0.0018},
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": "tools/primary",
                    "choices": [{"message": {"content": "Ahoy!"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1400, "completion_tokens": 20, "cost": 0.002},
                },
            ),
        ]
        respx.post(IMAGES).mock(return_value=drawn(cost=0.0357))

        completion = await make_chain().complete(REQUEST)

        assert completion.text == "Ahoy!"
        assert completion.image is not None and completion.image.data == PICTURE
        assert completion.cost == pytest.approx(0.0018 + 0.002)
        assert "tools" not in body_of(chat.calls[1])
