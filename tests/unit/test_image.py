"""Pictures: reading the model's request, the notes it is given, and the /images call.

respx only. The response shape is the one scripts/probe.py recorded on
2026-10-06: `data` holding one `b64_json` and its `media_type`, and `usage`
with the tokens and the cost beside it.
"""

from __future__ import annotations

import base64
import json

import httpx
import pytest
import respx

from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.errors import LLMBadRequest, LLMError
from gptbot.llm.image import (
    ASPECT_RATIOS,
    IMAGE_TOOL,
    IMAGE_TOOL_NAME,
    MAX_PROMPT_CHARS,
    RESOLUTION,
    SENT_MARKER,
    GeneratedImage,
    ImageGeneration,
    ImageRequest,
    failed_block,
    image_request,
    made_block,
    reference_from,
    sent_note,
    withheld_block,
)
from gptbot.llm.search import ToolCall

IMAGES = f"{BASE_URL}/images"
DRAWING = ImageGeneration(model="draw/model")
PICTURE = b"\xff\xd8\xff\xe0 a jpeg, honestly"


def drawn(cost: float = 0.035658, picture: bytes = PICTURE) -> httpx.Response:
    """As the probe recorded it for a 1K image."""
    return httpx.Response(
        200,
        json={
            "created": 1791300900,
            "data": [{"b64_json": base64.b64encode(picture).decode(), "media_type": "image/jpeg"}],
            "usage": {
                "prompt_tokens": 17,
                "completion_tokens": 1391,
                "total_tokens": 1408,
                "cost": cost,
            },
        },
    )


def call(arguments: object, name: str = IMAGE_TOOL_NAME) -> ToolCall:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ToolCall(id="call_1", name=name, arguments=raw)


class TestWhatTheModelAskedFor:
    def test_its_prompt_and_shape(self) -> None:
        asked = image_request([call({"prompt": "a cat", "aspect_ratio": "16:9"})])

        assert asked == ImageRequest(prompt="a cat", aspect_ratio="16:9")

    def test_square_unless_it_asked_for_an_offered_shape(self) -> None:
        assert image_request([call({"prompt": "a cat"})]) == ImageRequest("a cat", "1:1")
        odd = image_request([call({"prompt": "a cat", "aspect_ratio": "7:3"})])
        assert odd is not None and odd.aspect_ratio == "1:1"

    @pytest.mark.parametrize("arguments", ["{not json", "", json.dumps({"prompt": "  "}), "[]"])
    def test_arguments_that_say_nothing_give_an_empty_prompt(self, arguments: str) -> None:
        """Never the user's turn: as built it carries far more than they asked for."""
        asked = image_request([call(arguments)])

        assert asked is not None and asked.prompt == ""

    def test_a_runaway_prompt_is_clipped(self) -> None:
        asked = image_request([call({"prompt": "x" * (MAX_PROMPT_CHARS + 50)})])

        assert asked is not None and len(asked.prompt) == MAX_PROMPT_CHARS

    def test_the_first_drawing_call_wins_and_other_calls_are_ignored(self) -> None:
        calls = [
            call({"query": "news"}, name="web_search"),
            call({"prompt": "first"}),
            call({"prompt": "second"}),
        ]

        asked = image_request(calls)

        assert asked is not None and asked.prompt == "first"

    def test_no_drawing_call_is_no_request(self) -> None:
        assert image_request([call({"query": "news"}, name="web_search")]) is None


class TestThePictureToEdit:
    def test_the_photo_in_the_newest_user_turn(self) -> None:
        url = "data:image/jpeg;base64,AAA"
        messages = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "make it purple"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            },
        ]

        assert reference_from(messages) == url

    def test_none_when_the_newest_turn_has_no_photo(self) -> None:
        older = {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}}],
        }
        messages = [older, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "x"}]

        assert reference_from(messages) is None

    def test_only_a_data_url_is_ever_passed_on(self) -> None:
        linked = {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        }

        assert reference_from([linked]) is None


class TestWhatTheModelIsTold:
    @pytest.mark.parametrize(
        "block",
        [
            made_block(),
            failed_block(),
            withheld_block("limit"),
            withheld_block("budget"),
            withheld_block("funds"),
        ],
    )
    def test_no_note_names_a_provider_a_model_or_a_url(self, block: str) -> None:
        """Whatever a note says, the model repeats to the chat (CLAUDE.md hard rule 2)."""
        lowered = block.lower()
        for leak in ("http", "openrouter", "google", "gemini", "banana", "draw/model", "error"):
            assert leak not in lowered, (leak, block)

    @pytest.mark.parametrize(
        "block",
        [
            failed_block(),
            withheld_block("limit"),
            withheld_block("budget"),
            withheld_block("funds"),
        ],
    )
    def test_every_note_without_a_picture_says_none_was_sent(self, block: str) -> None:
        assert "No picture was sent" in block
        assert "do not describe one as if it had been made" in block

    def test_the_two_reasons_for_withholding_read_differently(self) -> None:
        assert "today" in withheld_block("limit")
        assert "monthly" in withheld_block("budget")

    def test_the_stored_note_keeps_the_prompt_and_never_the_picture(self) -> None:
        image = GeneratedImage(data=PICTURE, media_type="image/jpeg", model="m", prompt="a cat")

        assert sent_note(image) == f"{SENT_MARKER} a cat]"


class TestTheFunction:
    def test_its_shapes_are_the_ones_offered(self) -> None:
        parameters = IMAGE_TOOL["function"]["parameters"]
        assert parameters["properties"]["aspect_ratio"]["enum"] == list(ASPECT_RATIOS)
        assert parameters["required"] == ["prompt"]
        assert IMAGE_TOOL["function"]["name"] == IMAGE_TOOL_NAME

    def test_the_probe_offers_the_same_function(self) -> None:
        """The probe keeps its own copy; a drift would measure a different tool."""
        from tests.unit.test_probe_env import load_probe

        assert load_probe().IMAGE_TOOL == IMAGE_TOOL


class TestTheRequest:
    @respx.mock
    async def test_one_1k_picture_is_asked_for_and_read_back(self) -> None:
        route = respx.post(IMAGES).mock(return_value=drawn())
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        image = await client.generate_image(DRAWING, ImageRequest("a cat", "16:9"))

        assert json.loads(route.calls.last.request.content) == {
            "model": "draw/model",
            "prompt": "a cat",
            "resolution": RESOLUTION,
            "aspect_ratio": "16:9",
            "n": 1,
        }
        assert image.data == PICTURE
        assert image.media_type == "image/jpeg"
        assert (image.model, image.prompt) == ("draw/model", "a cat")
        assert (image.prompt_tokens, image.completion_tokens) == (17, 1391)
        assert image.cost == pytest.approx(0.035658)
        assert image.edited is False

    @respx.mock
    async def test_a_photo_goes_along_as_the_picture_to_edit(self) -> None:
        route = respx.post(IMAGES).mock(return_value=drawn())
        client = OpenRouterClient("k", client=httpx.AsyncClient())
        url = "data:image/jpeg;base64,AAA"

        image = await client.generate_image(DRAWING, ImageRequest("purple"), reference=url)

        assert json.loads(route.calls.last.request.content)["input_references"] == [
            {"type": "image_url", "image_url": {"url": url}}
        ]
        assert image.edited is True

    @respx.mock
    async def test_a_bad_request_is_typed(self) -> None:
        respx.post(IMAGES).mock(
            return_value=httpx.Response(400, json={"error": {"message": "bad", "code": 400}})
        )
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMBadRequest):
            await client.generate_image(DRAWING, ImageRequest("a cat"))

    @respx.mock
    async def test_an_error_inside_a_200_is_still_an_error(self) -> None:
        respx.post(IMAGES).mock(
            return_value=httpx.Response(200, json={"error": {"message": "no", "code": 502}})
        )
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMError):
            await client.generate_image(DRAWING, ImageRequest("a cat"))

    @pytest.mark.parametrize(
        "body",
        [
            {"data": []},
            {"data": [{"media_type": "image/png"}]},
            {"data": [{"b64_json": "not base64 at all!!", "media_type": "image/png"}]},
            ["not", "an", "object"],
        ],
    )
    @respx.mock
    async def test_no_readable_picture_is_a_failure_not_an_empty_one(self, body: object) -> None:
        respx.post(IMAGES).mock(return_value=httpx.Response(200, json=body))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMError):
            await client.generate_image(DRAWING, ImageRequest("a cat"))

    @respx.mock
    async def test_a_timeout_is_typed(self) -> None:
        respx.post(IMAGES).mock(side_effect=httpx.ReadTimeout("slow"))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMError, match="timed out"):
            await client.generate_image(DRAWING, ImageRequest("a cat"))
