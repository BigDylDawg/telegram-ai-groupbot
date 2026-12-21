---
paths:
  - "src/gptbot/llm/{image,drawing,markup}.py"
  - "src/gptbot/core/markup.py"
  - "src/gptbot/handlers/drawing.py"
  - "tests/unit/test_{image,image_chain,image_handler,drawing,markup,vision_chain}.py"
---

# Pictures: seeing, making, drawing and marking

## Seeing

- **Filter the chain before sending an image.** Most models return a hard 400.
  `Settings.vision_chain` is the filtered list and `ModelChain.restricted_to`
  applies it, returning a new chain. `make probe` verifies the list.

## Made by the image model (`llm/image.py`)

- `LLM_IMAGE_MODEL` names one paid model, called through `/images`, never the
  chain: no free OpenRouter model can output an image. By the owner's choice there
  is no fallback image model, so a failed picture is answered in words. Empty, the
  default, means no pictures unless Claude draws.
- `generate_image` is offered beside `web_search`, on the same attempts and always
  after it, for the cache. The bot draws at 1K, the chain yields `ImageReady` so
  the photo goes out before any text, and the answer is asked for with a note on
  the turn and no tool, lean (`ModelChain._lean`).
- One function per turn, the first called, except that `set_reminder` wins over
  the rest. A history search is a look-up and does not count.
- **Withheld, not withdrawn.** Past `LLM_IMAGE_DAILY_CAP` (per chat, per UTC day,
  from `usage` rows of kind `image`) or the budget the function stays offered,
  nothing is drawn, and the model is told why. Withdrawn, a model with pictures in
  its history could describe one it never made.
- A note to the model never carries error text, which it would repeat. A call with
  no usable prompt draws nothing: the user's turn carries names and chatter, so it
  is never the fallback.
- A picture's cost is its own `usage` row, written before the photo is sent so one
  Telegram refuses still counts, never inside the reply's `cost_usd`.
- History keeps `[picture sent: <prompt>]` before the answer, never the picture.
  The system prompt tells the model never to write that line itself.
- A photo in the turn is the picture to edit: one attached, or an image the
  message replies to, whoever posted it (`handlers/chat.py::replied_file`, logged
  `replied_image_used`). The owner widened that knowing it lets anyone addressing
  the bot send a member's photo to the model.
- A chime offers no tools, so it never draws. `/help` mentions pictures only while
  they are on. A 1K picture costs $0.036 to $0.068 and takes 10 to 13 seconds by
  model: read a new one's from `image_generated`.

## Drawn by Claude, with code (PROJECT_PLAN.md 5.31, `LLM_DRAWING_MODEL`)

- Off by default. Only for what the image model cannot be paid for:
  `ModelChain._drawn_by_code` takes over where the answer was
  `withheld_block("funds")` or `"budget"`, or where no image model is set. Never
  past the daily pictures, for a photo to change, while the credit wall stands, or
  for any other failure. The `generate_image` function's bytes do not change.
- An SVG page photographed by the browser in Anthropic's sandbox, as a request of
  its own: only the prompt the model wrote goes in, and model and effort come from
  configuration, not the chat's pin or `/effort`. 59 to 186 seconds and $0.17 to
  $0.46 on Opus 5.5 at medium, 123 to 217 and $0.34 to $0.61 on 5.6; low was half
  that on 5.5 and visibly worse.
- `drawing.MAX_TOKENS` (32,000) holds the thinking too, and one that stops there is
  billed with no picture. A new model can think more at the same effort: draw a
  detailed scene on it first, and keep the timeout long enough to spend it all.
- It runs as a task, one per chat, and nothing about it is said before the reply
  is sent and stored (`Order.answered`). The stored question says what became of
  it (`NOTES`), or the next message would ask again.
- A row of kind `drawing` is written with or without a picture, because one that
  comes to nothing is billed, and `LLM_DRAWING_DAILY_CAP` counts those.
- The instructions say never to open the PNG: the sandbox returns it as text, and
  one look cost $0.92. A reply to a drawing edits its program through the sandbox
  (`files.md`). A deploy ends one in flight, marked not drawn.
- Never run a model's Blender or other drawing code on this host.

## Marked on a photo (PROJECT_PLAN.md 5.36, `MARK_PHOTOS`)

- Off by default. Claude says where, the bot draws, from checked numbers, on this
  host (`llm/markup.py`, `core/markup.py`). Never in the sandbox, which would keep
  a member's photo 30 days. That is not the model's code running here, and must
  not become so.
- `mark_photo` is offered to Claude entries only, bare, after every other function
  and whether or not there is a photo, so the cached tool list holds still.
- The box comes in pixels of the photo as the model saw it (`seen_size`: 4.7 and
  later see 2,576 pixels, 4.5 and 4.6 see 1,568). Never ask for fractions.
- The call carries the reply, so a marked photo ends the turn
  (`_ToolOutcome.said`). It writes no `image` row, which would use up one of the
  day's pictures. Logged `photo_marked`, counts only.
