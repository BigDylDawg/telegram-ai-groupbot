---
paths:
  - "src/gptbot/core/{pdf,pdf_worker,albums,attachments}.py"
  - "src/gptbot/llm/{documents,workspace}.py"
  - "src/gptbot/db/workspaces.py"
  - "src/gptbot/chat/unsent.py"
  - "tests/unit/test_{pdf,documents,albums,attachments,workspace,code_files}.py"
---

# Files: PDFs, albums, and Claude's sandbox

Also read this before changing `_sandbox`, `_send_files`, `_workspace_for` or
`replied_file` in `handlers/chat.py`.

## PDFs (PROJECT_PLAN.md 5.16)

- The turn always carries the extracted text. A PDF of up to
  `MAX_DOCUMENT_PAGES` (50, the owner's cap) and 15 MB also rides as a `file`
  part, which `ModelChain._shown_to` keeps on an attempt whose every model is
  Claude or lists file input (`Catalogue.file_models`) and swaps for `UNSEEN_NOTE`
  on any other. A scan is refused only when no model in the chain can see it.
- OpenRouter's engine is pinned to `native`, since its default falls back to paid
  OCR, and a request carrying a file sends no flex order (18s and 71s against
  3.8s). History keeps the text, never the file.
- **No PDF is opened inside the bot** (`core/pdf.py`, `core/pdf_worker.py`). pypdf
  has a long run of advisories for files that loop for ever or fill the memory.
  Each file, attached or linked, goes to a process with 20 seconds, 512 MB and
  none of the bot's environment, killed when the turn ends however it ends. Never a
  thread, which cannot be stopped. It stops reading at the text that is kept. Call
  `pdf.read`, never pypdf, from anywhere else.

## An album is one message (PROJECT_PLAN.md 5.32, `core/albums.py`)

- Telegram sends an update per photo, the caption on one. `Albums.gather` waits
  for a second with nothing new (five at most), reads the siblings from PTB's
  `update_queue` and puts the queue back exactly as it was, with no await between.
  Each is dropped at its own turn (`album_item_joined`).
- One reply and one rate-limit token. Each photo follows a `Photo N:` label; the
  first is what `reference_from` hands the image model, so a replied photo goes
  first and keeps its number. A single photo is sent byte for byte as it was.
- Pictures only: a PDF in an album is its own message, and a video is said to be
  unwatchable.
- A reply to a photo opens its whole album only when that album was sent to the
  bot in the last day: references in memory, never the pictures, gone on a
  restart, `/reset`, and the sender's `/forgetme` or `/optout`. One nobody sent to the
  bot is remembered for a minute, only so a caption on a later photo finds the earlier
  ones. Widening that is the owner's decision.

## Files the bot is sent, and replies to files

- **A reply to anyone's file opens it** (`chat.replied_file`, the owner's choice,
  logged `replied_file_used`), unless the sandbox the reply names holds it
  already. One that cannot be read is a note on the turn, never a refusal. Its
  text is stored once. An upload is recorded as its sender's too, for their
  `/forgetme`. Someone opted out has only images read.

## Files out of code execution (PROJECT_PLAN.md 5.11, `LLM_CODE_EXECUTION`)

- `code_execution_20260521` rides a Claude turn that offers a function other than
  the bare ones, never beside structured output. File IDs come back on
  `Completion.files` and `StreamFinished.files`, read from
  `code_execution_tool_result` as well as the documented bash shape.
- **Deleting is never tied to sending.** The client notes every file as it lands
  (`ModelChain.recording_files`), and the handler's `_sandbox` deletes them all in
  a `finally`, or a refusal, a cut stream or a fifth file leaves one in the store
  for good.
- The turn is written first, then at most `MAX_FILES` go out, the newest of each
  name. All are downloaded before any is sent. Two or more of a kind go as one
  album (`_send_files`), photos and documents apart, the kind written first going
  first and the caption on the first item that lands. An album over 50 MB goes one
  file at a time, an image over 10 MB as a document. Up to `MAX_FILE_BYTES` (50
  MB), with a longer upload timeout over 10 MB.
- `core/reply.py::reply_media_group` waits out slow mode and survives a deleted
  question. An album refused with BadRequest is logged `code_album_refused` and
  sent one at a time; any other failure is `code_file_failed` and not repeated,
  since a timed-out send may have landed.
- What did not arrive or was left out is said in one message after the rest
  (`chat/unsent.py`), giving no reason but size, and its name is kept with the
  sandbox so "send it again" finds it.
- A reply that is only a file is an answer, not an `EmptyCompletion`: retried, the
  code would run again. Stored as `[file sent]`, or `[file could not be sent]`,
  which the system prompt tells the model never to write. Nothing else about a
  file is stored in the conversation.
- A resumed `pause_turn` names its container so the code keeps its sandbox, and
  passages either side of a server tool get a paragraph break (`_passages`).

## Coming back to a sandbox (PROJECT_PLAN.md 5.29, `llm/workspace.py`)

- `workspace_files` says where each file is, never its contents.
  `_workspace_for` finds the sandbox by the replied message for anyone in the
  chat, else the asker's own newest of the last 24 hours, so nobody's turn opens
  on somebody else's files.
- The chain view `in_workspace` sends it as `container`, only to a Claude request
  carrying a usable code tool (`ClaudeClient._sandboxed`). The same test decides an
  upload: a `container_upload` without that tool is a 400, so it is swapped for
  `UNOPENED_NOTE`, as for every OpenRouter attempt.
- The turn is led by Claude for a reply to the file and for ten minutes after it
  (`WORKSPACE_LEADS`), unless a model was pinned or named; for a file only code can
  open, over a pin too.
- The note naming the files is for Claude alone and never stored. It names the
  folders and says to rerun the script, or models run `find /` first.
- `workspace.CODE_RULE`, after the system prompt and cached, tells every request
  carrying the code tool never to open a picture: `view` returns it as base64
  text, about 1.3 tokens a byte, read again at every later step.
  `claude_code_ran` logs results by tool and size (`view:image` is one opened).
- **A sandbox that is gone is not an error:** the request succeeds and every
  command in it fails. `Workspace.lost` is read from the results and its rows
  dropped, or every later turn would say Python is broken.
- An upload is deleted from the store with the turn's other files, but the sandbox
  keeps its copy up to 30 days and nothing can delete it. `/reset`, `/forgetme` and
  `/optout` only forget its ID, for everyone with a file in it, and `/help` says
  so. `expires_at` is a rolling hour or so, not the 30 days: do not filter on it.
- What code reads from a file reaches the model without `defuse`.
