# Changelog

All notable changes to AI-llm-Engine. Dates are 2026. Russian version: [CHANGELOG.ru.md](CHANGELOG.ru.md).

## Unreleased

### Added
- **Uninterrupted Auto mode & sticky command confirmation:** `auto` mode now runs continuously without stopping at
  an artificial step limit, automatically recovers from repeated-call or failure stalls (including narration-only or
  code-fence pauses), and waits indefinitely for dangerous command confirmations with SSE keepalives and a sticky
  confirmation bar directly above the composer.
- **Automatic SSD context cleanup on Clear/Delete chat:** added `Clear chat` menu actions and `POST /api/context/clear`
  so clearing or deleting a chat immediately deletes `.llm/context/<chat_id>.json` from disk.
- **Quick slash commands (`/`) and `@` file attachment picker:** typing `/` opens an interactive command palette
  (`/compact`, `/clear`, `/new`, `/auto`, `/plan`, `/manual`, `/web`, `/effort`, `/retry`, `/stop`, `/skills`, `/help`),
  and typing `@` opens project file autocomplete with ↑↓ / Tab / Enter / Esc navigation to attach files right from
  the composer.
- **Live model activity status & generation speed in LLM Editor:** while the assistant is working, the chat shows what
  the model is actually doing — prompt prefill percentage, token progress and bar, thinking, active tool name,
  live generation speed (`tok/s`), or waiting for approval — with an elapsed timer, instead of a silent spinner, and
  records final speed (`tok/s` and token count) on completed assistant replies.
- **Model-switch divider in chat:** switching models (from the editor, LLMBar or CLI) inserts a subtle wavy
  `Switched to <model>` divider in the conversation and saves it with the chat.
- **Unified chat history across Editor, CLI, Voice and Browser Extension:** all four share `LLMBar/sessions/*.jsonl`
  (the browser assistant syncs via `/v1/assistant/chats*`), so chats started in any of them can be continued, renamed
  and deleted from any other (existing Editor and Voice chats are imported automatically).
- **Plan Mode `.llm/plan.md` memory & clarifying dialog:** Plan Mode analyzes the project first, clarifies details
  via a modal dialog when needed, saves approved plans to `.llm/plan.md` (and reloads them on future turns), and asks
  explicit approval before executing.
- **Direct Effort switcher in the composer, Chat-mode Files/Changes panel toggle, and clickable context compaction:**
  when the loaded MLX or GGUF model supports reasoning/effort, a 1-click *Effort* pill appears directly on the
  composer toolbar (and labeled capsules inside the modes popover) while unsupported models clamp effort off; Chat mode
  lets you hide/show the right sidebar and switch between `Files` and `Changes` without opening an inline code preview;
  and clicking the context-usage ring now reliably compacts even short 1–2 turn chats and clears saved SSD state.
- **Persistent SSD working context across turns & model switches (`.llm/context/`):** saves repaired tool history,
  inspected/edited file lists, and key findings on disk per chat so resuming via `"continue"` or switching models mid-task
  reuses prior findings instead of re-scanning unchanged files from scratch, while deduplicating unchanged `read_file`
  and `search` calls.
- **Queued & forced messages while busy, quick-reply arrow shortcuts, Copy/Reply actions & context menus, collapsible trace trees, `Bash` IN/OUT cards, and floating scroll-to-bottom button:**
  queue follow-up messages (`Queue`, or Enter while busy) or interrupt and send immediately (`Now` ⚡); click
  contextual quick-reply pills (`Continue →`, `Summarize progress →`, `Try another approach →`) when paused or
  stopped after max steps; persistent *Effort* toggle with larger hit targets; one-click Copy/Reply buttons +
  right-click context menus (`Copy` / `Reply` / `Put in input`) on chat messages and errors; long multi-step
  exploration/reasoning runs grouped into one collapsible tree (`AgentTraceGroup`); expandable `Bash` `IN` / `OUT` cards
  (plus clickable `OUT` previews on other tools) showing actual commands and stdout/stderr; and a floating `↓` button
  when scrolled up.
- **In-chat RAM limit expansion:** when a prompt hits the memory guard, the assistant asks directly in chat to raise
  the limit, updates the live engine cap (`POST /v1/memory/limit`) without restarting the model (and saves it to
  `.llm/config.json`), and automatically retries the step.
- **File menu like VS Code's** in the code editor: New Text File (⌘N, an `untitled.txt` in the project), New File…
  (⌃⌥⌘N, any path, folders made), Open… (⌘O: a file — inside the project it opens in a tab, outside its folder
  becomes the project), Open Recent, Save As… (⇧⌘S) and Revert File. New Chat moves to ⌥⌘N. A new file never
  overwrites an existing one.
- **Ternary Bonsai 2.5 27B** (Prism ML) runs in both of its versions. The MLX one
  (`prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit`), which used to be refused as needing its vendor's runtime, now runs
  on the built-in engine with no setting to turn on. The GGUF one (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`) runs on
  the built-in decoder in all three of its formats — `PQ2_0`, `PTQ1_0` and `Q2_0` — with images, and no llama.cpp
  fork. `./llm pull` takes `PQ2_0` and leaves out the variants with a draft head.
- A model whose weights are stored rotated is checked before it starts: if it rotates different weights than the
  engine would, the model list says which one, instead of the model answering nonsense.
- **The code editor's assistant — and the terminal chat, once a project is attached — can check the web page it
  builds.** It starts the dev server, opens the page, clicks and types like a user, takes screenshots it looks at,
  and reports what the page logged: console errors, crashes, failed requests. In the editor this happens in the
  Preview tab, which opens by itself and flashes each click, so you watch the check; the terminal chat uses a hidden
  page. Starting a server asks first, pages outside your Mac ask too, and the servers it starts stop with the editor
  or the chat. The Preview tab also keeps its page when you switch tabs.

### Changed
- **Preview, changes and diffs open as editor tabs.** The Preview page is a tab next to your files (beside the
  chat in the chat layout), not a strip under the editor. The Changes list looks like VS Code's: a new folder is
  listed file by file, each with an icon for its type, its name first and its folder dimmed, and a U / M / D letter;
  a click opens the file's changes as a tab with old and new line numbers, instead of a window over the editor.
- **Auto mode in the code editor runs commands without asking** — every command except the dangerous ones
  (`rm -rf`, `sudo`, `git push`, piping text into a shell…), and it starts dev servers too. It used to ask about any
  command with a pipe or a path, so it differed little from *Edit automatically*. A turn may take 25 steps (was 14).
- **The terminal chat asks less.** Commands that only read — `ls`, `cat`, `grep`, `find`, `git status`, `git diff`,
  `git log` and the like, also piped into each other — run without asking. When it does ask, answer `a` to say yes
  to that kind until the chat ends: file edits, or one program's commands such as `npm test` or `git add`.
  Dangerous commands (`git push`, `rm -rf`, `sudo`) still ask every time. The first question and the chat's opening
  line point to `/auto`, which approves all edits and commands; `/status` shows what is allowed.
- `./llm rm`, `use`, `show` and `run` also take the `org/name` a model was downloaded as
  (`./llm rm prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit`), not only its folder name or list number.

### Fixed
- **Simplified Editor modes and fixed premature stop loops:** merged overlapping *Edit automatically* into *Auto*
  (leaving three clear modes: Manual, Plan, Auto), made the system prompt mode-aware, fixed incremental OpenAI
  `delta.tool_calls` chunk merging, and added automatic recovery when a local model narrates an edit/command
  (e.g. `Перечитаю скрипт:`) and stops without emitting a tool call.
- **The assistant's edits are safer.** A file is no longer overwritten with a placeholder such as
  `// ... rest of the code ...` (the write is refused and the model asked for the complete text); after an edit
  the model sees the changed lines as they now read, and is told at once when the change broke the file's syntax.
  A multi-line edit whose first line was copied with part of its indentation keeps the file's indentation (it
  used to break Python).
- **The assistant no longer loops on an edit it cannot place.** A snippet whose indentation, tabs, trailing spaces,
  line endings or copied line numbers differ from the file is still applied when it matches one place; when it does
  not match, the error shows the file's real lines nearby. The same tool failing on the same file is flagged after
  3 tries and the turn stops after 5, in the code editor and the terminal chat.
- Reading errors say what happened — a folder instead of a file, a path that does not exist, a link that points out
  of the project (common in a firmware's root file system) — instead of showing only the path.
- **Images on MLX models stored in a single file.** A model without a `model.safetensors.index.json` (one
  `model.safetensors`) had its vision tower overlooked, so it answered as text-only; it now reads images.
- **Reliable code exploration & editing under tight RAM and across "continue" turns:** discarded truncated XML tool
  calls cut off by RAM token caps; capped un-ranged `read_file` and per-file `search` outputs; fixed `search` on
  single file paths and `**/*.ext` globs; auto-resolved bare filenames on read/search (with `did you mean:` hints when
  ambiguous); preserved tool-step path history across `"continue"` turns; made `list_dir` breadth-first so `build/`
  never hides sibling folders; pruned old tool outputs from context; detected `A-B-A-B` tool loops; added a read-only
  loop nudge; expanded the auto-nudge for narrated next steps (stopping models from pausing after every micro-step);
  and made expanded tool steps display deterministic file paths and line ranges.
- **Chat scroll jump, empty Changes alignment, text selection & GitHub Actions `macos-15` CI:** fixed chat jumping back
  to the top during streaming updates and kept the empty `Changes` sidebar tab top-aligned; widened text-selection hit
  targets on user, error, approval and question cards; fixed a Swift compiler type-check timeout in `Workspace.swift`,
  skipped the optional `mlx_lm` test when absent, eliminated `socket.getfqdn()` localhost hangs in HTTP servers and
  tests, and adjusted MoE fp16 VM tolerance.

## 1.5.0 — 25 November

### Added
- **Inkling 2 Mini** (Thinking Machines) runs from its MLX version, before any released mlx-lm supports it: text,
  reasoning, tool calls and images. On a 16 GB Mac its experts are read from the SSD as needed.
- **Sub-agents in the terminal chat.** `/agents <name> <task>` opens a helper in its own Terminal window, where you
  watch it work; when it is done the window closes and its report comes back to the chat. `/agents` shows what is
  running, and `stop`, `say`, `show`, `log` and `result` manage each one. Ready-made explorer, reviewer and fixer
  agents are included; your own are Markdown files in Claude Code's agent format, and the model can write one for
  you or hand a task to an agent itself.
- **Saved terminal chats.** Keep as many chats as you like and come back to any of them: `llm -c` continues the
  last one, `llm -r` lets you pick one, and inside a chat `/chats`, `/open N`, `/rename`, `/delete N` and `/new`
  manage them (`llm chats` lists them from the shell). Every message is saved as it is written, so closing the
  window or pressing Ctrl+C loses nothing.
- **Images in Qwen3.5 and Qwen3.6 GGUF models on the built-in decoder.** Their image projector (`mmproj`) is read
  by the engine itself and loaded with the first picture, in about a second, while the model keeps running — no
  switch to another runtime. Answers match llama.cpp's on Qwen3.5-0.8B. A model whose projector the engine does
  not read starts on llama.cpp, which stays the fallback.
- **A better voice for LLM Voice.** It now reads with the best system voice installed for each language, and
  LLMBar's settings let you choose the voice per language and open the system's free download of Enhanced and
  Premium voices. Optionally, a neural voice — Qwen3-TTS, chosen in the same settings and downloaded only then
  (~1.6 GB) — reads English and eight more languages; it runs only while the voice chat is open, and Russian
  replies stay with the system voice. LLM Voice also searches the web with the new multi-source research.
- **Drag files into the terminal chat.** Drop a file or picture into Terminal, iTerm or the code editor's terminal
  and it goes with your message; drop a folder and the chat offers to open it as the project.
- A [privacy policy](PRIVACY.md): what stays on your Mac and the only times the app goes online. [NOTICE](NOTICE)
  now asks that this repository not be used to train AI models.

### Changed
- **The terminal chat and the coding agent are one chat.** It talks, and works on a project once you attach one
  with `/project` or say yes when it asks; the chat remembers its project. The command line works like Claude
  Code, Codex and Gemini CLI: `llm` opens a chat, `llm "question"` starts one, `llm -p "question"` prints one
  answer for scripts (also as JSON), `-n` names a chat and `--fork-session` continues in a copy, `-m` picks the
  model, `--version` prints the version; `@file` adds a file to a message; the menu moved to `llm menu`.
  `./llm install-cli` adds an `llm` command usable from any folder.
- The terminal menu groups its actions, shows only the ones that apply, and takes the main one on Enter;
  **New chat** and **Continue a chat…** open in new Terminal windows.
- Search labels each GGUF model by what will run it, read from the file's architecture before downloading:
  **engine**, **llama.cpp**, or **not supported** for draft models (such as DSpark) and experimental
  architectures; the GGUF label is yellow.
- The code editor's project name is a menu: open another folder or a recent project without leaving the window
  (unsaved files are asked about first).
- Right-click a model name to copy it or open its page on Hugging Face or ModelScope; the button that switches
  models now says **Select**; the Terminal menu leads the Diagnostics section.
- A mixture-of-experts model read from the SSD counts the apps already open: on a busy Mac it keeps fewer experts in
  memory and answers, where before every request was refused for lack of memory.

### Fixed
- A model is never downloaded twice at once: a second download of the same model (from the app and the terminal,
  say) is refused instead of writing into the same file.
- Ctrl+C in the terminal chat stops the answer instead of closing the chat; leaving takes Ctrl+C twice. An answer
  that starts repeating itself, or the same action tried over and over, is stopped instead of hanging, and leaving
  the chat no longer waits for the model.
- Inkling 2 with reasoning switched off no longer returns an empty answer: the reasoning it may still write shows as
  reasoning, and the answer follows it.

## 1.4.0 — 16 November

### Added
- **Web research.** With the web switched on, the assistant can research a question across several sources at once
  — DuckDuckGo, Wikipedia, GitHub, arXiv, OpenAlex, Hacker News and Stack Exchange through their public APIs — read
  the most relevant pages and PDFs, and answer with numbered sources `[S1]…` that link to what was actually read.
  Quick, Smart and Deep modes set how far it may go; it stops as soon as the question is answered. The code editor's
  chat shows each stage live (planning, searching, reading, checking). Also from the terminal:
  `./llm web research "<question>" --mode smart`. No search server or extra model is needed.
- **Saved skills.** Reusable instructions in the Agent Skills format used by Codex and Claude Code (`SKILL.md`),
  available in the code editor's chat, the terminal agent and `./llm chat`. Manage them from the chat — `/skills`,
  `/skill new|show|save|rm`, `$name` to use one — or simply ask the assistant to create, change or delete a skill;
  every save and deletion is confirmed first.
- **Qwen3.5, Qwen3.6 and Qwen3.8 GGUF files run on the built-in decoder**, dense and mixture-of-experts (the
  35B-A3B models, whose experts can stream from the SSD); no llama.cpp or InferSSD needed. Output matches llama.cpp
  token for token on Qwen3.5-0.8B, and the MoE layers match mlx-lm's reference implementation. Multi-turn chats
  with these models re-read the conversation each turn for now.
- The built-in GGUF decoder reads the 1–3-bit i-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), so
  Unsloth's dynamic quantizations no longer fall back to llama.cpp.
- Experimental, off by default: `LLM_MOE_PREFETCH=auto` reads the next layer's likely experts ahead of time for
  streamed MLX MoE models.

### Changed
- Model search lists MLX models first, then GGUF, each labeled **MLX** or **GGUF**, with the real size of the GGUF
  quantization that will be downloaded.
- Downloads have their own block in the Models tab: running, queued and paused downloads together with unfinished
  ones found on disk, each with resume and remove.
- Dynamic quantizations such as `UD-Q4_K_M` and split files are recognized by name, so the right files are
  downloaded; quantization helper files (`imatrix`) are no longer offered.
- `LLM_GGUF_RUNTIME=llama|inferssd` now also applies to files the built-in decoder could run.

### Fixed
- Resumed downloads no longer stall: already-finished files are not re-checked on every resume, progress shows
  immediately, and the menu-bar app keeps full speed while its panel is closed.
- An unfinished download is recognized even when no `.part` file is left, and a paused or partial model can be
  resumed straight from the search results.

## 1.3.1 — 15 November

### Changed
- Image generation now chooses a quantized MFLUX profile from the Mac's unified memory, switches to a compatible
  cached model when one is present, or asks once before installing the runtime and downloading fitting weights.
  When several image models are installed, Chat offers an Auto choice and the available models. A live skeleton
  shows preparation, download, generation and save stages; the resulting PNG replaces it inline and has an
  explicit **Save a copy…** action.
- InferSSD can be used as an optional accelerator behind the existing authenticated GGUF gateway for its declared
  oversized MoE profiles. It is never downloaded by AI-llm-Engine and is auto-selected only when already installed,
  compatible, and the checkpoint exceeds the engine's safe RAM budget; its 0.1.4+ capability record and exact model
  profile are verified first, and its inner API remains loopback-only.
- MLX MoE streaming now queues the gate, up and down slabs of even a single expert miss across the SSD reader
  pool instead of reading them serially. File descriptors are opened race-free, and health reports source kind,
  read operations, throughput and cache evictions alongside the existing hit rate and traffic.
- The built-in GGUF MoE decoder now sizes its expert cache from the decoded expert size and current safe RAM
  headroom instead of a fixed default. It exposes the bounded cache through the same `moe_stream` health record,
  clearly labeling its figures as logical memory-mapped GGUF traffic plus quantized decoding time. It keeps all
  experts resident when they fit and streams only as an admission fallback, avoiding the measured GGUF repack
  penalty on ordinary MoE models. When streaming is necessary, eviction now keeps frequently routed experts with
  a decaying score (recency breaks ties), and gate/up/down quant-block decoding runs concurrently before the main
  thread publishes the three buffers to Metal. A bounded, checksummed packed cache persists each completed
  GGUF→MLX expert transform, keyed by the source file and tensor layout, so an eviction or process restart reads
  MLX-ready bytes instead of requantizing again. On the real Granite diagnostic this raised the 16/32 warm result
  from 2.46 to 61.9 tok/s without changing the 0.53 GB resident pool.

## 1.3.0 — 14 November

### Added
- **Real eyes and hands for the browser assistant.** Safari, Firefox and Chromium still use the DOM first, but
  canvas and virtualized interfaces can now be grounded from a screenshot and operated through a small signed
  macOS Accessibility helper. Visual commands are one-use, expire quickly, are tied to the current page and active
  browser, and never accept arbitrary selectors or code. Low-risk steps may run automatically; sending, deleting,
  overwriting and other consequential actions still require approval.
- **A separate vision role for the Conductor.** A configured local vision model can inspect the frame, after which
  LLMBar restores the text model; without one, Apple Vision supplies local OCR and scene labels.
- **Secure Google Workspace connection.** The extension settings can start Desktop OAuth for Sheets, Docs, Drive,
  Gmail and Calendar with PKCE and a one-time loopback callback. Refresh tokens live only in the macOS Keychain;
  neither web pages, the extension nor the model can read them. Release builds connect in one click; a custom
  public client ID is under Advanced setup for source builds. Google Keep continues through browser automation.
- **Firefox packaging and setup** from the shared extension source, with its native sidebar and native-messaging
  registration.
- **Reversible browser work.** Ordinary DOM field fills and the named Sheets, Docs, Drive, Gmail-draft and Calendar
  operations now expose a one-use Undo. A DOM undo refuses to overwrite a value changed again by the person.
- **Knowledge management inside Chat.** Chat's sidebar opens the existing library manager in the conversation
  window; Tools remains a second entrance to the same `KnowledgeStore`, not a parallel index.
- **A livelier, more useful Lumo.** Its terminal eyes now glance and blink, and interactive model, search,
  settings, Knowledge, browser-assistant and editor sections select advice from their own non-repeating pools.
- **Local browser dictation.** Select an ordinary text field, press the microphone and Whisper inserts the
  recognised text at its caret. Audio is bounded and erased immediately after local transcription; sensitive and
  CAPTCHA fields are refused, and the text falls back to the assistant composer if the page target disappears.
- **On-demand image and vision setup.** Image requests remain understandable before mflux is installed and offer
  the optional local setup when first needed. Browser settings can find a current compatible vision model that
  fits the Mac, download it with explicit approval and assign it to the Conductor's `vision` role.

### Fixed
- Google Workspace OAuth controls stay dormant when a build has no Desktop client ID, instead of asking the user
  to configure an unfinished integration. Browser DOM, vision and Accessibility actions continue without Auth;
  the existing connector appears automatically once a later build includes the public ID.
- Visual mode is enabled automatically on Google Workspace pages instead of depending on the user saying
  “screenshot”, and the native route now recognizes the active Edge, Brave, Arc, Vivaldi or Chromium app rather
  than assuming Google Chrome.
- The native helper asks for Accessibility access when first needed, and the text model is restored even when a
  visual step is malformed or cancelled.
- Deleting a browser conversation now drops its short-lived visual, Workspace and undo tickets from the local
  service; screenshot bytes were already request-only and are never stored in conversation history.
- Lumo's README eyes now swap whole pixel colours instead of translating dark squares, so the final glance no
  longer stretches a pupil and the vacated square turns white.

## 1.2.0 — 12 November

### Added
- **Knowledge: your documents for the chats.** Make libraries of PDFs, Markdown, text and code in LLMBar ▸ Tools ▸
  *Knowledge*, tick them with the 📚 button in the code editor or the quick chat, and the chat searches them before
  answering and shows which pages and sections it was given. Nothing runs, loads or is added to a prompt until a
  chat has a library ticked; there is no extra model. Libraries can be renamed and deleted there (the index only —
  your files are never touched), and `./llm knowledge` does the same from the terminal.
- **Documents for one chat.** In the editor, *Add files to this chat…* indexes documents for that conversation only;
  they leave the index when the chat is deleted.
- **Knowledge reads PDFs page by page with the Mac's own PDF engine**, so answers cite pages, non-Latin (e.g.
  Russian) PDFs are read correctly, and only scanned pages go through OCR. From a checkout, rebuild the helper with
  `./llm setup --ocr` (the app build includes it).
- **Two signing modes for builds.** `--sign adhoc` (the default) or `--sign developer-id` in `build-app.sh` and
  `build-dmg.sh`; the Developer ID certificate is found in the keychain by itself, `--sign status` shows what would
  be used, and a developer-id DMG is signed, notarized and stapled when a notary profile is set.

### Fixed
- **Safari pairing now fills its token from LLMBar**, and the panel keeps its footer visible when status banners arrive after launch. The app and bundled CLI also share one build version.
- **Developer ID builds kept the widget and the Safari extension working**: they were re-signed without their
  sandbox, which stops an extension from loading.
- **The engine log no longer fills with tracebacks** when a client hangs up (a closed panel, a cancelled request).
- **The app builds on Xcode 16 again** (the macOS 26 glass is used only when built with Xcode 26).

### Changed
- **MLX is held at 0.32.3**: 0.32.4 rounds the grouped expert kernel differently and streamed MoE experts drift;
  an existing install is moved back on its next start.

## 1.1.0 — 12 November

### Added
- **The browser assistant sees what you see.** Ask about an image, a chart or how the page looks and a model with
  vision gets a screenshot by itself, plus the page's largest pictures cut out at full resolution; a model without
  vision gets them described in words by the Mac's own image recognition (labels and the text in them).
- **Conversations that go on and are kept.** Follow-up questions carry the conversation so far; each tab's
  conversation survives closing the panel and restarting the browser, and a history (◷) opens, renames and deletes
  past ones, as in the voice chat. While the panel is open the model stays loaded.
- **Lumo greets you in the terminal.** `./llm` opens with Lumo, a small glowing mascot grown out of LLMBar's orb,
  saying good morning (or evening) with a tip of the day.
- **The desktop widget's orb slowly revolves and breathes while the model is on**, on both sizes (a widget cannot
  animate continuously; it now gets a frame every few seconds and the system eases between them).
- **The browser assistant tells builds apart, and installs into Chrome from Tools too.** Each build has its own
  version (`0.1.0.<n>`, the commit in its name), shown in the side panel and in the Tools rows; after an LLMBar
  update the panel says when Safari still runs the previous extension. Tools has a row per browser — Safari and
  the Chromium browser on this Mac — and in Chrome the extension now fetches its token by itself.
- **Tools ▸ Browser Assistant opens Safari on the extension.** The Safari extension now ships inside LLMBar.app;
  the button sets up the service and opens Safari ▸ Settings ▸ Extensions on it to be ticked, and the extension
  takes its token from LLMBar — no Terminal, no folder, nothing to paste. Until the app is signed by an Apple
  developer, Safari needs Develop ▸ Allow Unsigned Extensions first; the button says how.
- **Voice understands Spanish, and any mix of languages.** Spanish (Spain or Latin America) is in the recognition
  menu, "para", "basta" and "nueva conversación" work as voice commands, and *Any language — Whisper detects it*
  lets you switch between Spanish, Russian and English mid-conversation without changing a setting.
- **One queue for everything that uses the model, with priorities.** Voice and the browser assistant go ahead of
  chats, chats ahead of background agents (`X-Priority: interactive | normal | background`); waiting raises a
  request's priority, so nothing starves. While the Mac is past its RAM limit, background requests wait, merged
  passes take fewer requests, and an idle engine gives memory back on its own — the conversation cache is saved
  to the SSD first. `/health` shows the queue and the memory picture.
- **Browser Assistant: a side panel that reads the page and acts on it while you watch.** The toolbar button
  opens a panel beside the page (Chrome's own side panel; docked into the tab in Safari, which has none) with
  each tab's conversation, the model controls and a choice of what the assistant may do: answer about the page,
  act asking before every step, or act on its own and stop before anything that submits a form, pays, orders,
  sends, deletes or leaves the site. It clicks, types, picks options, presses keys, scrolls and navigates; the
  page shows a glowing frame with Stop and an agent cursor that moves onto each element before it acts. With a
  model that can see, 📷 sends a screenshot with a question or with every step. Passwords, card numbers and
  one-time codes are never typed and CAPTCHAs are never touched. Dark and light themes, as in LLMBar. Works in
  Safari, Chrome and other Chromium browsers (`./llm assistant setup` prints the steps). Tested with a simulated
  page and a stand-in browser; not yet driven in a real Safari or Chrome.
- **Browser Assistant (Safari, optional).** An extension that asks the model on your Mac about the page you
  are reading — a question, a summary, or Explain / Translate / Rewrite on selected text — and controls the
  model from the browser: pick it, load it, unload it, stop an answer, with LLMBar and the terminal closed.
  It reads a page only when you ask, says how much of it was sent, and nothing leaves the machine. Install
  it from LLMBar ▸ Tools ▸ Browser Assistant or `./llm assistant setup`. For now Safari loads it as a
  temporary extension (it has to be added again after Safari restarts) — a permanent install needs a signed
  app. See [docs/safari-assistant/README.md](docs/safari-assistant/README.md). Not yet tried in a browser
  by its author: the service and the extension's logic are tested, Safari itself was not driven.
- **`POST /v1/engine/sleep` and `/v1/engine/wake`**: unload the model's weights without stopping the engine,
  and load them again — refused while other requests are in flight unless forced.
- **Chat and voice understand a plain request for a picture or to be read aloud, without a tag.** `./llm chat`
  offers the model `generate_image`/`speak` tool calls once the matching backend (mflux/Kokoro) is installed,
  and `/draw <prompt>` / `/speak <text>` do the same directly, offering to install the backend first if it
  is missing. In LLM Voice, asking for an image by voice draws one and shows it in the conversation; saying
  "stop"/"cancel" or "new conversation" (English or Russian) as the *whole* thing you say acts on it directly
  instead of being sent to the model — a stray word inside a real question is never mistaken for a command.
- **The code editor's Plan mode asks before acting on its own plan, in the same conversation.** The plan is
  now presented as an approval card; approving it continues the same run with edits applied automatically
  (commands still ask), rejecting it keeps the conversation in Plan mode to refine the plan further.
- **`./llm help`, `./llm <command> --help`, and Zsh/Bash tab completion** (`./llm completion zsh|bash`) built
  from one command registry, so the list can't drift from what the CLI actually runs; a misspelled command
  gets a "did you mean" suggestion.
- **Interrupted downloads stay visible in the Models panel**, independent of the current search box, until
  resumed to completion or removed — including one left over from a previous session, not only the current
  app launch.
- **A GGUF Mixture-of-Experts model's experts can be streamed from disk instead of decoded all at once**
  (`stream_experts`, on by default — `LLM_GGUF_STREAM_EXPERTS=0` turns it off): only the experts a token
  actually routes to are decoded, into a small LRU-cached pool, instead of every expert at load time. A
  prompt that would route to more distinct experts at once than the cache holds is processed in smaller
  token groups automatically, rather than refused.
- **`./llm perf --long-context`**: also measures prefill throughput at 64K/128K tokens (off by default — a
  size that does not fit on the machine is reported as skipped, not crashed).
- **Model Lab** (see [docs/model-lab/compatibility.md](docs/model-lab/compatibility.md)): `./llm lab
  inspect` lists every tensor's exact name, shape and dtype on a model (MLX or GGUF), addressable
  individually, not grouped for reading like `./llm inspect`; `./llm lab capture` records pre-residual,
  post-attention/GatedDeltaNet and post-MLP hidden states at chosen decoder layers for one prompt, on the
  native engine route. `./llm lab wsp patches create/apply/rollback` is a direct, reversible weight edit
  (`W_effective = W_base + ΔW`) on one tensor, native or GGUF, quantized or plain — the checkpoint file is
  never touched. `./llm lab wsp patches ablate` computes a multi-layer edit from two prompt groups'
  activations (native only). A patch is made to stick for ordinary use two ways: `wsp patches
  activate`/`deactivate` re-applies it at every engine start (like `--steer`), or `wsp patches export`
  bakes it into a complete, separate model folder once. Also in LLMBar's Tools tab, under Diagnostics.
- **`./llm conduct board`**: the Conductor's subtask routing (who delegated what to which model, and whether
  it worked) is now written to an append-only log as a run goes, not only printed to the terminal and lost —
  inspectable during a run or after it finishes.
- **Merged-pass batching in the server** (`--batch-window <ms>`, `--batch-max`): requests that arrive within the
  window are generated in one forward pass, so the weights are read once for the batch instead of once per
  request. Measured 1.70x at two requests, 2.51x at four, 2.48x at eight (`tests/bench_batch.py`); off by
  default, and a pass that ends up with one request runs the ordinary path so it keeps the prefix cache and
  speculation. Requests with images, a reasoning block or a `response_format` are never merged.
- **Embeddings on the native engine**: `POST /v1/embeddings` (float or base64) and Ollama's `/api/embed` and
  `/api/embeddings`. The vector is the loaded model's final hidden state at the last token, L2-normalized;
  nothing extra is loaded, each input is prefilled on a cache of its own and the conversation's prefix cache is
  left untouched. `dimensions` is refused with the model's real width rather than truncating.
- **Constrained decoding** (`response_format`, Ollama `format`): `engine/structured.py` is a character-level
  pushdown automaton, and the sampler takes the highest-ranked token that keeps the document valid, ending the
  reply when it is whole. The answer parses or the request fails. Enforces `type`, `properties`, `required`,
  `additionalProperties`, `items`, `enum`; any other schema construct is refused with a 400 naming it, before
  the model is woken. About 10 % of decode speed.
- **A stop button for the spoken reply** in LLM Voice: the send button becomes a stop while the answer is being
  written or read aloud, and stops both without opening the microphone.
- **Measurements that did not exist**: `tests/startup.py` (server ready, time to first token, shutdown),
  `tests/context_decode.py` (decode against context length), `tests/layer_profile.py` (per-layer timing inside
  the real forward), `tests/bench_batch.py`.

### Fixed
- The browser assistant's side panel no longer closes or goes silent mid-conversation (an update now waits for
  your click; the panel reconnects when Chrome puts the extension's background to sleep), reads pages built from
  `display: contents` wrappers, and answers a plain question even on a page with no readable text.
- LLMBar's panel content sits centred: with Russian labels the tab bar widened the column and pushed every card left.
- **A tap on the widget now shows LLMBar.** When LLMBar was not running, the widget started it but its window never
  appeared, so it looked as if nothing happened; it now opens. A voice chat minimised to the Dock is brought back too.
- The request timeout started when the engine lock was acquired, so waiting for the model ate it. It now starts
  at the first token check.
- `tools/make-tiles.py` trims the dead field around each screenshot and puts them on one canvas, so the README
  row reads as a set rather than a pile; the transparent background is kept.
- **Downloads in LLMBar often stalled or failed outright.** Three independent causes: a transient DNS/
  connection hiccup or Hugging Face rate-limit on the one metadata request that starts a pull crashed the
  whole download before a single byte of the model was fetched — it now retries like the rest of the
  transfer does. A slow connection could go over a minute between progress updates (progress only ticked
  after a full 1 MiB read), long enough for LLMBar's 90-second stall watchdog to bounce a transfer that was
  never actually stuck — the read size is now much smaller, so progress moves far more often. And when a
  repo's listing didn't report a file's size, LLMBar silently dropped every progress line for it instead of
  at least recognizing the transfer was still alive, which could make a healthy download look stalled.
- **Start runs the model you selected, even when another one is stuck.** An engine that held — or was still
  loading — a different model than the selected one used to be waited for; LLMBar sat on "still loading"
  for a model nobody had picked. It is stopped and the selected model starts.
- **A tap on the widget's background no longer starts the voice chat** — only its Voice button does; a tap
  between the buttons opens the panel. The model name on the widget now always switches the model (the next
  favourite, or with fewer than two favourites the next installed model that fits), in the background.
- **Chats on GGUF models (own decoder) and mlx-lm models answered 500.** The server passed the request's
  JSON format to a backend that did not accept the argument. Fixed; `response_format` now constrains the
  answer on those backends too.
- **MLX Mixture-of-Experts models bigger than memory run with their experts on the SSD.** Exact — the same
  answers as with everything loaded — with a per-layer pool of experts filled from the checkpoint as the router
  asks, parallel positional reads, least-used eviction and a hot set saved between runs. On by itself when a MoE
  model does not fit (`LLM_MOE_STREAM`, `LLM_MOE_CACHE`, `LLM_MOE_DIRECT`); `./llm models` lists it as
  "streams experts from the SSD", `/health` reports the pool's hit rate. It makes such a model runnable, not
  fast: on OLMoE-1B-7B it gives 15 – 18 tok/s at half the experts resident (against 108 – 126 with all), set by
  the hit rate and the SSD. Both ways MLX stores experts are read — stacked, and one tensor per expert.
- **Long conversations slowed down far more than they should on mlx-community checkpoints.** These store
  their quantization scales as bfloat16, which made half of the KV cache float32 — twice the size, and
  converted on every token. It is float16 throughout now: on Qwen3.5-0.8B-4bit decoding is about 1.3× faster
  at a short context and 2 – 3× faster at 8K – 32K, the cache takes a third less memory, and the answers are
  the same. JANG / Prism bundles were never affected.
- **A weight patch on a quantized model did not do what it said.** Writing the patched tensor back
  re-quantized all of it, which moved weights nobody asked to move (15 % of a 4-bit tensor's words for a
  delta of zero) and realized only part of a fine-grained edit such as an ablation. A patch now changes only
  the weights its delta touches, reports how much of the requested change is really in the model, and can be
  stored exactly (`--storage float16`, the default for `ablate`). Also fixed: a patched model shared its SSD
  prefix cache with the unpatched one; `wsp patches export` lost the vision tower, produced a Hadamard
  (JANG / Prism) bundle that would not load, and could shift a JANG bundle's norms twice; `activate` accepted
  a patch made for another model.

### Changed
- **The README's efficiency figures were overstated and are corrected**: the weights column counted the
  checkpoint on disk, which for these vision-language models includes a vision tower that is not loaded for text
  work. Against the memory-bus ceiling the three models reach **70 %, 64 % and 64 %**, not 82 / 97 / 77.
- Gatekeeper blocks a downloaded build on first launch (it is signed ad hoc, not notarized). The README, the
  site's install steps and `build-dmg.sh` now say so and name the two ways through; `build-dmg.sh` notarizes and
  staples when `LLMBAR_SIGN_IDENTITY` and `LLMBAR_NOTARY_PROFILE` are set.

### Measured, not changed
- Decode halves between a short context and 32K (76.7 → 36.9 tok/s on the 2B), and all of it is in the six
  layers holding a KV cache; the eighteen GatedDeltaNet layers grow by 0.64 ms between them. Five candidate
  causes were measured and ruled out — see `tests/layer_profile.py`. The whole step reaches 77 GB/s at a short
  context and 51 GB/s at 32K while every operation in it reaches 86-88 alone, which is chain efficiency rather
  than a defect.
- Cold CLI start is 0.06-0.31 s and the server answers 0.50-0.97 s after launch, so neither was optimized.

## 1.0.0 — 28 October

### Changed — one app
- LLMBar, the editor and the voice chat are **one app** (`LLMBar.app`, one process) split into modules: the panel,
  the editor and the voice chat are switched on and off in the settings, create nothing until opened, and share one
  theme (LLMBar's). `build-editor.sh` and `build-voice.sh` are gone: `./build-app.sh` builds everything, the desktop
  widget included, and `./build-app.sh --install` puts it in /Applications. Links are `llmbar://…`.
- LLMBar opens expanded at launch. The wide widget shows GPU load and RAM use on either side of the orb while the
  model is on; the state dot is a filled circle when it is on and an empty ring when it is off.

### Added
- **Batched decode (`Engine.generate_batch`)**: runs several generation requests in one lockstep batch on top of the
  bit-exact kernel in `engine/batch.py`, sharing weight reads across requests. Motivated by reproducible measurement
  (`tests/profile.py`, `tests/concurrency.py`), where ~68% of a decode token is weight reads.
- **Hardware baseline & profiling**: reproducible profiling suites (`tests/profile.py`, `tests/concurrency.py`,
  `tests/perf.py`) documenting Apple M5 baseline metrics in README.
- **On-device multimodal orchestration** (`harness/perception.py` + the Conductor): attachments are recognised
  locally — audio via Whisper, scans/images/PDF via OCR, documents via text extraction — and fed to the optional
  orchestrator, which routes the work across your installed models by role (a fast model reads and extracts, the
  senior model writes the code) and merges one answer. Each subtask receives only the passages of the attachment
  relevant to it (TF·IDF excerpts). `./llm conduct "<task>" --file F …`. Nothing leaves the Mac. The **agents**
  do it too: `read_file` (editor and CLI agent) and a delegated task's attachments recognise a PDF, scan, image
  or audio file to text instead of returning "(binary file)", so the model can read them like any source.
- **Speech-to-text and text-to-speech** (`./llm transcribe <audio>`, `./llm say "<text>"`, `engine/audio.py`):
  on-device Whisper and Kokoro on MLX — optional, like image generation and OCR (`./llm setup --audio` installs
  `mlx-whisper`, `mlx-audio` and `misaki`; the models download on first use). `transcribe` returns text + language
  + timed segments; `say` synthesises a WAV with a Kokoro voice (`--voice`, `--speed`), plays it, and saves it
  (the WAV is written with the stdlib, no soundfile/scipy). The **voice chat** has an opt-in *Transcribe with
  Whisper* setting (off by default): the utterance is recorded while the system recogniser runs live, then
  transcribed with Whisper for the final text, falling back to the system text if Whisper isn't installed or
  returns nothing. Omni is the next piece.
- **Per-request timeout and graceful shutdown**: `--request-timeout N` ends a generation that runs past N seconds
  as a timeout (`stop_reason` `timeout`; the CLI chat says so). On SIGTERM the engine now stops taking new requests
  (a clean 503), lets in-flight ones drain for up to `--shutdown-grace` seconds, then persists the prefix cache and
  exits; `/health` reports `shutting_down`.
- **Request admission cap** (`--max-queue N`, or `advanced.max_queue` in `./llm`): refuses a generation request
  with 503 once this many are in flight, so a coding agent, a chat, the editor and voice all hitting one model
  stay bounded instead of piling up unbounded threads and prompt buffers; `/health` reports `inflight`/`max_queue`.
  (Merging several requests into one forward pass — proven losslessly in `engine/batch.py` — is wired on separately
  with real-model concurrency measurement, since it also has to carry speculation, stop strings and the thinking budget.)
- **CLI chat: a clear reason and retry**: when the engine cuts off a looping answer (`stop_reason` `repetition`),
  the chat now says so and suggests `/retry`; `/retry` re-sends the last question (dropping the previous answer),
  handy after an interrupted or repeating reply.
- **Voice barge-in**: in dialog mode, speaking while the reply is being read aloud stops it and listens, then
  answers the follow-up (ChatGPT-style). A barge-in listener runs during the reply with acoustic echo cancellation
  (`setVoiceProcessingEnabled`) so the mic ignores the assistant's own voice, and only a real couple-of-words
  utterance interrupts (the `BargeIn` policy) — a cough or a stray word won't cut the answer off. The mic button
  (and the orb) now show a stop while a reply is being read and stop it on a press, instead of looking like "Speak".
- **Documents as sources** (`./llm read <file>`, `engine/documents.py`): extracts plain text from PDF, DOCX,
  PPTX, HTML and text/markdown/CSV so a document can be attached to the model as one source — stdlib only, no new
  dependencies (Office files are zipped XML; PDF text is pulled from the content streams). A long document can be
  reduced to the passages relevant to a question — `./llm read <file> --query "…"` scores passages by TF·IDF
  (no model, no embedding) and returns the top ones in document order with char offsets for citations; without a
  query it truncates with a flag.
- **On-device OCR** (Apple Vision): a scanned PDF (no text layer) or an image file is read with `VNRecognizeText`
  through a small local helper (`app/ocr`, bundled with the app; `./llm setup --ocr` builds it for the standalone
  CLI). No network and no third-party dependency; without the helper those files are reported as "needs OCR".
- **More editor languages**: syntax colouring now covers ~40 languages — added Scala, Dart, Haskell, Elixir,
  Erlang, Clojure, R, Julia, Perl, Groovy, Zig, Nim, PowerShell, GraphQL, Protobuf, Solidity, HCL/Terraform and
  CMake (the last two closed `cmake`/`perl` mappings that had no highlighter). Declarative keyword/comment/string
  rules, no heavyweight grammar engine.
- **Ollama-style CLI**: `./llm run <model> [prompt]` (select, downloading the model first if only an `org/name`
  is given, start the engine, then chat — or print one answer for a trailing prompt), `./llm show [model]`
  (format, route, size, context, capabilities) and `./llm ps` (the model loaded now). `--json` on `show`/`ps`.
- **Update check** (`./llm update [--check]`): asks GitHub for the latest release, compares it to the running
  version, and — unless `--check` — downloads the `.dmg` and opens it to drag over the old app. `--json` for tools.
  LLMBar checks in the background (at most every few hours) and shows an "Update available" banner with an
  Update button; it never replaces the app on its own.
- **Optional background service** (`./llm service install | uninstall | status`): a per-user launchd agent that
  keeps the API available after login and restarts the engine on a crash, independent of the menu-bar app (so a
  coding agent can reach the local API with the app closed). Off by default; on-demand with the app/CLI stays the
  norm. The agent runs `./llm serve`, which reads the current config each start (switching model/port needs no
  reinstall), and the model still unloads when idle — an idle service costs little RAM, not the weights.
- **Custom source** (Settings → "Custom source", or `./llm fetch <url|magnet> [name]`): add a model from a source
  **you** provide — a direct http(s) link to a `.gguf` or an archive (`.zip`/`.tar*`, extracted safely), or a
  magnet/`.torrent` via `aria2c` if installed. It only downloads what you point it at, into your models folder.
- **Download manager**: several downloads run at once (a queue, two in parallel); a paused or failed one stays in
  the list with its progress (the `.part` files are kept, resume continues) instead of disappearing; a transfer
  that makes no progress for 90 s is bounced (resumes from disk) up to three times, then paused with a reason.
- **Profiles** (Modelfile-style): `./llm create <name> --from <model> --system "…" --param k=v` saves a named
  preset — a base model with a system prompt and sampling — that `./llm run <name>` then applies. `./llm create`
  lists them, `./llm create <name> --rm` (or `./llm rm <name>`) deletes one, `./llm show <name>` prints it.
- **Anthropic Messages API** (native `/v1/messages`, not an OpenAI wrapper): streaming SSE (`message_start` →
  `content_block_*` → `message_delta` → `message_stop`) or one message object, with `system`, `stop_sequences`,
  `tools`/`tool_use`/`tool_result` and `thinking` translated and the reply returned as Anthropic content blocks.
  Auth accepts `x-api-key`. Same loaded model and generation path as the OpenAI and Ollama routes.
- **Ollama API on the same port**: `POST /api/chat` and `/api/generate` (NDJSON streaming or one object; `options`,
  `tools`, `images`, `think` translated), `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` — an
  Ollama-speaking client needs no adapter. One generation path feeds both the OpenAI and the Ollama wire formats.
- **GGUF decoder — Gemma 2**: the own MLX decoder now runs Gemma 2 (tanh soft-cap on the attention scores and the
  output logits, sliding window on every other layer, sandwich norms, GeGLU, tied output), checked against an
  independent numpy forward with the same caps.
- **GGUF → MLX converter**: `./llm convert <model.gguf> [out]` exports a GGUF as a plain MLX folder — `config.json`,
  a float16 `model.safetensors` (dequantized by the decoder's own unpacking, renamed to the Hugging Face layout) and
  a `tokenizer.json` rebuilt from the file's vocabulary — so a converted model opens with mlx-lm without the GGUF
  around. llama / Qwen2 / Qwen3 for now.
- **Conductor** (optional, off by default): `./llm conduct` splits a task across models by role (heavy / code / fast
  → a local model switched in turn, or a remote API model run in parallel), with an editor panel to map the roles.
- **Reliability**: an answer cut off for looping says why; a watchdog stops the engine (and any llama-server) if the
  app that launched it crashes; a document that cannot be read stops the send and keeps the text; the chat is saved
  before generation and as it streams, with a Retry for an unfinished reply; Voice stops reading when you speak and
  lets the model, not just keywords, decide when to search the web.
- **Editor remembers its sizes**: the widths of the columns (chats / conversation / files in the chat layout,
  files / editor / outline+assistant in the editor layout), the height of the bottom panel and of the outline, and
  the window's size and place are kept between launches (dividers are plain draggable handles that save what you
  set; a saved place that no longer fits a connected screen is ignored).
- **Assistant tools over MCP** (opt-in *Assistant Tools (MCP)* module): a catalog (context7, Stitch) and your own
  servers — a program over stdio or a streamable-HTTP URL — connected so the editor's assistant can use their tools
  on the open project (they run with the project as their working directory). Every call is approved, a server is
  contacted only on *Test* or use, and the servers live in the workspace `.llm/mcp.json`, trusted per content. This
  replaces the VS Code (Open VSX) extensions feature, which is removed from the app and archived under
  `legacy/vscode-extensions/` (it never shipped in a release).
- **Voice**: a lookup on the web only happens on a clear request ("найди в интернете…", "search the web…") or a clear
  sign that the answer changes (today, weather, price, score…) — never for a greeting, and without an extra model
  call for them.
- **Editor assistant**: an exact echo of the previous answer is never shown (it is asked again, with a note, then
  without the copied conversation); a model under ~1 GB gets a short prompt and no tools, with a note, instead of
  the tool loop it cannot drive.
- **Editor assistant knows what is open**: the system prompt names the file that is open and the cursor line, and a
  message about "this code" / "check", "fix", "explain"… (EN/RU) with nothing attached sends that file along as the
  usual attachment chip (a small writable file, local model only) — so "проверь код" is about the code on screen
  instead of a greeting.
- **Routes say what they can do**: `./llm models` prints under every model which engine runs it (engine,
  engine-ptq1, engine-gguf, mlx-lm, llama.cpp) and its features (vision, thinking, tools, ssd-cache, speculation,
  steering); `models --json` carries `engine` and `features`, and the panel shows them in the model's tooltip.
- **Editor terminal runs full-screen programs** (vim, less, htop, nano): the screen model has the alternate
  screen, scroll regions, insert/delete lines, saved cursor, application cursor keys, bracketed paste and DEC line
  drawing; the pty has a real size that follows the panel (the shell is told with SIGWINCH), F-keys and Page
  Up/Down are sent. Leaving a program restores the scrollback exactly as it was.
- **`./llm inspect [<#|name|path>] [--json]`**: what is inside a model, from its headers only (a 27B in a blink,
  no MLX needed) — architecture, layers, heads, vocabulary, context, experts, parameters and bits per weight (PTQ1 /
  TQ1 counted at 128 weights per 28 bytes), storage types, the largest tensor groups with layer numbers folded, and
  the engine route (for a GGUF: whether the own decoder runs it, and why not).
- **Agent: parallel `delegate`**: one call can ask several workers the same task (`workers`) or hand different
  jobs to different workers (`jobs`, up to 4); they run at the same time, one confirmation shows every destination
  (and flags remote ones and command-line workers that may change files), and the answers come back together, one
  labelled section per worker — a failure of one does not hide the others.
- **Widget**: the wide widget stars a favourite model, and with two or more favourites a tap on the name switches to
  the next one (`./llm fav --next`; a running engine restarts on it).
- **Editor: Command Palette** (⇧⌘P, View menu): type a few letters ("zi", "term", "newt") to find any command of the
  File and View menus and the Modules switches — the list is the menus themselves, with their shortcuts, so it
  never offers anything they do not.
- **Editor**: several terminals (tabs in the bottom panel, "+" for another shell, each a real shell with its own
  output; the last one cannot be closed); large files (over 2 MB) open as a read-only head of 256 KB with a banner
  instead of being refused, and are never saved from the editor (the server refuses it too, so a head cannot
  overwrite the file); type errors from `mypy` (Python) and `tsc` (TypeScript) join the Problems list when those
  tools are installed — modules the checker cannot find in a lone buffer are not reported as errors.
- **LLM Voice: dialog mode, the whole conversation, the web.** After an answer the microphone opens again by itself
  (menu: "Dialog mode"; it ends on a long silence, a click on the sphere while nothing is said, or a typed
  message). Each question is sent with the whole exchange so far (newest turns kept within a budget, never a dangling
  answer), and the prompt says follow-ups refer to it. Questions about news, weather, prices, scores or "today"
  are looked up on the web: the model proposes a query (with a keyword fallback in five languages when a small model
  stays silent), `llm web search` fetches DuckDuckGo results and the top pages, and the answer is built from them;
  a failed lookup is said honestly, not guessed. Menu: "Look things up on the web when needed" (only the query
  leaves the Mac).
- **More GGUF on the engine's own decoder**: Q2_K, Q3_K, IQ4_NL and IQ4_XS (decoded exactly — checked tensor by
  tensor against llama.cpp's own dequantization — then re-quantized per 32 weights to 4 / 5 / 6 / 6 bits, so they
  take more memory than in the file), SentencePiece vocabularies with the dummy space prefix (Llama 2 / Mistral /
  MiniCPM; token ids identical to llama.cpp), MiniCPM with LongRoPE (short factors) and its multipliers. IQ1–IQ3 and
  per-expert / shared-expert MoE files still go to llama.cpp.
- **Mixture-of-experts GGUF on the engine's own decoder** (Mixtral-style llama, Qwen3-MoE, Granite-MoE) and dense
  Granite: the experts stay stacked and quantized, a token runs only its top-k with `gather_qmm` (prefill groups
  tokens by expert), Granite's embedding / residual / logit / attention multipliers are read from the file.
  Granite-MoE 1B-A400M matches llama.cpp: identical token ids and, over 32 greedy tokens, identical text on two of
  four prompts (the others differ at near-tied tokens, logprobs within ~0.3). Files with per-expert tensors or a
  shared expert (Qwen2-MoE, DeepSeek) still go to llama.cpp.
- **Gemma 3 on the engine's own decoder** (GGUF): sliding-window layers with their own rope base, norms after the
  attention and feed-forward, GeGLU, tied output, linear rope scaling for the global layers, and a SentencePiece
  tokenizer built from the file (merges ranked by piece score, byte fallback). Checked against llama.cpp: identical
  token ids on a set of English / Russian / CJK / code / emoji strings, identical greedy text over 32 tokens including
  a 1900-token prompt that slides the window. llama.cpp stays the fallback for what the decoder does not cover.
- **A few rows on 1.75-bit models** (2–32: speculative verification, short prompts): a fused decode + 8×8 matrix
  multiply kernel replaces dequantize-then-matmul — 16 rows of a 34816×5120 matrix take 2.3 ms instead of 8.4 ms
  (PTQ1_0 and TQ1_G128). It is compute-bound (about 6 one-row steps for 16 rows), so speculation on these models
  stays off by default; `LLM_PTQ1_SPECULATIVE=1` turns it on for measurements.
- **LLM Voice**: the model menu is always there (with a chevron), also when no model is selected.
- **Readiness check** (`./llm check [--json]`, run by the panel at launch): Apple Silicon and macOS version, Python,
  engine libraries, network (only when something has to be downloaded), free disk, models. Problems appear as a
  banner with "Check again"; a missing connection is named as such instead of a failed install. The "ready" result
  is remembered (requirements + interpreter), so a working setup starts without re-scanning.
- **Offline build**: `./build-app.sh --offline` (and `./build-dmg.sh --offline`) puts Python and the engine's wheels
  inside the app (+~150 MB); the first launch then needs no network. Downloads are cached in `.build-cache`.
- A failed or interrupted first install no longer leaves a half-made environment that looks ready.
- **First launch on a clean Mac**: with no Python 3.10+ (or only an outdated one) the manager downloads a private
  CPython (python-build-standalone, ~35 MB, SHA-256 checked) into the data folder, then creates the engine environment.
  The panel says "FIRST LAUNCH" and shows the install progress instead of a silent wait.
- **Chat history in the terminal, shared with the editor**: `llm chat` saves every conversation per project in the
  same file the editor uses; `/history`, `/open <N>`, `/rename <N> <title>`, `/delete <N>` and `/new` list, continue,
  rename and delete chats, and a chat started in the editor continues in the terminal and back.
- **LLM Voice history**: a clock-arrow button at the top left opens saved conversations — open, rename, delete.
- **GGUF on the engine's own MLX decoder** (llama / Qwen2 / Qwen3 families; Q4_0…Q8_0, Q4_K, Q5_K, Q6_K): weights are
  repacked into MLX quantization on load, tokenizer and chat template come from the file. Anything else still runs
  on llama.cpp behind the same API.
- **Activation edits**: `--steer` / `--steer-alpha` and `./llm steer <repo|folder>` apply a direction edit at the
  residual writers; the base model an edit was made for is fetched with it (pinned revision).
- **LLM Voice**, a separate native app: speak or type, attach files and pictures, hear short answers read aloud;
  a real window with close / minimise, glass in the LLMBar style, its own icon, and a desktop widget
  (`./build-voice.sh --install`) that opens it already listening.
- **Editor**: agent modes (Manual / Edit automatically / Plan / Auto) and Effort, a context ring with Compact,
  chat rename / delete, file and *Discard all* git discard with a confirmation, Open VSX colour themes and snippets
  (opt-in), web search and picture generation tools.
- **Favourite models**: a star in LLMBar's model list, `./llm fav <number|name>`, favourites first everywhere; the
  editor's and Voice's model menus lead with them. A power button on the wide widget turns the model on / off in the
  background, and its voice / editor / terminal icons load the model ahead of use.
- Prompt-lookup speculative decoding for the mlx-lm and GGUF routes (the cache is trimmed back on rejected drafts).
- Tests: mutation tester (`tests/mutate.py`), reference-based tests for every GGUF block format, prefix-store rules,
  MCP / parser / image edge cases. Full suite: 700+ tests.

### Changed
- LLM Voice shows the selected model and its state, with a loading bar while the weights are read into memory;
  it listens the moment it opens, the model starting beside the microphone.
- Pictures sent to a model that cannot read them are dropped with a one-line note instead of a 400.
- Request parameters that cannot be used (`max_tokens`, `temperature`, `stop`…) answer 400 before anything runs.
- `--steer` on the mlx-lm backend is an error at start, not a silent no-op.
- `build-dmg.sh` writes the installer to `docs/` — the file the site serves.

### Fixed
- LLM Voice read LLMBar's settings (theme, transparency, port, key) from the wrong folder and used defaults.
- Editor: the line-number gutter no longer covers the first characters of every line after the window is resized,
  and a file that ends with a newline no longer gets a phantom line number.
- The Hugging Face token is no longer forwarded to the CDN a download redirects to.
- Git: `paths` given as a single string no longer stages the whole repository; huge diffs are cut at 2 MB.
- Shell tool output is capped (4 MB per stream); web fetches check the peer address after connecting.
- MCP client: noise between messages, repeating paging cursors, nameless tools, oversized results, dead servers.
- A stop inside an accepted speculative draft left the cache longer than the fed tokens.
- Image generation: a prompt that starts with `--` is no longer read as an option.

## 11 October

### Added
- **LLM Editor**, a native Swift app (on demand): chat-first and classic layouts, an agent that asks before it
  edits, git and GitHub, problems, terminal, preview, dictation, themes, model source (another OpenAI-compatible
  server), extensions module.
- **1.75-bit routes** on one Metal kernel: PTQ1_0, TQ1_G128, JANG packed (experimental).
- **Optional mlx-lm backend** for architectures the native engine lacks, with routing native / ptq1 / mlxlm.
- **Agent harness**: project memory and automatic compaction, project map and session notes, web search and fetch,
  MCP client (stdio + streamable HTTP, Context7 and Stitch presets), `/fix-tests`, `/workers` delegation.
- **Benchmarks**: 14 suites with confidence intervals (GSM8K, MMLU, MMLU-Pro, ARC, HellaSwag, TruthfulQA,
  WinoGrande, KMMLU, C-Eval, MathQA, BBQ, SafetyBench, HumanEval, MBPP); sandboxed code runs.
- **Optional image generation** through mflux (`./llm setup --images`, `/v1/images/generations`).
- Pluggable reasoning / tool-call parsers with a manual override; GGUF files in folders, LM Studio and Ollama
  stores through llama.cpp; ModelScope as a second model source; pause / resume of downloads.
- LLMBar: model routes and reasons, per-model settings, delete, Liquid Glass, prompt-reading progress, settings.

### Changed
- Any MLX quantization is loaded from tensor shapes; the reasoning default comes from the model's template.
- The SSD prefix cache writes only on sleep and stop; its budget can be `auto`.

### Fixed
- Stale pid files, stuck ports, command timeouts; stop strings are cut out of answers; `/health` answers while the
  engine sleeps; looping answers stop (`repetition_penalty`); a short file is never left under its final name.

## 10 October
- Memory breakdown in LLMBar, clearer settings, rounded panel, own tray icon; `/v1/stats`.
- Landing page (Apple × Cyberpunk HUD) and GitHub Releases links.

## 9 October
- First public version: lean MLX engine for Qwen3.5 / JANG bundles on Apple Silicon, with the LLMBar menu-bar app
  (glass panel anchored under its icon).
