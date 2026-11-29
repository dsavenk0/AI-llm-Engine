# Developer guide

Technical reference for building, integrating, profiling and extending AI-llm-Engine. The shorter
[product overview](../README.md) is intended for end users.

[Русская версия](DEVELOPER_GUIDE.ru.md)

## Why

### Measured, with the conditions

Apple M5, 16 GB, macOS 26.4.1, MLX 0.32.3. Reproduce with `./llm perf --model <path>` (best of several runs
after a warm-up, on power, idle machine). The hardware ceilings below are what *any* engine on this Mac can
reach, so every tok/s figure can be sanity-checked against them.

| This Mac's ceiling | |
|---|---|
| fp16 matmul, 4096² (prefill is compute-bound) | **12.3 TFLOP/s** |
| Memory read bandwidth (decode is bandwidth-bound) | **~130 GB/s** |

| MLX model, 4-bit unless noted | Weights read | Decode (prose) | Prefill 128 / 1K / 4K | Code edits (speculation) | Load / peak |
|---|---|---|---|---|---|
| Qwen3.5-0.8B (8-bit) | 0.74 GiB | **114.9 tok/s** | 2032 / 3185 / 3184 tok/s | **510 tok/s** (0.87 accepted) | 0.60 s / 1.11 GB |
| Qwen3.5-2B | 0.99 GiB | **78.8 tok/s** | 1211 / 1638 / 1713 tok/s | **371 tok/s** (1.00 accepted) | 0.47 s / 1.41 GB |
| Qwen3.5-4B | 2.20 GiB | **35.4 tok/s** | 552 / 687 / 724 tok/s | **156 tok/s** (0.90 accepted) | 0.78 s / 3.04 GB |

Against the ~130 GB/s ceiling that is **70 %, 64 % and 64 %** of what the memory bus allows: decode-bound, with
about a third of each step spent above what the bus alone owes. Prompt-lookup speculation gives **×4.4 – ×4.7**
over plain decode on code edits.

<sub>Conditions: best of several runs after a warm-up; prefill prompts are built to exactly 128 / 1024 / 4096
tokens for *each* model's own tokenizer; prose decode is 200 tokens; the code-edit case rewrites a real source
file. "Weights read" is what the engine actually loads and streams per token, not the size of the checkpoint on
disk: these are vision-language models, and the vision tower (0.19–0.62 GiB of the file) is not loaded for text
work, so counting the file would overstate the efficiency by a third. These runs were taken with 68–70 % of
system RAM already in use (the harness warns above 45 %), so they are conservative rather than best-case.</sub>

### What the first second costs, and what a long conversation costs

Two things the table above does not show, both measured on the same Mac
(`tests/startup.py`, `tests/context_decode.py`, `tests/layer_profile.py`):

| | 0.8B | 2B | 4B |
|---|---|---|---|
| Server ready (process start → answering) | 0.57 s | 0.50 s | 0.97 s |
| Time to first token | 0.05 s | 0.08 s | 0.14 s |
| Clean shutdown | 0.09 s | 0.09 s | 0.20 s |

Decode slows as the conversation grows, because every step reads the whole KV cache as well as the weights.
On the 2B:

| Context | 512 | 8K | 32K |
|---|---|---|---|
| Decode | 76.7 tok/s | 61.1 tok/s | **36.9 tok/s** |
| KV cache read per token | 0.03 GB | 0.16 GB | 0.59 GB |

All of that slowdown is in the six layers that hold a KV cache; the eighteen GatedDeltaNet layers between them
grow by 0.64 ms, because their state is a fixed size whatever the context. That is the hybrid architecture
earning its keep — a pure transformer of this size would fall off considerably faster.

### Against vMLX 1.6.75 — same Mac, same prompts, alternating runs

Measured in **October 2026** on the 27B JANG bundle. That is a *different workload* from the three-model table
above and is **not re-verified in those numbers** (the 27B needs ~9.8 GB peak and an idle machine). Read it as a
dated head-to-head on one model, not as the same benchmark.

| 27B JANG, October 2026 | vMLX 1.6.75 | **this engine** |
|---|---|---|
| Decode speed (256 tokens) | 6.80 – 6.94 tok/s | **7.61 – 9.53 tok/s** (+12 – 37 %) |
| Prefill speed (2.3K-token prompt) | 73.5 – 88.1 tok/s | **86.7 – 119.5 tok/s** (+18 – 36 %) |
| Code edits (prompt-lookup speculation) | no such feature | **27 – 35 tok/s** (×2.5 vs plain decode) |
| Cold start to first request | 19 s | **4 s** |
| Process memory on top of the weights | 1.26 GB | **0.66 GB** |
| Install size | 1.9 GB app | **310 MB** venv |
| `max_tokens` above the safe limit | HTTP 413 error | clamped, the request succeeds |

The last two rows depend on neither the machine nor the date, so they still hold as written.

The 413 error is what broke Kilo Code with vMLX. Kilo asks for 32,000 output tokens, and vMLX rejects anything above
its Metal headroom estimate (~8.5K on 16 GB).

### What it does that LM Studio, Ollama and plain llama.cpp do not

- **Formats the others cannot open.** Prism/JANG Hadamard-rotated bundles and 1.75-bit ternary (TQ1_G128 / PTQ1_0)
  run on the engine's own Metal kernels — not only the generic GGUF quants the others load. Ordinary GGUF runs too,
  on the engine's own MLX decoder, with no llama.cpp needed — and so do Prism's ternary GGUF types (`PQ2_0`,
  `PTQ1_0`), which stock llama.cpp refuses. Wherever a format declares its Hadamard rotation (the config, a
  `hadamard.json`, GGUF metadata), `engine/rotation.py` reads it into one contract and checks it against what the
  engine applies; a pack that rotates any other set of weights is refused by name, not run into nonsense.
- **It tells you before the download whether a model will start.** `./llm search` reads a repo's headers and marks
  what will not run, with the reason — a vendor runtime it does not ship, or a ggml type outside upstream's range.
  Checked against `prism-ml/bonsai-2-small`, where llama.cpp only fails at load time.
- **A ceiling on the whole Mac's memory, not just its own.** The others watch their own process; this one refuses or
  trims a request that would push the machine into swap, and says so. See [How it is fast](#how-it-is-fast).
- **Three wire formats on one port.** OpenAI, Ollama and Anthropic — the same loaded model and the same generation
  path, so a tool written for any of them needs no adapter.
- **JSON that is guaranteed, not requested.** `response_format` constrains the sampler, so the reply parses or the
  request fails. Most local servers pass the field to the prompt and hope.
- **On-device multimodal orchestration — the flagship.** Attach a scan, a photo, a recording or a document and it
  is recognised *on the Mac* (OCR via Apple Vision, speech via Whisper, PDF/DOCX/HTML text), then the optional
  **Conductor** splits the task across your installed models by role — a fast model reads and extracts, the senior
  model writes the code — and merges one answer. Each subtask is given only the passages of the attachment relevant
  to it (TF·IDF, so a long document stays small). No cloud at any step. `./llm conduct "add tests for this" --file spec.pdf`.
  `./llm conduct board` shows which subtask went to which model and whether it worked, after the run as well as during it.

Numbers and the full mechanism are in [How it is fast](#how-it-is-fast).

## How it is fast

- **One Hadamard transform per shared input.** The bundle stores one sign vector per input width, not one per
  module. That was verified on load, and a bundle that differs is rejected. So q|k|v, gate|up and qkv|z each run as a
  single fused quantized matmul after one transform, where vMLX does one transform per projection.
- **Compiled layer blocks.** Decode is latency-bound by thousands of small dependent kernels, not only by weight
  bandwidth. `mx.compile`d blocks (norm→Hadamard, gated-delta pre/post, attention pre/post, MLP + residual) cut those
  launches. What is left above the weight-read floor is about a third of the step — measurable per layer with
  `tests/layer_profile.py`, which also shows the whole step reaching 77 GB/s at a short context against 86–88 GB/s
  for any single operation in it.
- **Pinned weights.** The wired limit keeps the weights resident, so macOS cannot compress or swap them.
- **Hybrid-aware prefix cache.** The GatedDeltaNet state can't be rewound, so the engine snapshots it at the start of
  the generation prompt. An agent that resends the whole conversation only prefills the new tail (310 of 340 tokens
  reused in the tool-call test).
- **Prompt-lookup speculative decoding.** When the output repeats text that is already in the context (code edits,
  quotes, tool arguments), the engine drafts the continuation from an n-gram match and verifies it in one weight
  pass. Small batches are padded to MLX's tiled-matmul size, so verifying 15 drafted tokens costs about five decode
  steps. Acceptance is exact: the greedy output is identical to plain decoding, and sampled output keeps the same
  distribution. The hybrid GatedDeltaNet state rolls back by re-running only the cheap recurrence on the accepted
  tokens. It turns off by itself when nothing matches, so prose runs at plain speed.
- **Adaptive, not tuned to one laptop.** The context length is computed at start from RAM, model size and KV cost
  per token (about 45K on a 16 GB Mac; larger machines reach the model's native limit). The wired limit follows the
  GPU budget of the machine, and the vision tower (~0.5 GB) loads only on the first image request.
- **RAM guard.** The engine keeps the whole Mac under a memory ceiling, 88 % by default (`--mem-limit`, or Settings in
  `./llm`). Above ~90 % a 16 GB Mac starts swapping and freezes. Before a request, the guard checks the headroom and
  frees caches; it caps the output to what fits and refuses an oversized prompt with a clear error. During prefill it
  shrinks the chunk size (1024 → 256 → 128), and during generation it checks every 32 tokens. Peak memory while
  loading equals the weights (was +1.7 GB).
- **Last-position logits only** during prefill, chunked prefill, GPU-side top-k/top-p/min-p sampling and a pipelined
  (`async_eval`) decode loop.

A note on numbers: a fanless MacBook Air lowers GPU and memory clocks after a few seconds of full-bandwidth load,
by roughly a third and regardless of engine. Every figure in [Why](#why) is the best of several runs after a
warm-up, so sustained numbers on a hot machine are lower.

## Quick start

```sh
./llm setup        # creates .venv (mlx, tokenizers, jinja2, numpy, pillow)
./llm models       # lists models found in ~/.cache/huggingface/hub
./llm use 1        # select one
./llm open         # new Terminal window: starts the model and opens a chat
```

Double-clicking **`LLM.command`** in Finder does the same as `./llm open`. `./llm setup` is actually optional —
`start`/`open`/LLMBar's Start button create the `.venv` and install `requirements.txt` on first use anyway; the only
thing you need already on the Mac is nothing: when there is no Python 3.10+ (or only an outdated one) a private
CPython (~35 MB, checksum-verified) is downloaded into the data folder first. `./llm check` reports in a second
whether everything is there — Apple Silicon and macOS, Python, the engine libraries, the network (only when
something must be downloaded), free disk, models — and LLMBar shows the same as a banner with *Check again*; a
missing connection is named as such. For a Mac that will never see the internet,
`./build-app.sh --offline` / `./build-dmg.sh --offline` put Python and the libraries' wheels inside the app (+~150 MB).

### Models: search, download, switch

```sh
./llm search qwen3.5            # MLX models on Hugging Face: size, downloads, "engine ✓", fits RAM
./llm pull mlx-community/Qwen3.5-4B-MLX-4bit   # resumable download into ~/.cache/huggingface/hub
./llm fetch https://host/model.gguf            # a source you provide: a .gguf/archive URL, or a magnet (needs aria2c)
./llm run mlx-community/Qwen3.5-4B-MLX-4bit    # Ollama-style: download if needed, start, then chat
./llm run qwen3.5 "two plus two?"              # already installed: one answer and exit
./llm show qwen3.5               # a quick card: format, route, size, context, capabilities
./llm ps                         # the model loaded right now
./llm create coder --from qwen3.5 --system "You are a terse senior engineer." --param temperature=0.2
./llm run coder                  # a named profile: its base model, system prompt and sampling
./llm use 2                      # switch the active model (restarts the engine if it runs)
./llm fav 2                      # star a model (again: unstar) — favourites lead every list and model menu; ./llm fav lists them
```

Downloads resume if interrupted, check free disk space first and skip weights the engine does not use. Set
`HF_ENDPOINT` to use a mirror (e.g. `https://hf-mirror.com`) and `HF_TOKEN` for gated repos. **ModelScope** is a
second source: `./llm search qwen3 --source modelscope` and `./llm pull ms:mlx-community/Qwen3-0.6B-4bit` (the same
folder layout and checks; the Hugging Face token is never sent there; a switch in LLMBar's models tab). Both JANG bundles and
regular mlx-community / lmstudio-community conversions of the dense Qwen3.5 family run on the engine, including tied
embeddings and quantized gate projections.

### GGUF models

GGUF is what Hugging Face, LM Studio and Ollama hand out, and it runs here too — `./llm models` lists the files in your
model folders, in LM Studio's folder and in Ollama's store (read in place, never copied), and
`./llm pull org/name:Q4_K_M` fetches one quantization of a repo (`ms:` for ModelScope).

- **Own decoder (no llama.cpp).** A file whose architecture, quantization and tokenizer the engine implements runs on
  its own MLX decoder: llama and Qwen2/Qwen3 families (Llama 3.x, Mistral, SmolLM2, DeepSeek-R1-Distill-Qwen, Qwen2.5…),
  **Gemma 2** (soft-capped attention and logits, sliding window on every other layer) and **Gemma 3**
  (sliding-window layers, two rope bases, GeGLU), **Granite** and **MiniCPM** (with LongRoPE), and
  **mixture-of-experts** files (Mixtral-style, Qwen3-MoE, Granite-MoE: experts stay stacked and quantized, a token
  runs only its top-k with `gather_qmm`), and the **Qwen3.5 hybrid** in GGUF — `qwen35` (Qwen3.5 / 3.6 / 3.8 dense)
  and `qwen35moe` (Qwen3.5 / 3.6 MoE with its gated shared expert): GatedDeltaNet layers with a recurrent state plus
  gated attention, checked token for token against llama.cpp on Qwen3.5-0.8B and against mlx-lm's Qwen3.5-MoE.
  A hybrid model's state cannot be rewound, so it runs without prompt-lookup speculation and a new turn re-reads
  the conversation instead of trimming to the shared prefix. Quantizations `Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q4_K Q5_K Q6_K F16 BF16 F32` plus
  `Q2_K Q3_K IQ4_NL IQ4_XS`; vocabularies are byte-level BPE or SentencePiece (incl. the dummy space prefix). The
  weights are repacked into MLX's affine quantization when loaded (Q4/Q5/Q8 exactly; Q6_K into 8 bits; Q2_K, Q3_K and
  the IQ4 types are decoded exactly — checked tensor by tensor against llama.cpp's own dequantization — then
  re-quantized per 32 weights to 4 / 5 / 6 bits, so they take more memory than in the file; the ternary `Q2_0`,
  `PQ2_0` and `PTQ1_0` are exactly MLX 2-bit with the block as the group — 64, 128, 128 — so they load bit for bit),
  the tokenizer and the
  chat template are built from the file's own metadata, and it shares the server, the prompt cache, the stop handling,
  the reasoning budget, the memory watchdog and prompt-lookup speculation with the other routes.
- **llama.cpp for the rest.** Any other GGUF (other architectures, IQ1–IQ3 quantizations, MoE with per-expert tensors
  or a shared expert, files with an image projector) goes to llama.cpp's `llama-server` behind the same API. It is
  downloaded only when such a file is chosen (`./llm setup --gguf`); with `gguf_native` off every GGUF uses it.
- **Export to MLX.** `./llm convert <model.gguf> [out]` writes a GGUF as a plain MLX folder — `config.json`, a
  float16 `model.safetensors` (dequantized by the decoder's own unpacking, so the values match what the engine
  runs) and a `tokenizer.json` rebuilt from the file's vocabulary — so a converted model opens with mlx-lm without
  the GGUF around. llama / Qwen2 / Qwen3 for now.
- **How close.** Against llama.cpp on the same files (logits on 11 prompts, 24-token greedy continuation): Qwen2.5 0.5B
  and 3B, DeepSeek-R1-Distill-Qwen 1.5B and SmolLM2 135M agree on the top token on every prompt (log-probabilities
  within 0.02–0.08) and on 24 of 24 greedy tokens; Llama 3.2 1B agrees on 10 of 11 prompts (≤ 0.18). Gemma 3 1B,
  Granite-MoE 1B-A400M and MiniCPM4 0.5B give token ids identical to llama.cpp on every test string (English,
  Russian, CJK, code, emoji, special tokens), the same top token everywhere and the same 32 greedy tokens on most
  prompts (a few differ at near-tied tokens, log-probabilities within ~0.3). Activations are kept in float32
  between layers, as ggml does.
- **How fast** (M5 MacBook Air, 16 GB, Q4_K_M, a busy machine so ±10 %): small models decode on par with llama.cpp
  (Qwen2.5 0.5B ~190–210 tok/s); on a 3B model the engine is ~13 % behind (22 ms against 19.5 ms per token — MLX's
  4-bit format spends 5 bits per Q4_K weight where Q4_K spends 4.5). Rewriting a file, where the answer copies the
  prompt, runs at ~145 tok/s against 46 without speculation (×3.2); llama.cpp's own `ngram-mod` is faster on pure
  copying (~600 tok/s), without it llama.cpp does ~55.

### Sleep and the SSD prefix cache

- **Auto-sleep.** After 15 idle minutes (configurable, 0 = never) the engine unloads the weights and gives about 7 GB
  back to macOS. The next request wakes it in about 2 s.
- **SSD prefix cache.** The KV and recurrent state at two restore points per request (the end of the system prompt and
  the start of the answer) is written to `~/.cache/ai-llm-engine/prefix/` (configurable) when the model goes to sleep
  or the server shuts down cleanly — not after every single message, since a growing conversation's snapshot point is
  different every turn and writing the whole thing to disk each time would be wasteful SSD wear for a cache that's
  only a speed optimization. The budget is 8 GB by default (set it to `"auto"` for 10% of free disk space, or 0 to
  turn the cache off), and the least recently used entries go first. A long
  agent system prompt is prefilled once and then restored from disk across sleeps, restarts and model switches, with
  output identical to a cold run.

### Menu-bar app (optional)

```sh
./build-app.sh && open LLMBar.app      # ONE app: panel + editor + voice chat + widget (engine + CLI bundled)
./build-dmg.sh                         # docs/LLMBar-1.1.dmg — drag-to-Applications installer
```

> **Prebuilt download:** [LLMBar.dmg](https://github.com/dsavenk0/AI-llm-Engine/releases/latest/download/LLMBar.dmg) (direct download of the latest release).
>
> A downloaded copy is blocked once by Gatekeeper, because the build is signed ad hoc rather than notarized:
> allow it in **System Settings ▸ Privacy & Security**, or run `xattr -dr com.apple.quarantine
> /Applications/LLMBar.app`. Building it yourself avoids this entirely — `build-app.sh` clears the flag.
>
> **Signing** has two modes, one switch for both scripts: `--sign adhoc` (the default — no Apple account, works on
> the Mac that built it and on CI) and `--sign developer-id` (a *Developer ID Application* certificate, the
> hardened runtime and a secure timestamp; the one certificate in the keychain is found by itself, or name it with
> `LLMBAR_SIGN_IDENTITY`). `./build-app.sh --sign status` shows what would be used. To ship a DMG that opens with
> no warning: `xcrun notarytool store-credentials <name>` once, then
> `LLMBAR_NOTARY_PROFILE=<name> ./build-dmg.sh --sign developer-id` — it signs, notarizes and staples.

#### Release credentials: Google OAuth and Apple Developer ID

These are release-builder settings. End users should not have to create either credential.

**Google Desktop OAuth client ID (`LLMBAR_GOOGLE_CLIENT_ID`)**

1. Open [Google Cloud Console](https://console.cloud.google.com/), create or select the release project, then enable
   the Google Drive, Google Sheets, Google Docs, Gmail and Google Calendar APIs under **APIs & Services ▸ Library**.
2. In **Google Auth Platform**, complete **Branding**, choose the audience, and add the required scopes under
   **Data Access**. While the app is in *Testing*, add the accounts that may sign in under **Audience ▸ Test users**.
3. Open **Google Auth Platform ▸ Clients**, choose **Create client**, select **Desktop app**, and create it.
4. Copy the client ID ending in `.apps.googleusercontent.com`. A desktop app is a public OAuth client: do not bundle
   or depend on a client secret. LLMBar uses PKCE, a random `state`, and a loopback redirect on `127.0.0.1`.
5. Inject the public ID only when making a release build:

   ```sh
   LLMBAR_GOOGLE_CLIENT_ID="123456789-example.apps.googleusercontent.com" ./build-app.sh
   LLMBAR_GOOGLE_CLIENT_ID="123456789-example.apps.googleusercontent.com" ./build-dmg.sh
   ```

   Without this variable the Workspace connector and its OAuth controls remain dormant; browser automation continues
   to work through DOM, vision and Accessibility without Google authorization. Never commit user tokens or a client
   secret. Before a public release, complete Google's verification requirements for the sensitive scopes in use.

Google's canonical references are [OAuth for desktop apps](https://developers.google.com/identity/protocols/oauth2/native-app)
and the [production-readiness checklist](https://developers.google.com/identity/protocols/oauth2/production-readiness/overview).

**Apple Developer ID and notarization**

1. Join the [Apple Developer Program](https://developer.apple.com/programs/). In Xcode open
   **Settings ▸ Accounts ▸ Manage Certificates**, press **+**, and create a **Developer ID Application** certificate.
   Alternatively, create the same certificate in **Certificates, Identifiers & Profiles** on the developer website
   with a certificate-signing request from Keychain Access, then install the downloaded certificate in the login
   keychain. Keep its private key private.
2. Confirm that the signing identity is available and see what the build will select:

   ```sh
   security find-identity -v -p codesigning
   ./build-app.sh --sign status
   ```

3. Create an app-specific password at [account.apple.com](https://account.apple.com/), then store notarization
   credentials in Keychain. The command asks for that password interactively:

   ```sh
   xcrun notarytool store-credentials LLMBAR_NOTARY \
     --apple-id "release@example.com" \
     --team-id "YOUR_TEAM_ID"
   ```

4. Build the release. The scripts apply the hardened runtime and secure timestamp, submit the DMG to Apple's notary
   service, wait for the result, and staple the ticket:

   ```sh
   LLMBAR_NOTARY_PROFILE=LLMBAR_NOTARY ./build-dmg.sh --sign developer-id
   ```

5. Validate the result before upload:

   ```sh
   codesign --verify --deep --strict --verbose=2 LLMBar.app
   spctl --assess --type execute --verbose=4 LLMBar.app
   xcrun stapler validate docs/LLMBar-1.3.dmg
   ```

Do not commit an Apple password, exported private key, or notarization credentials. See Apple's guides to
[Developer ID distribution](https://developer.apple.com/documentation/xcode/packaging-mac-software-for-distribution)
and [notarizing macOS software](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution).

LLMBar is the lightweight UI of the engine. It lives in the menu bar as a small `Ai_` icon. Click the icon to open a
frosted-glass panel right under it; click again, press Esc or click elsewhere to hide it (the model keeps running).
Double-clicking the app opens the same panel. If the icon is hidden behind the notch or another app's menus, ⌘-drag it
closer to the clock; its position is remembered. The panel follows a dark or light theme. It has five tabs:

- **Engine:** status, last-request speeds, the RAM guard meter, a token ledger for the session and all time (cache
  hits, averages, history chart), and a **memory card**. The card is one bar for the whole Mac: model weights, context
  (KV cache), recurrent state with prefix snapshots, engine buffers, the engine process, other apps and free memory,
  with the RAM-guard limit marked.
- **Monitor:** E- and P-core load, thermal state, GPU load and memory, and the memory breakdown, each with graphs.
- **Models:** installed models with one-click switching, plus hub search and download with progress.
- **Settings:** context, output, reasoning, images, speculation, RAM limit, sleep, SSD cache, port, LAN, API key,
  language and theme. An Advanced section holds sampling, draft length, n-gram, MLX cache, prefill chunk and image
  size. Every setting has a hint.
- **Tools:** chat, coding agent, connecting an editor, logs, tests and benchmarks.

<p align="center">
  <img src="docs/assets/screenshot-engine.png" width="280" alt="Engine tab: status, token ledger, memory card">
  <img src="docs/assets/screenshot-monitor.png" width="280" alt="Monitor tab: CPU, GPU and memory graphs">
  <img src="docs/assets/screenshot-models.png" width="280" alt="Models tab: installed models, hub search and download">
</p>

It polls only while the panel is open and does all its work through `./llm`. Built from a checkout, it uses that checkout. Installed
from the DMG on another Mac, it runs its bundled copy and keeps its config and `.venv` in
`~/Library/Application Support/LLMBar`. On the first Start it creates them, which needs Python 3.10+ and internet.

## CLI

<p align="center">
  <img src="docs/assets/lumo-en.svg" width="620" alt="Lumo, the mascot, greets you in the terminal with a tip of the day">
</p>

`./llm` opens with **Lumo**, a small glowing creature grown out of LLMBar's orb. In a capable TTY its eyes glance
and blink; model selection, search, settings, Knowledge, browser-assistant and editor flows use their own tip pools.
`LLM_NO_ANIMATION=1` or `LLM_REDUCE_MOTION=1` keeps the final static frame.

```
./llm ["question"]         a new chat (a quoted question starts it); starts the model when needed
./llm -c | -r [N|id]       continue the last chat | pick a saved one (or open that one)
./llm -p "question"        one answer to stdout for scripts; a piped stdin is added (cat log | llm -p "why?")
./llm chats [rm N]         list the saved chats / delete one
./llm menu                 interactive menu
./llm --version            the version
./llm help [<command>]     every command, grouped; one command's usage and flags
./llm <command> --help     the same, for one command, before running it
./llm completion zsh|bash  a tab-completion script: source <(./llm completion zsh)
./llm open | up            new window with chat | start + chat + menu in this terminal
./llm start|stop|restart|status|chat|bench|logs
./llm service install      optional background service (launchd): the API is up after login, restarts on a crash
./llm update [--check]     is there a newer release on GitHub? (--check reports; else downloads & opens the .dmg)
./llm models | use <n>     discover / select models
./llm check [--json]       is everything there to run the engine? (Python, libraries, network, disk, models)
./llm web search "<q>"     web search + the top pages as one JSON line (what the voice chat uses)
./llm web research "<q>" [--mode quick|smart|deep] [--focus …] [--json]   cited multi-source research
./llm install-cli          an `llm` command for any folder (a shim in ~/.local/bin; --uninstall removes it)
./llm menu                 the menu: grouped actions, Enter = new chat; New chat / Continue a chat… open in new windows
./llm inspect [<#|name>]   what is inside a model, from its headers: layers, storage types, bits per weight, biggest tensors
./llm read <file>          extract text from a PDF/DOCX/PPTX/HTML/text document (or OCR a scan/image) to attach as a source
./llm knowledge …          document libraries the chats can search: create, add, search, delete (see Knowledge)
./llm transcribe <audio>   on-device speech-to-text with Whisper (MLX); install once with ./llm setup --audio
./llm say "<text>"         on-device text-to-speech with Kokoro (MLX): plays it and saves a WAV
./llm agent [dir]          the chat with a project attached (= ./llm --project dir)
./llm connect [client]     register the model in Continue, Kilo Code or opencode
./llm free                 quit vMLX / oMLX / Ollama to free memory
./llm steer [repo|folder]   apply an activation edit (and fetch its base model) · `steer off`
./llm test                 unit + integration tests
./llm perf [--save] [--long-context]   performance suite vs the saved baseline (64K/128K prefill, opt-in)
./llm eval [--save]        accuracy suite (math / code / sanity) vs the saved baseline
./llm calibrate [--apply]  find the largest context that actually prefills on this Mac
```

Language is English by default and Russian when the system locale is Russian. You can force it with `LLM_LANG=ru` or
in Settings.

### The terminal chat

`./llm` (or `./llm chat`) is **one chat** that talks and, when a project is attached, works on it — there is no
separate "agent mode". The command line uses Claude Code's names where Claude Code, Codex and Gemini CLI agree:
`llm "question"`, `-c` / `--continue`, `-r` / `--resume [N|id|name] ["question"]`, `--fork-session`, `-n` /
`--name`, `-p` / `--print` (piped stdin is added) with `--output-format text|json` and `--max-turns N`,
`--no-session-persistence`, `-m` / `--model`, `--append-system-prompt`, `-v` / `--version`; plus `--project <dir>`
(`-C`) and `--auto`. Inside: `/help`, `/new` (`/clear`), `/chats` (`/resume`), `/fork`, `/status`, `/model`,
`/compact`, `/diff`, `/exit`, and `@path` adds a file's text to the message. A file or folder dragged into the
window arrives as its escaped path (Terminal, iTerm and the editor's terminal type it so); a line that starts with
such paths is a drop (`agent.dropped`): files and pictures go with the text typed after them, or with the next
message, and a folder opens as the project after a yes.

- **Many chats, saved as they go.** Each chat is a JSON-lines file in
  `~/Library/Application Support/LLMBar/sessions/`; every message is written the moment it exists, so Ctrl+C, a
  crash or a closed window loses nothing (tool calls cut off mid-turn are closed as cancelled when the chat is
  reopened). `/chats` lists them, `/open N` continues one, `/rename [N] <title>`, `/delete N`, `/new`; from the
  shell `llm chats`, `llm chats rm N`, `llm -r`. Chats unused for 30 days, and beyond the newest 100, are removed
  when a new chat starts.
- **A project on request.** Without a project the model has no file tools; `/project` attaches the folder the
  chat was started in (`/project <dir>`, `/project off`), or the model asks for it with `attach_project` and you
  answer yes or no. The chat remembers its project and reopens on it.
- **Interrupting.** Ctrl+C stops the answer (or the running tool) and keeps what was written; Ctrl+C twice in a
  row at the prompt leaves. A reply that starts repeating itself is cut, the same tool call three times in a row
  stops the turn, each reply is capped at 8192 tokens and given up after 300 s without output, and after 30 steps
  the chat asks before going on (harness/guard.py).
- Asking in plain words for a picture or to hear something read back calls the image/speech modules once they
  are installed; `/draw <prompt>` and `/speak <text>` do the same directly. `/image <path> [question]` asks about a
  picture, `/retry` asks the last question again, `"""` starts and ends several lines. `/help` lists everything.

## API

OpenAI-compatible on `http://localhost:8090/v1`:

- `POST /v1/chat/completions` supports streaming, `reasoning_content`, tool calls (the model's XML format is converted
  to OpenAI `tool_calls`) and images (`image_url` with a data URI, http URL or file path).
- Thinking is controlled with `chat_template_kwargs.enable_thinking`, `reasoning_effort` (`low`, `medium`, `high`→`xhigh`)
  or `thinking: {type: "disabled"}`. When a request doesn't say, the model gets **its own template's default**
  (`--thinking auto`): on for Bonsai-27B, off for the small Qwen3.5 models, whose authors ship them with reasoning
  disabled — forcing it on is what makes a 0.8B write hundreds of tokens of "Thinking Process" before answering
  7 + 5. Models without a reasoning mode or a vision tower simply ignore those options (an image gets a clear 400).
- Sampling comes from the bundle (`jang_config` modes, else `generation_config.json`), and for a bundle that ships
  neither, from the Qwen3.5 family presets (temperature 1.0 / top-p 0.95 / top-k 20 when reasoning, 0.7 / 0.8 / 20
  with presence penalty 1.5 otherwise) — never "temperature 1.0 over the whole vocabulary", which sends a small model
  rambling. A runaway reasoning phase is cut off by a token budget (`--think-frac`) or by detecting a repeating loop,
  and the answer is then produced from the closed reasoning; `think_forced` in a request's stats says if that happened.
- `GET /v1/models`, `GET /health` (state, memory breakdown, cache, last request speed) and `GET /v1/stats` (token
  statistics for the session, all time and recent requests).
- The memory breakdown is also printed by `./llm status`. The engine's own footprint is measured like Activity
  Monitor does (`phys_footprint`, which includes Metal memory that RSS misses).

The **Ollama API** is served from the same port, so a tool that speaks to Ollama needs no adapter — point it at
`http://localhost:8090`: `POST /api/chat` and `POST /api/generate` (streaming NDJSON or one object; `options`,
`tools`, `images` and `think` are translated), and `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version`.
It is the same loaded model and the same generation path as the OpenAI route.

The **Anthropic Messages API** is native, not a wrapper: `POST /v1/messages` (streaming SSE —
`message_start` → `content_block_*` → `message_delta` → `message_stop` — or one message object) with `system`,
`stop_sequences`, `tools` (`input_schema`), `tool_use`/`tool_result` and `thinking` translated to the engine, and
the reply returned as Anthropic `thinking`/`text`/`tool_use` content blocks. Auth takes `x-api-key` as well as
`Authorization: Bearer`. The same loaded model, again on the one generation path.

**Structured output** is enforced, not requested. `response_format: {"type": "json_object"}` or
`{"type": "json_schema", "json_schema": {"schema": {...}}}` — and Ollama's `format` ("json", or the schema
itself) — constrain the sampler itself: at every step it takes the token the model ranks highest *among those
that keep the answer valid*, and the reply ends the moment the document is whole. So the answer parses or the
request fails; it is never prose, and never half a document. Of JSON Schema it enforces `type`, `properties`,
`required`, `additionalProperties`, `items` and `enum`; a schema using anything else is refused with a 400 that
names the part, before the model is woken, rather than being half-applied. Speculation is off while a constraint
is active and no reasoning block is opened. It costs about 10 % of decode speed.

**Embeddings**: `POST /v1/embeddings` (`input` as a string, a list of strings or token ids; `encoding_format`
`float` or `base64`) and Ollama's `POST /api/embed` and `POST /api/embeddings`. The vector is the loaded model's
own final hidden state at the last token, L2-normalized — nothing extra is downloaded or loaded. Read the caveat
in `Engine.embed`: unless the loaded model was trained for retrieval, these vectors compare texts *this same
model* embedded and should not be expected to match a dedicated embedding model. `dimensions` is refused with
the model's real width instead of truncating a vector that was never trained to be truncated.

Any `model` name is accepted, since the server hosts exactly one model.

`POST /v1/chat/completions` also takes `repetition_penalty` (1.0 = off; 1.05–1.2 divides the score of tokens
already written — `presence_penalty` alone cannot break a closed cycle), and an answer that visibly loops (the same
chunk repeated back to back) is cut off by the engine itself instead of running to the token limit.

**Several requests in one pass.** Served one at a time, four clients get the same total throughput as one
(1.01×), because most of a decode step is reading the weights and every request reads them again. `--batch-window
<ms>` merges requests that arrive within that window into a single forward pass, so the weights are read once for
the batch: measured 1.70× at two requests, 2.51× at four, 2.48× at eight (`tests/bench_batch.py`). It is off by
default, and a pass that ends up with one request runs the ordinary path instead — which keeps the prefix cache
and speculation a merged pass has to give up. Requests carrying images, a reasoning block or a `response_format`
are never merged. `--batch-max` caps a pass (8).

**Who goes first.** Everything that uses the model — chats, agents, the editor, voice, the browser assistant,
embeddings — waits in one queue. A request may say how urgent it is with the `X-Priority` header (or a `priority`
field in the body): `interactive` runs before `normal` (the default) and `normal` before `background`, in arrival
order within each; a request promoted one step for every 30 s it has waited, so background work is delayed, never
starved. LLMBar's voice and the browser assistant send `interactive`. While the Mac is past its RAM limit,
`background` requests wait (up to a minute) instead of adding to the pressure, a merged pass takes fewer requests,
and an idle engine gives back what it can without unloading — freed buffers, restore points, then the conversation
cache, which is written to the SSD prefix cache first. `GET /health` shows the queue (`scheduler`) and where memory
is and what can be given back (`memory_manager`).

Engine switches (also in LLMBar's settings): `--log-level error|warning|info|debug|trace` (every line is tagged
`[request]`, `[memory]`, `[model]`, `[cache]`, `[sleep]`, `[quality]` or `[error]`), `--fallback-model off` (a request
naming another model gets `404 model_not_found` instead of being answered by the loaded one),
`--prefill-guard off` (skip the memory pre-check of long prompts). `GET /health` reports `progress` while a long
prompt is prefilled — a 20k-token agent prompt takes minutes on a 27B model, and LLMBar shows it. Proxy settings
(`proxy_http`, `proxy_https`, `no_proxy`, `ca_bundle`) become the variables `urllib` and `ssl` read, so downloads,
hub search and the agent's web tools follow them; the engine on this Mac is never proxied.

### Images from text (optional module)

`./llm setup --images` installs [mflux](https://github.com/mflux-community/mflux) (FLUX and others on MLX) into its own
environment, `./llm image "a lighthouse at dusk"` writes a PNG, and with the engine started `--images on` (or the
*Image API* switch) `POST /v1/images/generations` answers with a base64 PNG. The language model is unloaded while an
image is made, so the two never share memory. `model: "auto"` (the default) selects a quantized FLUX.2 Klein 4B or
Z-Image Turbo profile from unified-memory size; MFLUX resolves a complete local/Hugging Face cache first and
downloads the selected weights on first use. Chat asks before that download, shows a staged image skeleton, offers
a chooser when several compatible cached models exist, and saves the result under `.llm/images/` with a separate
**Save a copy…** action. MFLUX model families are dispatched to their own CLI entry points rather than all being
sent through `mflux-generate`.

### Activation edits (optional)

Some repositories ship an *edit* instead of weights: one direction in the model's hidden space and a strength, for
example [`rariruluis/ternary-bonsai-2-27b-mlx-runtime-abliterated`](https://huggingface.co/rariruluis/ternary-bonsai-2-27b-mlx-runtime-abliterated).
`./llm steer <repo|folder> [--alpha A]` downloads it **and the base model it was made for** (the exact revision it
names, when that model is not installed), selects that model and applies the edit at inference:
`y -= α · (y·d) · d` on what every layer writes into the residual stream, accumulated in float32. The quantized weights
stay as they are; α = 0 is the unmodified model. It is per model, works on the native routes (the Qwen3.5 hybrid and
the own GGUF decoder), `./llm steer off` removes it, `/health` shows `steer`, and a direction of the wrong size is
refused at start (it belongs to one model). The SSD prefix cache of a steered model is kept separate. A research and
red-teaming tool for models you own.

### Sub-agents

`/agents` lists the agents and what this chat has started; `/agents <name> <task>` opens one **in its own Terminal
window**: you watch it work there and answer its questions there (its approvals are its own). When it is done it
writes its report and the window closes; the chat shows `● #N name finished` and the report goes to the model with
your next message (`/agents result N` shows it). From the chat: `/agents stop N` (it still reports what it had),
`/agents say N <message>` (read before its next step; to a finished agent: it goes on in a new window, same
conversation), `/agents show N` (its window to the front), `/agents log N`, `/agents retry N`. The prompt shows how
many are working (`⚙2`, `? 1` when one waits for you). Agent windows run at the engine's `background` priority,
so the chat is answered first. A report that arrives after the chat was closed comes in when it is reopened.

The model can hand a task over itself with `run_agent`; that agent works inline, its steps shown, since the model
waits for the report anyway. Definitions are Markdown with front matter, Claude Code's `.claude/agents/` format
(`name`, `description`, optional `tools` — Claude Code's tool names such as `Read`, `Grep`, `Bash` are understood):
`.llm/agents/` and `.claude/agents/` of the project, `~/.llm/agents/`, `LLM_AGENTS_DIRS`, and the built-in
`explorer` (read only), `reviewer` (read only plus commands) and `fixer` (all tools). `/agents new <name> <what it
does>` has the model write one (you approve the file), `/agents show|rm <name>`. Code: harness/agents.py
(definitions), agent.py `Run` / `WindowRun` / `SubAgent` / `agent_window`.

### Working on a project

With a project attached (`/project`, `./llm --project <folder>` or `./llm agent [folder]`) the chat is a coding
agent that needs only this engine, with no VS Code and no Kilo. It can list,
read and search files, write files, make exact edits and run shell commands, all scoped to the folder. Writes, edits
and commands show a diff or the command line and ask first. A command that only reads (`ls`, `cat`, `grep`, `rg`,
`find` without `-exec`/`-delete`, `git status|diff|log|show`, piped into each other; `agent.read_only`) runs without
asking. Answering `a` says yes to that kind until the chat ends — file edits, or one program's commands
(`npm test`, `git add`: `agent.command_kind`); `/auto` (or `--auto`) approves all edits and commands. Dangerous
commands (`DANGEROUS_PATTERNS`: `git push`, `rm -rf`, `sudo`...) ask every time. It speaks the user's language.

Optional extras, each off until you ask (nothing is contacted or added to the prompt by default):

| Command | What it does |
|---|---|
| `/web on` | `web_search` and `web_fetch`: search the internet (DuckDuckGo, no key; `LLM_SEARCH_URL` for a SearxNG) and read pages as clean text. Private/LAN addresses are refused; one question per session before anything goes out. Plus `web_research`: several queries at once over the sources that suit the question — DuckDuckGo, Wikipedia, GitHub, arXiv, OpenAlex, Hacker News, Stack Exchange, through their documented APIs (`GITHUB_TOKEN` optional) — merged, de-duplicated and ranked without a model, the best pages and PDFs read by their relevant passages, and numbered sources `[S1]…` the answer cites (an ID the model invents is dropped; a source only found, not read, is marked so). Modes `quick` / `smart` / `deep` are ceilings (queries, pages, rounds, seconds), not targets; the loaded model plans the queries and names what is still missing, without it one deterministic round is done. `web_search` takes an optional `focus` (`docs`, `academic`, `news`, `discussions`, `auto`). |
| automatically, with a project | `server_start` / `server_logs` / `server_stop` and `browser_open` / `browser_act` / `browser_screenshot` — the code editor's web-page check (see *Checking a web page* below): a dev server in the background (asked like a command, `a` allows that program until the chat ends), a hidden WebKit page read as text and element refs, clicks and typing, screenshots shown to a model that sees images (by file path, so the saved chat stays small). Pages off this Mac ask like `/web`. |
| `/mcp add context7`, `/mcp on` | MCP servers from `.llm/mcp.json` (stdio or HTTP): Context7 for current library docs, [Stitch](https://stitch.withgoogle.com/) for UI designs (`/mcp add stitch`, key in `STITCH_API_KEY`). Switch whole servers or single tools; `/mcp` shows status and what the tool definitions cost per request. |
| `/workers add openrouter`, `/workers on` | `delegate`: hand a self-contained sub-task to another model — any OpenAI-compatible endpoint (OpenAI, Anthropic, Gemini, a second local engine) or a CLI agent — configured in `.llm/workers.json`. Keys come from environment variables; the worker sees only the task and the files you approve, and each hand-off asks first. |
| `/fix-tests [command]` | Runs the tests, gives the model only the failing tests with tracebacks, lets it edit (each edit still asks), re-runs. Stops on green, after 5 rounds, or when two attempts change nothing. |
| `/memory`, `/remember <note>` | Standing project instructions from `.llm/memory.md`, `AGENTS.md` or `CLAUDE.md`. |
| `/skills`, `/skill show\|new\|save\|rm`, `$name` | **Saved skills** in the Agent Skills format Codex and Claude Code use (a folder with `SKILL.md`: name, description, instructions; optional `scripts/`, `references/`). Found in `.llm/skills`, `.agents/skills`, `.claude/skills` of the project and `~/.llm/skills`, `~/.agents/skills` (other tools' folders such as `~/.codex/skills` or `~/.claude/skills` when named in `LLM_SKILLS_DIRS`); saved only to `.llm/skills` (project) or `~/.llm/skills` (personal). The prompt carries a short catalog; the assistant loads a skill with `use_skill` when the task matches, `$name` puts one into the turn, and you can ask in words to create, change or delete one — every save or delete is approved (a personal one even in `/auto`). `/skill save <name>` turns the conversation into a skill. |
| automatic | `.llm/map.md` — a model-free map of the project (rebuilt only when files change) and `.llm/session.md` — the agent's own notes, saved on exit and read at start, so a restart does not re-scan the project. `/map` and `/save` do it on demand. |
| `/compact` | Long sessions are compacted automatically at 70% of the context window; this does it now. |

A `.llm/mcp.json` or `.llm/workers.json` that came **with the project** is shown first (the programs it would run, the
addresses, the environment variables that go into requests) and needs a yes — once per file content, even in `/auto`.
Your own `~/.llm/` configs are not asked about.

### Code editor (optional, native)

The editor is a **module of the one LLMBar app** (`./build-app.sh` builds it; there is no separate editor app). LLMBar's
`</>` button (header) and the *Code editor* tool open it, each time in a new window; `./llm ui [folder]` does the same
from the terminal (it sends the `llmbar://editor?root=…` link). Nothing of it is created until the first window, it can be
switched off as a whole in LLMBar's settings (*Code editor module*), and its own parts are modules too (Files, Outline,
Changes/git, Assistant, Problems, Terminal). Its theme is LLMBar's theme, one setting for everything:

- **Two layouts:** chat-first (chats, the conversation with *Explored…* activity, questions with options, approvals,
  files on the right) and a classic editor (file tree, tabs, outline, assistant). Switch with ⌘E.
- **Assistant:** an agent that searches and reads the project, asks you when something is ambiguous, and edits or runs
  commands only after your approval (a diff or the command is shown first). Attach files to a message with 📎.
- **Modes** (the button left of the message box, Shift+Tab cycles): *Manual* asks before every edit and command;
  *Edit automatically* applies file edits right away and still asks for commands; *Plan* explores the project,
  presents the plan as an approval card, and — once approved, in the same conversation — continues applying its
  edits automatically (commands still ask); rejecting it keeps the conversation in Plan mode to refine the plan.
  *Auto* also runs every command (and starts dev servers) without asking — only the dangerous ones (`rm -rf`, `sudo`,
  `git push`, … the terminal agent's list) still ask, as the terminal's `/auto` does. **Effort** is the model's reasoning level (off, then the levels its
  template offers).
- **Context:** a ring shows how much of the model's window the conversation fills; **Compact** folds older turns into
  a short note (the same two-stage compaction as the terminal agent). Chats are renamed and deleted from the ⋯ menu.
- **Editor:** syntax colours and an outline for ~40 languages, line numbers, problems underlined as you type
  (built-in checks, plus `swiftc -parse`, `node --check`, `bash -n` … when installed), unsaved-changes protection.
- **Problems and terminal:** ⌘J. Send a problem, or terminal output, to the assistant with one click. Several
  terminals (a plus in the strip, each its own shell). Type errors from `mypy` (Python) and `tsc` (TypeScript) join the
  problems when those tools are installed.
- **Command palette:** ⇧⌘P — a few letters find any command of the File and View menus (the list is the menus).
- **Large files:** over 2 MB a file opens as a read-only head of 256 KB (and is never saved from the editor).
- **Git:** changes, diff, commit selected files, push (always asks first; it uses your own git credentials). ↶ on a
  file (or *Discard all*) puts it back to the last commit and deletes new files — after a confirmation that says what
  is lost. The branch menu in the toolbar switches or creates branches. **GitHub** (through the `gh` tool): sign-in check, open
  pull requests, create a pull request or a repository — both ask first.
- **Message box:** Enter sends, Shift+Enter starts a new line; attach files from anywhere (or paste/drag them), images
  (switch *Images* on for a model with a vision tower — it restarts the model) and **dictate** with the microphone
  button (the system speech recogniser, on-device when the language supports it).
- **Model:** the toolbar menu starts and stops the model and switches between the installed ones (the same
  `./llm start|stop|use`).
- **Web:** the globe button (off by default) lets the assistant search the internet and read pages; every request is
  shown in the conversation. A `web_research` run shows its stages live in the activity row (planning, searching for
  …, reading <sites>, checking what is missing, then how many pages were read and sources found).
- **Pictures:** the assistant can draw (`generate_image`). On first use Chat asks before preparing MFLUX and fitting
  model weights; a skeleton reports progress, then becomes the downloadable picture saved under `.llm/images/`.
- **Checking a web page:** asked to check an interface, the assistant runs it and uses it like a person.
  `server_start` starts the dev server in the background — it asks first, like any command — waits until it listens
  and keeps its log (`server_logs`); servers end with `server_stop`, after 30 idle minutes, or with the editor, even if
  it is killed. `browser_open` loads the page in the editor's **Preview** tab — the tab opens by itself, shows an
  *Assistant* badge, and every click flashes on the page, so you watch the check as it happens (the terminal chat
  uses a hidden WebKit view instead, `app/webprobe`; both run `app/core/PageDriver.swift`) — and returns its visible text, its interactive elements as refs (`e1`, `e2`…) and what it reported:
  console errors, uncaught exceptions, failed requests. `browser_act` clicks, types (with Enter), presses keys,
  scrolls, goes back or reloads, then reads the page again; `browser_screenshot` saves a PNG under
  `.llm/screenshots/`, shows it in the conversation and to a model that can see images — one that cannot gets what
  the on-device OCR reads in it. Pages on this Mac (`localhost`, `127.0.0.1`, `*.localhost`, project files) open
  freely; any other address asks. Plan mode only looks (open, screenshot, logs). The page helper ships with the app;
  a source checkout builds it on first use with `swiftc`.
- **Skills:** the same saved skills as the terminal agent (`/skills`, `/skill show|new|save|rm`, `$name` in the
  message box, or ask in words); a save shows the skill as an approval card first, a deletion always asks.
- **Assistant tools (MCP)** (opt-in module, *Assistant Tools (MCP)* in the Modules menu): connect MCP servers so the
  assistant can use their tools on the open project. A small catalog (context7, Stitch) and your own servers — a
  program over stdio (`command`/`args`) or a streamable-HTTP URL. The tools run with the project as their working
  directory, so they act on this code; every call asks for your approval, and a server is contacted only when you
  press *Test* or the assistant uses it. The servers live in the workspace `.llm/mcp.json`, trusted per content.
- **Model source:** the assistant can use another OpenAI-compatible server — another computer running this engine
  (`https://…/v1`, an API key), OpenRouter — from the toolbar menu. The key is kept in the Keychain; messages and
  attached files go to that server, which is why it asks.
- **Preview** (opt-in module): a browser pane for the page you are editing — a project `.html` file reloads when you
  save, or any `http://localhost:…` dev server.
- **Look:** System / Light / Dark with a palette in the family of LLMBar's (opaque, for reading).

The editor talks to a small local backend (`ui/server.py`, stdlib only, localhost + a random token, paths confined to
the project) that the app starts and stops itself.

### LLM Voice (optional, native)

A **module of the same LLMBar app**: a quick chat that works as a voice assistant by default — it listens when it
opens, you speak, it answers short and aloud; or type, and attach files and pictures to a message (text files are sent
with it, pictures go as image parts and are dropped with a note if the model has no vision). Its window exists only
while you use it: LLMBar's header and tool row have a button for it, it can be switched off in the settings (*Voice chat
module*), and it follows LLMBar's light / dark theme. Speech goes through the system recogniser (on-device when the language
supports it), spoken answers use the system voice; the model is the engine's usual one — the app starts the selected
model (or the first installed one that fits) through the same `llm` command when none is running. It is an ordinary
window — close and minimise buttons, resizable, *Keep on top* in its menu — in LLMBar's glass style (light, dark or
system, with the same transparency setting), and it reads LLMBar's settings (`.llm/config.json`). Under the sphere it
shows which model is selected and its state (ready / asleep / not running); while the weights are read into memory
there is a progress bar with the bytes the engine process holds so far, and a sleeping engine is woken on open. The first run asks for the microphone and speech-recognition permissions.

- **Dialog mode** (menu, on by default): after each answer the microphone opens again by itself, so a conversation
  needs no button presses; it ends on a long silence, a click on the sphere while nothing is said, or a typed message.
  **Barge-in:** start speaking while a reply is being read and it stops and listens (echo cancellation keeps it from
  hearing its own voice), then answers the follow-up — ChatGPT-style, no button needed.
- **The whole conversation** goes with every question (oldest turns dropped only past a budget), so follow-ups
  ("and its population?") refer to what was just said.
- **The web** (menu, on by default): a question about news, weather, prices, scores or "today" is looked up — the
  model proposes a query, with keyword cues in five languages when a small model stays silent, `llm web search`
  fetches the results and the top pages, and the answer is built from them; a failed lookup is said honestly. Only the
  search query leaves the Mac (to DuckDuckGo).
- **Pictures:** asking for one ("generate an image of a lighthouse at dusk") draws it with the installed image
  module and shows it in the conversation — on automatically once that module is installed, no separate switch,
  since unlike the web there is nothing to leave on by mistake.
- **Languages:** the menu's *Recognition language* picks the one the system recogniser hears (English, Russian,
  German, French, Spanish — Spain or Latin America —, Chinese, Japanese). *Any language — Whisper detects it*
  transcribes every utterance with Whisper, which recognises the language itself, so Spanish, Russian and English can
  alternate in one conversation without touching the menu (needs `./llm setup --audio`; without it the system text
  is used). The answer comes in the language you spoke and is read in a voice for that language.
- **Voice commands:** saying "stop"/"cancel" or "new conversation" (English, Russian or Spanish — "para", "basta",
  "nueva conversación") as the *whole* thing you
  say acts on it right away instead of being sent to the model — a word like "stop" inside a real question is
  never mistaken for one.
- **History:** a clock button at the top left opens saved conversations — open, rename, delete; the model menu under
  the sphere is always there (favourites, any installed model).

**Desktop widget** (macOS 14+): the app carries a WidgetKit extension in two sizes. The small one is the orb: a click
opens the chat, the app starts the model and listens at once. The wide one shows the selected model and whether it is
up, a large sphere (a click opens the voice chat) with **GPU load on one side and RAM use on the other while the model
is on** (a snapshot refreshed every couple of minutes, as often as the system's widget budget allows). While the model is on
the sphere moves at a very low frame rate (a frame every ten seconds, prepared in advance — a widget cannot run a
continuous animation); when the model sleeps or is off it stands still and the dot is an empty ring, a power button that turns the model on or off **in the
background** (the already running app runs `llm start` / `llm stop`; no window), and three icons — voice assistant,
editor, terminal CLI — each of which starts loading the model ahead of use, so it is ready when the window is. The
widget's taps are `llmbar://` links into the one app. WidgetKit lists extensions only of apps that live in
`/Applications`, so `./build-app.sh --install` builds the app, copies it there and registers the widget; then
right-click the desktop → *Edit Widgets* → *LLMBar*. It is signed ad hoc (no developer account), so it works on
the Mac that built it.

### Knowledge: your documents for the chats (optional)

Libraries of your own documents — PDFs, Markdown, text, source code — that a chat searches before it answers, with
the sources it was given shown under the reply (`manual.pdf, p. 12`, `README.md § Install`, `src/app.py L40-88`).

- **Nothing runs until you add documents.** With no library ticked in a chat, the request is exactly what it was
  without Knowledge: nothing is searched, opened or added to the prompt. There is no background service and no
  second model — search is SQLite full-text (BM25), in the Python standard library, so the loaded LLM keeps the
  memory (measured: well under 1 ms per search, a few MB while it runs, see
  [docs/KNOWLEDGE_ENGINE_ARCHITECTURE.md](docs/KNOWLEDGE_ENGINE_ARCHITECTURE.md)).
- **Libraries** live directly in the editor's Chat sidebar and at LLMBar ▸ Tools ▸ *Knowledge*: create, rename and delete them, add files or whole folders,
  remove a document, and try a question to see what a chat would be given. Deleting removes the index only — your
  files are never changed or moved.
- **In a chat**, the 📚 button next to the message box ticks the libraries it searches (code editor and quick chat).
  In the editor, *Add files to this chat…* indexes documents for that conversation alone; they leave the index when
  the chat is deleted, unless a library holds them too.
- **PDFs** are read page by page, so answers cite pages; pages without a text layer (scans) are read with the Mac's
  own OCR (Vision), and only those pages. Credentials (`.env`, keys) and `.gitignore`d files are never indexed.
- Off entirely: LLMBar settings ▸ *Knowledge module*.

From the terminal: `./llm knowledge create Manuals`, `./llm knowledge add Manuals ~/Docs/pump.pdf`,
`./llm knowledge search Manuals "reset code"`, `./llm knowledge delete Manuals` (`--json` for scripts).

### Benchmarks

`./llm eval` has two modes. Without arguments it runs the small built-in regression suite (math, code, sanity).
With `--suite` it runs standard benchmarks zero-shot through the model's chat template, on a seeded random subset:

```sh
./llm eval --suite list
./llm eval --suite gsm8k,mmlu,arc,hellaswag --limit 100
./llm eval --suite humaneval,mbpp --allow-code     # executes the model's code locally
./llm eval --suite mmlu --limit 0                  # 0 = the full dataset
```

GSM8K, MathQA, MMLU, MMLU-Pro, ARC-Challenge, HellaSwag, TruthfulQA (MC1), WinoGrande, KMMLU (Korean), C-Eval (Chinese),
BBQ, SafetyBench (dev, 35 questions: the test answers are withheld), HumanEval and MBPP are supported (HumanEval/MBPP
code runs in a macOS sandbox without network and without writes outside a throw-away folder);
datasets come from the Hugging Face datasets server and are cached. The score is generative zero-shot accuracy with a
95 % interval, so it is comparable between models and between runs of this tool, not with published
log-likelihood or few-shot numbers. Stop the engine first.

### Editors: Continue, Kilo Code, opencode, Cline

Nothing is tied to one editor. Run `./llm connect` and pick one, or name it directly:

```sh
./llm connect continue   # ~/.continue/config.yaml — adds a managed block, keeps your other models
./llm connect kilo       # ~/.config/kilo/kilo.jsonc
./llm connect opencode   # ~/.config/opencode/opencode.json
./llm connect cline      # ~/.cline/data/globalState.json (CLINE_DATA_DIR / CLINE_DIR are honoured)
```

Each one gets the engine URL, tool and image capabilities, and the context and output limits of the running engine,
and **every installed model** is registered (under the id it is served as and the older `org/name` id), so the
client's model picker sees what is on disk; the entry is refreshed whenever the engine starts or a model is selected.
A `.bak` copy is kept, and running it again only updates its own entry. Any other OpenAI-compatible client works with
`http://localhost:8090/v1`. Cline is the exception to the "every installed model" part: it stores one provider and
one model id per mode, and its API keys live in a separate secrets file, so a key set on the engine is pasted into
Cline once by hand rather than written for it.

## Run the engine directly

```sh
.venv/bin/python -m engine.server --model <path> --port 8090 \
    --context 32768 --max-tokens 8192 --thinking auto --effort medium [--no-vision]
```

## Tests

```sh
./llm test
# or: ENGINE_TEST_MODEL=<model path> .venv/bin/python -m unittest discover -s tests -v
```

There are 43 unit tests (engine, CLI and the coding agent): Hadamard against an explicit matrix, fused vs separate
projections, caches, M-RoPE, the sampler, the drafter, speculative acceptance (it keeps the sampling distribution),
SSM rollback (equal to sequential), the reasoning/tool-call stream parser, message normalization, the repetition
detector, the RAM-guard grace band, and which shell commands the coding agent always confirms. There are also 9
integration tests on the real model: a correct answer, UTF-8 streaming detokenization, bit-exact prefix-cache reuse,
speculative greedy identical to plain greedy, the RAM guard refusing instead of swapping, the SSD prefix cache
surviving a restart with identical output, sleep and wake, `max_tokens` clamping, and the think-budget guard forcing
an answer instead of an endless `<think>`.

The suite runs on a simulated quiet machine: `LLM_TEST_FREE_RAM=0.6` (set by `tests/__init__.py` and by
`tests/test__quiet_machine.py`, which `discover` loads first) makes the RAM guard see 60% free and no memory
pressure, in the test process and in the servers it starts, so a busy Mac does not fail or stall tests. Tests of the
guard itself mock its numbers; `test_engine`'s readings test checks the real ones.

### Performance and accuracy suites

```sh
./llm perf            # speed: compare with tests/perf_baseline.json; exits 1 on >15 % regressions
./llm perf --save     # record a new baseline after an intentional change
./llm eval            # quality: compare with tests/eval_baseline.json
./llm eval --save
```

`perf` measures load time, decode step, the cost of a 16-token verify pass, prefill at three prompt sizes, prose and
code-edit speed, draft acceptance, peak memory and peak system RAM. `eval` complements it with a quality check — math
word problems, function-completion problems graded by actually running the generated code, and trivial sanity
questions that must finish cleanly rather than loop — so a change that quietly breaks answers gets caught, not just
one that slows them down. It runs each model in its own default reasoning mode with the model's sampling presets and a fixed seed (`--think on|off` and `--greedy` change that — reasoning models loop under greedy decoding, so a greedy benchmark mostly measures the loops) and reports how many replies had their reasoning force-closed or hit the token limit. Both accept a repeated `--model PATH` to compare several models in one run. Stop the
server first. If memory runs short, a metric is skipped instead of freezing the Mac.

`./llm calibrate [--apply]` checks the auto-context formula (RAM × limit − weights, divided by KV cost per token)
against reality instead of only trusting the math: it binary-searches real prefill attempts, each in its own fresh
subprocess so a hard crash at one size only rules out that size. `--apply` writes the result as the model's context
(no longer `auto`) once it's confirmed to actually fit, not just computed to.

## Browser perception, automation and dictation

The product README deliberately keeps implementation detail out. The shared Safari/Chromium/Firefox extension
uses a fixed page dispatcher, short-lived element references and a DOM-first policy. A screenshot-bound vision
ticket may fall back to the owner-only macOS Automation socket; Google Workspace OAuth uses Desktop PKCE and
stores refresh tokens only in Keychain. Dictation records at most 30 seconds/5 MB, remembers the selected safe
field before the extension takes focus, transcribes through `engine/audio.py`, erases the temporary file, and
inserts at the original caret. See [the extension guide](safari-assistant/README.md) and
[wire protocol](safari-assistant/PROTOCOL.md) for routes, threat boundaries and test coverage.

Image generation is a separate mflux environment. A model may call `generate_image` before it is present; the UI
asks before installing it and restarting the engine with the image endpoint. Vision discovery similarly searches
live Hub metadata only after an explicit button press, filters for supported models that fit the current Mac,
downloads one and records it as the Conductor's `vision` role. Apple Vision OCR remains the no-download fallback.

## Supported models

`./llm models` shows the route of every model it finds:

| Route | What | State |
|---|---|---|
| native | the Qwen3.5 hybrid (GatedDeltaNet + attention, dense) — recognised by the config's architecture fields, not by a list of names — any MLX quantization, JANG / Prism Hadamard bundles (schema 1 and 2), vision | the engine's own code |
| 1.75-bit (experimental) | PTQ1_0, TQ1_G128 (inductiveML "ternel") and JANG packed ternary bundles, on one Metal lookup-table kernel | enabled by choosing such a model |
| mlx-lm | everything else MLX (Qwen2/3, GLM, Llama, Gemma, MoE…), text only; Inkling 2 with images | optional: `./llm setup --compat` |
| GGUF, own decoder | llama / Qwen2 / Qwen3 / Qwen3.5 hybrid (`qwen35`, `qwen35moe`) / Gemma 2 / Gemma 3 / Granite / MiniCPM and MoE files, `Q2_K…Q8_0`, `IQ4_NL/IQ4_XS`, ternary `Q2_0` / `PQ2_0` / `PTQ1_0` with a Prism Hadamard rotation, F16, BPE or SentencePiece | the engine's own code, no llama.cpp |
| GGUF, InferSSD | its explicitly profiled oversized DeepSeek 4.1 / Muse / Qwen 3.6 / Qwen 3.8 MoE architectures | optional, installed separately; never fetched by this project |
| GGUF, llama.cpp | every other GGUF (other architectures, IQ1–IQ3, per-expert MoE, image projectors) | downloaded on demand: `./llm setup --gguf` |

What each route can do (also printed under every model by `./llm models` and in the panel's tooltip):

| Route | vision | thinking | tools | SSD prefix cache | speculation | activation edits |
|---|---|---|---|---|---|---|
| native | ✓ (with a vision tower) | ✓ | ✓ | ✓ | ✓ | ✓ |
| 1.75-bit | ✓ (JANG) | ✓ | ✓ | ✓ | — (a pass of 2–16 rows costs ~6 steps) | — |
| GGUF, own decoder | — (an image projector sends it to llama.cpp) | ✓ | when the template speaks `<tool_call>` | — | ✓ | ✓ |
| GGUF, InferSSD | — | ✓ | ✓ | — | its runtime | SSD expert executor |
| GGUF, llama.cpp | ✓ (with a projector) | ✓ | ✓ | — | its own `ngram-mod` | — |
| mlx-lm | — (Inkling 2: ✓) | ✓ | when the template speaks tools | — | — | — |

A Mixture-of-Experts GGUF file on the engine's own decoder streams its experts from disk when the complete
decoded expert set would not fit the current safe RAM headroom (`LLM_GGUF_STREAM_EXPERTS=0` disables it) — a
small cache holds only the experts a token actually routes to. If all experts fit, they are loaded resident:
GGUF misses also decode and repack quantization blocks, so streaming a small model is needlessly slower. Its
`moe_stream` health record uses `source: mmap+decode`, because the
reported bytes are logical GGUF source traffic and its duration includes quantized decoding, not just physical
SSD reads. `GGUFEngine` derives the cache capacity from each decoded expert's actual packed size and the memory
manager's current safe headroom; `LLM_GGUF_EXPERT_CACHE=<experts per projection>` remains an explicit override.
Within a bounded pool, a decaying use count keeps the conversation's hot experts and recency breaks equal scores.
On a miss, the gate/up/down GGUF blocks are decoded concurrently as NumPy work; only the main thread publishes
the completed buffers into MLX, because worker threads do not own a Metal stream. Each completed transform is
also written atomically to the bounded disk-cache directory with owner-only permissions and a CRC. Its key includes
the GGUF source identity and tensor layout, so replacing the model invalidates it. A later eviction or process start
therefore reads MLX-ready packed weights rather than decoding and requantizing the GGUF blocks again.

The admission decision is backed by a real M5 diagnostic on Granite-3.0-1B-A400M Q3_K_S (32 experts, 8 used;
the same `Hi` prompt and two output tokens for every row):

| GGUF experts resident | Memory | Load | Warm decode | Cache hit rate |
|---|---:|---:|---:|---:|
| all, eager | 0.95 GB | 12.0 s | 220.3 tok/s | — |
| 32, lazy | 0.95 GB | 1.6 s | 100.0 tok/s | 75.9 % |
| 16, parallel decode only | 0.53 GB | 1.6 s | 5.80 tok/s | 68.2 % |
| 16, packed cache warm | 0.53 GB | 1.9 s | 61.9 tok/s | 68.2 % |
| 8 | 0.32 GB | 1.5 s | 0.68 tok/s | 46.1 % |

This short diagnostic is an admission-policy check, not a general throughput claim. It shows why the engine
keeps GGUF experts resident whenever they fit and reserves `mmap+decode` streaming for otherwise impossible
loads. Parallel projection decoding more than doubled the constrained-pool result; persisting the exact transformed
layout then removed repeated repacking and brought the warm path another order of magnitude closer to residency.
The remaining gap is cache misses, SSD traffic and synchronisation, not repeated quant-block conversion.

An already installed **InferSSD** is a narrow optional route for architectures in its own tested profile list when
the GGUF is larger than the RAM budget. It runs behind `engine.gguf_server`, so clients keep the same API key,
model alias, idle lifecycle and public OpenAI-compatible endpoint; the unauthenticated inner server binds only to
`127.0.0.1`. AI-llm-Engine neither vendors nor downloads it. `LLM_INFERSSD=/path/to/inferssd` locates a nonstandard
installation; `LLM_GGUF_RUNTIME=inferssd|llama` is a diagnostic override. Before routing, the engine reads
`inferssd --version --json`: the build must implement the reviewed 0.1.4+ contract and advertise the exact model
profile. Ordinary models stay on the own decoder or llama.cpp, and InferSSD is not selected merely because it
happens to be installed.

**MLX Mixture-of-Experts models bigger than memory** run with their experts on the SSD. When such a model
(Qwen3-MoE, Mixtral, OLMoE, DeepSeek, GLM, Granite-MoE… — anything mlx-lm builds from `SwitchGLU`) would not
fit under the RAM limit, the engine loads the always-needed part — attention, routers, embeddings, a few
hundred MB for a 7B-total model — and gives each layer a pool of experts, filled from the checkpoint file as
the router asks. It is exact: the experts a token routes to are made resident before they are used, so the
answers are the same as with everything in memory; only the speed differs. A miss is three positional reads at
known offsets, in parallel; the pool evicts the least-used expert, and the hot set is saved between runs so the
next start is warm. `./llm models` shows such a model as “⇄ streams experts from the SSD” instead of “won't fit”.
`LLM_MOE_STREAM=auto|on|off` (default auto: only when the model does not fit), `LLM_MOE_CACHE=<experts per
layer>`, `LLM_MOE_DIRECT=1` (read around the file cache). `/health` reports the pool's hit rate and traffic.
Experimental, off by default: `LLM_MOE_PREFETCH=auto|on|off` reads the next layer's likely experts while the
current one computes (the next router applied to this layer's input; `LLM_MOE_PREFETCH_DEPTH` caps the ranks). It
never changes an answer — a guess enters the pool only when the router picks it — and `/health` reports its
`prefetch` counters; it stays off until `tests/bench_moe.py --prefetch off,auto` shows it helps on your model.
Both MLX/safetensors and built-in GGUF routes report the source kind, cache hits and misses, evictions, source
operations, throughput and resident pool size under `moe_stream`; compare throughput only when `source` matches.
`tests/bench_moe.py` accepts either an MLX model folder or a `.gguf` file and starts every capacity with a cold
pool, so one run cannot accidentally warm the next one's persisted hot set.

What it costs, measured on OLMoE-1B-7B-4bit (64 experts per layer, 8 per token — the *hard* case for this
technique: no shared expert, flat routing), M5, reads around the file cache, `tests/bench_moe.py`:

| Experts resident per layer | Memory | Decode | Pool hit rate | Read per token |
|---|---|---|---|---|
| all (no streaming) | 3.6 GB | 108 – 126 tok/s | — | — |
| 64 of 64 | 3.6 GB | 77 – 95 tok/s | 100 % | 0 |
| 32 of 64 | 1.9 GB | 15 – 18 tok/s | 77 % | ~100 MB |
| 16 of 64 | 1.1 GB | 8 – 9 tok/s | 53 % | ~220 MB |
| 8 of 64 | 0.7 GB | ~7 tok/s | 36 % | ~300 MB |

It is a way to run a model that does not otherwise run, not a way to run it fast: once experts come from the
disk, speed is set by the hit rate and the SSD (~2 GB/s here). It pays where routing is concentrated, there is a
shared expert and many experts per token's pick — the models that are far larger than memory in the first place.
Not done: prefetching the next layer's experts while this one computes, and per-expert files with scales for
architectures whose mlx-lm loader does not stack them (those load whole, with a note in the log).

**Inkling 2** (Thinking Machines, `model_type` `inkling2_loop`; e.g. `mlx-community/Inkling-2-Mini-4bit`) runs
on the mlx-lm route although no released mlx-lm has it: `engine/inkling2/` is mlx-lm pull request #2086 (MIT),
with the few pieces of mlx-lm's main branch it needs (stacked experts with a per-expert nvfp4 scale), and
`register()` makes mlx-lm load it like its own. The model is a looped MoE — layers 6–17 run three times per token,
128 experts per layer in nvfp4 / mxfp8 — with relative-position and depth attention, whose Metal kernels come
from the pull request. Its experts stream from the SSD like any MLX MoE (they are 14.6 of its 16.1 GiB), and
since the loop visits a core layer three times, a token touches up to 24 of that layer's experts. Its reply
format (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>` segments) is rewritten for
the server's parser by `engine/inkling2/chat.py`; `reasoning_effort` "none" turns reasoning off. Images go
through its vision tower (40-pixel blocks, scaled to `--max-pixels`). Its GGUF files need llama.cpp support that
is not released yet: search labels them so and points to the MLX version.

Not supported: non-MLX, non-GGUF weights, 1-bit affine JANG. Speculative decoding with a trained drafter (DFlash,
DSpark) is not implemented: measured, the vendor's own numbers say it does not pay on Apple Silicon (≈1.2× at best on
an M5 Max, slower for the 1-bit model), and the published Q4_1 drafter needs the vendor's fork to load; the engine
uses prompt-lookup speculation.

## Changes

See [CHANGELOG.md](CHANGELOG.md) ([по-русски](CHANGELOG.ru.md)).

## Layout

```
engine/   model.py (layers, Hadamard, fused ops) · loader.py · vision.py · gated_delta.py
          tokenizer.py · generate.py (cache, sampling) · server.py (HTTP) · steering.py (activation edits)
          gguf.py · gguf_tensors.py · gguf_tokenizer.py · dense.py · gguf_engine.py (own GGUF decoder)
          gguf_server.py (llama.cpp behind the same API) · knowledge.py (document libraries, SQLite FTS5)
llm.py    CLI / menu (stdlib only) — locales/ru.json for Russian
agent.py  terminal coding agent (stdlib only) · harness/ optional web / MCP / memory / compaction / fix-tests modules
app/      LLMBar.swift (menu-bar app) · editor/ (LLM Editor) · voice/ (LLM Voice) · knowledge/ (Knowledge client + chat picker; the page is bar/KnowledgePage.swift)
tools/    icon / DMG background / banner generators (Swift)
build-app.sh (one app: panel + editor + voice + widget), build-dmg.sh
tests/    unittest suite · perf.py + perf_baseline.json · eval.py + eval_baseline.json
```

