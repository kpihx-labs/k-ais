# k-ais

Agnostic local AI microservice. One HTTP API over the local CLI tools you already have: speech-to-text, text-to-speech, OCR, PDF extraction/audit, async video digest, background removal, AI-text detection, and image generation/editing.

No models are bundled or downloaded by this service. Backends are discovered dynamically from `PATH` and optional `K_AIS_*` environment overrides at startup and on every capabilities refresh. Install only the backends you need on each host; the API reports what is actually available, including a live structured `schema` of selectable models, voices, languages, sizes and modes.

## Supported backends

| Category | Backends (`auto` preference order) | Default `auto` |
|---|---|---|
| `stt` | `hex`, `whisper` | `hex` if present, else `whisper` |
| `tts` | `edge-tts`, `piper` | `edge-tts` if present, else `piper` |
| `ocr` | `tesseract`, `docling` | `tesseract` if present, else `docling` |
| `nobg` | `nobg`, `bgone`, `rembg` | `nobg` if present, else `bgone`, else `rembg` |
| `detect` | `uncanny`, `lynote-ai`, `houtini-ai` | `uncanny` if present, else `lynote-ai`, else `houtini-ai` |
| `image` | `confyui` | `confyui` |

`confyui` handles ComfyUI auto-start and its 30-minute idle watchdog itself. To prevent concurrent calls from spawning competing daemons or fighting over VRAM, `/image/generate` and `/image/edit` share a single `asyncio.Semaphore(1)`.

### Background removal backends

`POST /nobg` is multi-backend and fully dynamic: `schema.nobg.backends` in `GET /capabilities` self-documents every discovered backend with `id`, `label`, `description`, `when_to_use`, `limitations`, `speed_hint`, `available` and live-probed `supports`.

| Backend | Mechanism | Best for | Caveats |
|---|---|---|---|
| `nobg` | Semantic AI matting (FeyNobg / BiRefNet) | Photos, gradients, anti-aliased edges, interior fills matching the background | Slower on CPU; PyTorch + ~200 MB model download |
| `bgone` | Deterministic Rust CPU color unmixing | Uniform solid-color backgrounds, flat icons/graphics, speed and batches | Removes matching interior foreground colors; chromatic fringing on anti-aliased edges; no gradients or photos |
| `rembg` | ONNX semantic segmentation | Fallback when `nobg` is absent and ONNX models are installed | Model-dependent quality; downloads weights |

`backend=auto` (the default) keeps existing callers behaviorally unchanged: it prefers `nobg`, then `bgone`, then `rembg`. Responses carry an `X-Backend` header naming the backend that actually ran. All files live in an auto-cleaned `tempfile.TemporaryDirectory`; no artifacts persist on disk.

### PDF and video pipelines

| Pipeline | Required binaries | Command shape |
|---|---|---|
| `POST /pdf/extract` `mode=fast` | `pdftotext`, `pdfinfo` | `pdfinfo` + `pdftotext` |
| `POST /pdf/extract` `mode=ocr` | `pdftoppm`, `tesseract` | `pdftoppm -png -r 300` + `tesseract ... stdout -l eng+fra` |
| `POST /pdf/extract` `mode=rich` | `docling` | `docling --from pdf --to md --to json --image-export-mode referenced` |
| `POST /pdf/audit` | `pdfinfo`, `pdffonts`, `pdftotext` | metadata, font table, native-text vs scanned heuristic |
| `POST /video/digest` (`asr_engine=auto\|hex`) | `hex` + `ffmpeg` (+ `tesseract` for keyframe OCR) | `ffmpeg` 16 kHz mono WAV -> `hex transcribe` -> `ffmpeg` `select=gt(scene\,0.3)` or `fps=1/10` PNG keyframes -> optional `tesseract` -> `digest.md` + zip |
| `POST /video/digest` (`asr_engine=docling_whisper`) | `docling` (+ `tesseract` for keyframe OCR) | `docling convert --to md --to vtt --image-export-mode referenced --video-sampling-mode scene\|fixed --asr-model whisper_turbo` |

`asr_engine=auto` (default) chooses the fast local `hex` engine when both `hex` and `ffmpeg` are available (~5-15 s for a 1-minute video), else falls back to the full Docling VideoPipeline + Whisper (timestamped VTT, selectable `asr_model`). Hex keyframe sampling uses scene detection capped at 24 PNGs, with a fixed 1/10 s interval fallback for static videos; results include a Markdown digest with transcript, referenced keyframes and OCR text plus a zip archive. Docling always runs with `--image-export-mode referenced`: extracted figures and keyframes are PNG files next to the Markdown, never base64 embedded. Rich PDF and video Docling runs share a single `asyncio.Semaphore(1)` so the XPU/CPU-heavy pipeline never overlaps with itself. Video jobs return `HTTP 202 Accepted` immediately and are processed in the background; results, jobs and zip archives live under `/var/tmp/k-ais-jobs` with automatic 3600 s TTL cleanup.

All file-upload endpoints stream to disk in 1 MiB chunks with a hard size cap (`K_AIS_MAX_UPLOAD_MB`, default 100 MB; `K_AIS_MAX_VIDEO_MB`, default 500 MB for `/video/digest`). Oversize uploads return HTTP 413 and delete any partial file immediately.

## Installation

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd /path/to/k-ais

# Project environment (development)
uv sync
uv run k-ais serve --host 127.0.0.1 --port 11440

# Or install the CLI into ~/.local/bin (recommended for systemd)
uv tool install .
k-ais capabilities
k-ais serve --host 127.0.0.1 --port 11440

# Or launch without installing
uv run --project /path/to/k-ais k-ais serve
```

Install the backends you want separately and make sure their executables are on `PATH` (or point the corresponding `K_AIS_<TOOL>_BIN` override at them).

### Environment overrides

| Variable | Effect |
|---|---|
| `K_AIS_EXTRA_PATH` | Additional `PATH` entries prepended during discovery |
| `K_AIS_<TOOL>_BIN` | Explicit binary path for a tool, e.g. `K_AIS_HEX_BIN`, `K_AIS_EDGE_TTS_BIN`, `K_AIS_PIPER_BIN`, `K_AIS_TESSERACT_BIN`, `K_AIS_DOCLING_BIN`, `K_AIS_PDFTOTEXT_BIN`, `K_AIS_PDFINFO_BIN`, `K_AIS_PDFFONTS_BIN`, `K_AIS_PDFTOPPM_BIN`, `K_AIS_WHISPER_BIN`, `K_AIS_WHISPER_CLI_BIN`, `K_AIS_FFMPEG_BIN`, `K_AIS_NOBG_BIN`, `K_AIS_BGONE_BIN`, `K_AIS_REMBG_BIN`, `K_AIS_UNCANNY_BIN`, `K_AIS_LYNOTE_AI_BIN`, `K_AIS_HOUTINI_AI_BIN`, `K_AIS_CONFYUI_BIN` |
| `K_AIS_EDGE_VOICE` | Default `edge-tts` voice (`en-US-EmmaMultilingualNeural`) |
| `K_AIS_HEX_MODEL` | Default `--model` value for `hex` (also shown as `schema.stt.default_model`) |
| `K_AIS_CONFYUI_DIR` | ComfyUI checkout directory for checkpoint/workflow discovery (falls back to `CONFYUI_DIR`, `XDG_DATA_HOME/confyui/ComfyUI` or `~/.local/share/confyui/ComfyUI`) |
| `K_AIS_PIPER_MODEL` | Default `piper` `.onnx` model path; a `voice` value passed to `/tts` overrides it |
| `K_AIS_WHISPER_MODEL` | Optional `--model` value for `whisper` |
| `K_AIS_JOB_DIR` | Job/artefacts directory for PDF rich and video jobs (default `/var/tmp/k-ais-jobs`) |
| `K_AIS_MAX_UPLOAD_MB` | Maximum upload size in MiB for sync file endpoints (default `100`); HTTP 413 if exceeded |
| `K_AIS_MAX_VIDEO_MB` | Maximum upload size in MiB for `POST /video/digest` (default `500`); HTTP 413 if exceeded |
| `K_AIS_JOB_TTL` | Job and artefact retention in seconds (default `3600`) |

`XDG_DATA_HOME` and `XDG_CACHE_HOME` (or their `~/.local/share` and `~/.cache` defaults) are used to discover installed Hex models, ComfyUI checkpoints/workflows and cached Whisper `.pt` weights without hardcoded paths.

`/capabilities` returns tool names, `available`, `path` and a sanitized `version` string — never environment dumps, tokens or secrets. It also reports a live `binaries` map (including `pdftotext`, `pdfinfo`, `pdffonts`, `pdftoppm`, `tesseract`, `docling`, `whisper`, `whisper-cli`, `ffmpeg`, `hex`) and derived `capabilities` booleans (`pdf_fast`, `pdf_ocr`, `pdf_rich`, `pdf_audit`, `video_digest`, `video_keyframe_ocr`, `video_asr`, `video_hex_asr`, `video_docling_asr`).

### Live option schema

`GET /capabilities` includes `schema` (also exposed as `options`) discovered live from the host CLIs and XDG directories. The structured block is cached for 30 seconds; `GET /capabilities?refresh=true` or `POST /capabilities/refresh` forces a fresh probe. Schema values contain only option identifiers, labels, host-agnostic `guidance` and safe numeric ranges — no filesystem paths or secrets. Every schema section exposes a `guidance` object (`summary`, `when_to_use`, `limitations`, `speed_hint`, `tips`), and per-option/mode metadata documents detector backends, PDF modes/audit and video sampling/ASR models.

| Key | Live discovery source | Contents |
|---|---|---|
| `stt` | `hex transcribe --help`, `hex model list --json`, `XDG_DATA_HOME/hex/models` (`*.gguf`, `*.bin`) | `guidance`, `engines`, `models`, `default_model`, `languages` (`auto`, `fr`, `en`, …), `supports.model` / `supports.language` |
| `tts` | `edge-tts --list-voices`, `edge-tts --help` | `guidance`, `voices` (`id`, `label`, `gender`, `locale`) with curated `popular_voices` fallback, `locales`, `default_voice`, `rate` / `pitch` ranges and formats |
| `ocr` | `tesseract --list-langs` | `guidance`, `languages`, `combos` (`eng+fra` when both exist), `default_lang`, `pattern` (`^[a-z0-9_+]+$`) |
| `image` | `confyui generate --help`, ComfyUI `models/checkpoints` and `workflows` dirs | `guidance`, `models`, `default_model`, `workflows`, `sizes`, `steps`, feature `supports` (`--workflow` only when advertised) |
| `detect` | installed detector binaries | `guidance`, `backends` (`auto` plus installed detectors) with `id`, `label`, `description`, `when_to_use`, `limitations`, `speed_hint` |
| `pdf` | derived binary capability flags | `guidance`, `extract_modes` (`fast`, `ocr`, `rich`), `mode_metadata`, `audit`, `audit_metadata`, `pages_pattern` |
| `video` | live `hex`/`ffmpeg`/`docling` availability and cached Whisper `*.pt` files in `XDG_DATA_HOME/whisper/models/pytorch` or `XDG_CACHE_HOME/whisper` | `guidance`, `asr_engines` (`auto`, `hex`, `docling_whisper`), `asr_engine_metadata`, `default_asr_engine` (`auto`), `asr_models` (`whisper_turbo`, `whisper_small`, `whisper_tiny`, …), `asr_model_metadata`, `default_asr_model`, `sampling_modes` (`scene`, `fixed`), `sampling_mode_metadata`, `ocr_keyframes` |
| `nobg` | `nobg remove --help`, `bgone --help`, `rembg i --help` | `guidance`, legacy `devices` (`auto` first, then accelerators before CPU), `default_device` (`auto`), `models`, `supports`; plus `backends` (`id`, `label`, `description`, `when_to_use`, `limitations`, `speed_hint`, `available`, `supports`) and `default_backend` |

## CLI

```bash
k-ais serve [--host 127.0.0.1] [--port 11440]
k-ais capabilities
```

`k-ais capabilities` prints the same live JSON map as `GET /capabilities`.

## HTTP API

Base URL: `http://127.0.0.1:11440` (loopback only by default).

```bash
curl -s http://127.0.0.1:11440/health
# {"status":"ok"}

curl -s http://127.0.0.1:11440/capabilities
# {"auto":{...},"tools":{...},"available":[...],"schema":{...},"options":{...}}

# Force a fresh probe (also bypasses the 30 s option-schema cache)
curl -s 'http://127.0.0.1:11440/capabilities?refresh=true'
curl -s -X POST http://127.0.0.1:11440/capabilities/refresh
```

| Method & path | Input | Output |
|---|---|---|
| `GET /health` | — | `{"status": "ok"}` |
| `GET /capabilities` | optional `?refresh=true` | live tool map, `auto` selections, paths, versions and `schema` / `options` |
| `POST /capabilities/refresh` | — | re-probes and returns the same map |
| `POST /tts` | JSON `{"text", "voice"?, "rate"?, "pitch"?, "backend"?}` | `audio/mpeg` (`edge-tts`) or `audio/wav` (`piper`) stream |
| `POST /stt` | multipart `file`, optional `backend`, `language`, `model` | `{"backend", "text"}` |
| `POST /ocr` | multipart `file`, optional `backend`, `lang` (`^[a-z0-9_+]+$`) | `{"backend", "text"}` |
| `POST /nobg` | multipart `file` (image), optional `backend` (`auto`\|`nobg`\|`bgone`\|`rembg`), `device`, `model`, `bg_color`, `fg_color`, `bg_threshold`, `fg_threshold`, `strict`, `trim`, `alpha` | `image/png` + `X-Backend` header |
| `POST /detect` | JSON `{"text", "backend"?}` | `{"backend", "result"}` |
| `POST /image/generate` | JSON or multipart `prompt`, optional `negative`, `width`, `height`, `steps`, `cfg`, `seed`, `sampler`, `scheduler`, `model`, `workflow` (if supported), `timeout` | `image/png` |
| `POST /image/edit` | multipart `file` (source image) + `prompt`, optional `negative`, `denoise`, `steps`, `cfg`, `seed`, `sampler`, `scheduler`, `model`, `timeout` | `image/png` |
| `POST /pdf/extract` | multipart `file` (PDF), `mode=fast\|rich\|ocr`, optional `pages` (`2` or `1-4`) | JSON: `metadata`, `text` (fast/ocr) or `markdown`, `tables`, `json_summary`, `image_count`, `job_id`, `archive_url` (rich) |
| `POST /pdf/audit` | multipart `file` (PDF) | JSON: `page_count`, `metadata`, `font_count`, `fonts`, `classification`, `is_scanned`, `chars_per_page` |
| `POST /video/digest` | multipart `file` (video), `sampling_mode=scene\|fixed`, `ocr_keyframes=true\|false`, `asr_engine=auto\|hex\|docling_whisper` (default `auto`), optional `asr_model` (defaults to the live `schema.video.default_asr_model`; applies to `docling_whisper` only) | `202 Accepted`: `{"job_id", "status": "queued", "poll_url": "/jobs/<id>", "asr_engine": "hex"\|"docling_whisper"}` |
| `GET /jobs/{job_id}` | — | JSON: `status` (`queued\|running\|completed\|failed\|cancelled`), `progress`, `elapsed_s`, `result` (`asr_engine`, `markdown`, `transcript`, `keyframe_count`, `keyframes`, `ocr_text`, `error`, `archive_url`) |
| `POST /jobs/{job_id}/cancel` (alias `DELETE /jobs/{job_id}`) | — | `{"job_id", "status": "cancelled"}`; cancels the task, terminates its backend process group and removes partial work files |
| `GET /jobs/{job_id}/archive` | — | `application/zip` of referenced PNGs/keyframes and Markdown |
| `GET /jobs/{job_id}/keyframes/{filename}` | — | `image/png` for a single validated keyframe; `result.keyframes` lists each frame's `index`, `filename`, `url`, `ocr_text` and `size_bytes` |

`backend` defaults to `"auto"` on endpoints that accept it, and `device=auto` (the default on `/nobg`) lets `nobg` auto-detect the fastest available accelerator (XPU/CUDA before CPU) without forcing CPU. Client disconnect or task cancellation terminates the whole backend process group (SIGTERM, 2 s grace, then SIGKILL) so no child process is orphaned. An unknown explicit backend returns HTTP 400; an unavailable known backend returns HTTP 503; a failing backend process returns HTTP 502. `lang`, `model`, `language`, `rate`, `pitch`, `device`, `bg_color`, `fg_color`, `bg_threshold`, `fg_threshold`, `strict`, `trim`, `alpha`, `mode`, `pages`, `sampling_mode`, `asr_model` and `asr_engine` are validated before any backend is invoked. Omitted optional parameters fall back to the live defaults in `schema`; backend-specific options are only forwarded when the selected backend advertises support in `schema.nobg.backends`.

Examples:

```bash
# Text to speech
curl -X POST http://127.0.0.1:11440/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from the local assistant"}' -o speech.mp3

# Speech to text (optional model and language)
curl -X POST http://127.0.0.1:11440/stt \
  -F 'file=@recording.wav' -F 'model=orukeet' -F 'language=fr'

# Text to speech with live voice, rate and pitch options
curl -X POST http://127.0.0.1:11440/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Bonjour","voice":"fr-FR-DeniseNeural","rate":"+10%","pitch":"+2Hz"}' -o speech.mp3

# OCR
curl -X POST http://127.0.0.1:11440/ocr \
  -F 'file=@scan.png' -F 'lang=eng'

# Background removal (auto picks nobg, then bgone, then rembg)
curl -X POST http://127.0.0.1:11440/nobg \
  -F 'file=@portrait.jpg' -o portrait.png

# Explicit semantic AI matting (device=auto picks the best accelerator; omit --device on the CLI)
curl -X POST http://127.0.0.1:11440/nobg \
  -F 'file=@portrait.jpg' -F 'backend=nobg' -F 'device=auto' -o portrait.png

# Explicit fast Rust color unmixing for solid-color graphics
curl -X POST http://127.0.0.1:11440/nobg \
  -F 'file=@icon.png' -F 'backend=bgone' -F 'bg_color=ffffff' -F 'trim=true' -o icon.png

# AI-text detection (auto picks uncanny, lynote-ai or houtini-ai)
curl -X POST http://127.0.0.1:11440/detect \
  -H 'Content-Type: application/json' \
  -d '{"text":"A sentence to analyze."}'

# Explicit detector backend
curl -X POST http://127.0.0.1:11440/detect \
  -H 'Content-Type: application/json' \
  -d '{"text":"A sentence to analyze.","backend":"lynote-ai"}'

# Image generation (JSON) and editing (multipart)
curl -X POST http://127.0.0.1:11440/image/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red panda on the moon","width":512,"height":512}' -o generated.png

curl -X POST http://127.0.0.1:11440/image/edit \
  -F 'file=@generated.png' -F 'prompt="give it a golden space helmet"' -o edited.png

# PDF extraction (fast / OCR / Docling rich)
curl -X POST http://127.0.0.1:11440/pdf/extract \
  -F 'file=@report.pdf' -F 'mode=fast' -F 'pages=1-4'

curl -X POST http://127.0.0.1:11440/pdf/extract \
  -F 'file=@scan.pdf' -F 'mode=ocr'

curl -X POST http://127.0.0.1:11440/pdf/extract \
  -F 'file=@report.pdf' -F 'mode=rich' > rich.json
# Download the referenced PNGs + Markdown using the returned job_id
curl -X POST http://127.0.0.1:11440/pdf/audit -F 'file=@report.pdf'

# Async video digest (202 + polling + zip archive), fast hex engine by default
curl -X POST http://127.0.0.1:11440/video/digest \
  -F 'file=@lecture.mp4' -F 'sampling_mode=scene' \
  -F 'ocr_keyframes=true' -F 'asr_engine=auto'
curl -s http://127.0.0.1:11440/jobs/<job_id>
curl -s http://127.0.0.1:11440/jobs/<job_id>/archive -o keyframes.zip

# Or force the full Docling + Whisper pipeline with a specific ASR model
curl -X POST http://127.0.0.1:11440/video/digest \
  -F 'file=@lecture.mp4' -F 'asr_engine=docling_whisper' -F 'asr_model=whisper_turbo'
```

## Systemd user service

The unit template is at `deploy/k-ais.service`. It binds only `127.0.0.1:11440`, uses `%h` (the user's home directory) instead of any absolute path, includes `%h/.cargo/bin` in `PATH` so Cargo-installed backends such as `bgone` are discovered, and loads optional overrides from `~/.config/k-ais/env`.

```bash
mkdir -p ~/.config/systemd/user ~/.config/k-ais
cp deploy/k-ais.service ~/.config/systemd/user/k-ais.service
systemctl --user daemon-reload
systemctl --user enable --now k-ais
systemctl --user status k-ais
journalctl --user -u k-ais -f

# After code or unit changes
systemctl --user restart k-ais
```

For LAN-only access on trusted networks, keep the loopback bind and put an HTTPS reverse proxy or Tailscale in front. Do not expose port 11440 directly to the public internet.

## Remote access with Tailscale

Serve the loopback API over the tailnet on HTTPS port 11440:

```bash
tailscale serve --bg --https=11440 http://127.0.0.1:11440
tailscale serve status
```

Clients on the tailnet call `https://<node-name>.<tailnet>.ts.net:11440` (or the node's MagicDNS name). To stop:

```bash
tailscale serve reset
```

For access from a device outside the tailnet, use `tailscale funnel --bg 11440` explicitly and only after reviewing access control; prefer keeping the service tailnet-only by default.

## Deployment profiles

### Full workstation (all backends)

Use when GPU/VRAM, microphone access, and heavy local models are available.

1. Install `uv`, the project (`uv tool install .`), and the backends you need: `hex`/`whisper`, `edge-tts`/`piper`, `tesseract`/`docling`, `nobg`/`bgone`/`rembg`, `uncanny`/`lynote-ai`/`houtini-ai`, `confyui`.
2. Install and start the systemd user unit as above.
3. Verify `k-ais capabilities` shows the expected `auto` picks.
4. Enable `tailscale serve --bg --https=11440 http://127.0.0.1:11440`.
5. Keep `confyui` as the sole image backend; its auto-start and 30-minute idle watchdog release VRAM between bursts of requests.

### Lightweight server (e.g. a small Debian VM)

Use as a always-on, low-resource endpoint without GPU or ComfyUI.

1. `sudo apt update && sudo apt install -y python3 python3-venv curl tesseract-ocr poppler-utils` (add `tesseract-ocr-<lang>` packages as needed; `poppler-utils` enables PDF fast/ocr/audit).
2. Install `uv`, then `uv tool install /path/to/k-ais` (or clone the repo and run `uv sync`).
3. Optionally add `piper` for offline TTS and `whisper` (small model) for STT; install `docling` only if `/pdf/extract mode=rich` or `/video/digest` are required. Skip `hex`, `nobg`, `uncanny`, `lynote-ai`, `houtini-ai` and `confyui` if their dependencies are too heavy.
4. Install the systemd unit and enable `tailscale serve --bg --https=11440 http://127.0.0.1:11440`.
5. Check `GET /capabilities` — categories with no installed backend simply report `auto: null`, `binaries` shows each tool's availability, `capabilities` shows derived pipeline flags, and unsupported endpoints return HTTP 503.

### Android (client, or Termux host)

Two supported modes:

- **Preferred — Android as client:** Run `k-ais` on the workstation or Debian VM, join both devices to the same Tailscale tailnet, and call `https://<server>.<tailnet>.ts.net:11440` from any HTTP client or automation app. No heavy Python stack on the phone.
- **Optional — Android as host (Termux):** Install Termux from F-Droid, then `pkg update && pkg install python curl` and install `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`). Run `uv tool install /path/to/k-ais` or `uv run --project /path/to/k-ais k-ais serve --host 127.0.0.1 --port 11440` inside Termux; expose it with `tailscale serve --bg --https=11440 http://127.0.0.1:11440` if Tailscale is installed. Expect only light backends (`piper`, `tesseract` via `pkg install tesseract`, `edge-tts`) to be practical on a phone; systemd units do not apply under Termux — use `termux-services` (`sv`) or run in a foreground session.

## Development

```bash
uv sync
uv run pytest
```

Tests mock all subprocess calls so they run on any machine regardless of installed backends.

## License

Business Source License 1.1, Change Date 2030-12-27, Change License AGPL-3.0-only. See `LICENSE`.
