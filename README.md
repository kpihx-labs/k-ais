# k-ais

Agnostic local AI microservice. One HTTP API over the local CLI tools you already have: speech-to-text, text-to-speech, OCR, background removal, AI-text detection, and image generation/editing.

No models are bundled or downloaded by this service. Backends are discovered dynamically from `PATH` and optional `K_AIS_*` environment overrides at startup and on every capabilities refresh. Install only the backends you need on each host; the API reports what is actually available.

## Supported backends

| Category | Backends (`auto` preference order) | Default `auto` |
|---|---|---|
| `stt` | `hex`, `whisper` | `hex` if present, else `whisper` |
| `tts` | `edge-tts`, `piper` | `edge-tts` if present, else `piper` |
| `ocr` | `tesseract`, `docling` | `tesseract` if present, else `docling` |
| `nobg` | `nobg` | `nobg` |
| `detect` | `uncanny`, `lynote-ai`, `houtini-ai` | `uncanny` if present, else `lynote-ai`, else `houtini-ai` |
| `image` | `confyui` | `confyui` |

`confyui` handles ComfyUI auto-start and its 30-minute idle watchdog itself. To prevent concurrent calls from spawning competing daemons or fighting over VRAM, `/image/generate` and `/image/edit` share a single `asyncio.Semaphore(1)`.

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
| `K_AIS_<TOOL>_BIN` | Explicit binary path for a tool, e.g. `K_AIS_HEX_BIN`, `K_AIS_EDGE_TTS_BIN`, `K_AIS_PIPER_BIN`, `K_AIS_TESSERACT_BIN`, `K_AIS_NOBG_BIN`, `K_AIS_UNCANNY_BIN`, `K_AIS_LYNOTE_AI_BIN`, `K_AIS_HOUTINI_AI_BIN`, `K_AIS_CONFYUI_BIN` |
| `K_AIS_EDGE_VOICE` | Default `edge-tts` voice (`en-US-EmmaMultilingualNeural`) |
| `K_AIS_PIPER_MODEL` | Default `piper` `.onnx` model path; a `voice` value passed to `/tts` overrides it |
| `K_AIS_WHISPER_MODEL` | Optional `--model` value for `whisper` |

`/capabilities` returns only tool names, `available`, `path` and a sanitized `version` string — never environment dumps, tokens or secrets.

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
# {"auto":{...},"tools":{...},"available":[...]}

# Force a fresh probe
curl -s -X POST http://127.0.0.1:11440/capabilities/refresh
```

| Method & path | Input | Output |
|---|---|---|
| `GET /health` | — | `{"status": "ok"}` |
| `GET /capabilities` | — | live tool map, `auto` selections, paths, versions |
| `POST /capabilities/refresh` | — | re-probes and returns the same map |
| `POST /tts` | JSON `{"text", "voice"?, "backend"?}` | `audio/mpeg` (`edge-tts`) or `audio/wav` (`piper`) stream |
| `POST /stt` | multipart `file`, optional `backend`, `language` | `{"backend", "text"}` |
| `POST /ocr` | multipart `file`, optional `backend`, `lang` | `{"backend", "text"}` |
| `POST /nobg` | multipart `file` (image) | `image/png` |
| `POST /detect` | JSON `{"text", "backend"?}` | `{"backend", "result"}` |
| `POST /image/generate` | JSON or multipart `prompt`, optional `negative`, `width`, `height`, `steps`, `cfg`, `seed`, `sampler`, `scheduler`, `model`, `timeout` | `image/png` |
| `POST /image/edit` | multipart `file` (source image) + `prompt`, optional `negative`, `denoise`, `steps`, `cfg`, `seed`, `sampler`, `scheduler`, `model`, `timeout` | `image/png` |

`backend` defaults to `"auto"` on endpoints that accept it. An unavailable or unsupported explicit backend returns HTTP 503; a failing backend process returns HTTP 502.

Examples:

```bash
# Text to speech
curl -X POST http://127.0.0.1:11440/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from the local assistant"}' -o speech.mp3

# Speech to text
curl -X POST http://127.0.0.1:11440/stt \
  -F 'file=@recording.wav' -F 'language=en'

# OCR
curl -X POST http://127.0.0.1:11440/ocr \
  -F 'file=@scan.png' -F 'lang=eng'

# Background removal
curl -X POST http://127.0.0.1:11440/nobg \
  -F 'file=@portrait.jpg' -o portrait.png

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
```

## Systemd user service

The unit template is at `deploy/k-ais.service`. It binds only `127.0.0.1:11440`, uses `%h` (the user's home directory) instead of any absolute path, and loads optional overrides from `~/.config/k-ais/env`.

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

1. Install `uv`, the project (`uv tool install .`), and the backends you need: `hex`/`whisper`, `edge-tts`/`piper`, `tesseract`/`docling`, `nobg`, `uncanny`/`lynote-ai`/`houtini-ai`, `confyui`.
2. Install and start the systemd user unit as above.
3. Verify `k-ais capabilities` shows the expected `auto` picks.
4. Enable `tailscale serve --bg --https=11440 http://127.0.0.1:11440`.
5. Keep `confyui` as the sole image backend; its auto-start and 30-minute idle watchdog release VRAM between bursts of requests.

### Lightweight server (e.g. a small Debian VM)

Use as a always-on, low-resource endpoint without GPU or ComfyUI.

1. `sudo apt update && sudo apt install -y python3 python3-venv curl tesseract-ocr` (add `tesseract-ocr-<lang>` packages as needed).
2. Install `uv`, then `uv tool install /path/to/k-ais` (or clone the repo and run `uv sync`).
3. Optionally add `piper` for offline TTS and `whisper` (small model) for STT; skip `hex`, `nobg`, `uncanny`, `lynote-ai`, `houtini-ai` and `confyui` if their dependencies are too heavy.
4. Install the systemd unit and enable `tailscale serve --bg --https=11440 http://127.0.0.1:11440`.
5. Check `GET /capabilities` — categories with no installed backend simply report `auto: null` and return HTTP 503 when called.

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
