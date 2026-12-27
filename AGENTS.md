# k-ais

Agnostic local AI microservice exposing speech, text, OCR, PDF, async video, detection and image backends over a single HTTP API.

## Purpose

Thin orchestration layer over already-installed local CLIs. The service owns no models and downloads no weights: it discovers backends dynamically and proxies requests to them. Long-running video jobs and rich PDF archives use a TTL-bound filesystem job store.

## Structure

```
src/k_ais/
├── __init__.py       # package version
├── capabilities.py   # live PATH/env backend discovery and 'auto' selection
├── discovery.py      # live CLI/XDG option schemas and brief OptionsCache
├── jobs.py           # TTL-bound filesystem job store (/var/tmp/k-ais-jobs)
├── pdf_video.py      # parsers for pdfinfo, pdffonts, Docling JSON, WebVTT
├── server.py         # FastAPI app and backend adapters
└── cli.py            # k-ais serve / k-ais capabilities
deploy/
└── k-ais.service     # agnostic systemd user unit template
tests/
├── test_k_ais.py      # mocked subprocess / discovery / selection tests
├── test_discovery.py  # option schema, cache and optional parameter tests
├── test_pdf_video.py  # PDF, video job, archive and TTL tests
├── test_nobg_backends.py  # multi-backend discovery and POST /nobg tests
├── test_auto_and_cancellation.py  # auto-first defaults, process-group and job cancellation tests
├── test_chunked_upload_and_hex.py  # 1 MiB disk streaming, 413 caps and hex/auto ASR engine tests
└── test_keyframe_serving.py   # per-keyframe PNG serving, traversal guards and structured metadata
```

## Rules

- `uv` only — never `pip`.
- No hardcoded absolute paths or machine-specific assumptions; detection is always live via PATH and `K_AIS_*` environment overrides.
- Never expose environment dumps, tokens, secrets or personal filesystem paths through `/capabilities` (including `schema`/`options`) or error messages; discover model/asset dirs via `XDG_*` or `$HOME` at runtime.
- Never use `shell=True`; always pass argument lists to subprocesses.
- Image generation and editing share one `asyncio.Semaphore(1)` so the underlying daemon's auto-start and idle watchdog own VRAM lifecycle; Docling PDF-rich and video runs share a separate `asyncio.Semaphore(1)` for XPU serialization.
- Always export images with `--image-export-mode referenced` (never `embedded` base64).
- Stream file uploads to disk in 1 MiB chunks with hard caps (`K_AIS_MAX_UPLOAD_MB` default 100, `K_AIS_MAX_VIDEO_MB` default 500), returning HTTP 413 and deleting partial files immediately.
- Spawn backend CLIs in their own process group and terminate the whole group (SIGTERM -> 2s -> SIGKILL) on client disconnect, timeout or cancellation; never force `device=cpu` in defaults — `auto` lets backends select the best accelerator.
- Remain agnostic: no personal names, accounts, handles or machine paths in code, tests or docs (author/license metadata excluded).
