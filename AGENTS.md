# k-ais

Agnostic local AI microservice exposing speech, text, OCR, detection and image backends over a single HTTP API.

## Purpose

Thin, stateless orchestration layer over already-installed local CLIs. The service owns no models and downloads no weights: it discovers backends dynamically and proxies requests to them.

## Structure

```
src/k_ais/
├── __init__.py       # package version
├── capabilities.py   # live PATH/env backend discovery and 'auto' selection
├── server.py         # FastAPI app and backend adapters
└── cli.py            # k-ais serve / k-ais capabilities
deploy/
└── k-ais.service     # agnostic systemd user unit template
tests/
└── test_k_ais.py     # mocked subprocess / discovery / selection tests
```

## Rules

- `uv` only — never `pip`.
- No hardcoded absolute paths or machine-specific assumptions; detection is always live via PATH and `K_AIS_*` environment overrides.
- Never expose environment dumps, tokens or secrets through `/capabilities` or error messages.
- Never use `shell=True`; always pass argument lists to subprocesses.
- Image generation and editing share one `asyncio.Semaphore(1)` so the underlying daemon's auto-start and idle watchdog own VRAM lifecycle.
- Remain agnostic: no personal names, accounts, handles or machine paths in code, tests or docs (author/license metadata excluded).
