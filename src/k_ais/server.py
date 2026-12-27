"""FastAPI microservice exposing local AI CLI backends over HTTP."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Sequence

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import UploadFile as StarletteUploadFile

from k_ais.capabilities import (
    BackendError,
    BackendExecutionError,
    BackendUnavailableError,
    CapabilityRegistry,
    UnsupportedBackendError,
)

DEFAULT_EDGE_VOICE = "en-US-EmmaMultilingualNeural"
_DEFAULT_TIMEOUT = 300.0
_SENSITIVE_RE = re.compile(
    r"(?i)((?:token|key|secret|password|authorization)[\s:=]+)[^\s,;]+"
)
_SUFFIX_RE = re.compile(r"[^A-Za-z0-9.]")

GENERATE_FLAGS: dict[str, tuple[str, type]] = {
    "negative": ("--negative", str),
    "width": ("--width", int),
    "height": ("--height", int),
    "steps": ("--steps", int),
    "cfg": ("--cfg", float),
    "seed": ("--seed", int),
    "sampler": ("--sampler", str),
    "scheduler": ("--scheduler", str),
    "model": ("--model", str),
    "timeout": ("--timeout", float),
}
EDIT_FLAGS: dict[str, tuple[str, type]] = {**GENERATE_FLAGS, "denoise": ("--denoise", float)}


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None
    backend: Literal["auto", "edge-tts", "piper"] = "auto"


class DetectRequest(BaseModel):
    text: str
    backend: Literal["auto", "uncanny", "lynote-ai", "houtini-ai"] = "auto"


@dataclass
class AppState:
    capabilities: CapabilityRegistry
    # Serializes confyui calls so its auto-start and idle watchdog own VRAM.
    image_lock: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))


def _safe_detail(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace").strip()
    text = _SENSITIVE_RE.sub(r"\1[redacted]", text)
    text = " ".join(text.split())
    return text[:400]


def _safe_suffix(filename: str | None, fallback: str = ".bin") -> str:
    suffix = Path(filename or "").suffix
    cleaned = _SUFFIX_RE.sub("", suffix)[:10]
    return f".{cleaned.lstrip('.')}" if cleaned.lstrip(".") else fallback


async def run_process(
    cmd: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
) -> tuple[bytes, bytes]:
    """Run a backend CLI without a shell and return (stdout, stderr)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise BackendExecutionError(f"Cannot start {cmd[0]}: {exc.strerror or exc}") from exc

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(input_bytes), timeout=timeout)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise BackendExecutionError(f"{cmd[0]} timed out after {timeout:g}s") from exc

    if proc.returncode != 0:
        raise BackendExecutionError(
            f"{cmd[0]} exited with status {proc.returncode}: {_safe_detail(stderr)}"
        )
    return stdout, stderr


async def stream_process(
    cmd: Sequence[str],
    media_type: str,
    *,
    input_bytes: bytes | None = None,
) -> StreamingResponse:
    """Stream a backend CLI's stdout directly to the HTTP client."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise BackendExecutionError(f"Cannot start {cmd[0]}: {exc.strerror or exc}") from exc

    async def chunks() -> AsyncIterator[bytes]:
        stderr_parts: list[bytes] = []

        async def drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                piece = await proc.stderr.read(4096)
                if not piece:
                    break
                stderr_parts.append(piece)

        stderr_task = asyncio.create_task(drain_stderr())
        assert proc.stdout is not None
        try:
            if input_bytes is not None and proc.stdin is not None:
                proc.stdin.write(input_bytes)
                await proc.stdin.drain()
                proc.stdin.close()
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    break
                yield chunk
            await asyncio.wait_for(proc.wait(), timeout=_DEFAULT_TIMEOUT)
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise
        finally:
            await stderr_task
        if proc.returncode != 0:
            raise BackendExecutionError(
                f"{cmd[0]} exited with status {proc.returncode}: {_safe_detail(b''.join(stderr_parts))}"
            )

    return StreamingResponse(chunks(), media_type=media_type)


def _image_flags(fields: dict[str, str], allowed: dict[str, tuple[str, type]]) -> list[str]:
    args: list[str] = []
    for key, (flag, caster) in allowed.items():
        if key not in fields or fields[key] == "":
            continue
        try:
            value = caster(fields[key])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid value for '{key}'") from exc
        args.extend([flag, str(value)])
    return args


async def _parse_image_request(
    request: Request,
) -> tuple[dict[str, str], StarletteUploadFile | None]:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        fields: dict[str, str] = {}
        uploads: list[StarletteUploadFile] = []
        for key, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                uploads.append(value)
            else:
                fields[key] = str(value)
        return fields, (uploads[0] if uploads else None)
    if "application/json" in content_type:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        return {k: str(v) for k, v in body.items() if v is not None}, None
    raise HTTPException(status_code=415, detail="Expected application/json or multipart/form-data")


@asynccontextmanager
async def _temp_upload(upload: UploadFile, fallback_suffix: str = ".bin") -> AsyncIterator[Path]:
    with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
        path = Path(directory) / f"input{_safe_suffix(upload.filename, fallback_suffix)}"
        path.write_bytes(await upload.read())
        yield path


def create_app() -> FastAPI:
    state = AppState(CapabilityRegistry())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.capabilities.refresh()
        yield

    app = FastAPI(title="k-ais", version="0.1.0", lifespan=lifespan)
    app.state.capabilities = state.capabilities
    app.state.image_lock = state.image_lock

    @app.exception_handler(UnsupportedBackendError)
    async def _unsupported(_request: Request, exc: UnsupportedBackendError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(BackendUnavailableError)
    async def _unavailable(_request: Request, exc: BackendUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(BackendExecutionError)
    async def _execution(_request: Request, exc: BackendExecutionError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": _safe_detail(str(exc).encode())})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/capabilities")
    @app.post("/capabilities/refresh")
    async def capabilities() -> dict[str, Any]:
        return state.capabilities.refresh()

    @app.post("/tts")
    async def tts(payload: TTSRequest) -> StreamingResponse:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        backend = state.capabilities.resolve("tts", payload.backend)
        path = state.capabilities.path(backend)
        voice = payload.voice
        if backend == "edge-tts":
            cmd = [
                path,
                "--text",
                payload.text,
                "--voice",
                voice or os.environ.get("K_AIS_EDGE_VOICE", DEFAULT_EDGE_VOICE),
                "--no-progress",
            ]
            return await stream_process(cmd, "audio/mpeg")

        # piper reads text from stdin and writes a WAV stream to stdout.
        model = voice or os.environ.get("K_AIS_PIPER_MODEL")
        cmd = [path]
        if model:
            cmd.extend(["--model", model])
        return await stream_process(cmd, "audio/wav", input_bytes=payload.text.encode("utf-8"))

    @app.post("/stt")
    async def stt(
        file: UploadFile = File(...),
        backend: Literal["auto", "hex", "whisper"] = Form("auto"),
        language: str | None = Form(None),
    ) -> dict[str, str]:
        selected = state.capabilities.resolve("stt", backend)
        path = state.capabilities.path(selected)
        async with _temp_upload(file) as source:
            if selected == "hex":
                cmd = [path, "transcribe", str(source)]
            else:
                model = os.environ.get("K_AIS_WHISPER_MODEL")
                cmd = [path, str(source), "--output_format", "txt", "--output_dir", str(source.parent)]
                if model:
                    cmd.extend(["--model", model])
            if language:
                cmd.extend(["--language", language])
            stdout, _ = await run_process(cmd)
            text = stdout.decode("utf-8", errors="replace").strip()
            if selected == "whisper":
                transcript = source.with_name(f"{source.stem}.txt")
                if transcript.is_file():
                    text = transcript.read_text(encoding="utf-8", errors="replace").strip()
        return {"backend": selected, "text": text}

    @app.post("/ocr")
    async def ocr(
        file: UploadFile = File(...),
        backend: Literal["auto", "tesseract", "docling"] = Form("auto"),
        lang: str | None = Form(None),
    ) -> dict[str, str]:
        selected = state.capabilities.resolve("ocr", backend)
        path = state.capabilities.path(selected)
        async with _temp_upload(file) as source:
            if selected == "tesseract":
                cmd = [path, str(source), "stdout"]
                if lang:
                    cmd.extend(["-l", lang])
                stdout, _ = await run_process(cmd)
                text = stdout.decode("utf-8", errors="replace").strip()
            else:
                cmd = [path, "convert", str(source), "--to", "text", "--output", str(source.parent)]
                stdout, _ = await run_process(cmd)
                converted = source.with_name(f"{source.stem}.txt")
                text = (
                    converted.read_text(encoding="utf-8", errors="replace").strip()
                    if converted.is_file()
                    else stdout.decode("utf-8", errors="replace").strip()
                )
        return {"backend": selected, "text": text}

    @app.post("/nobg")
    async def nobg(
        file: UploadFile = File(...),
        backend: Literal["auto", "nobg"] = Form("auto"),
    ) -> Response:
        selected = state.capabilities.resolve("nobg", backend)
        path = state.capabilities.path(selected)
        async with _temp_upload(file, ".png") as source:
            output = source.with_name("output.png")
            await run_process([path, "remove", str(source), "--output", str(output)])
            if not output.is_file():
                raise BackendExecutionError("nobg did not produce an output image")
            return Response(content=output.read_bytes(), media_type="image/png")

    @app.post("/detect")
    async def detect(payload: DetectRequest) -> dict[str, Any]:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        selected = state.capabilities.resolve("detect", payload.backend)
        path = state.capabilities.path(selected)
        if selected == "uncanny":
            cmd = [path, "scan", "--text", payload.text, "--format", "json"]
        else:
            # lynote-ai and houtini-ai both expose `scan --text <text> --json`.
            cmd = [path, "scan", "--text", payload.text, "--json"]
        stdout, _ = await run_process(cmd)
        raw = stdout.decode("utf-8", errors="replace").strip()
        try:
            result = json.loads(raw)
        except ValueError:
            result = {"raw": raw}
        return {"backend": selected, "result": result}

    @app.post("/image/generate")
    async def image_generate(request: Request) -> Response:
        selected = state.capabilities.resolve("image", "auto")
        path = state.capabilities.path(selected)
        fields, _ = await _parse_image_request(request)
        prompt = fields.pop("prompt", "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        args = _image_flags(fields, GENERATE_FLAGS)
        timeout = max(_DEFAULT_TIMEOUT, float(fields.get("timeout", _DEFAULT_TIMEOUT)) + 90.0)

        with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
            output = Path(directory) / "output.png"
            cmd = [path, "generate", prompt, *args, "--out", str(output)]
            async with state.image_lock:
                await run_process(cmd, timeout=timeout)
            if not output.is_file():
                raise BackendExecutionError("confyui did not produce an output image")
            return Response(content=output.read_bytes(), media_type="image/png")

    @app.post("/image/edit")
    async def image_edit(request: Request) -> Response:
        selected = state.capabilities.resolve("image", "auto")
        path = state.capabilities.path(selected)
        fields, upload = await _parse_image_request(request)
        prompt = fields.pop("prompt", "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        if upload is None:
            raise HTTPException(status_code=400, detail="source image file is required")
        args = _image_flags(fields, EDIT_FLAGS)
        timeout = max(_DEFAULT_TIMEOUT, float(fields.get("timeout", _DEFAULT_TIMEOUT)) + 90.0)

        with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
            source = Path(directory) / f"source{_safe_suffix(upload.filename, '.png')}"
            source.write_bytes(await upload.read())
            output = Path(directory) / "output.png"
            cmd = [path, "edit", str(source), prompt, *args, "--out", str(output)]
            async with state.image_lock:
                await run_process(cmd, timeout=timeout)
            if not output.is_file():
                raise BackendExecutionError("confyui did not produce an output image")
            return Response(content=output.read_bytes(), media_type="image/png")

    return app


app = create_app()
