"""FastAPI microservice exposing local AI CLI backends over HTTP."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Mapping, Sequence

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import UploadFile as StarletteUploadFile

from k_ais.capabilities import (
    BackendError,
    BackendExecutionError,
    BackendUnavailableError,
    CapabilityRegistry,
    UnsupportedBackendError,
)
from k_ais.discovery import ASR_MODEL_IDS, OptionsCache
from k_ais.jobs import JobStore
from k_ais.pdf_video import (
    classify_text,
    find_docling_outputs,
    parse_pdfinfo,
    parse_pdffonts,
    parse_pages_spec,
    parse_vtt,
)

DEFAULT_EDGE_VOICE = "en-US-EmmaMultilingualNeural"
_DEFAULT_TIMEOUT = 300.0
_DOCLING_TIMEOUT = 1800.0
_UPLOAD_CHUNK = 1024 * 1024  # 1 MiB streaming chunks
_DEFAULT_MAX_UPLOAD_MB = 100
_DEFAULT_MAX_VIDEO_MB = 500
_OCR_LANG = "eng+fra"
_ASR_MODELS = ASR_MODEL_IDS
_SENSITIVE_RE = re.compile(
    r"(?i)((?:token|key|secret|password|authorization)[\s:=]+)[^\s,;]+"
)
_SUFFIX_RE = re.compile(r"[^A-Za-z0-9.]")
_OCR_LANG_RE = re.compile(r"^[a-z0-9_+]+$")
_MODEL_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]{1,120}$")
_STT_LANG_RE = re.compile(r"^(?:auto|[a-z]{2,3}(?:-[A-Za-z]{2,8})?)$")
_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")
_PITCH_RE = re.compile(r"^[+-]\d{1,3}Hz$")
_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_KEYFRAME_RE = re.compile(r"^keyframe_[0-9]+\.png$")
_SAFE_FRAME_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*\.png$")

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
    rate: str | None = None
    pitch: str | None = None
    backend: Literal["auto", "edge-tts", "piper"] = "auto"


class DetectRequest(BaseModel):
    text: str
    backend: Literal["auto", "uncanny", "lynote-ai", "houtini-ai"] = "auto"


@dataclass
class AppState:
    capabilities: CapabilityRegistry
    options: OptionsCache = field(default_factory=OptionsCache)
    # Serializes confyui calls so its auto-start and idle watchdog own VRAM.
    image_lock: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    # Serializes Docling XPU/CPU-heavy runs across rich PDF and video jobs.
    docling_lock: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    jobs: JobStore = field(default_factory=JobStore)
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    # Active background job workers indexed by job_id for clean cancellation.
    job_tasks: dict[str, asyncio.Task[Any]] = field(default_factory=dict)


def _safe_detail(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace").strip()
    text = _SENSITIVE_RE.sub(r"\1[redacted]", text)
    text = " ".join(text.split())
    return text[:400]


def _safe_suffix(filename: str | None, fallback: str = ".bin") -> str:
    suffix = Path(filename or "").suffix
    cleaned = _SUFFIX_RE.sub("", suffix)[:10]
    return f".{cleaned.lstrip('.')}" if cleaned.lstrip(".") else fallback


def _process_group_kwargs() -> dict[str, Any]:
    """Isolate each backend CLI in its own process group for whole-tree cleanup."""
    if os.name == "posix":
        return {"start_new_session": True}
    if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {}


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminate the entire process group: SIGTERM, wait 2s, then SIGKILL."""
    if proc.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            with suppress(ProcessLookupError, OSError):
                proc.kill()
    else:
        with suppress(ProcessLookupError, OSError):
            proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
        return
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with suppress(ProcessLookupError, OSError):
        proc.kill()
    with suppress(asyncio.CancelledError):
        await proc.wait()


async def _watch_disconnect(request: Request, event: asyncio.Event) -> None:
    """Poll request.is_disconnected() roughly every 0.25s until it disconnects."""
    while True:
        try:
            disconnected = await asyncio.wait_for(request.is_disconnected(), timeout=0.25)
        except asyncio.TimeoutError:
            continue
        except (OSError, RuntimeError):
            return
        if disconnected:
            event.set()
            return
        await asyncio.sleep(0.25)


async def run_process(
    cmd: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
    request: Request | None = None,
) -> tuple[bytes, bytes]:
    """Run a backend CLI in its own process group without a shell.

    Client disconnects, task cancellation and timeouts terminate the whole
    process group (SIGTERM -> 2s -> SIGKILL) so no child keeps burning CPU/GPU.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **_process_group_kwargs(),
        )
    except OSError as exc:
        raise BackendExecutionError(f"Cannot start {cmd[0]}: {exc.strerror or exc}") from exc

    disconnected = asyncio.Event()
    monitor = (
        asyncio.create_task(_watch_disconnect(request, disconnected))
        if request is not None
        else None
    )
    disconnect_wait = asyncio.create_task(disconnected.wait())
    communicate = asyncio.create_task(proc.communicate(input_bytes))
    try:
        done, _ = await asyncio.wait(
            [communicate, disconnect_wait],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if communicate not in done:
            if disconnected.is_set():
                raise asyncio.CancelledError()
            raise asyncio.TimeoutError()
        stdout, stderr = communicate.result()
        if disconnected.is_set():
            await _terminate_process_group(proc)
        if proc.returncode != 0:
            raise BackendExecutionError(
                f"{cmd[0]} exited with status {proc.returncode}: {_safe_detail(stderr)}"
            )
        return stdout, stderr
    except asyncio.CancelledError:
        await _terminate_process_group(proc)
        raise
    except asyncio.TimeoutError as exc:
        await _terminate_process_group(proc)
        raise BackendExecutionError(f"{cmd[0]} timed out after {timeout:g}s") from exc
    except BaseException:
        await _terminate_process_group(proc)
        raise
    finally:
        disconnect_wait.cancel()
        with suppress(asyncio.CancelledError):
            await disconnect_wait
        if monitor is not None:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor
        if not communicate.done():
            communicate.cancel()
            with suppress(asyncio.CancelledError):
                await communicate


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
            **_process_group_kwargs(),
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
            await _terminate_process_group(proc)
            raise
        finally:
            await stderr_task
        if proc.returncode != 0:
            raise BackendExecutionError(
                f"{cmd[0]} exited with status {proc.returncode}: {_safe_detail(b''.join(stderr_parts))}"
            )

    return StreamingResponse(chunks(), media_type=media_type)


def _image_flags(
    fields: dict[str, str],
    allowed: dict[str, tuple[str, type]],
    schema: Mapping[str, Any] | None = None,
) -> list[str]:
    args: list[str] = []
    bounds = {
        "width": (64, 4096),
        "height": (64, 4096),
        "steps": (
            int(schema["image"]["steps"]["min"]) if schema else 1,
            int(schema["image"]["steps"]["max"]) if schema else 100,
        ),
    }
    for key, (flag, caster) in allowed.items():
        if key not in fields or fields[key] == "":
            continue
        try:
            value = caster(fields[key])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid value for '{key}'") from exc
        if key in bounds and not (bounds[key][0] <= value <= bounds[key][1]):
            raise HTTPException(status_code=400, detail=f"Value for '{key}' out of range")
        args.extend([flag, str(value)])
    return args


def _allowed_image_flags(schema: Mapping[str, Any], *, edit: bool = False) -> dict[str, tuple[str, type]]:
    allowed = dict(EDIT_FLAGS if edit else GENERATE_FLAGS)
    if schema["image"]["supports"].get("workflow"):
        allowed["workflow"] = ("--workflow", str)
    return allowed


def _image_timeout(fields: dict[str, str]) -> float:
    raw = fields.get("timeout", _DEFAULT_TIMEOUT)
    try:
        return max(_DEFAULT_TIMEOUT, float(raw) + 90.0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid value for 'timeout'") from exc


def _hex_color(value: str | None, name: str) -> str | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if not _HEX_COLOR_RE.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail=f"Invalid '{name}' value (expected hex color)")
    return cleaned.lstrip("#")


def _unit_float(value: str | None, name: str) -> str | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid '{name}' value") from exc
    if not 0.0 <= parsed <= 1.0:
        raise HTTPException(status_code=400, detail=f"Value for '{name}' out of range (0.0-1.0)")
    return str(parsed)


def _bool_form(value: str | None, name: str) -> bool:
    if value is None or not value.strip():
        return False
    cleaned = value.strip().lower()
    if cleaned in ("1", "true", "yes", "on"):
        return True
    if cleaned in ("0", "false", "no", "off"):
        return False
    raise HTTPException(status_code=400, detail=f"Invalid '{name}' value")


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


def _max_upload_mb(env_key: str = "K_AIS_MAX_UPLOAD_MB", default: int = _DEFAULT_MAX_UPLOAD_MB) -> int:
    """Read a positive upload size limit in MiB from the environment (live)."""
    raw = os.environ.get(env_key)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(float(raw.strip()))
    except ValueError:
        return default
    return value if value > 0 else default


async def _stream_upload_to_file(
    upload: UploadFile,
    directory: Path,
    fallback_suffix: str = ".bin",
    *,
    max_mb: int | None = None,
    name: str | None = None,
) -> Path:
    """Stream an UploadFile to disk in 1 MiB chunks, enforcing a hard size cap.

    A rejected (or cancelled) upload removes its partial file immediately so
    disk usage stays bounded even for hostile or aborted requests.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (Path(name).name if name else f"input{_safe_suffix(upload.filename, fallback_suffix)}")
    limit = _max_upload_mb() if max_mb is None else max_mb
    max_bytes = limit * _UPLOAD_CHUNK
    total = 0
    try:
        with path.open("wb") as handle:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload too large (max {limit} MB)",
                    )
                handle.write(chunk)
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise
    return path


async def _save_upload(
    upload: UploadFile,
    directory: Path,
    fallback_suffix: str = ".bin",
    *,
    max_mb: int | None = None,
    name: str | None = None,
) -> Path:
    return await _stream_upload_to_file(
        upload,
        directory,
        fallback_suffix,
        max_mb=_max_upload_mb() if max_mb is None else max_mb,
        name=name,
    )


@asynccontextmanager
async def _temp_upload(
    upload: UploadFile,
    fallback_suffix: str = ".bin",
    *,
    max_mb: int | None = None,
    name: str | None = None,
) -> AsyncIterator[Path]:
    with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
        yield await _save_upload(upload, Path(directory), fallback_suffix, max_mb=max_mb, name=name)


def _page_flags(first: int | None, last: int | None) -> list[str]:
    flags: list[str] = []
    if first is not None:
        flags.extend(["-f", str(first)])
    if last is not None:
        flags.extend(["-l", str(last)])
    return flags


async def _pdf_metadata(
    pdfinfo_bin: str,
    source: Path,
    *,
    request: Request | None = None,
) -> dict[str, Any]:
    stdout, _ = await run_process([pdfinfo_bin, str(source)], request=request)
    metadata = parse_pdfinfo(stdout.decode("utf-8", errors="replace"))
    try:
        metadata["Pages"] = int(metadata["Pages"])
    except (KeyError, ValueError):
        pass
    return metadata


async def _schema(state: AppState) -> dict[str, Any]:
    """Return the briefly cached live option schema."""
    return await asyncio.to_thread(state.options.get)


async def _ocr_lang(state: AppState, lang: str | None = None) -> str:
    if lang is not None:
        cleaned = lang.strip()
        if not _OCR_LANG_RE.fullmatch(cleaned):
            raise HTTPException(status_code=400, detail="Invalid 'lang' value")
        return cleaned
    schema = await _schema(state)
    default = schema["ocr"].get("default_lang") or _OCR_LANG
    return default if _OCR_LANG_RE.fullmatch(default) else _OCR_LANG


def _schedule(state: AppState, coro: Any, *, job_id: str | None = None) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    state.tasks.add(task)

    def _done(finished: asyncio.Task[Any]) -> None:
        state.tasks.discard(finished)
        if job_id is not None and state.job_tasks.get(job_id) is finished:
            state.job_tasks.pop(job_id, None)

    task.add_done_callback(_done)
    if job_id is not None:
        state.job_tasks[job_id] = task
    return task


def _cleanup_job_work(state: AppState, job_id: str) -> None:
    """Remove uploaded input, partial outputs and archives; keep job.json status."""
    try:
        workdir = state.jobs.workdir(job_id)
    except LookupError:
        return
    if not workdir.is_dir():
        return
    for entry in workdir.iterdir():
        if entry.name == "job.json":
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            with suppress(OSError):
                entry.unlink()


async def _cleanup_loop(store: JobStore, interval: float = 300.0) -> None:
    while True:
        await asyncio.sleep(interval)
        store.cleanup()


def _collect_files(out_dir: Path) -> list[tuple[Path, str]]:
    return [(p, p.relative_to(out_dir).as_posix()) for p in sorted(out_dir.rglob("*")) if p.is_file()]


def _is_safe_keyframe_name(filename: str) -> bool:
    """Accept only single-component PNG names safe to expose under keyframes/."""
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
        or Path(filename).name != filename
    ):
        return False
    return bool(_KEYFRAME_RE.fullmatch(filename) or _SAFE_FRAME_RE.fullmatch(filename))


def _validate_keyframe_filename(filename: str) -> str:
    if not _is_safe_keyframe_name(filename):
        raise HTTPException(status_code=400, detail="Invalid keyframe filename")
    return filename


def _publish_keyframes(
    state: AppState,
    job_id: str,
    frames: Sequence[Path],
    per_frame_ocr: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Mirror keyframe PNGs into the job's served directory and build metadata."""
    frames_dir = state.jobs.workdir(job_id) / "keyframes"
    metadata: list[dict[str, Any]] = []
    for index, path in enumerate(frames, start=1):
        name = path.name
        if not _is_safe_keyframe_name(name) or not path.is_file():
            continue
        frames_dir.mkdir(parents=True, exist_ok=True)
        served = frames_dir / name
        if path.resolve() != served.resolve():
            shutil.copyfile(path, served)
        metadata.append(
            {
                "index": index,
                "filename": name,
                "url": f"/jobs/{job_id}/keyframes/{name}",
                "ocr_text": per_frame_ocr.get(name, ""),
                "size_bytes": path.stat().st_size,
            }
        )
    return metadata


def _finish_job_cancelled(state: AppState, job_id: str) -> None:
    state.jobs.update(
        job_id,
        status="cancelled",
        progress="cancelled",
        finished_at=time.time(),
        result={"error": None},
    )
    _cleanup_job_work(state, job_id)


def _finish_job_failed(state: AppState, job_id: str, exc: Exception) -> None:
    state.jobs.update(
        job_id,
        status="failed",
        progress="failed",
        finished_at=time.time(),
        result={"error": _safe_detail(str(exc).encode())},
    )


async def _run_video_job(
    state: AppState,
    job_id: str,
    source: Path,
    *,
    docling_bin: str,
    tesseract_bin: str | None,
    sampling_mode: str,
    ocr_keyframes: bool,
    asr_model: str,
    ocr_lang: str,
    request: Request | None = None,
) -> None:
    """Background worker: Docling VideoPipeline -> optional tesseract -> archive."""
    out_dir = source.parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    state.jobs.update(job_id, status="running", progress="docling", started_at=time.time())
    try:
        cmd = [
            docling_bin,
            "convert",
            str(source),
            "--to",
            "md",
            "--to",
            "vtt",
            "--image-export-mode",
            "referenced",
            "--video-sampling-mode",
            sampling_mode,
            "--asr-model",
            asr_model,
            "--output",
            str(out_dir),
        ]
        async with state.docling_lock:
            await run_process(cmd, timeout=_DOCLING_TIMEOUT, request=request)

        markdown, _, artifacts = find_docling_outputs(out_dir, source.stem)
        vtt_path = out_dir / f"{source.stem}.vtt"
        transcript = (
            parse_vtt(vtt_path.read_text(encoding="utf-8", errors="replace"))
            if vtt_path.is_file()
            else ""
        )

        ocr_texts: list[str] = []
        if ocr_keyframes and artifacts and tesseract_bin:
            state.jobs.update(job_id, progress="ocr")
            for image in artifacts:
                stdout, _ = await run_process(
                    [tesseract_bin, str(image), "stdout", "-l", ocr_lang],
                    timeout=120.0,
                    request=request,
                )
                ocr_texts.append(stdout.decode("utf-8", errors="replace").strip())
            sections = [
                f"### {image.name}\n{text}"
                for image, text in zip(artifacts, ocr_texts)
                if text
            ]
            if sections:
                markdown = (
                    markdown.rstrip() + "\n\n## Keyframe OCR\n\n" + "\n\n".join(sections) + "\n"
                )
            ocr_file = out_dir / "keyframe-ocr.txt"
            ocr_file.write_text(
                "\n\n".join(
                    f"### {image.name}\n{text}"
                    for image, text in zip(artifacts, ocr_texts)
                    if text
                ),
                encoding="utf-8",
            )

        state.jobs.update(job_id, progress="packaging")
        per_frame_ocr = {image.name: text for image, text in zip(artifacts, ocr_texts)}
        keyframes = _publish_keyframes(state, job_id, artifacts, per_frame_ocr)
        state.jobs.make_archive(state.jobs.archive_path(job_id), _collect_files(out_dir))
        state.jobs.update(
            job_id,
            status="completed",
            progress="completed",
            finished_at=time.time(),
            result={
                "asr_engine": "docling_whisper",
                "markdown": markdown,
                "transcript": transcript,
                "keyframe_count": len(artifacts),
                "keyframes": keyframes,
                "ocr_text": "\n\n".join(text for text in ocr_texts if text) or None,
                "error": None,
                "archive_url": f"/jobs/{job_id}/archive",
            },
        )
    except asyncio.CancelledError:
        _finish_job_cancelled(state, job_id)
        raise
    except Exception as exc:
        _finish_job_failed(state, job_id, exc)


_HEX_MAX_KEYFRAMES = 24


async def _extract_hex_keyframes(
    ffmpeg_bin: str,
    source: Path,
    frames_dir: Path,
    sampling_mode: str,
    *,
    request: Request | None = None,
) -> list[Path]:
    """Sample up to _HEX_MAX_KEYFRAMES PNGs via ffmpeg scene or fixed interval."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "keyframe_%04d.png")
    if sampling_mode == "scene":
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source),
            "-vf", r"select=gt(scene\,0.3)",
            "-fps_mode", "vfr",
            "-frames:v", str(_HEX_MAX_KEYFRAMES),
            pattern,
        ]
        await run_process(cmd, timeout=_DEFAULT_TIMEOUT, request=request)
        frames = sorted(frames_dir.glob("keyframe_*.png"))
        if frames:
            return frames
        # Mostly static video: fall back to fixed interval for predictable coverage.
        for stale in frames_dir.glob("keyframe_*.png"):
            with suppress(OSError):
                stale.unlink()
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-vf", "fps=1/10",
        "-frames:v", str(_HEX_MAX_KEYFRAMES),
        pattern,
    ]
    await run_process(cmd, timeout=_DEFAULT_TIMEOUT, request=request)
    frames = sorted(frames_dir.glob("keyframe_*.png"))
    if frames:
        return frames
    # Very short clip (<10s): extract at least the first representative frame.
    fallback_cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-frames:v", "1",
        str(frames_dir / "keyframe_0001.png"),
    ]
    await run_process(fallback_cmd, timeout=_DEFAULT_TIMEOUT, request=request)
    return sorted(frames_dir.glob("keyframe_*.png"))


def _build_hex_digest(transcript: str, artifacts: list[Path], ocr_texts: list[str]) -> str:
    lines = [
        "# Video Digest",
        "",
        "## Transcript",
        "",
        transcript or "_No speech detected._",
        "",
    ]
    if artifacts:
        lines.extend(["## Keyframes", ""])
        for image, text in zip(artifacts, ocr_texts):
            lines.extend(
                [f"### {image.name}", "", f"![{image.name}](keyframes/{image.name})", ""]
            )
            if text:
                lines.extend([text, ""])
        sections = [
            f"### {image.name}\n{text}"
            for image, text in zip(artifacts, ocr_texts)
            if text
        ]
        if sections:
            lines.extend(["## Keyframe OCR", "", *sections, ""])
    return "\n".join(lines).rstrip() + "\n"


async def _run_hex_video_job(
    state: AppState,
    job_id: str,
    source: Path,
    *,
    hex_bin: str,
    ffmpeg_bin: str,
    tesseract_bin: str | None,
    sampling_mode: str,
    ocr_keyframes: bool,
    ocr_lang: str,
    request: Request | None = None,
) -> None:
    """Fast background worker: ffmpeg WAV -> hex ASR -> ffmpeg keyframes -> OCR -> archive."""
    out_dir = source.parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    state.jobs.update(job_id, status="running", progress="extract_audio", started_at=time.time())
    try:
        wav_path = out_dir / "audio.wav"
        await run_process(
            [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(wav_path),
            ],
            timeout=_DEFAULT_TIMEOUT,
            request=request,
        )

        state.jobs.update(job_id, progress="transcribe")
        transcribe_cmd = [hex_bin, "transcribe", str(wav_path)]
        chosen_model = os.environ.get("K_AIS_HEX_MODEL")
        if chosen_model and _MODEL_TOKEN_RE.fullmatch(chosen_model.strip()):
            transcribe_cmd.extend(["--model", chosen_model.strip()])
        stdout, _ = await run_process(transcribe_cmd, timeout=_DEFAULT_TIMEOUT, request=request)
        transcript = stdout.decode("utf-8", errors="replace").strip()
        with suppress(OSError):
            wav_path.unlink()  # keep the archive lean

        state.jobs.update(job_id, progress="keyframes")
        artifacts = await _extract_hex_keyframes(
            ffmpeg_bin, source, out_dir / "keyframes", sampling_mode, request=request
        )

        ocr_texts = [""] * len(artifacts)
        if ocr_keyframes and artifacts and tesseract_bin:
            state.jobs.update(job_id, progress="ocr")
            for index, image in enumerate(artifacts):
                stdout, _ = await run_process(
                    [tesseract_bin, str(image), "stdout", "-l", ocr_lang],
                    timeout=120.0,
                    request=request,
                )
                ocr_texts[index] = stdout.decode("utf-8", errors="replace").strip()
            sections = "\n\n".join(
                f"### {image.name}\n{text}"
                for image, text in zip(artifacts, ocr_texts)
                if text
            )
            if sections:
                (out_dir / "keyframe-ocr.txt").write_text(sections, encoding="utf-8")

        state.jobs.update(job_id, progress="packaging")
        per_frame_ocr = {image.name: text for image, text in zip(artifacts, ocr_texts)}
        keyframes = _publish_keyframes(state, job_id, artifacts, per_frame_ocr)
        (out_dir / "transcript.txt").write_text(transcript, encoding="utf-8")
        markdown = _build_hex_digest(transcript, artifacts, ocr_texts)
        (out_dir / "digest.md").write_text(markdown, encoding="utf-8")
        state.jobs.make_archive(state.jobs.archive_path(job_id), _collect_files(out_dir))
        state.jobs.update(
            job_id,
            status="completed",
            progress="completed",
            finished_at=time.time(),
            result={
                "asr_engine": "hex",
                "markdown": markdown,
                "transcript": transcript,
                "keyframe_count": len(artifacts),
                "keyframes": keyframes,
                "ocr_text": "\n\n".join(text for text in ocr_texts if text) or None,
                "error": None,
                "archive_url": f"/jobs/{job_id}/archive",
            },
        )
    except asyncio.CancelledError:
        _finish_job_cancelled(state, job_id)
        raise
    except Exception as exc:
        _finish_job_failed(state, job_id, exc)


def create_app() -> FastAPI:
    state = AppState(CapabilityRegistry())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        snapshot = await asyncio.to_thread(state.capabilities.refresh)
        await asyncio.to_thread(state.options.get, refresh=True, snapshot=snapshot)
        cleanup_task = asyncio.create_task(_cleanup_loop(state.jobs))
        try:
            yield
        finally:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            for task in list(state.tasks):
                task.cancel()
            if state.tasks:
                await asyncio.gather(*state.tasks, return_exceptions=True)

    app = FastAPI(title="k-ais", version="0.1.0", lifespan=lifespan)
    app.state.capabilities = state.capabilities
    app.state.options = state.options
    app.state.image_lock = state.image_lock
    app.state.docling_lock = state.docling_lock
    app.state.jobs = state.jobs
    app.state.job_tasks = state.job_tasks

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
    async def capabilities(request: Request, refresh: bool = False) -> dict[str, Any]:
        force = refresh or request.url.path == "/capabilities/refresh"
        snapshot = await asyncio.to_thread(state.capabilities.refresh)
        schema = await asyncio.to_thread(state.options.get, refresh=force, snapshot=snapshot)
        return {**snapshot, "schema": schema, "options": schema}

    @app.post("/tts")
    async def tts(payload: TTSRequest) -> StreamingResponse:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        backend = state.capabilities.resolve("tts", payload.backend)
        path = state.capabilities.path(backend)
        schema = await _schema(state)
        supports = schema["tts"]["supports"]
        voice = payload.voice
        if backend == "edge-tts":
            chosen_voice = voice or os.environ.get("K_AIS_EDGE_VOICE", DEFAULT_EDGE_VOICE)
            if not _MODEL_TOKEN_RE.fullmatch(chosen_voice):
                raise HTTPException(status_code=400, detail="Invalid 'voice' value")
            if payload.rate is not None and not _RATE_RE.fullmatch(payload.rate.strip()):
                raise HTTPException(status_code=400, detail="Invalid 'rate' value (expected e.g. +10%)")
            if payload.pitch is not None and not _PITCH_RE.fullmatch(payload.pitch.strip()):
                raise HTTPException(status_code=400, detail="Invalid 'pitch' value (expected e.g. +2Hz)")
            cmd = [
                path,
                "--text",
                payload.text,
                "--voice",
                chosen_voice,
                "--no-progress",
            ]
            if supports.get("rate", True) and payload.rate is not None:
                cmd.extend(["--rate", payload.rate.strip()])
            if supports.get("pitch", True) and payload.pitch is not None:
                cmd.extend(["--pitch", payload.pitch.strip()])
            return await stream_process(cmd, "audio/mpeg")

        # piper reads text from stdin and writes a WAV stream to stdout.
        model = voice or os.environ.get("K_AIS_PIPER_MODEL")
        cmd = [path]
        if model:
            cmd.extend(["--model", model])
        return await stream_process(cmd, "audio/wav", input_bytes=payload.text.encode("utf-8"))

    @app.post("/stt")
    async def stt(
        request: Request,
        file: UploadFile = File(...),
        backend: Literal["auto", "hex", "whisper"] = Form("auto"),
        language: str | None = Form(None),
        model: str | None = Form(None),
    ) -> dict[str, str]:
        selected = state.capabilities.resolve("stt", backend)
        path = state.capabilities.path(selected)
        schema = await _schema(state)
        supports = schema["stt"]["supports"]
        if model is not None and not _MODEL_TOKEN_RE.fullmatch(model.strip()):
            raise HTTPException(status_code=400, detail="Invalid 'model' value")
        if language is not None and language.strip() and not _STT_LANG_RE.fullmatch(language.strip()):
            raise HTTPException(status_code=400, detail="Invalid 'language' value")
        model = model.strip() if model else None
        language = language.strip() if language else None
        async with _temp_upload(file) as source:
            if selected == "hex":
                cmd = [path, "transcribe", str(source)]
                chosen_model = model or os.environ.get("K_AIS_HEX_MODEL")
                if chosen_model and supports.get("model", True):
                    if not _MODEL_TOKEN_RE.fullmatch(chosen_model):
                        raise HTTPException(status_code=400, detail="Invalid 'model' value")
                    cmd.extend(["--model", chosen_model])
                if language and supports.get("language", True):
                    cmd.extend(["--language", language])
            else:
                chosen_model = model or os.environ.get("K_AIS_WHISPER_MODEL")
                cmd = [path, str(source), "--output_format", "txt", "--output_dir", str(source.parent)]
                if chosen_model:
                    cmd.extend(["--model", chosen_model])
                if language:
                    cmd.extend(["--language", language])
            stdout, _ = await run_process(cmd, request=request)
            text = stdout.decode("utf-8", errors="replace").strip()
            if selected == "whisper":
                transcript = source.with_name(f"{source.stem}.txt")
                if transcript.is_file():
                    text = transcript.read_text(encoding="utf-8", errors="replace").strip()
        return {"backend": selected, "text": text}

    @app.post("/ocr")
    async def ocr(
        request: Request,
        file: UploadFile = File(...),
        backend: Literal["auto", "tesseract", "docling"] = Form("auto"),
        lang: str | None = Form(None),
    ) -> dict[str, str]:
        selected = state.capabilities.resolve("ocr", backend)
        path = state.capabilities.path(selected)
        ocr_lang = await _ocr_lang(state, lang)
        async with _temp_upload(file) as source:
            if selected == "tesseract":
                cmd = [path, str(source), "stdout", "-l", ocr_lang]
                stdout, _ = await run_process(cmd, request=request)
                text = stdout.decode("utf-8", errors="replace").strip()
            else:
                cmd = [path, "convert", str(source), "--to", "text", "--output", str(source.parent)]
                stdout, _ = await run_process(cmd, request=request)
                converted = source.with_name(f"{source.stem}.txt")
                text = (
                    converted.read_text(encoding="utf-8", errors="replace").strip()
                    if converted.is_file()
                    else stdout.decode("utf-8", errors="replace").strip()
                )
        return {"backend": selected, "text": text}

    @app.post("/nobg")
    async def nobg(
        request: Request,
        file: UploadFile = File(...),
        backend: str = Form("auto"),
        device: str | None = Form("auto"),
        model: str | None = Form(None),
        bg_color: str | None = Form(None),
        fg_color: str | None = Form(None),
        bg_threshold: str | None = Form(None),
        fg_threshold: str | None = Form(None),
        strict: str | None = Form(None),
        trim: str | None = Form(None),
        alpha: str | None = Form(None),
    ) -> Response:
        selected = state.capabilities.resolve("nobg", backend.strip().lower())
        path = state.capabilities.path(selected)
        schema = (await _schema(state))["nobg"]
        backend_meta = next(
            (entry for entry in schema.get("backends", []) if entry["id"] == selected), {}
        )
        supports = backend_meta.get("supports", schema["supports"])

        bg_hex = _hex_color(bg_color, "bg_color")
        fg_hex = _hex_color(fg_color, "fg_color")
        bg_snap = _unit_float(bg_threshold, "bg_threshold")
        fg_sim = _unit_float(fg_threshold, "fg_threshold")
        use_strict = _bool_form(strict, "strict")
        use_trim = _bool_form(trim, "trim")
        use_alpha = _bool_form(alpha, "alpha")

        if selected == "nobg":
            if device is not None:
                device = device.strip().lower()
                if schema["devices"] and device not in schema["devices"]:
                    raise HTTPException(status_code=400, detail="Invalid 'device' value")
            if model is not None and not _MODEL_TOKEN_RE.fullmatch(model.strip()):
                raise HTTPException(status_code=400, detail="Invalid 'model' value")

        async with _temp_upload(file, ".png") as source:
            output = source.with_name("output.png")
            if selected == "bgone":
                # bgone treats the second positional as the exact output file.
                cmd = [path]
                if bg_hex and supports.get("bg_color"):
                    cmd.extend(["--bg", bg_hex])
                if fg_hex and supports.get("fg_color"):
                    cmd.extend(["--fg", fg_hex])
                if bg_snap and supports.get("bg_threshold"):
                    cmd.extend(["--bg-threshold", bg_snap])
                if fg_sim and supports.get("fg_threshold"):
                    cmd.extend(["--fg-threshold", fg_sim])
                if use_strict and supports.get("strict"):
                    cmd.append("--strict")
                if use_trim and supports.get("trim"):
                    cmd.append("--trim")
                cmd.extend([str(source), str(output)])
            elif selected == "rembg":
                cmd = [path, "i", str(source), str(output)]
                if model and supports.get("model"):
                    if not _MODEL_TOKEN_RE.fullmatch(model.strip()):
                        raise HTTPException(status_code=400, detail="Invalid 'model' value")
                    cmd.extend(["--model", model.strip()])
                if use_alpha and supports.get("alpha"):
                    cmd.append("--alpha")
            else:
                cmd = [path, "remove", str(source), "--output", str(output)]
                # device=auto (or None) must omit --device: nobg auto-detects the
                # fastest accelerator itself, while --device auto is a runtime error.
                if device and device != "auto" and schema["supports"].get("device"):
                    cmd.extend(["--device", device])
                if model and schema["supports"].get("model"):
                    cmd.extend(["--model", model.strip()])
            await run_process(cmd, request=request)
            if not output.is_file():
                raise BackendExecutionError(f"{selected} did not produce an output image")
            return Response(
                content=output.read_bytes(),
                media_type="image/png",
                headers={"X-Backend": selected},
            )

    @app.post("/detect")
    async def detect(request: Request, payload: DetectRequest) -> dict[str, Any]:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        selected = state.capabilities.resolve("detect", payload.backend)
        path = state.capabilities.path(selected)
        if selected == "uncanny":
            cmd = [path, "scan", "--text", payload.text, "--format", "json"]
        else:
            # lynote-ai and houtini-ai both expose `scan --text <text> --json`.
            cmd = [path, "scan", "--text", payload.text, "--json"]
        stdout, _ = await run_process(cmd, request=request)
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
        schema = await _schema(state)
        args = _image_flags(fields, _allowed_image_flags(schema), schema)
        timeout = _image_timeout(fields)

        with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
            output = Path(directory) / "output.png"
            cmd = [path, "generate", prompt, *args, "--out", str(output)]
            async with state.image_lock:
                await run_process(cmd, timeout=timeout, request=request)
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
        schema = await _schema(state)
        args = _image_flags(fields, _allowed_image_flags(schema, edit=True), schema)
        timeout = _image_timeout(fields)

        with tempfile.TemporaryDirectory(prefix="k-ais-") as directory:
            source = await _stream_upload_to_file(
                upload, Path(directory), ".png", name=f"source{_safe_suffix(upload.filename, '.png')}"
            )
            output = Path(directory) / "output.png"
            cmd = [path, "edit", str(source), prompt, *args, "--out", str(output)]
            async with state.image_lock:
                await run_process(cmd, timeout=timeout, request=request)
            if not output.is_file():
                raise BackendExecutionError("confyui did not produce an output image")
            return Response(content=output.read_bytes(), media_type="image/png")

    @app.post("/pdf/extract")
    async def pdf_extract(
        request: Request,
        file: UploadFile = File(...),
        mode: Literal["fast", "rich", "ocr"] = Form("fast"),
        pages: str | None = Form(None),
    ) -> dict[str, Any]:
        try:
            first, last = parse_pages_spec(pages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if mode == "fast":
            pdftotext_bin = state.capabilities.require("pdftotext")
            pdfinfo_bin = state.capabilities.require("pdfinfo")
            async with _temp_upload(file, ".pdf") as source:
                metadata = await _pdf_metadata(pdfinfo_bin, source, request=request)
                text_path = source.with_name("text.txt")
                await run_process(
                    [pdftotext_bin, *_page_flags(first, last), str(source), str(text_path)],
                    request=request,
                )
                text = text_path.read_text(encoding="utf-8", errors="replace").strip()
            return {"mode": "fast", "metadata": metadata, "text": text}

        if mode == "ocr":
            pdftoppm_bin = state.capabilities.require("pdftoppm")
            tesseract_bin = state.capabilities.require("tesseract")
            info = state.capabilities.snapshot()["binaries"]["pdfinfo"]
            ocr_lang = await _ocr_lang(state)
            async with _temp_upload(file, ".pdf") as source:
                metadata = (
                    await _pdf_metadata(info["path"], source, request=request)
                    if info["available"]
                    else {}
                )
                prefix = source.with_name("page")
                await run_process(
                    [pdftoppm_bin, "-png", "-r", "300", *_page_flags(first, last), str(source), str(prefix)],
                    request=request,
                )
                images = sorted(source.parent.glob("page-*.png"))
                texts: list[str] = []
                for image in images:
                    stdout, _ = await run_process(
                        [tesseract_bin, str(image), "stdout", "-l", ocr_lang],
                        request=request,
                    )
                    texts.append(stdout.decode("utf-8", errors="replace").strip())
            return {
                "mode": "ocr",
                "metadata": metadata,
                "page_count": len(images),
                "text": "\n\n".join(texts),
            }

        docling_bin = state.capabilities.require("docling")
        info = state.capabilities.snapshot()["binaries"]["pdfinfo"]
        async with _temp_upload(file, ".pdf") as source:
            metadata = (
                await _pdf_metadata(info["path"], source, request=request)
                if info["available"]
                else {}
            )
            out_dir = source.parent / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                docling_bin,
                "--from",
                "pdf",
                "--to",
                "md",
                "--to",
                "json",
                "--image-export-mode",
                "referenced",
                "--output",
                str(out_dir),
            ]
            if pages:
                cmd.extend(["--page-range", pages])
            cmd.append(str(source))
            async with state.docling_lock:
                await run_process(cmd, timeout=_DOCLING_TIMEOUT, request=request)
            markdown, summary, artifacts = find_docling_outputs(out_dir, source.stem)
            job = state.jobs.create("pdf")
            job_id = job["job_id"]
            try:
                state.jobs.make_archive(state.jobs.archive_path(job_id), _collect_files(out_dir))
                state.jobs.update(
                    job_id,
                    status="completed",
                    progress="completed",
                    finished_at=time.time(),
                    result={
                        "markdown": markdown,
                        "json_summary": summary,
                        "image_count": len(artifacts),
                        "error": None,
                        "archive_url": f"/jobs/{job_id}/archive",
                    },
                )
            except Exception as exc:
                state.jobs.update(
                    job_id,
                    status="failed",
                    progress="failed",
                    finished_at=time.time(),
                    result={"error": _safe_detail(str(exc).encode())},
                )
                raise
        return {
            "mode": "rich",
            "metadata": metadata,
            "markdown": markdown,
            "tables": summary.get("tables", 0),
            "json_summary": summary,
            "image_count": len(artifacts),
            "job_id": job_id,
            "archive_url": f"/jobs/{job_id}/archive",
        }

    @app.post("/pdf/audit")
    async def pdf_audit(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        pdfinfo_bin = state.capabilities.require("pdfinfo")
        pdffonts_bin = state.capabilities.require("pdffonts")
        pdftotext_bin = state.capabilities.require("pdftotext")
        async with _temp_upload(file, ".pdf") as source:
            info_out, _ = await run_process([pdfinfo_bin, str(source)], request=request)
            metadata = parse_pdfinfo(info_out.decode("utf-8", errors="replace"))
            try:
                page_count = int(metadata["Pages"])
            except (KeyError, ValueError):
                page_count = 0
            fonts_out, _ = await run_process([pdffonts_bin, str(source)], request=request)
            fonts = parse_pdffonts(fonts_out.decode("utf-8", errors="replace"))
            text_path = source.with_name("text.txt")
            await run_process([pdftotext_bin, str(source), str(text_path)], request=request)
            text = text_path.read_text(encoding="utf-8", errors="replace")
        heuristic = classify_text(text, page_count)
        return {
            "page_count": page_count,
            "metadata": metadata,
            "font_count": len(fonts),
            "fonts": fonts,
            **heuristic,
        }

    @app.post("/video/digest", status_code=202)
    async def video_digest(
        file: UploadFile = File(...),
        sampling_mode: Literal["scene", "fixed"] = Form("scene"),
        ocr_keyframes: bool = Form(True),
        asr_model: Literal[_ASR_MODELS] | None = Form(None),
        asr_engine: Literal["auto", "hex", "docling_whisper"] = Form("auto"),
    ) -> JSONResponse:
        snapshot = state.capabilities.snapshot()
        hex_ready = bool(snapshot["capabilities"].get("video_hex_asr"))
        if asr_engine == "auto":
            chosen_engine = "hex" if hex_ready else "docling_whisper"
        else:
            chosen_engine = asr_engine
        if chosen_engine == "hex":
            state.capabilities.require("hex")
            state.capabilities.require("ffmpeg")
        else:
            state.capabilities.require("docling")
        tesseract_bin = state.capabilities.require("tesseract") if ocr_keyframes else None
        ocr_lang = await _ocr_lang(state) if ocr_keyframes else _OCR_LANG
        schema = await _schema(state)
        chosen_asr = asr_model or schema["video"].get("default_asr_model") or "whisper_turbo"
        job = state.jobs.create("video")
        job_id = job["job_id"]
        try:
            source = await _stream_upload_to_file(
                file,
                state.jobs.workdir(job_id),
                ".mp4",
                max_mb=_max_upload_mb("K_AIS_MAX_VIDEO_MB", _DEFAULT_MAX_VIDEO_MB),
            )
        except BaseException:
            state.jobs.delete(job_id)
            raise
        if chosen_engine == "hex":
            worker = _run_hex_video_job(
                state,
                job_id,
                source,
                hex_bin=state.capabilities.path("hex"),
                ffmpeg_bin=state.capabilities.require("ffmpeg"),
                tesseract_bin=tesseract_bin,
                sampling_mode=sampling_mode,
                ocr_keyframes=ocr_keyframes,
                ocr_lang=ocr_lang,
            )
        else:
            worker = _run_video_job(
                state,
                job_id,
                source,
                docling_bin=state.capabilities.require("docling"),
                tesseract_bin=tesseract_bin,
                sampling_mode=sampling_mode,
                ocr_keyframes=ocr_keyframes,
                asr_model=chosen_asr,
                ocr_lang=ocr_lang,
            )
        _schedule(state, worker, job_id=job_id)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "poll_url": f"/jobs/{job_id}",
                "asr_engine": chosen_engine,
            },
        )

    @app.post("/jobs/{job_id}/cancel")
    @app.delete("/jobs/{job_id}")
    async def job_cancel(job_id: str) -> dict[str, Any]:
        """Cancel a running or queued job and terminate its backend process group."""
        if state.jobs.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        task = state.job_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=6.0)
                except asyncio.TimeoutError:
                    pass
        _cleanup_job_work(state, job_id)
        state.jobs.update(
            job_id,
            status="cancelled",
            progress="cancelled",
            finished_at=time.time(),
            result={"error": None},
        )
        return {"job_id": job_id, "status": "cancelled"}

    @app.get("/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        record = state.jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found")
        elapsed = record.get("elapsed_s")
        if elapsed is None:
            ref = record.get("started_at") or record["created_at"]
            elapsed = round(max(0.0, time.time() - float(ref)), 3)
        result = record.get("result", {})
        response: dict[str, Any] = {
            "job_id": job_id,
            "kind": record.get("kind"),
            "status": record["status"],
            "progress": record.get("progress"),
            "elapsed_s": elapsed,
            "result": {
                "asr_engine": result.get("asr_engine"),
                "markdown": result.get("markdown"),
                "transcript": result.get("transcript"),
                "keyframe_count": result.get("keyframe_count"),
                "ocr_text": result.get("ocr_text"),
                "error": result.get("error"),
                "archive_url": result.get("archive_url"),
            },
        }
        if "keyframes" in result:
            response["result"]["keyframes"] = result["keyframes"]
        return response

    @app.get("/jobs/{job_id}/archive")
    async def job_archive(job_id: str) -> FileResponse:
        if state.jobs.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        archive = state.jobs.archive_path(job_id)
        if not archive.is_file():
            raise HTTPException(status_code=404, detail="Archive not available")
        return FileResponse(archive, media_type="application/zip", filename=f"{job_id}.zip")

    @app.get("/jobs/{job_id}/keyframes/{filename:path}")
    async def job_keyframe(job_id: str, filename: str) -> FileResponse:
        _validate_keyframe_filename(filename)
        if state.jobs.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        frames_dir = (state.jobs.workdir(job_id) / "keyframes").resolve()
        path = (frames_dir / filename).resolve()
        try:
            path.relative_to(frames_dir)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid keyframe filename") from None
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Keyframe not found")
        return FileResponse(path, media_type="image/png", filename=filename)

    return app


app = create_app()
