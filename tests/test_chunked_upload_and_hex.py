"""Tests for chunked disk-streaming uploads and the fast hex video digest engine."""

from __future__ import annotations

import asyncio
import io
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from k_ais import capabilities, discovery, server
from test_pdf_video import PDF_BINS, _wait_for_job

MIB = 1024 * 1024


class ChunkedUpload:
    """Minimal UploadFile stand-in that records read() sizes and can inject failures."""

    def __init__(self, payload: bytes, *, fail_after: int | None = None) -> None:
        self._stream = io.BytesIO(payload)
        self.filename = "clip.mp4"
        self.read_sizes: list[int] = []
        self._fail_after = fail_after
        self._calls = 0

    async def read(self, size: int = -1) -> bytes:
        self._calls += 1
        if self._fail_after is not None and self._calls > self._fail_after:
            raise asyncio.CancelledError()
        chunk = self._stream.read(size)
        self.read_sizes.append(len(chunk))
        return chunk


def _install_bins(
    monkeypatch: pytest.MonkeyPatch,
    available: set[str] | None = None,
) -> set[str]:
    active = set(PDF_BINS) if available is None else available
    monkeypatch.setattr(
        capabilities.shutil,
        "which",
        lambda name, path=None: PDF_BINS.get(name) if name in active else None,
    )
    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(stdout="tool 1.2.3", stderr="", returncode=0),
    )
    return active


async def _noop_runner(cmd, *, input_bytes=None, timeout=300.0, request=None):
    return b"", b""


# ── Chunked streaming helper ──────────────────────────────────────────────────


def test_stream_upload_uses_one_mib_chunks_and_writes_to_disk(tmp_path: Path):
    payload = b"x" * (2 * MIB + 1234)
    upload = ChunkedUpload(payload)
    path = asyncio.run(server._stream_upload_to_file(upload, tmp_path / "job", max_mb=10))

    assert path.read_bytes() == payload
    assert upload.read_sizes == [MIB, MIB, 1234, 0]
    assert all(size <= server._UPLOAD_CHUNK for size in upload.read_sizes)


def test_stream_upload_deletes_partial_file_on_oversize_and_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("K_AIS_MAX_UPLOAD_MB", "1")
    directory = tmp_path / "job"
    oversize = ChunkedUpload(b"a" * (MIB + 10))
    with pytest.raises(server.HTTPException) as exc:
        asyncio.run(server._stream_upload_to_file(oversize, directory))
    assert exc.value.status_code == 413
    assert list(directory.iterdir()) == []

    cancelled = ChunkedUpload(b"b" * (3 * MIB), fail_after=1)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_cancel_aware_upload(cancelled, directory, max_mb=10))
    assert list(directory.iterdir()) == []


async def _cancel_aware_upload(upload: ChunkedUpload, directory: Path, *, max_mb: int) -> Path:
    task = asyncio.create_task(server._stream_upload_to_file(upload, directory, max_mb=max_mb))
    # Let the first chunk (1 MiB) hit the disk before cancelling the read loop.
    while not upload.read_sizes and not task.done():
        await asyncio.sleep(0)
    task.cancel()
    return await task


def test_max_upload_mb_env_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("K_AIS_MAX_UPLOAD_MB", raising=False)
    assert server._max_upload_mb() == 100
    monkeypatch.setenv("K_AIS_MAX_UPLOAD_MB", "7")
    assert server._max_upload_mb() == 7
    monkeypatch.setenv("K_AIS_MAX_VIDEO_MB", "250")
    assert server._max_upload_mb("K_AIS_MAX_VIDEO_MB", 500) == 250
    for invalid in ("", "nope", "0", "-3"):
        monkeypatch.setenv("K_AIS_MAX_UPLOAD_MB", invalid)
        assert server._max_upload_mb() == 100


@pytest.mark.parametrize(
    ("endpoint", "kwargs"),
    [
        ("/stt", {"files": {"file": ("a.wav", b"RIFF", "audio/wav")}}),
        ("/ocr", {"files": {"file": ("a.png", b"PNG", "image/png")}}),
        ("/nobg", {"files": {"file": ("a.png", b"PNG", "image/png")}}),
        ("/image/edit", {"files": {"file": ("a.png", b"PNG", "image/png")}, "data": {"prompt": "cat"}}),
        ("/pdf/extract", {"files": {"file": ("a.pdf", b"%PDF", "application/pdf")}}),
        ("/pdf/audit", {"files": {"file": ("a.pdf", b"%PDF", "application/pdf")}}),
    ],
)
def test_endpoints_reject_oversize_upload_with_413(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    kwargs: dict,
):
    _install_bins(
        monkeypatch,
        {"hex", "tesseract", "nobg", "confyui", "pdfinfo", "pdftotext", "pdffonts"},
    )
    monkeypatch.setattr(server, "run_process", _noop_runner)
    monkeypatch.setenv("K_AIS_MAX_UPLOAD_MB", "1")
    with TestClient(server.create_app()) as client:
        payload = b"Z" * (MIB + 2048)
        files = {key: (name, payload, mime) for key, (name, _, mime) in kwargs["files"].items()}
        response = client.post(endpoint, files=files, data=kwargs.get("data"))
        assert response.status_code == 413
        assert "max 1 MB" in response.json()["detail"]


def test_video_digest_413_uses_video_limit_and_cleans_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _install_bins(monkeypatch)
    monkeypatch.setattr(server, "run_process", _noop_runner)
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("K_AIS_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("K_AIS_MAX_VIDEO_MB", "2")
    payload = b"V" * (MIB + 4096)
    with TestClient(server.create_app()) as client:
        # Within the video-specific limit even though the generic upload limit is smaller.
        ok = client.post(
            "/video/digest",
            files={"file": ("clip.mp4", payload, "video/mp4")},
            data={"asr_engine": "hex", "ocr_keyframes": "false"},
        )
        assert ok.status_code == 202

        monkeypatch.setenv("K_AIS_MAX_VIDEO_MB", "1")
        too_big = client.post(
            "/video/digest",
            files={"file": ("big.mp4", payload, "video/mp4")},
            data={"asr_engine": "hex", "ocr_keyframes": "false"},
        )
        assert too_big.status_code == 413
        assert "max 1 MB" in too_big.json()["detail"]
        # No orphaned job directory was left behind for the rejected upload.
        entries = sorted(p.name for p in (tmp_path / "jobs").iterdir())
        assert len(entries) == 1  # only the accepted job remains
        assert client.get(f"/jobs/{ok.json()['job_id']}").status_code == 200


# ── Discovery schema ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        ({"hex", "ffmpeg", "docling"}, ["auto", "hex", "docling_whisper"]),
        ({"hex", "docling"}, ["auto", "docling_whisper"]),
        ({"ffmpeg", "docling"}, ["auto", "docling_whisper"]),
        ({"hex", "ffmpeg"}, ["auto", "hex"]),
        (set(), ["auto"]),
    ],
)
def test_video_schema_exposes_asr_engines_and_guidance(
    monkeypatch: pytest.MonkeyPatch, available: set[str], expected: list[str]
):
    _install_bins(monkeypatch, available)
    video = discovery.scan_options()["video"]
    assert video["asr_engines"] == expected
    assert video["default_asr_engine"] == "auto"
    assert set(video["asr_engine_metadata"]) == {"auto", "hex", "docling_whisper"}
    for entry in video["asr_engine_metadata"].values():
        assert {"description", "when_to_use", "limitations", "speed_hint"} <= set(entry)
    assert "~5-15s" in video["asr_engine_metadata"]["hex"]["speed_hint"]
    assert "Docling" in video["asr_engine_metadata"]["docling_whisper"]["label"]
    assert "hex" in " ".join(video["guidance"]["tips"])


# ── Hex video digest pipeline ─────────────────────────────────────────────────


class HexRunner:
    """Simulates ffmpeg WAV/keyframe extraction, hex ASR and tesseract OCR."""

    def __init__(self, *, scene_frames: int = 2, fixed_frames: int = 3) -> None:
        self.scene_frames = scene_frames
        self.fixed_frames = fixed_frames
        self.calls: list[list[str]] = []

    async def run_process(self, cmd, *, input_bytes=None, timeout=300.0, request=None):
        cmd = list(cmd)
        self.calls.append(cmd)
        tool = Path(cmd[0]).name
        if tool == "ffmpeg" and "pcm_s16le" in cmd:
            Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 64)
            return b"", b""
        if tool == "hex" and "transcribe" in cmd:
            return "Bonjour, ceci est une transcription Hex.\n".encode(), b""
        if tool == "ffmpeg" and "keyframe_" in cmd[-1]:
            pattern = Path(cmd[-1])
            frames_dir = pattern.parent
            for stale in frames_dir.glob("keyframe_*.png"):
                stale.unlink()
            count = self.scene_frames if any("select=" in arg for arg in cmd) else self.fixed_frames
            for index in range(1, count + 1):
                (frames_dir / pattern.name.replace("%04d", f"{index:04d}")).write_bytes(b"\x89PNGkf")
            return b"", b""
        if tool == "tesseract":
            return f"OCR from {Path(cmd[1]).name}\n".encode(), b""
        return b"", b""


@pytest.fixture
def hex_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_bins(monkeypatch)
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    runner = HexRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)
    return TestClient(server.create_app()), runner


def test_video_digest_hex_full_pipeline_and_archive(hex_client):
    client, runner = hex_client
    response = client.post(
        "/video/digest",
        files={"file": ("lecture.mp4", b"\x00\x00\x00ftyp", "video/mp4")},
        data={"asr_engine": "hex", "sampling_mode": "scene", "ocr_keyframes": "true"},
    )
    assert response.status_code == 202
    assert response.json()["asr_engine"] == "hex"
    job_id = response.json()["job_id"]
    done = _wait_for_job(client, job_id)
    assert done["status"] == "completed", done["result"]
    assert done["result"]["asr_engine"] == "hex"
    assert done["result"]["transcript"] == "Bonjour, ceci est une transcription Hex."
    assert done["result"]["keyframe_count"] == 2
    assert "## Keyframe OCR" in done["result"]["markdown"]
    assert "![keyframe_0001.png](keyframes/keyframe_0001.png)" in done["result"]["markdown"]
    assert "OCR from keyframe_0001.png" in done["result"]["markdown"]

    ffmpeg_calls = [c for c in runner.calls if c[0] == "/fake/bin/ffmpeg"]
    assert any("-ar" in c and "16000" in c and "-ac" in c and "1" in c for c in ffmpeg_calls)
    assert any(r"select=gt(scene\,0.3)" in " ".join(c) for c in ffmpeg_calls)
    assert any("-frames:v" in c and "24" in c for c in ffmpeg_calls)
    assert any(c[:2] == ["/fake/bin/hex", "transcribe"] for c in runner.calls)
    assert sum(1 for c in runner.calls if c[0] == "/fake/bin/tesseract") == 2
    assert not any(c[0] == "/fake/bin/docling" for c in runner.calls)

    archive = client.get(f"/jobs/{job_id}/archive")
    assert archive.status_code == 200
    assert archive.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        names = set(zf.namelist())
        assert {"digest.md", "transcript.txt", "keyframe-ocr.txt"} <= names
        assert "keyframes/keyframe_0001.png" in names
        assert "keyframes/keyframe_0002.png" in names
        assert "audio.wav" not in names
        assert "Bonjour" in zf.read("digest.md").decode()


def test_video_digest_hex_fixed_without_ocr_and_scene_fallback(hex_client):
    client, runner = hex_client
    response = client.post(
        "/video/digest",
        files={"file": ("clip.mp4", b"video", "video/mp4")},
        data={"asr_engine": "hex", "sampling_mode": "fixed", "ocr_keyframes": "false"},
    )
    assert response.status_code == 202
    done = _wait_for_job(client, response.json()["job_id"])
    assert done["status"] == "completed"
    assert done["result"]["keyframe_count"] == 3
    assert done["result"]["ocr_text"] is None
    assert not any(c[0] == "/fake/bin/tesseract" for c in runner.calls)
    assert any("fps=1/10" in " ".join(c) for c in runner.calls)

    # Static video: scene detection yields 0 frames -> fixed-interval fallback.
    runner.calls.clear()
    runner.scene_frames = 0
    response = client.post(
        "/video/digest",
        files={"file": ("static.mp4", b"video", "video/mp4")},
        data={"asr_engine": "hex", "sampling_mode": "scene", "ocr_keyframes": "false"},
    )
    done = _wait_for_job(client, response.json()["job_id"])
    assert done["status"] == "completed"
    assert done["result"]["keyframe_count"] == 3
    assert any("select=" in " ".join(c) for c in runner.calls)
    assert any("fps=1/10" in " ".join(c) for c in runner.calls)


def test_video_digest_auto_and_explicit_engine_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    runner = HexRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)

    # Default 'auto' with hex + ffmpeg picks hex.
    _install_bins(monkeypatch)
    with TestClient(server.create_app()) as client:
        auto = client.post(
            "/video/digest",
            files={"file": ("a.mp4", b"video", "video/mp4")},
            data={"ocr_keyframes": "false"},
        )
        assert auto.status_code == 202
        assert auto.json()["asr_engine"] == "hex"
        assert _wait_for_job(client, auto.json()["job_id"])["result"]["asr_engine"] == "hex"

        # Explicit docling_whisper keeps the full pipeline even when hex is installed.
        explicit = client.post(
            "/video/digest",
            files={"file": ("b.mp4", b"video", "video/mp4")},
            data={"asr_engine": "docling_whisper", "ocr_keyframes": "false"},
        )
        assert explicit.status_code == 202
        assert explicit.json()["asr_engine"] == "docling_whisper"
        assert any(c[0] == "/fake/bin/docling" for c in runner.calls)

        assert client.post(
            "/video/digest",
            files={"file": ("c.mp4", b"video", "video/mp4")},
            data={"asr_engine": "turbo"},
        ).status_code == 422

    # Without hex, auto falls back to docling_whisper.
    _install_bins(monkeypatch, {"docling", "ffmpeg", "tesseract"})
    with TestClient(server.create_app()) as client:
        fallback = client.post(
            "/video/digest",
            files={"file": ("d.mp4", b"video", "video/mp4")},
            data={"ocr_keyframes": "false"},
        )
        assert fallback.status_code == 202
        assert fallback.json()["asr_engine"] == "docling_whisper"

    # Without ffmpeg, auto also falls back to docling_whisper.
    _install_bins(monkeypatch, {"hex", "docling", "tesseract"})
    with TestClient(server.create_app()) as client:
        assert client.post(
            "/video/digest",
            files={"file": ("e.mp4", b"video", "video/mp4")},
            data={"ocr_keyframes": "false"},
        ).json()["asr_engine"] == "docling_whisper"

    # Explicit missing engine returns 503 with no job directory created.
    _install_bins(monkeypatch, {"docling", "ffmpeg"})
    with TestClient(server.create_app()) as client:
        assert client.post(
            "/video/digest",
            files={"file": ("f.mp4", b"video", "video/mp4")},
            data={"asr_engine": "hex", "ocr_keyframes": "false"},
        ).status_code == 503


def test_video_digest_job_survives_post_disconnect(
    hex_client, monkeypatch: pytest.MonkeyPatch
):
    """202 jobs outlive the POST request; they must not watch its disconnect."""
    client, runner = hex_client
    seen: list[object] = []

    async def spy(cmd, *, input_bytes=None, timeout=300.0, request=None):
        seen.append(request)
        return await runner.run_process(
            cmd, input_bytes=input_bytes, timeout=timeout, request=request
        )

    monkeypatch.setattr(server, "run_process", spy)
    response = client.post(
        "/video/digest",
        files={"file": ("clip.mp4", b"video", "video/mp4")},
        data={"asr_engine": "hex", "ocr_keyframes": "false"},
    )
    done = _wait_for_job(client, response.json()["job_id"])
    assert done["status"] == "completed"
    assert seen and all(req is None for req in seen)


def test_hex_video_job_cancellation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_bins(monkeypatch)
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    started = asyncio.Event()

    async def blocking(cmd, *, input_bytes=None, timeout=300.0, request=None):
        if Path(cmd[0]).name == "ffmpeg":
            started.set()
            await asyncio.sleep(60.0)
        return b"", b""

    monkeypatch.setattr(server, "run_process", blocking)
    with TestClient(server.create_app()) as client:
        response = client.post(
            "/video/digest",
            files={"file": ("clip.mp4", b"video", "video/mp4")},
            data={"asr_engine": "hex", "ocr_keyframes": "false"},
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not started.is_set():
            time.sleep(0.01)
        assert started.is_set()
        assert client.post(f"/jobs/{job_id}/cancel").status_code == 200
        status = client.get(f"/jobs/{job_id}").json()
        assert status["status"] == "cancelled"
        assert [p.name for p in client.app.state.jobs.workdir(job_id).iterdir()] == ["job.json"]
