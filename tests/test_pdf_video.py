"""Tests for PDF extraction/audit, async video digest and the job store."""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from k_ais import capabilities, server
from k_ais.jobs import JobStore

PDF_BINS = {
    "pdftotext": "/fake/bin/pdftotext",
    "pdfinfo": "/fake/bin/pdfinfo",
    "pdffonts": "/fake/bin/pdffonts",
    "pdftoppm": "/fake/bin/pdftoppm",
    "tesseract": "/fake/bin/tesseract",
    "docling": "/fake/bin/docling",
    "whisper": "/fake/bin/whisper",
    "whisper-cli": "/fake/bin/whisper-cli",
    "ffmpeg": "/fake/bin/ffmpeg",
    "hex": "/fake/bin/hex",
    "edge-tts": "/fake/bin/edge-tts",
    "piper": "/fake/bin/piper",
    "nobg": "/fake/bin/nobg",
    "uncanny": "/fake/bin/uncanny",
    "lynote-ai": "/fake/bin/lynote-ai",
    "houtini-ai": "/fake/bin/houtini-ai",
    "confyui": "/fake/bin/confyui",
}

FONTS_TABLE = (
    "name                                 type              encoding         emb sub uni object ID\n"
    "------------------------------------ ----------------- ---------------- --- --- --- ---------\n"
    "BAAAAA+DejaVuSans                    TrueType          WinAnsi          yes yes yes    123  0\n"
    "Helvetica                            Type 1            Standard         no  no  no     124  0\n"
)


class FakeRunner:
    """Simulates poppler, tesseract and docling CLI outputs."""

    def __init__(
        self,
        *,
        text: str = "Native text on this page with enough characters to be selectable.\n",
        frames: int = 2,
    ) -> None:
        self.text = text
        self.frames = frames
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self.docling_active = 0
        self.max_docling_active = 0

    async def run_process(self, cmd, *, input_bytes=None, timeout=300.0, request=None):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        cmd = list(cmd)
        self.calls.append(cmd)
        if Path(cmd[0]).name == "docling":
            self.docling_active += 1
            self.max_docling_active = max(self.max_docling_active, self.docling_active)
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # make overlapping tasks observable

        tool = Path(cmd[0]).name
        stdout = b""
        if tool == "pdfinfo":
            stdout = f"Pages:           {self.frames}\nTitle:           Sample document\n".encode()
        elif tool == "pdffonts":
            stdout = FONTS_TABLE.encode()
        elif tool == "pdftotext":
            Path(cmd[-1]).write_text(self.text, encoding="utf-8")
        elif tool == "pdftoppm":
            prefix = Path(cmd[-1])
            for n in range(1, self.frames + 1):
                prefix.with_name(f"{prefix.name}-{n}.png").write_bytes(b"\x89PNGscan")
        elif tool == "tesseract":
            stdout = f"OCR from {Path(cmd[1]).name}\n".encode()
        elif tool == "docling":
            out_dir = Path(cmd[cmd.index("--output") + 1])
            (out_dir / "input.md").write_text("# Extracted\n\nSome content\n", encoding="utf-8")
            (out_dir / "input.json").write_text(
                json.dumps(
                    {
                        "schema_name": "DoclingDocument",
                        "version": "1.0.0",
                        "num_pages": self.frames,
                        "texts": [{"label": "text"}, {"label": "table"}, {"label": "title"}],
                        "tables": [{}],
                        "pictures": [{}],
                    }
                ),
                encoding="utf-8",
            )
            if "vtt" in cmd:
                (out_dir / "input.vtt").write_text(
                    "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nSpoken line\n",
                    encoding="utf-8",
                )
            artifacts = out_dir / "input_artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)
            for n in range(1, self.frames + 1):
                (artifacts / f"image_{n:04d}.png").write_bytes(b"\x89PNGframe")

        if Path(cmd[0]).name == "docling":
            self.docling_active -= 1
        self.active -= 1
        return stdout, b""


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[TestClient, FakeRunner]:
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(capabilities.shutil, "which", lambda name, path=None: PDF_BINS.get(name))
    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(stdout="2.126.0", stderr="", returncode=0),
    )
    runner = FakeRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)
    return TestClient(server.create_app()), runner


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.01)
    raise AssertionError("job did not finish in time")


# ── Capabilities ──────────────────────────────────────────────────────────────


def test_capabilities_report_system_binaries_and_features(env):
    client, _ = env
    caps = client.get("/capabilities").json()
    assert caps["binaries"]["pdftotext"]["available"] is True
    assert caps["binaries"]["pdftotext"]["version"] == "2.126.0"
    assert caps["binaries"]["whisper"]["available"] is True
    assert caps["capabilities"]["pdf_fast"] is True
    assert caps["capabilities"]["pdf_ocr"] is True
    assert caps["capabilities"]["pdf_rich"] is True
    assert caps["capabilities"]["pdf_audit"] is True
    assert caps["capabilities"]["video_digest"] is True
    assert caps["capabilities"]["video_keyframe_ocr"] is True
    # Existing category map is unchanged.
    assert set(caps["auto"]) == {"stt", "tts", "ocr", "nobg", "detect", "image"}


def test_capabilities_reflect_missing_binaries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capabilities.shutil, "which", lambda name, path=None: None)
    caps = capabilities.scan_capabilities({"PATH": ""})
    assert all(not info["available"] for info in caps["binaries"].values())
    assert not any(caps["capabilities"].values())


# ── PDF endpoints ─────────────────────────────────────────────────────────────


def test_pdf_extract_fast(env):
    client, runner = env
    response = client.post(
        "/pdf/extract",
        files={"file": ("report.pdf", b"%PDF", "application/pdf")},
        data={"mode": "fast", "pages": "1-2"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "fast"
    assert body["metadata"]["Pages"] == 2
    assert body["text"] == runner.text.strip()
    assert runner.calls[0][0] == "/fake/bin/pdfinfo"
    assert runner.calls[1][0] == "/fake/bin/pdftotext"
    assert "-f" in runner.calls[1] and "1" in runner.calls[1]
    assert "-l" in runner.calls[1] and "2" in runner.calls[1]


def test_pdf_extract_ocr(env):
    client, runner = env
    response = client.post(
        "/pdf/extract",
        files={"file": ("scan.pdf", b"%PDF", "application/pdf")},
        data={"mode": "ocr", "pages": "2"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "ocr"
    assert body["page_count"] == 2
    assert "OCR from page-1.png" in body["text"]
    assert "OCR from page-2.png" in body["text"]
    assert runner.calls[0][0] == "/fake/bin/pdfinfo"
    assert runner.calls[1][:5] == ["/fake/bin/pdftoppm", "-png", "-r", "300", "-f"]
    assert any(call[0] == "/fake/bin/tesseract" for call in runner.calls)


def test_pdf_extract_rich_and_archive(env):
    client, runner = env
    response = client.post(
        "/pdf/extract",
        files={"file": ("report.pdf", b"%PDF", "application/pdf")},
        data={"mode": "rich", "pages": "1-3"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "rich"
    assert "# Extracted" in body["markdown"]
    assert body["tables"] == 1
    assert body["json_summary"]["labels"]["table"] == 1
    assert body["image_count"] == 2
    assert body["job_id"] and body["archive_url"] == f"/jobs/{body['job_id']}/archive"

    cmd = runner.calls[-1]
    assert cmd[:9] == [
        "/fake/bin/docling", "--from", "pdf", "--to", "md", "--to", "json",
        "--image-export-mode", "referenced",
    ]
    assert cmd[9] == "--output"
    assert "--page-range" in cmd and "1-3" in cmd

    archive = client.get(body["archive_url"])
    assert archive.status_code == 200
    assert archive.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        assert "input.md" in zf.namelist()
        assert "input.json" in zf.namelist()
        assert "input_artifacts/image_0001.png" in zf.namelist()


def test_pdf_audit_native_and_scanned(env):
    client, runner = env
    response = client.post("/pdf/audit", files={"file": ("report.pdf", b"%PDF", "application/pdf")})
    assert response.status_code == 200
    body = response.json()
    assert body["page_count"] == 2
    assert body["metadata"]["Title"] == "Sample document"
    assert body["font_count"] == 2
    assert body["fonts"][0]["name"] == "BAAAAA+DejaVuSans"
    assert body["fonts"][0]["embedded"] == "yes"
    assert body["fonts"][1]["type"] == "Type 1"
    assert body["fonts"][1]["encoding"] == "Standard"
    assert body["classification"] == "native_text"
    assert body["is_scanned"] is False
    assert [c[0] for c in runner.calls[:3]] == [
        "/fake/bin/pdfinfo", "/fake/bin/pdffonts", "/fake/bin/pdftotext",
    ]

    runner.text = "\f\f"
    scanned = client.post("/pdf/audit", files={"file": ("scan.pdf", b"%PDF", "application/pdf")})
    assert scanned.json()["classification"] == "scanned"
    assert scanned.json()["is_scanned"] is True


def test_pdf_invalid_pages_and_missing_backend(env, monkeypatch: pytest.MonkeyPatch):
    client, _ = env
    bad = client.post(
        "/pdf/extract",
        files={"file": ("a.pdf", b"%PDF", "application/pdf")},
        data={"mode": "fast", "pages": "3-1"},
    )
    assert bad.status_code == 400

    monkeypatch.setattr(capabilities.shutil, "which", lambda name, path=None: None)
    client.app.state.capabilities.refresh()
    missing = client.post("/pdf/extract", files={"file": ("a.pdf", b"%PDF", "application/pdf")})
    assert missing.status_code == 503
    assert client.post("/pdf/audit", files={"file": ("a.pdf", b"%PDF", "application/pdf")}).status_code == 503


# ── Async video digest & job store ────────────────────────────────────────────


def test_video_digest_lifecycle_and_archive(env):
    client, runner = env
    response = client.post(
        "/video/digest",
        files={"file": ("lecture.mp4", b"\x00\x00\x00ftyp", "video/mp4")},
        data={
            "sampling_mode": "scene",
            "ocr_keyframes": "true",
            "asr_model": "whisper_turbo",
            "asr_engine": "docling_whisper",
        },
    )
    assert response.status_code == 202
    queued = response.json()
    assert queued["status"] == "queued"
    assert queued["poll_url"] == f"/jobs/{queued['job_id']}"
    job_id = queued["job_id"]

    done = _wait_for_job(client, job_id)
    assert done["status"] == "completed"
    assert done["progress"] == "completed"
    assert done["elapsed_s"] >= 0
    assert done["result"]["transcript"] == "Spoken line"
    assert done["result"]["keyframe_count"] == 2
    assert "# Extracted" in done["result"]["markdown"]
    assert "## Keyframe OCR" in done["result"]["markdown"]
    assert done["result"]["error"] is None

    cmd = next(c for c in runner.calls if c[0] == "/fake/bin/docling")
    assert cmd[:4] == ["/fake/bin/docling", "convert", cmd[2], "--to"]
    assert "--video-sampling-mode" in cmd and "scene" in cmd
    assert "--asr-model" in cmd and "whisper_turbo" in cmd
    assert "--image-export-mode" in cmd and "referenced" in cmd
    assert any(c[0] == "/fake/bin/tesseract" for c in runner.calls)

    archive = client.get(f"/jobs/{job_id}/archive")
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        assert "input.md" in zf.namelist()
        assert "input.vtt" in zf.namelist()
        assert "input_artifacts/image_0001.png" in zf.namelist()
        assert "keyframe-ocr.txt" in zf.namelist()


def test_video_digest_fixed_without_ocr(env):
    client, runner = env
    response = client.post(
        "/video/digest",
        files={"file": ("clip.mp4", b"video", "video/mp4")},
        data={"sampling_mode": "fixed", "ocr_keyframes": "false", "asr_engine": "docling_whisper"},
    )
    assert response.status_code == 202
    done = _wait_for_job(client, response.json()["job_id"])
    assert done["status"] == "completed"
    assert done["result"]["keyframe_count"] == 2
    assert not any(c[0] == "/fake/bin/tesseract" for c in runner.calls)
    cmd = next(c for c in runner.calls if c[0] == "/fake/bin/docling")
    assert "fixed" in cmd


def test_video_digest_serializes_docling(env):
    client, runner = env
    ids = []
    for name in ("a.mp4", "b.mp4"):
        response = client.post(
            "/video/digest",
            files={"file": (name, b"video", "video/mp4")},
            data={"ocr_keyframes": "false", "asr_engine": "docling_whisper"},
        )
        assert response.status_code == 202
        ids.append(response.json()["job_id"])
    for job_id in ids:
        assert _wait_for_job(client, job_id)["status"] == "completed"
    assert runner.max_docling_active == 1
    assert isinstance(client.app.state.docling_lock, asyncio.Semaphore)


def test_video_digest_failure_and_missing_job(env, monkeypatch: pytest.MonkeyPatch):
    client, _ = env

    async def failing(cmd, *, input_bytes=None, timeout=300.0, request=None):
        raise RuntimeError("token=secret docling exploded")

    monkeypatch.setattr(server, "run_process", failing)
    response = client.post(
        "/video/digest",
        files={"file": ("clip.mp4", b"video", "video/mp4")},
        data={"ocr_keyframes": "false", "asr_engine": "docling_whisper"},
    )
    done = _wait_for_job(client, response.json()["job_id"])
    assert done["status"] == "failed"
    assert "secret" not in done["result"]["error"]
    assert client.get("/jobs/0000000000000000").status_code == 404
    assert client.get("/jobs/0000000000000000/archive").status_code == 404
    assert client.get("/jobs/../etc/passwd").status_code == 404


def test_job_store_ttl_cleanup(tmp_path: Path):
    store = JobStore(tmp_path / "jobs", ttl=1.0)
    record = store.create("video")
    job_id = record["job_id"]
    assert store.get(job_id) is not None
    state_path = store.workdir(job_id) / "job.json"
    stale = json.loads(state_path.read_text(encoding="utf-8"))
    stale["created_at"] = time.time() - 100
    state_path.write_text(json.dumps(stale), encoding="utf-8")
    assert store.cleanup() == 1
    assert store.get(job_id) is None
    assert not store.workdir(job_id).exists()
