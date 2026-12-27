"""Unit tests with mocked subprocesses for discovery, auto selection and API endpoints."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fastapi.responses import StreamingResponse

from k_ais import capabilities, cli, server
from k_ais.capabilities import (
    BackendExecutionError,
    BackendUnavailableError,
    CapabilityRegistry,
    UnsupportedBackendError,
    scan_capabilities,
)

FAKE_BINS = {
    "hex": "/fake/bin/hex",
    "whisper": "/fake/bin/whisper",
    "edge-tts": "/fake/bin/edge-tts",
    "piper": "/fake/bin/piper",
    "tesseract": "/fake/bin/tesseract",
    "docling": "/fake/bin/docling",
    "nobg": "/fake/bin/nobg",
    "uncanny": "/fake/bin/uncanny",
    "lynote-ai": "/fake/bin/lynote-ai",
    "houtini-ai": "/fake/bin/houtini-ai",
    "confyui": "/fake/bin/confyui",
}
VERSIONS = {
    "hex": "hex 3.9.1",
    "custom-hex": "hex 9.8.7",
    "edge-tts": "edge-tts 7.3.1",
    "tesseract": "tesseract 5.5.0",
    "uncanny": "uncanny 0.1.3",
    "lynote-ai": "lynote-ai 0.2.0",
    "houtini-ai": "houtini-ai 2.0.1",
}


class ProcessRecorder:
    """Async stand-in for server.run_process / server.stream_process."""

    def __init__(self, stdout: bytes = b"", *, image_bytes: bytes = b"\x89PNG\r\n\x1a\nfake") -> None:
        self.stdout = stdout
        self.image_bytes = image_bytes
        self.calls: list[tuple[list[str], bytes | None, object]] = []
        self.active = 0
        self.max_active = 0

    async def run_process(self, cmd, *, input_bytes=None, timeout=300.0, request=None):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0)  # yield so overlapping tasks would be observable
        self.calls.append((list(cmd), input_bytes, timeout))
        for flag in ("--out", "--output"):
            if flag in cmd:
                Path(cmd[cmd.index(flag) + 1]).write_bytes(self.image_bytes)
        self.active -= 1
        return self.stdout, b""

    async def stream_process(self, cmd, media_type, *, input_bytes=None):
        self.calls.append((list(cmd), input_bytes, media_type))
        return StreamingResponse(iter([self.stdout]), media_type=media_type)


def install_fake_discovery(monkeypatch: pytest.MonkeyPatch, available: set[str]) -> list[list[str]]:
    probes: list[list[str]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        return FAKE_BINS.get(name) if name in available else None

    def fake_probe(cmd, **kwargs):
        probes.append(list(cmd))
        tool = Path(cmd[0]).name
        return SimpleNamespace(stdout=VERSIONS.get(tool, ""), stderr="", returncode=0)

    monkeypatch.setattr(capabilities.shutil, "which", fake_which)
    monkeypatch.setattr(capabilities.subprocess, "run", fake_probe)
    return probes


def make_client(
    monkeypatch: pytest.MonkeyPatch,
    available: set[str] | None = None,
    recorder: ProcessRecorder | None = None,
) -> tuple[TestClient, ProcessRecorder]:
    install_fake_discovery(monkeypatch, set(FAKE_BINS) if available is None else available)
    rec = recorder or ProcessRecorder()
    monkeypatch.setattr(server, "run_process", rec.run_process)
    monkeypatch.setattr(server, "stream_process", rec.stream_process)
    return TestClient(server.create_app()), rec


# ── Discovery / capability map ────────────────────────────────────────────────


def test_scan_capabilities_uses_path_and_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    override = tmp_path / "custom-hex"
    override.write_text("#!/bin/sh\necho hex 9.8.7\n")
    override.chmod(0o755)
    env = {
        "PATH": "/usr/bin:/bin",
        "K_AIS_HEX_BIN": str(override),
        "API_TOKEN": "must-never-appear",
    }
    probes = install_fake_discovery(monkeypatch, {"tesseract"})

    caps = scan_capabilities(env)

    assert caps["auto"]["stt"] == "hex"
    assert caps["auto"]["ocr"] == "tesseract"
    assert caps["tools"]["stt"]["hex"] == {"available": True, "path": str(override), "version": "9.8.7"}
    assert caps["tools"]["ocr"]["tesseract"]["path"] == "/fake/bin/tesseract"
    assert caps["tools"]["tts"]["edge-tts"]["available"] is False
    assert "must-never-appear" not in json.dumps(caps)
    assert "API_TOKEN" not in json.dumps(caps)
    assert any(args == [str(override), "--version"] for args in probes)


def test_scan_capabilities_detector_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    lynote = tmp_path / "lynote-ai"
    lynote.write_text("#!/bin/sh\necho lynote-ai 0.2.0\n")
    lynote.chmod(0o755)
    houtini = tmp_path / "houtini-ai"
    houtini.write_text("#!/bin/sh\necho houtini-ai 2.0.1\n")
    houtini.chmod(0o755)
    env = {
        "PATH": "/usr/bin:/bin",
        "K_AIS_LYNOTE_AI_BIN": str(lynote),
        "K_AIS_HOUTINI_AI_BIN": str(houtini),
    }
    install_fake_discovery(monkeypatch, set())
    caps = scan_capabilities(env)
    assert caps["auto"]["detect"] == "lynote-ai"
    assert caps["tools"]["detect"]["lynote-ai"]["version"] == "0.2.0"
    assert caps["tools"]["detect"]["houtini-ai"]["version"] == "2.0.1"
    assert caps["tools"]["detect"]["uncanny"]["available"] is False


def test_scan_capabilities_detects_invalid_override_as_unavailable(tmp_path: Path):
    env = {"PATH": "", "K_AIS_HEX_BIN": str(tmp_path / "missing")}
    caps = scan_capabilities(env)
    assert caps["tools"]["stt"]["hex"]["available"] is False
    assert caps["auto"]["stt"] is None


def test_auto_selection_preferences_and_live_refresh(monkeypatch: pytest.MonkeyPatch):
    available = {
        "whisper", "piper", "docling", "nobg",
        "lynote-ai", "houtini-ai", "confyui",
    }
    install_fake_discovery(monkeypatch, available)
    registry = CapabilityRegistry()

    assert registry.resolve("stt") == "whisper"
    assert registry.resolve("tts") == "piper"
    assert registry.resolve("ocr") == "docling"
    assert registry.resolve("nobg") == "nobg"
    assert registry.resolve("detect") == "lynote-ai"
    assert registry.resolve("image") == "confyui"

    # Live refresh after backends appear on PATH.
    available.update({"hex", "edge-tts", "tesseract", "uncanny"})
    refreshed = registry.refresh()
    assert refreshed["auto"]["stt"] == "hex"
    assert refreshed["auto"]["tts"] == "edge-tts"
    assert refreshed["auto"]["ocr"] == "tesseract"
    assert refreshed["auto"]["detect"] == "uncanny"
    assert registry.resolve("stt", "auto") == "hex"
    assert registry.resolve("stt", "whisper") == "whisper"
    assert registry.resolve("detect", "houtini-ai") == "houtini-ai"

    # Snapshot is a copy; mutating it cannot alter internal state.
    refreshed["auto"]["stt"] = "whisper"
    assert registry.snapshot()["auto"]["stt"] == "hex"


def test_detect_auto_fallback_order(monkeypatch: pytest.MonkeyPatch):
    available = {"lynote-ai", "houtini-ai"}
    install_fake_discovery(monkeypatch, available)
    registry = CapabilityRegistry()
    assert registry.resolve("detect") == "lynote-ai"

    available.remove("lynote-ai")
    assert registry.refresh()["auto"]["detect"] == "houtini-ai"
    assert registry.resolve("detect") == "houtini-ai"

    available.clear()
    assert registry.refresh()["auto"]["detect"] is None
    with pytest.raises(BackendUnavailableError):
        registry.resolve("detect")


def test_resolve_backend_errors(monkeypatch: pytest.MonkeyPatch):
    install_fake_discovery(monkeypatch, {"hex"})
    registry = CapabilityRegistry()
    with pytest.raises(UnsupportedBackendError):
        registry.resolve("tts", "hex")
    with pytest.raises(UnsupportedBackendError):
        registry.resolve("unknown", "auto")
    with pytest.raises(BackendUnavailableError):
        registry.resolve("tts", "auto")
    with pytest.raises(BackendUnavailableError):
        registry.resolve("stt", "whisper")


# ── HTTP endpoints ────────────────────────────────────────────────────────────


def test_health_and_live_capabilities(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "super-secret")
    available = {"hex", "edge-tts", "tesseract", "nobg", "uncanny", "confyui"}
    client, _ = make_client(monkeypatch, available)

    assert client.get("/health").json() == {"status": "ok"}
    caps = client.get("/capabilities").json()
    assert caps["auto"] == {
        "stt": "hex",
        "tts": "edge-tts",
        "ocr": "tesseract",
        "nobg": "nobg",
        "detect": "uncanny",
        "image": "confyui",
    }
    assert caps["tools"]["stt"]["hex"]["version"] == "3.9.1"
    assert "super-secret" not in client.get("/capabilities").text

    # Refresh endpoint re-probes live.
    available.add("piper")
    refreshed = client.post("/capabilities/refresh").json()
    assert refreshed["tools"]["tts"]["piper"]["available"] is True
    assert os.environ["API_TOKEN"] == "super-secret"


def test_tts_auto_and_explicit_selection(monkeypatch: pytest.MonkeyPatch):
    client, rec = make_client(monkeypatch, {"edge-tts", "piper"}, ProcessRecorder(stdout=b"ID3-mp3"))

    response = client.post("/tts", json={"text": "hello"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.content == b"ID3-mp3"
    cmd, _, media_type = rec.calls[-1]
    assert cmd[0] == "/fake/bin/edge-tts"
    assert "--text" in cmd and "hello" in cmd
    assert media_type == "audio/mpeg"

    response = client.post("/tts", json={"text": "hello", "backend": "piper"})
    assert response.headers["content-type"].startswith("audio/wav")
    cmd, input_bytes, _ = rec.calls[-1]
    assert cmd[0] == "/fake/bin/piper"
    assert input_bytes == b"hello"

    # edge-tts removed -> auto falls back to piper.
    client, rec = make_client(monkeypatch, {"piper"}, ProcessRecorder(stdout=b"RIFF-wav"))
    response = client.post("/tts", json={"text": "fallback"})
    assert response.content == b"RIFF-wav"
    assert rec.calls[-1][0][0] == "/fake/bin/piper"

    assert client.post("/tts", json={"text": "x", "backend": "whisper"}).status_code == 422


def test_stt_auto_hex_and_whisper_fallback(monkeypatch: pytest.MonkeyPatch):
    client, rec = make_client(monkeypatch, {"hex", "whisper"}, ProcessRecorder(stdout=b"hello world\n"))
    response = client.post(
        "/stt",
        files={"file": ("audio.wav", b"RIFFfake", "audio/wav")},
        data={"language": "en"},
    )
    assert response.json() == {"backend": "hex", "text": "hello world"}
    cmd, _, _ = rec.calls[-1]
    assert cmd[:3] == ["/fake/bin/hex", "transcribe", cmd[2]]
    assert cmd[2].endswith("input.wav")
    assert "--language" in cmd and "en" in cmd

    client, rec = make_client(monkeypatch, {"whisper"}, ProcessRecorder(stdout=b"ignored"))
    response = client.post("/stt", files={"file": ("clip.mp3", b"ID3", "audio/mpeg")})
    assert response.status_code == 200
    cmd = rec.calls[-1][0]
    assert cmd[0] == "/fake/bin/whisper"
    assert "--output_format" in cmd and "txt" in cmd


def test_ocr_auto_tesseract_and_docling_fallback(monkeypatch: pytest.MonkeyPatch):
    client, rec = make_client(monkeypatch, {"tesseract", "docling"}, ProcessRecorder(stdout=b"OCR text\n"))
    response = client.post(
        "/ocr",
        files={"file": ("scan.png", b"\x89PNG", "image/png")},
        data={"lang": "eng"},
    )
    assert response.json() == {"backend": "tesseract", "text": "OCR text"}
    cmd = rec.calls[-1][0]
    assert cmd[0] == "/fake/bin/tesseract"
    assert "-l" in cmd and "eng" in cmd

    client, rec = make_client(monkeypatch, {"docling"}, ProcessRecorder())
    # Fake docling writes the converted text file.
    async def docling_process(cmd, *, input_bytes=None, timeout=300.0, request=None):
        out_dir = Path(cmd[cmd.index("--output") + 1])
        (out_dir / f"{Path(cmd[2]).stem}.txt").write_text("Docling text", encoding="utf-8")
        rec.calls.append((list(cmd), input_bytes, timeout))
        return b"", b""

    monkeypatch.setattr(server, "run_process", docling_process)
    response = client.post("/ocr", files={"file": ("scan.pdf", b"%PDF", "application/pdf")})
    assert response.json() == {"backend": "docling", "text": "Docling text"}
    assert rec.calls[-1][0][:3] == ["/fake/bin/docling", "convert", rec.calls[-1][0][2]]


def test_nobg_runs_in_temp_dir_and_returns_png(monkeypatch: pytest.MonkeyPatch):
    png = b"\x89PNG\r\n\x1a\ntransparent"
    client, rec = make_client(monkeypatch, {"nobg"}, ProcessRecorder(image_bytes=png))
    response = client.post("/nobg", files={"file": ("photo.jpg", b"JPEG", "image/jpeg")})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content == png
    cmd = rec.calls[-1][0]
    assert cmd[:2] == ["/fake/bin/nobg", "remove"]
    assert cmd[2].endswith("input.jpg")
    out = Path(cmd[cmd.index("--output") + 1])
    assert out.parent == Path(cmd[2]).parent  # same temporary directory
    assert not out.parent.exists()  # cleaned up after response


@pytest.mark.parametrize(
    ("backend", "expected_cmd"),
    [
        ("uncanny", ["/fake/bin/uncanny", "scan", "--text", "some text", "--format", "json"]),
        ("lynote-ai", ["/fake/bin/lynote-ai", "scan", "--text", "some text", "--json"]),
        ("houtini-ai", ["/fake/bin/houtini-ai", "scan", "--text", "some text", "--json"]),
    ],
)
def test_detect_returns_parsed_json_result(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected_cmd: list[str]
):
    payload = b'{"score": 0.91, "label": "ai"}'
    client, rec = make_client(monkeypatch, {backend}, ProcessRecorder(stdout=payload))
    response = client.post("/detect", json={"text": "some text", "backend": backend})
    assert response.json() == {"backend": backend, "result": {"score": 0.91, "label": "ai"}}
    assert rec.calls[-1][0] == expected_cmd

    # Auto resolves the only available backend; explicit unsupported backend is rejected.
    assert client.post("/detect", json={"text": "some text"}).json()["backend"] == backend
    assert client.post("/detect", json={"text": "some text", "backend": "whisper"}).status_code == 422

    client, _ = make_client(monkeypatch, {backend}, ProcessRecorder(stdout=b"plain verdict"))
    assert client.post("/detect", json={"text": "some text"}).json()["result"] == {
        "raw": "plain verdict"
    }


def test_image_generate_and_edit_use_semaphore_one(monkeypatch: pytest.MonkeyPatch):
    png = b"\x89PNG\r\n\x1a\nimage"
    client, rec = make_client(monkeypatch, {"confyui"}, ProcessRecorder(image_bytes=png))

    gen = client.post(
        "/image/generate",
        json={"prompt": "a cat on the moon", "width": 512, "steps": 20},
    )
    assert gen.status_code == 200
    assert gen.content == png
    cmd = rec.calls[-1][0]
    assert cmd[:3] == ["/fake/bin/confyui", "generate", "a cat on the moon"]
    assert "--width" in cmd and "512" in cmd
    assert "--out" in cmd

    edit = client.post(
        "/image/edit",
        files={"file": ("base.png", b"\x89PNGbase", "image/png")},
        data={"prompt": "add a hat", "denoise": "0.5"},
    )
    assert edit.status_code == 200
    cmd = rec.calls[-1][0]
    assert cmd[:3] == ["/fake/bin/confyui", "edit", cmd[2]]
    assert cmd[2].endswith("source.png")
    assert "add a hat" in cmd and "--denoise" in cmd and "0.5" in cmd

    async def guarded_call():
        async with client.app.state.image_lock:
            rec.active += 1
            rec.max_active = max(rec.max_active, rec.active)
            await asyncio.sleep(0)
            rec.active -= 1

    async def run_both():
        await asyncio.gather(guarded_call(), guarded_call())

    asyncio.run(run_both())
    assert rec.max_active == 1
    assert isinstance(client.app.state.image_lock, asyncio.Semaphore)


def test_unavailable_backend_and_failure_responses(monkeypatch: pytest.MonkeyPatch):
    client, _ = make_client(monkeypatch, set())
    assert client.post("/detect", json={"text": "hi"}).status_code == 503
    assert client.post("/tts", json={"text": "hi"}).status_code == 503

    client, _ = make_client(monkeypatch, {"uncanny"})

    async def failing(cmd, *, input_bytes=None, timeout=300.0, request=None):
        raise BackendExecutionError("token=should-be-redacted: backend exploded")

    monkeypatch.setattr(server, "run_process", failing)
    response = client.post("/detect", json={"text": "hi"})
    assert response.status_code == 502
    assert "should-be-redacted" not in response.text


# ── CLI ───────────────────────────────────────────────────────────────────────


def test_cli_capabilities_and_serve(monkeypatch: pytest.MonkeyPatch, capsys):
    install_fake_discovery(monkeypatch, {"hex", "edge-tts"})
    assert cli.main(["capabilities"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["auto"]["stt"] == "hex"
    assert printed["auto"]["tts"] == "edge-tts"

    seen = {}
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kwargs: seen.update(kwargs))
    assert cli.main(["serve", "--host", "127.0.0.1", "--port", "11440"]) == 0
    assert seen == {"host": "127.0.0.1", "port": 11440}
