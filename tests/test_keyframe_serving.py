"""Tests for per-keyframe image serving and structured keyframe metadata."""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from k_ais import capabilities, server
from test_chunked_upload_and_hex import HexRunner, _install_bins
from test_pdf_video import FakeRunner, _wait_for_job


@pytest.fixture
def hex_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_bins(monkeypatch)
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    runner = HexRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)
    return TestClient(server.create_app()), runner


@pytest.fixture
def docling_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    caps = {
        name: "/fake/bin/" + name
        for name in ("docling", "tesseract", "ffmpeg", "whisper", "pdftotext", "pdfinfo", "pdffonts")
    }
    monkeypatch.setattr(capabilities.shutil, "which", lambda name, path=None: caps.get(name))
    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: __import__("types").SimpleNamespace(
            stdout="tool 1.0", stderr="", returncode=0
        ),
    )
    runner = FakeRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)
    return TestClient(server.create_app()), runner


def _post_digest(client: TestClient, *, engine: str, ocr: bool = True) -> str:
    response = client.post(
        "/video/digest",
        files={"file": ("lecture.mp4", b"\x00\x00\x00ftyp", "video/mp4")},
        data={"asr_engine": engine, "ocr_keyframes": str(ocr).lower()},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    done = _wait_for_job(client, job_id)
    assert done["status"] == "completed", done["result"]
    return job_id


def test_hex_keyframe_endpoint_serves_exact_bytes(hex_env):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    keyframes = client.get(f"/jobs/{job_id}").json()["result"]["keyframes"]
    assert len(keyframes) == 2
    frames_dir = client.app.state.jobs.workdir(job_id) / "keyframes"
    for entry in keyframes:
        response = client.get(entry["url"])
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == (frames_dir / entry["filename"]).read_bytes()
        assert entry["filename"] in response.headers["content-disposition"]


def test_hex_structured_keyframes_metadata(hex_env):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    result = client.get(f"/jobs/{job_id}").json()["result"]
    keyframes = result["keyframes"]
    assert [item["filename"] for item in keyframes] == ["keyframe_0001.png", "keyframe_0002.png"]
    assert [item["index"] for item in keyframes] == [1, 2]
    assert [item["url"] for item in keyframes] == [
        f"/jobs/{job_id}/keyframes/keyframe_0001.png",
        f"/jobs/{job_id}/keyframes/keyframe_0002.png",
    ]
    assert [item["ocr_text"] for item in keyframes] == [
        "OCR from keyframe_0001.png",
        "OCR from keyframe_0002.png",
    ]
    for item in keyframes:
        assert item["size_bytes"] == len(b"\x89PNGkf")
        assert item["size_bytes"] == (client.app.state.jobs.workdir(job_id) / "keyframes" / item["filename"]).stat().st_size
    # Existing fields remain intact and backwards-compatible.
    assert result["keyframe_count"] == 2
    assert result["asr_engine"] == "hex"
    assert result["transcript"] == "Bonjour, ceci est une transcription Hex."
    assert result["archive_url"] == f"/jobs/{job_id}/archive"
    assert result["error"] is None
    assert "## Keyframe OCR" in result["markdown"]


def test_hex_structured_keyframes_without_ocr(hex_env):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex", ocr=False)
    result = client.get(f"/jobs/{job_id}").json()["result"]
    assert result["ocr_text"] is None
    assert len(result["keyframes"]) == 2
    assert all(entry["ocr_text"] == "" for entry in result["keyframes"])
    assert client.get(result["keyframes"][0]["url"]).status_code == 200


def test_docling_structured_keyframes_and_endpoint(docling_env):
    client, _ = docling_env
    job_id = _post_digest(client, engine="docling_whisper")
    result = client.get(f"/jobs/{job_id}").json()["result"]
    keyframes = result["keyframes"]
    assert [item["filename"] for item in keyframes] == ["image_0001.png", "image_0002.png"]
    assert [item["index"] for item in keyframes] == [1, 2]
    assert [item["url"] for item in keyframes] == [
        f"/jobs/{job_id}/keyframes/image_0001.png",
        f"/jobs/{job_id}/keyframes/image_0002.png",
    ]
    assert [item["ocr_text"] for item in keyframes] == [
        "OCR from image_0001.png",
        "OCR from image_0002.png",
    ]
    for item in keyframes:
        assert item["size_bytes"] == len(b"\x89PNGframe")
        response = client.get(item["url"])
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == b"\x89PNGframe"
    assert result["keyframe_count"] == 2
    assert result["asr_engine"] == "docling_whisper"
    assert result["transcript"] == "Spoken line"
    assert result["archive_url"] == f"/jobs/{job_id}/archive"


def test_docling_structured_keyframes_without_ocr(docling_env):
    client, _ = docling_env
    job_id = _post_digest(client, engine="docling_whisper", ocr=False)
    result = client.get(f"/jobs/{job_id}").json()["result"]
    assert result["ocr_text"] is None
    assert len(result["keyframes"]) == 2
    assert all(entry["ocr_text"] == "" for entry in result["keyframes"])
    assert client.get(result["keyframes"][0]["url"]).content == b"\x89PNGframe"


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../job.json",
        "..%2F..%2Fetc%2Fpasswd",
        "..%5C..%5Cetc%5Cpasswd",
        "keyframe_0001.png/../../job.json",
        "keyframe_..png",
        "keyframe_0001.txt",
        ".hidden.png",
        "keyframe_0001.png\x00.png",
    ],
)
def test_keyframe_endpoint_rejects_invalid_or_traversal_filenames(hex_env, bad_filename: str):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    response = client.get(f"/jobs/{job_id}/keyframes/{quote(bad_filename, safe='')}")
    assert response.status_code == 400, (bad_filename, response.status_code, response.text)


def test_keyframe_endpoint_404_for_missing_frame_or_job(hex_env):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    assert client.get(f"/jobs/{job_id}/keyframes/keyframe_9999.png").status_code == 404
    assert client.get("/jobs/0000000000000000/keyframes/keyframe_0001.png").status_code == 404
    assert client.get("/jobs/not-a-job/keyframes/keyframe_0001.png").status_code == 404


def test_keyframe_endpoint_blocks_symlink_escape(hex_env, tmp_path: Path):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"top-secret")
    link = client.app.state.jobs.workdir(job_id) / "keyframes" / "keyframe_9999.png"
    link.symlink_to(secret)
    response = client.get(f"/jobs/{job_id}/keyframes/keyframe_9999.png")
    assert response.status_code == 400
    assert b"top-secret" not in response.content


def test_keyframe_endpoint_does_not_leak_other_job_files(hex_env):
    client, _ = hex_env
    job_id = _post_digest(client, engine="hex")
    assert client.get(f"/jobs/{job_id}/keyframes/job.json").status_code == 400
    encoded = client.get(f"/jobs/{job_id}/keyframes/%2e%2e%2Fjob.json")
    assert encoded.status_code == 400
    assert b"created_at" not in encoded.content
    # Raw '..' is normalized by the HTTP client to a different route -> 404, no leak.
    normalized = client.get(f"/jobs/{job_id}/keyframes/../job.json")
    assert normalized.status_code == 404
    assert b"created_at" not in normalized.content
