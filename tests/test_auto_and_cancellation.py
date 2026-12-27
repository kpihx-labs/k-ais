"""Tests for auto-first device defaults and clean process-group/job cancellation."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from k_ais import capabilities, discovery, server
from test_k_ais import FAKE_BINS, install_fake_discovery, make_client
from test_nobg_backends import install_discovery, install_executor, PNG_BYTES


# ── Auto-first device defaults ────────────────────────────────────────────────


def test_nobg_schema_puts_auto_first_and_accelerators_before_cpu(
    monkeypatch: pytest.MonkeyPatch,
):
    install_discovery(monkeypatch)
    schema = discovery.scan_options()["nobg"]
    assert schema["default_device"] == "auto"
    assert schema["devices"][0] == "auto"
    assert schema["devices"] == ["auto", "xpu", "cuda", "cpu"]
    assert schema["default_backend"] == "auto"
    assert "never forces CPU" in " ".join(schema["guidance"]["tips"])


def test_nobg_device_auto_omits_device_flag(monkeypatch: pytest.MonkeyPatch):
    """Omitted or device=auto lets nobg auto-detect the best accelerator."""
    install_discovery(monkeypatch)
    calls = install_executor(monkeypatch)
    with TestClient(server.create_app()) as client:
        for data in ({}, {"device": "auto"}, {"device": " AUTO "}):
            response = client.post(
                "/nobg",
                files={"file": ("photo.png", PNG_BYTES, "image/png")},
                data=data,
            )
            assert response.status_code == 200
            assert response.content == PNG_BYTES
            cmd = calls[-1]
            assert cmd[:2] == ["/fake/bin/nobg", "remove"]
            assert "--device" not in cmd
            assert "cpu" not in cmd

        # Explicit selections remain backwards-compatible.
        for device in ("xpu", "cuda", "cpu"):
            assert client.post(
                "/nobg",
                files={"file": ("photo.png", PNG_BYTES, "image/png")},
                data={"device": device},
            ).status_code == 200
            assert calls[-1][-2:] == ["--device", device]


def test_auto_defaults_across_other_capabilities(monkeypatch: pytest.MonkeyPatch):
    install_fake_discovery(monkeypatch, set(FAKE_BINS))
    schema = discovery.scan_options()
    assert schema["detect"]["default_backend"] == "auto"
    assert schema["detect"]["backends"][0]["id"] == "auto"
    assert schema["stt"]["languages"][0] == "auto"
    assert schema["video"]["default_asr_model"] == "whisper_turbo"

    client, rec = make_client(monkeypatch, {"nobg", "hex", "uncanny", "confyui"})
    with client:
        assert client.post("/detect", json={"text": "sample"}).json()["backend"] == "uncanny"
        assert client.post(
            "/stt", files={"file": ("a.wav", b"RIFF", "audio/wav")}
        ).json()["backend"] == "hex"
        assert client.post("/image/generate", json={"prompt": "cat"}).status_code == 200
    assert rec.calls


# ── Process-group cleanup ─────────────────────────────────────────────────────


def _write_process_tree(tmp_path: Path) -> list[str]:
    """Create a parent CLI that spawns a long-lived child in the same process group."""
    child_script = tmp_path / "child.py"
    child_pid_file = tmp_path / "child.pid"
    parent_script = tmp_path / "parent.py"
    pids_file = tmp_path / "pids.json"
    child_script.write_text(
        "import os, time\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    parent_script.write_text(
        "import json, os, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, {str(child_script)!r}])\n"
        f"while not os.path.exists({str(child_pid_file)!r}): time.sleep(0.01)\n"
        "json.dump({'parent': os.getpid(), 'child': child.pid, 'pgid': os.getpgid(0)}, "
        f"open({str(pids_file)!r}, 'w'))\n"
        "while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    return [sys.executable, str(parent_script)]


async def _wait_for_pids(path: Path, timeout: float = 10.0) -> dict[str, int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        await asyncio.sleep(0.02)
    raise AssertionError("process tree did not start in time")


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            if stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] == "Z":
                return False
        except (OSError, IndexError):
            pass
    return True


def _wait_gone(pids: list[int], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_is_alive(pid) for pid in pids):
            return True
        time.sleep(0.02)
    return False


class _DisconnectingRequest:
    def __init__(self, *, after: int) -> None:
        self.after = after
        self.calls = 0

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.calls >= self.after


def test_run_process_terminates_process_group_on_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cmd = _write_process_tree(tmp_path)
    pids_file = tmp_path / "pids.json"
    real_create = asyncio.create_subprocess_exec
    spawn_kwargs: list[dict] = []

    def spy(*args, **kwargs):
        spawn_kwargs.append(dict(kwargs))
        return real_create(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)

    async def scenario() -> dict[str, int]:
        task = asyncio.create_task(server.run_process(cmd, timeout=30.0))
        pids = await _wait_for_pids(pids_file)
        assert pids["pgid"] == pids["parent"] == os.getpgid(pids["child"])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pids

    pids = asyncio.run(scenario())
    assert spawn_kwargs and spawn_kwargs[0].get("start_new_session") is True
    assert _wait_gone([pids["parent"], pids["child"]]), "process group survived cancellation"


def test_run_process_terminates_process_group_on_disconnect(tmp_path: Path):
    cmd = _write_process_tree(tmp_path)
    request = _DisconnectingRequest(after=2)

    async def scenario() -> dict[str, int]:
        task = asyncio.create_task(server.run_process(cmd, timeout=30.0, request=request))
        pids = await _wait_for_pids(tmp_path / "pids.json")
        with pytest.raises(asyncio.CancelledError):
            await task
        return pids

    pids = asyncio.run(scenario())
    assert request.calls >= 2
    assert _wait_gone([pids["parent"], pids["child"]]), "process group survived disconnect"


def test_run_process_terminates_process_group_on_timeout(tmp_path: Path):
    cmd = _write_process_tree(tmp_path)

    async def scenario() -> dict[str, int]:
        task = asyncio.create_task(server.run_process(cmd, timeout=1.0))
        pids = await _wait_for_pids(tmp_path / "pids.json")
        with pytest.raises(server.BackendExecutionError, match="timed out"):
            await task
        return pids

    pids = asyncio.run(scenario())
    assert _wait_gone([pids["parent"], pids["child"]]), "process group survived timeout"


# ── Job cancellation ──────────────────────────────────────────────────────────


class BlockingRunner:
    """Simulates a long-running docling process until its task is cancelled."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.started = asyncio.Event()

    async def run_process(self, cmd, *, input_bytes=None, timeout=300.0, request=None):
        self.calls.append(list(cmd))
        if Path(cmd[0]).name == "docling":
            self.started.set()
            await asyncio.sleep(60.0)
        return b"", b""


def test_video_job_cancel_endpoint_and_delete_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("K_AIS_JOB_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(
        capabilities.shutil, "which", lambda name, path=None: "/fake/bin/docling" if name == "docling" else None
    )
    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(stdout="2.0.0", stderr="", returncode=0),
    )
    runner = BlockingRunner()
    monkeypatch.setattr(server, "run_process", runner.run_process)

    with TestClient(server.create_app()) as client:
        response = client.post(
            "/video/digest",
            files={"file": ("lecture.mp4", b"video", "video/mp4")},
            data={"ocr_keyframes": "false"},
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        assert job_id in client.app.state.job_tasks

        # Wait until the background worker has reached docling.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not runner.calls:
            time.sleep(0.01)
        assert runner.calls
        assert client.get(f"/jobs/{job_id}").json()["status"] == "running"

        cancelled = client.post(f"/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json() == {"job_id": job_id, "status": "cancelled"}

        status = client.get(f"/jobs/{job_id}").json()
        assert status["status"] == "cancelled"
        assert status["progress"] == "cancelled"
        assert status["result"]["error"] is None
        assert job_id not in client.app.state.job_tasks

        workdir = client.app.state.jobs.workdir(job_id)
        assert [p.name for p in workdir.iterdir()] == ["job.json"]
        assert client.get(f"/jobs/{job_id}/archive").status_code == 404
        assert client.post("/jobs/0000000000000000/cancel").status_code == 404

        # DELETE /jobs/{job_id} is an alias for cancellation.
        second = client.post(
            "/video/digest",
            files={"file": ("clip.mp4", b"video", "video/mp4")},
            data={"ocr_keyframes": "false"},
        )
        second_id = second.json()["job_id"]
        alias = client.delete(f"/jobs/{second_id}")
        assert alias.status_code == 200
        assert alias.json() == {"job_id": second_id, "status": "cancelled"}
        assert client.get(f"/jobs/{second_id}").json()["status"] == "cancelled"


def test_long_running_endpoints_pass_request_to_run_process(monkeypatch: pytest.MonkeyPatch):
    """Verify disconnect monitoring is wired into every long-running sync endpoint."""
    binaries = {
        "hex", "whisper", "edge-tts", "piper", "tesseract", "docling", "nobg",
        "uncanny", "confyui", "pdfinfo", "pdftotext", "pdffonts", "pdftoppm",
    }
    monkeypatch.setattr(
        capabilities.shutil,
        "which",
        lambda name, path=None: f"/fake/bin/{name}" if name in binaries else None,
    )
    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(stdout="tool 1.0.0", stderr="", returncode=0),
    )
    seen: list[object] = []

    async def recorder(cmd, *, input_bytes=None, timeout=300.0, request=None):
        seen.append(request)
        tool = Path(cmd[0]).name
        for flag in ("--output", "--out"):
            if flag in cmd:
                target = Path(cmd[cmd.index(flag) + 1])
                if not target.is_dir():
                    target.write_bytes(PNG_BYTES)
        if tool == "pdftotext":
            Path(cmd[-1]).write_text("PDF text", encoding="utf-8")
        if tool == "docling":
            out_dir = Path(cmd[cmd.index("--output") + 1])
            (out_dir / "input.md").write_text("# Rich PDF", encoding="utf-8")
            (out_dir / "input.json").write_text("{}", encoding="utf-8")
        return b"stdout", b""

    monkeypatch.setattr(server, "run_process", recorder)
    with TestClient(server.create_app()) as client:
        png = {"file": ("a.png", PNG_BYTES, "image/png")}
        calls = [
            lambda: client.post("/nobg", files=png),
            lambda: client.post("/stt", files={"file": ("a.wav", b"RIFF", "audio/wav")}),
            lambda: client.post("/ocr", files=png),
            lambda: client.post("/detect", json={"text": "hello"}),
            lambda: client.post("/image/generate", json={"prompt": "cat"}),
            lambda: client.post(
                "/image/edit", files=png, data={"prompt": "hat"}
            ),
            lambda: client.post(
                "/pdf/extract", files={"file": ("a.pdf", b"%PDF", "application/pdf")}
            ),
            lambda: client.post(
                "/pdf/extract",
                files={"file": ("a.pdf", b"%PDF", "application/pdf")},
                data={"mode": "ocr"},
            ),
            lambda: client.post(
                "/pdf/extract",
                files={"file": ("a.pdf", b"%PDF", "application/pdf")},
                data={"mode": "rich"},
            ),
            lambda: client.post(
                "/pdf/audit", files={"file": ("a.pdf", b"%PDF", "application/pdf")}
            ),
        ]
        for call in calls:
            before = len(seen)
            response = call()
            assert response.status_code == 200, response.text
            assert len(seen) > before
            assert all(req is not None for req in seen[before:])
