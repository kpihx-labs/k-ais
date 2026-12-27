"""Multi-backend discovery, capability metadata and POST /nobg execution tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from k_ais import capabilities, discovery, server

PNG_BYTES = b"\x89PNG\r\n\x1a\nmulti-backend-fake"

NOBG_HELP = """Usage: nobg remove [OPTIONS] {input}
Options:
│ --output  -o  <str>  Output path
│ --device  -d  <str>  Force device: cpu, cuda, xpu (default: auto)
"""

BGONE_HELP = """Ultra-fast CLI tool for removing solid background colors from images

Usage: bgone [OPTIONS] <PATH>...

Options:
  -f, --fg <COLOR>...         Foreground colors in hex format
  -b, --bg <COLOR>            Background color in hex format
  -s, --strict                Strict mode: requires --fg
      --fg-threshold <FLOAT>  Foreground color similarity threshold (0.0-1.0)
      --bg-threshold <FLOAT>  Background snap threshold (0.0-1.0)
      --trim                  Trim the output image
      --out-dir <PATH>        Output directory for batch processing
"""

REMBG_HELP = """Usage: rembg i [OPTIONS] INPUT_PATH [OUTPUT_PATH]

Options:
  -m, --model [MODEL]  The model name
  -a, --alpha          Produce alpha matte
"""

HELP_BY_TOOL: dict[str, dict[tuple[str, ...], str]] = {
    "nobg": {("remove", "--help"): NOBG_HELP},
    "bgone": {("--help",): BGONE_HELP},
    "rembg": {("i", "--help"): REMBG_HELP},
}

BINS = {
    "nobg": "/fake/bin/nobg",
    "bgone": "/fake/bin/bgone",
    "rembg": "/fake/bin/rembg",
}


def install_discovery(
    monkeypatch: pytest.MonkeyPatch,
    available: set[str] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> set[str]:
    active = set(BINS) if available is None else available
    overrides = env_overrides or {}

    def fake_which(name: str, path: str | None = None) -> str | None:
        return BINS.get(name) if name in active else None

    def fake_probe(cmd, **kwargs):
        tool = Path(cmd[0]).name
        help_text = HELP_BY_TOOL.get(tool, {}).get(tuple(cmd[1:]), "")
        if help_text:
            return SimpleNamespace(stdout=help_text, stderr="", returncode=0)
        for flag in cmd[1:]:
            if flag.startswith("--"):
                return SimpleNamespace(stdout="", stderr="", returncode=0)
        return SimpleNamespace(stdout=f"{tool} 1.2.3", stderr="", returncode=0)

    monkeypatch.setattr(capabilities.shutil, "which", fake_which)
    monkeypatch.setattr(capabilities.subprocess, "run", fake_probe)
    if overrides:
        for key, value in overrides.items():
            monkeypatch.setenv(key, value)
    return active


def install_executor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    writes_output: bool = True,
) -> list[list[str]]:
    calls: list[list[str]] = []

    async def fake_run_process(cmd, *, input_bytes=None, timeout=300.0, request=None):
        calls.append(list(cmd))
        tool = Path(cmd[0]).name
        if writes_output:
            if tool == "nobg":
                output = Path(cmd[cmd.index("--output") + 1])
            elif tool == "bgone":
                output = Path(cmd[-1])
            else:
                output = Path(cmd[cmd.index("i") + 2])
            output.write_bytes(PNG_BYTES)
        return b"", b""

    monkeypatch.setattr(server, "run_process", fake_run_process)
    return calls


def make_client(
    monkeypatch: pytest.MonkeyPatch,
    available: set[str] | None = None,
    *,
    writes_output: bool = True,
) -> tuple[TestClient, list[list[str]]]:
    install_discovery(monkeypatch, available)
    calls = install_executor(monkeypatch, writes_output=writes_output)
    return TestClient(server.create_app()), calls


def test_capabilities_discover_all_nobg_backends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    custom = tmp_path / "custom-bgone"
    custom.write_text("#!/bin/sh\necho bgone 0.6.0\n")
    custom.chmod(0o755)
    active = install_discovery(
        monkeypatch, {"nobg", "rembg"}, {"K_AIS_BGONE_BIN": str(custom)}
    )

    caps = capabilities.scan_capabilities()
    assert list(caps["tools"]["nobg"]) == ["nobg", "bgone", "rembg"]
    assert caps["tools"]["nobg"]["bgone"]["available"] is True
    assert caps["tools"]["nobg"]["bgone"]["path"] == str(custom)
    assert caps["auto"]["nobg"] == "nobg"

    registry = capabilities.CapabilityRegistry()
    assert registry.resolve("nobg") == "nobg"
    assert registry.resolve("nobg", "bgone") == "bgone"

    # Auto falls back in preference order as higher-priority backends disappear.
    active.remove("nobg")
    caps = registry.refresh()
    assert caps["auto"]["nobg"] == "bgone"
    monkeypatch.delenv("K_AIS_BGONE_BIN")
    assert registry.refresh()["auto"]["nobg"] == "rembg"
    assert "must-never-appear" not in json.dumps(caps)


def test_nobg_schema_backends_metadata_and_live_supports(monkeypatch: pytest.MonkeyPatch):
    install_discovery(monkeypatch)
    schema = discovery.scan_options()["nobg"]

    # Legacy fields preserved for backwards compatibility.
    assert schema["devices"] == ["auto", "xpu", "cuda", "cpu"]
    assert schema["default_device"] == "auto"
    assert schema["supports"] == {"device": True, "model": False}
    assert schema["source"] == "nobg remove --help"

    backends = schema["backends"]
    assert [b["id"] for b in backends] == ["auto", "nobg", "bgone", "rembg"]
    required = {
        "id", "label", "description", "when_to_use",
        "limitations", "speed_hint", "available", "supports",
    }
    for entry in backends:
        assert required <= set(entry)
        assert isinstance(entry["supports"], dict)
        assert isinstance(entry["available"], bool)
        for field in ("label", "description", "when_to_use", "limitations", "speed_hint"):
            assert entry[field].strip()
    assert all(entry["available"] for entry in backends)

    by_id = {b["id"]: b for b in backends}
    assert "FeyNobg" in by_id["nobg"]["label"]
    assert "Rust" in by_id["bgone"]["label"]
    assert "gradients" in by_id["nobg"]["when_to_use"].lower()
    assert "interior" in by_id["bgone"]["limitations"].lower()
    assert by_id["nobg"]["supports"]["device"] is True
    assert by_id["bgone"]["supports"]["bg_color"] is True
    assert by_id["bgone"]["supports"]["fg_color"] is True
    assert by_id["bgone"]["supports"]["bg_threshold"] is True
    assert by_id["bgone"]["supports"]["fg_threshold"] is True
    assert by_id["bgone"]["supports"]["strict"] is True
    assert by_id["bgone"]["supports"]["trim"] is True
    assert by_id["bgone"]["supports"]["device"] is False
    assert by_id["rembg"]["supports"]["model"] is True
    assert by_id["rembg"]["supports"]["alpha"] is True
    assert by_id["auto"]["supports"]["device"] is True
    assert by_id["auto"]["supports"]["bg_color"] is True
    assert "/fake/bin" not in json.dumps(schema)


def test_nobg_schema_backends_reflect_availability(monkeypatch: pytest.MonkeyPatch):
    install_discovery(monkeypatch, {"bgone"})
    schema = discovery.scan_options()["nobg"]
    by_id = {b["id"]: b for b in schema["backends"]}
    assert by_id["auto"]["available"] is True
    assert by_id["nobg"]["available"] is False
    assert by_id["bgone"]["available"] is True
    assert by_id["rembg"]["available"] is False
    assert by_id["nobg"]["supports"]["device"] is False
    assert schema["devices"] == []
    assert schema["default_device"] is None

    install_discovery(monkeypatch, set())
    empty = discovery.scan_options()["nobg"]
    assert all(not b["available"] for b in empty["backends"])
    assert empty["default_backend"] == "auto"


def test_capabilities_endpoint_exposes_backends(monkeypatch: pytest.MonkeyPatch):
    client, _ = make_client(monkeypatch)
    with client:
        payload = client.get("/capabilities").json()
    assert payload["auto"]["nobg"] == "nobg"
    assert {b["id"] for b in payload["schema"]["nobg"]["backends"]} == {
        "auto", "nobg", "bgone", "rembg"
    }
    assert payload["schema"] == payload["options"]


def test_post_nobg_explicit_bgone_wires_flags_and_temp_isolation(
    monkeypatch: pytest.MonkeyPatch,
):
    client, calls = make_client(monkeypatch)
    with client:
        response = client.post(
            "/nobg",
            files={"file": ("logo.png", b"PNG", "image/png")},
            data={
                "backend": "bgone",
                "bg_color": "#ffffff",
                "fg_color": "00f",
                "bg_threshold": "0.02",
                "fg_threshold": "0.1",
                "strict": "true",
                "trim": "1",
            },
        )
    assert response.status_code == 200
    assert response.content == PNG_BYTES
    assert response.headers["content-type"].startswith("image/png")
    assert response.headers["x-backend"] == "bgone"

    cmd = calls[-1]
    assert cmd[0] == "/fake/bin/bgone"
    assert cmd[-2].endswith("input.png")
    assert cmd[-1].endswith("output.png")
    assert Path(cmd[-1]).parent == Path(cmd[-2]).parent
    assert not Path(cmd[-1]).parent.exists()  # TemporaryDirectory removed
    for flag, value in (
        ("--bg", "ffffff"),
        ("--fg", "00f"),
        ("--bg-threshold", "0.02"),
        ("--fg-threshold", "0.1"),
    ):
        assert flag in cmd and value in cmd
    assert "--strict" in cmd and "--trim" in cmd


def test_post_nobg_explicit_nobg_and_auto(monkeypatch: pytest.MonkeyPatch):
    client, calls = make_client(monkeypatch)
    with client:
        explicit = client.post(
            "/nobg",
            files={"file": ("photo.jpg", b"JPEG", "image/jpeg")},
            data={"backend": "nobg", "device": "cpu"},
        )
        assert explicit.status_code == 200
        assert explicit.headers["x-backend"] == "nobg"
        assert explicit.content == PNG_BYTES
        cmd = calls[-1]
        assert cmd[:2] == ["/fake/bin/nobg", "remove"]
        assert "--output" in cmd and "--device" in cmd and "cpu" in cmd
        assert not Path(cmd[cmd.index("--output") + 1]).parent.exists()

        # Default auto keeps existing nobg callers on nobg.
        default = client.post(
            "/nobg", files={"file": ("photo.jpg", b"JPEG", "image/jpeg")}
        )
        assert default.status_code == 200
        assert default.headers["x-backend"] == "nobg"
        assert calls[-1][0] == "/fake/bin/nobg"

    # With nobg absent, auto selects bgone.
    client, calls = make_client(monkeypatch, {"bgone"})
    with client:
        fallback = client.post(
            "/nobg",
            files={"file": ("icon.png", b"PNG", "image/png")},
            data={"backend": "auto"},
        )
        assert fallback.status_code == 200
        assert fallback.headers["x-backend"] == "bgone"
        assert calls[-1][0] == "/fake/bin/bgone"


def test_post_nobg_rembg_fallback(monkeypatch: pytest.MonkeyPatch):
    client, calls = make_client(monkeypatch, {"rembg"})
    with client:
        response = client.post(
            "/nobg",
            files={"file": ("photo.png", b"PNG", "image/png")},
            data={"backend": "auto", "model": "u2net", "alpha": "true"},
        )
        assert response.status_code == 200
        assert response.headers["x-backend"] == "rembg"
        cmd = calls[-1]
        assert cmd[:3] == ["/fake/bin/rembg", "i", cmd[2]]
        assert "--model" in cmd and "u2net" in cmd and "--alpha" in cmd
        assert not Path(cmd[3]).parent.exists()


def test_post_nobg_invalid_and_unavailable_backends(monkeypatch: pytest.MonkeyPatch):
    client, calls = make_client(monkeypatch, {"nobg", "bgone"})
    with client:
        assert client.post(
            "/nobg",
            files={"file": ("logo.png", b"PNG", "image/png")},
            data={"backend": "not-a-backend"},
        ).status_code == 400
        assert calls == []

        assert client.post(
            "/nobg",
            files={"file": ("logo.png", b"PNG", "image/png")},
            data={"backend": "rembg"},
        ).status_code == 503
        assert calls == []

        for data in (
            {"backend": "bgone", "bg_color": "not-a-color"},
            {"backend": "bgone", "bg_threshold": "1.5"},
            {"backend": "bgone", "fg_threshold": "oops"},
            {"backend": "bgone", "strict": "maybe"},
            {"backend": "nobg", "device": "quantum"},
        ):
            assert client.post(
                "/nobg",
                files={"file": ("logo.png", b"PNG", "image/png")},
                data=data,
            ).status_code == 400
        assert calls == []
