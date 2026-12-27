"""Tests for live option discovery, caching and optional endpoint parameters."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from k_ais import capabilities, discovery, server
from k_ais.discovery import OptionsCache, scan_options

HEX_MODEL_LIST = json.dumps(
    {
        "version": 6,
        "status": "models",
        "models": [
            {
                "id": "orukeet",
                "name": "Orukeet",
                "languages": ["en", "fr", "de", "auto"],
                "size": "739 MB",
                "installed": True,
                "selected": True,
            },
            {
                "id": "parakeet_v3",
                "name": "Parakeet v3",
                "languages": ["en", "fr"],
                "installed": False,
                "selected": False,
            },
        ],
    }
)

HEX_TRANSCRIBE_HELP = """Transcribe an audio or video file.
Usage: hex transcribe [OPTIONS] <FILE>
Options:
      --model <MODEL>
      --language <LANGUAGE>
"""

EDGE_HELP = """usage: edge-tts [-h] [-v VOICE] [--rate RATE] [--pitch PITCH]
options:
  --rate RATE           set TTS rate. Default +0%.
  --pitch PITCH         set TTS pitch. Default +0Hz.
"""

EDGE_VOICES = """Name                             Gender    ContentCategories
-------------------------------  --------  -----------------
fr-FR-DeniseNeural               Female    General
fr-FR-HenriNeural                Male      General
en-US-EmmaMultilingualNeural     Female    Conversation
es-ES-ElviraNeural               Female    General
de-DE-KatjaNeural                Female    General
"""

CONFYUI_HELP = """Usage: confyui generate [OPTIONS] {prompt}
Options:
│ --width   -w   <int>   Image width in pixels [default: 768]
│ --height  -h   <int>   Image height in pixels [default: 768]
│ --steps   -s   <int>   Sampling steps [default: 20]
│ --model   -m   <str>   Checkpoint filename
│ --workflow      <str>  Workflow filename
"""

NOBG_HELP = """Usage: nobg remove [OPTIONS] {input}
Options:
│ --output  -o  <str>  Output path
│ --device  -d  <str>  Force device: cpu, cuda, xpu (default: auto)
"""

BGONE_HELP = """Usage: bgone [OPTIONS] <PATH>...
Options:
  -f, --fg <COLOR>...   Foreground colors
  -b, --bg <COLOR>      Background color
  -s, --strict          Strict mode
      --bg-threshold <FLOAT>
      --fg-threshold <FLOAT>
      --trim            Trim output
"""

REMBG_HELP = """Usage: rembg i [OPTIONS] INPUT_PATH [OUTPUT_PATH]
Options:
  -m, --model [MODEL]  The model name
  -a, --alpha          Produce alpha matte
"""

BINS = {
    "hex": "/fake/bin/hex",
    "edge-tts": "/fake/bin/edge-tts",
    "tesseract": "/fake/bin/tesseract",
    "confyui": "/fake/bin/confyui",
    "nobg": "/fake/bin/nobg",
    "bgone": "/fake/bin/bgone",
    "rembg": "/fake/bin/rembg",
    "uncanny": "/fake/bin/uncanny",
    "lynote-ai": "/fake/bin/lynote-ai",
    "houtini-ai": "/fake/bin/houtini-ai",
    "pdftotext": "/fake/bin/pdftotext",
    "pdfinfo": "/fake/bin/pdfinfo",
    "pdffonts": "/fake/bin/pdffonts",
    "pdftoppm": "/fake/bin/pdftoppm",
    "docling": "/fake/bin/docling",
}


def install_probes(monkeypatch: pytest.MonkeyPatch, *, available: set[str] | None = None):
    active = set(BINS) if available is None else available
    monkeypatch.setattr(
        capabilities.shutil,
        "which",
        lambda name, path=None: BINS.get(name) if name in active else None,
    )

    def fake_probe(cmd, **kwargs):
        tool = Path(cmd[0]).name
        if tool == "hex" and "transcribe" in cmd:
            out = HEX_TRANSCRIBE_HELP
        elif tool == "hex" and "model" in cmd:
            out = HEX_MODEL_LIST
        elif tool == "edge-tts" and "--list-voices" in cmd:
            out = EDGE_VOICES
        elif tool == "edge-tts":
            out = EDGE_HELP
        elif tool == "tesseract":
            out = 'List of available languages in "/usr/share/tesseract-ocr/5/tessdata/" (3):\neng\nfra\nosd\n'
        elif tool == "confyui":
            out = CONFYUI_HELP
        elif tool == "nobg":
            out = NOBG_HELP
        elif tool == "bgone":
            out = BGONE_HELP
        elif tool == "rembg":
            out = REMBG_HELP
        else:
            out = "tool 1.2.3"
        return SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(capabilities.subprocess, "run", fake_probe)
    return active


@pytest.fixture
def xdg_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    data = tmp_path / "data"
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("API_SECRET", "must-never-appear")

    (data / "hex" / "models").mkdir(parents=True)
    (data / "hex" / "models" / "orukeet-Q8_0.gguf").write_bytes(b"gguf")
    (data / "hex" / "models" / "silero-vad-v6.2-F32.gguf").write_bytes(b"vad")
    (data / "confyui" / "ComfyUI" / "models" / "checkpoints").mkdir(parents=True)
    (data / "confyui" / "ComfyUI" / "models" / "checkpoints" / "Realistic.safetensors").write_bytes(b"ckpt")
    (data / "confyui" / "ComfyUI" / "models" / "workflows").mkdir(parents=True)
    (data / "confyui" / "ComfyUI" / "models" / "workflows" / "portrait.json").write_text("{}")
    (cache / "whisper").mkdir(parents=True)
    (cache / "whisper" / "large-v3-turbo.pt").write_bytes(b"pt")
    (cache / "whisper" / "small.pt").write_bytes(b"pt")
    return {"data": data, "cache": cache}


def test_scan_options_discovers_live_schemas(xdg_host: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    install_probes(monkeypatch)

    schema = scan_options()
    stt = schema["stt"]
    assert stt["engines"] == ["hex"]
    assert [m["id"] for m in stt["models"]] == ["orukeet"]
    assert stt["default_model"] == "orukeet"
    assert {"auto", "en", "fr", "de"} <= set(stt["languages"])
    assert stt["supports"] == {"model": True, "language": True}

    tts = schema["tts"]
    assert len(tts["voices"]) == 5
    assert tts["voices"][0] == {
        "id": "fr-FR-DeniseNeural",
        "label": "fr-FR-DeniseNeural (Female, fr-FR)",
        "gender": "Female",
        "locale": "fr-FR",
    }
    assert "fr-FR-DeniseNeural" in tts["popular_voices"]
    assert tts["default_voice"] == "en-US-EmmaMultilingualNeural"
    assert tts["rate"]["format"] == "[+-]N%"
    assert tts["pitch"]["unit"] == "Hz"
    assert tts["supports"]["rate"] is True

    ocr = schema["ocr"]
    assert ocr["languages"] == ["eng", "fra"]
    assert ocr["combos"] == ["eng+fra"]
    assert ocr["default_lang"] == "eng+fra"
    assert ocr["pattern"] == "^[a-z0-9_+]+$"

    image = schema["image"]
    assert image["models"] == ["Realistic.safetensors"]
    assert image["default_model"] == "Realistic.safetensors"
    assert image["workflows"] == ["portrait"]
    assert image["sizes"][0] == {"width": 768, "height": 768, "label": "768x768"}
    assert image["steps"]["default"] == 20
    assert image["supports"]["workflow"] is True

    assert [b["id"] for b in schema["detect"]["backends"]] == [
        "auto", "uncanny", "lynote-ai", "houtini-ai"
    ]
    assert schema["pdf"]["extract_modes"] == ["fast", "ocr", "rich"]
    assert schema["pdf"]["audit"] is True
    assert schema["video"]["sampling_modes"] == ["scene", "fixed"]
    assert schema["video"]["asr_models"] == [
        "whisper_turbo", "whisper_turbo_native", "whisper_small", "whisper_small_native"
    ]
    assert schema["video"]["default_asr_model"] == "whisper_turbo"
    assert schema["nobg"]["devices"] == ["auto", "xpu", "cuda", "cpu"]
    assert schema["nobg"]["supports"]["model"] is False
    assert [b["id"] for b in schema["nobg"]["backends"]] == [
        "auto", "nobg", "bgone", "rembg"
    ]
    assert schema["nobg"]["backends"][2]["supports"]["bg_color"] is True

    # No filesystem paths or environment secrets in the schema.
    dumped = json.dumps(schema)
    assert "must-never-appear" not in dumped
    assert str(xdg_host["data"]) not in dumped
    assert "/fake/bin" not in dumped


def test_scan_options_degrades_gracefully_without_backends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty-data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    install_probes(monkeypatch, available=set())

    schema = scan_options()
    assert schema["stt"]["engines"] == []
    assert schema["stt"]["models"] == []
    assert schema["stt"]["languages"] == []
    assert schema["stt"]["supports"] == {"model": False, "language": False}
    assert schema["image"]["supports"]["width"] is False
    assert schema["tts"]["supports"]["rate"] is False
    assert schema["tts"]["voices"]  # curated fallback
    assert schema["ocr"]["languages"] == []
    assert schema["image"]["models"] == []
    assert schema["image"]["sizes"] == []
    assert schema["detect"]["backends"] == []
    assert schema["pdf"]["extract_modes"] == []
    assert schema["pdf"]["audit"] is False
    assert schema["video"]["asr_models"] == []
    assert schema["video"]["sampling_modes"] == ["scene", "fixed"]
    assert schema["nobg"]["devices"] == []


GUIDANCE_TEXT_KEYS = ("summary", "when_to_use", "limitations", "speed_hint")
OPTION_GUIDANCE_KEYS = ("description", "when_to_use", "limitations", "speed_hint")


def assert_guidance(guidance: object) -> None:
    assert isinstance(guidance, dict)
    assert {*GUIDANCE_TEXT_KEYS, "tips"} <= set(guidance)
    for key in GUIDANCE_TEXT_KEYS:
        assert isinstance(guidance[key], str) and guidance[key].strip()
    assert isinstance(guidance["tips"], list) and guidance["tips"]
    assert all(isinstance(tip, str) and tip.strip() for tip in guidance["tips"])


def assert_option_guidance(entry: object) -> None:
    assert isinstance(entry, dict)
    for key in OPTION_GUIDANCE_KEYS:
        assert isinstance(entry[key], str) and entry[key].strip()


@pytest.mark.parametrize("available", [None, set()])
def test_all_schema_sections_expose_guidance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, available: set[str] | None
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    install_probes(monkeypatch, available=available)

    schema = scan_options()
    assert set(schema) == {
        "stt", "tts", "ocr", "image", "detect", "pdf", "video", "nobg"
    }
    for section, data in schema.items():
        assert_guidance(data["guidance"])

    # Section guidance carries concrete, host-agnostic usage hints.
    assert "auto" in schema["stt"]["guidance"]["when_to_use"]
    assert "wav" in " ".join(schema["stt"]["guidance"]["tips"]).lower()
    assert "MultilingualNeural" in " ".join(schema["tts"]["guidance"]["tips"])
    assert "SSML" in " ".join(schema["tts"]["guidance"]["tips"])
    assert "eng+fra" in schema["ocr"]["guidance"]["when_to_use"]
    assert "mode=rich" in schema["ocr"]["guidance"]["limitations"]
    image_tips = " ".join(schema["image"]["guidance"]["tips"])
    assert "steps=8" in image_tips and "steps=20" in image_tips
    assert "cfg=6-8" in image_tips and "512x512" in image_tips
    video_tips = " ".join(schema["video"]["guidance"]["tips"])
    assert "202" in video_tips and "1 hour" in video_tips

    # Detector entries: auto plus every installed detector.
    detectors = {entry["id"]: entry for entry in schema["detect"]["backends"]}
    for entry in detectors.values():
        assert_option_guidance(entry)
    if available is None:
        assert set(detectors) == {"auto", "uncanny", "lynote-ai", "houtini-ai"}
        assert "8ms" in detectors["uncanny"]["speed_hint"]
        assert ">=80 words" in detectors["lynote-ai"]["limitations"]
        assert "0% false positives" in detectors["lynote-ai"]["limitations"]
        assert "XPU" in detectors["houtini-ai"]["speed_hint"]
        assert "15-20s" in detectors["houtini-ai"]["speed_hint"]
    else:
        assert detectors == {}

    # PDF modes and audit metadata track live availability.
    pdf = schema["pdf"]
    assert set(pdf["mode_metadata"]) == set(pdf["extract_modes"])
    for entry in pdf["mode_metadata"].values():
        assert_option_guidance(entry)
    if available is None:
        assert set(pdf["mode_metadata"]) == {"fast", "ocr", "rich"}
        assert_option_guidance(pdf["audit_metadata"])
    else:
        assert pdf["audit_metadata"] == {}

    # Video sampling modes and ASR model trade-offs are always documented.
    video = schema["video"]
    assert set(video["sampling_mode_metadata"]) == set(video["sampling_modes"])
    for entry in video["sampling_mode_metadata"].values():
        assert_option_guidance(entry)
    for model_id in ("whisper_turbo", "whisper_small", "whisper_tiny"):
        assert_option_guidance(video["asr_model_metadata"][model_id])
    assert set(video["asr_models"]) <= set(video["asr_model_metadata"])

    # Existing nobg backend metadata stays intact and complete.
    nobg_backends = {entry["id"]: entry for entry in schema["nobg"]["backends"]}
    assert set(nobg_backends) == {"auto", "nobg", "bgone", "rembg"}
    for entry in nobg_backends.values():
        assert_option_guidance(entry)
        assert isinstance(entry["available"], bool)
        assert isinstance(entry["supports"], dict)
    assert nobg_backends["nobg"]["label"] == "nobg · FeyNobg Semantic Matting (AI)"
    assert nobg_backends["bgone"]["speed_hint"] == "~0.2s CPU"
    assert nobg_backends["rembg"]["label"] == "rembg · ONNX Semantic Segmentation"


def test_options_cache_ttl_and_bypass(monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path]):
    install_probes(monkeypatch)
    cache = OptionsCache(ttl=30.0)
    first = cache.get()
    assert first["ocr"]["languages"] == ["eng", "fra"]

    monkeypatch.setattr(
        capabilities.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            stdout="List of available languages (1):\neng\n" if "tesseract" in cmd[0] else "",
            stderr="",
            returncode=0,
        ),
    )
    assert cache.get()["ocr"]["languages"] == ["eng", "fra"]  # still cached
    assert cache.get(refresh=True)["ocr"]["languages"] == ["eng"]  # bypass

    cache = OptionsCache(ttl=0.0)
    cache.get()
    cache._at = time.monotonic() - 1.0
    assert cache.get()["ocr"]["languages"] == ["eng"]  # TTL expired


def test_capabilities_schema_caching_and_refresh_bypass(
    monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path], capsys
):
    from k_ais import cli, server

    install_probes(monkeypatch)

    async def recorder(cmd, *, input_bytes=None, timeout=300.0, request=None):
        recorder.calls.append(list(cmd))
        return b"", b""

    recorder.calls = []
    monkeypatch.setattr(server, "run_process", recorder)

    monkeypatch.setattr(
        server,
        "stream_process",
        lambda cmd, media_type, **kw: StreamingResponse(iter([b"MP3"]), media_type=media_type),
    )

    with TestClient(server.create_app()) as client:
        first = client.get("/capabilities").json()
        assert first["schema"] == first["options"]
        assert_guidance(first["schema"]["ocr"]["guidance"])
        assert first["schema"]["ocr"]["default_lang"] == "eng+fra"
        assert first["schema"]["stt"]["default_model"] == "orukeet"

        monkeypatch.setattr(
            capabilities.subprocess,
            "run",
            lambda cmd, **kwargs: SimpleNamespace(
                stdout="List of available languages (1):\neng\n" if "tesseract" in cmd[0] else "",
                stderr="",
                returncode=0,
            ),
        )
        assert client.get("/capabilities").json()["schema"]["ocr"]["languages"] == ["eng", "fra"]
        assert client.get("/capabilities?refresh=true").json()["schema"]["ocr"]["languages"] == ["eng"]
        assert client.post("/capabilities/refresh").json()["schema"]["ocr"]["languages"] == ["eng"]

    assert cli.main(["capabilities"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["schema"]["ocr"]["languages"] == ["eng"]


def test_stt_optional_model_and_language(monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path]):
    install_probes(monkeypatch)

    async def recorder(cmd, *, input_bytes=None, timeout=300.0, request=None):
        recorder.calls.append(list(cmd))
        return b"bonjour\n", b""

    recorder.calls = []
    monkeypatch.setattr(server, "run_process", recorder)
    with TestClient(server.create_app()) as client:
        response = client.post(
            "/stt",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
            data={"model": "orukeet", "language": "fr"},
        )
        assert response.json() == {"backend": "hex", "text": "bonjour"}
        cmd = recorder.calls[-1]
        assert cmd[:2] == ["/fake/bin/hex", "transcribe"]
        assert "--model" in cmd and "orukeet" in cmd
        assert "--language" in cmd and "fr" in cmd

        assert client.post(
            "/stt",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
            data={"model": "bad model;rm -rf"},
        ).status_code == 400
        assert client.post(
            "/stt",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
            data={"language": "../../etc/passwd"},
        ).status_code == 400

        # Omitted params keep the default command shape.
        recorder.calls.clear()
        assert client.post(
            "/stt", files={"file": ("clip.wav", b"RIFF", "audio/wav")}
        ).status_code == 200
        assert "--model" not in recorder.calls[-1]
        assert "--language" not in recorder.calls[-1]


def test_ocr_lang_validation_and_dynamic_default(
    monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path]
):
    install_probes(monkeypatch)

    async def recorder(cmd, *, input_bytes=None, timeout=300.0, request=None):
        recorder.calls.append(list(cmd))
        return b"OCR\n", b""

    recorder.calls = []
    monkeypatch.setattr(server, "run_process", recorder)
    with TestClient(server.create_app()) as client:
        assert client.post(
            "/ocr",
            files={"file": ("scan.png", b"PNG", "image/png")},
            data={"lang": "eng+fra;evil"},
        ).status_code == 400

        response = client.post("/ocr", files={"file": ("scan.png", b"PNG", "image/png")})
        assert response.status_code == 200
        assert recorder.calls[-1][-2:] == ["-l", "eng+fra"]

        response = client.post(
            "/ocr",
            files={"file": ("scan.png", b"PNG", "image/png")},
            data={"lang": "fra"},
        )
        assert response.status_code == 200
        assert recorder.calls[-1][-2:] == ["-l", "fra"]

        # When only eng exists, the discovered default becomes eng.
        monkeypatch.setattr(
            capabilities.subprocess,
            "run",
            lambda cmd, **kwargs: SimpleNamespace(
                stdout="List of available languages (1):\neng\n" if "tesseract" in cmd[0] else "",
                stderr="",
                returncode=0,
            ),
        )
        assert client.get("/capabilities?refresh=true").json()["schema"]["ocr"]["default_lang"] == "eng"
        recorder.calls.clear()
        assert client.post("/ocr", files={"file": ("scan.png", b"PNG", "image/png")}).status_code == 200
        assert recorder.calls[-1][-2:] == ["-l", "eng"]


def test_tts_voice_rate_pitch(monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path]):
    install_probes(monkeypatch)

    async def streamer(cmd, media_type, *, input_bytes=None):
        streamer.cmd = list(cmd)
        return StreamingResponse(iter([b"MP3"]), media_type=media_type)

    monkeypatch.setattr(server, "stream_process", streamer)
    with TestClient(server.create_app()) as client:
        response = client.post(
            "/tts",
            json={"text": "bonjour", "voice": "fr-FR-DeniseNeural", "rate": "+10%", "pitch": "-2Hz"},
        )
        assert response.status_code == 200
        assert response.content == b"MP3"
        assert "--voice" in streamer.cmd and "fr-FR-DeniseNeural" in streamer.cmd
        assert "--rate" in streamer.cmd and "+10%" in streamer.cmd
        assert "--pitch" in streamer.cmd and "-2Hz" in streamer.cmd

        assert client.post("/tts", json={"text": "hi", "rate": "10"}).status_code == 400
        assert client.post("/tts", json={"text": "hi", "pitch": "+2"}).status_code == 400
        assert client.post("/tts", json={"text": "hi", "voice": "bad voice"}).status_code == 400


def test_image_and_nobg_optional_parameters(
    monkeypatch: pytest.MonkeyPatch, xdg_host: dict[str, Path]
):
    install_probes(monkeypatch)

    async def recorder(cmd, *, input_bytes=None, timeout=300.0, request=None):
        recorder.calls.append(list(cmd))
        for flag in ("--out", "--output"):
            if flag in cmd:
                Path(cmd[cmd.index(flag) + 1]).write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return b"", b""

    recorder.calls = []
    monkeypatch.setattr(server, "run_process", recorder)
    with TestClient(server.create_app()) as client:
        response = client.post(
            "/image/generate",
            json={
                "prompt": "a cat",
                "model": "Realistic.safetensors",
                "workflow": "portrait",
                "width": 768,
                "height": 1024,
                "steps": 25,
            },
        )
        assert response.status_code == 200
        cmd = recorder.calls[-1]
        for flag, value in (
            ("--model", "Realistic.safetensors"),
            ("--workflow", "portrait"),
            ("--width", "768"),
            ("--height", "1024"),
            ("--steps", "25"),
        ):
            assert flag in cmd and value in cmd

        assert client.post(
            "/image/generate", json={"prompt": "a cat", "width": 8}
        ).status_code == 400

        response = client.post(
            "/nobg",
            files={"file": ("photo.png", b"PNG", "image/png")},
            data={"device": "cpu"},
        )
        assert response.status_code == 200
        assert "--device" in recorder.calls[-1] and "cpu" in recorder.calls[-1]
        assert client.post(
            "/nobg",
            files={"file": ("photo.png", b"PNG", "image/png")},
            data={"device": "quantum"},
        ).status_code == 400
