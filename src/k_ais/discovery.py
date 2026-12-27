"""Live discovery of structured capability options from local CLIs and XDG dirs.

The returned schema contains only option identifiers, labels and safe numeric
ranges — never filesystem paths, environment dumps or secrets. All probes are
short-lived, run without a shell, and are cached briefly by OptionsCache.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from k_ais import capabilities

_OPTIONS_TTL = 30.0
_PROBE_TIMEOUT = 3.0

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+@-]{1,120}$")
_OCR_LANG_RE = re.compile(r"^[a-z0-9_+]+$")
_VOICE_ID_RE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]+)+Neural$")
_DEFAULT_INT_RE = r"--{flag}\b[^\n\[]*\[default:\s*(\d+)"
_DEVICE_LIST_RE = re.compile(r"Force device:\s*([a-z,\s]+)", re.IGNORECASE)

DEFAULT_EDGE_VOICE = "en-US-EmmaMultilingualNeural"
DEFAULT_OCR_LANG = "eng+fra"

# Curated popular edge-tts voices used when the live voice list is unavailable
# and to highlight a compact subset of the dynamic list.
CURATED_VOICES: tuple[tuple[str, str], ...] = (
    ("fr-FR-DeniseNeural", "Female"),
    ("fr-FR-HenriNeural", "Male"),
    ("fr-FR-EloiseNeural", "Female"),
    ("fr-CA-SylvieNeural", "Female"),
    ("fr-CA-JeanNeural", "Male"),
    ("fr-BE-CharlineNeural", "Female"),
    ("fr-CH-ArianeNeural", "Female"),
    ("en-US-EmmaMultilingualNeural", "Female"),
    ("en-US-EmmaNeural", "Female"),
    ("en-US-GuyNeural", "Male"),
    ("en-US-AriaNeural", "Female"),
    ("en-US-JennyNeural", "Female"),
    ("en-GB-SoniaNeural", "Female"),
    ("en-GB-RyanNeural", "Male"),
    ("en-AU-NatashaNeural", "Female"),
    ("es-ES-ElviraNeural", "Female"),
    ("es-ES-AlvaroNeural", "Male"),
    ("es-MX-DaliaNeural", "Female"),
    ("de-DE-KatjaNeural", "Female"),
    ("de-DE-ConradNeural", "Male"),
    ("de-AT-IngridNeural", "Female"),
    ("de-CH-LeniNeural", "Female"),
    ("it-IT-ElsaNeural", "Female"),
    ("it-IT-DiegoNeural", "Male"),
    ("pt-BR-FranciscaNeural", "Female"),
    ("pt-PT-RaquelNeural", "Female"),
    ("nl-NL-ColetteNeural", "Female"),
    ("nl-BE-DenaNeural", "Female"),
    ("ru-RU-SvetlanaNeural", "Female"),
    ("ja-JP-NanamiNeural", "Female"),
    ("ko-KR-SunHiNeural", "Female"),
    ("zh-CN-XiaoxiaoNeural", "Female"),
    ("zh-CN-YunxiNeural", "Male"),
    ("ar-SA-ZariyahNeural", "Female"),
    ("hi-IN-SwaraNeural", "Female"),
)
CURATED_VOICE_IDS: frozenset[str] = frozenset(voice_id for voice_id, _ in CURATED_VOICES)

DETECTOR_METADATA: dict[str, tuple[str, str]] = {
    "uncanny": ("Uncanny", "Local statistical and linguistic AI-text detector"),
    "lynote-ai": ("Lynote AI", "Local AI-text detector CLI"),
    "houtini-ai": ("Houtini AI", "Local AI-text detector CLI"),
}

# Host-agnostic guidance for known background-removal backends. Availability and
# supported parameters are always probed live from the host CLIs, never assumed.
NOBG_BACKEND_METADATA: dict[str, dict[str, str]] = {
    "nobg": {
        "label": "nobg · FeyNobg Semantic Matting (AI)",
        "description": (
            "Semantic alpha matting with a fine-tuned BiRefNet model: recognizes the "
            "subject first, then estimates transparency around its silhouette."
        ),
        "when_to_use": (
            "Photos, gradients, interior fills, anti-aliased edges, hair, logos and "
            "illustrations where foreground colors match the background."
        ),
        "limitations": (
            "Slower on CPU; requires PyTorch and downloads a ~200 MB model on first "
            "use; output is not fully deterministic across devices."
        ),
        "speed_hint": "~8-15s XPU / slower CPU",
    },
    "bgone": {
        "label": "bgone · Fast Color Unmixing (Rust CPU)",
        "description": (
            "Deterministic least-squares color unmixing that separates a uniform "
            "background color from the foreground; no ML model and no GPU required."
        ),
        "when_to_use": (
            "Uniform solid-color backgrounds with flat icons, simple logos or graphics "
            "whose foreground contains no background-colored pixels, especially in batches."
        ),
        "limitations": (
            "Removes matching interior foreground colors; chromatic fringing on "
            "anti-aliased edges; fails on gradients, textures and photographic backgrounds."
        ),
        "speed_hint": "~0.2s CPU",
    },
    "rembg": {
        "label": "rembg · ONNX Semantic Segmentation",
        "description": (
            "ONNX Runtime semantic segmentation with selectable pretrained models "
            "(e.g. u2net, isnet-anime) via the rembg CLI."
        ),
        "when_to_use": (
            "Fallback semantic matting when nobg is absent and an ONNX model is installed."
        ),
        "limitations": (
            "Quality depends heavily on the chosen model; may retain near-background "
            "interior fills or produce artifacts on line-art logos; downloads model weights."
        ),
        "speed_hint": "~1-5s CPU / faster with GPU",
    },
}

# Request parameter -> CLI long flag, probed against each backend's live --help.
_NOBG_PARAM_FLAGS: dict[str, str] = {
    "device": "--device",
    "model": "--model",
    "bg_color": "--bg",
    "fg_color": "--fg",
    "bg_threshold": "--bg-threshold",
    "fg_threshold": "--fg-threshold",
    "strict": "--strict",
    "trim": "--trim",
    "alpha": "--alpha",
}

# Conservative fallback used only when a backend's --help output cannot be parsed.
_NOBG_DEFAULT_SUPPORTS: dict[str, dict[str, bool]] = {
    "nobg": {"device": True},
    "bgone": {
        "bg_color": True,
        "fg_color": True,
        "bg_threshold": True,
        "fg_threshold": True,
        "strict": True,
        "trim": True,
    },
    "rembg": {"model": True, "alpha": True},
}

# Known Docling Whisper ASR enum values, populated from checkpoint file stems.
ASR_MODEL_IDS: tuple[str, ...] = (
    "whisper_turbo",
    "whisper_tiny",
    "whisper_base",
    "whisper_small",
    "whisper_medium",
    "whisper_large",
    "whisper_turbo_native",
    "whisper_tiny_native",
    "whisper_base_native",
    "whisper_small_native",
    "whisper_medium_native",
    "whisper_large_native",
)

_WHISPER_FILE_MAP: dict[str, str] = {
    "tiny": "whisper_tiny",
    "tiny.en": "whisper_tiny",
    "base": "whisper_base",
    "base.en": "whisper_base",
    "small": "whisper_small",
    "small.en": "whisper_small",
    "medium": "whisper_medium",
    "medium.en": "whisper_medium",
    "large": "whisper_large",
    "large-v1": "whisper_large",
    "large-v2": "whisper_large",
    "large-v3": "whisper_large",
    "large-v3-turbo": "whisper_turbo",
    "turbo": "whisper_turbo",
}


def _clean(text: str) -> str:
    return " ".join(str(text).split())[:120]


def _safe_token(text: str) -> str | None:
    value = _clean(text)
    return value if _SAFE_TOKEN_RE.fullmatch(value) else None


def _probe(cmd: list[str], timeout: float = _PROBE_TIMEOUT) -> str:
    """Return sanitized stdout/stderr for a short CLI probe, or '' on failure."""
    try:
        result = capabilities.subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return ""
    return f"{result.stdout}\n{result.stderr}".strip()


def _is_help(text: str) -> bool:
    """True when a probe returned actual CLI help text (not just a version line)."""
    lowered = text.lower()
    return bool(text) and ("usage:" in lowered or "options:" in lowered)


def _search_path(environment: Mapping[str, str]) -> str:
    extra = [p for p in environment.get("K_AIS_EXTRA_PATH", "").split(os.pathsep) if p]
    return os.pathsep.join([*extra, environment.get("PATH", "")])


def _path_for(
    tool: str,
    environment: Mapping[str, str],
    search_path: str,
    env_keys: Mapping[str, str] | None = None,
) -> str | None:
    return capabilities._resolve_path(tool, environment, search_path, env_keys)


def _xdg_dirs(environment: Mapping[str, str], xdg_key: str, home_suffix: str) -> list[Path]:
    """Resolve an XDG base directory with a home fallback, without hardcoded paths."""
    raw = environment.get(xdg_key)
    if raw:
        return [Path(raw).expanduser()]
    home = environment.get("HOME")
    return [Path(home) / home_suffix if home else Path.home() / home_suffix]


def _existing_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    try:
        if not root.is_dir():
            return []
        return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
    except OSError:
        return []


def _default_int(help_text: str, flag: str, fallback: int) -> int:
    match = re.search(_DEFAULT_INT_RE.format(flag=re.escape(flag)), help_text, re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            pass
    return fallback


def _stt_schema(
    environment: Mapping[str, str],
    search_path: str,
    tools: Mapping[str, Any],
) -> dict[str, Any]:
    engines = [b for b in capabilities.CATEGORIES["stt"] if tools["stt"][b]["available"]]
    schema: dict[str, Any] = {
        "engines": engines,
        "models": [],
        "default_model": None,
        "languages": [],
        "supports": {"model": False, "language": False},
        "source": None,
    }
    info = tools["stt"].get("hex")
    if not info or not info["available"] or not info["path"]:
        return schema
    schema["languages"] = ["auto", "en", "fr"]
    schema["supports"] = {"model": True, "language": True}

    path = str(info["path"])
    help_text = _probe([path, "transcribe", "--help"])
    # Only disable a flag when real help text explicitly omits it.
    if _is_help(help_text):
        schema["supports"]["model"] = "--model" in help_text
        schema["supports"]["language"] = "--language" in help_text

    languages: set[str] = {"auto", "en", "fr"}
    models: list[dict[str, Any]] = []
    selected: str | None = None
    raw = _probe([path, "model", "list", "--json"])
    if raw.lstrip().startswith("{"):
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {}
        if isinstance(payload, dict) and isinstance(payload.get("models"), list):
            for entry in payload["models"]:
                if not isinstance(entry, dict):
                    continue
                model_id = _safe_token(str(entry.get("id", "")))
                if not model_id or not entry.get("installed"):
                    continue
                label = _clean(str(entry.get("name") or model_id))
                is_selected = bool(entry.get("selected"))
                models.append(
                    {
                        "id": model_id,
                        "label": label,
                        "installed": True,
                        "selected": is_selected,
                    }
                )
                if is_selected:
                    selected = model_id
                for lang in entry.get("languages", []):
                    token = _safe_token(str(lang))
                    if token:
                        languages.add(token.lower())
            if models:
                schema["source"] = "hex model list --json"

    # Also scan XDG data dirs for locally installed GGUF/bin transcription models.
    file_models: list[str] = []
    for base in _xdg_dirs(environment, "XDG_DATA_HOME", ".local/share"):
        model_dir = base / "hex" / "models"
        for item in _existing_files(model_dir, (".gguf", ".bin")):
            lower = item.name.lower()
            if "vad" in lower or "silero" in lower:
                continue
            stem = _safe_token(item.stem)
            if stem:
                file_models.append(stem)
    known = {m["id"] for m in models}
    for stem in sorted(set(file_models)):
        # A quantized filename (e.g. orukeet-Q8_0) usually belongs to an
        # already-listed model id (orukeet); avoid offering duplicate choices.
        if any(
            stem == mid or stem.startswith(f"{mid}-") or mid.startswith(f"{stem}-")
            for mid in known
        ):
            continue
        models.append({"id": stem, "label": stem, "installed": True, "selected": False})
        known.add(stem)
        schema["source"] = schema["source"] or "hex models directory"

    schema["models"] = models
    schema["default_model"] = environment.get("K_AIS_HEX_MODEL") or selected or (
        models[0]["id"] if models else None
    )
    schema["languages"] = sorted(languages)
    return schema


def _tts_schema(
    environment: Mapping[str, str],
    search_path: str,
    tools: Mapping[str, Any],
) -> dict[str, Any]:
    info = tools["tts"].get("edge-tts", {})
    edge_available = bool(info.get("available") and info.get("path"))
    help_text = _probe([info["path"], "--help"]) if edge_available else ""
    parsed_help = _is_help(help_text)
    supports = {
        "voice": edge_available,
        "rate": edge_available and (("--rate" in help_text) if parsed_help else True),
        "pitch": edge_available and (("--pitch" in help_text) if parsed_help else True),
    }
    voices: list[dict[str, Any]] = []
    source = "curated"
    if info.get("available") and info.get("path"):
        raw = _probe([info["path"], "--list-voices"], timeout=5.0)
        for line in raw.splitlines():
            columns = line.split()
            if len(columns) < 2:
                continue
            voice_id, gender = columns[0], columns[1]
            if not _VOICE_ID_RE.fullmatch(voice_id) or gender not in ("Female", "Male"):
                continue
            locale = "-".join(voice_id.split("-")[:2])
            voices.append(
                {
                    "id": voice_id,
                    "label": f"{voice_id} ({gender}, {locale})",
                    "gender": gender,
                    "locale": locale,
                }
            )
        if voices:
            source = "edge-tts --list-voices"
    if not voices:
        voices = [
            {
                "id": voice_id,
                "label": f"{voice_id} ({gender}, {'-'.join(voice_id.split('-')[:2])})",
                "gender": gender,
                "locale": "-".join(voice_id.split("-")[:2]),
            }
            for voice_id, gender in CURATED_VOICES
        ]
    popular = [v["id"] for v in voices if v["id"] in CURATED_VOICE_IDS]
    return {
        "voices": voices,
        "popular_voices": popular,
        "locales": sorted({v["locale"] for v in voices}),
        "default_voice": environment.get("K_AIS_EDGE_VOICE") or DEFAULT_EDGE_VOICE,
        "rate": {"min": -100, "max": 100, "default": "+0%", "unit": "%", "format": "[+-]N%"},
        "pitch": {"min": -100, "max": 100, "default": "+0Hz", "unit": "Hz", "format": "[+-]NHz"},
        "supports": supports,
        "source": source,
    }


def _ocr_schema(
    environment: Mapping[str, str],
    search_path: str,
    tools: Mapping[str, Any],
) -> dict[str, Any]:
    info = tools["ocr"].get("tesseract", {})
    languages: list[str] = []
    if info.get("available") and info.get("path"):
        raw = _probe([info["path"], "--list-langs"])
        for line in raw.splitlines():
            token = line.strip()
            if token == "osd" or token == "equ":
                continue
            if _OCR_LANG_RE.fullmatch(token):
                languages.append(token)
        languages = sorted(set(languages))
    combos = ["eng+fra"] if "eng" in languages and "fra" in languages else []
    default_lang = (
        "eng+fra"
        if combos
        else ("+".join(languages[:2]) if languages else DEFAULT_OCR_LANG)
    )
    return {
        "languages": languages,
        "combos": combos,
        "default_lang": default_lang,
        "pattern": "^[a-z0-9_+]+$",
        "source": "tesseract --list-langs" if languages else None,
    }


def _image_schema(
    environment: Mapping[str, str],
    search_path: str,
    tools: Mapping[str, Any],
) -> dict[str, Any]:
    info = tools["image"].get("confyui", {})
    available = bool(info.get("available") and info.get("path"))
    help_text = _probe([info["path"], "generate", "--help"]) if available else ""
    if available and not help_text:
        help_text = _probe([info["path"], "--help"])
    flags = ("model", "workflow", "width", "height", "steps", "cfg", "seed", "sampler", "scheduler")
    parsed_help = _is_help(help_text)
    supports = {
        flag: available and ((f"--{flag}" in help_text) if parsed_help else True)
        for flag in flags
    }
    width = _default_int(help_text, "width", 512)
    height = _default_int(help_text, "height", 512)
    steps = _default_int(help_text, "steps", 20)

    roots: list[Path] = []
    for key in ("K_AIS_CONFYUI_DIR", "CONFYUI_DIR"):
        value = environment.get(key)
        if value:
            roots.append(Path(value).expanduser())
    for base in _xdg_dirs(environment, "XDG_DATA_HOME", ".local/share"):
        roots.append(base / "confyui" / "ComfyUI")

    models: set[str] = set()
    workflows: set[str] = set()
    for root in roots:
        for item in _existing_files(root / "models" / "checkpoints", (".safetensors", ".ckpt", ".pt")):
            name = _safe_token(item.name)
            if name:
                models.add(name)
        for wf_dir in (root / "models" / "workflows", root / "workflows"):
            for item in _existing_files(wf_dir, (".json",)):
                name = _safe_token(item.stem)
                if name:
                    workflows.add(name)

    model_list = sorted(models)
    configured_default = environment.get("CONFYUI_DEFAULT_CKPT")
    default_model = (
        configured_default
        if configured_default in model_list
        else (model_list[0] if model_list else None)
    )
    sizes: list[dict[str, Any]] = []
    if available:
        for sw, sh in (
            (width, height),
            (max(256, width * 2), max(256, height * 2)),
            (max(256, width * 2), height),
            (width, max(256, height * 2)),
        ):
            entry = {"width": sw, "height": sh, "label": f"{sw}x{sh}"}
            if entry not in sizes:
                sizes.append(entry)

    return {
        "models": model_list,
        "default_model": default_model,
        "workflows": sorted(workflows),
        "sizes": sizes,
        "steps": {"min": 1, "max": 100, "default": steps},
        "supports": supports,
        "source": "confyui --help / models dir" if available else None,
    }


def _detect_schema(tools: Mapping[str, Any]) -> dict[str, Any]:
    installed = [b for b in capabilities.CATEGORIES["detect"] if tools["detect"][b]["available"]]
    backends: list[dict[str, str]] = []
    if installed:
        backends.append(
            {"id": "auto", "label": "Auto", "description": "First available detector"}
        )
    for name in installed:
        label, description = DETECTOR_METADATA[name]
        backends.append({"id": name, "label": label, "description": description})
    return {"backends": backends, "default_backend": "auto" if installed else None}


def _pdf_schema(flags: Mapping[str, Any]) -> dict[str, Any]:
    modes = [
        mode
        for mode, flag in (("fast", "pdf_fast"), ("ocr", "pdf_ocr"), ("rich", "pdf_rich"))
        if flags.get(flag)
    ]
    return {
        "extract_modes": modes,
        "audit": bool(flags.get("pdf_audit")),
        "pages_pattern": "^[0-9]+(-[0-9]+)?$",
    }


def _video_schema(environment: Mapping[str, str], flags: Mapping[str, Any]) -> dict[str, Any]:
    files: list[Path] = []
    for base in _xdg_dirs(environment, "XDG_DATA_HOME", ".local/share"):
        files.extend(_existing_files(base / "whisper" / "models" / "pytorch", (".pt",)))
    for base in _xdg_dirs(environment, "XDG_CACHE_HOME", ".cache"):
        files.extend(_existing_files(base / "whisper", (".pt",)))

    discovered: list[str] = []
    for item in files:
        stem = item.stem.lower()
        mapped = _WHISPER_FILE_MAP.get(stem)
        if mapped is None:
            for key, value in _WHISPER_FILE_MAP.items():
                if stem.endswith(f"-{key}") or stem == key:
                    mapped = value
                    break
        if mapped:
            for candidate in (mapped, f"{mapped}_native"):
                if candidate in ASR_MODEL_IDS and candidate not in discovered:
                    discovered.append(candidate)
    default_model = discovered[0] if discovered else ("whisper_turbo" if flags.get("video_asr") else None)
    return {
        "asr_models": discovered,
        "default_asr_model": default_model,
        "sampling_modes": ["scene", "fixed"],
        "ocr_keyframes": bool(flags.get("video_keyframe_ocr")),
        "source": "whisper model cache" if discovered else None,
    }


def _flag_present(help_text: str, flag: str) -> bool:
    """True when the exact long flag appears (not a longer flag sharing its prefix)."""
    return bool(re.search(re.escape(flag) + r"(?![\w-])", help_text))


def _nobg_backend_help(backend: str, path: str) -> str:
    """Probe the live help text for a background-removal CLI."""
    if backend == "nobg":
        return _probe([path, "remove", "--help"])
    if backend == "bgone":
        return _probe([path, "--help"])
    if backend == "rembg":
        return _probe([path, "i", "--help"]) or _probe([path, "--help"])
    return _probe([path, "--help"])


def _nobg_backend_supports(
    backend: str,
    help_text: str,
    parsed_help: bool,
    available: bool,
) -> dict[str, bool]:
    if not available:
        return {param: False for param in _NOBG_PARAM_FLAGS}
    if parsed_help:
        return {
            param: _flag_present(help_text, flag)
            for param, flag in _NOBG_PARAM_FLAGS.items()
        }
    defaults = _NOBG_DEFAULT_SUPPORTS.get(backend, {})
    return {param: bool(defaults.get(param, False)) for param in _NOBG_PARAM_FLAGS}


def _nobg_schema(
    environment: Mapping[str, str],
    search_path: str,
    tools: Mapping[str, Any],
) -> dict[str, Any]:
    info = tools["nobg"].get("nobg", {})
    available = bool(info.get("available") and info.get("path"))
    help_text = _probe([info["path"], "remove", "--help"]) if available else ""
    devices = ["auto"]
    parsed_help = _is_help(help_text)
    if parsed_help:
        match = _DEVICE_LIST_RE.search(help_text)
        if match:
            for part in match.group(1).split(","):
                device = _safe_token(part.strip().lower())
                if device and device not in devices:
                    devices.append(device)
    else:
        devices = ["auto", "cpu", "cuda", "xpu"]
    supports_model = _flag_present(help_text, "--model") if parsed_help else False
    models: list[str] = []
    if supports_model:
        roots: list[Path] = []
        for base in _xdg_dirs(environment, "XDG_CACHE_HOME", ".cache"):
            roots.append(base / "nobg")
        for base in _xdg_dirs(environment, "XDG_DATA_HOME", ".local/share"):
            roots.append(base / "nobg")
        for root in roots:
            for item in _existing_files(root, (".onnx", ".pt", ".pth", ".safetensors")):
                token = _safe_token(item.name)
                if token and token not in models:
                    models.append(token)
        models.sort()

    # Discover every background-removal backend and its live CLI flags.
    backend_entries: list[dict[str, Any]] = []
    for backend in capabilities.CATEGORIES["nobg"]:
        entry = tools["nobg"].get(backend, {})
        present = bool(entry.get("available") and entry.get("path"))
        if not present:
            backend_help = ""
        elif backend == "nobg":
            backend_help = help_text  # already probed above
        else:
            backend_help = _nobg_backend_help(backend, str(entry["path"]))
        metadata = NOBG_BACKEND_METADATA.get(backend, {})
        backend_entries.append(
            {
                "id": backend,
                "label": metadata.get("label", backend),
                "description": metadata.get("description", "Background removal backend"),
                "when_to_use": metadata.get("when_to_use", "See backend documentation"),
                "limitations": metadata.get("limitations", "Backend-dependent"),
                "speed_hint": metadata.get("speed_hint", "Hardware-dependent"),
                "available": present,
                "supports": _nobg_backend_supports(
                    backend, backend_help, _is_help(backend_help), present
                ),
            }
        )
    installed = any(entry["available"] for entry in backend_entries)
    auto_entry = {
        "id": "auto",
        "label": "Auto (first available backend)",
        "description": "Selects the highest-priority installed background-removal backend.",
        "when_to_use": "Default choice when no specific engine is required.",
        "limitations": "The effective backend varies by host depending on installed binaries.",
        "speed_hint": "Depends on selected backend",
        "available": installed,
        "supports": {
            param: any(entry["supports"].get(param, False) for entry in backend_entries)
            for param in _NOBG_PARAM_FLAGS
        },
    }

    return {
        "devices": devices if available else [],
        "default_device": "auto" if available else None,
        "models": models,
        "supports": {
            "device": ("--device" in help_text) if parsed_help else available,
            "model": supports_model and available,
        },
        "source": "nobg remove --help" if parsed_help else None,
        "backends": [auto_entry, *backend_entries],
        "default_backend": "auto",
    }


def scan_options(
    environment: Mapping[str, str] | None = None,
    *,
    snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover structured option schemas for every capability category."""
    env = os.environ if environment is None else environment
    caps = capabilities.scan_capabilities(env) if snapshot is None else snapshot
    tools = caps["tools"]
    flags = caps["capabilities"]
    search_path = _search_path(env)
    return {
        "stt": _stt_schema(env, search_path, tools),
        "tts": _tts_schema(env, search_path, tools),
        "ocr": _ocr_schema(env, search_path, tools),
        "image": _image_schema(env, search_path, tools),
        "detect": _detect_schema(tools),
        "pdf": _pdf_schema(flags),
        "video": _video_schema(env, flags),
        "nobg": _nobg_schema(env, search_path, tools),
    }


class OptionsCache:
    """Briefly caches live option discovery; refresh=True bypasses the cache."""

    def __init__(
        self,
        environment: Mapping[str, str] | None = None,
        *,
        ttl: float = _OPTIONS_TTL,
    ) -> None:
        self._env = environment
        self._ttl = ttl
        self._lock = threading.Lock()
        self._value: dict[str, Any] | None = None
        self._at = 0.0

    def get(self, *, refresh: bool = False, snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if refresh or self._value is None or (now - self._at) >= self._ttl:
                self._value = scan_options(self._env, snapshot=snapshot)
                self._at = now
            return copy.deepcopy(self._value)

    def invalidate(self) -> None:
        with self._lock:
            self._value = None
            self._at = 0.0
