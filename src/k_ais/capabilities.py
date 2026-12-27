"""Live discovery of local AI CLI backends via PATH and environment overrides.

No secrets or environment dumps leave this module: the reported capability map
contains only backend names, booleans, executable paths and sanitized versions.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping

# Preference order defines what "auto" picks in each category.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "stt": ("hex", "whisper"),
    "tts": ("edge-tts", "piper"),
    "ocr": ("tesseract", "docling"),
    "nobg": ("nobg", "bgone", "rembg"),
    "detect": ("uncanny", "lynote-ai", "houtini-ai"),
    "image": ("confyui",),
}

# Optional explicit binary overrides; checked before PATH lookup.
TOOL_ENV_KEYS: dict[str, str] = {
    "hex": "K_AIS_HEX_BIN",
    "whisper": "K_AIS_WHISPER_BIN",
    "edge-tts": "K_AIS_EDGE_TTS_BIN",
    "piper": "K_AIS_PIPER_BIN",
    "tesseract": "K_AIS_TESSERACT_BIN",
    "docling": "K_AIS_DOCLING_BIN",
    "nobg": "K_AIS_NOBG_BIN",
    "bgone": "K_AIS_BGONE_BIN",
    "rembg": "K_AIS_REMBG_BIN",
    "uncanny": "K_AIS_UNCANNY_BIN",
    "lynote-ai": "K_AIS_LYNOTE_AI_BIN",
    "houtini-ai": "K_AIS_HOUTINI_AI_BIN",
    "confyui": "K_AIS_CONFYUI_BIN",
}

# Additional system binaries used by PDF and video pipelines.
SYSTEM_TOOLS: dict[str, str] = {
    "pdftotext": "K_AIS_PDFTOTEXT_BIN",
    "pdfinfo": "K_AIS_PDFINFO_BIN",
    "pdffonts": "K_AIS_PDFFONTS_BIN",
    "pdftoppm": "K_AIS_PDFTOPPM_BIN",
    "tesseract": "K_AIS_TESSERACT_BIN",
    "docling": "K_AIS_DOCLING_BIN",
    "whisper": "K_AIS_WHISPER_BIN",
    "whisper-cli": "K_AIS_WHISPER_CLI_BIN",
    "ffmpeg": "K_AIS_FFMPEG_BIN",
    "hex": "K_AIS_HEX_BIN",
}

_VERSION_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z.-]+)?\b")
_PROBE_TIMEOUT = 3.0
# Docling's CLI imports the full model stack before printing --version.
_SLOW_PROBE_TOOLS = {"docling"}
_SLOW_PROBE_TIMEOUT = 20.0
_VERSION_CACHE: dict[tuple[str, int], str | None] = {}
_PROBE_TOKEN_COUNTER = 0


class BackendError(Exception):
    """Base class for backend selection and execution failures."""


class UnsupportedBackendError(BackendError):
    """Requested backend is not valid for the category."""


class BackendUnavailableError(BackendError):
    """Requested backend (or auto choice) is not installed."""


class BackendExecutionError(BackendError):
    """Backend subprocess failed or timed out."""


def _probe_version(path: str) -> str | None:
    """Return a sanitized version token, or None if the CLI does not expose one."""
    global _PROBE_TOKEN_COUNTER
    # Cache per (path, probe function) so slow CLIs are not re-probed twice per
    # refresh, while tests with monkeypatched probes stay isolated.
    probe = subprocess.run
    token = getattr(probe, "_k_ais_probe_token", None)
    if token is None:
        _PROBE_TOKEN_COUNTER += 1
        token = _PROBE_TOKEN_COUNTER
        try:
            setattr(probe, "_k_ais_probe_token", token)
        except (AttributeError, TypeError):
            token = id(probe)
    cache_key = (path, token)
    if cache_key in _VERSION_CACHE:
        return _VERSION_CACHE[cache_key]
    timeout = _SLOW_PROBE_TIMEOUT if Path(path).name in _SLOW_PROBE_TOOLS else _PROBE_TIMEOUT
    version: str | None = None
    for flag in ("--version", "-v", "-V", "--help"):
        try:
            result = subprocess.run(
                [path, flag],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            break
        output = f"{result.stdout}\n{result.stderr}"
        match = _VERSION_RE.search(output)
        if match:
            version = match.group(0)[:64]
            break
    _VERSION_CACHE[cache_key] = version
    return version


def _resolve_path(
    tool: str,
    env: Mapping[str, str],
    search_path: str,
    env_keys: Mapping[str, str] | None = None,
) -> str | None:
    keys = TOOL_ENV_KEYS if env_keys is None else env_keys
    override = env.get(keys[tool])
    if override:
        return override if os.path.isfile(override) and os.access(override, os.X_OK) else None
    return shutil.which(tool, path=search_path)


def _feature_flags(
    binaries: Mapping[str, dict[str, Any]],
    tools: Mapping[str, Mapping[str, dict[str, Any]]],
) -> dict[str, bool]:
    """Derive exact pipeline capabilities from the detected system binaries."""
    has = lambda name: bool(binaries[name]["available"])
    has_hex = bool(tools["stt"]["hex"]["available"])
    hex_video = has_hex and has("ffmpeg")
    docling_video = has("docling")
    return {
        "pdf_fast": has("pdftotext") and has("pdfinfo"),
        "pdf_ocr": has("pdftoppm") and has("tesseract"),
        "pdf_rich": docling_video,
        "pdf_audit": has("pdfinfo") and has("pdffonts") and has("pdftotext"),
        "video_digest": docling_video or hex_video,
        "video_keyframe_ocr": (docling_video or hex_video) and has("tesseract"),
        "video_asr": docling_video or has_hex,
        "video_hex_asr": hex_video,
        "video_docling_asr": docling_video,
    }


def scan_capabilities(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Probe all known backends fresh and build the live capability map."""
    environment = os.environ if env is None else env
    extra = [p for p in environment.get("K_AIS_EXTRA_PATH", "").split(os.pathsep) if p]
    search_path = os.pathsep.join([*extra, environment.get("PATH", "")])

    tools: dict[str, dict[str, dict[str, Any]]] = {}
    available: list[str] = []
    for category, backends in CATEGORIES.items():
        tools[category] = {}
        for backend in backends:
            path = _resolve_path(backend, environment, search_path)
            is_available = path is not None
            if is_available:
                available.append(backend)
            tools[category][backend] = {
                "available": is_available,
                "path": path,
                "version": _probe_version(path) if path else None,
            }

    binaries: dict[str, dict[str, Any]] = {}
    for name in SYSTEM_TOOLS:
        path = _resolve_path(name, environment, search_path, SYSTEM_TOOLS)
        binaries[name] = {
            "available": path is not None,
            "path": path,
            "version": _probe_version(path) if path else None,
        }

    auto = {
        category: next((b for b in backends if tools[category][b]["available"]), None)
        for category, backends in CATEGORIES.items()
    }
    return {
        "auto": auto,
        "tools": tools,
        "available": available,
        "binaries": binaries,
        "capabilities": _feature_flags(binaries, tools),
    }


class CapabilityRegistry:
    """Owns the current capability snapshot and backend resolution rules."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env
        self._snapshot: dict[str, Any] = scan_capabilities(env)

    def refresh(self) -> dict[str, Any]:
        self._snapshot = scan_capabilities(self._env)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._snapshot)

    def resolve(self, category: str, requested: str = "auto") -> str:
        if category not in CATEGORIES:
            raise UnsupportedBackendError(f"Unknown backend category: {category}")
        if requested == "auto":
            selected = self._snapshot["auto"][category]
            if selected is None:
                raise BackendUnavailableError(f"No {category} backend is available")
            return selected
        if requested not in CATEGORIES[category]:
            raise UnsupportedBackendError(f"Unsupported {category} backend: {requested}")
        if not self._snapshot["tools"][category][requested]["available"]:
            raise BackendUnavailableError(f"Backend not available: {requested}")
        return requested

    def path(self, backend: str) -> str:
        for category_backends in self._snapshot["tools"].values():
            info = category_backends.get(backend)
            if info is not None and info["available"] and info["path"]:
                return str(info["path"])
        binary = self._snapshot.get("binaries", {}).get(backend)
        if binary is not None and binary["available"] and binary["path"]:
            return str(binary["path"])
        raise BackendUnavailableError(f"Backend not available: {backend}")

    def require(self, binary: str) -> str:
        """Return the executable path for a required system binary or raise 503."""
        info = self._snapshot.get("binaries", {}).get(binary)
        if info is None or not info["available"] or not info["path"]:
            raise BackendUnavailableError(f"Backend not available: {binary}")
        return str(info["path"])
