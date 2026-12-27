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
from typing import Any, Mapping, Sequence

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

# Host-agnostic per-detector guidance; availability is always probed live.
DETECTOR_GUIDANCE: dict[str, dict[str, str]] = {
    "auto": {
        "description": "First available detector in preference order: uncanny, lynote-ai, houtini-ai.",
        "when_to_use": "Default choice when no specific detector is required.",
        "limitations": "Effective detector varies by host; speed and constraints follow the selected backend.",
        "speed_hint": "Depends on selected backend",
    },
    "uncanny": {
        "description": "Local statistical and linguistic AI-text detector.",
        "when_to_use": "Fast CI triage and high-volume screening of short-to-medium prose.",
        "limitations": "Statistical signals can be fooled by edited or domain-specific text.",
        "speed_hint": "~8ms",
    },
    "lynote-ai": {
        "description": "Local long-form AI-text detector CLI.",
        "when_to_use": "High-confidence verification of long-form literature and essays.",
        "limitations": "Requires >=80 words; reported 0% false positives on literature; needs longer text than uncanny.",
        "speed_hint": "~1-5s",
    },
    "houtini-ai": {
        "description": "Local XPU neural AI-text classifier CLI.",
        "when_to_use": "Deeper neural classification when XPU acceleration is available.",
        "limitations": "Requires the XPU neural runtime and model weights; too slow for tight CI loops.",
        "speed_hint": "~15-20s XPU",
    },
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

# Host-agnostic self-documenting guidance for every schema section. Engine
# behavior and trade-offs are described here; availability and selectable
# identifiers always come from the live probes below.
CAPABILITY_GUIDANCE: dict[str, dict[str, Any]] = {
    "stt": {
        "summary": "Local multilingual speech-to-text via hex (e.g. Orukeet) or whisper using installed models.",
        "when_to_use": (
            "Transcribe audio or video offline. Use language=auto for mixed or unknown "
            "languages, or an explicit code (en, fr, ...) when the language is known."
        ),
        "limitations": (
            "Depends on the installed model and audio quality; noise, overlapping speech "
            "and very short clips reduce accuracy. Larger models are slow on CPU."
        ),
        "speed_hint": "~1-5s for short clips on XPU/GPU; slower on CPU",
        "tips": [
            "language=auto detects the language; pass an explicit language to avoid misdetection on short or accented audio.",
            "Common containers (wav, mp3, m4a, ogg, flac, mp4) go to the local engine; 16 kHz mono WAV is the safest input.",
            "Pick an installed model from schema.models; override the default via the model field or K_AIS_HEX_MODEL.",
        ],
    },
    "tts": {
        "summary": "Neural speech synthesis via edge-tts with live-discovered multilingual and locale-native voices.",
        "when_to_use": (
            "Generate MP3 narration or dialogue. Choose *MultilingualNeural voices for "
            "mixed-language text and locale-native voices for idiomatic pronunciation."
        ),
        "limitations": (
            "edge-tts needs network access to the synthesis service and its voice catalog "
            "can change; rate/pitch are only forwarded when the CLI advertises them."
        ),
        "speed_hint": "~0.5-2s per sentence (network-bound)",
        "tips": [
            "rate and pitch map to SSML prosody as [+-]N% (e.g. +10%) and [+-]NHz (e.g. +2Hz).",
            "MultilingualNeural voices handle code-switching; locale-native voices sound more idiomatic in their language.",
            "Keep rate within +-30% and pitch within +-20Hz for natural output; pick from schema.voices / schema.popular_voices.",
        ],
    },
    "ocr": {
        "summary": "Tesseract OCR on images with discovered language packs and '+' combinations such as eng+fra.",
        "when_to_use": (
            "Extract plain text from clean printed scans, screenshots and labels. Use "
            "eng+fra for bilingual pages or a single language for faster monolingual OCR."
        ),
        "limitations": (
            "Weak on handwriting, skewed or low-contrast scans, dense columns, tables and "
            "figures. For complex PDFs use POST /pdf/extract with mode=rich (Docling)."
        ),
        "speed_hint": "~0.2-2s per page on CPU",
        "tips": [
            "Combine installed languages with '+' (e.g. eng+fra); extra packs slow recognition and can add false positives.",
            "Prefer a single language on monolingual pages for higher accuracy.",
            "For multi-column PDFs, tables or figures, use mode=rich (Docling) to preserve structure and referenced images.",
        ],
    },
    "image": {
        "summary": "Local image generation and editing via confyui (ComfyUI) with discovered checkpoints and workflows.",
        "when_to_use": (
            "Generate or edit images offline with installed checkpoints; use steps=8 for "
            "fast composition previews and steps=20 for balanced final quality."
        ),
        "limitations": (
            "Requires ComfyUI and local checkpoints; the first call may auto-start its "
            "daemon. VRAM limits resolution and concurrent calls are serialized."
        ),
        "speed_hint": "~2-10s preview (8 steps) / ~10-30s quality (20 steps) on GPU/XPU",
        "tips": [
            "steps=8 for quick previews, steps=20 for final quality; higher steps bring diminishing returns.",
            "cfg=6-8 is the usual sweet spot; lower for variety, higher for strict prompt adherence.",
            "512x512 is the native SD1.5 resolution; use 768x768 or 512x768 with architecture-compatible checkpoints.",
            "Choose an installed checkpoint from schema.models; checkpoints are architecture-specific and should match the workflow.",
            "Fix seed for reproducible variations and use a negative prompt to suppress artifacts.",
        ],
    },
    "detect": {
        "summary": "Local AI-text detection; auto picks the highest-priority installed detector (uncanny, lynote-ai, houtini-ai).",
        "when_to_use": (
            "Screen prose for AI-generated text: uncanny for fast CI triage, lynote-ai "
            "for long-form verification, houtini-ai for neural XPU classification."
        ),
        "limitations": (
            "No detector is authoritative on short, heavily edited or mixed-author text; "
            "results vary by domain and language."
        ),
        "speed_hint": "~8ms (uncanny) to ~15-20s (houtini-ai XPU)",
        "tips": [
            "lynote-ai requires >=80 words and reports 0% false positives on literature.",
            "uncanny is statistical/linguistic and runs in ~8ms, suited to fast CI triage.",
            "houtini-ai is an XPU neural classifier taking ~15-20s per call.",
        ],
    },
    "pdf": {
        "summary": "PDF extraction with fast (pdftotext), ocr (pdftoppm + tesseract) and rich (Docling) modes, plus metadata/font audit.",
        "when_to_use": (
            "Start with fast for digital text, ocr for scanned pages and rich for tables, "
            "multi-column layouts or figures; use /pdf/audit to check for a text layer."
        ),
        "limitations": (
            "fast fails on image-only PDFs; ocr loses layout; rich is heavier and shares "
            "the Docling lock with video jobs. pages applies to extraction modes, not audit."
        ),
        "speed_hint": "~0.1-1s (fast) / ~1-5s per page (ocr) / ~5-60s+ (rich)",
        "tips": [
            "Run /pdf/audit first when unsure whether a PDF has a native text layer (is_scanned heuristic).",
            "mode=rich returns markdown, tables, json_summary, image_count and archive_url with referenced PNGs (never base64).",
            "Use pages='2' or '1-4' to limit fast/ocr/rich to a page range.",
        ],
    },
    "video": {
        "summary": (
            "Async video digest with fast local hex ASR (ffmpeg + Orukeet) or the full "
            "Docling VideoPipeline + Whisper: sampled keyframes, optional Tesseract OCR and Markdown archive."
        ),
        "when_to_use": (
            "Extract Markdown, transcript and keyframe PNGs from lectures, demos or "
            "meetings; asr_engine=auto picks ultra-fast hex when available, else docling_whisper. "
            "Use sampling_mode=scene for slide-heavy videos and fixed for steady cadence."
        ),
        "limitations": (
            "hex requires hex + ffmpeg; docling_whisper requires docling (and cached Whisper weights); "
            "both need tesseract for ocr_keyframes. Docling XPU/CPU-heavy work is serialized with rich PDF extraction."
        ),
        "speed_hint": "~5-15s (hex) / ~30s-5min+ (docling_whisper)",
        "tips": [
            "POST /video/digest returns HTTP 202 with job_id and poll_url; poll GET /jobs/{job_id} until completed or failed.",
            "Jobs, results and zip archives expire after 1 hour (3600 s TTL); download the archive before expiry.",
            "Set ocr_keyframes=false to skip Tesseract when keyframes contain little text.",
            "asr_engine=auto (default) chooses hex when hex + ffmpeg are installed, else docling_whisper; see schema.asr_engine_metadata.",
            "asr_model applies only to docling_whisper; hex uses its installed/selected local model (K_AIS_HEX_MODEL override).",
        ],
    },
    "nobg": {
        "summary": "Local background removal with auto selection across semantic AI matting (nobg), Rust color unmixing (bgone) and ONNX segmentation (rembg).",
        "when_to_use": (
            "Use backend=auto by default; pick nobg for photos and soft edges, bgone "
            "for solid-color graphics and batches, rembg as a semantic fallback."
        ),
        "limitations": (
            "Quality and supported options are backend-specific; see schema.nobg.backends "
            "for each engine's limitations and live-probed supports."
        ),
        "speed_hint": "~0.2s (bgone) / ~1-5s (rembg) / ~8-15s (nobg)",
        "tips": [
            "backend=auto prefers nobg, then bgone, then rembg; the X-Backend response header names the engine that ran.",
            "Only options advertised in backends[i].supports are forwarded to the selected CLI.",
            "device=auto (the default) lets nobg pick the fastest available accelerator (XPU/CUDA) and never forces CPU; pass an explicit device only to override it.",
        ],
    },
}

# Per-mode guidance for PDF extraction and audit; keys match server modes.
PDF_MODE_GUIDANCE: dict[str, dict[str, str]] = {
    "fast": {
        "description": "pdfinfo + pdftotext native text extraction.",
        "when_to_use": "Digital-born PDFs with a selectable text layer.",
        "limitations": "Empty or garbled output on scanned PDFs; loses tables and multi-column reading order.",
        "speed_hint": "~0.1-1s",
    },
    "ocr": {
        "description": "pdftoppm at 300 DPI plus Tesseract per page using the OCR language default.",
        "when_to_use": "Scanned and image-only PDFs without a text layer.",
        "limitations": "Slow per page; loses layout, tables and figures; depends on scan contrast and language packs.",
        "speed_hint": "~1-5s per page CPU",
    },
    "rich": {
        "description": "Docling PDF-to-Markdown/JSON conversion with referenced PNGs and a zip archive.",
        "when_to_use": "Complex layouts with tables, multi-column pages, figures and structured output.",
        "limitations": "Heavier model stack; serialized with video Docling runs; returns job_id and archive_url.",
        "speed_hint": "~5-60s+",
    },
}

PDF_AUDIT_GUIDANCE: dict[str, str] = {
    "description": "pdfinfo + pdffonts + pdftotext metadata, font table and native-text vs scanned heuristic.",
    "when_to_use": "Decide between fast, ocr and rich extraction; inspect embedded fonts and page count.",
    "limitations": "Heuristic only; performs no OCR or layout reconstruction.",
    "speed_hint": "~0.2-1s",
}

ASR_ENGINE_IDS: tuple[str, ...] = ("auto", "hex", "docling_whisper")

VIDEO_ASR_ENGINE_GUIDANCE: dict[str, dict[str, str]] = {
    "auto": {
        "label": "Auto (fast hex when available, else Docling)",
        "description": (
            "Selects 'hex' when both hex and ffmpeg are installed; otherwise falls back "
            "to the full Docling VideoPipeline + Whisper ASR."
        ),
        "when_to_use": (
            "Default choice: get ultra-fast local transcription on hosts with hex, "
            "while remaining compatible with Docling-only hosts."
        ),
        "limitations": (
            "The effective engine depends on live binary availability; asr_model is "
            "only forwarded to docling_whisper."
        ),
        "speed_hint": "~5-15s (hex) / ~30s-5min+ (docling_whisper)",
    },
    "hex": {
        "label": "hex · Fast local Orukeet ASR + ffmpeg keyframes",
        "description": (
            "Extracts a 16 kHz mono WAV with ffmpeg, transcribes it locally with hex "
            "(Orukeet), samples scene or fixed-interval PNG keyframes with ffmpeg and "
            "optionally OCRs them with Tesseract into a Markdown digest and zip archive."
        ),
        "when_to_use": (
            "Fast digests of lectures, demos and screen recordings when a quick "
            "transcript plus visual keyframe overview is enough."
        ),
        "limitations": (
            "Requires hex and ffmpeg; no timestamped VTT or Whisper model choice; "
            "uses the installed/selected hex model (or K_AIS_HEX_MODEL)."
        ),
        "speed_hint": "~5-15s for a 1-minute video (ultra-fast)",
    },
    "docling_whisper": {
        "label": "Docling VideoPipeline + Whisper ASR",
        "description": (
            "Full Docling video conversion producing a timestamped VTT transcript, "
            "Whisper ASR, referenced PNG keyframes, optional Tesseract OCR and zip archive."
        ),
        "when_to_use": (
            "Timestamped transcripts, explicit asr_model selection and full "
            "Docling document structure."
        ),
        "limitations": (
            "Heavier XPU/CPU pipeline serialized with rich PDF extraction; requires "
            "docling and cached Whisper weights."
        ),
        "speed_hint": "~30s-5min+ depending on duration, sampling and ASR model",
    },
}

VIDEO_SAMPLING_GUIDANCE: dict[str, dict[str, str]] = {
    "scene": {
        "description": "Scene-change based keyframe sampling.",
        "when_to_use": "Slide decks, screencasts and videos with distinct visual transitions.",
        "limitations": "Frame count varies with scene density; mostly static videos yield few keyframes.",
        "speed_hint": "Low overhead; scales with detected scenes",
    },
    "fixed": {
        "description": "Fixed-interval keyframe sampling.",
        "when_to_use": "Continuous footage or predictable coverage at a steady cadence.",
        "limitations": "May miss brief transitions or capture near-identical frames.",
        "speed_hint": "Low overhead; predictable frame count",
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

# Speed/accuracy trade-offs by Whisper model family; native variants share them.
_ASR_FAMILY_GUIDANCE: dict[str, tuple[str, str, str, str]] = {
    "turbo": (
        "Fast large-v3-turbo Whisper checkpoint.",
        "Default for most videos; best speed/accuracy balance.",
        "Slightly less accurate than large on noisy audio; requires the turbo checkpoint.",
        "Fastest high-accuracy option (~1-2x realtime on XPU/GPU)",
    ),
    "tiny": (
        "Smallest Whisper checkpoint.",
        "Quick drafts, low-resource hosts or language checks.",
        "Lowest accuracy, especially on accented or noisy speech.",
        "Fastest, lowest accuracy",
    ),
    "base": (
        "Small Whisper checkpoint.",
        "Fast CPU drafts when tiny is too inaccurate.",
        "Lower accuracy on noisy or technical speech.",
        "Very fast, modest accuracy",
    ),
    "small": (
        "Compact multilingual Whisper checkpoint.",
        "CPU-only hosts or when turbo is not cached.",
        "More errors on technical terms and overlapping speakers than turbo/large.",
        "Fast on CPU; ~2-3x slower than turbo",
    ),
    "medium": (
        "Mid-size Whisper checkpoint.",
        "Better accuracy than small when turbo is unavailable.",
        "Noticeably slower and more memory-hungry on CPU.",
        "Moderate; slower than small/turbo",
    ),
    "large": (
        "Largest standard Whisper checkpoint.",
        "Highest accuracy for difficult audio when latency is not critical.",
        "Slowest and most memory-intensive; often little gain over turbo.",
        "Slowest, highest accuracy",
    ),
}

def _build_asr_model_guidance() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for model_id in ASR_MODEL_IDS:
        family = model_id.removesuffix("_native").removeprefix("whisper_")
        description, when_to_use, limitations, speed_hint = _ASR_FAMILY_GUIDANCE[family]
        native_note = " Uses the native Whisper checkpoint format." if model_id.endswith("_native") else ""
        result[model_id] = {
            "description": description + native_note,
            "when_to_use": when_to_use,
            "limitations": limitations,
            "speed_hint": speed_hint,
        }
    return result


ASR_MODEL_GUIDANCE: dict[str, dict[str, str]] = _build_asr_model_guidance()


def _guidance(section: str) -> dict[str, Any]:
    """Return an independent copy of a section's static guidance block."""
    return copy.deepcopy(CAPABILITY_GUIDANCE[section])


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
        "guidance": _guidance("stt"),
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
        "guidance": _guidance("tts"),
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
        "guidance": _guidance("ocr"),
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
        "guidance": _guidance("image"),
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
        backends.append({"id": "auto", "label": "Auto", **DETECTOR_GUIDANCE["auto"]})
    for name in installed:
        label = DETECTOR_METADATA[name][0]
        info = DETECTOR_GUIDANCE[name]
        backends.append(
            {
                "id": name,
                "label": label,
                "description": info["description"],
                "when_to_use": info["when_to_use"],
                "limitations": info["limitations"],
                "speed_hint": info["speed_hint"],
            }
        )
    return {
        "guidance": _guidance("detect"),
        "backends": backends,
        "default_backend": "auto" if installed else None,
    }


def _pdf_schema(flags: Mapping[str, Any]) -> dict[str, Any]:
    modes = [
        mode
        for mode, flag in (("fast", "pdf_fast"), ("ocr", "pdf_ocr"), ("rich", "pdf_rich"))
        if flags.get(flag)
    ]
    audit = bool(flags.get("pdf_audit"))
    return {
        "guidance": _guidance("pdf"),
        "extract_modes": modes,
        "mode_metadata": {mode: copy.deepcopy(PDF_MODE_GUIDANCE[mode]) for mode in modes},
        "audit": audit,
        "audit_metadata": copy.deepcopy(PDF_AUDIT_GUIDANCE) if audit else {},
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
    hex_ready = bool(flags.get("video_hex_asr"))
    docling_ready = bool(flags.get("video_docling_asr"))
    availability = {
        "hex": hex_ready,
        "docling_whisper": docling_ready,
    }
    engines = [
        engine
        for engine in ASR_ENGINE_IDS
        if engine == "auto" or availability.get(engine, False)
    ]
    engine_metadata = {
        engine: {**copy.deepcopy(VIDEO_ASR_ENGINE_GUIDANCE[engine]), "available": availability.get(engine, True)}
        for engine in ASR_ENGINE_IDS
    }
    return {
        "guidance": _guidance("video"),
        "asr_engines": engines,
        "asr_engine_metadata": engine_metadata,
        "default_asr_engine": "auto",
        "asr_models": discovered,
        "asr_model_metadata": copy.deepcopy(ASR_MODEL_GUIDANCE),
        "default_asr_model": default_model,
        "sampling_modes": ["scene", "fixed"],
        "sampling_mode_metadata": copy.deepcopy(VIDEO_SAMPLING_GUIDANCE),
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


def _order_devices(devices: Sequence[str]) -> list[str]:
    """Put 'auto' first, then accelerators before CPU, preserving discovered members."""
    priority = ("auto", "xpu", "cuda", "cpu")
    ordered = [d for d in priority if d in devices]
    ordered.extend(d for d in devices if d not in ordered)
    return ordered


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
        devices = _order_devices(devices)
    else:
        devices = ["auto", "xpu", "cuda", "cpu"]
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
        "guidance": _guidance("nobg"),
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
