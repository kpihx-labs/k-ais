"""Parsers and small helpers for PDF and video backend outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_PAGES_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_DASH_SPAN_RE = re.compile(r"-+")
_FONT_COLUMNS = ("name", "type", "encoding", "embedded", "subset", "unicode", "object_id")
_TEXT_CHARS_THRESHOLD = 50


def parse_pages_spec(pages: str | None) -> tuple[int | None, int | None]:
    """Validate a 1-based page selection like ``2`` or ``1-4``."""
    if pages is None or pages.strip() == "":
        return None, None
    match = _PAGES_RE.fullmatch(pages.strip())
    if match is None:
        raise ValueError("pages must be a positive page number or range, e.g. '2' or '1-4'")
    first = int(match.group(1))
    last = int(match.group(2) or first)
    if first < 1 or last < first:
        raise ValueError("pages must be a valid 1-based range with first <= last")
    return first, last


def parse_pdfinfo(text: str) -> dict[str, str]:
    """Parse ``pdfinfo`` key: value lines into a flat dictionary."""
    metadata: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if key:
            metadata[key] = value.strip()
    return metadata


def parse_pdffonts(text: str) -> list[dict[str, str]]:
    """Parse the ``pdffonts`` table into structured font records."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 2:
        return []
    spans = [(m.start(), m.end()) for m in _DASH_SPAN_RE.finditer(lines[1])]
    fonts: list[dict[str, str]] = []
    for line in lines[2:]:
        if len(spans) == len(_FONT_COLUMNS):
            values = [line[start:end].strip() for start, end in spans]
            values[-1] = line[spans[-1][0] :].strip()
        else:
            parts = line.split()
            values = parts[:6] + [" ".join(parts[6:])] if len(parts) >= 7 else []
        if len(values) == len(_FONT_COLUMNS) and values[0]:
            fonts.append(dict(zip(_FONT_COLUMNS, values)))
    return fonts


def classify_text(
    text: str,
    page_count: int,
    threshold: int = _TEXT_CHARS_THRESHOLD,
) -> dict[str, Any]:
    """Heuristic separating native-text, scanned and mixed PDFs."""
    chunks = text.split("\f")
    if chunks and not chunks[-1].strip():
        chunks.pop()
    per_page = [len(chunk.strip()) for chunk in chunks]
    total_chars = len(text.strip())
    if page_count <= 0 or not per_page:
        classification = "empty"
    elif all(count >= threshold for count in per_page):
        classification = "native_text"
    elif all(count < threshold for count in per_page):
        classification = "scanned"
    else:
        classification = "mixed"
    return {
        "classification": classification,
        "is_scanned": classification == "scanned",
        "threshold": threshold,
        "text_chars": total_chars,
        "chars_per_page": round(total_chars / max(1, page_count), 1),
        "per_page_chars": per_page,
    }


def parse_vtt(text: str) -> str:
    """Convert a WebVTT transcript into plain text, one cue per line."""
    cues: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("WEBVTT")
            or "-->" in stripped
            or stripped.isdigit()
            or stripped.startswith(("NOTE", "STYLE", "REGION"))
        ):
            continue
        if stripped not in seen:
            seen.add(stripped)
            cues.append(stripped)
    return "\n".join(cues).strip()


def docling_json_summary(data: Any) -> dict[str, Any]:
    """Summarize a DoclingDocument JSON without returning the full payload."""
    if not isinstance(data, dict):
        return {}
    labels: dict[str, int] = {}
    for item in data.get("texts", []) or []:
        if isinstance(item, dict):
            label = str(item.get("label", "unknown"))
            labels[label] = labels.get(label, 0) + 1
    tables = data.get("tables")
    pictures = data.get("pictures")
    return {
        "schema_name": data.get("schema_name"),
        "version": data.get("version"),
        "num_pages": data.get("num_pages"),
        "text_blocks": len(data.get("texts", []) or []),
        "labels": labels,
        "tables": len(tables) if isinstance(tables, list) else 0,
        "pictures": len(pictures) if isinstance(pictures, list) else 0,
    }


def find_docling_outputs(out_dir: Path, stem: str) -> tuple[str, dict[str, Any], list[Path]]:
    """Locate Markdown, JSON summary and referenced PNG artefacts from Docling."""
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    markdown = md_path.read_text(encoding="utf-8", errors="replace") if md_path.is_file() else ""
    summary: dict[str, Any] = {}
    if json_path.is_file():
        try:
            import json

            summary = docling_json_summary(json.loads(json_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            summary = {}
    artifacts = sorted(out_dir.glob(f"{stem}_artifacts/**/*.png"))
    if not artifacts:
        artifacts = sorted(out_dir.glob("*_artifacts/**/*.png"))
    return markdown, summary, artifacts
