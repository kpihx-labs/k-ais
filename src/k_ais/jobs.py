"""Lightweight filesystem-backed job store with automatic TTL cleanup.

Jobs and their artefacts live under a dedicated temporary directory (default
``/var/tmp/k-ais-jobs``, override with ``K_AIS_JOB_DIR``). No database or
external service is required; each job is a directory holding a JSON state
file, the uploaded input, the extracted artefacts and an optional zip archive.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_JOB_DIR = "/var/tmp/k-ais-jobs"
DEFAULT_TTL_SECONDS = 3600.0
_JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")


class JobNotFoundError(LookupError):
    """No job exists for the requested identifier."""


class JobStore:
    """Persists job metadata and artefacts under ``root`` with TTL expiry."""

    def __init__(self, root: str | Path | None = None, ttl: float | None = None) -> None:
        self.root = Path(root or os.environ.get("K_AIS_JOB_DIR", DEFAULT_JOB_DIR))
        self.ttl = (
            float(os.environ.get("K_AIS_JOB_TTL", DEFAULT_TTL_SECONDS)) if ttl is None else ttl
        )
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.fullmatch(job_id):
            raise JobNotFoundError("Invalid job id")
        return self.root / job_id

    def _state_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def cleanup(self) -> int:
        """Remove job directories older than ``ttl`` seconds; return count removed."""
        now = time.time()
        removed = 0
        if not self.root.is_dir():
            return removed
        for entry in self.root.iterdir():
            if not entry.is_dir() or not _JOB_ID_RE.fullmatch(entry.name):
                continue
            state = entry / "job.json"
            created_at = now
            if state.is_file():
                try:
                    created_at = float(json.loads(state.read_text(encoding="utf-8")).get("created_at", now))
                except (OSError, ValueError, TypeError):
                    created_at = entry.stat().st_mtime
            else:
                created_at = entry.stat().st_mtime
            if now - created_at >= self.ttl:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    def create(self, kind: str) -> dict[str, Any]:
        """Create a new queued job and its working directory."""
        self.cleanup()
        from uuid import uuid4

        job_id = uuid4().hex[:16]
        directory = self.root / job_id
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        now = time.time()
        record: dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": "queued",
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_s": 0.0,
            "result": {},
        }
        self._write(job_id, record)
        return record

    def _write(self, job_id: str, record: dict[str, Any]) -> None:
        path = self._state_path(job_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def get(self, job_id: str) -> dict[str, Any] | None:
        self.cleanup()
        try:
            path = self._state_path(job_id)
        except JobNotFoundError:
            return None
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        record = self.get(job_id)
        if record is None:
            raise JobNotFoundError(job_id)
        record.update(fields)
        record["updated_at"] = time.time()
        if record["started_at"] is not None:
            end = record.get("finished_at") or record["updated_at"]
            record["elapsed_s"] = round(max(0.0, end - float(record["started_at"])), 3)
        self._write(job_id, record)
        return record

    def workdir(self, job_id: str) -> Path:
        return self._job_dir(job_id)

    def delete(self, job_id: str) -> bool:
        """Remove a job directory and its state; return True if it existed."""
        try:
            directory = self._job_dir(job_id)
        except JobNotFoundError:
            return False
        if not directory.is_dir():
            return False
        shutil.rmtree(directory, ignore_errors=True)
        return True

    def archive_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "archive.zip"

    @staticmethod
    def make_archive(archive: Path, files: list[tuple[Path, str]]) -> Path:
        """Package selected files into a zip archive using relative arcnames."""
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path, arcname in files:
                if path.is_file():
                    zf.write(path, arcname=arcname)
        tmp.replace(archive)
        return archive
