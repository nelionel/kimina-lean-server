"""Append-only JSONL event log for tracer events.

One file per pool process at ${LEAN_TRACER_LOG_DIR}/<port>.jsonl
(default: /var/log/lean-tracer/<port>.jsonl).

Each row is one tactic-attempt outcome. ~200B/row at ~100/sec ≈ 17 MB/day.
DuckDB ingests these via `read_json_auto('/var/log/lean-tracer/*.jsonl')`.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from .settings import settings


def theorem_signature_hash(body: str) -> str:
    """SHA-256 of the first non-blank line of body (the theorem signature
    in Kimina's split: a `theorem|example|lemma|def ... : ...` line)."""
    for line in body.splitlines():
        if line.strip():
            return hashlib.sha256(line.encode("utf-8")).hexdigest()
    return hashlib.sha256(b"").hexdigest()


class JsonlEventLog:
    def __init__(self, log_dir: str, port: int) -> None:
        self._log_path = Path(log_dir) / f"{port}.jsonl"
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            fallback = Path("/tmp/lean-tracer")
            fallback.mkdir(parents=True, exist_ok=True)
            self._log_path = fallback / f"{port}.jsonl"
        self._lock = threading.Lock()
        self._fp = self._log_path.open("a", buffering=1)

    @property
    def path(self) -> Path:
        return self._log_path

    def emit(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            self._fp.write(line)
            self._fp.write("\n")

    def close(self) -> None:
        with self._lock:
            try:
                self._fp.close()
            except Exception:
                pass


_GLOBAL_LOG: JsonlEventLog | None = None


def get_log() -> JsonlEventLog:
    global _GLOBAL_LOG
    if _GLOBAL_LOG is None:
        log_dir = os.environ.get("LEAN_TRACER_LOG_DIR", "/var/log/lean-tracer")
        _GLOBAL_LOG = JsonlEventLog(log_dir, settings.port)
    return _GLOBAL_LOG


def new_attempt_id() -> str:
    return uuid4().hex
