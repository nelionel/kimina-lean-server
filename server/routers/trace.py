"""Read-only tracer query endpoints.

These let external agents (the worktree subagents in the parallel grid) probe
the cache and recent activity without going through the heavy /api/check path.

Endpoints:
  GET /trace/snippet/{hash}                          -> cached ReplResponse for that snippet_hash, 404 if miss
  GET /trace/stats                                   -> cache hit/miss counts + log path
  GET /trace/log_path                                -> path of the JSONL event log for this pool
  GET /trace/saturation/{pool}                       -> queue depth + recent latency percentiles
  GET /trace/theorem/{theorem_signature_hash}/attempts?limit=50
                                                     -> recent attempts for a theorem hash, oldest first
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import cast

from fastapi import APIRouter, HTTPException, Request

from ..cache import get_cache
from ..event_log import get_log
from ..manager import Manager
from ..settings import settings

router = APIRouter()


def _get_manager(request: Request) -> Manager:
    """Dependency: retrieve the REPL manager from app state."""
    return cast(Manager, request.app.state.manager)


def _log_path_for_pool(pool: int) -> Path:
    log_dir = os.environ.get("LEAN_TRACER_LOG_DIR", "/var/log/lean-tracer")
    return Path(log_dir) / f"{pool}.jsonl"


def _tail_lines(path: Path, n: int) -> list[str]:
    """Return up to the last n lines of a text file without loading it whole.

    Reads backwards in chunks. Tolerates partial trailing newline.
    """
    if not path.exists():
        return []
    chunk_size = 65536
    lines: list[bytes] = []
    with path.open("rb") as fp:
        fp.seek(0, os.SEEK_END)
        end = fp.tell()
        buf = b""
        pos = end
        while pos > 0 and len(lines) <= n:
            read = min(chunk_size, pos)
            pos -= read
            fp.seek(pos)
            chunk = fp.read(read)
            buf = chunk + buf
            parts = buf.split(b"\n")
            # Keep the first piece in buf (it might be a partial line continued in earlier chunks).
            buf = parts[0]
            # Newer lines are at the end; collect them in reverse.
            for piece in reversed(parts[1:]):
                if piece:
                    lines.append(piece)
                if len(lines) >= n:
                    break
        if pos == 0 and buf:
            lines.append(buf)
    # Reverse so they are in chronological (file) order, then take the last n.
    lines.reverse()
    decoded = [line.decode("utf-8", errors="replace") for line in lines]
    return decoded[-n:]


def _iter_lines_reverse(path: Path):
    """Yield lines from a text file from last-to-first without loading the whole file."""
    if not path.exists():
        return
    chunk_size = 65536
    with path.open("rb") as fp:
        fp.seek(0, os.SEEK_END)
        pos = fp.tell()
        buf = b""
        while pos > 0:
            read = min(chunk_size, pos)
            pos -= read
            fp.seek(pos)
            chunk = fp.read(read)
            buf = chunk + buf
            parts = buf.split(b"\n")
            buf = parts[0]
            for piece in reversed(parts[1:]):
                if piece:
                    yield piece.decode("utf-8", errors="replace")
        if buf:
            yield buf.decode("utf-8", errors="replace")


@router.get("/trace/snippet/{snippet_hash}")
def get_snippet_verdict(snippet_hash: str) -> dict:
    cache = get_cache()
    cached = cache.get(snippet_hash, snippet_id=f"trace-query-{snippet_hash[:8]}")
    if cached is None:
        raise HTTPException(404, f"No cached verdict for snippet hash {snippet_hash}")
    return cached.model_dump(exclude_none=True)


@router.get("/trace/stats")
def get_trace_stats() -> dict:
    cache = get_cache()
    log = get_log()
    return {
        "cache": cache.stats(),
        "log_path": str(log.path),
    }


@router.get("/trace/log_path")
def get_log_path() -> dict:
    return {"path": str(get_log().path)}


# V1-A5 fix: refuse to compute percentiles below this many samples. With
# fewer than ~10 non-cache-hit values the p50/p95 estimate is dominated by
# noise (a single outlier can shift p50 by hundreds of ms). Below the floor
# we return null and let callers (cascade_smart) fall back to queue_depth +
# free_count alone for back-off decisions.
_SATURATION_SAMPLE_FLOOR = 10
# A reading older than 5 minutes is considered stale (the pool may have been
# idle since). cascade_smart uses `is_stale` to decide whether to weight the
# percentile signal at all.
_SATURATION_STALE_AGE_S = 300.0


@router.get("/trace/saturation/{pool}")
def get_saturation(pool: int, request: Request) -> dict:
    """Return live REPL pool saturation + recent latency percentiles.

    Response fields:
      queue_depth, free_count, max_repls : live REPL accounting
      recent_p50_wall_ms, recent_p95_wall_ms : percentiles of non-cache-hit
        wall times across the last 200 rows; **`null` when fewer than
        `_SATURATION_SAMPLE_FLOOR` samples are available** (idle pool, all-
        cache window, or fewer than 200 rows total). cascade_smart's back-
        off must treat `null` as "no signal" rather than "zero latency".
      samples_count : number of non-cache-hit rows actually used for the
        percentiles. <10 implies p50/p95 are null.
      oldest_ts : earliest `ts` in the percentile window (Unix seconds), or
        null when no usable rows. Lets callers detect a 24-hour-old reading
        that would otherwise look identical to a fresh one.
      is_stale : true when `(now - oldest_ts) > 300`s, false otherwise; null
        when oldest_ts itself is null.
    """
    if pool != settings.port:
        raise HTTPException(404, f"Unknown pool {pool}; this server is on port {settings.port}")

    manager = _get_manager(request)
    log_path = _log_path_for_pool(pool)

    p50: float | None = None
    p95: float | None = None
    samples_count = 0
    oldest_ts: float | None = None

    if log_path.exists():
        values: list[float] = []
        timestamps: list[float] = []
        for raw in _tail_lines(log_path, 200):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if row.get("cache_hit"):
                continue
            wall = row.get("wall_ms")
            ts = row.get("ts")
            if isinstance(wall, (int, float)):
                values.append(float(wall))
                if isinstance(ts, (int, float)):
                    timestamps.append(float(ts))
        samples_count = len(values)
        if timestamps:
            oldest_ts = min(timestamps)
        if samples_count < _SATURATION_SAMPLE_FLOOR:
            # Below the floor we explicitly refuse to compute. None signals
            # "no usable percentile" to downstream back-off logic.
            p50 = None
            p95 = None
        elif samples_count >= 2:
            quantiles = statistics.quantiles(values, n=20)
            p50 = float(quantiles[9])
            p95 = float(quantiles[18])

    is_stale: bool | None
    if oldest_ts is None:
        is_stale = None
    else:
        is_stale = (time.time() - oldest_ts) > _SATURATION_STALE_AGE_S

    return {
        "queue_depth": len(manager._busy),
        "free_count": len(manager._free),
        "max_repls": manager.max_repls,
        "recent_p50_wall_ms": p50,
        "recent_p95_wall_ms": p95,
        "samples_count": samples_count,
        "oldest_ts": oldest_ts,
        "is_stale": is_stale,
    }


@router.get("/trace/theorem/{theorem_signature_hash}/attempts")
def get_theorem_attempts(theorem_signature_hash: str, limit: int = 50) -> list[dict]:
    if limit < 1 or limit > 500:
        raise HTTPException(400, "limit must be in [1, 500]")

    log_path = _log_path_for_pool(settings.port)
    matches: list[dict] = []
    fields = ("ts", "attempt_id", "snippet_hash", "outcome", "wall_ms",
              "cache_hit", "agent_id", "worktree_id")
    for raw in _iter_lines_reverse(log_path):
        if not raw.strip():
            continue
        # Cheap pre-filter to avoid parsing every JSON line.
        if theorem_signature_hash not in raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if row.get("theorem_signature_hash") != theorem_signature_hash:
            continue
        matches.append({k: row.get(k) for k in fields})
        if len(matches) >= limit:
            break

    if not matches:
        raise HTTPException(404, f"No attempts for theorem hash {theorem_signature_hash}")

    matches.reverse()  # oldest-first
    return matches
