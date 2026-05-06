"""Tests for `/trace/saturation/{pool}` (V1-A5).

The endpoint must:
  * return `recent_p50_wall_ms`/`recent_p95_wall_ms` as `null` when fewer than
    `_SATURATION_SAMPLE_FLOOR` non-cache-hit rows are present in the tail
    window;
  * report `samples_count` (count of non-cache-hit rows used) and `oldest_ts`
    (earliest `ts` in those rows);
  * mark `is_stale = True` when oldest_ts is more than 5 minutes old.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from _pytest.monkeypatch import MonkeyPatch
from fastapi.testclient import TestClient


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fp:
        for row in rows:
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_client",
    [{"max_repls": 2, "max_repl_uses": 2, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_saturation_below_sample_floor_returns_null(
    root_client: TestClient,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from server.settings import settings

    log_dir = tmp_path / "lean-tracer"
    monkeypatch.setenv("LEAN_TRACER_LOG_DIR", str(log_dir))
    log_path = log_dir / f"{settings.port}.jsonl"

    now = time.time()
    rows = [
        {"ts": now, "wall_ms": 50.0, "cache_hit": False},
        {"ts": now, "wall_ms": 75.0, "cache_hit": False},
    ]
    _write_jsonl(log_path, rows)

    resp = root_client.get(f"/trace/saturation/{settings.port}").json()
    assert resp["samples_count"] == 2
    assert resp["recent_p50_wall_ms"] is None, "below-floor must null out p50"
    assert resp["recent_p95_wall_ms"] is None, "below-floor must null out p95"
    assert resp["oldest_ts"] == pytest.approx(now, abs=1.0)
    assert resp["is_stale"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_client",
    [{"max_repls": 2, "max_repl_uses": 2, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_saturation_at_or_above_floor_computes_percentiles(
    root_client: TestClient,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from server.settings import settings

    log_dir = tmp_path / "lean-tracer"
    monkeypatch.setenv("LEAN_TRACER_LOG_DIR", str(log_dir))
    log_path = log_dir / f"{settings.port}.jsonl"

    now = time.time()
    # 12 non-cache-hit rows with walls 10..120ms; 2 cache_hit rows we should skip.
    rows = [
        *[{"ts": now, "wall_ms": float(i * 10), "cache_hit": False} for i in range(1, 13)],
        {"ts": now, "wall_ms": 999.0, "cache_hit": True},
        {"ts": now, "wall_ms": 999.0, "cache_hit": True},
    ]
    _write_jsonl(log_path, rows)

    resp = root_client.get(f"/trace/saturation/{settings.port}").json()
    assert resp["samples_count"] == 12
    assert resp["recent_p50_wall_ms"] is not None
    assert resp["recent_p95_wall_ms"] is not None
    # p50 sits in the middle of [10..120] roughly; p95 near the upper end.
    assert 50.0 <= resp["recent_p50_wall_ms"] <= 80.0
    assert resp["recent_p95_wall_ms"] >= resp["recent_p50_wall_ms"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_client",
    [{"max_repls": 2, "max_repl_uses": 2, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_saturation_is_stale_when_oldest_ts_old(
    root_client: TestClient,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from server.settings import settings

    log_dir = tmp_path / "lean-tracer"
    monkeypatch.setenv("LEAN_TRACER_LOG_DIR", str(log_dir))
    log_path = log_dir / f"{settings.port}.jsonl"

    old_ts = time.time() - 600.0  # 10 minutes old, > 5 min stale threshold
    rows = [
        {"ts": old_ts, "wall_ms": 30.0, "cache_hit": False},
        {"ts": old_ts + 1.0, "wall_ms": 40.0, "cache_hit": False},
    ]
    _write_jsonl(log_path, rows)

    resp = root_client.get(f"/trace/saturation/{settings.port}").json()
    assert resp["is_stale"] is True
    assert resp["oldest_ts"] == pytest.approx(old_ts, abs=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_client",
    [{"max_repls": 2, "max_repl_uses": 2, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_saturation_no_log_returns_empty_stats(
    root_client: TestClient,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When the JSONL doesn't exist, samples_count=0 and percentiles/oldest_ts
    are null. is_stale must be null (not True) since we have no readings."""
    from server.settings import settings

    log_dir = tmp_path / "lean-tracer"  # exists, but no jsonl inside
    monkeypatch.setenv("LEAN_TRACER_LOG_DIR", str(log_dir))

    resp = root_client.get(f"/trace/saturation/{settings.port}").json()
    assert resp["samples_count"] == 0
    assert resp["recent_p50_wall_ms"] is None
    assert resp["recent_p95_wall_ms"] is None
    assert resp["oldest_ts"] is None
    assert resp["is_stale"] is None
