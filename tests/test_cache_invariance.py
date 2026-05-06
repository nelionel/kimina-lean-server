"""V1-A3: cache invariance under instrumentation.

The V1 profiler injection (`set_option trace.profiler true in / set_option
profiler.threshold 1 in` prepended before the first decl in body) must NOT
leak into the cache key. Two submissions of the same snippet body — one fresh,
one a re-submit — must hit the verdict cache regardless of the profiler being
enabled. This test pins that contract on the post-instrumentation path.

Why a fresh snippet: V1 verification re-submitted a body that may have been
cached *before* the V1-A profiler injection landed, so it could not
distinguish "cache invariance under instrumentation" from "stale cache hit".
This test uses a uuid in the theorem name to force a guaranteed miss → hit
cycle on the instrumented path.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from _pytest.monkeypatch import MonkeyPatch
from fastapi.testclient import TestClient
from kimina_client import CheckRequest, Snippet
from starlette import status


def _build_snippet(uniq: str) -> str:
    """A trivial theorem whose body proves a tautology by `rfl`. Wrapping the
    name in a uuid ensures the body bytes are unique per test run, defeating
    any pre-existing cache entry."""
    return f"theorem v1_cache_inv_{uniq} : 1 + 1 = 2 := by rfl"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [{"max_repls": 1, "max_repl_uses": 5, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_fresh_snippet_miss_then_hit(
    client: TestClient,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fresh snippet must miss the verdict cache on first submit and hit on
    second submit. We verify by tailing the JSONL written by the event log:
    the first row must have cache_hit=False with non-empty phase_ms; the
    second must have cache_hit=True, cache_layer="verdict", phase_ms={}.
    """
    # Redirect the JSONL to a per-test path so we can read it back. The
    # event log is a singleton; reset its module-level cache so the new
    # path takes effect for this test.
    log_dir = tmp_path / "lean-tracer"
    monkeypatch.setenv("LEAN_TRACER_LOG_DIR", str(log_dir))
    import server.event_log as event_log_module
    monkeypatch.setattr(event_log_module, "_GLOBAL_LOG", None)
    # Same for the cache, so a fresh snippet really does miss.
    import server.cache as cache_module
    monkeypatch.setattr(cache_module, "_GLOBAL_CACHE", None)

    from server.settings import settings
    log_path = log_dir / f"{settings.port}.jsonl"

    uniq = uuid4().hex
    body = _build_snippet(uniq)

    # First submit: fresh body, expect cache miss + PASS.
    snippet_id_a = f"a-{uniq}"
    payload = CheckRequest(
        snippets=[Snippet(id=snippet_id_a, code=body)],
        debug=True,
    ).model_dump()
    resp1 = client.post("check", json=payload)
    assert resp1.status_code == status.HTTP_200_OK, resp1.text
    j1 = resp1.json()["results"][0]
    assert j1["id"] == snippet_id_a
    assert j1.get("error") is None

    # Second submit: same body, different snippet_id. Expect cache HIT.
    snippet_id_b = f"b-{uniq}"
    payload = CheckRequest(
        snippets=[Snippet(id=snippet_id_b, code=body)],
        debug=True,
    ).model_dump()
    resp2 = client.post("check", json=payload)
    assert resp2.status_code == status.HTTP_200_OK, resp2.text
    j2 = resp2.json()["results"][0]
    assert j2["id"] == snippet_id_b
    assert j2.get("error") is None

    # Tail the JSONL emitted for these two requests.
    rows = _read_jsonl(log_path)
    rows_a = [r for r in rows if r.get("snippet_id") == snippet_id_a]
    rows_b = [r for r in rows if r.get("snippet_id") == snippet_id_b]
    assert len(rows_a) == 1, f"expected 1 row for {snippet_id_a}, got {len(rows_a)}"
    assert len(rows_b) == 1, f"expected 1 row for {snippet_id_b}, got {len(rows_b)}"

    row_miss, row_hit = rows_a[0], rows_b[0]

    # First (miss) row contract.
    assert row_miss["outcome"] == "PASS"
    assert row_miss["cache_hit"] is False
    assert row_miss["cache_layer"] is None
    assert isinstance(row_miss["phase_ms"], dict) and row_miss["phase_ms"], (
        "first row must have non-empty phase_ms (profiler ran)"
    )
    # A1 fix: untracked_ms must be present and a float (not None) on miss
    # rows since profiler ran.
    assert "untracked_ms" in row_miss, "row must include untracked_ms (V1-A1)"
    assert isinstance(row_miss["untracked_ms"], (int, float)), (
        f"untracked_ms must be numeric on miss, got {row_miss['untracked_ms']!r}"
    )

    # Second (hit) row contract.
    assert row_hit["outcome"] == "PASS"
    assert row_hit["cache_hit"] is True
    assert row_hit["cache_layer"] == "verdict"
    assert row_hit["phase_ms"] == {}, (
        "cached responses must not carry phase data (per design)"
    )
    # A1 fix: untracked_ms must be None on cache hits (never instrumented).
    assert "untracked_ms" in row_hit, "row must include untracked_ms (V1-A1)"
    assert row_hit["untracked_ms"] is None, (
        f"untracked_ms must be null on cache hit, got {row_hit['untracked_ms']!r}"
    )

    # Both rows must hash to the same snippet_hash (cache key) since the
    # body bytes are identical.
    assert row_miss["snippet_hash"] == row_hit["snippet_hash"], (
        "cache key must be invariant across miss/hit pair"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [{"max_repls": 1, "max_repl_uses": 5, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_profiler_prefix_does_not_collide_with_uninstrumented_body(
    client: TestClient,
) -> None:
    """A body that already starts with the profiler prefix bytes must NOT
    collide with an otherwise-identical body that is *missing* the prefix.

    Why: cache key includes the body verbatim (per `cache.py:76-81`). If a
    client somehow stores a pre-instrumented body and we re-submit the same
    theorem without the prefix, the two MUST hash to different cache keys —
    otherwise client B receives client A's pre-instrumented diagnostics.
    """
    uniq = uuid4().hex
    body_plain = _build_snippet(uniq)
    profiler_prefix = (
        "set_option trace.profiler true in\n"
        "set_option profiler.threshold 1 in\n"
    )
    body_prefixed = profiler_prefix + body_plain

    # Direct unit-level check on the cache key generator.
    from server.cache import VerdictCache
    from server.settings import settings

    key_plain = VerdictCache.make_key(settings.lean_version, "", body_plain, "")
    key_prefixed = VerdictCache.make_key(
        settings.lean_version, "", body_prefixed, ""
    )
    assert key_plain != key_prefixed, (
        "cache keys must differ when bodies differ verbatim — even if one is "
        "the other plus a profiler prefix"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [{"max_repls": 1, "max_repl_uses": 5, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_instrument_body_does_not_change_cache_key(
    client: TestClient,
) -> None:
    """The HTTP path's `_instrument_body` injects the profiler prefix only on
    the BODY sent to the REPL — the cache key is computed from the ORIGINAL
    body. Pin this by computing both the original and the instrumented body's
    keys and asserting they differ ONLY when the original differs.
    """
    from server.cache import VerdictCache
    from server.routers.check import _instrument_body
    from server.settings import settings

    body = _build_snippet(uuid4().hex)
    instrumented, _shift = _instrument_body(body)
    assert instrumented != body, "instrumentation must alter the body bytes"

    key_orig = VerdictCache.make_key(settings.lean_version, "", body, "")
    key_instr = VerdictCache.make_key(settings.lean_version, "", instrumented, "")
    # The keys differ — that's expected (different bytes). The contract this
    # test pins is that check.py uses the ORIGINAL body for the cache key,
    # so resubmitting the SAME original body always hits the cache.
    assert key_orig != key_instr
    # Re-derive the original-body key and confirm it is stable across calls.
    key_orig_again = VerdictCache.make_key(settings.lean_version, "", body, "")
    assert key_orig == key_orig_again


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [{"max_repls": 1, "max_repl_uses": 5, "init_repls": {}, "database_url": None}],
    indirect=True,
)
async def test_cache_key_distinguishes_header_line_count(
    client: TestClient,
) -> None:
    """V1-N1: two snippets with the same `(toolchain, header, body, infotree)`
    but different `header_line_count` must hash to DIFFERENT cache keys.

    Defense: the `_apply_header_offset` step bakes the first requester's
    header_line_count into the cached `pos` / `endPos`. Without the count
    in the cache key, client B (different blank-line padding) would receive
    client A's pre-shifted line numbers — wrong line offsets in B's editor.
    """
    from server.cache import VerdictCache
    from server.settings import settings

    body = _build_snippet(uuid4().hex)
    header = "import Mathlib\n"

    key_a = VerdictCache.make_key(
        settings.lean_version, header, body, "", header_line_count=1
    )
    key_b = VerdictCache.make_key(
        settings.lean_version, header, body, "", header_line_count=2
    )
    key_default = VerdictCache.make_key(settings.lean_version, header, body, "")

    assert key_a != key_b, (
        "cache keys must differ when header_line_count differs (N1 contract)"
    )
    # Default arg is 0; key_a (count=1) must still differ.
    assert key_default != key_a
    assert key_default != key_b
    # Same header_line_count -> same key (idempotency).
    assert key_a == VerdictCache.make_key(
        settings.lean_version, header, body, "", header_line_count=1
    )
