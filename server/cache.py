"""Snippet-level verdict cache for the Kimina REPL pool.

Cache key: sha256 over (toolchain_version, header, body, infotree-flag).

Outcome-type filter (per HAMMER_AND_HEARTBEATS_FINAL Experiment 1 —
30/30 reproducibility on PASS at 4kHB):

  Cached:
    PASS         valid response, no error messages, no sorries
    TIMEOUT_HB   lean_error containing "maximum number of heartbeats"
                 (heartbeat-bounded, deterministic across system load)

  Not cached:
    TIMEOUT_WALL python-side wall-clock TimeoutError (system-load dependent)
    EXC          REPL/server crash, OOM (non-reproducible by definition)
    SORRY        body contains `sorry`; cacheable in principle, deferred
                 until we measure that downstream consumers want stale
                 goal state on re-submit
    FAIL         deterministic lean error; cacheable in principle, deferred
                 to V1.5 pending soundness measurement
"""

from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
from threading import Lock
from typing import Optional

from kimina_client.models import ReplResponse


CACHEABLE_OUTCOMES = frozenset({"PASS", "TIMEOUT_HB"})


def classify_outcome(resp: ReplResponse) -> str:
    """Bucket a ReplResponse into PASS / TIMEOUT_HB / TIMEOUT_WALL / EXC / SORRY / FAIL."""
    if resp.error is not None:
        if "timed out" in resp.error.lower():
            return "TIMEOUT_WALL"
        return "EXC"

    payload = resp.response
    if not isinstance(payload, dict):
        return "EXC"

    msgs = payload.get("messages") or []
    has_error = False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if m.get("severity") == "error":
            has_error = True
            data = m.get("data") or ""
            if "maximum number of heartbeats" in data:
                return "TIMEOUT_HB"

    if has_error:
        return "FAIL"
    if payload.get("sorries"):
        return "SORRY"
    return "PASS"


class VerdictCache:
    def __init__(self, max_entries: int = 10000) -> None:
        self._cache: OrderedDict[str, ReplResponse] = OrderedDict()
        self._lock = Lock()
        self._max = max_entries
        self.hits = 0
        self.misses = 0
        self.skipped_uncacheable = 0

    @staticmethod
    def make_key(
        toolchain: str,
        header: str,
        body: str,
        infotree: Optional[str],
        header_line_count: int = 0,
    ) -> str:
        """V1-N1 fix: include `header_line_count` in the cache key.

        Why: `_apply_header_offset` runs at `routers/check.py` *before*
        `cache.put`, baking in the FIRST requester's `header_line_count`
        into the cached `pos` / `endPos`. Two clients can produce
        identical `(toolchain, header, body, infotree)` but different
        `header_line_count` (one with a blank line between import and
        body, one without — `split_snippet` strips blanks but counts them
        in `header_line_count`). Including the count in the key prevents
        client B from receiving client A's diagnostics with A's wrong line
        offsets.

        Hit-rate impact: in practice nearly all production requests have
        `header_line_count = 1` (one `import Mathlib` line), so this
        differentiates only the rare blank-padded variants. Acceptable.
        """
        h = hashlib.sha256()
        for part in (toolchain, header, body, infotree or "", str(header_line_count)):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str, snippet_id: str) -> Optional[ReplResponse]:
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                self.misses += 1
                return None
            self._cache.move_to_end(key)
            self.hits += 1
        replayed = copy.deepcopy(cached)
        replayed.id = snippet_id
        return replayed

    def put(self, key: str, resp: ReplResponse) -> str:
        outcome = classify_outcome(resp)
        if outcome not in CACHEABLE_OUTCOMES:
            with self._lock:
                self.skipped_uncacheable += 1
            return outcome
        stored = copy.deepcopy(resp)
        stored.diagnostics = None
        with self._lock:
            self._cache[key] = stored
            self._cache.move_to_end(key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return outcome

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._cache),
                "max_entries": self._max,
                "hits": self.hits,
                "misses": self.misses,
                "skipped_uncacheable": self.skipped_uncacheable,
            }


_GLOBAL_CACHE: VerdictCache | None = None


def get_cache(max_entries: int = 10000) -> VerdictCache:
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is None:
        _GLOBAL_CACHE = VerdictCache(max_entries=max_entries)
    return _GLOBAL_CACHE
