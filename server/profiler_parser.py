"""Parser for Lean's `trace.profiler` tree output.

Used by `server/routers/check.py` after a snippet is run with
`set_option trace.profiler true in / set_option profiler.threshold 1 in` injected.

Lean emits each top-level `[Elab.command] [<sec>] <label>` and its descendants
as one info-severity message in `payload.messages`. The descendants are indented
with two spaces per nesting level, e.g.:

    [Elab.command] [0.403] theorem t
      [Elab.definition.header] [0.063] t
        [Elab.step] [0.018] expected type
      [Elab.definition.value] [0.338] t
        [Elab.step] [0.337] grind
          [Meta.synthInstance] [0.063] Lean.Grind.NatModule
          [addDecl] [0.080]
            [Kernel] [0.080]

Per-phase **exclusive (self) time** is what we want for downstream analysis:
  self(node) = node.sec - sum(child.sec for child in direct_children)

Aggregating self-times by phase prefix yields a `dict[str, float]` of
`phase_name -> milliseconds` which sums to ≤ wall_ms (modulo small overhead
that the profiler itself does not account for).

Multiple top-level `[Elab.command]` trees often appear (one per `set_option ...
in` wrapper, plus the inner theorem). Wrapper trees have only one node and
duplicate the inner tree's wall time. We pick the **richest** tree (most node
entries) per message-set to avoid double counting; this empirically matches the
inner theorem.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

# Each profiler line: optional indent + [PhaseName] + [sec] + optional label.
# PhaseName allows alphanumerics and dots (e.g. Elab.definition.header).
LINE_RE = re.compile(
    r"^(?P<indent>\s*)\[(?P<phase>[A-Za-z][A-Za-z.\d]*)\]\s+\[(?P<sec>\d+\.\d+)\]\s*(?P<rest>.*?)$"
)


def _parse_tree_text(text: str) -> list[dict[str, Any]]:
    """Flatten a profiler-tree text block into ordered nodes.

    Each node dict has: depth (int, 2 spaces = 1 level), phase (str),
    sec (float), label (str, truncated).
    """
    nodes: list[dict[str, Any]] = []
    for line in text.split("\n"):
        m = LINE_RE.match(line)
        if not m:
            continue
        depth = len(m.group("indent")) // 2
        nodes.append(
            {
                "depth": depth,
                "phase": m.group("phase"),
                "sec": float(m.group("sec")),
                "label": m.group("rest").strip()[:120],
            }
        )
    return nodes


def _self_times(nodes: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """For an ordered (DFS pre-order) list of nodes, compute self-time per node.

    self(n) = n.sec - sum(c.sec for c in direct children of n)
    Direct children are contiguous nodes with depth == n.depth + 1 that appear
    before any node with depth <= n.depth.
    """
    n = len(nodes)
    self_secs: list[float] = [node["sec"] for node in nodes]
    for i, node in enumerate(nodes):
        d = node["depth"]
        # walk forward, accumulate direct-child seconds until we drop back to
        # depth <= d.
        j = i + 1
        while j < n and nodes[j]["depth"] > d:
            if nodes[j]["depth"] == d + 1:
                self_secs[i] -= nodes[j]["sec"]
            j += 1
    # Self-times can go slightly negative due to profiler timing imprecision
    # (children clocked sum > parent clocked). Floor at 0 to keep the
    # `phase_ms` aggregate >= 0.
    out: list[tuple[str, float]] = []
    for node, sec in zip(nodes, self_secs):
        if sec < 0:
            sec = 0.0
        out.append((node["phase"], sec))
    return out


def _pick_richest_tree(message_data_blocks: Iterable[str]) -> list[dict[str, Any]]:
    """Pick the message whose flattened tree represents the most real work.

    Original heuristic was "most nodes". V1 N2 fix: rank by the depth-0
    node's clocked total time first (i.e., the tree's wall-time root),
    falling back to node count as a tiebreak. This protects against a
    pathological wrapper tree that happens to have many trivial inner nodes
    out-voting a small but expensive real-work tree.

    If a tree has no depth-0 root (malformed input), it scores 0.0 on the
    primary key and is ranked solely by node count — graceful degradation.
    """
    def _score(nodes: list[dict[str, Any]]) -> tuple[float, int]:
        if not nodes:
            return (0.0, 0)
        # Depth-0 root sec is the tree's total clocked time. There may be
        # multiple depth-0 entries (sibling roots) — sum them.
        root_sec = sum(n["sec"] for n in nodes if n.get("depth") == 0)
        return (root_sec, len(nodes))

    best: list[dict[str, Any]] = []
    best_score: tuple[float, int] = (0.0, 0)
    for data in message_data_blocks:
        nodes = _parse_tree_text(data)
        score = _score(nodes)
        if score > best_score:
            best = nodes
            best_score = score
    return best


def parse_profile_messages(messages: list[dict[str, Any]] | None) -> dict[str, float]:
    """Public entry point.

    Args:
      messages: `payload.messages` from a Kimina REPL response, where each
        message dict has 'severity' and 'data' string fields.

    Returns:
      `{phase_name: milliseconds}` mapping with **exclusive self-time** per
      phase, summed across the richest profiler tree found in messages.

      Phases: 'Elab.command', 'Elab.definition.header', 'Elab.definition.value',
      'Elab.step', 'Meta.synthInstance', 'Meta.synthInstance.tryResolve',
      'Meta.isDefEq', 'Meta.simp', 'addDecl', 'Kernel', etc. — whatever the
      profiler emits. We do NOT pre-filter; downstream consumers can roll up.
    """
    nodes = _pick_richest_tree(_iter_profile_data(messages))
    if not nodes:
        return {}

    agg: dict[str, float] = {}
    for phase, sec in _self_times(nodes):
        agg[phase] = agg.get(phase, 0.0) + sec * 1000.0
    return agg


def _iter_profile_data(messages: list[dict[str, Any]] | None):
    """Yield candidate profiler-tree text blocks from REPL messages."""
    if not messages:
        return
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("severity") not in {"info", "trace"}:
            continue
        data = m.get("data")
        if not isinstance(data, str):
            continue
        # Cheap heuristic: profiler trees start with `[Phase]`. Skip linter
        # warnings, sorries, etc. that share severity=info.
        if not data.lstrip().startswith("["):
            continue
        yield data


def parse_profile_messages_inclusive(
    messages: list[dict[str, Any]] | None,
) -> dict[str, float]:
    """Like `parse_profile_messages` but returns **inclusive subtree time**
    per phase (each phase contributes its own clocked seconds, summed over
    every occurrence of that phase anywhere in the tree).

    Inclusive aggregates are what `EXTENDED_BENCHMARKS.md` §2 reports
    (`Elab.definition.header` = direct-child wall of the theorem, etc.). They
    overlap (a parent's inclusive time covers its children's), so they should
    NOT be used as additive cost attribution — that's what `parse_profile_
    messages` (exclusive) is for. Use this view for sanity-checking against
    published numbers.
    """
    nodes = _pick_richest_tree(_iter_profile_data(messages))
    if not nodes:
        return {}
    agg: dict[str, float] = {}
    for node in nodes:
        agg[node["phase"]] = agg.get(node["phase"], 0.0) + node["sec"] * 1000.0
    return agg


# ---------------------------------------------------------------------------
# Convenience aggregators (used by analysis scripts, not the JSONL writer).
# ---------------------------------------------------------------------------

# Phase prefixes used to coarsen `phase_ms` into the four buckets that
# EXTENDED_BENCHMARKS.md §2 reports per problem.
_HEADER_PHASES = ("Elab.definition.header",)
_BODY_PHASES = (
    "Elab.definition.value",
    "Elab.step",
    "Meta.simp",
    "Meta.isDefEq",
    "Meta.synthInstance",
    "Meta.synthInstance.tryResolve",
    "addDecl",
    "Kernel",
)
_SYNTHINST_PHASES = ("Meta.synthInstance", "Meta.synthInstance.tryResolve", "Meta.isDefEq")
_KERNEL_PHASES = ("Kernel", "addDecl")


def _bucket_sum(phase_ms: dict[str, float], phases: tuple[str, ...]) -> float:
    return sum(ms for p, ms in phase_ms.items() if p in phases)


def coarse_buckets(phase_ms: dict[str, float]) -> dict[str, float]:
    """Roll `phase_ms` into the {hdr, body, synthInst, kernel} buckets that
    `EXTENDED_BENCHMARKS.md` §2 uses. Returns absolute ms (not %), to keep this
    function pure (downstream divides by wall_ms for the percentage column).
    """
    return {
        "hdr_ms": _bucket_sum(phase_ms, _HEADER_PHASES),
        "body_ms": _bucket_sum(phase_ms, _BODY_PHASES),
        "synthInst_ms": _bucket_sum(phase_ms, _SYNTHINST_PHASES),
        "kernel_ms": _bucket_sum(phase_ms, _KERNEL_PHASES),
    }


# ---------------------------------------------------------------------------
# Unit tests (V1 N2). Run with `pytest server/profiler_parser.py`.
# ---------------------------------------------------------------------------


def test_pick_richest_tree_prefers_higher_root_time() -> None:
    """Adversarial picker test: a 4-node 100ms wrapper tree must NOT win
    over a 2-node 5000ms real-work tree. Pre-N2 the 4-node tree wins by
    node count and the parser silently undercounts."""
    wrapper_tree = (
        "[Elab.command] [0.100] dummy\n"
        "  [Elab.step] [0.030] a\n"
        "  [Elab.step] [0.030] b\n"
        "  [Elab.step] [0.030] c\n"
    )
    real_tree = (
        "[Elab.command] [5.000] real_theorem\n"
        "  [Meta.synthInstance] [4.500] hard\n"
    )
    picked = _pick_richest_tree([wrapper_tree, real_tree])
    assert picked, "expected non-empty tree"
    assert picked[0]["sec"] == 5.0, (
        f"expected real-work tree (root=5.0s) to win, got root={picked[0]['sec']}s"
    )
    # Reverse order to confirm the tiebreak path doesn't accidentally regress.
    picked2 = _pick_richest_tree([real_tree, wrapper_tree])
    assert picked2[0]["sec"] == 5.0


def test_pick_richest_tree_tiebreaks_on_node_count() -> None:
    """Two trees with identical depth-0 root time -> node count breaks tie."""
    a = "[Elab.command] [1.000] a\n  [Elab.step] [0.500] x\n"
    b = (
        "[Elab.command] [1.000] b\n"
        "  [Elab.step] [0.300] x\n"
        "  [Elab.step] [0.300] y\n"
    )
    picked = _pick_richest_tree([a, b])
    assert picked, "expected a non-empty tree"
    # Tree b has 3 nodes vs a's 2; same root_sec=1.0, so b wins.
    assert len(picked) == 3


def test_pick_richest_tree_handles_no_root() -> None:
    """A tree with no depth-0 entry falls back to node-count ranking."""
    no_root = "  [Elab.step] [0.010] orphan\n  [Elab.step] [0.010] orphan2\n"
    has_root = "[Elab.command] [0.001] tiny\n"
    picked = _pick_richest_tree([no_root, has_root])
    # has_root has root_sec=0.001 > no_root's 0.0, so has_root wins.
    assert len(picked) == 1
    assert picked[0]["sec"] == 0.001
