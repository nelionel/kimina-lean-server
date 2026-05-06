"""V1-A2: profiler injection wraps every top-level decl.

`_instrument_body` previously matched only the first theorem-shaped decl
in a body, leaving subsequent decls (helper lemmas, instance definitions,
…) unprofiled. The fix broadens `_DECL_START_RE` to cover seven additional
decl forms and rewrites `_instrument_body` to wrap every match
right-to-left.

Tests are unit-level on the regex and the wrapping function — no live
Lean REPL required for the wrap-correctness contract.
"""

from __future__ import annotations

from server.routers.check import (
    _DECL_KEYWORDS,
    _DECL_MODIFIERS,
    _DECL_START_RE,
    _PROFILER_PREFIX,
    _PROFILER_PREFIX_LINES,
    _instrument_body,
)


# ---------------------------------------------------------------------------
# Regex coverage on real-world Mathlib-style decl forms.
# ---------------------------------------------------------------------------


def test_regex_matches_basic_keywords() -> None:
    """All seven basic keywords must match."""
    for kw in ("theorem", "lemma", "example", "def", "abbrev", "instance", "opaque"):
        body = f"{kw} foo := bar\n"
        m = _DECL_START_RE.search(body)
        assert m is not None, f"failed to match basic keyword {kw!r}"
        assert m.start() == 0


def test_regex_matches_modifiers() -> None:
    """Each modifier must combine with each keyword."""
    cases = [
        "private theorem",
        "private lemma",
        "private def",
        "noncomputable theorem",
        "protected lemma",
        "noncomputable abbrev",
        "partial def",
    ]
    for pre in cases:
        body = f"{pre} foo := bar\n"
        m = _DECL_START_RE.search(body)
        assert m is not None, f"failed to match {pre!r}"
        assert m.start() == 0


def test_regex_matches_attribute_prefix() -> None:
    """Single-line `@[simp]` style attribute prefix must be absorbed."""
    cases = [
        "@[simp] theorem foo := bar\n",
        "@[simp]\ntheorem foo := bar\n",
        "@[reducible, inline] noncomputable def foo := 0\n",
    ]
    for body in cases:
        m = _DECL_START_RE.search(body)
        assert m is not None, f"failed to match {body!r}"
        assert m.start() == 0


def test_regex_skips_inline_keyword_inside_other_decl() -> None:
    """The `(?m)^[ \\t]*` anchor must keep us from matching e.g. an inline
    `theorem` token in a comment or docstring continuation."""
    body = "-- the word theorem appears here\n#check 1\n"
    matches = list(_DECL_START_RE.finditer(body))
    # Comment context: the line starts with `--`, so even though "theorem"
    # appears, our regex hits at line start positions only and there's no
    # decl keyword in the leading position of any line. Expected: no match.
    assert matches == []


# ---------------------------------------------------------------------------
# `_instrument_body` wrap-each-decl tests.
# ---------------------------------------------------------------------------


def test_wrap_each_inserts_prefix_before_every_match() -> None:
    """Three decls, three prefix insertions, in textual order."""
    body = (
        "private theorem h1 : 1 = 1 := by rfl\n"
        "noncomputable def f := (0 : Nat)\n"
        "@[simp] theorem main : True := trivial\n"
    )
    matches_before = list(_DECL_START_RE.finditer(body))
    assert len(matches_before) == 3, (
        f"expected 3 matches in baseline body, got {len(matches_before)}: "
        f"{[m.group(0) for m in matches_before]}"
    )

    instrumented, line_shift = _instrument_body(body)
    assert line_shift == _PROFILER_PREFIX_LINES
    # Profiler prefix appears once per decl.
    assert instrumented.count(_PROFILER_PREFIX) == 3, (
        f"expected 3 profiler prefixes; got "
        f"{instrumented.count(_PROFILER_PREFIX)} in:\n{instrumented}"
    )

    # Every decl token is preceded by `_PROFILER_PREFIX` somewhere upstream.
    # Concretely: the first profiler prefix appears before all decls.
    first_prefix_idx = instrumented.find(_PROFILER_PREFIX)
    assert first_prefix_idx >= 0
    for kw in ("private theorem", "noncomputable def", "@[simp] theorem"):
        idx = instrumented.find(kw)
        assert idx > first_prefix_idx, f"{kw!r} not after a prefix"


def test_wrap_each_preserves_body_content() -> None:
    """Right-to-left insertion must not corrupt or duplicate body text."""
    body = (
        "theorem h1 : 1 = 1 := by rfl\n"
        "lemma h2 : True := trivial\n"
    )
    instrumented, _ = _instrument_body(body)
    # Removing the inserted prefixes must restore the original body.
    restored = instrumented.replace(_PROFILER_PREFIX, "")
    assert restored == body, (
        f"wrap insertion corrupted body. expected:\n{body}\n"
        f"after de-prefix:\n{restored}"
    )


def test_wrap_each_handles_no_match() -> None:
    """Non-decl body still gets a top-level profiler prefix so the first
    elaborated command is profiled."""
    body = "#check Nat\n"
    instrumented, line_shift = _instrument_body(body)
    assert instrumented.startswith(_PROFILER_PREFIX)
    assert line_shift == _PROFILER_PREFIX_LINES


def test_wrap_each_three_decl_count_matches_expectation() -> None:
    """Adversarial body the V1 review mentions: a 3-decl multi-line snippet
    should produce 3 profiler-prefix occurrences in the instrumented body.
    This is the property the JSONL row's `phase_ms` consumer can later
    leverage — every decl now has its own scope, so per-decl phase data
    accumulates rather than being lost on decls 2..N."""
    body = (
        "private theorem h1 : 1 = 1 := by rfl\n"
        "noncomputable def f : Nat := 0\n"
        "@[simp] theorem main : True := trivial\n"
    )
    instrumented, _ = _instrument_body(body)
    assert instrumented.count(_PROFILER_PREFIX) == 3, (
        "wrap-each must produce 3 profiler prefixes for 3 decls"
    )
    # Each individual decl must show its keyword preserved verbatim.
    for fragment in (
        "theorem h1 : 1 = 1 := by rfl",
        "def f : Nat := 0",
        "theorem main : True := trivial",
    ):
        assert fragment in instrumented


def test_wrap_each_keyword_inventory_present_in_module() -> None:
    """Defensive sanity: the module exports the keyword/modifier strings
    from the V1-A2 broadening so future edits stay grep-able."""
    for kw in ("theorem", "lemma", "example", "def", "abbrev", "instance", "opaque"):
        assert kw in _DECL_KEYWORDS
    for mod in ("noncomputable", "private", "protected", "partial"):
        assert mod in _DECL_MODIFIERS
