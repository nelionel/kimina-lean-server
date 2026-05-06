import asyncio
import json
import re
import time
from typing import cast

from fastapi import APIRouter, Depends, HTTPException, Request
from kimina_client import CheckRequest, Infotree, ReplResponse, Snippet
from kimina_client.models import CheckResponse, CommandResponse, Pos
from loguru import logger

from ..auth import require_key
from ..cache import VerdictCache, classify_outcome, get_cache
from ..db import db
from ..errors import NoAvailableReplError
from ..event_log import get_log, new_attempt_id, theorem_signature_hash
from ..manager import Manager
from ..prisma_client import prisma
from ..profiler_parser import parse_profile_messages
from ..repl import Repl
from ..settings import settings
from ..split import split_snippet

# V1 Component A: profiler instrumentation injected per-snippet.
#
# Two `set_option ... in` clauses scope to the next single block. We inject
# them immediately *before* the first `theorem|lemma|example|def` token so
# that prelude lines (`set_option maxHeartbeats ...`, `open ...`, etc.) still
# apply globally and only the theorem itself is profiled. If body has multiple
# top-level decls, only the FIRST theorem-like decl gets instrumented; later
# ones are unprofiled. Acceptable for V1; document in handoff.
_PROFILER_PREFIX = (
    "set_option trace.profiler true in\n"
    "set_option profiler.threshold 1 in\n"
)
_PROFILER_PREFIX_LINES = _PROFILER_PREFIX.count("\n")

# Match the start-of-line keyword that begins a profilable declaration.
# Used to slip `_PROFILER_PREFIX` *just before* the first such decl so that
# prelude `set_option`s still apply globally. We anchor on `^` (line start
# under MULTILINE) and only allow per-line indentation (spaces/tabs, no
# newlines) so the match starts at the keyword line itself.
_DECL_START_RE = re.compile(
    r"(?m)^[ \t]*(?:theorem|lemma|example|def|noncomputable\s+def|protected\s+theorem|protected\s+def)\b"
)


def _instrument_body(body: str) -> tuple[str, int]:
    """Insert the profiler `set_option ... in` prefix immediately before the
    first theorem-shaped declaration in `body`.

    Returns:
      (instrumented_body, line_shift) where `line_shift` is the number of
      additional lines prepended (always `_PROFILER_PREFIX_LINES` when a decl
      was found, else 0). The shift is used to renormalize message positions
      back into user-visible coordinates.

    If no decl is found (e.g. `#check ...`-only snippet), we fall back to
    prepending the prefix at the top of body so the cache key remains
    unchanged shape and the first computation still gets profiled. Worst case:
    prelude `set_option maxHeartbeats` consumes the `in` and the rest is
    unprofiled — same as if we had naïvely prepended.
    """
    m = _DECL_START_RE.search(body)
    if m is None:
        return _PROFILER_PREFIX + body, _PROFILER_PREFIX_LINES
    insert_at = m.start()
    return (
        body[:insert_at] + _PROFILER_PREFIX + body[insert_at:],
        _PROFILER_PREFIX_LINES,
    )

router = APIRouter()


def get_manager(request: Request) -> Manager:
    """Dependency: retrieve the REPL manager from app state"""
    return cast(Manager, request.app.state.manager)


def _shift_line(pos: Pos | None, offset: int) -> None:
    if not pos:
        return
    line = pos.get("line")
    pos["line"] = line + offset


def _apply_header_offset(response: ReplResponse, offset: int) -> None:
    if offset <= 0 or response.error is not None:
        return

    payload = response.response
    if not payload:
        return

    command_response = cast(CommandResponse, payload)

    messages = command_response.get("messages")
    if not messages:
        return
    for message in messages:
        pos = message.get("pos")
        _shift_line(pos, offset)
        end_pos = message.get("endPos")
        _shift_line(end_pos, offset)

    sorries = command_response.get("sorries")
    if not sorries:
        return
    for sorry in sorries:
        pos = sorry.get("pos")
        _shift_line(pos, offset)
        end_pos = sorry.get("endPos")
        _shift_line(end_pos, offset)


async def run_checks(
    snippets: list[Snippet],
    timeout: float,
    debug: bool,
    manager: Manager,
    reuse: bool,
    infotree: Infotree | None = None,
    tracer_headers: dict[str, str] | None = None,
) -> list[ReplResponse]:
    headers_dict = tracer_headers or {}
    event_log = get_log()
    infotree_value = infotree.value if infotree is not None else ""

    async def run_one(snippet: Snippet) -> ReplResponse:
        repl: Repl | None = None
        t_start = time.monotonic()
        attempt_id = new_attempt_id()
        cache_key = ""
        thm_hash = ""

        def emit(
            outcome: str,
            cache_hit: bool,
            cache_layer: str | None = None,
            phase_ms: dict | None = None,
        ) -> None:
            # V1 Component C — locality fields (`mathlib_*`) are observation-
            # only V2 prep. miniF2F snippets degenerate to size-1 clusters
            # (one theorem per snippet, no Mathlib parent), so V1 simply
            # records what the client provides via headers and lets V2 use
            # them for Mathlib-side clustering of related call sites.
            wall_ms = (time.monotonic() - t_start) * 1000.0
            # V1-A1 fix: regime-specific `untracked_ms` semantics so downstream
            # consumers (V2 PMI, etc.) can distinguish "we did not measure"
            # from "we measured zero overhead".
            #
            #   cache_hit                    -> None (never instrumented)
            #   profiler ran, emitted nothing -> wall_ms (parse failed)
            #   profiler emitted phases       -> wall_ms - sum(phase_ms.values())
            #
            # Floored at 0.0 because exclusive self-times can sum slightly
            # over wall_ms due to profiler clocking imprecision.
            untracked_ms: float | None
            if cache_hit:
                untracked_ms = None
            elif not phase_ms:
                untracked_ms = wall_ms
            else:
                untracked_ms = max(0.0, wall_ms - sum(phase_ms.values()))
            event_log.emit(
                {
                    "ts": time.time(),
                    "attempt_id": attempt_id,
                    "pool_port": settings.port,
                    "snippet_id": snippet.id,
                    "snippet_hash": cache_key,
                    "theorem_signature_hash": thm_hash,
                    "worktree_id": headers_dict.get("x-worktree-id", ""),
                    "agent_id": headers_dict.get("x-agent-id", ""),
                    "turn_id": headers_dict.get("x-turn-id", ""),
                    "mathlib_file_path": headers_dict.get("x-mathlib-file-path", ""),
                    "mathlib_namespace": headers_dict.get("x-mathlib-namespace", ""),
                    "mathlib_parent_decl": headers_dict.get("x-mathlib-parent-decl", ""),
                    "toolchain": settings.lean_version,
                    "infotree": infotree_value,
                    "outcome": outcome,
                    "wall_ms": wall_ms,
                    "cache_hit": cache_hit,
                    "cache_layer": cache_layer,
                    "phase_ms": phase_ms or {},
                    "untracked_ms": untracked_ms,
                }
            )

        try:
            split_result = split_snippet(snippet.code)
            header = split_result.header
            body = split_result.body
            header_line_count = split_result.header_line_count

            cache = get_cache()
            cache_key = VerdictCache.make_key(
                settings.lean_version, header, body, infotree_value
            )
            thm_hash = theorem_signature_hash(body)
            cached_resp = cache.get(cache_key, snippet.id)
            if cached_resp is not None:
                if not debug:
                    cached_resp.diagnostics = None
                emit(classify_outcome(cached_resp), cache_hit=True, cache_layer="verdict")
                return cached_resp

            try:
                repl = await manager.get_repl(header, snippet.id, reuse=reuse)
            except NoAvailableReplError:
                logger.exception("No available REPLs")
                raise HTTPException(429, "No available REPLs") from None
            except Exception as e:
                logger.exception("Failed to get REPL: %s", e)
                raise HTTPException(500, str(e)) from e

            # if reuse is false we should not run the header separate from body
            try:
                prep = await manager.prep(repl, snippet.id, timeout, debug)
                if prep and prep.error:
                    emit(classify_outcome(prep), cache_hit=False)
                    return prep
            except TimeoutError:
                error = f"Lean REPL header command timed out in {timeout} seconds"
                uuid_hex = repl.uuid.hex
                await manager.destroy_repl(repl)
                if db.connected:
                    await prisma.proof.create(
                        data={
                            "id": snippet.id,
                            "code": header,
                            "time": timeout,
                            "error": error,
                            "repl": {
                                "connect": {"uuid": uuid_hex},
                            },
                        }  # type: ignore
                    )
                emit("TIMEOUT_WALL_HEADER", cache_hit=False)
                return ReplResponse(
                    id=snippet.id,
                    error=error,
                    time=timeout,
                    diagnostics={
                        "repl_uuid": uuid_hex,
                    },
                )
            except Exception as e:
                logger.error("REPL prep failed")
                await manager.destroy_repl(repl)
                raise HTTPException(500, str(e)) from e

            # V1 Component A: inject profiler options just before the first
            # theorem-shaped decl in body. The cache key (above) and DB log
            # (below) use the ORIGINAL body so that an identical snippet hits
            # the cache regardless of whether instrumentation is enabled.
            # Only the REPL receives the instrumented form.
            instrumented_body, _prof_line_shift = _instrument_body(body)
            try:
                resp = await repl.send_timeout(
                    Snippet(id=snippet.id, code=instrumented_body),
                    timeout,
                    infotree=infotree,
                )
                # We retain the original `header_line_count` offset. Messages
                # whose original line falls *after* the inserted prefix are
                # nominally `_prof_line_shift` lines too high for V1 — a 2-line
                # cosmetic drift on error messages that originate inside the
                # theorem proof, not at its signature. V2 will compute a
                # per-message correction once we have a need for line-precise
                # mapping.
                _apply_header_offset(resp, header_line_count)
            except TimeoutError:
                error = f"Lean REPL command timed out in {timeout} seconds"
                uuid_hex = repl.uuid.hex
                await manager.destroy_repl(repl)
                if db.connected:
                    await prisma.proof.create(
                        data={
                            "id": snippet.id,
                            "code": body,
                            "time": timeout,
                            "error": error,
                            "repl": {
                                "connect": {"uuid": uuid_hex},
                            },
                        }  # type: ignore
                    )
                resp = ReplResponse(
                    id=snippet.id,
                    error=error,
                    time=timeout,
                    diagnostics={
                        "repl_uuid": uuid_hex,
                    },
                )
                logger.info(
                    "[{}] Response for [bold magenta]{}[/bold magenta] body →\n{}",
                    repl.uuid.hex[:8],
                    snippet.id,
                    json.dumps(resp.model_dump(exclude_none=True), indent=2),
                )
                emit("TIMEOUT_WALL", cache_hit=False)
                return resp
            except Exception as e:
                logger.exception("Snippet execution failed")
                await manager.destroy_repl(repl)
                raise HTTPException(500, str(e)) from e
            else:
                logger.info(
                    "[{}] Response for [bold magenta]{}[/bold magenta] body →\n{}",
                    repl.uuid.hex[:8],
                    snippet.id,
                    json.dumps(resp.model_dump(exclude_none=True), indent=2),
                )
                await manager.release_repl(repl)
                cache.put(cache_key, resp)
                # Parse Lean's profiler tree out of resp.messages into a
                # phase -> exclusive-self-ms dict. Empty when the profiler
                # didn't fire (e.g. body had no top-level decl, or the
                # instrumented decl errored out before profiling).
                profile_msgs: list = []
                payload = resp.response
                if isinstance(payload, dict):
                    profile_msgs = list(payload.get("messages") or [])
                phase_ms = parse_profile_messages(profile_msgs)
                emit(classify_outcome(resp), cache_hit=False, phase_ms=phase_ms)
                # TODO: Try catch everything DB related
                if db.connected:
                    await prisma.proof.create(
                        data={
                            "id": snippet.id,
                            "code": body,
                            "diagnostics": json.dumps(
                                resp.diagnostics if resp.diagnostics else None
                            ),
                            "response": json.dumps(
                                resp.response if resp.response else None
                            ),
                            "time": resp.time,
                            "error": resp.error,
                            "repl": {
                                "connect": {"uuid": repl.uuid.hex},
                            },
                        }  # type: ignore
                    )
                if not debug:
                    resp.diagnostics = None
                return resp
        except asyncio.CancelledError:
            if repl:
                await manager.destroy_repl(repl)  # Kill REPL on cancel
            raise

    results = await asyncio.gather(*(run_one(s) for s in snippets))
    return list(results)


@router.post(
    "/check",
    response_model=CheckResponse,
    response_model_exclude_none=True,
)
@router.post(
    "/check/",
    response_model=CheckResponse,
    response_model_exclude_none=True,
    include_in_schema=False,  # To not clutter OpenAPI spec.
)
async def check(
    request: CheckRequest,
    raw_request: Request,
    manager: Manager = Depends(get_manager),
    _: str = Depends(require_key),
) -> CheckResponse:
    # V1 Component C: locality fingerprint headers are observation-only V2
    # prep. miniF2F snippets degenerate to size-1 clusters (one theorem per
    # snippet, no Mathlib parent), so V1 simply records them when the client
    # sets them and defaults each to "" otherwise. V2 will use these for
    # Mathlib-side clustering of related call sites and for cross-decl cost
    # attribution; V1 only round-trips them into the JSONL row.
    tracer_headers = {
        "x-worktree-id": raw_request.headers.get("x-worktree-id", ""),
        "x-agent-id": raw_request.headers.get("x-agent-id", ""),
        "x-turn-id": raw_request.headers.get("x-turn-id", ""),
        "x-mathlib-file-path": raw_request.headers.get("x-mathlib-file-path", ""),
        "x-mathlib-namespace": raw_request.headers.get("x-mathlib-namespace", ""),
        "x-mathlib-parent-decl": raw_request.headers.get("x-mathlib-parent-decl", ""),
    }
    task = asyncio.create_task(
        run_checks(
            request.snippets,
            float(request.timeout),
            request.debug,
            manager,
            request.reuse,
            request.infotree,
            tracer_headers=tracer_headers,
        )
    )

    while not task.done():
        if await raw_request.is_disconnected():
            task.cancel()
            raise HTTPException(499, "Client disconnected")
        await asyncio.sleep(0.1)

    results = await task
    return CheckResponse(results=results)
