"""Live PostRenderWatchListenQC + bounded physical repair wiring -- D-030.

This is the actual execution-path glue the canonical directive's live order
requires:

    Validated CanonicalEditPlan -> Selection Freeze -> BoundaryEngine
    -> Render actual MP4 -> PostRenderWatchListenQC on that actual file
    -> PASS?
        YES -> final output
        NO physical issue -> targeted Boundary repair -> re-render -> QC again
        NO semantic mismatch -> invalidate candidate / route upstream
                              (BoundaryEngine never touches semantics)

`render_with_post_render_qc` is a drop-in replacement for a bare
`render.render_preview(...)` call: it renders to a LOCAL file, runs every
real check (structural render-plan-vs-edit-plan checks, which need no
media decode, plus D-028's ffmpeg/ffprobe media checks against the actual
local file) BEFORE the caller uploads/packages anything, and only ever
returns a path when the file has genuinely passed. The RunPod worker
already has this file on local disk during the export job -- this never
downloads an artifact back from storage to check it.

## Authority rule, in code

A finding this module treats as "physical" is exactly
`post_render_watch_listen_qc.is_physical_finding_kind` -- everything else
(every `STRUCTURAL_*` kind: a render segment that does not cover, duplicates,
or reorders a `keep_sequence` clip) is treated as a semantic/structural
mismatch: the candidate is invalidated immediately, `BoundaryEngine` is never
asked to "fix" it by trimming, and the caller must route it upstream rather
than deliver it. Only a physical finding is ever routed to
`live_boundary_repair.repair_segment_for_finding`, and only for
`max_attempts` bounded render/QC cycles; exhausting them without a clean
pass reports `NEEDS_HUMAN_REVIEW`, never `PASS`. Global semantic re-
computation (re-running `repair_loop`/`CanonicalEditPlan`) never happens
here -- this module only ever mutates the local `RenderSegment` list it was
given, never `draft.selected` or anything upstream of Boundary.

The structural checks (segment coverage/order/duplication vs. the frozen
CanonicalEditPlan) run ONCE, against attempt 0's own untouched segments,
never again after a physical repair. A physical repair deliberately trims
one segment's edge -- Boundary's own authorized territory, identical in
kind to `render.tighten_trailing_silence`'s existing silence trim -- and
re-running a full-coverage check against an intentionally-shortened segment
would misreport a real Boundary repair as a semantic mismatch, defeating
the physical repair loop entirely. (Found and fixed via this module's own
integration tests, not by inspection -- see
`tests/test_cutsell_live_render_qc.py`.)
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, replace
from typing import Sequence

from .boundary_engine_pass import reconcile_silence_findings
from .canonical_edit_plan import CanonicalEditPlan, build_canonical_edit_plan
from .live_boundary_repair import repair_segment_for_finding, segment_output_windows
from .post_render_media_qc import run_post_render_media_qc
from .post_render_watch_listen_qc import (
    PostRenderFinding,
    PostRenderQCResult,
    check_no_duplicate_render_segments,
    check_render_plan_covers_edit_plan,
    check_render_sequence_matches_edit_plan,
    is_physical_finding_kind,
)
from .render import render_preview
from .render_plan import RenderSegment

DEFAULT_MAX_RENDER_ATTEMPTS = 3


class PostRenderQCFailure(RuntimeError):
    """The rendered candidate did not pass PostRenderWatchListenQC and must
    NOT be delivered/uploaded. Carries the full `LiveRenderQCResult` for
    observability -- callers should surface `result` rather than re-deriving
    the failure reason from the exception message alone."""

    def __init__(self, result: "LiveRenderQCResult"):
        super().__init__(f"post_render_watch_listen_qc_failed:{result.status}")
        self.result = result


@dataclass(frozen=True)
class RenderAttemptRecord:
    render_attempt: int
    plan_id: str
    plan_version: int
    semantic_hash: str
    input_boundary_state: tuple[dict, ...]
    findings: tuple[dict, ...]
    finding_types: tuple[str, ...]  # "physical" | "semantic_structural", one per finding
    repair_requested: bool
    repair_applied: dict | None
    status: str  # "PASS" | "PHYSICAL_FAIL_REPAIRED" | "PHYSICAL_FAIL_UNREPAIRABLE" | "SEMANTIC_MISMATCH"
    # D-094.3 (F13): which physical finding the Boundary repair actually
    # targeted (None when none was repairable) and how many physical
    # findings were examined and found unrepairable before it -- the loop
    # no longer gives up on the FIRST unrepairable finding while a later
    # one had a safe edge trim (run 33995806350: a mid-segment silence sat
    # first in the list and 8 boundary clicks behind it were never tried).
    repair_target: dict | None = None
    unrepairable_finding_count: int = 0
    # D-097.C/E: the renderer's own trailing-silence trims for this attempt
    # (owner-attributed exits) and, for every LINGERING_ACCIDENTAL_SILENCE
    # the QC measured, the source range it maps to plus what the source-level
    # measurement and the post-Freeze Boundary pass knew about it (C-12).
    renderer_trailing_trims: tuple[dict, ...] = ()
    dead_air_reconciliation: tuple[dict, ...] = ()


@dataclass(frozen=True)
class LiveRenderQCResult:
    status: str  # "PASS" | "NEEDS_HUMAN_REVIEW" | "SEMANTIC_MISMATCH_INVALIDATED"
    output_path: str | None
    plan_id: str
    plan_version: int
    semantic_hash: str
    attempts: tuple[RenderAttemptRecord, ...]

    @property
    def deliverable(self) -> bool:
        """The ONE authoritative delivery gate (D-036, item 7): a candidate
        is deliverable if and only if the live render/QC service itself
        reached PASS. Every caller -- `export_job.run_export_job` (which
        already enforces this by raising `PostRenderQCFailure` on anything
        else) and the Video00 RAW validation harness alike -- must derive
        "may this be published as the final candidate" from this single
        property, never re-derive it from `status` string-matching of their
        own."""
        return self.status == "PASS"

    @property
    def delivery_status(self) -> str:
        """Human-readable delivery verdict for diagnostics/observability:
        "DELIVERABLE" or "NOT_DELIVERABLE_<qc status>". Never itself the
        gate a caller should branch on -- use `deliverable` for that; this
        is for logs/reports only."""
        return "DELIVERABLE" if self.deliverable else f"NOT_DELIVERABLE_{self.status}"


def protected_speech_by_clip_id(draft) -> dict[str, tuple[tuple[float, float], ...]]:
    """D-291.6: word intervals (source seconds) per selected clip id, read
    from the frozen draft's own `DraftClip.words`. A clip with no word
    timings is NOT listed: for that clip the repair has no speech evidence,
    so it fails closed on a join-instant probe and trims only a defect
    measured inside the segment's own window."""
    out: dict[str, tuple[tuple[float, float], ...]] = {}
    for clip in getattr(draft, "selected", ()) or ():
        words = tuple(
            (float(word.start), float(word.end))
            for word in (getattr(clip, "words", ()) or ())
            if getattr(word, "end", None) is not None and float(word.end) > float(word.start)
        )
        if words:
            out[str(clip.clip_id)] = words
    return out


def _segment_state(segments: Sequence[RenderSegment]) -> tuple[dict, ...]:
    return tuple({"clip_id": s.clip_id, "start": s.start, "end": s.end} for s in segments)


def _finding_dict(finding: PostRenderFinding) -> dict:
    return dataclasses.asdict(finding)


def _merge_qc_results(*results: PostRenderQCResult) -> PostRenderQCResult:
    findings = tuple(f for result in results for f in result.findings)
    status = "FAIL" if findings else "PASS"
    return PostRenderQCResult(status=status, findings=findings)


def _resolve_edit_plan(draft) -> CanonicalEditPlan:
    """A fresh, structurally-correct CanonicalEditPlan built from the exact
    same draft the render segments came from -- but its plan_version is
    overridden from `draft.diagnostics["canonical_edit_plan"]` when present,
    so this preserves the TRUE repair-loop-derived version history for
    observability rather than silently resetting it to 1. `plan_id`/
    `semantic_hash` are derived identically either way (both are pure
    functions of `draft.selected`'s text content), so this never disagrees
    with the plan FinalEditReviewer actually reviewed and Freeze recorded."""
    edit_plan = build_canonical_edit_plan(draft)
    stored = (draft.diagnostics or {}).get("canonical_edit_plan") or {}
    plan_id = str(stored.get("plan_id") or edit_plan.plan_id)
    plan_version = int(stored.get("plan_version") or edit_plan.plan_version)
    return replace(edit_plan, plan_id=plan_id, plan_version=plan_version)


def frozen_visual_pause_windows(draft, segments, output_windows):
    """Only a frozen wordless selection can authorize silent output frames."""
    frozen_visual = {tuple(span) for span in
                     ((draft.diagnostics or {}).get("selection_boundary_contract") or {})
                     .get("visual_only_source_spans", ())}
    windows = [(max(0.0, window[0] - .04), window[1] + .04)
               for seg, window in zip(segments, output_windows)
               if seg.audio_muted and (
                   str(seg.clip_id), str(seg.source_asset_id),
                   next((int(clip.source_order) for clip in draft.selected
                         if clip.clip_id == seg.clip_id), -1),
                   float(seg.start), float(seg.end)) in frozen_visual]
    merged = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


def user_placed_windows(draft, segments, output_windows):
    """Editor v4: output windows the creator filled by hand -- a full-screen B-roll video from the
    phone (its whole window) and the tail of a clip whose end was dragged out by hand (after its
    last spoken word). Editor v5 adds: a clip the creator sped up or slowed down (its whole
    window), a spoken clip the creator muted (its whole window), and the whole timeline when the
    creator turned the video's own volume to 0. Never anything the cut engine chose: engine
    material at speed 1 and normal volume is judged exactly as before."""
    video_volume = getattr(draft, "video_volume", 1.0)
    # Build 17: the Volume panel's "Whole video" Mute / 0 % silences everything on purpose.
    master_silent = bool(getattr(draft, "master_muted", False)) or float(getattr(draft, "master_volume", 1.0)) == 0.0
    if output_windows and (master_silent or (video_volume is not None and float(video_volume) == 0.0)):
        return ((float(output_windows[0][0]), float(output_windows[-1][1])),)
    user_sources = set(getattr(draft, "user_media_source_ids", ()) or ())
    manual = {clip.clip_id: clip for clip in draft.selected if getattr(clip, "manual_end", False)}
    muted_spoken = {clip.clip_id for clip in draft.selected
                    if getattr(clip, "audio_muted", False) and (clip.words or str(clip.text or "").strip())}
    windows = []
    for seg, (out_start, out_end) in zip(segments, output_windows):
        if seg.source_asset_id in user_sources:
            windows.append((out_start, out_end))
            continue
        if float(getattr(seg, "speed", 1.0) or 1.0) != 1.0:
            windows.append((out_start, out_end))
            continue
        if seg.audio_muted and (seg.clip_id in muted_spoken
                                or getattr(seg, "parent_semantic_clip_id", None) in muted_spoken):
            windows.append((out_start, out_end))
            continue
        clip = manual.get(seg.clip_id)
        if clip is None:
            continue
        spoken_end = max((float(w.end) for w in clip.words if seg.start <= float(w.end) <= seg.end + 1e-6),
                         default=float(seg.start))
        tail_start = out_start + max(0.0, spoken_end - float(seg.start))
        if out_end - tail_start > 0.05:
            windows.append((tail_start, out_end))
    return tuple(windows)


def render_with_post_render_qc(
    draft,
    segments: Sequence[RenderSegment],
    output_path: str,
    *,
    text_overlays=(),
    media_overlays=(),
    max_attempts: int = DEFAULT_MAX_RENDER_ATTEMPTS,
    protected_pause_windows: Sequence[tuple[float, float]] = (),
    audio_mix=None,
    progress_bar: bool = False,
) -> LiveRenderQCResult:
    """Render `segments` to `output_path` and run the full live
    PostRenderWatchListenQC + bounded physical repair loop against that
    ACTUAL local file before any caller uploads/packages it. See module
    docstring for the exact required order and authority rule."""
    edit_plan = _resolve_edit_plan(draft)
    current_segments = tuple(segments)
    attempts: list[RenderAttemptRecord] = []
    # D-291.6: the frozen draft's own word timings are the speech evidence
    # every physical repair must respect -- built once here from the
    # selected clips so `repair_segment_for_finding` never trims into a
    # word and never trims a join-instant probe without evidence of room.
    protected_speech = protected_speech_by_clip_id(draft)

    for attempt_index in range(max_attempts):
        trailing_trims: list[dict] = []
        render_preview(
            current_segments, output_path, text_overlays=text_overlays, media_overlays=media_overlays,
            trim_report=trailing_trims, **({"audio_mix": audio_mix} if audio_mix is not None else {}),
            **({"progress_bar": True} if progress_bar else {}),
        )
        trims = tuple(trailing_trims)

        # Structural checks validate that THIS segment SET correctly
        # represents the frozen CanonicalEditPlan's clip membership and
        # order -- a question settled once, against the plan's own frozen
        # segments, before any physical repair. A physical repair
        # deliberately trims one segment's edge (Boundary's own authorized
        # territory, identical in kind to `tighten_trailing_silence`'s
        # existing silence trim) -- re-running a full-coverage check against
        # an intentionally-trimmed segment would misreport a real Boundary
        # repair as a semantic mismatch and defeat the physical repair loop
        # entirely. So this only runs on the FIRST attempt, before any
        # repair has touched `current_segments`.
        if attempt_index == 0:
            structural = _merge_qc_results(
                check_render_plan_covers_edit_plan(current_segments, edit_plan),
                check_render_sequence_matches_edit_plan(current_segments, edit_plan),
                check_no_duplicate_render_segments(current_segments),
            )
            if structural.status == "FAIL":
                attempts.append(RenderAttemptRecord(
                    render_attempt=attempt_index + 1,
                    plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                    input_boundary_state=_segment_state(current_segments),
                    findings=tuple(_finding_dict(f) for f in structural.findings),
                    finding_types=("semantic_structural",) * len(structural.findings),
                    repair_requested=False, repair_applied=None, status="SEMANTIC_MISMATCH",
                ))
                return LiveRenderQCResult(
                    status="SEMANTIC_MISMATCH_INVALIDATED", output_path=None,
                    plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                    attempts=tuple(attempts),
                )

        output_windows = segment_output_windows(current_segments)
        boundary_timestamps = [w[1] for w in output_windows[:-1]]
        # Only a frozen, explicitly selected wordless visual scene can
        # authorize expected silence. Verify its source interval against the
        # Freeze record before exempting any output time from silence QC.
        # AAC frame rounding is bounded to one frame inside the shared helper.
        merged_visual_windows = frozen_visual_pause_windows(draft, current_segments, output_windows)
        media = run_post_render_media_qc(
            output_path,
            boundary_timestamps=boundary_timestamps,
            protected_pause_windows=(*protected_pause_windows, *merged_visual_windows),
            user_placed_windows=user_placed_windows(draft, current_segments, output_windows),
        )
        reconciliation = reconcile_silence_findings(draft, current_segments, media.findings, output_windows)

        if media.status == "PASS":
            attempts.append(RenderAttemptRecord(
                render_attempt=attempt_index + 1,
                plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                input_boundary_state=_segment_state(current_segments),
                findings=(), finding_types=(), repair_requested=False, repair_applied=None, status="PASS",
                renderer_trailing_trims=trims,
            ))
            return LiveRenderQCResult(
                status="PASS", output_path=output_path,
                plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                attempts=tuple(attempts),
            )

        non_physical = [f for f in media.findings if not is_physical_finding_kind(f.kind)]
        if non_physical:
            attempts.append(RenderAttemptRecord(
                render_attempt=attempt_index + 1,
                plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                input_boundary_state=_segment_state(current_segments),
                findings=tuple(_finding_dict(f) for f in media.findings),
                finding_types=tuple(
                    "physical" if is_physical_finding_kind(f.kind) else "semantic_structural" for f in media.findings
                ),
                repair_requested=False, repair_applied=None, status="SEMANTIC_MISMATCH",
                renderer_trailing_trims=trims, dead_air_reconciliation=reconciliation,
            ))
            return LiveRenderQCResult(
                status="SEMANTIC_MISMATCH_INVALIDATED", output_path=None,
                plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                attempts=tuple(attempts),
            )

        # Every remaining finding is physical -- attempt ONE targeted,
        # Boundary-only repair per attempt: the FIRST finding (in QC order)
        # that has a safe edge trim. D-094.3 (F13): a finding with no safe
        # repair (e.g. a mid-segment silence) no longer ends the loop while
        # later findings in the same list could still be repaired; the loop
        # stays bounded by `max_attempts` exactly as before.
        repair = None
        target_finding = None
        unrepairable = 0
        for candidate in media.findings:
            repair = repair_segment_for_finding(
                current_segments, candidate, protected_speech_by_clip_id=protected_speech,
            )
            if repair is not None:
                target_finding = candidate
                break
            unrepairable += 1
        if repair is None:
            attempts.append(RenderAttemptRecord(
                render_attempt=attempt_index + 1,
                plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
                input_boundary_state=_segment_state(current_segments),
                findings=tuple(_finding_dict(f) for f in media.findings),
                finding_types=("physical",) * len(media.findings),
                repair_requested=True, repair_applied=None, status="PHYSICAL_FAIL_UNREPAIRABLE",
                repair_target=None, unrepairable_finding_count=unrepairable,
                renderer_trailing_trims=trims, dead_air_reconciliation=reconciliation,
            ))
            break

        new_segments, repair_attempt = repair
        attempts.append(RenderAttemptRecord(
            render_attempt=attempt_index + 1,
            plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
            input_boundary_state=_segment_state(current_segments),
            findings=tuple(_finding_dict(f) for f in media.findings),
            finding_types=("physical",) * len(media.findings),
            repair_requested=True, repair_applied=dataclasses.asdict(repair_attempt), status="PHYSICAL_FAIL_REPAIRED",
            repair_target=_finding_dict(target_finding), unrepairable_finding_count=unrepairable,
            renderer_trailing_trims=trims, dead_air_reconciliation=reconciliation,
        ))
        current_segments = new_segments

    return LiveRenderQCResult(
        status="NEEDS_HUMAN_REVIEW", output_path=None,
        plan_id=edit_plan.plan_id, plan_version=edit_plan.plan_version, semantic_hash=edit_plan.semantic_hash,
        attempts=tuple(attempts),
    )
