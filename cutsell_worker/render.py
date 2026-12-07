"""FFmpeg renderer for the clean CutSell draft timeline."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Iterable
import uuid

from .audio_mix_render import AudioMix, build_audio_mix_command
from .caption_render import FONTS_DIR, build_caption_ass
from .contracts import TextOverlay
from .media_overlay_render import (
    CANONICAL_OUTPUT_COLOR_METADATA_FLAGS,
    LocalMediaOverlay,
    build_final_overlay_command,
    write_text_overlay_ass as _write_text_overlay_ass,
)
from .media_probe import MediaProbe, probe_media
from .render_plan import RenderSegment

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


# =============================================================================
# D-266 -- RENDER EXECUTION SAFETY FOUNDATION (offline hardening, no encode
# behavior change on any successful render)
# =============================================================================
#
# Closes exactly the three P0 findings D-265's forensic audit named in this
# file's live execution path: (1) ffmpeg failure evidence (stderr, command,
# return code) was discarded in favor of a bare
# `RuntimeError("ffmpeg_render_failed")`; (2) the live render subprocess had
# no timeout, so a hung/malformed-media ffmpeg could block a paid compute
# worker indefinitely; (3) the renderer wrote directly to the final delivery
# path, so a crash mid-encode could leave a truncated file there,
# indistinguishable from a successful delivery. Nothing below changes any
# codec, filter, resolution, fps, audio parameter, or selection/boundary/
# pacing/finishing behavior -- see docs/CUTSELL_DECISIONS.md D-266.

# --- Stage 5: bounded failure-category vocabulary --------------------------
RENDER_FAILURE_FFMPEG_NONZERO_EXIT = "FFMPEG_NONZERO_EXIT"
RENDER_FAILURE_FFMPEG_TIMEOUT = "FFMPEG_TIMEOUT"
RENDER_FAILURE_OUTPUT_MISSING = "OUTPUT_MISSING"
RENDER_FAILURE_OUTPUT_EMPTY = "OUTPUT_EMPTY"
RENDER_FAILURE_ATOMIC_PROMOTION_FAILED = "ATOMIC_PROMOTION_FAILED"
RENDER_FAILURE_INVALID_OUTPUT_PATH = "INVALID_OUTPUT_PATH"
RENDER_FAILURE_OTHER = "OTHER"

# --- D-266A: canonical, Product-Owner-approved render subprocess timeout ---
# D-266's own forensic found no existing repository convention sized for a
# FULL multi-segment render encode (the closest values -- a 60s
# `_DEFAULT_TIMEOUT_SEC` for the technical post-render QC probes and the
# audio-finishing measurement pass, 90s for the human-boundary-polish
# probes, 120s for the audio-finishing execution pass, a 600s
# `_SUBPROCESS_TIMEOUT_SEC` for the audio-silence and prosodic-audio
# whole-file analysis passes -- are each sized for a bounded, single-
# purpose probe or a whole-file AUDIO analysis pass, never a VIDEO encode)
# and left this seam at `None`, pending a Product Owner decision
# (TIMEOUT_POLICY_PENDING_PRODUCT_OWNER). D-266A activates that decision:
# ONE canonical owner for ONE live ffmpeg render subprocess's own maximum
# duration -- 20 minutes. This is renderer subprocess execution-safety
# policy ONLY: never a whole-job, workflow, queue, upload, measurement, or
# Modal/RunPod timeout, and never reused for an unrelated operation. See
# docs/CUTSELL_DECISIONS.md D-266A.
RENDER_FFMPEG_TIMEOUT_SEC: float = 1200.0

# --- Stage 4/24: bounded stderr/stdout excerpt ------------------------------
# Reuses the bound already established in post_render_media_qc.py's own
# `probe_decode_integrity` (`output.strip()[:2000]`) rather than inventing a
# new one.
_STDERR_EXCERPT_MAX_CHARS = 2000


@dataclass(frozen=True)
class RenderExecutionFailure:
    """D-266 Stage 2: bounded, structured evidence for one render subprocess
    failure. Replaces the previous bare `RuntimeError("ffmpeg_render_failed")`
    / `RuntimeError("ffmpeg_render_missing_output")` strings. Never carries
    the raw command argv or environment -- only a deterministic fingerprint
    of the command is canonical (Stage 2/3/24); this module has no S3/URL/
    credential inputs today (confirmed: no boto3/network-path construction
    anywhere in this file), so stderr/command here structurally cannot carry
    a signed URL or token, but nothing below ever promotes a raw argv string
    to a stored field regardless."""

    error_category: str
    return_code: int | None
    command_fingerprint: str
    executable: str
    stderr_excerpt: str
    stdout_excerpt: str
    timed_out: bool
    timeout_sec: float | None
    output_path: str
    source_identity: tuple[str, ...]


class RenderExecutionError(RuntimeError):
    """Raised everywhere this module used to raise a bare `RuntimeError` on
    a render subprocess/output-publication failure. Still a `RuntimeError`
    subclass (isinstance-compatible with any existing blanket
    `except RuntimeError` caller), but `.failure` now carries the full
    structured `RenderExecutionFailure` instead of a two-word string."""

    def __init__(self, failure: RenderExecutionFailure) -> None:
        super().__init__(f"render_execution_failed:{failure.error_category}")
        self.failure = failure


def _command_fingerprint(command: list[str]) -> str:
    """D-266 Stage 3: deterministic identity of one ffmpeg invocation for
    observability/regression correlation only -- NEVER consulted as policy
    authority anywhere in this module. Reuses this codebase's existing
    SHA-256-based identity-hashing convention (`hashlib.sha256(...).
    hexdigest()[:24]`, established for D-263/D-264's own composition/
    execution identities) rather than inventing a new scheme."""
    normalized = json.dumps(list(command))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def _bounded_excerpt(text: str | bytes | None) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.strip()[:_STDERR_EXCERPT_MAX_CHARS]


def _diagnostics_row(failure: RenderExecutionFailure, *, wall_time_sec: float) -> dict:
    return {
        "execution_status": "FAILED",
        "error_category": failure.error_category,
        "command_fingerprint": failure.command_fingerprint,
        "executable": failure.executable,
        "return_code": failure.return_code,
        "timed_out": failure.timed_out,
        "timeout_sec": failure.timeout_sec,
        "stderr_excerpt": failure.stderr_excerpt,
        "output_path": failure.output_path,
        "wall_time_sec": round(wall_time_sec, 3),
    }


#: Linux refuses one command-line argument longer than 128 KiB ("Argument list too long"). A filter graph longer than
#: this goes to ffmpeg through a script file instead (16 Nov 2026: many smart zooms = long keyframe expressions).
_MAX_INLINE_FILTER = 100_000
_FILTER_SCRIPT_FLAGS = {"-filter_complex": "-filter_complex_script", "-lavfi": "-filter_complex_script",
                        "-vf": "-filter_script:v", "-filter:v": "-filter_script:v", "-af": "-filter_script:a",
                        "-filter:a": "-filter_script:a"}


def _with_filter_scripts(command: list[str], directory: str) -> list[str]:
    """The same command with every too-long filter graph read from a file (same graph, same output)."""
    out = list(command)
    for i in range(len(out) - 1):
        flag = out[i]
        if flag in _FILTER_SCRIPT_FLAGS and len(str(out[i + 1])) > _MAX_INLINE_FILTER:
            path = Path(directory) / f"filter-{i}.txt"
            path.write_text(str(out[i + 1]), encoding="utf-8")
            out[i], out[i + 1] = _FILTER_SCRIPT_FLAGS[flag], str(path)
    return out


def _run(
    command: list[str],
    *,
    output_path: str | Path,
    source_identity: tuple[str, ...] = (),
    timeout_sec: float | None = RENDER_FFMPEG_TIMEOUT_SEC,
    diagnostics: list[dict] | None = None,
) -> None:
    """Execute one ffmpeg command. The SUCCESS path (any render at or under
    `RENDER_FFMPEG_TIMEOUT_SEC`) is byte-for-byte the same behavior as
    before D-266 (run the command, return `None`) -- D-266A activates a
    concrete bound (1200s) here; every live call site relies on this
    default and never overrides it with `None` (D-266A Stage 2: no
    conditional fallback to infinite timeout). Every
    FAILURE path now raises a structured `RenderExecutionError` -- see the
    D-266 section above -- instead of a bare string-message `RuntimeError`."""
    fingerprint = _command_fingerprint(command)
    executable = command[0] if command else ""
    started = time.monotonic()
    script_dir = None
    if any(len(str(arg)) > _MAX_INLINE_FILTER for arg in command):
        script_dir = tempfile.mkdtemp(prefix="cutsell-filter-")
        command = _with_filter_scripts(command, script_dir)
    try:
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        if script_dir:
            shutil.rmtree(script_dir, ignore_errors=True)
        # subprocess.run's own timeout handling already kills the child
        # process before re-raising -- no child is intentionally left
        # running (D-266 Stage 6).
        failure = RenderExecutionFailure(
            error_category=RENDER_FAILURE_FFMPEG_TIMEOUT,
            return_code=None,
            command_fingerprint=fingerprint,
            executable=executable,
            stderr_excerpt=_bounded_excerpt(exc.stderr),
            stdout_excerpt=_bounded_excerpt(exc.stdout),
            timed_out=True,
            timeout_sec=timeout_sec,
            output_path=str(output_path),
            source_identity=source_identity,
        )
        if diagnostics is not None:
            diagnostics.append(_diagnostics_row(failure, wall_time_sec=time.monotonic() - started))
        raise RenderExecutionError(failure) from exc
    wall_time_sec = time.monotonic() - started
    if script_dir:
        shutil.rmtree(script_dir, ignore_errors=True)
    if completed.returncode != 0:
        failure = RenderExecutionFailure(
            error_category=RENDER_FAILURE_FFMPEG_NONZERO_EXIT,
            return_code=completed.returncode,
            command_fingerprint=fingerprint,
            executable=executable,
            stderr_excerpt=_bounded_excerpt(completed.stderr),
            stdout_excerpt=_bounded_excerpt(completed.stdout),
            timed_out=False,
            timeout_sec=timeout_sec,
            output_path=str(output_path),
            source_identity=source_identity,
        )
        if diagnostics is not None:
            diagnostics.append(_diagnostics_row(failure, wall_time_sec=wall_time_sec))
        raise RenderExecutionError(failure)
    if diagnostics is not None:
        diagnostics.append({
            "execution_status": "SUCCESS",
            "command_fingerprint": fingerprint,
            "executable": executable,
            "return_code": completed.returncode,
            "timed_out": False,
            "output_path": str(output_path),
            "wall_time_sec": round(wall_time_sec, 3),
        })


def _job_local_temp_output_path(destination: Path, execution_id: str) -> Path:
    """D-266 Stage 7/8/22: a unique, job-local temp path in the SAME
    directory as `destination` (required for `os.replace` to be atomic) --
    ffmpeg writes here, never to `destination` directly. Keeps
    `destination`'s own suffix as the trailing extension (`preview.mp4` ->
    `.preview.mp4.<execution_id>.rendering.mp4`) so ffmpeg's own
    extension-based muxer inference is unaffected (Stage 22)."""
    return destination.with_name(f".{destination.name}.{execution_id}.rendering{destination.suffix}")


def _validate_output_path(destination: Path) -> None:
    """D-266 Stage 10: fail closed, with a named category, rather than
    handing ffmpeg (or `os.replace`) a path this module can already tell is
    wrong. Does not change behavior for any path that was already valid --
    every existing production caller passes a plain file path."""
    if destination.exists() and destination.is_dir():
        raise RenderExecutionError(RenderExecutionFailure(
            error_category=RENDER_FAILURE_INVALID_OUTPUT_PATH,
            return_code=None, command_fingerprint="", executable="",
            stderr_excerpt="", stdout_excerpt="", timed_out=False, timeout_sec=None,
            output_path=str(destination), source_identity=(),
        ))


def _cleanup_temp_output(temp_output: Path) -> None:
    """D-266 Stage 11: best-effort cleanup of a leftover temp render
    artifact after any failure. Never raises -- a cleanup failure is a
    secondary diagnostic, never allowed to mask the primary failure the
    caller is already propagating. Never touches `destination`, any source
    media, or any other job's temp file (the path is this execution's own
    unique, job-local name)."""
    try:
        if temp_output.exists():
            temp_output.unlink()
    except OSError:
        pass


def _finalize_render_output(
    temp_output: Path,
    destination: Path,
    *,
    output_path: str,
    source_identity: tuple[str, ...],
    diagnostics: list[dict] | None = None,
) -> None:
    """D-266 Stages 7/9/10/12: validate the just-rendered temp file, then
    atomically publish it to `destination`. `os.replace` unconditionally
    overwrites an existing destination (POSIX and Windows alike) --
    preserving this module's existing, unchanged always-overwrite semantics
    (previously ffmpeg's own `-y` flag), just making the publish atomic.
    Raises `RenderExecutionError` on any failure; the caller owns temp
    cleanup on the failure path (this function never deletes `temp_output`
    itself, even when it raises, so a caller-side cleanup always has
    something consistent to act on)."""
    if not temp_output.exists():
        failure = RenderExecutionFailure(
            error_category=RENDER_FAILURE_OUTPUT_MISSING,
            return_code=None, command_fingerprint="", executable="",
            stderr_excerpt="", stdout_excerpt="", timed_out=False, timeout_sec=None,
            output_path=output_path, source_identity=source_identity,
        )
        if diagnostics is not None:
            diagnostics.append(_diagnostics_row(failure, wall_time_sec=0.0))
        raise RenderExecutionError(failure)
    if temp_output.stat().st_size <= 0:
        failure = RenderExecutionFailure(
            error_category=RENDER_FAILURE_OUTPUT_EMPTY,
            return_code=None, command_fingerprint="", executable="",
            stderr_excerpt="", stdout_excerpt="", timed_out=False, timeout_sec=None,
            output_path=output_path, source_identity=source_identity,
        )
        if diagnostics is not None:
            diagnostics.append(_diagnostics_row(failure, wall_time_sec=0.0))
        raise RenderExecutionError(failure)
    try:
        os.replace(temp_output, destination)
    except OSError as exc:
        failure = RenderExecutionFailure(
            error_category=RENDER_FAILURE_ATOMIC_PROMOTION_FAILED,
            return_code=None, command_fingerprint="", executable="",
            stderr_excerpt=_bounded_excerpt(str(exc)), stdout_excerpt="",
            timed_out=False, timeout_sec=None,
            output_path=output_path, source_identity=source_identity,
        )
        if diagnostics is not None:
            diagnostics.append(_diagnostics_row(failure, wall_time_sec=0.0))
        raise RenderExecutionError(failure) from exc
    if diagnostics is not None:
        diagnostics.append({
            "execution_status": "SUCCESS",
            "temp_path": str(temp_output),
            "final_path": str(destination),
            "atomic_promoted": True,
        })


def tighten_trailing_silence(
    segment: RenderSegment,
    *,
    minimum_silence_sec: float = 0.28,
    maximum_trim_sec: float = 12.0,
    edge_tolerance_sec: float = 0.16,
    speech_tail_pad_sec: float = 0.04,
) -> RenderSegment:
    """Remove proven silent post-roll from one selected source segment.

    Human Gold for Video 00 repeatedly marks a finished sentence followed by visible
    pause/mueca/reset before the next useful idea. Earlier stages can miss those visual
    boundaries. The final renderer has one objective signal available for every clip:
    the real source audio. We therefore trim only a silence interval that reaches the
    segment's trailing edge. Internal pauses are untouched and spoken audio is never
    removed.

    The ceiling is deliberately generous. Round 4 proved that long-form raw takes can
    contain more than three seconds of genuine trailing recording-process dead air; the
    previous 3 s guard rejected those objectively silent tails and left them visible in
    the preview. A 12 s cap still prevents an unbounded trim while allowing real creator
    post-roll to be removed.

    Exposed (D-030, no longer private) so `live_boundary_repair.py` can compute the
    SAME per-segment output-timeline durations `render_preview` actually produces --
    one implementation, not a second guess that could silently drift from it.
    """
    if segment.trailing_trim_floor is not None and segment.trailing_trim_floor >= segment.end:
        return segment
    if segment.duration_sec < minimum_silence_sec + 0.35:
        return segment
    probe = probe_media(segment.source_path)
    if not probe.has_audio:
        return segment

    duration = segment.duration_sec
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "info",
        "-ss", f"{segment.start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", segment.source_path,
        "-vn",
        "-af", f"silencedetect=noise=-35dB:d={minimum_silence_sec:.3f}",
        "-f", "null", "-",
    ]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0:
        return segment

    intervals: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in completed.stderr.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            pending_start = float(start_match.group(1))
        end_match = _SILENCE_END_RE.search(line)
        if end_match and pending_start is not None:
            intervals.append((pending_start, float(end_match.group(1))))
            pending_start = None
    if pending_start is not None:
        intervals.append((pending_start, duration))

    trailing = None
    for silence_start, silence_end in intervals:
        silence_duration = max(0.0, silence_end - silence_start)
        reaches_edge = silence_end >= duration - edge_tolerance_sec
        if not reaches_edge or silence_duration < minimum_silence_sec:
            continue
        if trailing is None or silence_start > trailing[0]:
            trailing = (silence_start, silence_end)
    if trailing is None:
        return segment

    silence_start, _ = trailing
    trim_amount = duration - silence_start
    if trim_amount <= 0.0 or trim_amount > maximum_trim_sec:
        return segment

    new_end = segment.start + silence_start + speech_tail_pad_sec
    new_end = min(segment.end, new_end)
    if segment.trailing_trim_floor is not None:
        new_end = max(new_end, min(segment.end, segment.trailing_trim_floor))
    if new_end - segment.start < 0.35 or segment.end - new_end < minimum_silence_sec - 0.05:
        return segment
    return replace(segment, end=new_end)


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _caption_filter(segment: RenderSegment, part: Path) -> str | None:
    text = str(segment.caption_text or "").replace("\x00", "")
    # Collapse ALL whitespace -- including embedded newlines/carriage
    # returns -- into single spaces before this becomes SRT cue body text.
    # This design only ever intends exactly one cue per clip; an
    # unsanitized embedded blank line in caller-supplied caption text would
    # otherwise be interpreted as an SRT cue separator, letting caption
    # text inject a second, attacker-controlled subtitle cue (arbitrary
    # timestamp + text) into the file actually handed to ffmpeg.
    text = " ".join(text.split())
    if not text:
        return None
    text = text[:500]
    preset = str(segment.caption_preset or "classic")
    cues = getattr(segment, "caption_cues", ()) or ()
    if cues:
        # Short timed cues (simple engine): the Editor v2 look -- lower third, bold, four
        # styles -- is described in an .ass file so position and size do not depend on the
        # renderer's defaults.
        body = build_caption_ass(
            cues, getattr(segment, "caption_cue_words", ()) or (),
            preset=preset, duration_sec=float(segment.duration_sec),
            font=str(getattr(segment, "caption_font", "") or ""),
            x=getattr(segment, "caption_x", None), y=getattr(segment, "caption_y", None),
            scale=getattr(segment, "caption_scale", None),
            animation=str(getattr(segment, "caption_animation", "none") or "none"),
        )
        if body:
            styled = part.with_suffix(".ass")
            styled.write_text(body, encoding="utf-8")
            fonts = str(getattr(segment, "caption_fonts_dir", None) or FONTS_DIR)   # her font: CutSell's + hers
            return "subtitles='{}':fontsdir='{}'".format(
                styled.as_posix().replace("'", "\\'"), Path(fonts).as_posix().replace("'", "\\'"))
    subtitle = part.with_suffix(".srt")
    subtitle.write_text(
        f"1\n00:00:00,000 --> {_srt_timestamp(segment.duration_sec)}\n{text}\n",
        encoding="utf-8",
    )
    # One whole-clip caption (drafts without word timings, or text edited by hand): the
    # pre-v2 look. Every v2 preset maps onto one of the two looks this path has.
    if preset in ("clean", "box", "box_light"):
        style = "Fontsize=24,Alignment=2,MarginV=120,BorderStyle=3,Outline=0,Shadow=0,BackColour=&H66000000,PrimaryColour=&H00FFFFFF"
    else:
        style = "Fontsize=24,Alignment=2,MarginV=120,BorderStyle=1,Outline=2,Shadow=0,OutlineColour=&H00000000,PrimaryColour=&H00FFFFFF"
    path = subtitle.as_posix().replace("'", "\\'")
    return f"subtitles='{path}':force_style='{style}'"


# D-094.3 (F14): every hard cut between two source segments is a step in the
# audio waveform. Run 33995806350's PostRenderWatchListenQC flagged 8 of 22
# joins as ABRUPT_AUDIO_DISCONTINUITY (peak sample jumps 573-3719 vs a
# typical 41-153) because the concat step copies streams verbatim with no
# edge treatment. A 12 ms fade-in/fade-out on each segment's OWN edges is a
# purely physical join treatment: it changes no boundary, no timing, no
# selection -- the segment still starts and ends exactly where Boundary put
# it -- it only takes the waveform to zero across the join so the splice is
# click-free. Segments shorter than `_AUDIO_JOIN_FADE_MIN_SEGMENT_SEC` are
# left untouched (a fade would cover a material share of them).
_AUDIO_JOIN_FADE_SEC = 0.012
_AUDIO_JOIN_FADE_MIN_SEGMENT_SEC = 0.20


def _audio_join_fade_filters(duration_sec: float, *, fade_in: float | None = None,
                             fade_out: float | None = None) -> list[str]:
    """`fade_in`/`fade_out` (Overlap audio) widen a side's fade to its audio roll, so the two
    clips of a join crossfade over the overlap; unset, both sides keep the 12 ms anti-click."""
    fade = float(_AUDIO_JOIN_FADE_SEC)
    if fade <= 0.0 or duration_sec < _AUDIO_JOIN_FADE_MIN_SEGMENT_SEC:
        return []
    if fade_in or fade_out:
        roll_in = max(fade, float(fade_in)) if fade_in else fade
        roll_out = max(fade, float(fade_out)) if fade_out else fade
        roll_out_start = max(0.0, float(duration_sec) - roll_out)
        return [f"afade=t=in:st=0:d={roll_in:.3f}", f"afade=t=out:st={roll_out_start:.3f}:d={roll_out:.3f}"]
    fade_out_start = max(0.0, float(duration_sec) - fade)
    return [f"afade=t=in:st=0:d={fade:.3f}", f"afade=t=out:st={fade_out_start:.3f}:d={fade:.3f}"]


def _orientation_filters(segment: RenderSegment) -> list[str]:
    """Editor v4 Mirror / Rotate, applied to the source picture before it is fitted into the
    frame (so captions and overlays drawn later stay upright). Empty when not set, which keeps
    every existing command byte-for-byte."""
    filters: list[str] = []
    if getattr(segment, "mirror", False):
        filters.append("hflip")
    rotation = int(getattr(segment, "rotation", 0) or 0) % 360
    if rotation == 90:
        filters.append("transpose=1")
    elif rotation == 180:
        filters += ["hflip", "vflip"]
    elif rotation == 270:
        filters.append("transpose=2")
    return filters


def _with_orientation(chain_head: str, label: str, segment: RenderSegment) -> str:
    orientation = _orientation_filters(segment)
    if not orientation:
        return chain_head
    return chain_head.replace(label, label + ",".join(orientation) + ",", 1)


MAX_ZOOMS_PER_SEGMENT = 6
_ZOOM_RAMP_SEC = 0.4   # = keyframes.ZOOM_RAMP_SEC (21 Oct)


def _zoom_expression(segment: RenderSegment) -> str | None:
    """Auto Zoom AI: the zoom factor as a function of the segment's own time `t`, a smooth push-in
    (smoothstep) and release for every keyframe inside the segment. None when there is none."""
    terms = []
    for source_time, duration, scale in tuple(getattr(segment, "zoom_keyframes", ()) or ())[: MAX_ZOOMS_PER_SEGMENT * 4]:
        a = float(source_time) - float(segment.start)
        b = min(a + float(duration), float(segment.end) - float(segment.start))
        a = max(0.0, a)
        if b - a < 0.3 or len(terms) >= MAX_ZOOMS_PER_SEGMENT:
            continue
        r = min(_ZOOM_RAMP_SEC, (b - a) / 3)
        up = f"((t-{a:.3f})/{r:.3f})"
        down = f"(({b:.3f}-t)/{r:.3f})"
        ease_up = f"({up}*{up}*(3-2*{up}))"
        ease_down = f"({down}*{down}*(3-2*{down}))"
        envelope = (f"if(lt(t,{a:.3f}),0,if(lt(t,{a + r:.3f}),{ease_up},"
                    f"if(lt(t,{b - r:.3f}),1,if(lt(t,{b:.3f}),{ease_down},0))))")
        terms.append(f"{float(scale) - 1.0:.4f}*{envelope}")
    if not terms:
        return None
    return "1+" + "+".join(terms)


def _zoom_filters(segment: RenderSegment, *, width: int, height: int) -> list[str]:
    """Scale the fitted frame up by the zoom factor (evaluated every frame) and keep the centre."""
    expression = _zoom_expression(segment)
    if expression is None:
        return []
    return [
        f"scale=w='2*trunc(iw*({expression})/2)':h='2*trunc(ih*({expression})/2)':eval=frame",
        f"crop={width}:{height}",
    ]


#: Black border around the frame while it is transformed, so a turned picture shows black corners
#: (the preview's background) instead of stretched edge pixels.
_TRANSFORM_BORDER_PX = 64


def _transform_points(segment: RenderSegment) -> tuple:
    """The segment's transform keyframes; a legacy Auto Zoom push-in becomes its four keyframes
    (keyframes.zoom_to_keyframes: the same smoothstep curve)."""
    from .keyframes import video_track, zoom_to_keyframes

    points = tuple(getattr(segment, "transform_keyframes", ()) or ())
    if points:
        return points
    legacy = tuple(getattr(segment, "zoom_keyframes", ()) or ())[: MAX_ZOOMS_PER_SEGMENT * 4]
    if not legacy:
        return ()
    keys = tuple(k for t, d, sc in legacy for k in zoom_to_keyframes(
        {"source_time": float(t), "duration": float(d), "scale": float(sc), "keyframe_id": f"z{int(float(t) * 1000)}"}))
    return video_track(keys, source_asset_id=segment.source_asset_id, start=float(segment.start) - 10.0,
                       end=float(segment.end) + 10.0)


def _transform_filters(segment: RenderSegment, *, width: int, height: int, fps: int = 30) -> list[str]:
    """Editor v5 transform keyframes (and Auto Zoom AI) on the fitted frame, as ONE perspective
    warp per frame: the picture is scaled by S about the centre, moved by (X, Y) of the frame, and
    turned R degrees clockwise -- the iPhone preview's scaleEffect / offset / rotationEffect.
    Values are smoothstep-interpolated between keyframes (keyframes.py). Time = in / fps + start
    (the source second; `in` counts the segment's frames after `fps=`).

    Build 17 fix: the old scale-then-crop zoom kept the crop at the top-left corner (crop does not
    see the per-frame size), so every Auto Zoom pushed in towards the top-left of the picture."""
    from .keyframes import EXTRA_FIELDS, expression, has_field, is_constant

    points = _transform_points(segment)
    layered = tuple(getattr(segment, "effect_keyframes", ()) or ())
    if layered:
        return _knob_filters(points, segment, width=width, height=height, fps=fps, effects=layered)
    if not points:
        return []
    effects = any(has_field(points, f) for f in EXTRA_FIELDS)
    if (is_constant(points, 1, 1.0) and is_constant(points, 2, 0.0) and is_constant(points, 3, 0.0)
            and is_constant(points, 4, 0.0)) and not effects:
        return []
    if effects:
        return _knob_filters(points, segment, width=width, height=height, fps=fps)
    clock = f"(in/{int(fps)})"
    offset = float(segment.start)
    s = f"({expression(points, 1, offset=offset, var=clock)})"
    x = f"({expression(points, 2, offset=offset, var=clock)})"
    y = f"({expression(points, 3, offset=offset, var=clock)})"
    angle = f"(({expression(points, 4, offset=offset, var=clock)})*PI/180)"
    border = _TRANSFORM_BORDER_PX
    cx, cy = width / 2.0, height / 2.0

    def source(out_x: float, out_y: float) -> tuple[str, str]:
        # src = centre + Rot(-R) * ((out - centre - pan) / S), in the bordered picture.
        dx = f"(({out_x - cx:.1f}-{x}*{width})/{s})"
        dy = f"(({out_y - cy:.1f}-{y}*{height})/{s})"
        return (f"{cx + border:.1f}+{dx}*cos({angle})+{dy}*sin({angle})",
                f"{cy + border:.1f}-{dx}*sin({angle})+{dy}*cos({angle})")

    corners = (source(-border, -border), source(width + border, -border),
               source(-border, height + border), source(width + border, height + border))
    warp = ":".join(f"x{i}='{sx}':y{i}='{sy}'" for i, (sx, sy) in enumerate(corners))
    return [
        f"pad={width + 2 * border}:{height + 2 * border}:{border}:{border}:black",
        f"perspective={warp}:sense=source:eval=frame:interpolation=linear",
        f"crop={width}:{height}:{border}:{border}",
    ]


#: Blur is drawn in these steps (a knob value between two steps uses the nearer one): ffmpeg's blur radius cannot
#: change every frame, so each step is one blur switched on only while the knob is near it.
BLUR_STEPS = (0.08, 0.18, 0.3, 0.45, 0.62, 0.8, 1.0)


def _knob_filters(points, segment, *, width: int, height: int, fps: int, effects=()) -> list[str]:
    """Match motor (5 Dec): the 8-knob picture -- scale, pan, turn, 3D tilt, shake, blur, opacity, brightness --
    as ONE perspective warp per frame plus a stepped blur and a per-frame level filter. The picture's corners
    are moved forward (scale -> tilt with perspective -> turn -> pan, the iPhone's scaleEffect /
    projectionEffect / rotationEffect / offset order), so a tilt leans the picture like a 3D card.

    Shake adds an offset of up to SHAKE_OFFSET of the frame and a turn of SHAKE_DEGREES at shake_speed per
    second, and zooms in by SHAKE_COVER x shake so no edge shows; the iPhone uses the same sines on the
    clip's source seconds."""
    from .keyframes import (BLUR_SIGMA_FRACTION, F_BLUR, F_BRIGHTNESS, F_OPACITY, F_SHAKE, F_SHAKE_SPEED,
                            F_TILT_X, F_TILT_Y, PERSPECTIVE_FOCAL, SHAKE_COVER, SHAKE_DEGREES, SHAKE_OFFSET,
                            expression, field, has_field, value_at)

    from .transitions import compose

    clock = f"(in/{int(fps)})"
    offset = float(segment.start)
    T = f"({clock}+{offset:.4f})"
    points = tuple(points or ())
    effects = tuple(effects or ())

    def uses(index: int) -> bool:
        return has_field(points, index) or has_field(effects, index)

    def e(index: int, var: str = clock) -> str:
        """Her keyframes' value, with the transitions layered on (transitions.compose)."""
        base = f"({expression(points, index, offset=offset, var=var)})"
        if not effects or not has_field(effects, index):
            return base
        fx = f"({expression(effects, index, offset=offset, var=var)})"
        if index in (1, F_OPACITY):
            return f"({base}*{fx})"
        if index in (F_BLUR, F_SHAKE):
            return f"min(1,{base}+{fx})"
        return f"({base}+{fx})"

    shake = e(F_SHAKE) if uses(F_SHAKE) else "0"
    speed = (max(field(p, F_SHAKE_SPEED) for p in points + effects if field(p, F_SHAKE) > 0)
             if uses(F_SHAKE) and any(field(p, F_SHAKE) > 0 for p in points + effects) else 8.0)
    w = 2 * math.pi * speed
    s = f"({e(1)}*(1+{SHAKE_COVER}*{shake}))"
    x = f"({e(2)}+{shake}*{SHAKE_OFFSET}*sin({w:.4f}*{T}))"
    y = f"({e(3)}+{shake}*{SHAKE_OFFSET}*sin({w * 1.3:.4f}*{T}+1.7))"
    angle = f"(({e(4)}+{shake}*{SHAKE_DEGREES}*sin({w * 0.8:.4f}*{T}+0.6))*PI/180)"
    tx = f"({e(F_TILT_X)}*PI/180)" if uses(F_TILT_X) else "0"
    ty = f"({e(F_TILT_Y)}*PI/180)" if uses(F_TILT_Y) else "0"
    border = _TRANSFORM_BORDER_PX
    focal = PERSPECTIVE_FOCAL * max(width, height)
    half_w, half_h = width / 2.0 + border, height / 2.0 + border

    def destination(px: float, py: float) -> tuple[str, str]:
        # p: the padded picture's corner from its centre. Scale, tilt (turn about y, then about x, then a
        # perspective divide), turn on screen, then pan; in the padded canvas.
        sx, sy = f"({px:.1f}*{s})", f"({py:.1f}*{s})"
        x1, z1 = f"({sx}*cos({ty}))", f"(-{sx}*sin({ty}))"
        y2 = f"({sy}*cos({tx})-{z1}*sin({tx}))"
        z2 = f"({sy}*sin({tx})+{z1}*cos({tx}))"
        k = f"({focal:.1f}/({focal:.1f}-{z2}))"
        x3, y3 = f"({x1}*{k})", f"({y2}*{k})"
        return (f"{half_w:.1f}+{x}*{width}+{x3}*cos({angle})-{y3}*sin({angle})",
                f"{half_h:.1f}+{y}*{height}+{x3}*sin({angle})+{y3}*cos({angle})")

    corners = (destination(-half_w, -half_h), destination(half_w, -half_h),
               destination(-half_w, half_h), destination(half_w, half_h))
    warp = ":".join(f"x{i}='{dx}':y{i}='{dy}'" for i, (dx, dy) in enumerate(corners))
    chain = [
        f"pad={width + 2 * border}:{height + 2 * border}:{border}:{border}:black",
        f"perspective={warp}:sense=destination:eval=frame:interpolation=linear",
        f"crop={width}:{height}:{border}:{border}",
    ]
    if uses(F_BLUR):
        n_clock = f"(n/{int(fps)})"
        blur = e(F_BLUR, n_clock)
        start, end = float(segment.start), float(segment.end)
        samples = [compose(value_at(points, start + i * (end - start) / 400.0, F_BLUR) if points else 0.0,
                           value_at(effects, start + i * (end - start) / 400.0, F_BLUR) if effects else 0.0, F_BLUR)
                   for i in range(401)]
        steps = [0.0] + list(BLUR_STEPS)
        for i, step in enumerate(BLUR_STEPS, start=1):
            low = (steps[i - 1] + step) / 2
            high = (step + steps[i + 1]) / 2 if i + 1 < len(steps) else 1.01
            if not any(low <= v < high for v in samples):
                continue                                   # this step is never used: no filter for it
            sigma = max(0.5, step * BLUR_SIGMA_FRACTION * width)
            chain.append(f"gblur=sigma={sigma:.2f}:enable='gte({blur},{low:.4f})*lt({blur},{high:.4f})'")
    if uses(F_OPACITY) or uses(F_BRIGHTNESS):
        n_clock = f"(n/{int(fps)})"
        o = e(F_OPACITY, n_clock) if uses(F_OPACITY) else "1"
        br = e(F_BRIGHTNESS, n_clock) if uses(F_BRIGHTNESS) else "0"
        # luma' = luma x o + br, colour x o: fades to black at o = 0, flashes to white at br = 1.
        chain.append(f"eq=contrast='{o}':brightness='{br}-0.5*(1-{o})':saturation='{o}':eval=frame")
    return chain


def _insert_zoom(video_chain: list[str], segment: RenderSegment, *, width: int, height: int) -> list[str]:
    for index, item in enumerate(video_chain):
        if item.startswith("fps="):
            try:
                fps = int(float(item.split("=", 1)[1].split(",")[0]))
            except ValueError:
                fps = RENDER_FPS_DEFAULT
            zoom = _transform_filters(segment, width=width, height=height, fps=fps)
            lut = getattr(segment, "color_lut_path", None)
            if lut:
                # Mi kit colour filter: on her picture, after the framing, before the captions.
                safe = str(lut).replace("\\", "/").replace(":", "\\:").replace("'", "")
                zoom = list(zoom) + [f"lut3d=file='{safe}':interp=tetrahedral"]
            from .color_adjust import ffmpeg_filters
            zoom = list(zoom) + ffmpeg_filters(getattr(segment, "color_adjust", None))
            return video_chain[: index + 1] + zoom + video_chain[index + 1:] if zoom else video_chain
    return video_chain


def _segment_command(segment: RenderSegment, part: Path, *, vf: str) -> list[str]:
    probe = probe_media(segment.source_path)
    effective_volume = 0.0 if segment.audio_muted else float(segment.audio_volume)
    caption = _caption_filter(segment, part)
    orientation = _orientation_filters(segment)
    if orientation:
        vf = ",".join(orientation + [vf])
    video_filter = f"{vf},{caption}" if caption else vf
    common_video = [
        "-vf", video_filter,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        *CANONICAL_OUTPUT_COLOR_METADATA_FLAGS,
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart",
    ]
    base = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{segment.start:.3f}",
        "-to", f"{segment.end:.3f}",
        "-i", segment.source_path,
    ]
    if probe.has_audio:
        audio_filter = ",".join([f"volume={effective_volume:.3f}", *_audio_join_fade_filters(segment.duration_sec)])
        return base + ["-af", audio_filter] + common_video + [str(part)]
    return base + [
        "-f", "lavfi",
        "-t", f"{segment.duration_sec:.3f}",
        "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-map", "0:v:0",
        "-map", "1:a:0",
    ] + common_video + ["-shortest", str(part)]


# D-097.2 (Renderer owns the output timeline): the previous renderer encoded
# every segment to its own MP4 part and joined the parts with the concat
# DEMUXER in stream-copy mode. Each part carried its own AAC priming frame
# and frame/packet padding, so every join advanced the real output timeline
# by ~20-60 ms more than the segment's duration (measured +41 ms per part on
# a synthetic 12-part render: +450 ms after 11 joins) -- inserted silence at
# every cut, an output 2 % longer than the frozen plan, and, because
# `segment_output_windows` assumed the plan timeline, the post-render
# discontinuity check probing speech tens or hundreds of ms away from the
# real joins (runs 34008386434 / 34029861712: 8-9 false
# ABRUPT_AUDIO_DISCONTINUITY findings per attempt, three wasted 50 ms
# "repairs", NEEDS_HUMAN_REVIEW, no deliverable MP4). One ffmpeg pass with
# the concat FILTER fixes both: every segment is trimmed to an exact,
# frame-aligned duration (video `trim`, audio `apad`+`atrim` to the same
# length) before the join, so the output timeline is exactly the sum of
# `rendered_segment_duration_sec` values and the same function serves the
# QC/perceptual/ladder window mapping. Segment boundaries, selection and
# order are untouched -- this is a purely physical join treatment.
RENDER_FPS_DEFAULT = 30


def rendered_segment_duration_sec(duration_sec: float, *, fps: int = RENDER_FPS_DEFAULT) -> float:
    """The exact length one segment occupies on the output timeline: its
    (already tightened) duration rounded UP to whole output frames, which is
    what the `fps` filter emits for a cut of that length. Audio is padded/
    trimmed to the same value inside the render command."""
    fps = max(1, int(fps))
    frames = max(1, int(math.ceil(float(duration_sec) * fps - 1e-6)))
    return frames / fps


def segment_speed(segment) -> float:
    """Editor v5 clip speed of a render segment (1.0 when unset)."""
    try:
        speed = float(getattr(segment, "speed", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return speed if speed > 0 else 1.0


def segment_output_duration_sec(segment, *, fps: int = RENDER_FPS_DEFAULT) -> float:
    """The exact length a (tightened) segment occupies on the output timeline: its source
    duration divided by its speed, rounded up to whole output frames. For speed 1 this is
    `rendered_segment_duration_sec(segment.duration_sec)` exactly."""
    speed = segment_speed(segment)
    if speed == 1.0:
        return rendered_segment_duration_sec(segment.duration_sec, fps=fps)
    return rendered_segment_duration_sec(segment.duration_sec / speed, fps=fps)


def atempo_filters(speed: float) -> list[str]:
    """Pitch-preserving tempo change as a chain of `atempo` stages, each inside 0.5..2.0
    (3.0 -> atempo=2.0,atempo=1.5; 0.5 -> atempo=0.5). Empty for speed 1."""
    remaining = float(speed)
    if remaining <= 0 or abs(remaining - 1.0) < 1e-9:
        return []
    stages: list[str] = []
    while remaining > 2.0 + 1e-9:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5 - 1e-9:
        stages.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-9:
        stages.append(f"atempo={remaining:g}")
    return stages


def _speed_video_filters(segment, *, fps: int) -> list[str]:
    """Editor v5: retime the segment's finished picture (after orientation, zoom and burned
    captions, so captions stay on their words) and resample it to the output frame rate. Empty for
    speed 1, which keeps every existing command byte for byte."""
    speed = segment_speed(segment)
    if speed == 1.0:
        return []
    return [f"setpts=(PTS-STARTPTS)/{speed:g}", f"fps={fps}"]


def _cross_side_chain(segment: RenderSegment, input_index: int, *, offset: float, width: int, height: int, fps: int,
                      workdir: Path, tag: str) -> list[str]:
    """One side of a two-shot transition drawn exactly like the segment itself (framing, keyframes, colour,
    captions, speed), its clock shifted by `offset` source seconds from the segment's start."""
    chain = [
        f"[{input_index}:v]scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "setsar=1",
        f"fps={fps}",
    ]
    chain[0] = _with_orientation(chain[0], f"[{input_index}:v]", segment)
    chain = _insert_zoom(chain, segment, width=width, height=height)
    at = next(i for i, item in enumerate(chain) if item.startswith("fps="))
    chain.insert(at + 1, f"setpts=PTS-STARTPTS+({offset:.6f})/TB")
    caption = _caption_filter(segment, workdir / f"cross-{tag}.mp4")
    if caption:
        chain.append(caption)
    chain += _speed_video_filters(segment, fps=fps) if segment_speed(segment) != 1.0 else ["setpts=PTS-STARTPTS"]
    return chain


def _joined_label(segments) -> str:
    """`vout` (every command without a two-shot transition stays byte for byte as before), else `vcat`."""
    return "vcat" if any(i > 0 and getattr(seg, "cross_in", None) for i, seg in enumerate(segments)) else "vout"


def _add_cross_transitions(command: list[str], filters: list[str], segments: tuple[RenderSegment, ...],
                           base_label: str, input_index: int, *, width: int, height: int, fps: int,
                           workdir: Path) -> str:
    """6 Dec: two-shot transitions (xfade) laid over the joined video, centred on each cut that has one. The end
    of the part before keeps playing into the window and the next part starts early (frame held when the
    footage has no more): the edit keeps its length, the sound keeps its cut. Returns the final video label."""
    crosses = [i for i, seg in enumerate(segments) if i > 0 and getattr(seg, "cross_in", None)]
    if not crosses:
        return base_label
    positions = _video_timeline_positions(segments, fps=fps)
    label = base_label
    for n, i in enumerate(crosses):
        name, seconds = segments[i].cross_in
        a, b = segments[i - 1], segments[i]
        frame = 1.0 / fps
        half = max(frame, round(float(seconds) / 2 * fps) / fps)
        length = 2 * half
        cut = positions[i]
        # part before: from `half` before its end to `half` after (as far as the footage goes)
        sa, sb = segment_speed(a), segment_speed(b)
        a_from = max(float(a.start), float(a.end) - half * sa)
        a_to = min(float(probe_media(a.source_path).duration_sec), float(a.end) + half * sa)
        command += ["-ss", f"{a_from:.3f}", "-to", f"{max(a_to, a_from + frame):.3f}", "-i", a.source_path]
        chain_a = _cross_side_chain(a, input_index, offset=a_from - float(a.start), width=width, height=height,
                                    fps=fps, workdir=workdir, tag=f"{n}a")
        input_index += 1
        lead_a = max(0.0, half - (float(a.end) - a_from) / sa)          # the part was shorter than half
        if lead_a > 1e-6:
            chain_a.append(f"tpad=start_mode=clone:start_duration={lead_a:.6f}")
        chain_a += [f"tpad=stop_mode=clone:stop_duration={length:.6f}", f"trim=duration={length:.6f}",
                    "setpts=PTS-STARTPTS", f"format=yuv420p[xa{n}]"]
        # part after: from `half` before its start (as far as the footage goes) to `half` after
        b_from = max(0.0, float(b.start) - half * sb)
        b_to = min(float(b.end), float(b.start) + half * sb)
        command += ["-ss", f"{b_from:.3f}", "-to", f"{max(b_to, b_from + frame):.3f}", "-i", b.source_path]
        chain_b = _cross_side_chain(b, input_index, offset=b_from - float(b.start), width=width, height=height,
                                    fps=fps, workdir=workdir, tag=f"{n}b")
        input_index += 1
        lead_b = max(0.0, half - (float(b.start) - b_from) / sb)        # no footage before her start: hold it
        if lead_b > 1e-6:
            chain_b.append(f"tpad=start_mode=clone:start_duration={lead_b:.6f}")
        chain_b += [f"tpad=stop_mode=clone:stop_duration={length:.6f}", f"trim=duration={length:.6f}",
                    "setpts=PTS-STARTPTS", f"format=yuv420p[xb{n}]"]
        filters.append(",".join(chain_a))
        filters.append(",".join(chain_b))
        start = max(0.0, cut - half)
        filters.append(f"[xa{n}][xb{n}]xfade=transition={name}:duration={length - frame / 2:.6f}:offset=0,"
                       f"trim=duration={length:.6f},setpts=PTS-STARTPTS+({start:.6f})/TB[xt{n}]")
        filters.append(f"[{label}][xt{n}]overlay=eof_action=pass:repeatlast=0:"
                       f"enable='between(t,{start:.6f},{start + length - frame / 2:.6f})'[xo{n}]")
        label = f"xo{n}"
    return label


def _concat_render_command(
    segments: tuple[RenderSegment, ...],
    output: Path,
    *,
    width: int,
    height: int,
    fps: int,
    workdir: Path,
) -> list[str]:
    """One ffmpeg invocation: per-input seek + normalize + exact-duration
    trim, then the concat filter, then one encode. `segments` are already
    trailing-silence tightened."""
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    filters: list[str] = []
    input_index = 0
    for index, segment in enumerate(segments):
        probe = probe_media(segment.source_path)
        exact = segment_output_duration_sec(segment, fps=fps)
        command += ["-ss", f"{segment.start:.3f}", "-to", f"{segment.end:.3f}", "-i", segment.source_path]
        video_input = input_index
        input_index += 1
        # D-262 (Visual Finishing EXECUTOR): an optional, already-authorized
        # (D-260 policy -> D-262 executor) pixel-space scale+crop geometry
        # instruction, consumed here BEFORE the existing fit-to-canvas step
        # (D-261 Stage 13's chosen insertion point -- source-pixel-space
        # geometry, zero filtergraph restructuring). `segment.visual_transform`
        # is `None` on every live-produced segment today (`build_render_plan`
        # never assigns it), so this branch is dead in production and the
        # `else` below reproduces today's video chain byte-for-byte. Applied
        # only when the spec's own recorded source dimensions match the
        # PROBED source -- any mismatch fails closed (transform silently
        # skipped, never applied against the wrong geometry) rather than
        # trusting a stale spec.
        visual_transform = segment.visual_transform
        apply_transform = (
            visual_transform is not None
            and visual_transform.source_width == probe.width
            and visual_transform.source_height == probe.height
        )
        if apply_transform:
            video_chain = [
                f"[{video_input}:v]scale={visual_transform.scaled_width}:{visual_transform.scaled_height}",
                f"crop={visual_transform.crop_width}:{visual_transform.crop_height}:"
                f"{visual_transform.crop_x}:{visual_transform.crop_y}",
                f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
                f"fps={fps}",
            ]
        else:
            video_chain = [
                f"[{video_input}:v]scale={width}:{height}:force_original_aspect_ratio=decrease",
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
                f"fps={fps}",
            ]
        video_chain[0] = _with_orientation(video_chain[0], f"[{video_input}:v]", segment)
        video_chain = _insert_zoom(video_chain, segment, width=width, height=height)
        caption = _caption_filter(segment, workdir / f"part-{index:04d}.mp4")
        if caption:
            video_chain.append(caption)
        video_chain += _speed_video_filters(segment, fps=fps)
        video_chain += [f"trim=duration={exact:.6f}", "setpts=PTS-STARTPTS", f"format=yuv420p[v{index}]"]
        filters.append(",".join(video_chain))
        audio_format = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        if probe.has_audio:
            effective_volume = 0.0 if segment.audio_muted else float(segment.audio_volume)
            sound_input = video_input
            clean_path = getattr(segment, "clean_audio_path", None)
            if clean_path:
                # Editor v5: the cleaned sound of this source (same timeline), same window.
                command += ["-ss", f"{segment.start:.3f}", "-to", f"{segment.end:.3f}", "-i", str(clean_path)]
                sound_input = input_index
                input_index += 1
            audio_chain = [
                f"[{sound_input}:a]volume={effective_volume:.3f}",
                *_audio_join_fade_filters(segment.duration_sec),
                *atempo_filters(segment_speed(segment)),
                audio_format,
                f"apad=whole_dur={exact:.6f}",
                f"atrim=duration={exact:.6f}",
                f"asetpts=PTS-STARTPTS[a{index}]",
            ]
        else:
            command += ["-f", "lavfi", "-t", f"{exact:.6f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
            audio_input = input_index
            input_index += 1
            audio_chain = [
                f"[{audio_input}:a]{audio_format}",
                f"atrim=duration={exact:.6f}",
                f"asetpts=PTS-STARTPTS[a{index}]",
            ]
        filters.append(",".join(audio_chain))
    filters.append(
        "".join(f"[v{index}][a{index}]" for index in range(len(segments)))
        + f"concat=n={len(segments)}:v=1:a=1[{_joined_label(segments)}][aout]"
    )
    video_out = _add_cross_transitions(command, filters, segments, _joined_label(segments), input_index, width=width, height=height,
                                       fps=fps, workdir=workdir)
    command += [
        "-filter_complex", ";".join(filters),
        "-map", f"[{video_out}]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        *CANONICAL_OUTPUT_COLOR_METADATA_FLAGS,
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart",
        str(output),
    ]
    return command


def _with_audio_rolls(segments: tuple[RenderSegment, ...]) -> tuple[RenderSegment, ...]:
    """Overlap audio: at each join the clip that ends keeps playing its own source audio for its
    post-roll and the clip that starts begins its audio its pre-roll early; both fade over that
    time (a crossfade). The first clip has no lead and the last no tail; windows never go past
    the source file. Segments without rolls are returned unchanged."""
    if not any(seg.audio_pre_roll > 0 or seg.audio_post_roll > 0 for seg in segments):
        return segments
    output = []
    last = len(segments) - 1
    for index, seg in enumerate(segments):
        pre = float(seg.audio_pre_roll) if index > 0 else 0.0
        post = float(seg.audio_post_roll) if index < last else 0.0
        if segment_speed(seg) != 1.0:
            pre = post = 0.0  # Editor v5: a sped-up/slowed clip keeps hard audio joins
        if pre <= 0.001 and post <= 0.001:
            output.append(seg)
            continue
        probe = probe_media(seg.source_path)
        if not probe.has_audio:
            output.append(seg)
            continue
        audio_start = max(0.0, float(seg.start) - pre)
        audio_end = min(float(probe.duration_sec), float(seg.end) + post)
        output.append(replace(seg, audio_start=audio_start, audio_end=max(audio_end, float(seg.end))))
    return tuple(output)


def render_preview(
    segments: Iterable[RenderSegment],
    output_path: str,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = RENDER_FPS_DEFAULT,
    text_overlays: Iterable[TextOverlay] = (),
    media_overlays: Iterable[LocalMediaOverlay] = (),
    trim_report: list[dict] | None = None,
    execution_diagnostics: list[dict] | None = None,
    audio_mix: AudioMix | None = None,
    progress_bar: bool = False,
) -> str:
    """Render clips, captions, text and photo/video overlay lanes.

    ``progress_bar`` (Auto-anuncio, 7 Dec): a thin blue bar at the top that fills while the video plays; False
    (every draft without it) leaves the commands unchanged.

    ``audio_mix`` (Editor v5, optional): voice/music/sound-effect clips, whole-video volume and
    voice cleanup, mixed in ONE last pass on the composed file (video stream copied). None or a
    no-op mix skips that pass entirely, so every other render is unchanged.

    ``trim_report`` (D-097.E, optional, mutated): one row per segment whose
    trailing edge `tighten_trailing_silence` actually moved -- the renderer's
    last mechanical op is recorded, never silent, so a RAW can attribute
    every exit to its owner (see boundary_engine_pass.py's ownership table).

    ``execution_diagnostics`` (D-266 Stage 23, optional, mutated): one row
    per ffmpeg invocation and one final row for output publication -- see
    `_diagnostics_row`/`_run`/`_finalize_render_output` above. Additive only;
    `None` (the default) reproduces the exact prior calling convention.

    D-266: every ffmpeg write in this function now targets a job-local temp
    path in `output_path`'s own directory, never `output_path` itself; the
    ONLY write to `output_path` is one atomic `os.replace` after the temp
    file is confirmed to exist and be non-empty (see `_finalize_render_
    output`). A crash/kill mid-encode can therefore never leave a truncated
    file at the delivery path. Every failure now raises a structured
    `RenderExecutionError` instead of a bare `RuntimeError`. No codec,
    filter, resolution, fps, or audio parameter changed.
    """
    segment_tuple = []
    for segment in segments:
        tightened = tighten_trailing_silence(segment)
        if trim_report is not None and abs(float(tightened.end) - float(segment.end)) > 1e-6:
            trim_report.append({
                "clip_id": segment.clip_id,
                "render_fragment_id": getattr(segment, "render_fragment_id", None),
                "original_end": round(float(segment.end), 3),
                "tightened_end": round(float(tightened.end), 3),
                "trim_sec": round(float(segment.end) - float(tightened.end), 3),
                "owner": "render.tighten_trailing_silence",
            })
        segment_tuple.append(tightened)
    segment_tuple = _with_audio_rolls(tuple(segment_tuple))
    text_tuple = tuple(text_overlays)
    media_tuple = tuple(media_overlays)
    if not segment_tuple:
        raise ValueError("render requires at least one segment")
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("invalid render geometry")

    destination = Path(output_path)
    _validate_output_path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    execution_id = uuid.uuid4().hex[:12]
    temp_output = _job_local_temp_output_path(destination, execution_id)
    source_identity = tuple(segment.clip_id for segment in segment_tuple)

    try:
        with tempfile.TemporaryDirectory(prefix="cutsell-render-") as directory:
            for segment in segment_tuple:
                if segment.end <= segment.start:
                    raise ValueError(f"invalid render segment {segment.clip_id}")
            has_final_overlays = bool(text_tuple or media_tuple or progress_bar)
            has_audio_mix = audio_mix is not None and not audio_mix.is_noop
            # Editor v5: with an audio mix, the composed picture goes to a scratch file and the mix
            # pass writes the job-local temp output; without one, nothing below changes.
            composed = temp_output if not has_audio_mix else Path(directory) / "composed.mp4"
            # D-266: `joined` is the concat step's own output -- the FINAL
            # job-local temp file when there are no overlays (one encode,
            # same as before D-266), or an intermediate file inside the
            # already-existing scratch `directory` when an overlay pass
            # still has to run on top of it (also unchanged from before).
            joined = composed if not has_final_overlays else Path(directory) / "joined.mp4"
            # D-097.2: one pass, exact frame-aligned per-segment durations, gapless
            # concat filter -- see the module comment above render_preview.
            # Overlap audio joins need independent audio windows; with none (every draft without
            # Overlap audio) this delegates to `_concat_render_command`, byte for byte.
            _run(
                _concat_render_command_with_audio_windows(
                    segment_tuple, joined, width=width, height=height, fps=fps, workdir=Path(directory),
                ),
                output_path=joined, source_identity=source_identity,
                diagnostics=execution_diagnostics,
            )

            if has_final_overlays:
                ass_path = None
                if text_tuple:
                    ass = Path(directory) / "text-overlays.ass"
                    _write_text_overlay_ass(text_tuple, ass, width=width, height=height)
                    ass_path = str(ass)
                _run(
                    build_final_overlay_command(
                        str(joined), str(composed),
                        media_overlays=media_tuple,
                        text_overlays=text_tuple,
                        width=width,
                        height=height,
                        ass_path=ass_path,
                        **({"progress_bar_sec": probe_media(str(joined)).duration_sec} if progress_bar else {}),
                    ),
                    output_path=composed, source_identity=source_identity,
                    diagnostics=execution_diagnostics,
                )

            if has_audio_mix:
                _run(
                    build_audio_mix_command(str(composed), str(temp_output), audio_mix,
                                            duration_sec=probe_media(str(composed)).duration_sec),
                    output_path=temp_output, source_identity=source_identity,
                    diagnostics=execution_diagnostics,
                )

        # D-266 Stages 7/9/12: the ONLY write to `destination` in this whole
        # function -- ffmpeg itself never targets it directly (see
        # `temp_output` above), so a killed/crashed encode can never leave a
        # truncated file AT the delivery path.
        _finalize_render_output(
            temp_output, destination, output_path=str(destination),
            source_identity=source_identity, diagnostics=execution_diagnostics,
        )
    except BaseException:
        _cleanup_temp_output(temp_output)
        raise
    return str(destination)


# =============================================================================
# D-214 -- PACING V2 RENDERER / TIMELINE CONTRACT EXTENSION (OFFLINE ONLY)
# =============================================================================
#
# D-213's own forensic (docs/CUTSELL_DECISIONS.md) named the ONE renderer gap
# blocking J_CUT/L_CUT/MICRO_AUDIO_OVERLAP: `_concat_render_command` trims
# every segment's audio to the SAME exact duration as its video before the
# `concat` filter, so audio and video can never diverge. This section closes
# that gap at the EXECUTION layer only.
#
# ## Ownership contract (binding, structurally enforced below)
#
# Pacing decides transition semantics; the renderer only ever realizes
# whatever `RenderSegment.audio_start`/`.audio_end` geometry it is handed --
# it never inspects a `mode` string, never picks a transition type, never
# runs any eligibility/safety check. `dialogue_pacing_transition_execution_
# diagnostics` below is READ-ONLY reporting (it infers a descriptive mode
# label from the geometry it is given, purely for observability) and can
# never influence what `render_timeline_with_audio_windows` actually
# builds -- the two functions never call each other.
#
# ## NOT live-wired
#
# Nothing in this section is imported or called by `render_preview`,
# `universal_clean_cut.py`, `pipeline.py`, or any other production call
# site. Production's only two live modes remain HARD_CUT/TIGHT_CUT via the
# existing, completely unmodified `render_preview`/`_concat_render_command`
# above. This is test-only execution CAPABILITY, per the D-214 directive's
# own "no live wiring" instruction.
#
# ## Backward compatibility (structural, not incidental)
#
# `RenderSegment.audio_start`/`.audio_end` default to `None` on every
# existing call site (`render_plan.build_render_plan` never sets them).
# `_concat_render_command_with_audio_windows` below detects this (`not
# any(segment.has_independent_audio_window for segment in segments)`) and
# delegates to the EXISTING, byte-for-byte-unchanged `_concat_render_
# command` in that case -- there is no parallel reimplementation of the
# HARD_CUT/TIGHT_CUT path to silently drift from the live one.

AUDIO_TIMELINE_EPSILON_SEC = 1e-6


def validate_audio_window(segment: RenderSegment, *, probe: MediaProbe | None = None) -> None:
    """Fail-closed validation of one segment's own AUDIO source window.
    Raises `ValueError` with an explicit reason; never silently clamps a
    window into range (per D-214's own "no silent semantic clamp"
    instruction). A segment with a default (non-divergent) audio window
    always passes trivially -- this only ever constrains an EXPLICIT
    `audio_start`/`audio_end`."""
    if not segment.has_independent_audio_window:
        return
    audio_start = segment.effective_audio_start
    audio_end = segment.effective_audio_end
    if audio_start < -AUDIO_TIMELINE_EPSILON_SEC:
        raise ValueError(f"invalid_audio_window_negative_start:{segment.clip_id}")
    if audio_end <= audio_start + AUDIO_TIMELINE_EPSILON_SEC:
        raise ValueError(f"malformed_audio_window_end_not_after_start:{segment.clip_id}")
    probe = probe if probe is not None else probe_media(segment.source_path)
    if not probe.has_audio:
        raise ValueError(f"independent_audio_window_requires_source_audio_track:{segment.clip_id}")
    if audio_end > probe.duration_sec + AUDIO_TIMELINE_EPSILON_SEC:
        raise ValueError(
            f"audio_window_exceeds_source_availability:{segment.clip_id}:"
            f"requested_end={audio_end:.3f}:source_duration={probe.duration_sec:.3f}"
        )


def _video_timeline_positions(segments: tuple[RenderSegment, ...], *, fps: int) -> tuple[float, ...]:
    """Cumulative OUTPUT-timeline start position of each segment's own VIDEO
    window -- a pure function of the (already frame-rounded) video
    durations, never of any audio window. This is the one authoritative
    timeline reference both the video graph and the audio graph below are
    placed against; no audio decision on join N can ever move where segment
    N+1's own video (or audio placement baseline) begins (D-214's own
    "multi-join isolation" requirement, satisfied structurally)."""
    positions = [0.0]
    for segment in segments[:-1]:
        positions.append(positions[-1] + segment_output_duration_sec(segment, fps=fps))
    return tuple(positions)


def _audio_placement_sec(segment: RenderSegment, video_position_sec: float) -> float:
    """Where this segment's own AUDIO window begins on the output timeline.
    Identical to `video_position_sec` for every segment with a default
    (non-divergent) audio window -- i.e. today's only behavior. A LEADING
    audio window (`audio_start < start`, the per-segment J-cut primitive)
    shifts this segment's own audio earlier by exactly that lead amount; a
    TRAILING audio window (`audio_end > end`, the per-segment L-cut
    primitive) never changes this segment's OWN placement, only how far its
    audio continues past it. Micro-overlap is simply a small lead and/or
    trail on the same join."""
    lead = max(0.0, segment.start - segment.effective_audio_start)
    return video_position_sec - lead


def _validate_audio_placements(segments: tuple[RenderSegment, ...], *, fps: int) -> tuple[float, ...]:
    """Validate every segment's audio window, then return each segment's
    output-timeline audio placement. Fails closed (raises) if any
    segment's own lead would need to start before timeline zero -- i.e. it
    claims more pre-roll than the entire preceding timeline provides."""
    for segment in segments:
        validate_audio_window(segment)
    video_positions = _video_timeline_positions(segments, fps=fps)
    placements = []
    for segment, video_position in zip(segments, video_positions):
        placement = _audio_placement_sec(segment, video_position)
        if placement < -AUDIO_TIMELINE_EPSILON_SEC:
            raise ValueError(
                f"audio_lead_exceeds_available_timeline:{segment.clip_id}:"
                f"requested_placement={placement:.3f}"
            )
        placements.append(max(0.0, placement))
    return tuple(placements)


def _concat_render_command_with_audio_windows(
    segments: tuple[RenderSegment, ...],
    output: Path,
    *,
    width: int,
    height: int,
    fps: int,
    workdir: Path,
) -> list[str]:
    """D-214: like `_concat_render_command`, but each segment's AUDIO window
    may diverge from its VIDEO window. VIDEO is built EXACTLY as the
    existing function (same `concat` filter, same frame-exact per-segment
    trim) -- visual cut instants are never affected by any audio decision.
    AUDIO is built as an independent per-segment `adelay`-placed stream,
    combined with `amix(normalize=0)`: `normalize=0` is the load-bearing
    correctness property here -- with it, a segment that shares no overlap
    with any neighbor plays at its own unmodified volume for its own full
    duration, mathematically identical to a plain sequential concat; only
    the seconds two segments' own windows actually overlap are ever summed.
    This is why a HARD_CUT/TIGHT_CUT-only plan produces the exact same
    audible result either way, and why one join's overlap can never bleed
    into a join it does not touch."""
    if not any(segment.has_independent_audio_window for segment in segments):
        return _concat_render_command(segments, output, width=width, height=height, fps=fps, workdir=workdir)

    audio_placements = _validate_audio_placements(segments, fps=fps)

    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    video_filters: list[str] = []
    audio_filters: list[str] = []
    input_index = 0

    for index, segment in enumerate(segments):
        probe = probe_media(segment.source_path)
        exact_video = segment_output_duration_sec(segment, fps=fps)

        # --- video input + chain (identical shape to _concat_render_command) ---
        command += ["-ss", f"{segment.start:.3f}", "-to", f"{segment.end:.3f}", "-i", segment.source_path]
        video_input = input_index
        input_index += 1
        video_chain = [
            f"[{video_input}:v]scale={width}:{height}:force_original_aspect_ratio=decrease",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "setsar=1",
            f"fps={fps}",
        ]
        video_chain[0] = _with_orientation(video_chain[0], f"[{video_input}:v]", segment)
        video_chain = _insert_zoom(video_chain, segment, width=width, height=height)
        caption = _caption_filter(segment, workdir / f"part-{index:04d}.mp4")
        if caption:
            video_chain.append(caption)
        video_chain += _speed_video_filters(segment, fps=fps)
        video_chain += [f"trim=duration={exact_video:.6f}", "setpts=PTS-STARTPTS", f"format=yuv420p[v{index}]"]
        video_filters.append(",".join(video_chain))

        # --- audio input + chain (independent window, adelay-placed) ---
        audio_start = segment.effective_audio_start
        audio_end = segment.effective_audio_end
        speed = segment_speed(segment)
        source_audio_duration = max(AUDIO_TIMELINE_EPSILON_SEC, audio_end - audio_start)
        # Editor v5: the audio window plays `speed` times faster, so it lasts source / speed.
        audio_duration = source_audio_duration if speed == 1.0 else source_audio_duration / speed
        placement_ms = max(0, round(audio_placements[index] * 1000.0))
        effective_volume = 0.0 if segment.audio_muted else float(segment.audio_volume)
        audio_format = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        if probe.has_audio:
            sound_path = getattr(segment, "clean_audio_path", None) or segment.source_path
            command += ["-ss", f"{audio_start:.3f}", "-to", f"{audio_end:.3f}", "-i", str(sound_path)]
            audio_input = input_index
            input_index += 1
            lead = max(0.0, segment.start - audio_start)
            trail = max(0.0, audio_end - segment.end)
            audio_chain = [
                f"[{audio_input}:a]volume={effective_volume:.3f}",
                *_audio_join_fade_filters(
                    source_audio_duration,
                    # Only Overlap audio rolls crossfade; J/L-cut windows keep the 12 ms anti-click.
                    fade_in=lead if getattr(segment, "audio_pre_roll", 0) > 0 else None,
                    fade_out=trail if getattr(segment, "audio_post_roll", 0) > 0 else None,
                ),
                *atempo_filters(speed),
                audio_format,
                f"atrim=duration={audio_duration:.6f}",
                "asetpts=PTS-STARTPTS",
                f"adelay={placement_ms}|{placement_ms}[a{index}]",
            ]
        else:
            command += ["-f", "lavfi", "-t", f"{audio_duration:.6f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
            audio_input = input_index
            input_index += 1
            audio_chain = [
                f"[{audio_input}:a]{audio_format}",
                f"atrim=duration={audio_duration:.6f}",
                "asetpts=PTS-STARTPTS",
                f"adelay={placement_ms}|{placement_ms}[a{index}]",
            ]
        audio_filters.append(",".join(audio_chain))

    video_filters.append(
        "".join(f"[v{index}]" for index in range(len(segments))) + f"concat=n={len(segments)}:v=1:a=0[{_joined_label(segments)}]"
    )
    video_out = _add_cross_transitions(command, video_filters, segments, _joined_label(segments), input_index, width=width,
                                       height=height, fps=fps, workdir=workdir)
    audio_filters.append(
        "".join(f"[a{index}]" for index in range(len(segments)))
        + f"amix=inputs={len(segments)}:duration=longest:dropout_transition=0:normalize=0[aout]"
    )
    command += [
        "-filter_complex", ";".join(video_filters + audio_filters),
        "-map", f"[{video_out}]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        *CANONICAL_OUTPUT_COLOR_METADATA_FLAGS,
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart",
        str(output),
    ]
    return command


def render_timeline_with_audio_windows(
    segments: Iterable[RenderSegment],
    output_path: str,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = RENDER_FPS_DEFAULT,
) -> str:
    """D-214's own render entrypoint -- realizes independent per-segment
    audio/video windows (HARD_CUT/TIGHT_CUT/J_CUT/L_CUT/MICRO_AUDIO_OVERLAP
    geometry alike). NOT called by `render_preview` or any production call
    site (see this section's own module-level docstring); test-only
    execution capability. No captions/overlays -- out of this offline
    mechanism-proof task's scope; use `render_preview` for the live,
    fully-featured path."""
    segment_tuple = tuple(segments)
    if not segment_tuple:
        raise ValueError("render requires at least one segment")
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("invalid render geometry")
    for segment in segment_tuple:
        if segment.end <= segment.start:
            raise ValueError(f"invalid render segment {segment.clip_id}")

    destination = Path(output_path)
    _validate_output_path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    execution_id = uuid.uuid4().hex[:12]
    temp_output = _job_local_temp_output_path(destination, execution_id)
    source_identity = tuple(segment.clip_id for segment in segment_tuple)
    try:
        with tempfile.TemporaryDirectory(prefix="cutsell-render-timeline-") as directory:
            _run(
                _concat_render_command_with_audio_windows(
                    segment_tuple, temp_output, width=width, height=height, fps=fps, workdir=Path(directory),
                ),
                output_path=temp_output, source_identity=source_identity,
            )
        _finalize_render_output(
            temp_output, destination, output_path=str(destination), source_identity=source_identity,
        )
    except BaseException:
        _cleanup_temp_output(temp_output)
        raise
    return str(destination)


# --- D-214 execution diagnostics (read-only, never consumed for a decision) --

TRANSITION_HARD_CUT = "HARD_CUT"
TRANSITION_TIGHT_CUT = "TIGHT_CUT"
TRANSITION_J_CUT = "J_CUT"
TRANSITION_L_CUT = "L_CUT"
TRANSITION_MICRO_AUDIO_OVERLAP = "MICRO_AUDIO_OVERLAP"

EXECUTION_STATUS_EXECUTABLE = "EXECUTABLE"
EXECUTION_STATUS_REJECTED = "REJECTED"


def _infer_transition_mode(left: RenderSegment, right: RenderSegment) -> str:
    """A purely DESCRIPTIVE label inferred from geometry already present on
    the two segments -- never a decision. `TIGHT_CUT` vs `HARD_CUT` here is
    a placeholder distinction at the execution layer only (this module has
    no access to Boundary's own already-applied-trim diagnostics the way
    `dialogue_pacing_transition.py`'s live TIGHT_CUT attribution does); real
    Pacing V2 mode selection remains entirely out of this task's scope."""
    right_leads = right.start - right.effective_audio_start > AUDIO_TIMELINE_EPSILON_SEC
    left_trails = left.effective_audio_end - left.end > AUDIO_TIMELINE_EPSILON_SEC
    if right_leads and left_trails:
        return TRANSITION_MICRO_AUDIO_OVERLAP
    if right_leads:
        return TRANSITION_J_CUT
    if left_trails:
        return TRANSITION_L_CUT
    return TRANSITION_HARD_CUT


def dialogue_pacing_transition_execution_diagnostics(
    segments: Iterable[RenderSegment], *, fps: int = RENDER_FPS_DEFAULT,
) -> dict:
    """One row per adjacent pair describing what `render_timeline_with_
    audio_windows` would (or, on a validation failure, would NOT) actually
    execute for that join -- requested vs. actual timing, exact placements,
    and an explicit rejection reason where applicable. Read-only; building
    this diagnostic never renders anything and never mutates `segments`."""
    segment_tuple = tuple(segments)
    rows: list[dict] = []
    try:
        video_positions = _video_timeline_positions(segment_tuple, fps=fps)
        placements = _validate_audio_placements(segment_tuple, fps=fps)
        execution_status = EXECUTION_STATUS_EXECUTABLE
        rejection_reason = None
    except ValueError as exc:
        video_positions = tuple(
            sum(segment_output_duration_sec(s, fps=fps) for s in segment_tuple[:i])
            for i in range(len(segment_tuple))
        )
        placements = tuple(video_positions)
        execution_status = EXECUTION_STATUS_REJECTED
        rejection_reason = str(exc)

    for index in range(len(segment_tuple) - 1):
        left, right = segment_tuple[index], segment_tuple[index + 1]
        left_audio_end_placement = placements[index] + left.audio_duration_sec
        right_audio_start_placement = placements[index + 1]
        overlap_sec = max(0.0, left_audio_end_placement - right_audio_start_placement)
        rows.append({
            "transition_index": index,
            "left_clip_id": left.clip_id,
            "right_clip_id": right.clip_id,
            "mode": _infer_transition_mode(left, right),
            "video_switch_time": round(video_positions[index + 1], 3),
            "left_audio_end_source": round(left.effective_audio_end, 3),
            "right_audio_start_source": round(right.effective_audio_start, 3),
            "left_audio_end_timeline": round(left_audio_end_placement, 3),
            "right_audio_start_timeline": round(right_audio_start_placement, 3),
            "requested_overlap_sec": round(
                max(0.0, (right.start - right.effective_audio_start)) + max(0.0, (left.effective_audio_end - left.end)),
                3,
            ),
            "actual_overlap_sec": round(overlap_sec, 3),
            "timeline_gap_sec": round(max(0.0, right_audio_start_placement - left_audio_end_placement), 3),
            "execution_status": execution_status,
            "fallback_reason": rejection_reason,
        })
    return {
        "schema_version": "cutsell.render_timeline_execution_diagnostics.v1",
        "segment_count": len(segment_tuple),
        "execution_status": execution_status,
        "rejection_reason": rejection_reason,
        "transitions": rows,
    }


# =============================================================================
# D-233 -- AUDIO JOIN TREATMENT RENDERER/TIMING CONTRACT EXECUTION (OFFLINE
# ONLY, NOT LIVE-WIRED)
# =============================================================================
#
# Consumes exactly one `pacing_v2_audio_join_treatment_timing.
# AudioJoinTreatmentTimingPlan` (duck-typed here, never imported, matching
# this module's own existing D-214 execution-diagnostics precedent of
# defining local literal constants rather than a cross-module import) and
# realizes it as a bounded, two-source, AUDIO-ONLY ffmpeg render. This is a
# test/offline execution CAPABILITY -- like `render_timeline_with_audio_
# windows` above, it is NOT imported or called by `render_preview`,
# `universal_clean_cut.py`, `pipeline.py`, or any other production call
# site, has no feature flag, and is used by tests only.
#
# ## Video-timing immutability, structural
#
# This function has NO video-geometry parameter anywhere on its signature
# -- it cannot move a visual cut point by construction, not merely by
# convention. `plan.visual_join_time` is consumed only as a diagnostic
# label for waveform verification (see the test file), never as a video
# position to render.
#
# ## Filter strategy: afade + adelay + amix, never acrossfade
#
# `acrossfade` is a two-input-only filter that would force this function
# to always take exactly two inputs and would own its own internal timing
# model -- unwanted coupling for a shape (AMBIENCE_CARRY_LEFT/RIGHT can be
# ONE-input-only; AMBIENCE_BRIDGE and SHORT_CROSSFADE need two) that
# varies per treatment. `afade` (parameterized IN/OUT envelope, distinct
# constant from the existing fixed 12ms `_AUDIO_JOIN_FADE_SEC` click
# fade), `adelay` (independent per-source output placement, the EXACT
# same primitive `_concat_render_command_with_audio_windows` already uses
# for J_CUT/L_CUT/MICRO_AUDIO_OVERLAP geometry), and `amix(normalize=0)`
# (the same load-bearing "never re-scale, only sum" property that section
# already established) compose cleanly across all four treatment shapes
# with ONE small, deterministic, reused implementation.
#
# ## Technical 12ms click-fade interaction (explicit decision)
#
# The treatment's OWN envelope (a crossfade's fade-out/fade-in, sized to
# `plan.chosen_duration`) already reaches silence smoothly at the treated
# edge -- re-applying the fixed 12ms technical click fade AT THAT SAME
# EDGE would be a redundant, stacked envelope (a fade-within-a-fade,
# though harmless in practice since 12 ms is far shorter than any real
# `chosen_duration`, it is still an unnecessary second envelope). Decision
# (tested): the treatment's own envelope ABSORBS the technical click fade
# at the specific edge it covers; this function never calls `_audio_join_
# fade_filters` at all -- it is a bounded, isolated, two/one-source slice
# render, not a whole-segment render, so there is no "other, untreated
# edge" for it to protect in the first place (that remains the
# unmodified, whole-segment responsibility of `_concat_render_command`/
# `_concat_render_command_with_audio_windows` in any FUTURE live
# integration, entirely out of this task's own scope).

_TREATMENT_SHORT_CROSSFADE = "SHORT_CROSSFADE"
_TREATMENT_AMBIENCE_CARRY_LEFT = "AMBIENCE_CARRY_LEFT"
_TREATMENT_AMBIENCE_CARRY_RIGHT = "AMBIENCE_CARRY_RIGHT"
_TREATMENT_AMBIENCE_BRIDGE = "AMBIENCE_BRIDGE"
_TIMING_SUPPORTED = "SUPPORTED"


def _treatment_envelope_filters(kind: str, duration_sec: float) -> list[str]:
    """Parameterized fade envelope -- distinct constant/purpose from the
    existing fixed `_AUDIO_JOIN_FADE_SEC` (12 ms) technical click fade;
    never reuses that constant, never modifies it. `kind` is `"IN"` or
    `"OUT"`; the WHOLE clip fades across its own full `duration_sec` (a
    treatment slice IS the fade -- there is no untreated remainder inside
    this bounded slice)."""
    d = max(0.0, float(duration_sec))
    if d <= 0.0:
        return []
    if kind == "IN":
        return [f"afade=t=in:st=0:d={d:.6f}"]
    return [f"afade=t=out:st=0:d={d:.6f}"]


def render_audio_join_treatment_preview(
    plan: object,
    output_path: str,
    *,
    left_source_path: str | None = None,
    right_source_path: str | None = None,
    sample_rate: int = 48000,
) -> str:
    """D-233's own bounded, offline, NOT-live-wired executor for exactly
    ONE `AudioJoinTreatmentTimingPlan` (duck-typed -- see module docstring
    section above for why no cross-module import is taken). Produces an
    AUDIO-ONLY output file (a real ffmpeg-encoded audio stream, `.wav` or
    any ffmpeg-supported audio container the caller names via
    `output_path`'s own extension) -- video-timing immutability is
    structural, not merely tested (see above).

    Raises `ValueError` (fails closed, never silently substitutes a
    different treatment) when `plan.timing_status != "SUPPORTED"` or when
    the plan's own treatment requires a source path this call did not
    receive."""
    timing_status = getattr(plan, "timing_status", None)
    if timing_status != _TIMING_SUPPORTED:
        raise ValueError(f"audio_join_treatment_timing_not_supported:{timing_status}")
    treatment = getattr(plan, "treatment")
    chosen_duration = float(getattr(plan, "chosen_duration"))

    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    audio_filters: list[str] = []
    input_index = 0
    labels: list[str] = []

    left_start = getattr(plan, "left_source_audio_start", None)
    if left_start is not None:
        if not left_source_path:
            raise ValueError("audio_join_treatment_missing_left_source_path")
        left_end = float(getattr(plan, "left_source_audio_end"))
        command += ["-ss", f"{float(left_start):.6f}", "-to", f"{left_end:.6f}", "-i", left_source_path]
        filter_parts = []
        if treatment == _TREATMENT_SHORT_CROSSFADE:
            filter_parts += _treatment_envelope_filters("OUT", chosen_duration)
        filter_parts.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
        delay_ms = max(0, round(float(getattr(plan, "left_output_audio_start") or 0.0) * 1000.0))
        filter_parts.append(f"adelay={delay_ms}|{delay_ms}[left]")
        audio_filters.append(f"[{input_index}:a]" + ",".join(filter_parts))
        labels.append("[left]")
        input_index += 1

    right_start = getattr(plan, "right_source_audio_start", None)
    if right_start is not None:
        if not right_source_path:
            raise ValueError("audio_join_treatment_missing_right_source_path")
        right_end = float(getattr(plan, "right_source_audio_end"))
        command += ["-ss", f"{float(right_start):.6f}", "-to", f"{right_end:.6f}", "-i", right_source_path]
        filter_parts = []
        if treatment in (_TREATMENT_SHORT_CROSSFADE, _TREATMENT_AMBIENCE_CARRY_RIGHT):
            filter_parts += _treatment_envelope_filters("IN", chosen_duration)
        filter_parts.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
        delay_ms = max(0, round(float(getattr(plan, "right_output_audio_start") or 0.0) * 1000.0))
        filter_parts.append(f"adelay={delay_ms}|{delay_ms}[right]")
        audio_filters.append(f"[{input_index}:a]" + ",".join(filter_parts))
        labels.append("[right]")
        input_index += 1

    if not labels:
        raise ValueError("audio_join_treatment_no_source_window_in_plan")

    if len(labels) == 1:
        audio_filters.append(f"{labels[0]}anull[aout]")
    else:
        audio_filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0[aout]")

    destination = Path(output_path)
    _validate_output_path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    execution_id = uuid.uuid4().hex[:12]
    temp_output = _job_local_temp_output_path(destination, execution_id)
    source_identity = tuple(label.strip("[]") for label in labels)

    command += [
        "-filter_complex", ";".join(audio_filters),
        "-map", "[aout]",
        str(temp_output),
    ]
    try:
        _run(command, output_path=temp_output, source_identity=source_identity)
        _finalize_render_output(
            temp_output, destination, output_path=str(destination), source_identity=source_identity,
        )
    except BaseException:
        _cleanup_temp_output(temp_output)
        raise
    return str(destination)
