"""Build a source-safe render plan from an editable CutSell draft."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Mapping, Tuple

from .contracts import DraftTimeline

if TYPE_CHECKING:  # pragma: no cover -- type-only, avoids a new hard runtime
    # dependency from render_plan.py onto the D-262 executor module (this
    # file otherwise only imports .contracts).
    from .visual_finishing_executor import VisualTransformSpec


@dataclass(frozen=True)
class RenderSegment:
    clip_id: str
    source_asset_id: str
    source_path: str
    start: float
    end: float
    audio_muted: bool = False
    audio_volume: float = 1.0
    caption_text: str = ""
    caption_preset: str = "classic"
    caption_animation: str = "none"
    # D-036: physical-fragment provenance carried through from the DraftClip
    # this segment was built from -- see contracts.py's DraftClip fields and
    # effective_render_fragment_id/effective_parent_semantic_clip_id for the
    # full identity contract. This is the "PhysicalRenderPlan" representation
    # (already existed as RenderSegment/build_render_plan); CanonicalEditPlan
    # remains the semantic source of truth and is never rewritten into these
    # physical terms.
    render_fragment_id: str | None = None
    parent_semantic_clip_id: str | None = None
    fragment_index: int | None = None
    fragment_count: int | None = None
    boundary_reason: str | None = None
    # D-214 (Pacing V2 renderer/timeline contract, OFFLINE ONLY -- no live
    # caller sets these; `build_render_plan` below never assigns them, so
    # every existing production segment keeps `audio_start`/`audio_end`
    # `None` and therefore an audio window IDENTICAL to `start`/`end`,
    # exactly today's behavior). `start`/`end` remain the canonical VIDEO
    # source window, unchanged in meaning. `audio_start`/`audio_end`, when
    # explicitly set (test-only today), let a segment's own AUDIO source
    # window diverge from its video window: `audio_start < start` is a
    # leading audio window (this segment's own audio begins before its own
    # video -- the per-segment primitive under a J-cut, from the RIGHT
    # segment's point of view); `audio_end > end` is a trailing audio
    # window (this segment's own audio continues after its own video ends
    # -- the per-segment primitive under an L-cut, from the LEFT segment's
    # point of view). A small instance of either (or both) on the same
    # join is a micro audio overlap. This is a pure DATA contract -- no
    # mode label, no eligibility decision, no threshold lives here; the
    # renderer only ever realizes whatever window it is given (see
    # `render.py`'s own "no mode selection logic" contract).
    audio_start: float | None = None
    audio_end: float | None = None
    # D-262 (Visual Finishing EXECUTOR, OFFLINE ONLY -- no live caller sets
    # this; `build_render_plan` below never assigns it, so every existing
    # production segment keeps `visual_transform` `None` and the renderer's
    # video chain is therefore byte-identical to today's output). When
    # explicitly set (test-only today), a `VisualTransformSpec` is a pure,
    # already-authorized (D-260 policy -> D-262 executor) pixel-space
    # scale+crop geometry instruction consumed by `render.py`'s own
    # filtergraph construction -- never invented by the renderer itself,
    # matching this file's existing `audio_start`/`audio_end` precedent
    # exactly.
    visual_transform: "VisualTransformSpec | None" = None
    # An upstream-authorized visual interval is not silent recording slack.
    # Renderer may trim after this source time, never through it.
    trailing_trim_floor: float | None = None
    # Simple engine only (draft.diagnostics["engine"] == "simple"): short timed caption cues
    # for this segment, as (start, end, text) in seconds RELATIVE to the segment's own start.
    # Empty for every other draft, which keeps the single whole-clip caption exactly as before.
    # Simple-engine clips run many seconds; one cue for the whole clip would put the entire
    # paragraph on screen at once.
    caption_cues: Tuple[Tuple[float, float, str], ...] = ()
    # Per-word timings of each cue above (same order, same length); only the Highlight caption
    # looks read them, to colour the word being spoken.
    caption_cue_words: Tuple[Tuple[Tuple[float, float, str], ...], ...] = ()
    # Caption typeface key (caption_render.CAPTION_FONTS); "" = the default face.
    caption_font: str = ""
    # Caption placement / size for the whole video; None = the default (caption_render).
    caption_x: float | None = None
    caption_y: float | None = None
    caption_scale: float | None = None
    # Editor v4 whole-video orientation (contracts.DraftTimeline.mirror / rotation).
    mirror: bool = False
    rotation: int = 0
    # Overlap audio: source audio this segment may play before its start / after its end
    # (0 = hard cut). Turned into an audio window by render_preview, after trailing-silence trim.
    audio_pre_roll: float = 0.0
    audio_post_roll: float = 0.0
    # Auto Zoom AI: (source_time, duration, scale) of the zooms on this segment's source; the
    # renderer draws the ones that fall inside the segment.
    zoom_keyframes: tuple = ()
    # Editor v5 clip speed (contracts.DraftClip.speed). `start`/`end` stay the SOURCE window; the
    # segment occupies (end - start) / speed on the output timeline. 1.0 renders exactly as before.
    speed: float = 1.0
    # Editor v5 (build 17): transform keyframes of this clip, (source_time, scale, x, y, rotation)
    # in SOURCE seconds (keyframes.py). When set they replace `zoom_keyframes`.
    transform_keyframes: tuple = ()
    # Match motor (5 Dec): the transitions' knob bursts on this clip (transitions.effect_track), same point
    # shape, in SOURCE seconds; layered on transform_keyframes by transitions.compose.
    effect_keyframes: tuple = ()
    # Mi kit (5 Dec): local path of her colour filter (.cube), drawn on the video picture (not on graphics).
    color_lut_path: str | None = None
    # 6 Dec: the whole video's colour adjustments (color_adjust.ColorAdjust), after the colour filter.
    color_adjust: object = None
    # 6 Dec: folder with CutSell's fonts + HER caption font (export_job._with_caption_font), else FONTS_DIR.
    caption_fonts_dir: str | None = None
    # 6 Dec: a two-shot transition INTO this segment from the one before: (ffmpeg xfade name, seconds) or None.
    cross_in: tuple | None = None
    # Editor v5 (build 17): the cleaned version of this source's sound (same timeline as the
    # source), played instead of the source's own audio. None = the source's own audio.
    clean_audio_path: str | None = None

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def effective_audio_start(self) -> float:
        """The AUDIO source window's start -- `audio_start` when explicitly
        set, else identical to the VIDEO window's own `start` (today's only
        behavior on every live-produced `RenderSegment`)."""
        return self.start if self.audio_start is None else float(self.audio_start)

    @property
    def effective_audio_end(self) -> float:
        """The AUDIO source window's end -- `audio_end` when explicitly
        set, else identical to the VIDEO window's own `end`."""
        return self.end if self.audio_end is None else float(self.audio_end)

    @property
    def has_independent_audio_window(self) -> bool:
        """True only when this segment's own audio window has been
        DELIBERATELY set to diverge from its video window -- never true for
        any segment `build_render_plan` produces today."""
        return self.audio_start is not None or self.audio_end is not None

    @property
    def audio_duration_sec(self) -> float:
        return max(0.0, self.effective_audio_end - self.effective_audio_start)


def _can_coalesce(left: RenderSegment, right: RenderSegment, *, tolerance_sec: float = 0.05) -> bool:
    """Return True when a hard cut would be visually/media-equivalent to continuity.

    Two selected clips that touch in the same source should not be rendered as two
    separate files and concatenated again. That creates a redundant decoder/encoder
    boundary at the exact same source frame and can show up as a visible jump even
    though the creator never stopped. Keep separate segments only when playback or
    caption settings materially differ.

    D-214: never coalesce across a join where either segment carries a
    DELIBERATE, non-default audio window (`has_independent_audio_window`).
    Such a window is a live Pacing V2 transition plan physically realized
    on this exact pair -- merging the two segments into one would silently
    erase that plan (D-213's own "coalesce interaction" forensic finding)
    rather than ever produce a wrong result; failing to merge is always the
    safe direction. No existing production segment ever sets this field, so
    this guard changes nothing about today's live coalescing behavior.
    """
    # Freeze and silence QC need each explicit action's original clip identity
    # and source interval. Joining adjacent muted actions would erase that
    # mapping even though the decoded pixels look continuous.
    if any(seg.audio_muted and seg.trailing_trim_floor is not None
           and seg.trailing_trim_floor >= seg.end for seg in (left, right)):
        return False
    if left.has_independent_audio_window or right.has_independent_audio_window:
        return False
    if left.source_asset_id != right.source_asset_id or left.source_path != right.source_path:
        return False
    if abs(float(right.start) - float(left.end)) > tolerance_sec:
        return False
    if left.audio_muted != right.audio_muted or abs(left.audio_volume - right.audio_volume) > 1e-6:
        return False
    if abs(float(getattr(left, "speed", 1.0)) - float(getattr(right, "speed", 1.0))) > 1e-9:
        return False  # different speeds are two different playback treatments
    if getattr(left, "mirror", False) != getattr(right, "mirror", False):
        return False  # a mirrored clip next to a plain one keeps its own segment
    if int(getattr(left, "rotation", 0) or 0) != int(getattr(right, "rotation", 0) or 0):
        return False  # Editor v5: a clip turned on its own keeps its own segment
    if (getattr(left, "transform_keyframes", ()) or getattr(right, "transform_keyframes", ())
            or getattr(left, "effect_keyframes", ()) or getattr(right, "effect_keyframes", ())):
        return False  # keyframes belong to their own clip (held at its edges)
    if getattr(left, "clean_audio_path", None) != getattr(right, "clean_audio_path", None):
        return False
    if getattr(right, "cross_in", None):
        return False  # a two-shot transition needs the cut
    if (left.caption_preset, left.caption_font, left.caption_x, left.caption_y, left.caption_scale,
            getattr(left, "caption_animation", "none")) != (
            right.caption_preset, right.caption_font, right.caption_x, right.caption_y, right.caption_scale,
            getattr(right, "caption_animation", "none")):
        return False
    # Different active caption payloads still need independent timing in the current
    # render contract. Empty captions are safe to coalesce and are the common Clean Cut
    # preview path.
    if left.caption_text != right.caption_text and (left.caption_text or right.caption_text):
        return False
    return True


def _coalesce_contiguous_segments(segments: Tuple[RenderSegment, ...]) -> Tuple[RenderSegment, ...]:
    if len(segments) <= 1:
        return segments
    output: list[RenderSegment] = []
    for current in segments:
        if output and _can_coalesce(output[-1], current):
            previous = output[-1]
            floors = [f for f in (previous.trailing_trim_floor, current.trailing_trim_floor) if f is not None]
            output[-1] = replace(previous, end=max(previous.end, current.end),
                                 trailing_trim_floor=max(floors) if floors else None,
                                 audio_post_roll=current.audio_post_roll)
            continue
        output.append(current)
    return tuple(output)


CAPTION_CUE_MAX_WORDS = 3
CAPTION_CUE_MAX_GAP_SEC = 0.45
CAPTION_CUE_TAIL_HOLD_SEC = 0.30


def timed_caption_word_groups(clip, max_words: int = CAPTION_CUE_MAX_WORDS) -> Tuple[Tuple[float, float, Tuple[Tuple[float, float, str], ...]], ...]:
    """Groups of up to three spoken words with their own on-screen window, relative to the
    clip start: (cue_start, cue_end, ((word_start, word_end, word), ...)). A group closes at
    three words, at punctuation, or at a pause. Each cue stays up until the next one starts
    (short hold after the last word otherwise), so text does not flicker between words.
    Returns () when the clip has no word timings or its caption was edited by hand
    (caption_text no longer equals the spoken text): the caller then falls back to the
    single whole-clip caption."""
    words = [w for w in (clip.words or ()) if float(w.end) > float(w.start)]
    if not words:
        return ()
    if " ".join(str(clip.caption_text or "").split()) != " ".join(str(clip.text or "").split()):
        return ()
    start, end = float(clip.start), float(clip.end)
    groups: list[list] = []
    current: list = []
    for word in words:
        if float(word.end) <= start or float(word.start) >= end:
            continue
        if current and float(word.start) - float(current[-1].end) > CAPTION_CUE_MAX_GAP_SEC:
            groups.append(current); current = []
        current.append(word)
        if len(current) >= max(1, int(max_words or CAPTION_CUE_MAX_WORDS)) or str(word.text).rstrip().endswith((".", "?", "!", ",")):
            groups.append(current); current = []
    if current:
        groups.append(current)
    cues = []
    for index, group in enumerate(groups):
        cue_start = max(0.0, float(group[0].start) - start)
        last_end = float(group[-1].end) - start
        if index + 1 < len(groups):
            next_start = float(groups[index + 1][0].start) - start
            cue_end = min(next_start, last_end + CAPTION_CUE_TAIL_HOLD_SEC * 2)
        else:
            cue_end = last_end + CAPTION_CUE_TAIL_HOLD_SEC
        cue_end = min(cue_end, end - start)
        text = " ".join(str(word.text) for word in group)
        if cue_end - cue_start >= 0.05 and text.strip():
            cues.append((round(cue_start, 3), round(cue_end, 3), tuple(
                (round(max(0.0, float(word.start) - start), 3), round(float(word.end) - start, 3), str(word.text))
                for word in group
            )))
    return tuple(cues)


def timed_caption_cues(clip) -> Tuple[Tuple[float, float, str], ...]:
    """(cue_start, cue_end, text) for each group of `timed_caption_word_groups`."""
    return tuple(
        (cue_start, cue_end, " ".join(word for _s, _e, word in words))
        for cue_start, cue_end, words in timed_caption_word_groups(clip)
    )


ZOOM_TOMBSTONE_TOLERANCE_SEC = 0.3


def is_tombstoned_zoom(keyframe, tombstones) -> bool:
    """True for an AI zoom keyframe within 0.3 s (same source) of a deleted-zoom tombstone.
    Works on contracts objects or plain dicts."""
    get = (lambda obj, key, default=None: obj.get(key, default)) if isinstance(keyframe, dict) else \
        (lambda obj, key, default=None: getattr(obj, key, default))
    if str(get(keyframe, "origin", "ai") or "ai") != "ai":
        return False
    try:
        time = float(get(keyframe, "source_time"))
    except (TypeError, ValueError):
        return False
    source = str(get(keyframe, "source_asset_id", "") or "")
    for tomb in tombstones:
        t_get = (lambda key: tomb.get(key)) if isinstance(tomb, dict) else (lambda key: getattr(tomb, key, None))
        try:
            tomb_time = float(t_get("source_time"))
        except (TypeError, ValueError):
            continue
        if str(t_get("source_asset_id") or "") == source and abs(tomb_time - time) <= ZOOM_TOMBSTONE_TOLERANCE_SEC + 1e-9:
            return True
    return False


def _effect_points(effects, window) -> tuple:
    """The transitions' points seen from one clip; () when no transition touches it (the clip then renders, and
    joins its neighbours, exactly as before)."""
    if not effects:
        return ()
    from .keyframes import EXTRA_FIELDS, F_ROTATION, F_SCALE, F_X, F_Y, clip_track
    from .transitions import effect_uses
    points = clip_track(effects, window)
    if not any(effect_uses(points, f) for f in (F_SCALE, F_X, F_Y, F_ROTATION) + EXTRA_FIELDS):
        return ()
    return points


def _clean_path(clip, draft, clean_audio_paths: Mapping[str, str] | None) -> str | None:
    if clean_audio_paths is None:
        return None  # a plan for review / validation only: the source's own sound
    if not (bool(getattr(clip, "clean_voice", False)) or bool(getattr(draft, "video_clean_voice", False))):
        return None
    path = clean_audio_paths.get(clip.source_asset_id)
    if not path:
        raise ValueError(f"clean_audio_missing for source {clip.source_asset_id}")
    return path


# A cut made from the voice file (audio first, iOS build 23+) uses the voice file's length, which can be a few
# hundredths of a second longer than the video itself (AAC padding). A clip that ends that little past the end of its
# real source ends at the source's end instead (there is nothing after it to play); anything larger is a real mismatch
# and still fails loudly.
SOURCE_END_TOLERANCE_SEC = 0.5


def _source_durations(local_paths: Mapping[str, str]) -> dict:
    from .media_probe import probe_media
    out = {}
    for source_id, path in local_paths.items():
        try:
            out[source_id] = float(probe_media(path).duration_sec)
        except Exception:
            continue                       # unreadable here: the renderer's own checks decide
    return out


def bound_draft_to_sources(draft: DraftTimeline, local_paths: Mapping[str, str]) -> DraftTimeline:
    """The export's draft with every selected clip that ends just past its real source (<= SOURCE_END_TOLERANCE_SEC)
    ending at the source's end. Applied to the DRAFT (not only the render plan) so the post-render QC, which checks
    the render against the draft, sees the same clips the renderer drew."""
    durations = _source_durations(local_paths)
    changed = False
    clips = []
    for clip in draft.selected:
        available = durations.get(clip.source_asset_id)
        if available and available < clip.end <= available + SOURCE_END_TOLERANCE_SEC and clip.start < available:
            clip = replace(clip, end=available)
            changed = True
        clips.append(clip)
    return replace(draft, selected=tuple(clips) if isinstance(draft.selected, tuple) else clips) if changed else draft


def build_render_plan(draft: DraftTimeline, local_paths: Mapping[str, str],
                      clean_audio_paths: Mapping[str, str] | None = None) -> Tuple[RenderSegment, ...]:
    """Translate selected draft clips to concrete source-safe media segments.

    `clean_audio_paths` (Editor v5, build 17): source_asset_id -> the cleaned version of that
    source's sound, used for every clip with Clean up voice (the clip's own, or the whole video's).
    A clip that asks for it while it is missing raises (only when the mapping is given): the export never silently plays the
    uncleaned sound."""
    from .keyframes import active as active_keyframes, clamp_offset, clip_track, clip_windows, timeline_track
    output = []
    keyframes_set = bool(getattr(draft, "keyframes_set", False))
    transform = (active_keyframes(tuple(getattr(draft, "keyframes", ()) or ()),
                                  auto_zoom_enabled=bool(getattr(draft, "auto_zoom_enabled", False)))
                 if keyframes_set else ())
    overlap = bool(getattr(draft, "audio_overlap_enabled", False))
    zooms = tuple(getattr(draft, "zoom_keyframes", ()) or ()) if getattr(draft, "auto_zoom_enabled", False) else ()
    # Editor v5: an AI zoom the creator deleted (a `zoom_removed` tombstone) is never drawn, even
    # if a later cut suggested it again. Creator-placed zooms are always kept.
    tombstones = tuple(getattr(draft, "zoom_removed", ()) or ())
    if tombstones and zooms:
        zooms = tuple(k for k in zooms if not is_tombstoned_zoom(k, tombstones))
    if not keyframes_set and any(float(getattr(z, "x", 0) or 0) or float(getattr(z, "y", 0) or 0)
                                 or float(getattr(z, "ramp_in", 0) or 0) or float(getattr(z, "ramp_out", 0) or 0)
                                 for z in zooms):
        # Smart zoom (16 Nov 2026): the AI zooms of a draft never opened in the editor are drawn through the same
        # keyframe track as the editor's, so their aim (x / y) and their speed (ramp_in / ramp_out) reach the video.
        from .keyframes import zoom_to_keyframes
        transform = tuple(k for z in zooms for k in zoom_to_keyframes(z))
    durations = _source_durations(local_paths)
    # 21 Oct (CapCut keyframes): the video keyframes are ONE track over the whole edited video, so
    # the picture moves smoothly across joins; each clip draws its own piece of that track.
    windows = clip_windows(draft.selected)
    track = timeline_track(transform, windows) if transform else ()
    from .transitions import cross_cuts, effect_track
    effects = effect_track(tuple(getattr(draft, "transitions", ()) or ()), windows,
                           [clip.clip_id for clip in draft.selected]) if getattr(draft, "transitions", ()) else ()
    crosses = cross_cuts(tuple(getattr(draft, "transitions", ()) or ()), windows,
                         [clip.clip_id for clip in draft.selected]) if getattr(draft, "transitions", ()) else {}
    for index, clip in enumerate(draft.selected):
        path = local_paths.get(clip.source_asset_id)
        if not path:
            raise ValueError(f"missing source path for selected clip {clip.clip_id}")
        available = durations.get(clip.source_asset_id)
        if available and available < clip.end <= available + SOURCE_END_TOLERANCE_SEC and clip.start < available:
            clip = replace(clip, end=available)
        if clip.end <= clip.start:
            raise ValueError(f"invalid selected clip boundary {clip.clip_id}")
        volume = float(clip.audio_volume)
        if volume < 0.0 or volume > 2.0:
            raise ValueError(f"invalid audio volume for selected clip {clip.clip_id}")
        visual_floors = []
        if (draft.diagnostics or {}).get("editorial_engine_v2"):
            for row in draft.diagnostics.get("editorial_engine_v2_continuity_restoration", ()):
                if (row.get("left_clip_id") in (clip.clip_id, clip.parent_semantic_clip_id)
                        and row.get("source_asset_id") == clip.source_asset_id
                        and row.get("basis") == "selected_neighbors_inside_high_confidence_audience_demonstration"):
                    floor = float(row["gap_end"])
                    if math.isfinite(floor) and clip.start < floor <= clip.end + 1e-6:
                        visual_floors.append(min(floor, float(clip.end)))
        # A wordless, explicitly selected visual scene owns its full source
        # window. Silence trimming must not silently erase its last frames.
        if clip.audio_muted and not clip.words and not clip.text.strip():
            visual_floors.append(float(clip.end))
        # Editor v4: an end the creator dragged by hand is kept as placed, silence included
        # (the export cuts the original at exactly `start`/`end`).
        if getattr(clip, "manual_end", False):
            visual_floors.append(float(clip.end))
        speed = float(getattr(clip, "speed", 1.0) or 1.0)
        # Overlap audio rolls cross a join in source time; a sped-up/slowed clip keeps hard joins.
        rolls = overlap and speed == 1.0
        word_groups = (
            timed_caption_word_groups(clip, int(getattr(draft, "caption_words", 0) or 0) or CAPTION_CUE_MAX_WORDS)
            if draft.captions_enabled and (draft.diagnostics or {}).get("engine") == "simple"
            else ()
        )
        output.append(RenderSegment(
            clip_id=clip.clip_id,
            source_asset_id=clip.source_asset_id,
            source_path=path,
            start=float(clip.start),
            end=float(clip.end),
            audio_muted=bool(clip.audio_muted),
            audio_volume=volume,
            caption_text=(str(clip.caption_text or "") if draft.captions_enabled else ""),
            caption_preset=str(draft.caption_preset or "classic"),
            caption_animation=str(getattr(draft, "caption_animation", "none") or "none"),
            render_fragment_id=getattr(clip, "render_fragment_id", None),
            parent_semantic_clip_id=getattr(clip, "parent_semantic_clip_id", None),
            fragment_index=getattr(clip, "fragment_index", None),
            fragment_count=getattr(clip, "fragment_count", None),
            boundary_reason=getattr(clip, "boundary_reason", None),
            trailing_trim_floor=max(visual_floors) if visual_floors else None,
            caption_cues=tuple((a, b, " ".join(w for _s, _e, w in ws)) for a, b, ws in word_groups),
            caption_cue_words=tuple(ws for _a, _b, ws in word_groups),
            caption_font=str(getattr(draft, "caption_font", "") or ""),
            caption_x=getattr(draft, "caption_x", None),
            caption_y=getattr(draft, "caption_y", None),
            caption_scale=getattr(draft, "caption_scale", None),
            # Whole-video Mirror (draft) or this clip's own Mirror; either flips the picture once.
            mirror=bool(getattr(draft, "mirror", False)) or bool(getattr(clip, "mirror", False)),
            # Whole-video turn plus this clip's own quarter turn (Editor v5).
            rotation=(int(getattr(draft, "rotation", 0) or 0) + int(getattr(clip, "rotation", 0) or 0)) % 360,
            audio_pre_roll=float(getattr(clip, "audio_pre_roll", 0.0) or 0.0) if rolls else 0.0,
            audio_post_roll=float(getattr(clip, "audio_post_roll", 0.0) or 0.0) if rolls else 0.0,
            zoom_keyframes=() if keyframes_set or transform else tuple(
                (float(k.source_time), float(k.duration), float(k.scale))
                for k in zooms if k.source_asset_id in ("", clip.source_asset_id)
            ),
            speed=speed,
            transform_keyframes=tuple(
                (p[0], p[1], clamp_offset(p[1], p[2]), clamp_offset(p[1], p[3])) + tuple(p[4:])
                for p in clip_track(track, windows[index])
            ),
            clean_audio_path=_clean_path(clip, draft, clean_audio_paths),
            effect_keyframes=_effect_points(effects, windows[index]),
            color_adjust=getattr(draft, "color_adjust", None),
            cross_in=crosses.get(clip.clip_id) if index > 0 else None,
        ))
    if not output:
        raise ValueError("draft has no selected clips to render")
    return _coalesce_contiguous_segments(tuple(output))
