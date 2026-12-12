"""Match v1 / Advanced edit (PO 5 Dec 2026): "type what you want and it edits the video".

Claude acts as the editor: it reads the request, the draft and what was said (with times) and answers with a
list of ACTIONS from a fixed catalogue. This module owns that catalogue: it describes each action to the
model, checks every action it gets back (real clip ids, real times, allowed values) and applies them with the
same functions the editor already uses (draft_edits.py, caption_settings.py, keyframes.py), all on one copy of
the draft, so one request is one Undo step. An action that cannot be applied is NOT guessed: it is reported
as "not done" with its reason, and the rest still apply.

Times the model gives are TIMELINE seconds (what the creator sees in Edit). Clip edits that the editor keeps
in SOURCE seconds (trim, split, video keyframes) are converted here, using each clip's speed.

Nothing here calls a model: `plan_request` takes the model call as a function, so tests run with a fake one
and no money is spent.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .caption_render import CAPTION_FONTS, CAPTION_PRESETS
from .caption_settings import patch_caption_settings
from .draft_edits import (DraftEditError, patch_audio, patch_captions, remove_clip, reorder_clips,
                          restore_clip, split_clip, trim_clip)
from .keyframes import CURVES, keyframe_to_dict, keyframes_from_dict, zoom_to_keyframes
from .sfx_library import SFX_IDS
from .transitions import STYLE_NAMES, transition_from_dict, transition_to_dict, transitions_from_dict
from . import motion_graphics as mg

CATALOG_VERSION = 2
MAX_ACTIONS = 24
SPEEDS = (0.5, 1.0, 1.5, 2.0, 3.0)
MAX_TEXT = 120

#: What the model may ask for. The description is what Claude reads; keep it short and exact.
ACTIONS: dict[str, str] = {
    "remove_clip": "Remove a part. {clip_id}",
    "restore_clip": "Put back a part that was removed. {clip_id, position?: index in the edit}",
    "reorder_clips": "New order of ALL the parts in the edit. {clip_ids: [..every clip_id in the new order..]}",
    "trim_clip": "Shorten a part from its start and/or end. {clip_id, start?: timeline s, end?: timeline s}",
    "split_clip": "Cut a part in two at a moment. {clip_id, at: timeline s}",
    "set_speed": "Speed of one part or all. {clip_id | all: true, speed: 0.5|1|1.5|2|3}",
    "clip_audio": "Mute or set the volume of one part's own sound. {clip_id, muted?: bool, volume?: 0..2}",
    "fix_caption": "Replace the caption text of one part (fix a misheard word). {clip_id, text}",
    "caption_settings": ("Captions look. {enabled?: bool, preset?: one of PRESETS, font?: one of FONTS or kit:<file_id> of HER font, "
                         "x?: 0..1, y?: 0..1 (0 top), scale?: 0.5..2, words?: 1|2|3 words on screen at a time, "
                         "animation?: none|pop (each phrase pops in)|karaoke (said words light up)|typewriter (words "
                         "appear as they are said)}"),
    "add_text": "Text on top of the video. {text, start: timeline s, end: timeline s, x?: 0..1, y?: 0..1, scale?: 0.5..3}",
    "update_text": "Change a text on top. {overlay_id, text?, start?, end?, x?, y?, scale?}",
    "remove_text": "Remove a text on top. {overlay_id}",
    "add_zoom": "Push in on a moment. {at: timeline s, duration?: 0.5..6 (default 1.5), scale?: 1.05..2 (default 1.15)}",
    "remove_zooms": "Remove every zoom the creator or Auto Zoom added. {}",
    "auto_zoom": "Turn Auto Zoom AI on or off. {enabled: bool}",
    "rotate": "Turn the whole video. {degrees: 0|90|180|270}",
    "mirror": "Flip the whole video left-right. {enabled: bool}",
    "progress_bar": "A thin bar at the top that fills while the video plays. {enabled: bool}",
    "add_sound": "Official sound effect at a moment. {sfx_id: one of SOUNDS, at: timeline s, volume?: 0..2}",
    "video_volume": "Volume of the video's own sound. {volume: 0..2}",
    "clean_voice": "Clean the voice (noise reduction, even loudness). {enabled: bool}",
    # Match motor (5 Dec): any camera move / zoom / effect is a curve of 8 knobs; any transition is a knob burst.
    "camera": ("Any camera move, zoom or effect over a window, as keyframes of 8 knobs. {start: timeline s, end: "
               "timeline s, keys: [{at: 0..1 of the window, scale?: 1..5, x?: -1..1, y?: -1..1 (picture centre "
               "offset, fraction of frame), rotation?: deg, tilt_x?: -60..60, tilt_y?: -60..60 (3D lean), blur?: 0..1, "
               "opacity?: 0..1, brightness?: -1..1, shake?: 0..1, shake_speed?: 1..30, curve?: CURVES, bezier?: "
               "[x1,y1,x2,y2]}]} The last key's values stay after the window: end with scale 1 etc. to return to "
               "normal. Examples: punch zoom on a word = keys at 0 (scale 1, curve hold) and 0.01 (scale 1.3); "
               "slow push = 0 (1) -> 1 (1.2, ease_in_out); bounce zoom = curve bounce."),
    "remove_camera": "Remove a camera move added before. {group}",
    "add_transition": ("Transition on a cut (no time is added). {after_clip_id | at: timeline s (nearest cut), "
                       "style: TRANSITIONS (crossfade / wipe_* / slide_* show both parts at once; the others move her picture), duration?: 0.1..1 (default 0.4), keys?: (style custom only) "
                       "[{at: -0.5..0.5 of the duration, knob values like camera, curve?}] starting and ending with "
                       "no knob values}"),
    "remove_transition": "Remove a transition. {transition_id | all: true}",
    "add_graphic": ("Animated graphic (motion graphics) as its own line. {template: GRAPHICS, fields: {...}, start: "
                    "timeline s, media_id?: product only, seconds?: 0.8..10, y?: 0.08..0.92 (vertical centre), scale?: 0.5..1.8, color?: #RRGGBB, "
                    "font?: FONTS} Fields per template: GRAPHIC_FIELDS. Use template generated only when none fits: "
                    "{template: generated, svg: one <svg viewBox='0 0 720 1280'> with shapes/text and SMIL or CSS "
                    "animation (no script, no images, no links), seconds}"),
    "update_graphic": "Change an animated graphic (it is drawn again). {overlay_id, fields?, media_id?, y?, scale?, color?, font?, seconds?}",
    "remove_graphic": "Remove an animated graphic. {overlay_id}",
    "apply_style": "Apply one of HER saved styles (Mi kit). {style_id}",
    "use_kit_file": ("Use a file from HER kit. logo/sticker: picture on top {file_id, start, end, x?: 0..1, y?: 0..1, "
                     "width?: 0.1..1}; sound: {file_id, at, volume?}; music: {file_id, start?, volume?: 0..2 (0.3 under a "
                     "voice)}; filter: colour filter for the whole video {file_id}; transition: her transition video on "
                     "a cut {file_id, after_clip_id | at}; font: her font for the captions {file_id} (in a graphic: font kit:<file_id>)"),
    "remove_filter": "Remove the colour filter. {}",
    "color": ("Colour of the whole video (values add up to what is there; give only what changes). {exposure?: -1..1 "
              "(stops), contrast?: -1..1, saturation?: -1..1 (-1 = black and white), temperature?: -1..1 (cool..warm), "
              "vignette?: 0..1} Small numbers look natural: 0.1-0.3."),
    "reset_color": "Back to the colour as recorded (removes colour adjustments). {}",
    "tighten_pauses": ("Faster pace: cut the silences between words down to a maximum. {max_pause: 0.1..1.0 s, "
                       "clip_id?: only this part} (0.15 = very fast TikTok pace, 0.35 = natural, 0.6 = calm)"),
    "speed_ramp": ("Speed that changes gradually inside one part (a ramp). {clip_id, from: 0.5|1|1.5|2|3, "
                   "to: 0.5|1|1.5|2|3} The part is split at pauses between words, each piece one step faster."),
    "add_broll": ("Show one of HER photos / videos of this project (her_media) over the edit while her voice goes on. "
                  "{media_id, start: timeline s, end: timeline s, layout?: full (default) | top | bottom | left | right "
                  "| stacked (her video top half, the media bottom half) | side_by_side (her video left, media right), "
                  "from?: s inside her video to start at, sound?: false}"),
    "green_screen": ("New background behind her for the whole video (she is cut out on the iPhone, like a green "
                     "screen). {media_id: one of her_media photos} or {color: RRGGBB}"),
    "remove_green_screen": "Back to her own background. {}",
    "freeze": ("Freeze frame: the picture stops for some seconds (silent), then the video goes on. {at: timeline s, "
               "seconds: 0.3..5} It is placed at the nearest pause between words."),
    "reverse": ("Play one part backwards (silent while it rewinds). {clip_id, rewind?: true = play the part, then the "
                "same part backwards after it} The part can be at most 10 s."),
}


class ActionError(ValueError):
    """An action that cannot be applied as asked (reported to the creator, never guessed)."""


@dataclass
class Result:
    draft: dict
    done: list[str] = field(default_factory=list)
    not_done: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- reading the draft

def _clips(draft: Mapping[str, Any]) -> list[dict]:
    return [c for c in draft.get("selected") or [] if isinstance(c, dict)]


def _speed(clip: Mapping[str, Any]) -> float:
    try:
        speed = float(clip.get("speed") or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return speed if speed > 0 else 1.0


def timeline(draft: Mapping[str, Any]) -> list[tuple[dict, float, float]]:
    """Each selected clip with where it sits on the timeline (seconds), speed included."""
    out, t = [], 0.0
    for clip in _clips(draft):
        length = (float(clip["end"]) - float(clip["start"])) / _speed(clip)
        out.append((clip, round(t, 3), round(t + length, 3)))
        t += length
    return out


def duration(draft: Mapping[str, Any]) -> float:
    rows = timeline(draft)
    return rows[-1][2] if rows else 0.0


def to_source(draft: Mapping[str, Any], at: float, clip_id: str | None = None) -> tuple[dict, float]:
    """The clip under a timeline moment and the same moment in that clip's source seconds."""
    rows = timeline(draft)
    if not rows:
        raise ActionError("the edit is empty")
    for clip, t0, t1 in rows:
        if clip_id and str(clip.get("clip_id")) != clip_id:
            continue
        if clip_id or t0 - 1e-6 <= at <= t1 + 1e-6:
            inside = min(max(at, t0), t1)
            return clip, round(float(clip["start"]) + (inside - t0) * _speed(clip), 3)
    raise ActionError(f"no part at {at:.2f} s" if not clip_id else f"part {clip_id} not in the edit")


def summary(draft: Mapping[str, Any]) -> dict:
    """What Claude sees: the parts in order with their timeline times and text (word times included), the
    parts left out, the texts on top, and the current look. Never media links."""
    parts = []
    for clip, t0, t1 in timeline(draft):
        speed = _speed(clip)
        words = []
        for w in clip.get("words") or []:
            try:
                s, e = float(w.get("s", w.get("start"))), float(w.get("e", w.get("end")))
            except (TypeError, ValueError, AttributeError):
                continue
            if float(clip["start"]) - 1e-6 <= s < float(clip["end"]):
                words.append([str(w.get("w", w.get("text", ""))),
                              round(t0 + (s - float(clip["start"])) / speed, 2)])
        parts.append({"clip_id": clip.get("clip_id"), "start": t0, "end": t1, "speed": speed,
                      "text": str(clip.get("caption_text") or clip.get("text") or "")[:400],
                      "words": words[:200]})
    left_out = [{"clip_id": c.get("clip_id"), "text": str(c.get("text") or "")[:160]}
                for c in (draft.get("discarded") or []) if isinstance(c, dict)][:40]
    return {
        "duration": duration(draft), "parts": parts, "left_out": left_out,
        "texts_on_top": [{k: t.get(k) for k in ("overlay_id", "text", "start", "end")}
                         for t in draft.get("text_overlays") or [] if isinstance(t, dict)],
        "look": {"captions_enabled": draft.get("captions_enabled", True),
                 "caption_preset": draft.get("caption_preset", "classic"),
                 "caption_font": ("kit:" + str((draft.get("caption_font_file") or {}).get("file_id") or "")
                                  if draft.get("caption_font_file") else draft.get("caption_font", "montserrat")),
                 "caption_words": draft.get("caption_words") or 3,
                 "caption_animation": draft.get("caption_animation") or "none",
                 "auto_zoom_enabled": draft.get("auto_zoom_enabled", False),
                 "rotation": draft.get("rotation", 0), "mirror": draft.get("mirror", False),
                 "progress_bar": draft.get("progress_bar", False),
                 "video_volume": draft.get("video_volume", 1.0),
                 "clean_voice": draft.get("video_clean_voice", False)},
        "transitions": [{k: t.get(k) for k in ("transition_id", "after_clip_id", "style", "duration")}
                        for t in draft.get("transitions") or [] if isinstance(t, dict)],
        "color_adjust": draft.get("color_adjust") or {},
        "background": {k: v for k, v in (draft.get("background") or {}).items() if k != "uri"} or None,
        "graphics": [{"overlay_id": o.get("overlay_id"), "template": o["motion_graphic"].get("template"),
                      "fields": o["motion_graphic"].get("fields"), "start": o.get("start"), "end": o.get("end")}
                     for o in _graphics(draft)],
        "camera_moves": sorted({str(k.get("group")) for k in draft.get("keyframes") or []
                                if isinstance(k, dict) and str(k.get("group") or "").startswith("match-cam")}),
    }


# ---------------------------------------------------------------- checking values

def _num(action: Mapping[str, Any], key: str, low: float, high: float, default: float | None = None) -> float:
    if action.get(key) is None:
        if default is None:
            raise ActionError(f"{key} is missing")
        return default
    try:
        value = float(action[key])
    except (TypeError, ValueError):
        raise ActionError(f"{key} must be a number") from None
    if value != value or not low <= value <= high:   # NaN or out of range
        raise ActionError(f"{key} must be between {low} and {high}")
    return value


def _clip_id(draft: Mapping[str, Any], action: Mapping[str, Any]) -> str:
    clip_id = str(action.get("clip_id") or "")
    if not any(str(c.get("clip_id")) == clip_id for c in _clips(draft)):
        raise ActionError(f"part {clip_id or '?'} is not in the edit")
    return clip_id


def _text(action: Mapping[str, Any], key: str = "text") -> str:
    text = re.sub(r"\s+", " ", str(action.get(key) or "")).strip()
    if not text:
        raise ActionError(f"{key} is empty")
    return text[:MAX_TEXT]


def _bool(action: Mapping[str, Any], key: str) -> bool:
    value = action.get(key)
    if not isinstance(value, bool):
        raise ActionError(f"{key} must be true or false")
    return value


def _new_id(prefix: str, existing: Sequence[str]) -> str:
    n = 1
    while f"{prefix}-{n}" in existing:
        n += 1
    return f"{prefix}-{n}"


def _edit_window(draft: Mapping[str, Any], action: Mapping[str, Any]) -> tuple[float, float]:
    total = duration(draft)
    start = _num(action, "start", 0.0, total)
    end = _num(action, "end", 0.0, total)
    if end - start < 0.2:
        raise ActionError("a text needs at least 0.2 s on screen")
    return round(start, 3), round(end, 3)


# ---------------------------------------------------------------- the actions

def _apply_one(draft: dict, action: Mapping[str, Any], kit: Mapping[str, Any] | None = None) -> tuple[dict, str]:
    kind = str(action.get("type") or "")
    if kind not in ACTIONS:
        raise ActionError(f"'{kind or '?'}' is not something CutSell can do yet")

    if kind == "remove_clip":
        clip_id = _clip_id(draft, action)
        if len(_clips(draft)) <= 1:
            raise ActionError("the edit needs at least one part")
        return remove_clip(draft, clip_id), f"Removed a part ({clip_id})"
    if kind == "restore_clip":
        clip_id = str(action.get("clip_id") or "")
        position = action.get("position")
        return (restore_clip(draft, clip_id, int(position) if isinstance(position, (int, float)) else None),
                f"Put back a part ({clip_id})")
    if kind == "reorder_clips":
        ids = [str(i) for i in action.get("clip_ids") or []]
        if sorted(ids) != sorted(str(c.get("clip_id")) for c in _clips(draft)):
            raise ActionError("a new order must list every part exactly once")
        return reorder_clips(draft, ids), "Changed the order of the parts"
    if kind == "trim_clip":
        clip_id = _clip_id(draft, action)
        clip = next(c for c in _clips(draft) if str(c.get("clip_id")) == clip_id)
        start = float(clip["start"]) if action.get("start") is None else to_source(draft, float(action["start"]), clip_id)[1]
        end = float(clip["end"]) if action.get("end") is None else to_source(draft, float(action["end"]), clip_id)[1]
        return trim_clip(draft, clip_id, start=start, end=end), f"Shortened a part ({clip_id})"
    if kind == "split_clip":
        clip_id = _clip_id(draft, action)
        at = _num(action, "at", 0.0, duration(draft))
        return split_clip(draft, clip_id, split_time=to_source(draft, at, clip_id)[1]), f"Split a part at {at:.1f} s"
    if kind == "set_speed":
        speed = _num(action, "speed", 0.5, 3.0)
        if speed not in SPEEDS:
            raise ActionError("speed must be 0.5, 1, 1.5, 2 or 3")
        out = deepcopy(draft)
        targets = [c for c in out["selected"] if action.get("all") is True or
                   str(c.get("clip_id")) == _clip_id(draft, action)]
        for clip in targets:
            clip["speed"] = speed
        return out, f"Speed {speed:g}×" + (" for the whole video" if action.get("all") is True else " for one part")
    if kind == "clip_audio":
        clip_id = _clip_id(draft, action)
        muted = action.get("muted") if isinstance(action.get("muted"), bool) else None
        volume = None if action.get("volume") is None else _num(action, "volume", 0.0, 2.0)
        if muted is None and volume is None:
            raise ActionError("say muted or volume")
        return patch_audio(draft, clip_id, muted=muted, volume=volume), f"Changed the sound of a part ({clip_id})"
    if kind == "fix_caption":
        clip_id = _clip_id(draft, action)
        return patch_captions(draft, [{"clip_id": clip_id, "text": _text(action)[:400]}]), "Fixed a caption"
    if kind == "caption_settings":
        preset, font = action.get("preset"), action.get("font")
        if preset is not None and str(preset) not in CAPTION_PRESETS:
            raise ActionError(f"caption style '{preset}' does not exist")
        kit_font = None
        if font is not None and str(font).startswith("kit:"):
            kit_font = str(font)[4:]                     # her own font: copied into the project by the worker
            font = None
        elif font is not None and str(font) not in CAPTION_FONTS:
            raise ActionError(f"font '{font}' is not available yet")
        kwargs = {k: action.get(k) for k in ("enabled", "preset", "x", "y", "scale", "words", "animation")
                  if action.get(k) is not None}
        if font is not None:
            kwargs["font"] = font
        if "enabled" in kwargs and not isinstance(kwargs["enabled"], bool):
            raise ActionError("enabled must be true or false")
        if kit_font is not None:
            if _kit_file(kit, kit_font).get("kind") != "font":
                raise ActionError(f"{kit_font} is not a font")
            out, line = _use_kit_file(draft, {"file_id": kit_font}, kit)
            try:
                return (patch_caption_settings(out, **kwargs) if kwargs else out), line
            except ValueError as exc:
                raise ActionError(str(exc)) from None
        try:
            return patch_caption_settings(draft, **kwargs), "Changed the captions"
        except ValueError as exc:
            raise ActionError(str(exc)) from None
    if kind == "add_text":
        start, end = _edit_window(draft, action)
        out = deepcopy(draft)
        texts = list(out.get("text_overlays") or [])
        overlay_id = _new_id("text", [str(t.get("overlay_id")) for t in texts if isinstance(t, dict)])
        texts.append({"overlay_id": overlay_id, "text": _text(action), "start": start, "end": end,
                      "x": _num(action, "x", 0.0, 1.0, 0.5), "y": _num(action, "y", 0.0, 1.0, 0.2),
                      "scale": _num(action, "scale", 0.5, 3.0, 1.0)})
        out["text_overlays"] = texts
        return out, f"Added the text \"{_text(action)}\""
    if kind in ("update_text", "remove_text"):
        out = deepcopy(draft)
        texts = [t for t in out.get("text_overlays") or [] if isinstance(t, dict)]
        overlay_id = str(action.get("overlay_id") or "")
        target = next((t for t in texts if str(t.get("overlay_id")) == overlay_id), None)
        if target is None:
            raise ActionError(f"text {overlay_id or '?'} is not in the edit")
        if kind == "remove_text":
            out["text_overlays"] = [t for t in texts if t is not target]
            return out, "Removed a text"
        if action.get("text") is not None:
            target["text"] = _text(action)
        for key, (low, high) in {"x": (0, 1), "y": (0, 1), "scale": (0.5, 3)}.items():
            if action.get(key) is not None:
                target[key] = _num(action, key, low, high)
        if action.get("start") is not None or action.get("end") is not None:
            start, end = _edit_window(draft, {"start": action.get("start", target["start"]),
                                              "end": action.get("end", target["end"])})
            target["start"], target["end"] = start, end
        out["text_overlays"] = texts
        return out, "Changed a text"
    if kind == "add_zoom":
        at = _num(action, "at", 0.0, duration(draft))
        length = _num(action, "duration", 0.5, 6.0, 1.5)
        scale = _num(action, "scale", 1.05, 2.0, 1.15)
        clip, source_time = to_source(draft, at)
        out = deepcopy(draft)
        existing = _video_keyframes(out)
        group = _new_id("match-zoom", [str(k.get("group") or "") for k in existing])
        added = [keyframe_to_dict(k) for k in zoom_to_keyframes(
            {"source_time": source_time, "duration": length, "scale": scale, "keyframe_id": group,
             "origin": "user", "source_asset_id": clip.get("source_asset_id") or ""})]
        out["keyframes"] = existing + added
        keyframes_from_dict(out["keyframes"])     # same validation as an edit from the app
        return out, f"Zoom at {at:.1f} s"
    if kind == "remove_zooms":
        out = deepcopy(draft)
        out["keyframes"] = [k for k in _video_keyframes(out) if k.get("target") != "video"]
        out["auto_zoom_enabled"] = False
        return out, "Removed the zooms"
    if kind in ("auto_zoom", "mirror", "clean_voice", "progress_bar"):
        field_name = {"auto_zoom": "auto_zoom_enabled", "mirror": "mirror", "clean_voice": "video_clean_voice",
                      "progress_bar": "progress_bar"}[kind]
        out = deepcopy(draft)
        out[field_name] = _bool(action, "enabled")
        label = {"auto_zoom": "Auto Zoom", "mirror": "Mirror", "clean_voice": "Clean voice",
                 "progress_bar": "Progress bar"}[kind]
        return out, f"{label} {'on' if out[field_name] else 'off'}"
    if kind == "rotate":
        degrees = int(_num(action, "degrees", 0, 270))
        if degrees not in (0, 90, 180, 270):
            raise ActionError("rotation must be 0, 90, 180 or 270")
        out = deepcopy(draft)
        out["rotation"] = degrees
        return out, f"Rotated {degrees}°"
    if kind == "add_sound":
        sfx_id = str(action.get("sfx_id") or "")
        if sfx_id not in SFX_IDS:
            raise ActionError(f"sound '{sfx_id or '?'}' is not in CutSell's sounds")
        at = _num(action, "at", 0.0, duration(draft))
        out = deepcopy(draft)
        clips = list(out.get("audio_clips") or [])
        audio_id = _new_id("match-sfx", [str(a.get("audio_id")) for a in clips if isinstance(a, dict)])
        clips.append({"audio_id": audio_id, "kind": "sfx", "start": round(at, 3), "source_in": 0.0,
                      "source_out": 3.0 if sfx_id.startswith("typing") else 1.0, "sfx_id": sfx_id,
                      "volume": _num(action, "volume", 0.0, 2.0, 1.0)})
        out["audio_clips"] = clips
        return out, f"Sound \"{sfx_id}\" at {at:.1f} s"
    if kind == "camera":
        return _camera(draft, action)
    if kind == "remove_camera":
        group = str(action.get("group") or "")
        out = deepcopy(draft)
        keys = _video_keyframes(out)
        kept = [k for k in keys if str(k.get("group") or "") != group]
        if not group or len(kept) == len(keys):
            raise ActionError(f"camera move {group or '?'} is not in the edit")
        out["keyframes"] = kept
        return out, "Removed a camera move"
    if kind == "add_transition":
        return _add_transition(draft, action)
    if kind == "remove_transition":
        out = deepcopy(draft)
        items = [t for t in out.get("transitions") or [] if isinstance(t, dict)]
        if action.get("all") is True:
            if not items:
                raise ActionError("there are no transitions")
            out["transitions"] = []
            return out, "Removed the transitions"
        transition_id = str(action.get("transition_id") or "")
        kept = [t for t in items if str(t.get("transition_id")) != transition_id]
        if len(kept) == len(items):
            raise ActionError(f"transition {transition_id or '?'} is not in the edit")
        out["transitions"] = kept
        return out, "Removed a transition"
    if kind == "speed_ramp":
        return _speed_ramp(draft, action)
    if kind == "add_broll":
        return _add_broll(draft, action, kit)
    if kind == "green_screen":
        out = deepcopy(draft)
        if action.get("media_id"):
            media = next((m for m in (kit or {}).get("media") or [] if m.get("media_id") == action.get("media_id")), None)
            if media is None or media.get("kind") != "photo":
                raise ActionError("the background must be one of her photos in this project (or a color)")
            out["background"] = {"kind": "photo", "uri": media["uri"], "media_id": media["media_id"]}
            return out, f"New background: your photo \"{media.get('name') or media['media_id']}\""
        color = str(action.get("color") or "").lstrip("#")
        if not re.fullmatch(r"[0-9A-Fa-f]{6}", color):
            raise ActionError("say media_id (one of her photos) or color RRGGBB")
        out["background"] = {"kind": "color", "color": color.upper()}
        return out, f"New background: color #{color.upper()}"
    if kind == "remove_green_screen":
        if not draft.get("background"):
            raise ActionError("there is no new background")
        out = deepcopy(draft)
        out.pop("background", None)
        return out, "Back to your own background"
    if kind == "freeze":
        return _freeze(draft, action)
    if kind == "reverse":
        return _reverse(draft, action)
    if kind == "tighten_pauses":
        return _tighten_pauses(draft, action)
    if kind in ("add_graphic", "update_graphic", "remove_graphic"):
        return _graphic(draft, action, kind, kit)
    if kind == "apply_style":
        return _apply_style(draft, action, kit)
    if kind == "use_kit_file":
        return _use_kit_file(draft, action, kit)
    if kind == "color":
        from .color_adjust import KEYS, RANGES, from_dict, to_dict
        current = dict(draft.get("color_adjust") or {})
        changed = False
        for key in KEYS:
            if action.get(key) is not None:
                current[key] = _num(action, key, *RANGES[key])
                changed = True
        if not changed:
            raise ActionError("say which colour setting to change")
        out = deepcopy(draft)
        try:
            adjust = from_dict(current)
        except ValueError as exc:
            raise ActionError(str(exc)) from None
        if adjust is None:
            out.pop("color_adjust", None)
        else:
            out["color_adjust"] = to_dict(adjust)
        return out, "Changed the colour"
    if kind == "reset_color":
        if not draft.get("color_adjust"):
            raise ActionError("the colour is already as recorded")
        out = deepcopy(draft)
        out.pop("color_adjust", None)
        return out, "Colour back to as recorded"
    if kind == "remove_filter":
        if not draft.get("color_filter"):
            raise ActionError("there is no colour filter")
        out = deepcopy(draft)
        out.pop("color_filter", None)
        return out, "Removed the colour filter"
    if kind == "video_volume":
        out = deepcopy(draft)
        out["video_volume"] = _num(action, "volume", 0.0, 2.0)
        return out, f"Video volume {out['video_volume']:g}"
    raise ActionError(f"'{kind}' is not something CutSell can do yet")   # pragma: no cover


CAMERA_KNOBS = {"scale": (1.0, 5.0), "x": (-1.0, 1.0), "y": (-1.0, 1.0), "rotation": (-720.0, 720.0),
                "tilt_x": (-60.0, 60.0), "tilt_y": (-60.0, 60.0), "blur": (0.0, 1.0), "opacity": (0.0, 1.0),
                "brightness": (-1.0, 1.0), "shake": (0.0, 1.0), "shake_speed": (1.0, 30.0)}
MAX_CAMERA_KEYS = 16


def _camera(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    """A free camera move: keys at fractions of a timeline window become her video keyframes (one group, so it
    can be removed as one). Each key lands on the source moment under it (the cut's own clip), so splitting or
    moving parts later keeps the move on the same words."""
    total = duration(draft)
    start = _num(action, "start", 0.0, total)
    end = _num(action, "end", 0.0, total)
    if end < start:
        raise ActionError("end must be after start")
    keys = action.get("keys")
    if not isinstance(keys, list) or not 1 <= len(keys) <= MAX_CAMERA_KEYS:
        raise ActionError(f"a camera move needs 1..{MAX_CAMERA_KEYS} keys")
    out = deepcopy(draft)
    existing = _video_keyframes(out)
    group = _new_id("match-cam", [str(k.get("group") or "") for k in existing])
    added, seen = [], set()
    for n, key in enumerate(keys, start=1):
        if not isinstance(key, Mapping):
            raise ActionError("each key must be an object")
        at = start + (end - start) * _num(key, "at", 0.0, 1.0)
        clip, source_time = to_source(draft, at)
        if (clip.get("clip_id"), source_time) in seen:
            continue
        seen.add((clip.get("clip_id"), source_time))
        item = {"keyframe_id": f"{group}-{n}", "target": "video", "source_asset_id": clip.get("source_asset_id") or "",
                "source_time": source_time, "origin": "user", "kind": "match", "group": group}
        for name, (low, high) in CAMERA_KNOBS.items():
            if key.get(name) is not None:
                item[name] = _num(key, name, low, high)
        curve = str(key.get("curve") or "ease_in_out")
        if curve not in CURVES:
            raise ActionError(f"curve '{curve}' does not exist")
        item["curve"] = curve
        if key.get("bezier") is not None:
            item["bezier"] = key.get("bezier")
        added.append(item)
    out["keyframes"] = existing + added
    try:
        keyframes_from_dict(out["keyframes"])
    except ValueError as exc:
        raise ActionError(str(exc)) from None
    return out, f"Camera move {start:.1f}–{end:.1f} s"


def _add_transition(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    rows = timeline(draft)
    if len(rows) < 2:
        raise ActionError("a transition needs two parts")
    after = str(action.get("after_clip_id") or "")
    if not after:
        at = _num(action, "at", 0.0, duration(draft))
        cut = min(rows[:-1], key=lambda r: abs(r[2] - at))      # the cut nearest that moment
        after = str(cut[0].get("clip_id"))
    if after not in [str(r[0].get("clip_id")) for r in rows[:-1]]:
        raise ActionError(f"there is no cut after part {after or '?'}")
    style = str(action.get("style") or "")
    if style not in STYLE_NAMES:
        raise ActionError(f"transition '{style or '?'}' does not exist")
    out = deepcopy(draft)
    items = [t for t in out.get("transitions") or [] if isinstance(t, dict) and t.get("after_clip_id") != after]
    transition_id = _new_id("match-tr", [str(t.get("transition_id")) for t in items])
    raw = {"transition_id": transition_id, "after_clip_id": after, "style": style,
           "duration": _num(action, "duration", 0.1, 1.0, 0.4)}
    if style == "custom":
        raw["keys"] = action.get("keys")
    try:
        items.append(transition_to_dict(transition_from_dict(raw)))
        transitions_from_dict(items)
    except ValueError as exc:
        raise ActionError(str(exc)) from None
    out["transitions"] = items
    return out, f"Transition \"{style}\" on a cut"


MAX_GRAPHICS = 12
PENDING = "_pending_graphics"      # drawn by the worker after the actions (match_job.draw_pending_graphics)


def _graphics(draft: Mapping[str, Any]) -> list[dict]:
    return [o for o in draft.get("media_overlays") or [] if isinstance(o, dict) and o.get("motion_graphic")]


def _graphic(draft: dict, action: Mapping[str, Any], kind: str, kit=None) -> tuple[dict, str]:
    """Graphics are checked here (template, fields, limits) and queued; the worker draws them (a browser) and
    puts each in the edit as its own line. A graphic that does not draw well is reported then."""
    out = deepcopy(draft)
    pending = list(out.get(PENDING) or [])
    existing = _graphics(out)
    if kind == "remove_graphic":
        overlay_id = str(action.get("overlay_id") or "")
        if not any(str(o.get("overlay_id")) == overlay_id for o in existing):
            raise ActionError(f"graphic {overlay_id or '?'} is not in the edit")
        out["media_overlays"] = [o for o in out.get("media_overlays") or [] if str(o.get("overlay_id")) != overlay_id]
        out["keyframes"] = [k for k in out.get("keyframes") or [] if str(k.get("group") or "") != camera_group(overlay_id)]
        return out, "Removed a graphic"
    if kind == "update_graphic":
        overlay_id = str(action.get("overlay_id") or "")
        current = next((o for o in existing if str(o.get("overlay_id")) == overlay_id), None)
        if current is None:
            raise ActionError(f"graphic {overlay_id or '?'} is not in the edit")
        raw = dict(current["motion_graphic"])
        if isinstance(action.get("fields"), Mapping):
            raw["fields"] = {**dict(raw.get("fields") or {}), **dict(action["fields"])}
        for key in ("y", "scale", "color", "font", "seconds"):
            if action.get(key) is not None:
                raw[key] = action[key]
        start = float(current.get("start") or 0.0)
    else:
        if len(existing) + sum(1 for p in pending if not p.get("replace")) >= MAX_GRAPHICS:
            raise ActionError(f"at most {MAX_GRAPHICS} graphics per video")
        raw = {k: action.get(k) for k in ("template", "fields", "y", "scale", "color", "font", "seconds", "svg")}
        start = _num(action, "start", 0.0, max(0.0, duration(draft) - 0.3))
        ids = [str(o.get("overlay_id")) for o in out.get("media_overlays") or [] if isinstance(o, dict)]
        ids += [str(p.get("overlay_id")) for p in pending]
        overlay_id = _new_id("graphic", ids)
    photo = None
    if raw.get("template") == "product" or (kind == "update_graphic" and current["motion_graphic"].get("template") == "product"):
        media_id = str(action.get("media_id") or "")
        if media_id:
            media = next((m for m in (kit or {}).get("media") or [] if m.get("media_id") == media_id), None)
            if media is None or media.get("kind") != "photo":
                raise ActionError("the product card needs one of her product photos in this project (media_id)")
            photo = {"media_id": media["media_id"], "uri": media["uri"]}
        elif kind == "update_graphic" and current["motion_graphic"].get("photo"):
            photo = dict(current["motion_graphic"]["photo"])
        else:
            raise ActionError("the product card needs one of her product photos in this project (media_id)")
    try:
        raw, left_out = mg.apply_price_rule(raw, spoken_text(draft), str(draft.get("language_hint") or ""))
    except mg.GraphicError as exc:
        raise ActionError(str(exc)) from None
    kit_font = None
    if str(raw.get("font") or "").startswith("kit:"):
        file_id = str(raw["font"])[4:]
        kit_font = next((f for f in (kit or {}).get("files") or [] if f.get("file_id") == file_id
                         and f.get("kind") == "font"), None)
        if kit_font is None:
            raise ActionError(f"font {raw['font']} is not in her kit")
        raw = {**raw, "font": None}
    try:
        spec = mg.spec_from_dict(raw)
    except mg.GraphicError as exc:
        raise ActionError(str(exc)) from None
    seconds = min(spec.seconds, max(0.5, duration(draft) - start))
    spec_dict = {**spec.as_dict(), "seconds": seconds}
    if kit_font is not None:
        spec_dict["kit_font"] = {"file_id": kit_font["file_id"], "uri": kit_font["uri"]}
    if photo is not None:
        spec_dict["photo"] = photo
    pending.append({"overlay_id": overlay_id, "start": round(start, 3), "spec": spec_dict,
                    "replace": kind == "update_graphic"})
    out[PENDING] = pending
    if spec.template in mg.MOVES_VIDEO:
        out = _video_down(out, overlay_id, start, start + seconds)
    label = spec.template.replace("_", " ")
    said = (f"Changed the {label} graphic" if kind == "update_graphic" else f"Added a {label} graphic at {start:.1f} s")
    return out, said + (f" (left out: {'; '.join(left_out)})" if left_out else "")


def camera_group(overlay_id: str) -> str:
    return f"{overlay_id}-cam"


def _video_down(draft: dict, overlay_id: str, start: float, end: float) -> dict:
    """While a screen shows, her video moves down and the screen sits on top (Figma 3246:121: her picture starts
    at 393 of 693 pt). Cut in dry, back softly at the end (the same move as the Auto-ad "split" cards). The move
    belongs to the graphic: changing or removing the graphic changes or removes it."""
    group = camera_group(overlay_id)
    draft = {**draft, "keyframes": [k for k in draft.get("keyframes") or [] if str(k.get("group") or "") != group]}
    before = {str(k.get("group") or "") for k in _video_keyframes(draft)}
    on = {"y": mg.VIDEO_DOWN}
    moved, _ = _camera(draft, {"type": "camera", "start": start, "end": end,
                               "keys": [{"at": 0.0, "y": 0.0, "curve": "hold"}, {"at": 0.02, **on, "curve": "hold"},
                                        {"at": 0.85, **on, "curve": "ease_in_out"}, {"at": 1.0, "y": 0.0}]})
    n = 0
    for key in moved.get("keyframes") or []:
        if isinstance(key, dict) and key.get("target") == "video" and str(key.get("group") or "") not in before:
            n += 1
            key["group"], key["keyframe_id"] = group, f"{group}-{n}"
    return moved


def spoken_text(draft: Mapping[str, Any]) -> str:
    """Everything she says in the edit (the words of the clips on the timeline): the TikTok price rule checks a
    price against it."""
    words = []
    for clip, _t0, _t1 in timeline(draft):
        c0, c1 = float(clip["start"]), float(clip["end"])
        for w in clip.get("words") or []:
            try:
                start = float(w.get("s", w.get("start")))
            except (TypeError, ValueError, AttributeError):
                continue
            if c0 - 1e-6 <= start < c1:
                words.append(str(w.get("w", w.get("text", ""))).strip())
    return " ".join(w for w in words if w)


PENDING_KIT = "_pending_kit"      # her kit files the worker copies into this project (match_job.use_pending_kit)


def _kit_file(kit, file_id: str) -> dict:
    found = next((f for f in (kit or {}).get("files") or [] if f.get("file_id") == file_id), None)
    if found is None:
        raise ActionError(f"file {file_id or '?'} is not in her kit")
    return dict(found)


def _apply_style(draft: dict, action: Mapping[str, Any], kit) -> tuple[dict, str]:
    from . import reference_style
    style_id = str(action.get("style_id") or "")
    style = next((s for s in (kit or {}).get("styles") or [] if s.get("style_id") == style_id), None)
    if style is None:
        raise ActionError(f"style {style_id or '?'} is not in her kit")
    recipe = reference_style.validate_recipe(style.get("recipe") or {})
    current, applied = deepcopy(draft), 0
    for stage in (reference_style.recipe_actions, reference_style.recipe_actions_after_pace):
        for _label, actions in stage(recipe, summary(current)):
            for item in actions:
                try:
                    current, _line = _apply_one(current, item, kit)
                    applied += 1
                except (ActionError, DraftEditError, ValueError, KeyError, TypeError):
                    continue
    if not applied:
        raise ActionError(f"nothing of the style \"{style.get('name')}\" fits this video")
    return current, f"Applied your style \"{style.get('name')}\""


def _use_kit_file(draft: dict, action: Mapping[str, Any], kit) -> tuple[dict, str]:
    f = _kit_file(kit, str(action.get("file_id") or ""))
    kind = f.get("kind")
    total = duration(draft)
    item: dict = {"file_id": f["file_id"], "kind": kind, "uri": f["uri"], "name": f.get("name")}
    if kind in ("logo", "sticker"):
        start = _num(action, "start", 0.0, max(0.0, total - 0.2), 0.0)
        end = _num(action, "end", start + 0.2, total, total)
        item.update(start=round(start, 3), end=round(end, 3), x=_num(action, "x", 0.0, 1.0, 0.85 if kind == "logo" else 0.5),
                    y=_num(action, "y", 0.0, 1.0, 0.08 if kind == "logo" else 0.4),
                    width=_num(action, "width", 0.1, 1.0, 0.22 if kind == "logo" else 0.4))
        line = f"Added your {kind} \"{f.get('name')}\""
    elif kind in ("sound", "music"):
        start = _num(action, "at" if kind == "sound" else "start", 0.0, total, 0.0)
        item.update(start=round(start, 3), volume=_num(action, "volume", 0.0, 2.0, 1.0 if kind == "sound" else 0.35))
        line = f"Added your {kind} \"{f.get('name')}\""
    elif kind == "filter":
        line = f"Colour filter \"{f.get('name')}\""
    elif kind == "transition":
        rows = timeline(draft)
        if len(rows) < 2:
            raise ActionError("a transition needs two parts")
        after = str(action.get("after_clip_id") or "")
        if not after:
            at = _num(action, "at", 0.0, total)
            after = str(min(rows[:-1], key=lambda r: abs(r[2] - at))[0].get("clip_id"))
        cut = next((r[2] for r in rows[:-1] if str(r[0].get("clip_id")) == after), None)
        if cut is None:
            raise ActionError(f"there is no cut after part {after}")
        item.update(cut=round(cut, 3))
        line = f"Your transition \"{f.get('name')}\" on a cut"
    elif kind == "font":
        line = f"Captions in your font \"{f.get('name')}\""
    else:                                                    # pragma: no cover
        raise ActionError(f"kit file kind {kind} cannot be used here")
    out = deepcopy(draft)
    out[PENDING_KIT] = list(out.get(PENDING_KIT) or []) + [item]
    return out, line


BROLL_LAYOUTS = ("full", "top", "bottom", "left", "right", "stacked", "side_by_side")


def _add_broll(draft: dict, action: Mapping[str, Any], kit) -> tuple[dict, str]:
    """Her own photo / video of this project as a picture over the edit (Editor v5 overlay, any layout)."""
    media_id = str(action.get("media_id") or "")
    media = next((m for m in (kit or {}).get("media") or [] if m.get("media_id") == media_id), None)
    if media is None:
        raise ActionError(f"{media_id or '?'} is not one of her photos or videos in this project")
    start, end = _edit_window(draft, action)
    layout = str(action.get("layout") or "full")
    if layout not in BROLL_LAYOUTS:
        raise ActionError("layout must be one of " + ", ".join(BROLL_LAYOUTS))
    out = deepcopy(draft)
    overlays = [o for o in out.get("media_overlays") or [] if isinstance(o, dict)]
    overlay_id = _new_id("match-broll", [str(o.get("overlay_id")) for o in overlays])
    layer = max([int(o.get("layer") or 0) for o in overlays] + [0]) + 1
    item = {"overlay_id": overlay_id, "kind": media["kind"], "uri": media["uri"], "start": start, "end": end,
            "x": 0.5, "y": 0.5, "width": 1.0, "layer": layer, "layout": layout, "edge": "sharp"}
    if media["kind"] == "video":
        seconds = float(media.get("seconds") or 0) or None
        source_start = _num(action, "from", 0.0, max(0.0, (seconds or 3600) - 0.2), 0.0)
        if seconds is not None and seconds - source_start < 0.2:
            raise ActionError("that moment is past the end of her video")
        item.update(source_start=round(source_start, 3),
                    source_end=round(min(seconds, source_start + (end - start)), 3) if seconds else None,
                    mute_audio=action.get("sound") is not True)
    overlays.append(item)
    out["media_overlays"] = overlays
    return out, f"Added your {media['kind']} \"{media.get('name') or media_id}\" ({layout.replace('_', ' ')})"


PENDING_MEDIA = "_pending_media"   # freeze / reverse videos the worker makes (match_job.make_pending_media)
MAX_REVERSE_SECONDS = 10.0


def _media_clip(draft: dict, kind: str, seconds: float) -> tuple[dict, dict]:
    """A new full-screen clip whose video the worker makes from her own footage, and its source entry."""
    ids = [str(c.get("clip_id")) for c in draft.get("selected") or [] if isinstance(c, dict)]
    clip_id = _new_id(f"match-{kind}", ids)
    source = {"source_asset_id": f"src_{clip_id}", "original_name": f"{clip_id}.mp4", "uri": "",
              "duration_sec": round(seconds, 3)}
    order = max([float(c.get("source_order") or 0) for c in draft.get("selected") or [] if isinstance(c, dict)] + [0]) + 1
    clip = {"clip_id": clip_id, "source_asset_id": source["source_asset_id"], "source_order": order, "start": 0.0,
            "end": round(seconds, 3), "text": "", "caption_text": "", "words": [], "selected": True,
            "audio_muted": False, "audio_volume": 1.0}
    return clip, source


def _freeze(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    seconds = _num(action, "seconds", 0.3, 5.0, 1.0)
    at = _num(action, "at", 0.0, duration(draft))
    clip, source_time = to_source(draft, at)
    start, end = float(clip["start"]), float(clip["end"])
    # the nearest spot that does not cut a word: a clip edge or the middle of a pause between two words
    spots = [start, end] + [(a[1] + b[0]) / 2 for a, b in zip(_word_times(clip), _word_times(clip)[1:]) if b[0] >= a[1]]
    if not clip.get("words") and (clip.get("text") or "").strip() == "":
        spots.append(source_time)
    spot = min(spots, key=lambda v: abs(v - source_time))
    out = deepcopy(draft)
    selected = list(out["selected"])
    position = next(i for i, c in enumerate(selected) if c.get("clip_id") == clip.get("clip_id"))
    frame_at = spot
    if spot - start > 0.05 and end - spot > 0.05:
        try:
            out = split_clip(out, str(clip["clip_id"]), split_time=spot)
        except DraftEditError as exc:
            raise ActionError(f"cannot freeze there: {exc}") from None
        selected = list(out["selected"])
        position += 1                                   # after the left piece
    elif end - spot <= 0.05:
        position += 1                                   # after the whole part (last frame)
        frame_at = max(start, end - 0.04)
    new_clip, source = _media_clip(out, "freeze", seconds)
    selected.insert(position, new_clip)
    out["selected"] = selected
    out["broll_sources"] = list(out.get("broll_sources") or []) + [source]
    out[PENDING_MEDIA] = list(out.get(PENDING_MEDIA) or []) + [
        {"kind": "freeze", "clip_id": new_clip["clip_id"], "source_asset_id": str(clip["source_asset_id"]),
         "at": round(frame_at, 3), "seconds": round(seconds, 3)}]
    return out, f"Freeze frame for {seconds:g} s"


def _reverse(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    clip_id = _clip_id(draft, action)
    out = deepcopy(draft)
    selected = list(out["selected"])
    position = next(i for i, c in enumerate(selected) if c.get("clip_id") == clip_id)
    clip = selected[position]
    start, end = float(clip["start"]), float(clip["end"])
    if end - start > MAX_REVERSE_SECONDS:
        raise ActionError(f"a part played backwards can be at most {MAX_REVERSE_SECONDS:g} s (split it first)")
    rewind = action.get("rewind") is True
    new_clip, source = _media_clip(out, "reverse", end - start)
    new_clip["speed"] = clip.get("speed", 1.0)
    if rewind:
        selected.insert(position + 1, new_clip)
    else:
        selected[position] = new_clip
    out["selected"] = selected
    out["broll_sources"] = list(out.get("broll_sources") or []) + [source]
    out[PENDING_MEDIA] = list(out.get(PENDING_MEDIA) or []) + [
        {"kind": "reverse", "clip_id": new_clip["clip_id"], "source_asset_id": str(clip["source_asset_id"]),
         "start": round(start, 3), "end": round(end, 3), "replaced": None if rewind else clip}]
    return out, ("Rewind after a part" if rewind else "Played a part backwards")


MAX_PAUSE_CUTS = 60


def _word_times(clip: Mapping[str, Any]) -> list[tuple[float, float]]:
    out = []
    for w in clip.get("words") or []:
        if not isinstance(w, Mapping):
            continue
        try:
            a, b = float(w.get("start", w.get("s"))), float(w.get("end", w.get("e")))
        except (TypeError, ValueError):
            continue
        if b > a:
            out.append((a, b))
    return sorted(out)


def _tighten_pauses(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    """Pace: every silence between two words longer than max_pause is cut down to it (the part is split in the
    silence and both sides trimmed), and silence before the first / after the last word of a part too. Words
    are never touched (each side keeps a little air: half the max pause, at most 80 ms)."""
    max_pause = _num(action, "max_pause", 0.1, 1.0)
    only = _clip_id(draft, action) if action.get("clip_id") else None
    pad = min(0.08, max_pause / 2)
    out = deepcopy(draft)
    cuts, saved = 0, 0.0
    position = 0
    while position < len(out["selected"]) and cuts < MAX_PAUSE_CUTS:
        clip = out["selected"][position]
        clip_id = str(clip.get("clip_id"))
        if only and clip_id != only and str(clip.get("parent_clip_id") or "") != only:
            position += 1
            continue
        start, end = float(clip["start"]), float(clip["end"])
        words = [w for w in _word_times(clip) if w[1] > start and w[0] < end]
        if not words:
            position += 1
            continue
        new_start = max(start, words[0][0] - pad) if words[0][0] - start > max_pause else start
        new_end = min(end, words[-1][1] + pad) if end - words[-1][1] > max_pause else end
        if (new_start, new_end) != (start, end) and new_end - new_start > 0.2:
            out = trim_clip(out, clip_id, start=new_start, end=new_end)
            saved += (new_start - start) + (end - new_end)
            start, end = new_start, new_end
        gap = next(((a, b) for a, b in zip(words, words[1:]) if b[0] - a[1] > max_pause), None)
        if gap is None:
            position += 1
            continue
        split_at = round((gap[0][1] + gap[1][0]) / 2, 3)
        out = split_clip(out, clip_id, split_time=split_at)
        left, right = out["selected"][position], out["selected"][position + 1]
        out = trim_clip(out, str(left["clip_id"]), start=float(left["start"]), end=round(gap[0][1] + pad, 3))
        out = trim_clip(out, str(right["clip_id"]), start=round(gap[1][0] - pad, 3), end=float(right["end"]))
        saved += (gap[1][0] - gap[0][1]) - 2 * pad
        cuts += 1
        position += 1                       # continue with the right piece
    if saved < 0.05:
        raise ActionError(f"there are no pauses longer than {max_pause:g} s")
    return out, f"Faster pace: {saved:.1f} s of pauses cut"


def _speed_ramp(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
    clip_id = _clip_id(draft, action)
    a, b = _num(action, "from", 0.5, 3.0), _num(action, "to", 0.5, 3.0)
    if a not in SPEEDS or b not in SPEEDS or a == b:
        raise ActionError("a ramp goes between two different speeds of 0.5, 1, 1.5, 2, 3")
    lo, hi = SPEEDS.index(a), SPEEDS.index(b)
    steps = list(SPEEDS[lo:hi + 1]) if lo < hi else list(reversed(SPEEDS[hi:lo + 1]))
    clip = next(c for c in _clips(draft) if str(c.get("clip_id")) == clip_id)
    start, end = float(clip["start"]), float(clip["end"])
    words = sorted((float(w.get("start", w.get("s"))), float(w.get("end", w.get("e"))))
                   for w in clip.get("words") or [] if isinstance(w, Mapping))
    gaps = [(x[1] + y[0]) / 2 for x, y in zip(words, words[1:]) if y[0] - x[1] >= 0] if words else []
    if not words:
        gaps = [start + (end - start) * i / 20 for i in range(1, 20)]
    cuts: list[float] = []
    for i in range(1, len(steps)):
        target = start + (end - start) * i / len(steps)
        options = [g for g in gaps if g > (cuts[-1] if cuts else start) + 0.25 and g < end - 0.25]
        if options:
            cuts.append(min(options, key=lambda g: abs(g - target)))
    if not cuts:
        raise ActionError("this part is too short to ramp")
    steps = steps[:len(cuts) + 1] if len(cuts) + 1 < len(steps) else steps
    if len(cuts) + 1 < len(steps):
        steps = [steps[0], steps[-1]]
    out = deepcopy(draft)
    position = [str(c.get("clip_id")) for c in out["selected"]].index(clip_id)
    for n, cut in enumerate(cuts[:len(steps) - 1]):
        current = str(out["selected"][position + n]["clip_id"])
        out = split_clip(out, current, split_time=round(cut, 3))      # the pieces take its place, in order
    for n, speed in enumerate(steps):
        out["selected"][position + n]["speed"] = speed
    return out, f"Speed ramp {a:g}× → {b:g}×"


def _video_keyframes(draft: Mapping[str, Any]) -> list[dict]:
    """The draft's keyframes as dicts; a draft that only has legacy Auto Zoom push-ins gets them converted
    (the same conversion the editor makes), so adding a zoom never drops the old ones."""
    if draft.get("keyframes") is not None:
        return [dict(k) for k in draft.get("keyframes") or [] if isinstance(k, dict)]
    out: list[dict] = []
    for zoom in draft.get("zoom_keyframes") or []:
        if isinstance(zoom, dict):
            out.extend(keyframe_to_dict(k) for k in zoom_to_keyframes(zoom))
    return out


def apply_actions(draft: Mapping[str, Any], actions: Sequence[Mapping[str, Any]],
                  validate: Callable[[dict], Any] | None = None, kit: Mapping[str, Any] | None = None) -> Result:
    """Applies the actions in order on ONE copy. Each one that fails is reported and skipped; the others
    apply. `validate` (serde.draft_from_dict in production) checks the final draft: if it refuses it, nothing
    is applied and every action is reported as not done."""
    result = Result(draft=deepcopy(dict(draft)))
    for action in list(actions)[:MAX_ACTIONS]:
        if not isinstance(action, Mapping):
            result.not_done.append({"action": str(action)[:80], "reason": "not an action"})
            continue
        try:
            result.draft, line = _apply_one(result.draft, action, kit)
            result.done.append(line)
        except (ActionError, DraftEditError, ValueError, KeyError, TypeError) as exc:
            result.not_done.append({"action": str(action.get("type") or "?"), "reason": str(exc)[:200]})
    if len(actions) > MAX_ACTIONS:
        result.not_done.append({"action": "more", "reason": f"only {MAX_ACTIONS} changes per request"})
    if validate is not None and result.done:
        try:
            validate(result.draft)
        except Exception as exc:   # the whole request is refused, never a half-valid draft
            return Result(draft=deepcopy(dict(draft)), done=[],
                          not_done=[{"action": "all", "reason": f"the edit would not be valid: {str(exc)[:160]}"}])
    return result


# ---------------------------------------------------------------- asking Claude

SYSTEM_PROMPT = """You are Selly, the video editor inside CutSell. The creator types what she wants changed in
her short selling video. Answer ONLY with JSON: {"actions": [...], "cannot": ["..."], "question": null}.
Rules:
- Use only these actions, with exactly these fields: ACTIONS
- Caption styles PRESETS. Fonts FONTS. Sounds SOUNDS.
- Times are timeline seconds from the edit summary. Point to words by their times in "words".
- Never remove a part unless she asked; never invent what she said.
- If something she asks is not in the list, put a short plain sentence in "cannot" and do the rest.
- "her_kit" (if present) has her own rules, saved styles and files: follow her rules in every request unless she
  asks otherwise; use her files and styles by their ids when she mentions them ("my logo", "my style").
- "her_media" (if present) are the photos and videos she uploaded to THIS project: show them with add_broll by
  media_id ("put my product photo when I say the price").
- TikTok price rule: a price (price, old_price, a $ counter, an offer with a number) ONLY if she says that number
  in her words; never "was / now", "cheapest" or a discount she does not say. CutSell adds "price may vary" itself.
- Screens (add_graphic) when she talks about it, filled ONLY with her words: search (she searched / "search it
  like..."), notification (something arrived / sold), message (what people ask her and her answer), product (she
  names the product; needs media_id = one of her_media photos of it), cart_list (she lists things she used),
  review (a real review she reads or tells; stars only if she says them). No prices on screens. Screens and the
  price move her video down by themselves while they show: do not add a camera move for them.
- If the request is unclear (e.g. "remove the bad part" with several candidates), return no actions and put
  ONE short question with options in "question".
"""


def system_prompt() -> str:
    actions = "\n".join(f"  {name}: {text}" for name, text in ACTIONS.items())
    return (SYSTEM_PROMPT.replace("ACTIONS", "\n" + actions)
            .replace("PRESETS", ", ".join(sorted(CAPTION_PRESETS)))
            .replace("FONTS", ", ".join(sorted(CAPTION_FONTS)))
            .replace("SOUNDS", ", ".join(sorted(SFX_IDS)))
            .replace("TRANSITIONS", ", ".join(STYLE_NAMES))
            .replace("CURVES", "|".join(CURVES))
            .replace("GRAPHICS", "|".join(mg.TEMPLATE_NAMES))
            .replace("GRAPHIC_FIELDS", "; ".join(
                f"{name}: " + ", ".join(f"{f}{'' if f in meta['required'] else '?'}" for f in meta["fields"])
                for name, meta in mg.TEMPLATES.items())))


def parse_reply(text: str) -> dict:
    """The model's JSON (tolerating a code fence or words around it). Bad JSON = nothing to do."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    actions = data.get("actions") if isinstance(data.get("actions"), list) else []
    cannot = [str(c)[:200] for c in data.get("cannot") or [] if str(c).strip()][:6]
    question = data.get("question")
    return {"actions": actions, "cannot": cannot,
            "question": str(question)[:300] if isinstance(question, str) and question.strip() else None}


def plan_request(request: str, draft: Mapping[str, Any], call_model: Callable[[str, str], str],
                 kit: Mapping[str, Any] | None = None) -> dict:
    """Asks the model (call_model(system, user) -> text) what to do for one written request. Her kit (rules, style
    names, file names) goes with it: her rules apply to every request."""
    request = re.sub(r"\s+", " ", str(request or "")).strip()[:300]
    if not request:
        return {"actions": [], "cannot": [], "question": "What would you like to change?"}
    payload: dict = {"request": request, "edit": summary(draft)}
    if kit:
        from .kit_store import for_claude
        payload["her_kit"] = for_claude(dict(kit))
        if kit.get("media"):
            payload["her_media"] = [{k: m.get(k) for k in ("media_id", "kind", "name", "seconds")}
                                    for m in kit["media"]][:40]
    user = json.dumps(payload, ensure_ascii=False)
    return parse_reply(call_model(system_prompt(), user))


def handle_request(request: str, draft: Mapping[str, Any], call_model: Callable[[str, str], str],
                   validate: Callable[[dict], Any] | None = None, kit: Mapping[str, Any] | None = None) -> dict:
    """One written request end to end: plan with the model, apply, report (for the app's "What I did")."""
    plan = plan_request(request, draft, call_model, kit)
    if plan["question"]:
        return {"draft": deepcopy(dict(draft)), "done": [], "not_done": [], "cannot": plan["cannot"],
                "question": plan["question"], "catalog_version": CATALOG_VERSION}
    result = apply_actions(draft, plan["actions"], validate=validate, kit=kit)
    return {"draft": result.draft, "done": result.done, "not_done": result.not_done, "cannot": plan["cannot"],
            "question": None, "catalog_version": CATALOG_VERSION}
