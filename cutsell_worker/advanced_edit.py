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
from .keyframes import keyframe_to_dict, keyframes_from_dict, zoom_to_keyframes
from .sfx_library import SFX_IDS

CATALOG_VERSION = 1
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
    "caption_settings": ("Captions look. {enabled?: bool, preset?: one of PRESETS, font?: one of FONTS, "
                         "x?: 0..1, y?: 0..1 (0 top), scale?: 0.5..2}"),
    "add_text": "Text on top of the video. {text, start: timeline s, end: timeline s, x?: 0..1, y?: 0..1, scale?: 0.5..3}",
    "update_text": "Change a text on top. {overlay_id, text?, start?, end?, x?, y?, scale?}",
    "remove_text": "Remove a text on top. {overlay_id}",
    "add_zoom": "Push in on a moment. {at: timeline s, duration?: 0.5..6 (default 1.5), scale?: 1.05..2 (default 1.15)}",
    "remove_zooms": "Remove every zoom the creator or Auto Zoom added. {}",
    "auto_zoom": "Turn Auto Zoom AI on or off. {enabled: bool}",
    "rotate": "Turn the whole video. {degrees: 0|90|180|270}",
    "mirror": "Flip the whole video left-right. {enabled: bool}",
    "add_sound": "Official sound effect at a moment. {sfx_id: one of SOUNDS, at: timeline s, volume?: 0..2}",
    "video_volume": "Volume of the video's own sound. {volume: 0..2}",
    "clean_voice": "Clean the voice (noise reduction, even loudness). {enabled: bool}",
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
                 "caption_font": draft.get("caption_font", "montserrat"),
                 "auto_zoom_enabled": draft.get("auto_zoom_enabled", False),
                 "rotation": draft.get("rotation", 0), "mirror": draft.get("mirror", False),
                 "video_volume": draft.get("video_volume", 1.0),
                 "clean_voice": draft.get("video_clean_voice", False)},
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

def _apply_one(draft: dict, action: Mapping[str, Any]) -> tuple[dict, str]:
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
        if font is not None and str(font) not in CAPTION_FONTS:
            raise ActionError(f"font '{font}' is not available yet")
        kwargs = {k: action.get(k) for k in ("enabled", "preset", "font", "x", "y", "scale") if action.get(k) is not None}
        if "enabled" in kwargs and not isinstance(kwargs["enabled"], bool):
            raise ActionError("enabled must be true or false")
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
    if kind in ("auto_zoom", "mirror", "clean_voice"):
        field_name = {"auto_zoom": "auto_zoom_enabled", "mirror": "mirror", "clean_voice": "video_clean_voice"}[kind]
        out = deepcopy(draft)
        out[field_name] = _bool(action, "enabled")
        label = {"auto_zoom": "Auto Zoom", "mirror": "Mirror", "clean_voice": "Clean voice"}[kind]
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
    if kind == "video_volume":
        out = deepcopy(draft)
        out["video_volume"] = _num(action, "volume", 0.0, 2.0)
        return out, f"Video volume {out['video_volume']:g}"
    raise ActionError(f"'{kind}' is not something CutSell can do yet")   # pragma: no cover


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
                  validate: Callable[[dict], Any] | None = None) -> Result:
    """Applies the actions in order on ONE copy. Each one that fails is reported and skipped; the others
    apply. `validate` (serde.draft_from_dict in production) checks the final draft: if it refuses it, nothing
    is applied and every action is reported as not done."""
    result = Result(draft=deepcopy(dict(draft)))
    for action in list(actions)[:MAX_ACTIONS]:
        if not isinstance(action, Mapping):
            result.not_done.append({"action": str(action)[:80], "reason": "not an action"})
            continue
        try:
            result.draft, line = _apply_one(result.draft, action)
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
- If the request is unclear (e.g. "remove the bad part" with several candidates), return no actions and put
  ONE short question with options in "question".
"""


def system_prompt() -> str:
    actions = "\n".join(f"  {name}: {text}" for name, text in ACTIONS.items())
    return (SYSTEM_PROMPT.replace("ACTIONS", "\n" + actions)
            .replace("PRESETS", ", ".join(sorted(CAPTION_PRESETS)))
            .replace("FONTS", ", ".join(sorted(CAPTION_FONTS)))
            .replace("SOUNDS", ", ".join(sorted(SFX_IDS))))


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


def plan_request(request: str, draft: Mapping[str, Any], call_model: Callable[[str, str], str]) -> dict:
    """Asks the model (call_model(system, user) -> text) what to do for one written request."""
    request = re.sub(r"\s+", " ", str(request or "")).strip()[:300]
    if not request:
        return {"actions": [], "cannot": [], "question": "What would you like to change?"}
    user = json.dumps({"request": request, "edit": summary(draft)}, ensure_ascii=False)
    return parse_reply(call_model(system_prompt(), user))


def handle_request(request: str, draft: Mapping[str, Any], call_model: Callable[[str, str], str],
                   validate: Callable[[dict], Any] | None = None) -> dict:
    """One written request end to end: plan with the model, apply, report (for the app's "What I did")."""
    plan = plan_request(request, draft, call_model)
    if plan["question"]:
        return {"draft": deepcopy(dict(draft)), "done": [], "not_done": [], "cannot": plan["cannot"],
                "question": plan["question"], "catalog_version": CATALOG_VERSION}
    result = apply_actions(draft, plan["actions"], validate=validate)
    return {"draft": result.draft, "done": result.done, "not_done": result.not_done, "cannot": plan["cannot"],
            "question": None, "catalog_version": CATALOG_VERSION}
