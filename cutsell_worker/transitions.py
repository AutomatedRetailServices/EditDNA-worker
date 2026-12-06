"""Match motor (PO 5 Dec, "movimientos de cámara y zoom y transiciones... hay infinidades"): a transition at a
cut is a short burst of the 8 knobs (keyframes.py) on BOTH sides of the join -- the end of one part and the
start of the next -- so the timeline never gets longer or shorter, captions and sounds stay on their words, and
the iPhone draws exactly the same thing with the same numbers.

Draft field `transitions` (a list; absent = none):

    transition_id   unique id
    after_clip_id   the transition sits on the cut right after this selected clip (never after the last one)
    style           one of STYLES, or "custom"
    duration        seconds, 0.1..1.0, centred on the cut (half before, half after)
    keys            (custom only) up to 12 points {"at": -0.5..0.5 of the duration, knob values, "curve"}:
                    how Claude writes a new transition from a sentence or a measured reference

A transition is an EFFECT layered on the creator's own framing, not a replacement: its scale multiplies hers,
x / y / rotation / tilt / brightness add, opacity multiplies, blur and shake add (capped at 1). Outside its
window the effect is neutral. What it cannot do (honest): blend two pictures at once (a cross-dissolve or a
wipe needs both parts on screen together, which would change the timeline); "dip" and "flash" cover that use.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .keyframes import (CURVES, EXTRA_FIELDS, F_BLUR, F_BRIGHTNESS, F_OPACITY, F_ROTATION, F_SCALE, F_SHAKE,
                        F_SHAKE_SPEED, F_TILT_X, F_TILT_Y, F_X, F_Y, NEUTRAL, field, value_at)

MAX_TRANSITIONS = 120
DURATION_RANGE = (0.1, 1.0)
DEFAULT_DURATION = 0.4
MAX_CUSTOM_KEYS = 12

#: Knob names in a style / custom key -> track point index.
KNOBS = {"scale": F_SCALE, "x": F_X, "y": F_Y, "rotation": F_ROTATION, "tilt_x": F_TILT_X, "tilt_y": F_TILT_Y,
         "blur": F_BLUR, "opacity": F_OPACITY, "brightness": F_BRIGHTNESS, "shake": F_SHAKE,
         "shake_speed": F_SHAKE_SPEED}
#: Allowed range of each knob inside a transition (the effect layer).
KNOB_RANGE = {"scale": (0.3, 3.0), "x": (-1.0, 1.0), "y": (-1.0, 1.0), "rotation": (-720.0, 720.0),
              "tilt_x": (-60.0, 60.0), "tilt_y": (-60.0, 60.0), "blur": (0.0, 1.0), "opacity": (0.0, 1.0),
              "brightness": (-1.0, 1.0), "shake": (0.0, 1.0), "shake_speed": (1.0, 30.0)}

# Each style: (at, knobs, curve) points; `at` is -0.5 (start of the window, before the cut) .. 0.5 (end). The
# first and last points are neutral, so the picture is exactly hers outside the window.
_N = {}
STYLES: dict[str, tuple] = {
    "whip_left": ((-0.5, _N, "ease_in"), (0.0, {"x": -0.28, "scale": 1.6, "blur": 1.0}, "hold"),
                  (0.0001, {"x": 0.28, "scale": 1.6, "blur": 1.0}, "ease_out"), (0.5, _N, "ease_out")),
    "whip_right": ((-0.5, _N, "ease_in"), (0.0, {"x": 0.28, "scale": 1.6, "blur": 1.0}, "hold"),
                   (0.0001, {"x": -0.28, "scale": 1.6, "blur": 1.0}, "ease_out"), (0.5, _N, "ease_out")),
    "whip_up": ((-0.5, _N, "ease_in"), (0.0, {"y": -0.28, "scale": 1.6, "blur": 1.0}, "hold"),
                (0.0001, {"y": 0.28, "scale": 1.6, "blur": 1.0}, "ease_out"), (0.5, _N, "ease_out")),
    "zoom_in": ((-0.5, _N, "ease_in"), (0.0, {"scale": 2.2, "blur": 0.9}, "hold"),
                (0.0001, {"scale": 0.75, "blur": 0.6}, "ease_out"), (0.5, _N, "ease_out")),
    "zoom_out": ((-0.5, _N, "ease_in"), (0.0, {"scale": 0.7, "blur": 0.6}, "hold"),
                 (0.0001, {"scale": 2.0, "blur": 0.9}, "ease_out"), (0.5, _N, "ease_out")),
    "spin": ((-0.5, _N, "ease_in"), (0.0, {"rotation": 180, "scale": 1.6, "blur": 0.8}, "hold"),
             (0.0001, {"rotation": -180, "scale": 1.6, "blur": 0.8}, "ease_out"), (0.5, _N, "ease_out")),
    "flash": ((-0.5, _N, "ease_in"), (0.0, {"brightness": 1.0}, "ease_out"), (0.5, _N, "ease_out")),
    "dip_black": ((-0.5, _N, "ease_in"), (0.0, {"opacity": 0.0}, "ease_out"), (0.5, _N, "ease_out")),
    "dip_white": ((-0.5, _N, "ease_in"), (0.0, {"brightness": 1.0, "opacity": 1.0}, "hold"),
                  (0.0001, {"brightness": 1.0}, "ease_out"), (0.5, _N, "ease_out")),
    "blur": ((-0.5, _N, "ease_in_out"), (0.0, {"blur": 1.0}, "ease_in_out"), (0.5, _N, "ease_in_out")),
    "glitch": ((-0.5, _N, "linear"), (-0.15, {"shake": 1.0, "shake_speed": 24, "brightness": 0.25}, "hold"),
               (0.0, {"shake": 1.0, "shake_speed": 24, "brightness": -0.2, "x": 0.03}, "hold"),
               (0.15, {"shake": 0.6, "shake_speed": 24}, "linear"), (0.5, _N, "linear")),
    "flip": ((-0.5, _N, "ease_in"), (0.0, {"tilt_y": 60, "scale": 1.1, "opacity": 0.4}, "hold"),
             (0.0001, {"tilt_y": -60, "scale": 1.1, "opacity": 0.4}, "ease_out"), (0.5, _N, "ease_out")),
    "punch": ((-0.5, _N, "hold"), (0.0, {"scale": 1.25}, "overshoot"), (0.25, {"scale": 1.12}, "ease_out"),
              (0.5, _N, "ease_out")),
    "shake": ((-0.5, _N, "ease_out"), (0.0, {"shake": 1.0, "shake_speed": 14}, "ease_in"), (0.5, _N, "ease_in")),
}
# 6 Dec (PO "HAZLO TODO"): two-shot transitions -- both parts on screen at once for the transition's length,
# centred on the cut (the end of one part blends into the start of the next; the edit keeps its length).
# style -> ffmpeg xfade transition (the iPhone draws the same, MatchMotor.crossFrame).
CROSS_STYLES = {
    "crossfade": "fade",
    # wipe_left: the next part comes in from the right edge, over the first (wipe_right from the left, wipe_up from
    # the bottom, wipe_down from the top)
    "wipe_left": "wipeleft", "wipe_right": "wiperight", "wipe_up": "wipeup", "wipe_down": "wipedown",
    # slide_left: the first part slides out to the left while the next slides in from the right (and so on)
    "slide_left": "slideleft", "slide_right": "slideright", "slide_up": "slideup", "slide_down": "slidedown",
}
STYLE_NAMES = tuple(sorted(STYLES)) + tuple(sorted(CROSS_STYLES)) + ("custom",)


@dataclass(frozen=True)
class Transition:
    transition_id: str
    after_clip_id: str
    style: str
    duration: float = DEFAULT_DURATION
    keys: tuple = ()          # custom: ((at, ((knob, value), ...), curve), ...)


def _number(value, name, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"transition {name} must be a number") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"transition {name} must be between {low} and {high}")
    return number


def _custom_keys(raw) -> tuple:
    if not isinstance(raw, (list, tuple)) or not 2 <= len(raw) <= MAX_CUSTOM_KEYS:
        raise ValueError(f"a custom transition needs 2..{MAX_CUSTOM_KEYS} keys")
    keys = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("transition keys must be objects")
        at = _number(item.get("at"), "at", -0.5, 0.5)
        knobs = []
        for name, value in item.items():
            if name in ("at", "curve"):
                continue
            if name not in KNOBS:
                raise ValueError(f"unknown transition knob {name}")
            knobs.append((name, _number(value, name, *KNOB_RANGE[name])))
        curve = str(item.get("curve") or "ease_in_out")
        if curve not in CURVES or curve == "bezier":
            raise ValueError("transition key curve must be one of " + ", ".join(c for c in CURVES if c != "bezier"))
        keys.append((at, tuple(sorted(knobs)), curve))
    keys.sort(key=lambda k: k[0])
    if keys[0][0] > -0.5 + 1e-9 or keys[-1][0] < 0.5 - 1e-9:
        raise ValueError("a custom transition must start at -0.5 and end at 0.5")
    if keys[0][1] or keys[-1][1]:
        raise ValueError("a custom transition must start and end neutral (no knob values at -0.5 and 0.5)")
    return tuple(keys)


def transition_from_dict(item) -> Transition:
    if not isinstance(item, dict):
        raise ValueError("transitions items must be objects")
    transition_id = str(item.get("transition_id") or "").strip()
    after = str(item.get("after_clip_id") or "").strip()
    if not transition_id or len(transition_id) > 120 or not after or len(after) > 200:
        raise ValueError("a transition needs transition_id and after_clip_id")
    style = str(item.get("style") or "")
    if style not in STYLE_NAMES:
        raise ValueError("transition style must be one of " + ", ".join(STYLE_NAMES))
    duration = _number(item.get("duration", DEFAULT_DURATION), "duration", *DURATION_RANGE)
    keys = _custom_keys(item.get("keys")) if style == "custom" else ()
    return Transition(transition_id, after, style, duration, keys)


def transitions_from_dict(raw, *, selected_clip_ids=None) -> tuple:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("transitions must be a list")
    if len(raw) > MAX_TRANSITIONS:
        raise ValueError(f"at most {MAX_TRANSITIONS} transitions are allowed")
    items = tuple(transition_from_dict(item) for item in raw)
    if len({t.transition_id for t in items}) != len(items):
        raise ValueError("transition transition_id values must be unique")
    if len({t.after_clip_id for t in items}) != len(items):
        raise ValueError("only one transition per cut")
    return items


def transition_to_dict(t: Transition) -> dict:
    data = {"transition_id": t.transition_id, "after_clip_id": t.after_clip_id, "style": t.style,
            "duration": round(t.duration, 3)}
    if t.style == "custom":
        data["keys"] = [{"at": at, **dict(knobs), **({"curve": curve} if curve != "ease_in_out" else {})}
                        for at, knobs, curve in t.keys]
    return data


def _style_keys(t: Transition) -> tuple:
    if t.style == "custom":
        return t.keys
    return tuple((at, tuple(sorted(knobs.items())), curve) for at, knobs, curve in STYLES[t.style])


def _point(time: float, knobs: dict, curve: str) -> tuple:
    values = [NEUTRAL.get(i, 0.0) for i in range(13)]
    values[0] = time
    for name, value in knobs:
        values[KNOBS[name]] = float(value)
    values[5] = CURVES.index(curve)
    return tuple(values) + (0.42, 0.0, 0.58, 1.0)


def effect_track(transitions, windows, clip_ids) -> tuple:
    """All transitions as ONE effect track on the edited timeline (points like keyframes.timeline_track). A
    transition after the last clip, after a clip that is not in the cut, or wider than the parts it touches
    (it is shortened to fit: never more than half of either part) is skipped / clipped. Overlapping windows
    keep the earlier transition whole."""
    ends = {}
    for clip_id, window in zip(clip_ids, windows):
        ends[clip_id] = window
    order = list(clip_ids)
    points: list = []
    last_end = -1e9
    for t in sorted(transitions, key=lambda t: order.index(t.after_clip_id) if t.after_clip_id in order else 1e9):
        if t.after_clip_id not in order or t.style in CROSS_STYLES:
            continue
        index = order.index(t.after_clip_id)
        if index + 1 >= len(order):
            continue
        a, b = windows[index], windows[index + 1]
        cut = b.timeline_start
        len_a = (a.end - a.start) / a.speed
        len_b = (b.end - b.start) / b.speed
        duration = min(t.duration, len_a, len_b)          # never more than half of either part each side
        if duration < 0.05:
            continue
        start = cut - duration / 2
        if start < last_end - 1e-9:
            continue
        for at, knobs, curve in _style_keys(t):
            points.append(_point(cut + at * duration, knobs, curve))
        last_end = cut + duration / 2
    return tuple(sorted(points, key=lambda p: p[0]))


def compose(base: float, effect: float, index: int) -> float:
    """Her framing with a transition on top (the iPhone uses the same rule)."""
    if index in (F_SCALE, F_OPACITY):
        return base * effect
    if index in (F_BLUR, F_SHAKE):
        return min(1.0, base + effect)
    if index == F_SHAKE_SPEED:
        return max(base, effect)
    return base + effect


def composed_value(base_points, effect_points, time: float, index: int) -> float:
    return compose(value_at(base_points, time, index) if base_points else NEUTRAL.get(index, 0.0),
                   value_at(effect_points, time, index) if effect_points else NEUTRAL.get(index, 0.0), index)


def effect_uses(points, index: int) -> bool:
    return any(abs(field(p, index) - NEUTRAL.get(index, 0.0)) > 1e-9 for p in points)


__all__ = ["STYLES", "STYLE_NAMES", "Transition", "transition_from_dict", "transitions_from_dict",
           "transition_to_dict", "effect_track", "compose", "composed_value", "effect_uses", "EXTRA_FIELDS"]


def cross_cuts(transitions, windows, clip_ids) -> dict:
    """Two-shot transitions: {clip_id of the part that STARTS at the cut: (xfade name, seconds)}. Same fitting
    rules as effect_track (never longer than either part, never overlapping an earlier transition)."""
    order = list(clip_ids)
    out: dict = {}
    last_end = -1e9
    for t in sorted(transitions, key=lambda t: order.index(t.after_clip_id) if t.after_clip_id in order else 1e9):
        if t.style not in CROSS_STYLES or t.after_clip_id not in order:
            continue
        index = order.index(t.after_clip_id)
        if index + 1 >= len(order):
            continue
        a, b = windows[index], windows[index + 1]
        duration = min(t.duration, (a.end - a.start) / a.speed, (b.end - b.start) / b.speed)
        cut = b.timeline_start
        if duration < 0.1 or cut - duration / 2 < last_end - 1e-9:
            continue
        out[order[index + 1]] = (CROSS_STYLES[t.style], round(duration, 3))
        last_end = cut + duration / 2
    return out
