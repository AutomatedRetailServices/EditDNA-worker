"""Editor v5 transform keyframes (CapCut-style): a framing -- scale, position, rotation -- at a moment
of a video clip or of an overlay, smoothly interpolated between keyframes.

Draft field `keyframes` (a list; when the key is present it replaces the legacy `zoom_keyframes`):

    keyframe_id   unique id
    target        "video" | "overlay"
    source_asset_id, source_time   (video) the SOURCE moment, so splits / trims / reorders never move it
    overlay_id, time               (overlay) seconds after the overlay's start on the timeline
    scale         video 1.0..5.0 (zoom in); overlay 0.2..5.0 (a multiplier on its size)
    x, y          offset of the picture's centre as a fraction of the frame (-1..1)
    rotation      degrees (-720..720), on top of the clip's / overlay's own rotation
    origin        "ai" (Auto Zoom AI: drawn only while auto_zoom_enabled) | "user"
    kind, group   informational (the AI moment, the four keyframes of one AI zoom)
    curve         how the value moves from this keyframe to the next: "ease_in_out" (default),
                  "linear", "ease_in", "ease_out", and (Match, 5 Dec) "hold" (stays, then jumps: a cut-like
                  punch), "bounce" (lands and bounces), "overshoot" (goes past and comes back), "bezier"
                  (any shape: `bezier` = [x1, y1, x2, y2], the CSS cubic-bezier control points)

Match motor (PO 5 Dec, "hay infinidades de movimientos de cámara y zooms"): every camera move, zoom and
transition is a mix of 8 knobs over time, so a move is copied by measuring it and invented from a sentence --
never a list of names. Besides scale / x / y / rotation, a keyframe may carry (all optional, neutral default):

    tilt_x, tilt_y   3D tilt in degrees (-60..60): the picture leans back / forward (x) or turns left / right (y),
                     with perspective (focal length PERSPECTIVE_FOCAL x the frame's long side)
    blur             0..1 (1 = a strong motion / focus blur, sigma = BLUR_SIGMA_FRACTION x frame width)
    opacity          0..1 (default 1; 0 = black)
    brightness       -1..1 (default 0; +1 = white flash, -1 = black)
    shake            0..1 (strength of a camera shake; the picture zooms in a little so no edge shows)
    shake_speed      shakes per second, 1..30 (default 8)
The 8th knob, time (ramps, freeze), is a clip property (speed, split into steps), not a keyframe value.

Interpolation (the iPhone preview uses the same rule) -- 21 Oct, CapCut: the VIDEO keyframes form ONE
track over the whole edited video (each keyframe sits where its source moment plays on the timeline),
so the picture moves smoothly across the cut's joins and never jumps. Before the first keyframe and
after the last the value is held; between two keyframes each value moves with the first one's curve
(ease in-out = smoothstep v = a + (b - a) * u*u*(3 - 2u)). An overlay's keyframes are its own track.
Video offsets are limited to what the zoom allows (|x| <= (scale - 1) / 2), so the picture never
shows an empty edge from panning.

An Auto Zoom AI push-in (legacy `zoom_keyframes`: source_time, duration, scale) is four keyframes --
zoom in, hold, zoom out: 1.0 at t, scale at t + r, scale at t + d - r, 1.0 at t + d, with
r = min(0.4, d / 3).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

MAX_KEYFRAMES = 400
VIDEO_SCALE_RANGE = (1.0, 5.0)
OVERLAY_SCALE_RANGE = (0.2, 5.0)
OFFSET_RANGE = (-1.0, 1.0)
ROTATION_RANGE = (-720.0, 720.0)
ZOOM_RAMP_SEC = 0.4
CURVES = ("ease_in_out", "linear", "ease_in", "ease_out", "hold", "bounce", "overshoot", "bezier")
TILT_RANGE = (-60.0, 60.0)
UNIT_RANGE = (0.0, 1.0)
BRIGHTNESS_RANGE = (-1.0, 1.0)
SHAKE_SPEED_RANGE = (1.0, 30.0)
#: Perspective of the 3D tilt: the camera is this many frame long-sides away (the iPhone uses the same).
PERSPECTIVE_FOCAL = 1.5
#: blur 1.0 = a Gaussian blur of this fraction of the frame width (the iPhone uses the same).
BLUR_SIGMA_FRACTION = 0.025
#: shake 1.0 = the picture moves up to this fraction of the frame, turns up to SHAKE_DEGREES and zooms in
#: by SHAKE_COVER so the moving picture never shows an edge (the iPhone uses the same).
SHAKE_OFFSET = 0.02
SHAKE_DEGREES = 1.5
SHAKE_COVER = 0.06

#: Indices of a track point: (time, scale, x, y, rotation, curve, tilt_x, tilt_y, blur, opacity, brightness,
#: shake, shake_speed, bx1, by1, bx2, by2). Old 5- and 6-value points still work (missing = neutral).
F_SCALE, F_X, F_Y, F_ROTATION, F_CURVE = 1, 2, 3, 4, 5
F_TILT_X, F_TILT_Y, F_BLUR, F_OPACITY, F_BRIGHTNESS, F_SHAKE, F_SHAKE_SPEED = 6, 7, 8, 9, 10, 11, 12
F_BEZIER = 13
NEUTRAL = {F_SCALE: 1.0, F_OPACITY: 1.0, F_SHAKE_SPEED: 8.0}
EXTRA_FIELDS = (F_TILT_X, F_TILT_Y, F_BLUR, F_OPACITY, F_BRIGHTNESS, F_SHAKE, F_SHAKE_SPEED)
#: At most this many keyframes are turned into one ffmpeg expression (per clip / overlay).
MAX_EXPRESSION_KEYFRAMES = 48


@dataclass(frozen=True)
class TransformKeyframe:
    keyframe_id: str
    target: str
    scale: float = 1.0
    x: float = 0.0
    y: float = 0.0
    rotation: float = 0.0
    source_asset_id: str = ""
    source_time: float = 0.0
    overlay_id: str = ""
    time: float = 0.0
    origin: str = "user"
    kind: str = "key"
    group: str = ""
    curve: str = "ease_in_out"
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    blur: float = 0.0
    opacity: float = 1.0
    brightness: float = 0.0
    shake: float = 0.0
    shake_speed: float = 8.0
    bezier: tuple = (0.42, 0.0, 0.58, 1.0)

    @property
    def has_effects(self) -> bool:
        return bool(self.tilt_x or self.tilt_y or self.blur or self.opacity != 1.0 or self.brightness or self.shake)


#: One point of a track: (time, scale, x, y, rotation[, curve]) -- curve index into CURVES, default 0.
Point = tuple


def _number(item: dict, key: str, default: float, low: float, high: float) -> float:
    raw = item.get(key, default)
    try:
        value = float(default if raw is None else raw)
    except (TypeError, ValueError):
        raise ValueError(f"keyframe {key} must be a number") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"keyframe {key} must be between {low} and {high}")
    return value


def _bezier(raw) -> tuple:
    """CSS cubic-bezier control points [x1, y1, x2, y2]: x in 0..1 (time must move forward), y in -1..2
    (a curve may go past the target and come back)."""
    if raw is None:
        return (0.42, 0.0, 0.58, 1.0)
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("keyframe bezier must be [x1, y1, x2, y2]")
    try:
        x1, y1, x2, y2 = (float(v) for v in raw)
    except (TypeError, ValueError):
        raise ValueError("keyframe bezier values must be numbers") from None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not (0 <= x1 <= 1 and 0 <= x2 <= 1) \
            or not (-1 <= y1 <= 2 and -1 <= y2 <= 2):
        raise ValueError("keyframe bezier x must be 0..1 and y -1..2")
    return (x1, y1, x2, y2)


def keyframe_from_dict(item) -> TransformKeyframe:
    if not isinstance(item, dict):
        raise ValueError("keyframes items must be objects")
    keyframe_id = str(item.get("keyframe_id") or "").strip()
    if not keyframe_id or len(keyframe_id) > 120:
        raise ValueError("keyframe keyframe_id is required")
    target = str(item.get("target") or "video")
    if target not in ("video", "overlay"):
        raise ValueError("keyframe target must be video or overlay")
    scale_range = VIDEO_SCALE_RANGE if target == "video" else OVERLAY_SCALE_RANGE
    common = dict(
        keyframe_id=keyframe_id, target=target,
        scale=_number(item, "scale", 1.0, *scale_range),
        x=_number(item, "x", 0.0, *OFFSET_RANGE),
        y=_number(item, "y", 0.0, *OFFSET_RANGE),
        rotation=_number(item, "rotation", 0.0, *ROTATION_RANGE),
        origin="ai" if str(item.get("origin") or "user") == "ai" else "user",
        kind=str(item.get("kind") or "key")[:32],
        group=str(item.get("group") or "")[:120],
        curve=str(item.get("curve") or "ease_in_out") if str(item.get("curve") or "ease_in_out") in CURVES else "ease_in_out",
        tilt_x=_number(item, "tilt_x", 0.0, *TILT_RANGE),
        tilt_y=_number(item, "tilt_y", 0.0, *TILT_RANGE),
        blur=_number(item, "blur", 0.0, *UNIT_RANGE),
        opacity=_number(item, "opacity", 1.0, *UNIT_RANGE),
        brightness=_number(item, "brightness", 0.0, *BRIGHTNESS_RANGE),
        shake=_number(item, "shake", 0.0, *UNIT_RANGE),
        shake_speed=_number(item, "shake_speed", 8.0, *SHAKE_SPEED_RANGE),
        bezier=_bezier(item.get("bezier")),
    )
    if target == "video":
        source = str(item.get("source_asset_id") or "")
        if len(source) > 200:
            raise ValueError("keyframe source_asset_id is too long")
        return TransformKeyframe(source_asset_id=source,
                                 source_time=_number(item, "source_time", 0.0, 0.0, 86400.0), **common)
    overlay_id = str(item.get("overlay_id") or "").strip()
    if not overlay_id or len(overlay_id) > 200:
        raise ValueError("overlay keyframe needs overlay_id")
    return TransformKeyframe(overlay_id=overlay_id, time=_number(item, "time", 0.0, 0.0, 86400.0), **common)


def keyframes_from_dict(raw) -> tuple[TransformKeyframe, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("keyframes must be a list")
    if len(raw) > MAX_KEYFRAMES:
        raise ValueError(f"at most {MAX_KEYFRAMES} keyframes are allowed")
    items = tuple(keyframe_from_dict(item) for item in raw)
    if len({k.keyframe_id for k in items}) != len(items):
        raise ValueError("keyframe keyframe_id values must be unique")
    return items


def keyframe_to_dict(keyframe: TransformKeyframe) -> dict:
    data = {"keyframe_id": keyframe.keyframe_id, "target": keyframe.target, "scale": round(keyframe.scale, 4),
            "x": round(keyframe.x, 4), "y": round(keyframe.y, 4), "rotation": round(keyframe.rotation, 2),
            "origin": keyframe.origin, "kind": keyframe.kind}
    if keyframe.group:
        data["group"] = keyframe.group
    if keyframe.curve != "ease_in_out":
        data["curve"] = keyframe.curve
    if keyframe.curve == "bezier":
        data["bezier"] = [round(v, 4) for v in keyframe.bezier]
    for key, neutral, places in (("tilt_x", 0.0, 2), ("tilt_y", 0.0, 2), ("blur", 0.0, 4), ("opacity", 1.0, 4),
                                 ("brightness", 0.0, 4), ("shake", 0.0, 4), ("shake_speed", 8.0, 2)):
        value = getattr(keyframe, key)
        if abs(value - neutral) > 1e-9:          # neutral values are left out: old drafts stay byte for byte
            data[key] = round(value, places)
    if keyframe.target == "video":
        data.update(source_asset_id=keyframe.source_asset_id, source_time=round(keyframe.source_time, 3))
    else:
        data.update(overlay_id=keyframe.overlay_id, time=round(keyframe.time, 3))
    return data


def zoom_to_keyframes(zoom) -> tuple[TransformKeyframe, ...]:
    """One Auto Zoom AI push-in (legacy `zoom_keyframes` item) as its four keyframes: 1.0 at t, the zoom at
    t + ramp_in, held, back to 1.0 at t + d (ramp_out before). Smart zoom (16 Nov): the zoomed keyframes carry
    the pan (x, y) towards her face / the product; no ramps given = the old 0.4 s (min(0.4, d / 3))."""
    get = (lambda key, default=None: zoom.get(key, default)) if isinstance(zoom, dict) else \
        (lambda key, default=None: getattr(zoom, key, default))
    t = float(get("source_time"))
    d = float(get("duration", 1.5) or 1.5)
    s = float(get("scale", 1.08) or 1.08)
    base_id = str(get("keyframe_id") or f"z{int(t * 1000)}")
    origin = "ai" if str(get("origin") or "ai") == "ai" else "user"
    r_in, r_out = zoom_ramps(d, get("ramp_in"), get("ramp_out"))
    x = clamp_offset(s, float(get("x", 0.0) or 0.0))
    y = clamp_offset(s, float(get("y", 0.0) or 0.0))
    steps = ((t, 1.0, 0.0, 0.0), (t + r_in, s, x, y), (t + d - r_out, s, x, y), (t + d, 1.0, 0.0, 0.0))
    return tuple(
        TransformKeyframe(keyframe_id=f"{base_id}-{n}", target="video", scale=round(scale, 4),
                          x=round(px, 4), y=round(py, 4),
                          source_asset_id=str(get("source_asset_id") or ""), source_time=round(time, 3),
                          origin=origin, kind=str(get("kind") or "key")[:32], group=base_id)
        for n, (time, scale, px, py) in enumerate(steps, start=1)
    )


def zoom_ramps(duration: float, ramp_in=None, ramp_out=None) -> tuple[float, float]:
    """Seconds to zoom in and to come back for a zoom of `duration` (the iPhone uses the same rule)."""
    d = max(0.0, float(duration))
    default = min(ZOOM_RAMP_SEC, d / 3.0)
    r_in = float(ramp_in) if ramp_in else default
    r_out = float(ramp_out) if ramp_out else default
    r_in, r_out = max(0.0, min(r_in, d)), max(0.0, min(r_out, d))
    if r_in + r_out > d:                      # never past each other
        k = d / (r_in + r_out)
        r_in, r_out = r_in * k, r_out * k
    return r_in, r_out


def clamp_offset(scale: float, offset: float) -> float:
    """Pan limit at this zoom: the picture never leaves an empty edge."""
    room = max(0.0, (float(scale) - 1.0) / 2.0)
    return max(-room, min(room, float(offset)))


def active(keyframes: Iterable[TransformKeyframe], *, auto_zoom_enabled: bool) -> tuple[TransformKeyframe, ...]:
    """The keyframes that are drawn: the creator's always, the AI's only while Auto Zoom AI is on."""
    return tuple(k for k in keyframes if k.origin != "ai" or auto_zoom_enabled)


def video_track(keyframes: Iterable[TransformKeyframe], *, source_asset_id: str, start: float,
                end: float) -> tuple[Point, ...]:
    """The keyframes of one video clip (source window start..end), as points in SOURCE seconds."""
    points = sorted(
        point(float(k.source_time), k)
        for k in keyframes
        if k.target == "video" and k.source_asset_id in ("", source_asset_id)
        and float(start) - 1e-6 <= float(k.source_time) <= float(end) + 1e-6
    )
    return tuple(points[:MAX_EXPRESSION_KEYFRAMES])


def _curve_index(curve: str) -> int:
    return CURVES.index(curve) if curve in CURVES else 0


def point(time: float, k: TransformKeyframe) -> tuple:
    """A keyframe as a track point (see F_* for the order). Keyframes without effects keep the old 6 values."""
    base = (float(time), float(k.scale), float(k.x), float(k.y), float(k.rotation), _curve_index(k.curve))
    if not k.has_effects and k.curve != "bezier":
        return base
    return base + (float(k.tilt_x), float(k.tilt_y), float(k.blur), float(k.opacity), float(k.brightness),
                   float(k.shake), float(k.shake_speed)) + tuple(float(v) for v in k.bezier)


@dataclass(frozen=True)
class ClipWindow:
    """One kept clip on the edited timeline: its source window and where it starts on the timeline."""
    source_asset_id: str
    start: float
    end: float
    timeline_start: float
    speed: float = 1.0


def clip_windows(clips) -> tuple[ClipWindow, ...]:
    """The kept clips in order, each with its place on the edited timeline (duration = (end - start) / speed)."""
    out, t = [], 0.0
    for clip in clips:
        speed = float(getattr(clip, "speed", 1.0) or 1.0)
        start, end = float(clip.start), float(clip.end)
        out.append(ClipWindow(str(clip.source_asset_id), start, end, t, speed))
        t += max(0.0, end - start) / speed
    return tuple(out)


def timeline_track(keyframes: Iterable[TransformKeyframe], windows: Sequence[ClipWindow]) -> tuple[Point, ...]:
    """All video keyframes as ONE track on the edited timeline: (timeline time, scale, x, y, rotation, curve).
    A keyframe whose source moment is not played (cut out) is left out."""
    points = []
    for k in keyframes:
        if k.target != "video":
            continue
        for w in windows:
            if k.source_asset_id in ("", w.source_asset_id) and w.start - 1e-6 <= float(k.source_time) <= w.end + 1e-6:
                at = w.timeline_start + (float(k.source_time) - w.start) / w.speed
                points.append(point(at, k))
                break
    return tuple(sorted(points)[:MAX_KEYFRAMES])


def clip_track(track: Sequence[Point], window: ClipWindow) -> tuple[Point, ...]:
    """The timeline track seen from one clip, in that clip's SOURCE seconds: the keyframes inside it plus the
    nearest one on each side (outside its window). Interpolating these inside the window gives exactly the
    timeline curve -- so the export moves across the clip's joins like the preview, never jumps."""
    if not track:
        return ()
    end_t = window.timeline_start + (window.end - window.start) / window.speed
    first = max([i for i, p in enumerate(track) if p[0] <= window.timeline_start + 1e-9] or [0])
    last = min([i for i, p in enumerate(track) if p[0] >= end_t - 1e-9] or [len(track) - 1])
    chosen = track[first:last + 1][:MAX_EXPRESSION_KEYFRAMES]
    return tuple((window.start + (p[0] - window.timeline_start) * window.speed,) + tuple(p[1:]) for p in chosen)


def overlay_track(keyframes: Iterable[TransformKeyframe], *, overlay_id: str) -> tuple[Point, ...]:
    points = sorted(
        point(float(k.time), k)
        for k in keyframes if k.target == "overlay" and k.overlay_id == overlay_id
    )
    return tuple(points[:MAX_EXPRESSION_KEYFRAMES])


BOUNCE_N, BOUNCE_D = 7.5625, 2.75
OVERSHOOT_C = 1.70158
BEZIER_STEPS = 8


def _bounce(u: float) -> float:
    n, d = BOUNCE_N, BOUNCE_D
    if u < 1 / d:
        return n * u * u
    if u < 2 / d:
        u -= 1.5 / d
        return n * u * u + 0.75
    if u < 2.5 / d:
        u -= 2.25 / d
        return n * u * u + 0.9375
    u -= 2.625 / d
    return n * u * u + 0.984375


def bezier_samples(control) -> tuple:
    """The cubic-bezier curve as BEZIER_STEPS + 1 (u, value) points, u evenly spaced 0..1 (the expression and the
    iPhone draw straight lines between them -- invisible at 8 steps). x(s) = u is solved by bisection."""
    x1, y1, x2, y2 = control

    def coord(s, a, b):
        return 3 * a * s * (1 - s) ** 2 + 3 * b * s * s * (1 - s) + s ** 3

    out = []
    for i in range(BEZIER_STEPS + 1):
        u = i / BEZIER_STEPS
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if coord(mid, x1, x2) < u:
                lo = mid
            else:
                hi = mid
        out.append((u, coord((lo + hi) / 2, y1, y2)))
    return tuple(out)


def _ease(u: float, curve: int = 0, control=(0.42, 0.0, 0.58, 1.0)) -> float:
    u = max(0.0, min(1.0, u))
    if curve == 1:
        return u
    if curve == 2:
        return u * u
    if curve == 3:
        return u * (2.0 - u)
    if curve == 4:                                      # hold: stays, jumps at the next keyframe
        return 0.0 if u < 1.0 else 1.0
    if curve == 5:
        return _bounce(u)
    if curve == 6:
        v = u - 1.0
        return 1.0 + (OVERSHOOT_C + 1) * v ** 3 + OVERSHOOT_C * v * v
    if curve == 7:
        samples = bezier_samples(control)
        for (ua, va), (ub, vb) in zip(samples, samples[1:]):
            if u <= ub:
                return va + (vb - va) * (u - ua) / max(1e-9, ub - ua)
        return samples[-1][1]
    return u * u * (3.0 - 2.0 * u)


def _curve_of(point) -> int:
    return int(point[5]) if len(point) > 5 else 0


def _control_of(point) -> tuple:
    return tuple(point[F_BEZIER:F_BEZIER + 4]) if len(point) >= F_BEZIER + 4 else (0.42, 0.0, 0.58, 1.0)


def field(point, index: int) -> float:
    """A value of a track point; old short points read the neutral value of the knobs they do not carry."""
    return float(point[index]) if len(point) > index else NEUTRAL.get(index, 0.0)


def has_field(points, index: int) -> bool:
    """Some point of the track moves this knob away from neutral."""
    return any(abs(field(p, index) - NEUTRAL.get(index, 0.0)) > 1e-9 for p in points)


def value_at(points: Sequence[Point], time: float, field: int) -> float:
    """Interpolated value of `field` (1 scale, 2 x, 3 y, 4 rotation) at `time`."""
    index = field
    get = globals()["field"]
    if not points:
        return NEUTRAL.get(index, 0.0)
    if time <= points[0][0]:
        return get(points[0], index)
    if time >= points[-1][0]:
        return get(points[-1], index)
    for a, b in zip(points, points[1:]):
        if a[0] <= time <= b[0]:
            span = b[0] - a[0]
            u = 0.0 if span <= 1e-9 else (time - a[0]) / span
            return get(a, index) + (get(b, index) - get(a, index)) * _ease(u, _curve_of(a), _control_of(a))
    return get(points[-1], index)


def is_constant(points: Sequence[Point], field: int, value: float) -> bool:
    get = globals()["field"]
    return all(abs(get(p, field) - value) < 1e-6 for p in points)


def expression(points: Sequence[Point], field: int, *, offset: float = 0.0, var: str = "t") -> str:
    """ffmpeg expression of `field` over `var`, where `var + offset` is the points' time base.
    Smoothstep between keyframes, held before the first and after the last."""
    index = field
    get = globals()["field"]
    if not points:
        return f"{NEUTRAL.get(index, 0.0):g}"
    if is_constant(points, index, get(points[0], index)):
        return f"{get(points[0], index):.5f}"
    time = f"({var}+{offset:.4f})" if offset else var
    expr = f"{get(points[-1], index):.5f}"
    for a, b in reversed(list(zip(points, points[1:]))):
        span = max(1e-6, b[0] - a[0])
        u = f"clip(({time}-{a[0]:.4f})/{span:.4f},0,1)"
        shaped = shaped_expression(u, _curve_of(a), _control_of(a))
        piece = f"({get(a, index):.5f}+({get(b, index) - get(a, index):.5f})*{shaped})"
        expr = f"if(lt({time},{b[0]:.4f}),{piece},{expr})"
    return f"if(lt({time},{points[0][0]:.4f}),{get(points[0], index):.5f},{expr})"


def shaped_expression(u: str, curve: int, control=(0.42, 0.0, 0.58, 1.0)) -> str:
    """The ffmpeg expression of _ease(u, curve) (same numbers)."""
    if curve == 1:
        return u
    if curve == 2:
        return f"{u}*{u}"
    if curve == 3:
        return f"{u}*(2-{u})"
    if curve == 4:
        return f"gte({u},1)"
    if curve == 5:
        n, d = BOUNCE_N, BOUNCE_D
        return (f"if(lt({u},{1 / d:.6f}),{n}*{u}*{u},if(lt({u},{2 / d:.6f}),{n}*pow({u}-{1.5 / d:.6f},2)+0.75,"
                f"if(lt({u},{2.5 / d:.6f}),{n}*pow({u}-{2.25 / d:.6f},2)+0.9375,{n}*pow({u}-{2.625 / d:.6f},2)+0.984375)))")
    if curve == 6:
        c = OVERSHOOT_C
        return f"(1+{c + 1:.5f}*pow({u}-1,3)+{c:.5f}*pow({u}-1,2))"
    if curve == 7:
        samples = bezier_samples(control)
        expr = f"{samples[-1][1]:.5f}"
        for (ua, va), (ub, vb) in reversed(list(zip(samples, samples[1:]))):
            expr = f"if(lte({u},{ub:.4f}),{va:.5f}+({vb - va:.5f})*({u}-{ua:.4f})/{ub - ua:.4f},{expr})"
        return f"({expr})"
    return f"{u}*{u}*(3-2*{u})"
