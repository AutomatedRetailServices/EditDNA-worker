"""Match block 2 (PO 5 Dec 2026): copy the STYLE of a reference video the creator likes, never its content.

The reference is MEASURED, not copied:
  * cuts        ffmpeg scene changes -> how often it cuts (seconds per shot)
  * camera      OpenCV, frame to frame inside each shot: zoom, pan, turn -> punch zooms (a jump in a few frames),
                slow push-ins, shake (fast small moves)
  * transitions what happens on the frames around each cut: blur, a flash, a dip to black, a zoom or a whip
  * pace        the reference's own words (ASR) -> silences between words (the max pause to cut hers to)
  * look        16 frames shown to Claude, who picks from CutSell's REAL options (caption styles, fonts, place,
                words at a time, a hook text) and writes a NEW hook for her video -- never the reference's text

Everything ends as a versioned RECIPE (numbers and option names only: no text, no pictures, no voice of the
reference) that is checked value by value (`validate_recipe`) and turned into Advanced edit actions on HER words
(`recipe_actions`): a punch zoom "on every number" lands on her numbers, not on the reference's seconds.

What cannot be copied is said in `not_copied` and shown to her; it is never faked.
"""
from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

RECIPE_VERSION = 1
MAX_REFERENCE_SECONDS = 90.0
MIN_REFERENCE_SECONDS = 3.0
ANALYSIS_FPS = 10
ANALYSIS_WIDTH = 180
SCENE_THRESHOLD = 0.32
FRAMES_FOR_CLAUDE = 16


# ---------------------------------------------------------------- measuring

def _probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", path],
                         check=True, capture_output=True, text=True, timeout=60)
    data = json.loads(out.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    return {"width": int(stream.get("width") or 0), "height": int(stream.get("height") or 0),
            "duration": float((data.get("format") or {}).get("duration") or 0.0)}


def scene_cuts(path: str, *, seconds: float) -> list[float]:
    """Times (s) where the picture changes shot (ffmpeg scene score)."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-t", f"{seconds:.2f}", "-i", path, "-an", "-vf",
                          f"scale={ANALYSIS_WIDTH}:-2,select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=300)
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", out.stderr)]
    cuts: list[float] = []
    for t in times:
        if 0.15 < t < seconds - 0.15 and (not cuts or t - cuts[-1] > 0.25):
            cuts.append(round(t, 3))
    return cuts


def _frames(path: str, *, seconds: float):
    """Grey + colour frames at ANALYSIS_FPS, ANALYSIS_WIDTH wide (numpy arrays)."""
    import numpy as np
    info = _probe(path)
    w = ANALYSIS_WIDTH
    h = max(2, int(round(info["height"] * w / max(1, info["width"]) / 2)) * 2) if info["width"] else w * 16 // 9
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-t", f"{seconds:.2f}", "-i", path,
                          "-an", "-vf", f"fps={ANALYSIS_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True, timeout=300).stdout
    frames = np.frombuffer(raw, dtype=np.uint8)
    count = len(frames) // (w * h * 3)
    return frames[: count * w * h * 3].reshape(count, h, w, 3)


def _motion(prev, cur):
    """(scale, dx, dy, degrees) of the similarity that maps the previous grey frame onto this one; dx / dy as a
    fraction of the frame. None when it cannot be measured (too few features)."""
    import cv2
    import numpy as np
    orb = cv2.ORB_create(400)
    k1, d1 = orb.detectAndCompute(prev, None)
    k2, d2 = orb.detectAndCompute(cur, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 10:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in matches])
    b = np.float32([k2[m.trainIdx].pt for m in matches])
    # About the frame's centre, so a zoom in the middle is a pure scale (no pan).
    h, w = prev.shape[:2]
    centre = np.float32([w / 2, h / 2])
    matrix, inliers = cv2.estimateAffinePartial2D(a - centre, b - centre, method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.0)
    if matrix is None or inliers is None or int(inliers.sum()) < 8:
        return None
    scale = float(math.hypot(matrix[0, 0], matrix[1, 0]))
    degrees = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    return scale, float(matrix[0, 2]) / w, float(matrix[1, 2]) / h, degrees


def _zoom_jump(prev, cur) -> Optional[float]:
    """A sudden zoom between two frames (features often fail across a big jump): the zoom of `prev` that matches
    `cur` best (normalised cross-correlation of the centre, small shifts allowed). None when none clearly does."""
    import cv2
    import numpy as np
    h, w = prev.shape[:2]
    my, mx = int(h * 0.2), int(w * 0.2)
    probe = cur[my:h - my, mx:w - mx]

    def score(scale: float) -> float:
        big = cv2.resize(prev, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
        oy, ox = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
        frame = big[oy:oy + h, ox:ox + w]
        return float(cv2.matchTemplate(frame, probe, cv2.TM_CCOEFF_NORMED).max())

    flat = score(1.0)
    best = max(((score(s), s) for s in np.arange(1.06, 1.81, 0.03)), default=(0.0, 1.0))
    if best[0] > 0.75 and best[0] - flat > 0.15:
        return float(best[1])
    return None


@dataclass
class Measures:
    duration: float
    width: int
    height: int
    cuts: list = field(default_factory=list)
    shot_seconds: float = 0.0
    punch_zooms: list = field(default_factory=list)       # times (s) of a fast zoom-in inside a shot
    push_zooms: list = field(default_factory=list)        # (start, end, scale) slow push-ins
    shake: float = 0.0                                    # 0..1
    transitions: dict = field(default_factory=dict)       # style -> how many cuts look like it
    flashes: int = 0
    words_per_second: float = 0.0
    pause_p75: Optional[float] = None
    has_voice: bool = False
    frames_jpeg: list = field(default_factory=list)       # base64 JPEGs for Claude (never stored)

    def public(self) -> dict:
        """What may be stored / logged / shown: numbers only."""
        return {"duration": round(self.duration, 2), "cuts": len(self.cuts), "shot_seconds": round(self.shot_seconds, 2),
                "punch_zooms": len(self.punch_zooms), "push_zooms": len(self.push_zooms), "shake": round(self.shake, 2),
                "transitions": dict(self.transitions), "flashes": self.flashes,
                "words_per_second": round(self.words_per_second, 2),
                "pause_p75": None if self.pause_p75 is None else round(self.pause_p75, 3),
                "has_voice": self.has_voice, "orientation": "vertical" if self.height >= self.width else "horizontal"}


def measure(path: str, *, transcribe: Optional[Callable] = None, frames_for_claude: int = FRAMES_FOR_CLAUDE) -> Measures:
    import cv2
    import numpy as np

    info = _probe(path)
    if info["duration"] < MIN_REFERENCE_SECONDS:
        raise ValueError("reference_too_short")
    seconds = min(info["duration"], MAX_REFERENCE_SECONDS)
    m = Measures(duration=seconds, width=info["width"], height=info["height"])
    m.cuts = scene_cuts(path, seconds=seconds)
    m.shot_seconds = seconds / (len(m.cuts) + 1)

    frames = _frames(path, seconds=seconds)
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    n = len(grey)
    # A punch zoom changes the picture as much as a cut: if the frame after a "cut" is the frame before, larger,
    # it is a zoom inside the shot.
    real_cuts = []
    for c in m.cuts:
        i = int(round(c * ANALYSIS_FPS))
        jump = None
        for a, b in ((i - 1, i), (i - 1, i + 1), (i, i + 1)):
            if 0 <= a < n and 0 <= b < n:
                jump = jump or _motion(grey[a], grey[b])
        zoom = jump[0] if jump else None
        if zoom is None or zoom < 1.08:
            zoom = None
            for a, b in ((i - 1, i), (i - 1, i + 1)):
                if 0 <= a < n and 0 <= b < n and zoom is None:
                    zoom = _zoom_jump(grey[a], grey[b])
        if zoom and zoom >= 1.08:
            m.punch_zooms.append(round(c, 2))
        else:
            real_cuts.append(c)
    m.cuts = real_cuts
    m.shot_seconds = seconds / (len(m.cuts) + 1)
    cut_frames = {int(round(c * ANALYSIS_FPS)) for c in m.cuts}
    near_cut = set()
    for c in cut_frames:
        near_cut.update(range(c - 1, c + 2))
    brightness = np.array([g.mean() for g in grey]) if n else np.array([])
    sharp = np.array([cv2.Laplacian(g, cv2.CV_64F).var() for g in grey]) if n else np.array([])

    # camera moves inside shots
    steps = []
    for i in range(1, n):
        if i in near_cut:
            steps.append(None)
            continue
        steps.append(_motion(grey[i - 1], grey[i]))
    scales = [s[0] if s else 1.0 for s in steps]
    shifts = [math.hypot(s[1], s[2]) if s else 0.0 for s in steps]
    i = 0
    m.punch_zooms.sort()
    while i < len(scales):
        # punch: >= 10 % zoom in within 3 frames
        window = scales[i:i + 3]
        if window and np.prod(window) >= 1.10 and scales[i] > 1.02:
            t = round((i + 1) / ANALYSIS_FPS, 2)
            if all(abs(t - p) > 0.3 for p in m.punch_zooms):
                m.punch_zooms.append(t)
            i += 4
            continue
        i += 1
    run_start, total = None, 1.0
    for i, s in enumerate(scales + [1.0]):
        if 1.002 < s < 1.06:
            run_start = i if run_start is None else run_start
            total *= s
        else:
            if run_start is not None and i - run_start >= 5 and total >= 1.06:
                m.push_zooms.append((round(run_start / ANALYSIS_FPS, 2), round(i / ANALYSIS_FPS, 2), round(total, 3)))
            run_start, total = None, 1.0
    measured = [x for x, s in zip(shifts, steps) if s]
    if len(measured) >= 6:
        jitter = float(np.median(np.abs(np.diff(measured))))
        m.shake = round(min(1.0, max(0.0, (jitter - 0.002) / 0.02)), 2)

    # what happens around each cut
    styles: dict[str, int] = {}
    for c in sorted(cut_frames):
        lo, hi = max(0, c - 3), min(n, c + 3)
        if hi - lo < 3:
            continue
        around_b = brightness[lo:hi]
        before = brightness[max(0, lo - 4):lo]
        after = brightness[hi:hi + 4]
        base_b = float(np.median(np.concatenate([before, after]))) if len(before) + len(after) else float(np.median(around_b))
        base_s = float(np.median(np.concatenate([sharp[max(0, lo - 4):lo], sharp[hi:hi + 4]]))) if hi + 4 <= n else float(np.median(sharp))
        style = None
        if around_b.max() > base_b + 60 or around_b.max() > 235 and base_b < 200:
            style = "flash"; m.flashes += 1
        elif around_b.min() < min(25.0, base_b * 0.35):
            style = "dip_black"
        elif base_s > 0 and sharp[lo:hi].min() < base_s * 0.35:
            moves = [steps[j - 1] for j in range(lo, hi) if 0 < j <= len(steps) and steps[j - 1]]
            sideways = any(abs(s[1]) > 0.05 for s in moves)
            zoomy = any(abs(s[0] - 1) > 0.08 for s in moves)
            style = "whip_left" if sideways else "zoom_in" if zoomy else "blur"
        if style:
            styles[style] = styles.get(style, 0) + 1
    m.transitions = styles

    # her words? no: the REFERENCE's words, only to measure its pace (never kept, never shown)
    if transcribe is not None:
        try:
            heard = transcribe(path)
            words = [(float(w["s"]), float(w["e"])) for w in heard.get("words", []) if float(w["e"]) > float(w["s"])]
            words = [w for w in words if w[0] < seconds]
            if len(words) >= 6:
                m.has_voice = True
                m.words_per_second = len(words) / max(1.0, words[-1][1] - words[0][0])
                gaps = sorted(max(0.0, b[0] - a[1]) for a, b in zip(words, words[1:]))
                m.pause_p75 = gaps[int(0.75 * (len(gaps) - 1))]
        except Exception:
            m.has_voice = False

    if frames_for_claude and n:
        picks = np.linspace(0, n - 1, min(frames_for_claude, n)).round().astype(int)
        for i in picks:
            big = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{i / ANALYSIS_FPS:.2f}",
                                  "-i", path, "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "6", "-f", "image2",
                                  "-c:v", "mjpeg", "-"], capture_output=True, timeout=60).stdout
            if big:
                m.frames_jpeg.append(base64.b64encode(big).decode("ascii"))
    return m


# ---------------------------------------------------------------- the recipe

PACE_RANGE = (0.12, 0.8)
ZOOM_STYLES = ("punch", "push", "none")
ZOOM_ON = ("numbers", "emphasis", "every", "none")
SOUND_ON = ("cuts", "zooms", "none")


def _clamp(value, low, high, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(low, min(high, number))


def validate_recipe(raw: Mapping[str, Any]) -> dict:
    """Every value checked: out of range = clamped to the limit; an option that does not exist = dropped (and
    said in not_copied). The recipe never carries the reference's words or pictures (only a NEW hook for her)."""
    from .caption_render import CAPTION_FONTS, CAPTION_PRESETS
    from .sfx_library import SFX_IDS
    from .transitions import STYLES

    raw = dict(raw or {})
    not_copied = [str(x)[:140] for x in raw.get("not_copied") or [] if str(x).strip()][:8]
    out: dict = {"version": RECIPE_VERSION, "confidence": _clamp(raw.get("confidence"), 0.0, 1.0, 0.5)}
    pace = raw.get("pace") or {}
    out["pace"] = {"max_pause": _clamp(pace.get("max_pause"), *PACE_RANGE, None) if pace.get("max_pause") is not None else None}
    cap = raw.get("captions") or {}
    # A reference never turns HER captions off (live check 5 Dec: a reference without captions did): captions
    # sell, so a reference only changes how they look.
    captions: dict = {}
    if cap.get("preset") is not None:
        if str(cap["preset"]) in CAPTION_PRESETS:
            captions["preset"] = str(cap["preset"])
        else:
            not_copied.append("the exact caption style (I used the closest one I have)")
    if cap.get("font") is not None:
        if str(cap["font"]) in CAPTION_FONTS:
            captions["font"] = str(cap["font"])
        else:
            not_copied.append("the exact caption font")
    if cap.get("y") is not None:
        captions["y"] = round(_clamp(cap.get("y"), 0.08, 0.92, 0.7), 3)
    if cap.get("scale") is not None:
        captions["scale"] = round(_clamp(cap.get("scale"), 0.5, 2.0, 1.0), 2)
    if cap.get("words") is not None:
        words = int(_clamp(cap.get("words"), 1, 3, 3))
        captions["words"] = words
    if str(cap.get("animation") or "") in ("pop", "karaoke", "typewriter", "none"):
        captions["animation"] = str(cap["animation"])
    out["captions"] = captions
    hook = raw.get("hook")
    if isinstance(hook, Mapping) and str(hook.get("text") or "").strip():
        out["hook"] = {"text": re.sub(r"\s+", " ", str(hook["text"])).strip()[:80],
                       "y": round(_clamp(hook.get("y"), 0.05, 0.95, 0.18), 3),
                       "scale": round(_clamp(hook.get("scale"), 0.5, 3.0, 1.2), 2),
                       "seconds": round(_clamp(hook.get("seconds"), 1.0, 6.0, 3.0), 2)}
    zoom = raw.get("zoom") or {}
    style = str(zoom.get("style") or "none")
    out["zoom"] = {"style": style if style in ZOOM_STYLES else "none",
                   "on": str(zoom.get("on")) if str(zoom.get("on")) in ZOOM_ON else "emphasis",
                   "every_seconds": round(_clamp(zoom.get("every_seconds"), 1.5, 20.0, 5.0), 2),
                   "scale": round(_clamp(zoom.get("scale"), 1.05, 1.6, 1.2), 3)}
    trans = raw.get("transitions") or {}
    tstyle = str(trans.get("style") or "none")
    if tstyle not in STYLES and tstyle != "none":
        not_copied.append("that exact transition (I used a close one)" if trans.get("fallback") else "the transitions")
        tstyle = str(trans.get("fallback")) if str(trans.get("fallback")) in STYLES else "none"
    out["transitions"] = {"style": tstyle, "per_minute": round(_clamp(trans.get("per_minute"), 0.0, 40.0, 6.0), 2),
                          "duration": round(_clamp(trans.get("duration"), 0.1, 1.0, 0.35), 3)}
    out["shake"] = round(_clamp(raw.get("shake"), 0.0, 1.0, 0.0), 2)
    sound = raw.get("sound") or {}
    sfx = str(sound.get("sfx_id") or "")
    out["sound"] = {"sfx_id": sfx if sfx in SFX_IDS else None,
                    "on": str(sound.get("on")) if str(sound.get("on")) in SOUND_ON else "none"}
    if sfx and sfx not in SFX_IDS:
        not_copied.append("that sound effect")
    if raw.get("music"):
        not_copied.append("the music (Match does not add music yet)")
    out["not_copied"] = list(dict.fromkeys(not_copied))[:8]
    return out


def measured_recipe(m: Measures) -> dict:
    """The recipe from the measures alone (also the fallback when Claude does not answer): pace, zoom, cuts'
    transitions and shake are numbers; the look stays as she has it."""
    raw: dict = {"confidence": 0.6, "captions": {}, "not_copied": []}
    if m.has_voice and m.pause_p75 is not None:
        raw["pace"] = {"max_pause": max(PACE_RANGE[0], min(PACE_RANGE[1], m.pause_p75 + 0.05))}
    if m.punch_zooms:
        rate = m.duration / max(1, len(m.punch_zooms))
        raw["zoom"] = {"style": "punch", "on": "emphasis" if rate > 3 else "every", "every_seconds": rate, "scale": 1.22}
    elif m.push_zooms:
        avg = sum(z[2] for z in m.push_zooms) / len(m.push_zooms)
        raw["zoom"] = {"style": "push", "on": "every", "every_seconds": m.duration / len(m.push_zooms), "scale": avg}
    if m.transitions:
        style, count = max(m.transitions.items(), key=lambda kv: kv[1])
        raw["transitions"] = {"style": style, "per_minute": sum(m.transitions.values()) / m.duration * 60.0,
                              "duration": 0.3}
    raw["shake"] = m.shake if m.shake >= 0.3 else 0.0
    if not m.has_voice:
        raw["not_copied"].append("the pace of speech (the reference has no voice)")
    return validate_recipe(raw)


RECIPE_PROMPT = """You look at frames of a REFERENCE short video a creator likes, plus numbers measured from it, and
pick how HER video should look to match its STYLE. You never copy its words, people or pictures.
Answer ONLY JSON:
{"confidence": 0..1,
 "captions": {"enabled": bool, "preset": PRESETS, "font": FONTS, "y": 0..1 (0 top), "scale": 0.5..2, "words": 1|2|3, "animation": none|pop|karaoke|typewriter},
 "hook": {"text": "a NEW short title for HER video topic in the reference's tone (max 8 words) or null", "y": 0..1,
          "scale": 0.5..3, "seconds": 1..6} or null,
 "zoom": {"style": "punch"|"push"|"none", "on": "numbers"|"emphasis"|"every"|"none", "every_seconds": 1.5..20, "scale": 1.05..1.6},
 "transitions": {"style": TRANSITIONS or "none", "per_minute": 0..40, "duration": 0.1..1},
 "shake": 0..1, "sound": {"sfx_id": SOUNDS or null, "on": "cuts"|"zooms"|"none"}, "music": bool,
 "not_copied": ["short plain sentences of what you see that CutSell cannot do, e.g. a sticker or a green screen"]}
Use only the listed options. Prefer the measured numbers for pace, zoom and transitions; your eyes decide the
captions (style, font, place, words at a time) and whether there is a title on top."""


def recipe_prompt() -> str:
    from .caption_render import CAPTION_FONTS, CAPTION_PRESETS
    from .sfx_library import SFX_IDS
    from .transitions import STYLES
    return (RECIPE_PROMPT.replace("PRESETS", "|".join(sorted(CAPTION_PRESETS)))
            .replace("FONTS", "|".join(sorted(CAPTION_FONTS)))
            .replace("TRANSITIONS", "|".join(sorted(STYLES))).replace("SOUNDS", "|".join(sorted(SFX_IDS))))


def ask_claude_for_recipe(m: Measures, her_summary: Mapping[str, Any], call_vision: Callable[[str, list], str]) -> dict:
    """call_vision(system, content_blocks) -> text. The content is the frames + the measured numbers + a short
    note of HER video's topic (so the hook is about her product). Falls back to the measured recipe."""
    base = measured_recipe(m)
    content: list = []
    for jpeg in m.frames_jpeg[:FRAMES_FOR_CLAUDE]:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}})
    topic = " ".join(str(p.get("text") or "") for p in her_summary.get("parts") or [])[:600]
    content.append({"type": "text", "text": json.dumps(
        {"measured": m.public(), "measured_recipe": base, "her_video_topic": topic}, ensure_ascii=False)})
    try:
        text = call_vision(recipe_prompt(), content)
        match = re.search(r"\{.*\}", text or "", re.S)
        raw = json.loads(match.group(0)) if match else None
    except Exception:
        raw = None
    if not isinstance(raw, dict):
        base["not_copied"] = list(dict.fromkeys(base["not_copied"] + ["the captions' look (I kept yours)"]))
        return base
    # measured numbers win where they exist
    if base["pace"]["max_pause"] is not None:
        raw["pace"] = base["pace"]
    if base["zoom"]["style"] != "none":
        raw.setdefault("zoom", {}).update({k: base["zoom"][k] for k in ("style", "every_seconds", "scale")})
    if base["transitions"]["style"] != "none":
        raw["transitions"] = base["transitions"]
    raw["shake"] = max(float(base["shake"]), _clamp(raw.get("shake"), 0, 1, 0))
    raw["not_copied"] = list(raw.get("not_copied") or []) + base["not_copied"]
    recipe = validate_recipe(raw)
    if recipe["confidence"] < 0.5:     # low confidence: only the safe parts (pace and captions)
        recipe.update(zoom={"style": "none", "on": "none", "every_seconds": 5.0, "scale": 1.2},
                      transitions={"style": "none", "per_minute": 0.0, "duration": 0.35}, shake=0.0)
        recipe.pop("hook", None)
        recipe["not_copied"].append("some of the style (I was not sure, so I copied only the pace and captions)")
    return recipe


# ---------------------------------------------------------------- recipe -> her edit

_NUMBER = re.compile(r"\d|%|\$|€|£")


def _her_words(summary: Mapping[str, Any]) -> list[tuple[str, float]]:
    return [(str(w), float(t)) for p in summary.get("parts") or [] for w, t in p.get("words") or []]


def recipe_actions(recipe: Mapping[str, Any], summary: Mapping[str, Any]) -> list[tuple[str, list[dict]]]:
    """Advanced edit actions that give HER video the recipe's pace and captions, as (what was copied, actions)
    groups. The time-placed part comes after (recipe_actions_after_pace), on her tightened edit."""
    groups: list[tuple[str, list[dict]]] = []
    if (recipe.get("pace") or {}).get("max_pause"):
        groups.append((f"the pace (pauses up to {recipe['pace']['max_pause']:.2f} s)",
                       [{"type": "tighten_pauses", "max_pause": recipe["pace"]["max_pause"]}]))
    cap = dict(recipe.get("captions") or {})
    cap_action = {"type": "caption_settings",
                  **{k: v for k, v in cap.items() if k in ("enabled", "preset", "font", "y", "scale", "words", "animation")}}
    if len(cap_action) > 1:
        words = cap.get("words")
        label = "the captions" + (f" ({words} word{'s' if words > 1 else ''} at a time)" if words else "")
        groups.append((label, [cap_action]))
    return groups


def recipe_actions_after_pace(recipe: Mapping[str, Any], summary: Mapping[str, Any]) -> list[tuple[str, list[dict]]]:
    """The time-placed part of the recipe on HER edit (after the pace was tightened: times change)."""
    groups: list[tuple[str, list[dict]]] = []
    total = float(summary.get("duration") or 0.0)
    words = _her_words(summary)
    hook = recipe.get("hook")
    if hook and total > 1.0:
        groups.append(("a title on top in its style", [{
            "type": "add_text", "text": hook["text"], "start": 0.0, "end": round(min(total, hook["seconds"]), 3),
            "x": 0.5, "y": hook["y"], "scale": hook["scale"]}]))
    zoom = recipe.get("zoom") or {}
    if zoom.get("style") in ("punch", "push") and words:
        every = float(zoom.get("every_seconds") or 5.0)
        if zoom.get("on") == "numbers":
            moments = [t for w, t in words if _NUMBER.search(w)]
        elif zoom.get("on") == "emphasis":
            moments = [t for w, t in words if _NUMBER.search(w) or len(w.strip(".,!?¡¿")) >= 7]
        else:
            moments = [t for _w, t in words]
        chosen: list[float] = []
        for t in moments:
            if (not chosen or t - chosen[-1] >= every * 0.8) and t < total - 0.4:
                chosen.append(t)
        scale = float(zoom.get("scale") or 1.2)
        actions = []
        for t in chosen[:20]:
            if zoom["style"] == "punch":
                actions.append({"type": "camera", "start": round(max(0.0, t - 0.02), 3),
                                "end": round(min(total, t + 1.2), 3), "keys": [
                                    {"at": 0.0, "scale": 1.0, "curve": "hold"},
                                    {"at": 0.02, "scale": scale, "curve": "hold"},
                                    {"at": 1.0, "scale": 1.0}]})
            else:
                actions.append({"type": "camera", "start": round(t, 3),
                                "end": round(min(total, t + max(1.0, min(4.0, every * 0.8))), 3), "keys": [
                                    {"at": 0.0, "scale": 1.0, "curve": "ease_in_out"},
                                    {"at": 0.85, "scale": scale, "curve": "ease_out"},
                                    {"at": 1.0, "scale": 1.0}]})
        if actions:
            groups.append((f"its {zoom['style']} zooms ({len(actions)})", actions))
    trans = recipe.get("transitions") or {}
    cuts = list(summary.get("parts") or [])[:-1]
    if trans.get("style") and trans["style"] != "none" and cuts and trans.get("per_minute"):
        # as many per minute as the reference, spread over her cuts (a jump cut inside a sentence stays clean)
        want = min(len(cuts), max(1, round(float(trans["per_minute"]) * total / 60.0)))
        step = len(cuts) / want
        picks = sorted({min(len(cuts) - 1, int(step * (k + 0.5))) for k in range(want)})
        actions = [{"type": "add_transition", "after_clip_id": cuts[n]["clip_id"], "style": trans["style"],
                    "duration": trans.get("duration", 0.35)} for n in picks]
        groups.append((f"its {trans['style'].replace('_', ' ')} transitions ({len(actions)})", actions))
    if float(recipe.get("shake") or 0) >= 0.3 and total > 0.5:
        level = round(float(recipe["shake"]) * 0.5, 2)
        groups.append(("its handheld camera feel", [{"type": "camera", "start": 0.0, "end": round(total, 3), "keys": [
            {"at": 0.0, "shake": level, "shake_speed": 6, "curve": "linear"},
            {"at": 1.0, "shake": level, "shake_speed": 6}]}]))
    sound = recipe.get("sound") or {}
    if sound.get("sfx_id") and sound.get("on") == "cuts" and cuts:
        groups.append((f"a \"{sound['sfx_id']}\" sound on the cuts", [
            {"type": "add_sound", "sfx_id": sound["sfx_id"], "at": round(max(0.0, float(p["end"]) - 0.05), 3),
             "volume": 0.8} for p in cuts[:20]]))
    return groups
