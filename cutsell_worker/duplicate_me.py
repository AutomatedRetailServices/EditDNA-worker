"""Duplícate con Selly (PO 10 Dec 2026; Figma 3234:121 Match, 3234:219 editor).

The technique (PO 11 Dec): the SAME person 2 to 4 times in the same space, all on screen at once -- a dialogue with
herself, a "before / after" (one copy still in the boring dress, the other styling it), anything. She records with
the phone still, each take in its own spot (one video, take after take). In Match she asks "duplicate me".

Selly looks at frames of her video + her lines (one Claude call, ~1-2 cents) and says:
  * dialogue: which copy says each line (the one talking is the edit; the others loop a quiet moment of theirs);
  * together: which take is the MAIN one (the edit, with the sound) and the take of each other copy (looped).

The room is her main take itself: the iPhone draws the main take and pastes the other copies on top, cut out with
Apple Vision, exactly where she stood when she recorded them (she can move them with her fingers). Free.

Draft written (no `background`: the main take is the room):
    copies: {"people": [{"person": {}, "start_person": {}, "idle": {"uri": <loop .mp4>}}, ...]}
    each selected clip: "copy": the copy it shows (dialogue: the one talking; together: the main copy)
"""
from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

_LOG = logging.getLogger(__name__)

MIN_COPIES, MAX_COPIES = 2, 4

_ASK = re.compile(r"\b(duplica\w*|duplicate\w*|dupl[ií]c\w*|cl[oó]n\w*|copies|copias|two of me|dos de m[ií]|"
                  r"tres de m[ií]|three of me|talk(ing)? to (my ?self|each other)|hablando (conmigo|entre))\b",
                  re.IGNORECASE)

ROLE_PROMPT = (
    "You help a video editor. One creator recorded a short skit ALONE, playing every character, one line after "
    "another, with the camera still. You get her lines in order. Say which character says each line.\n"
    "Rules: 2 to 4 characters. The same character keeps the same number every time it speaks. Number them in "
    "order of first appearance, starting at 0. Lines that continue the same speaker's thought keep its number. "
    "Never invent or reorder lines.\n"
    "Answer with JSON only: {\"characters\": N, \"names\": [short name per character], \"lines\": [character per line]}"
)


def is_duplicate_request(text: str) -> bool:
    return bool(_ASK.search(str(text or "")))


def assign_roles(lines: list[str], request: str, call_model: Callable[[str, str], str]) -> tuple[int, list[int], bool]:
    """(number of copies, the copy saying each line, whether Selly knew). A bad answer falls back to taking turns
    (0, 1, 0, 1...)."""
    if not lines:
        return MIN_COPIES, [], False
    numbered = "\n".join(f"{i + 1}. {line[:200]}" for i, line in enumerate(lines[:120]))
    user = f"Her request: {request[:200]}\nHer lines:\n{numbered}"
    try:
        raw = call_model(ROLE_PROMPT, user)
        text = raw[raw.index("{"): raw.rindex("}") + 1]
        data = json.loads(text)
        count = int(data["characters"])
        roles = [int(x) for x in data["lines"]]
        if not MIN_COPIES <= count <= MAX_COPIES or len(roles) != len(lines) or any(not 0 <= r < count for r in roles) \
                or len(set(roles)) < MIN_COPIES:
            raise ValueError("roles out of range")
        return count, roles, True
    except Exception as exc:   # the model answered badly or not at all: turns, said in the report
        _LOG.warning("duplicate_roles_fallback %s", exc.__class__.__name__)
        return MIN_COPIES, [i % MIN_COPIES for i in range(len(lines))], False


PLAN_PROMPT = (
    "You help a video editor make a 'same person several times in the same room' video. ONE creator recorded with "
    "the phone still, take after take, standing in a different spot (or wearing a different look) for each copy of "
    "herself. You get frames of her raw video (with their second) and her spoken lines (with their seconds).\n"
    "Decide:\n"
    "- mode 'dialogue' when she talks to herself (lines answer each other), else 'together' (e.g. a before/after: "
    "one copy stays still while another one acts).\n"
    "- copies: 2 to 4, in order of first appearance. For each: a short name and 'loop' = [start, end] seconds of a "
    "moment of that copy alone and NOT talking (shown in a loop while another copy is the main one); for a still "
    "'before' copy use its whole take (at most 20 s).\n"
    "- dialogue: 'lines' = the copy saying each line, in order.\n"
    "- together: 'main' = the copy that acts and carries the video, 'main_take' = [start, end] seconds of its take.\n"
    "Never invent lines. Answer with JSON only: {\"mode\": ..., \"copies\": [{\"name\": ..., \"loop\": [s, e]}], "
    "\"lines\": [...], \"main\": i, \"main_take\": [s, e]}"
)

FRAME_SECONDS = 1.0
MAX_FRAMES = 30


def frames_of(path: str, seconds: float) -> list[tuple[float, str]]:
    """Small JPEG frames (base64) every FRAME_SECONDS (more spread out for long videos), never stored."""
    step = max(FRAME_SECONDS, seconds / MAX_FRAMES)
    out = []
    at = 0.2
    while at < seconds and len(out) < MAX_FRAMES:
        done = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", path,
                               "-frames:v", "1", "-vf", "scale=240:-2", "-q:v", "7", "-f", "image2", "-"],
                              capture_output=True, timeout=60)
        if done.returncode == 0 and done.stdout:
            out.append((round(at, 1), base64.b64encode(done.stdout).decode("ascii")))
        at += step
    return out


def duration_of(path: str) -> float:
    done = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                          capture_output=True, text=True, timeout=60)
    try:
        return float(done.stdout.strip())
    except ValueError:
        return 0.0


def ask_plan(frames: list[tuple[float, str]], clips: list[dict], request: str,
             call_vision: Callable[[str, list], str], seconds: float) -> Optional[dict]:
    """Selly's plan (validated), or None."""
    content: list = []
    for at, jpeg in frames:
        content.append({"type": "text", "text": f"{at:.1f} s"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}})
    lines = "\n".join(f"{i + 1}. [{float(c.get('start', 0)):.1f}-{float(c.get('end', 0)):.1f} s] "
                      f"{str(c.get('text') or '')[:160]}" for i, c in enumerate(clips[:120]))
    content.append({"type": "text", "text": f"Her request: {request[:200]}\nVideo length: {seconds:.1f} s\n"
                                            f"Her lines:\n{lines or '(no speech)'}"})
    try:
        raw = call_vision(PLAN_PROMPT, content)
        plan = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        return validate_plan(plan, len(clips), seconds)
    except Exception as exc:
        _LOG.warning("duplicate_plan_failed %s", exc.__class__.__name__)
        return None


def validate_plan(plan: dict, lines: int, seconds: float) -> dict:
    mode = plan.get("mode")
    copies = plan.get("copies")
    if mode not in ("dialogue", "together") or not isinstance(copies, list) or not MIN_COPIES <= len(copies) <= MAX_COPIES:
        raise ValueError("plan shape")
    loops = []
    for one in copies:
        start, end = (float(x) for x in one["loop"])
        start, end = max(0.0, start), min(seconds or end, end)
        if end - start < 0.4:
            raise ValueError("loop too short")
        loops.append((start, min(end, start + 20.0)))
    out = {"mode": mode, "count": len(copies), "loops": loops, "names": [str(c.get("name") or "")[:30] for c in copies]}
    if mode == "dialogue":
        roles = [int(x) for x in plan["lines"]]
        if len(roles) != lines or any(not 0 <= r < len(copies) for r in roles) or len(set(roles)) < MIN_COPIES:
            raise ValueError("lines")
        out["lines"] = roles
    else:
        main = int(plan["main"])
        start, end = (float(x) for x in plan["main_take"])
        if not 0 <= main < len(copies) or end - start < 1.0:
            raise ValueError("main")
        out["main"], out["main_take"] = main, (max(0.0, start), min(seconds or end, end))
    return out


def placements(count: int) -> list[dict]:
    """Side by side in the room (fractions of the frame from the centre), a little smaller than her."""
    xs = {2: (-0.22, 0.22), 3: (-0.3, 0.0, 0.3), 4: (-0.33, -0.11, 0.11, 0.33)}[count]
    scale = {2: 0.85, 3: 0.72, 4: 0.62}[count]
    return [{"x": x, "y": 0.04, "scale": scale, "rotation": 0.0} for x in xs]


def listening_window(clips: list[dict]) -> tuple[str, float, float]:
    """A short moment of this role when she is not talking: the longest pause between two words inside its clips
    (her face as that character, mouth closed), else the first 1.5 s of its first clip."""
    best = None
    for clip in clips:
        words = [w for w in clip.get("words") or [] if isinstance(w, dict)]
        for a, b in zip(words, words[1:]):
            gap = float(b.get("start", 0)) - float(a.get("end", 0))
            if gap >= 0.4 and (best is None or gap > best[0]):
                best = (gap, str(clip["source_asset_id"]), float(a["end"]), float(b["start"]))
    if best:
        _, source, start, end = best
        mid = (start + end) / 2
        half = max(0.6, min(1.0, (end - start) / 2))
        return source, max(0.0, mid - half), mid + half
    first = clips[0]
    start = float(first.get("start", 0))
    return str(first["source_asset_id"]), start, min(float(first.get("end", start + 1.5)), start + 1.5)


def room_moment(clips: list[dict]) -> tuple[str, float]:
    """The empty room: the source of the first clip, half a second in (she was asked to start with 2 s empty),
    or just before her first word when she started talking sooner."""
    first = min(clips, key=lambda c: (int(c.get("source_order", 0)), float(c.get("start", 0))))
    words = [w for c in clips if c.get("source_asset_id") == first["source_asset_id"] for w in c.get("words") or []]
    first_word = min((float(w.get("start", 0)) for w in words if isinstance(w, dict)), default=2.0)
    return str(first["source_asset_id"]), max(0.0, min(0.5, first_word - 0.3))


def still_at(source: str, at: float, destination: str) -> str:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, at):.3f}", "-i", source,
                    "-frames:v", "1", "-q:v", "3", destination], check=True, capture_output=True, timeout=120)
    if not Path(destination).exists():
        raise ValueError("no picture of the room")
    return destination


def loop_of(source: str, start: float, end: float, destination: str) -> str:
    """Her in that role, silent, at most 1280 px tall (the iPhone plays it in a loop)."""
    length = max(0.4, end - start)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
                    "-i", source, "-an", "-vf", "scale='if(gt(ih,1280),-2,iw)':'if(gt(ih,1280),1280,ih)',format=yuv420p",
                    "-c:v", "libx264", "-crf", "20", "-r", "30", "-movflags", "+faststart", destination],
                   check=True, capture_output=True, timeout=300)
    return destination


def make_copies(draft: dict, sources: list, request: str, call_model: Callable[[str, str], str], io,
                call_vision: Optional[Callable[[str, list], str]] = None, still: Callable = still_at,
                loop: Callable = loop_of, frames: Callable = frames_of, duration: Callable = duration_of) -> dict:
    """The Duplícate project from her draft (Match's answer shape: draft, done, not_done, question, cannot)."""
    out = {"draft": draft, "done": [], "not_done": [], "question": None, "cannot": []}
    clips = [dict(c) for c in draft.get("selected") or [] if isinstance(c, dict)]
    usable = [s for s in sources or [] if isinstance(s, dict) and s.get("uri")]
    if not usable:
        out["cannot"] = ["I need your video to duplicate you."]
        return out
    main_source = str((min(clips, key=lambda c: int(c.get("source_order", 0))) if clips else {}).get("source_asset_id")
                      or usable[0].get("source_asset_id"))
    uris = {str(s.get("source_asset_id")): str(s.get("uri")) for s in usable}
    not_done = []
    with tempfile.TemporaryDirectory(prefix="duplicate-") as directory:
        try:
            local = io.download(uris.get(main_source) or str(usable[0]["uri"]), str(Path(directory) / "raw.mp4"))
            seconds = duration(local)
            plan = ask_plan(frames(local, seconds), clips, request, call_vision, seconds) if call_vision else None
            if plan is None:
                if len(clips) < 2:
                    out["cannot"] = ["I couldn't see your copies in this video. Record each take in its own spot "
                                     "with the phone still, then ask again."]
                    return out
                count, roles, knew = assign_roles([str(c.get("text") or "") for c in clips], request, call_model)
                by_role = {r: [c for c, role in zip(clips, roles) if role == r] for r in range(count)}
                plan = {"mode": "dialogue", "count": count, "lines": roles,
                        "loops": [listening_window(by_role[r])[1:] for r in range(count)]}
                if not knew:
                    not_done.append({"action": "duplicate", "reason": "I couldn't tell the copies apart, so they "
                                                                      "take turns line by line"})
            people = []
            for r, (start, end) in enumerate(plan["loops"]):
                made = loop(local, start, end, str(Path(directory) / f"copy{r + 1}.mp4"))
                people.append({"person": {}, "start_person": {},
                               "idle": {"uri": io.upload_overlay_video(made, f"copy{r + 1}.mp4")}})
        except Exception as exc:
            _LOG.warning("duplicate_failed %s", exc.__class__.__name__)
            out["cannot"] = ["I couldn't make your copies from this video. Record it again with the phone still, "
                             "each take in its own spot."]
            return out
    new = {k: v for k, v in draft.items() if k != "background"}
    if plan["mode"] == "dialogue":
        new["selected"] = [{**c, "copy": role} for c, role in zip(clips, plan["lines"])]
    else:
        start, end = plan["main_take"]
        inside = [{**c, "copy": plan["main"]} for c in clips
                  if c.get("source_asset_id") == main_source and float(c.get("start", 0)) >= start - 0.3
                  and float(c.get("end", 0)) <= end + 0.3]
        # Clean Cut's clips are kept when they cover most of the main take (she talked: her retakes stay out);
        # a take with little or no speech (music, a styling) is kept whole -- Clean Cut only sees speech.
        covered = sum(float(c.get("end", 0)) - float(c.get("start", 0)) for c in inside)
        if covered < 0.6 * (end - start):
            inside = [{"clip_id": "dup-main", "source_asset_id": main_source, "source_order": 0, "start": start,
                       "end": end, "text": "", "caption_text": "", "words": [], "copy": plan["main"]}]
        new["selected"] = inside
    new["copies"] = {"people": people}
    out["draft"] = new
    out["done"] = [f"Made {plan['count']} copies of you in the same room, each where you stood",
                   "Move any copy with your fingers in Edit (Copies)"]
    out["not_done"] = not_done
    return out
