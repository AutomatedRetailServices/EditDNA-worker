"""Duplícate con Selly (PO 10 Dec 2026; Figma 3234:121 Match, 3234:219 editor).

She records ONE raw video with the phone still: about 2 s of the empty room, then every role of her skit, one line
after another. In Match she asks "duplicate me" (with or without a reference). Selly:

1. reads her lines and says which role (character) says each one -- the only model call (~1 cent);
2. takes a picture of the empty room from the start of her video (the draft's green screen `background`);
3. makes, for each role, a short silent loop of her in that role (her "listening" pose while another copy talks);
4. places the copies side by side in the room (she moves them with her fingers in the editor afterwards).

The iPhone draws every frame (the room, then each copy cut out of her video with Apple Vision): free.

Draft written:
    background: {"kind": "photo", "uri": <room .jpg>, "media_id": "room"}
    copies: {"people": [{"person": {...}, "start_person": {...}, "idle": {"uri": <loop .mp4>}}, ...]}
    each selected clip: "copy": the role speaking in it
"""
from __future__ import annotations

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
                still: Callable = still_at, loop: Callable = loop_of) -> dict:
    """The Duplícate project from her draft (Match's answer shape: draft, done, not_done, question, cannot)."""
    out = {"draft": draft, "done": [], "not_done": [], "question": None, "cannot": []}
    clips = [dict(c) for c in draft.get("selected") or [] if isinstance(c, dict)]
    if len(clips) < 2:
        out["cannot"] = ["To duplicate you I need at least two lines: say each role one after the other."]
        return out
    uris = {str(s.get("source_asset_id")): str(s.get("uri") or "") for s in sources or [] if isinstance(s, dict)}
    count, roles, knew = assign_roles([str(c.get("text") or "") for c in clips], request, call_model)
    fell_back = not knew
    by_role = {r: [c for c, role in zip(clips, roles) if role == r] for r in range(count)}
    local: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="duplicate-") as directory:
        def file_of(source_id: str) -> str:
            if source_id not in local:
                if not uris.get(source_id):
                    raise ValueError("her video is not available")
                local[source_id] = io.download(uris[source_id], str(Path(directory) / f"src-{len(local)}.mp4"))
            return local[source_id]

        try:
            room_source, at = room_moment(clips)
            room_uri = io.upload_picture(still(file_of(room_source), at, str(Path(directory) / "room.jpg")), "room.jpg")
            places = placements(count)
            people = []
            for r in range(count):
                source_id, start, end = listening_window(by_role[r])
                made = loop(file_of(source_id), start, end, str(Path(directory) / f"copy{r + 1}.mp4"))
                people.append({"person": places[r], "start_person": places[r],
                               "idle": {"uri": io.upload_overlay_video(made, f"copy{r + 1}.mp4")}})
        except Exception as exc:
            _LOG.warning("duplicate_failed %s", exc.__class__.__name__)
            out["cannot"] = ["I couldn't make your copies from this video. Record it again with the phone still and "
                             "2 seconds of the empty room first."]
            return out
    new = dict(draft)
    new["selected"] = [{**c, "copy": role} for c, role in zip(clips, roles)]
    new["background"] = {"kind": "photo", "uri": room_uri, "media_id": "room"}
    new["copies"] = {"people": people}
    out["draft"] = new
    out["done"] = [f"Made {count} copies of you in the same room",
                   "Each line is said by its own copy (move them with your fingers in Edit)"]
    if fell_back:
        out["not_done"].append({"action": "duplicate", "reason": "I couldn't tell the roles apart, so the copies take "
                                                                  "turns line by line"})
    return out
