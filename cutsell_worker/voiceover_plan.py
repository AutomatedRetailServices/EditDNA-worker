"""Voiceover, part 2 (PO 27-28 Dec 2026): which piece of video goes under each phrase of a recorded voice.

There is no talking face: the voice is the master and her clips cover all of it. Pure and deterministic: a model only
SUGGESTS (what each clip is, which second shows what she says); every rule is enforced here.

Her rules (approved in the chat):
- The clips keep the order she put them in; inside a clip time only moves forward.
- AMBIENT clip (walking, driving, cooking while she tells something else): plays on without cuts. In doubt = ambient.
- ACTION clip (opens the jar, puts it on): the phrase meets its moment; an action is never cut in half.
- The first 3 seconds may show the result (a later clip) as the hook; then her order. Never when the first clip is
  ambient: that one starts at its beginning.
- Pictures change only where a phrase starts. Never frozen, never looped: missing video is reported in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

HOOK_SEC, HOOK_MIN_SEC = 3.0, 1.0
MIN_PIECE_SEC = 1.2        # a shorter piece looks like a mistake
JUMP_MIN_SEC = 0.6         # a smaller jump inside a clip is not worth a cut
EPS = 1e-6
AMBIENT, ACTION = "ambient", "action"


@dataclass(frozen=True)
class Phrase:
    start: float           # seconds of the voice
    end: float
    text: str = ""


@dataclass(frozen=True)
class Moment:
    """This clip shows what phrase `phrase` says, from second `start` to `end` of the clip's usable part."""
    phrase: int
    start: float
    end: float


@dataclass(frozen=True)
class Clip:
    clip_id: str
    length: float                      # seconds that can be used
    kind: str = AMBIENT
    moments: tuple = ()


@dataclass(frozen=True)
class Piece:
    clip: int                          # index in her order
    start: float                       # seconds inside the clip
    end: float
    hook: bool = False

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class Plan:
    pieces: list = field(default_factory=list)
    missing_sec: float = 0.0           # voice without video
    unused: list = field(default_factory=list)      # clip indexes that did not fit
    matched: int = 0                   # phrases shown with their moment


def clean_clips(raw: Sequence[Mapping], lengths: Sequence[tuple], phrase_count: int) -> list[Clip]:
    """The model's answer, checked. `lengths` = [(clip_id, seconds)] in her order; `raw` = one dict per clip
    {"kind", "moments": [{"phrase": 0-based, "start", "end"}]}. Anything odd is dropped; no moments = ambient."""
    clips = []
    for i, (clip_id, length) in enumerate(lengths):
        item = raw[i] if i < len(raw) and isinstance(raw[i], Mapping) else {}
        moments = {}
        for m in item.get("moments") or () if isinstance(item.get("moments"), (list, tuple)) else ():
            try:
                phrase, start, end = int(m["phrase"]), float(m["start"]), float(m["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= phrase < phrase_count and 0 <= start < length - EPS and phrase not in moments:
                moments[phrase] = Moment(phrase, start, min(length, max(start, end)))
        kind = ACTION if item.get("kind") == ACTION and moments else AMBIENT
        clips.append(Clip(str(clip_id), max(0.0, float(length)), kind,
                          tuple(moments[k] for k in sorted(moments)) if kind == ACTION else ()))
    return clips


def _starts(phrases: Sequence[Phrase], total: float) -> list[float]:
    """Where a picture may change: 0, every phrase start, and the end. Phrase k is heard in [k, k+1)."""
    return [0.0] + [min(total, max(0.0, p.start)) for p in phrases[1:]] + [total]


def _hook(phrases, clips, marks, hook: Optional[Mapping]) -> tuple[Optional[Piece], int]:
    """(the hook's piece, how many phrases it covers)."""
    if not hook or not clips or clips[0].kind == AMBIENT:
        return None, 0
    try:
        index, at = int(hook["clip"]), float(hook["start"])
    except (KeyError, TypeError, ValueError):
        return None, 0
    if not 0 < index < len(clips):
        return None, 0
    count = max((k for k in range(1, len(phrases)) if HOOK_MIN_SEC <= marks[k] <= HOOK_SEC + EPS), default=0)
    if not count or not 0 <= at or at + marks[count] > clips[index].length + EPS:
        return None, 0
    return Piece(index, at, at + marks[count], hook=True), count


def _assign(phrases, clips, marks, first: int) -> Optional[list[int]]:
    """Cut points between clips: clip c gets phrases [cuts[c], cuts[c+1]). Best = most phrases with their own clip,
    then every clip seen, then each clip's share of the time. None when the clips are too short for it."""
    n, end = len(clips), len(phrases)
    total_time = marks[end] - marks[first]
    footage = sum(c.length for c in clips) or 1.0

    def score(c: int, i: int, j: int) -> Optional[float]:
        clip, span = clips[c], marks[j] - marks[i]
        if span > clip.length + EPS:
            return None
        if i == j:
            return -2.0                                   # she chose this clip: leaving it out is a loss
        own = sum(1 for m in clip.moments if i <= m.phrase < j)
        short = 1.0 if span < MIN_PIECE_SEC else 0.0
        return 3.0 * own - short - abs(span / total_time - clip.length / footage)

    best = {first: (0.0, [first])}
    for c in range(n):
        nxt: dict = {}
        for i, (value, cuts) in best.items():
            for j in range(i, end + 1):
                s = score(c, i, j)
                if s is not None and (j not in nxt or value + s > nxt[j][0] + 1e-9):
                    nxt[j] = (value + s, cuts + [j])
        best = nxt
    return best[end][1] if end in best else None


def _inside(clip: Clip, index: int, marks, i: int, j: int) -> tuple[list[Piece], int]:
    """The pieces of one clip under phrases [i, j) and how many phrases meet their moment."""
    begin, stop = marks[i], marks[j]
    moments = [m for m in clip.moments if i <= m.phrase < j]
    if not moments:
        return [Piece(index, 0.0, stop - begin)], 0
    pieces, matched = [], 0
    # Open so that the first moment arrives on its phrase (or from the start when there is not enough before it).
    head = max(0.0, moments[0].start - (marks[moments[0].phrase] - begin))
    head = min(head, clip.length - (stop - begin))
    at, busy = begin, None                               # voice time of the current piece; the action being shown
    for m in moments:
        now = marks[m.phrase]
        playing = head + (now - at)
        latest = clip.length - (stop - now)              # later than this the clip would run out
        target = min(m.start, latest)
        if m.start <= playing + JUMP_MIN_SEC:
            if m.end > playing + EPS:                    # it is on screen, or about to be
                matched, busy = matched + 1, m
            continue
        cuts_action = busy is not None and busy.start - EPS < playing < busy.end - 0.2
        if (cuts_action or now - at < MIN_PIECE_SEC or stop - now < MIN_PIECE_SEC
                or target <= playing + JUMP_MIN_SEC or target < m.start - 1.0):
            continue
        pieces.append(Piece(index, head, playing))
        head, at, busy, matched = target, now, m, matched + 1
    pieces.append(Piece(index, head, head + (stop - at)))
    return pieces, matched


def plan(phrases: Sequence[Phrase], clips: Sequence[Clip], voice_sec: float, hook: Optional[Mapping] = None) -> Plan:
    """The new cut: pieces of her clips, one after another, as long as the voice."""
    total = max(float(voice_sec), phrases[-1].end if phrases else 0.0)
    if not clips or total <= 0:
        return Plan(missing_sec=max(0.0, total), unused=list(range(len(clips))))
    marks = _starts(phrases, total) if phrases else [0.0, total]
    said = list(phrases) or [Phrase(0.0, total)]
    opening, first = _hook(said, clips, marks, hook)
    cuts = _assign(said, clips, marks, first)
    if cuts is None and opening is not None:             # the hook left too little: without it
        opening, first = None, 0
        cuts = _assign(said, clips, marks, 0)
    if cuts is None:
        return _one_after_another(clips, total)
    out = Plan(pieces=[opening] if opening else [], matched=1 if opening else 0)
    for c, clip in enumerate(clips):
        if cuts[c] == cuts[c + 1]:
            out.unused.append(c)
            continue
        pieces, matched = _inside(clip, c, marks, cuts[c], cuts[c + 1])
        out.pieces += pieces
        out.matched += matched
    return out


def _one_after_another(clips: Sequence[Clip], total: float) -> Plan:
    """Phrases and clips do not fit each other (little video): every clip whole, in her order, until the voice ends."""
    out, left = Plan(), total
    for c, clip in enumerate(clips):
        length = min(left, clip.length)
        if length <= EPS:
            out.unused.append(c)
            continue
        out.pieces.append(Piece(c, 0.0, length))
        left -= length
    out.missing_sec = round(max(0.0, left), 3)
    return out
