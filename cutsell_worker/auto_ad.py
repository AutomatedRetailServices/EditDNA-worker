"""Auto-anuncio (PO 6 Dec 2026, Figma 3188:219 / 3202:239): the engine reads what she says and puts ONE animated card
per phrase -- a number that counts up, a crossed-out list, a giant word, social proof, the affiliate call to action,
problem -> solution, 3 benefits, step by step, her own sentence as a quote, a hook question -- plus the layer that
keeps people watching (progress bar, punch zooms on strong words, karaoke captions) and the framing per phrase
(card on top / her below, her in the centre, close on her face, the card alone).

Claude only WRITES the storyboard (which card on which word, the short texts). Everything else is deterministic
here and refused when it breaks a rule:
  * at most one card every MIN_GAP seconds, MAX_CARDS per video, a giant word at most 3 times;
  * every number on a card must be one she SAID (her words) or typed herself for this product (Selly's questions):
    nothing is invented;
  * a quote is her exact words; the hook question only in the first seconds; the call to action is the last 3 s.
The cards become ordinary Match actions (add_graphic, add_sound, camera, add_broll, caption_settings), so the
iPhone preview, the phone export and the server export already know how to show them.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, Callable, Mapping, Optional

from . import advanced_edit as ae

MIN_GAP = 3.0            # seconds between two cards
MAX_CARDS = 10
MAX_BIG_WORDS = 3
HOOK_WITHIN = 2.0        # the hook question starts in the first 2 s
CTA_SECONDS = 3.0
MAX_PUNCHES = 6
PUNCH_GAP = 4.0
SPLIT_Y = 0.22           # "card on top, her below": her picture moves down this much
CLOSE_SCALE = 1.35

#: Our library's sounds for each moment (Figma: tic-tic, cha-ching, whoosh, pop, deep hit). The library has no
#: whoosh / cha-ching / deep hit yet: the nearest sound is used (said to the PO).
SOUND = {"tick": "tap", "cha_ching": "good", "whoosh": "glass", "pop": "tap", "hit": "glass"}

#: card -> (graphic template, default framing, where the card sits (y) per framing)
CARDS: dict[str, dict] = {
    "count_up": {"template": "counter", "framing": "split"},
    "before_after": {"template": "before_after", "framing": "center"},
    "strike_list": {"template": "strike_list", "framing": "center"},
    "big_word": {"template": "big_word", "framing": "card_only"},
    "social_proof": {"template": "social_proof", "framing": "split"},
    "affiliate_cta": {"template": "affiliate_cta", "framing": "center"},
    "problem_solution": {"template": "problem_solution", "framing": "split"},
    "benefits": {"template": "benefits", "framing": "split"},
    "steps": {"template": "steps", "framing": "split"},
    "quote": {"template": "quote", "framing": "center"},
    "hook_question": {"template": "hook_question", "framing": "center"},
}
FRAMINGS = ("split", "center", "close", "card_only")
CARD_Y = {"split": 0.24, "center": 0.5, "close": 0.8, "card_only": 0.5}
LIST_CARDS = ("strike_list", "benefits", "steps")

SYSTEM = """You are Selly, the ad editor inside CutSell. An affiliate creator recorded a short TikTok Shop video about
a product. Write the storyboard of animated cards for her video. Answer ONLY with JSON:
{"cards": [{"card": CARD, "word": i, "until_word": j?, "framing": FRAMING?, "fields": {...}, "item_words": [i,..]?}],
 "punch_words": [i, ...], "cannot": ["..."]}
- "words" are her words in order as [i, word, second]. "word" = the index of the word where the card comes in.
- One card per phrase that has something to show, about one every 3-6 seconds. Not every phrase needs a card.
- Cards and their fields (short texts, in HER language, from what SHE says):
  count_up {to: number she says, prefix?: "$", suffix?: "%"|"+", label?} -- a price, a %, how many sold
  before_after {before_media_id, after_media_id, before?, after?} -- ONLY with two of her_media photos/videos
  strike_list {items: [2-4 short things she says are not needed], answer: what works} + item_words
  big_word {text: her emotional phrase, max 5 words} -- at most 3 per video
  social_proof {to: how many sold / reviews she says, suffix?, label?}
  problem_solution {before: her problem, after: how it is now, before_label?, after_label?}
  benefits {items: [up to 3 benefits she says], title?} + item_words
  steps {items: [up to 3 steps she explains]} + item_words
  quote {text: her most sincere sentence, EXACTLY her words}
  hook_question {text: her opening question} -- only if she opens with a question
  (the affiliate call to action at the end is added by CutSell, do not add it)
- framing: split (card top, her below), center (her in the centre, card as a banner), close (near her face, small
  chips), card_only (only for big_word).
- "item_words": the word index where each item of a list comes in.
- "punch_words": up to 6 strong words for a quick zoom on her face.
- NEVER invent numbers, prices, reviews or claims: only what is in her words or in "product" (what she typed).
- TikTok rule: a price ONLY if she SAYS it (never a price she only typed), never "was / now" or a discount she
  does not say.
"""


# ---------------------------------------------------------------- her words on the edit's timeline

def timeline_words(draft: Mapping[str, Any]) -> list[tuple[str, float, float]]:
    """(word, start, end) of every word she says in the edit, in timeline seconds."""
    out = []
    for clip, t0, _t1 in ae.timeline(draft):
        speed = ae._speed(clip)
        c0, c1 = float(clip["start"]), float(clip["end"])
        for w in clip.get("words") or []:
            try:
                s = float(w.get("s", w.get("start")))
                e = float(w.get("e", w.get("end", s)))
            except (TypeError, ValueError, AttributeError):
                continue
            text = str(w.get("w", w.get("text", ""))).strip()
            if text and c0 - 1e-6 <= s < c1:
                out.append((text, round(t0 + (s - c0) / speed, 3), round(t0 + (min(e, c1) - c0) / speed, 3)))
    return out


def _norm(text: str) -> str:
    import unicodedata
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", plain)


def numbers_in(text: str) -> set:
    """Numbers written in a text ("$29.99" -> 29.99, "10.000" / "10,000" -> 10000, "24h" -> 24)."""
    found = set()
    for raw in re.findall(r"\d[\d.,]*", str(text)):
        raw = raw.rstrip(".,")
        if re.fullmatch(r"\d{1,3}([.,]\d{3})+", raw):
            found.add(float(re.sub(r"[.,]", "", raw)))
        else:
            try:
                found.add(float(raw.replace(",", ".")))
            except ValueError:
                continue
    return found


def _all_text(fields: Mapping[str, Any]) -> str:
    parts = []
    for key, value in fields.items():
        if key in ("times",):
            continue
        parts += [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]
    return " ".join(parts)


# ---------------------------------------------------------------- the storyboard check

class Board:
    def __init__(self, words, duration: float, product: Optional[Mapping[str, Any]], media):
        self.words = words
        self.duration = duration
        self.product = {k: str(v)[:120] for k, v in (product or {}).items() if v not in (None, "")}
        self.media = {m["media_id"]: m for m in media or []}
        said = " ".join(w for w, _, _ in words)
        self.allowed = numbers_in(said) | numbers_in(" ".join(self.product.values()))
        self.said = _norm(said)

    def at(self, index) -> Optional[float]:
        try:
            i = int(index)
        except (TypeError, ValueError):
            return None
        return self.words[i][1] if 0 <= i < len(self.words) else None

    def numbers_ok(self, fields) -> bool:
        return numbers_in(_all_text(fields)) <= self.allowed


def check_storyboard(raw_cards, board: Board) -> tuple[list[dict], list[str]]:
    """The cards that follow the rules (start, seconds, framing, fields), and why the others were left out."""
    dropped: list[str] = []
    cards = []
    for raw in raw_cards if isinstance(raw_cards, list) else []:
        if not isinstance(raw, Mapping):
            continue
        kind = str(raw.get("card") or "")
        if kind not in CARDS or kind == "affiliate_cta":
            continue
        start = board.at(raw.get("word"))
        if start is None:
            dropped.append(f"{kind}: no word to start on")
            continue
        fields = dict(raw.get("fields") or {}) if isinstance(raw.get("fields"), Mapping) else {}
        if kind in ("count_up", "social_proof") and fields.get("to") is not None:
            try:
                to = float(str(fields["to"]).replace(",", ""))
            except ValueError:
                to = None
            if to is None or to not in board.allowed:
                dropped.append(f"{kind}: {fields.get('to')} is not a number she said")
                continue
        if not board.numbers_ok(fields):
            dropped.append(f"{kind}: a number on it is not one she said")
            continue
        if kind == "quote" and _norm(fields.get("text", "")).split() and \
                " ".join(_norm(fields.get("text", "")).split()) not in " ".join(board.said.split()):
            dropped.append("quote: not her exact words")
            continue
        if kind == "hook_question" and start > HOOK_WITHIN:
            dropped.append("hook question: only in the first seconds")
            continue
        if kind == "before_after" and not (fields.get("before_media_id") in board.media
                                           and fields.get("after_media_id") in board.media):
            dropped.append("before/after: needs two of her own photos or videos")
            continue
        end = board.at(raw.get("until_word"))
        seconds = (end - start) if end and end > start else 3.0
        seconds = max(1.5, min(5.0, seconds))
        if kind == "big_word":
            seconds = min(seconds, 2.0)
        framing = str(raw.get("framing") or CARDS[kind]["framing"])
        if framing not in FRAMINGS or (framing == "card_only") != (kind == "big_word"):
            framing = CARDS[kind]["framing"]
        if kind in LIST_CARDS:
            times = sorted(t - start for t in (board.at(i) for i in raw.get("item_words") or []) if t is not None
                           and t >= start)
            if times:
                seconds = max(seconds, min(5.0, times[-1] + 1.5))
                fields["times"] = [round(t, 2) for t in times]
        cards.append({"card": kind, "start": round(start, 3), "seconds": round(seconds, 2), "framing": framing,
                      "fields": fields})
    cards.sort(key=lambda c: c["start"])
    kept, last, big = [], -1e9, 0
    cta_at = max(0.0, board.duration - CTA_SECONDS)
    for card in cards:
        if card["start"] - last < MIN_GAP:
            dropped.append(f"{card['card']}: too close to the card before")
            continue
        if card["start"] + 0.5 > cta_at:
            dropped.append(f"{card['card']}: the end is for the call to action")
            continue
        if card["card"] == "big_word":
            if big >= MAX_BIG_WORDS:
                dropped.append("big word: at most 3 per video")
                continue
            big += 1
        card["seconds"] = round(min(card["seconds"], cta_at - card["start"]), 2)
        kept.append(card)
        last = card["start"]
    return kept[:MAX_CARDS - 1], dropped


def cta_card(board: Board) -> dict:
    """The last 3 s: the price ONLY if she says it (TikTok rule, PO 12 Dec: a typed price is never shown -- it may
    not match checkout) + "tap the orange basket" + the arrow."""
    fields: dict = {}
    said_price = next((w for w, _, _ in board.words if "$" in w and numbers_in(w)), "")
    if said_price:
        fields["price"] = re.sub(r"[^\d$.,]", "", said_price)
    spanish = bool(re.search(r"\b(el|la|que|es|y|esta|muy|para)\b", board.said))
    fields["text"] = "Toca la canasta naranja" if spanish else "Tap the orange basket"
    return {"card": "affiliate_cta", "start": round(max(0.0, board.duration - CTA_SECONDS), 3),
            "seconds": round(min(CTA_SECONDS, board.duration), 2), "framing": "center", "fields": fields}


# ---------------------------------------------------------------- cards -> Match actions

def _camera_hold(start: float, end: float, **knobs) -> dict:
    """Cut in hard at `start`, hold, ease back at the end (Figma: dry cut in, soft back)."""
    on = {k: v for k, v in knobs.items()}
    off = {k: (1.0 if k == "scale" else 0.0) for k in knobs}
    return {"type": "camera", "start": start, "end": end,
            "keys": [{"at": 0.0, **off, "curve": "hold"}, {"at": 0.02, **on, "curve": "hold"},
                     {"at": 0.85, **on, "curve": "ease_in_out"}, {"at": 1.0, **off}]}


def card_actions(card: Mapping[str, Any]) -> list[dict]:
    kind, start, seconds = card["card"], float(card["start"]), float(card["seconds"])
    fields = dict(card["fields"])
    framing = card["framing"]
    end = start + seconds
    actions: list[dict] = []
    if kind == "before_after":
        half = seconds / 2
        actions += [{"type": "add_broll", "media_id": fields.pop("before_media_id"), "start": start, "end": end,
                     "layout": "left"},
                    {"type": "add_broll", "media_id": fields.pop("after_media_id"), "start": start + half * 0.4,
                     "end": end, "layout": "right"},
                    {"type": "add_sound", "sfx_id": SOUND["whoosh"], "at": start},
                    {"type": "add_sound", "sfx_id": SOUND["whoosh"], "at": start + half * 0.4}]
    template = CARDS[kind]["template"]
    if kind == "count_up":
        fields = {k: v for k, v in fields.items() if k in ("to", "prefix", "suffix", "label")}
    actions.append({"type": "add_graphic", "template": template, "fields": fields, "start": start, "seconds": seconds,
                    "y": 0.3 if kind == "hook_question" else CARD_Y[framing]})
    if framing == "split":
        actions.append(_camera_hold(start, end, y=SPLIT_Y))
    elif framing == "close":
        actions.append(_camera_hold(start, end, scale=CLOSE_SCALE))
    if kind == "quote":
        actions.append(_camera_hold(start, end, brightness=-0.45))      # her sentence over her video, darker
    # sounds on the words
    if kind in ("count_up", "social_proof"):
        steps = 4
        actions += [{"type": "add_sound", "sfx_id": SOUND["tick"], "at": round(start + 0.2 + i * 0.25, 2), "volume": 0.6}
                    for i in range(steps)]
        actions.append({"type": "add_sound", "sfx_id": SOUND["cha_ching"], "at": round(start + 0.3 + steps * 0.25, 2)})
    elif kind in LIST_CARDS:
        for t in (fields.get("times") or [0.0])[:4]:
            actions.append({"type": "add_sound", "sfx_id": SOUND["pop"], "at": round(start + float(t), 2), "volume": 0.7})
    elif kind == "big_word":
        actions.append({"type": "add_sound", "sfx_id": SOUND["hit"], "at": start})
    elif kind in ("hook_question", "problem_solution", "affiliate_cta"):
        actions.append({"type": "add_sound", "sfx_id": SOUND["pop"], "at": start})
    return actions


def punch_actions(indices, board: Board, cards: list[dict]) -> list[dict]:
    busy = [(c["start"], c["start"] + c["seconds"]) for c in cards if c["framing"] in ("split", "close", "card_only")
            or c["card"] == "quote"]
    out, last = [], -1e9
    for index in indices if isinstance(indices, list) else []:
        at = board.at(index)
        if at is None or at - last < PUNCH_GAP or any(a - 0.3 <= at <= b + 0.3 for a, b in busy):
            continue
        end = min(board.duration, at + 0.7)
        if end - at < 0.3:
            continue
        out.append(_camera_hold(round(at, 3), round(end, 3), scale=1.25))
        last = at
        if len(out) >= MAX_PUNCHES:
            break
    return out


def parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def make_ad(draft: Mapping[str, Any], call_model: Callable[[str, str], str], *, product=None, kit=None,
            validate: Optional[Callable[[dict], Any]] = None) -> dict:
    """The whole Auto-anuncio on one copy of the draft: Claude's storyboard, checked, turned into actions and
    applied. Returns the Match answer shape (draft, done, not_done, cannot, question)."""
    words = timeline_words(draft)
    total = ae.duration(draft)
    media = list((kit or {}).get("media") or [])
    board = Board(words, total, product, media)
    if not words or total < 4.0:
        return {"draft": deepcopy(dict(draft)), "done": [], "not_done": [], "question": None,
                "cannot": ["I need a video where you talk (4 seconds or more) to make the ad."]}
    payload = {"words": [[i, w, round(t, 2)] for i, (w, t, _e) in enumerate(words)][:900], "duration": round(total, 2),
               "product": board.product,
               "her_media": [{k: m.get(k) for k in ("media_id", "kind", "name", "seconds")} for m in media][:20]}
    plan = parse(call_model(SYSTEM, json.dumps(payload, ensure_ascii=False)))
    cards, dropped = check_storyboard(plan.get("cards"), board)
    cards.append(cta_card(board))
    actions: list[dict] = [{"type": "caption_settings", "animation": "karaoke"},
                           {"type": "progress_bar", "enabled": True}]
    for card in cards:
        actions += card_actions(card)
    actions += punch_actions(plan.get("punch_words"), board, cards)
    out = deepcopy(dict(draft))
    done, not_done = [], []
    for action in actions:
        try:
            out, line = ae._apply_one(out, action, kit)
            done.append(line)
        except (ae.ActionError, ValueError, KeyError, TypeError) as exc:
            not_done.append({"action": str(action.get("type")), "reason": str(exc)[:200]})
    if validate is not None and done:
        try:
            validate(out)
        except Exception as exc:
            return {"draft": deepcopy(dict(draft)), "done": [], "question": None, "cannot": [],
                    "not_done": [{"action": "ad", "reason": f"the ad would not be valid: {str(exc)[:160]}"}]}
    summary = [f"Ad: {len(cards)} cards ({', '.join(c['card'].replace('_', ' ') for c in cards)})",
               "Karaoke captions and a progress bar"]
    punches = sum(1 for a in actions if a["type"] == "camera" and a["keys"][1].get("scale") == 1.25)
    if punches:
        summary.append(f"{punches} quick zooms on strong words")
    lines = [d for d in done if not d.startswith(("Added a ", "Camera move", "Sound", "Added the sound", "Captions"))]
    return {"draft": out, "done": summary + lines, "not_done": not_done, "question": None,
            "cannot": [str(c)[:200] for c in plan.get("cannot") or [] if str(c).strip()][:3],
            "dropped": dropped, "cards": cards}
