"""Match motion graphics (PO 5 Dec 2026, Cut.ai's "motion graphic effects"): animated text and shapes -- a price,
an offer, a checklist, a counter, an end card... -- drawn frame by frame by a headless browser with a transparent
background, saved in the SAME format as a Clon layer (picture in the left half, its matte in the right half) and
placed in her edit as its own line (a full-frame video overlay with `matte = "side_by_side"`), so the export and
the iPhone already know how to draw it.

Two sources, one result:
  * TEMPLATES   20 designed animations (8 for the Auto-anuncio, 6 Dec); Claude (or the editor) fills their fields
  * generated   Claude writes a NEW animation as a limited SVG (shapes, text, SMIL / CSS animation); it is
                sanitised against a whitelist before it is drawn (no script, no links, no files, no network)

Every graphic is checked after drawing (`review`): visible, inside the safe margins, not covering most of the
frame, the right length. A graphic that fails is retried once smaller, then left out and said.
The overlay keeps `motion_graphic = {template, fields, ...}` so changing its text re-draws only it.
"""
from __future__ import annotations

import html
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

WIDTH, HEIGHT, FPS = 720, 1280, 30
MAX_SECONDS = 10.0
MAX_SVG_BYTES = 24_000
FONTS_DIR = Path(__file__).resolve().parent / "fonts"
BRAND = "#1B46FA"          # 6 Dec (PO): the app is blue now (was #7A5CFF)

#: Template -> (fields with their limits, default seconds). Text limits keep every design readable.
TEMPLATES: dict[str, dict] = {
    "price": {"fields": {"price": 12, "label": 28, "old_price": 12, "note": 26}, "required": ("price",), "seconds": 3.0},
    "offer": {"fields": {"text": 16, "sub": 28, "note": 26}, "required": ("text",), "seconds": 3.0},
    "checklist": {"fields": {"title": 28, "items": 5}, "required": ("items",), "seconds": 4.0},
    "counter": {"fields": {"to": 0, "from": 0, "prefix": 4, "suffix": 6, "label": 24, "note": 26}, "required": ("to",),
                "seconds": 2.5},
    "link_in_bio": {"fields": {"text": 22}, "required": (), "seconds": 3.0},
    "end_card": {"fields": {"title": 26, "handle": 24}, "required": ("title",), "seconds": 3.5},
    "lower_third": {"fields": {"name": 24, "role": 30}, "required": ("name",), "seconds": 3.5},
    "arrow": {"fields": {"label": 20, "tx": 0, "ty": 0}, "required": (), "seconds": 2.5},
    "sticker": {"fields": {"text": 14}, "required": ("text",), "seconds": 2.5},
    "countdown": {"fields": {"from": 0, "text": 10}, "required": (), "seconds": 3.5},
    "quote": {"fields": {"text": 90, "author": 24}, "required": ("text",), "seconds": 4.0},
    "before_after": {"fields": {"before": 14, "after": 14}, "required": (), "seconds": 3.0},
    # Auto-anuncio (PO 6 Dec, Figma 3188:219 / 3202:239). `times` = when each row comes in (s from the start),
    # so every row lands on the word she says.
    "strike_list": {"fields": {"items": 4, "answer": 26, "times": 4}, "required": ("items",), "seconds": 4.0},
    "big_word": {"fields": {"text": 26}, "required": ("text",), "seconds": 1.8},
    "social_proof": {"fields": {"to": 0, "suffix": 6, "label": 24}, "required": ("to",), "seconds": 3.0},
    "affiliate_cta": {"fields": {"price": 12, "text": 30, "note": 26}, "required": (), "seconds": 3.0},
    "problem_solution": {"fields": {"before": 30, "after": 30, "before_label": 10, "after_label": 10},
                         "required": ("before", "after"), "seconds": 3.5},
    "benefits": {"fields": {"title": 24, "items": 3, "times": 3}, "required": ("items",), "seconds": 4.0},
    "steps": {"fields": {"items": 3, "times": 3}, "required": ("items",), "seconds": 4.0},
    "hook_question": {"fields": {"text": 60}, "required": ("text",), "seconds": 2.0},
    # Screens (PO 12 Dec, Figma 3246:121 "Selly · pantallas nuevas v2"): phone-style cards, filled ONLY with what
    # she says. No price on any of them (TikTok); `product` needs one of HER photos.
    "search": {"fields": {"query": 34, "result": 26}, "required": ("query", "result"), "seconds": 3.5},
    "notification": {"fields": {"title": 24, "text": 38, "time": 8}, "required": ("title",), "seconds": 3.0},
    "message": {"fields": {"question": 34, "answer": 26, "seen": 8}, "required": ("question",), "seconds": 3.5},
    "product": {"fields": {"name": 22, "button": 14}, "required": ("name", "button"), "seconds": 3.0},
    "cart_list": {"fields": {"title": 20, "items": 4, "times": 4}, "required": ("items",), "seconds": 4.0},
    "review": {"fields": {"text": 90, "author": 22, "stars": 0}, "required": ("text",), "seconds": 4.0},
}
SCREENS = ("search", "notification", "message", "product", "cart_list", "review")
#: Where each Figma screen sits (its centre in the 693 pt phone of Figma 3246:121): the top part, above her face.
SCREEN_Y = {"search": 0.18, "notification": 0.225, "message": 0.22, "product": 0.28, "cart_list": 0.28, "review": 0.26,
            "price": 0.24}
#: These graphics move her video down while they show (Figma 3246:121: her picture starts at 393 of 693 pt) and
#: sit on top: the screens and the price (card 7).
MOVES_VIDEO = SCREENS + ("price",)
VIDEO_DOWN = round(393 / 693, 3)
#: Templates that fill the frame on purpose (not "covering too much").
FULL_FRAME = ("before_after", "big_word")
TEMPLATE_NAMES = tuple(TEMPLATES) + ("generated",)


class GraphicError(ValueError):
    """A graphic that cannot be made as asked (reported, never guessed)."""


@dataclass(frozen=True)
class GraphicSpec:
    template: str
    fields: tuple            # sorted (name, value) pairs
    seconds: float
    y: float = 0.5           # vertical centre, fraction of the frame
    scale: float = 1.0
    color: str = BRAND
    font: str = "montserrat"
    svg: str = ""            # generated only (sanitised)
    font_file: str = ""      # Mi kit font: file:// URL of her own font (drawn with it instead of `font`)
    photo_file: str = ""     # product: file:// URL of HER product photo (downloaded by the worker)

    def as_dict(self) -> dict:
        data = {"template": self.template, "fields": dict(self.fields), "seconds": self.seconds, "y": self.y,
                "scale": self.scale, "color": self.color, "font": self.font}
        if self.svg:
            data["svg"] = self.svg
        return data


def _clean_text(value, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        return ""
    return text[:limit]


def _num(value, low, high, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if not math.isfinite(number) else max(low, min(high, number))


def spec_from_dict(raw: Mapping[str, Any]) -> GraphicSpec:
    from .caption_render import CAPTION_FONTS
    template = str(raw.get("template") or "")
    if template not in TEMPLATE_NAMES:
        raise GraphicError(f"graphic '{template or '?'}' does not exist")
    color = str(raw.get("color") or BRAND)
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        color = BRAND
    font = str(raw.get("font") or "montserrat")
    if font not in CAPTION_FONTS:
        font = "montserrat"
    y = round(_num(raw.get("y"), 0.08, 0.92, SCREEN_Y.get(template, 0.5)), 3)
    scale = round(_num(raw.get("scale"), 0.5, 1.8, 1.0), 2)
    if template == "generated":
        svg = sanitize_svg(str(raw.get("svg") or ""))
        seconds = round(_num(raw.get("seconds"), 0.5, MAX_SECONDS, 3.0), 2)
        return GraphicSpec("generated", (), seconds, y, scale, color, font, svg)
    meta = TEMPLATES[template]
    fields_in = raw.get("fields") if isinstance(raw.get("fields"), Mapping) else {}
    fields: dict = {}
    for name, limit in meta["fields"].items():
        value = fields_in.get(name)
        if value is None:
            continue
        if name == "times":
            raw_times = value if isinstance(value, (list, tuple)) else [value]
            times = [round(_num(v, 0.0, MAX_SECONDS, 0.0), 2) for v in raw_times][:limit]
            if times:
                fields["times"] = tuple(times)
        elif name == "items":
            items = [_clean_text(v, 34) for v in (value if isinstance(value, (list, tuple)) else [value])]
            items = [i for i in items if i][:limit]
            if items:
                fields["items"] = tuple(items)
        elif name == "stars":
            number = _num(value, 1, 5, None)
            if number is not None:
                fields["stars"] = int(round(number))
        elif name in ("to", "from"):
            number = _num(value, -1e9, 1e9, None)
            if number is not None:
                fields[name] = int(number) if float(number).is_integer() else round(number, 2)
        elif name in ("tx", "ty"):
            fields[name] = round(_num(value, 0.05, 0.95, 0.5), 3)
        else:
            text = _clean_text(value, limit)
            if text:
                fields[name] = text
    missing = [f for f in meta["required"] if f not in fields]
    if missing:
        raise GraphicError(f"the {template} graphic needs {', '.join(missing)}")
    if template == "countdown":
        fields["from"] = int(_num(fields.get("from", 3), 1, 9, 3))
    seconds = round(_num(raw.get("seconds"), 0.8, MAX_SECONDS, meta["seconds"]), 2)
    return GraphicSpec(template, tuple(sorted(fields.items())), seconds, y, scale, color, font)


# ---------------------------------------------------------------- TikTok price rule (PO 12 Dec 2026)
# TikTok Shop penalises prices that do not match checkout, fake discounts and "was / now" prices. So no graphic
# shows a price by default: a price (price, old_price, a money counter, an offer with a number) is shown ONLY when
# she says that number in the video, and then always with a small "price may vary" line (`note`).

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_MONEY = re.compile(r"[$€£]|\b(usd|mxn|cop|eur|d[oó]lar\w*|peso\w*|bucks?)\b", re.I)
_SPANISH = re.compile(r"\b(el|la|los|las|que|es|y|de|esta|este|muy|para|lo|me|con|cuesta|precio|solo|mi)\b|[áéíóúñ¿¡]", re.I)
_ENGLISH = re.compile(r"\b(the|is|and|it|this|for|my|you|to|costs?|price|only|with|so)\b", re.I)
NOTE = {"es": "el precio puede variar", "en": "price may vary"}


def _as_number(token: str) -> Optional[float]:
    token = token.strip(".,")
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", token):
        token = token.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", token):          # 1.299,99 (Spanish thousands)
        token = token.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+,\d{1,2}", token):                          # 19,99
        token = token.replace(",", ".")
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def numbers_said(text: str) -> set:
    return {n for n in (_as_number(t) for t in _NUMBER.findall(text or "")) if n is not None}


def is_said(value, said: str) -> bool:
    """Every number in `value` is a number she says (19.99 == "19,99" == "$19.99"). No number -> not a price."""
    wanted = [n for n in (_as_number(t) for t in _NUMBER.findall(str(value or ""))) if n is not None]
    spoken = numbers_said(said)
    return bool(wanted) and all(any(abs(w - s) < 1e-6 for s in spoken) for w in wanted)


def price_note(said: str, language: str = "") -> str:
    """The note in her language: the draft's language hint when there is one, else her words."""
    if language[:2].lower() in NOTE:
        return NOTE[language[:2].lower()]
    return NOTE["es"] if len(_SPANISH.findall(said or "")) > len(_ENGLISH.findall(said or "")) else NOTE["en"]


def apply_price_rule(raw: Mapping[str, Any], said: str, language: str = "") -> tuple[dict, list]:
    """The graphic's fields with every price she did not say taken out (and why), the note added when a price
    stays. A graphic that is only a price she did not say is refused (GraphicError)."""
    out = dict(raw)
    template = str(out.get("template") or "")
    fields = dict(out.get("fields") or {}) if isinstance(out.get("fields"), Mapping) else {}
    fields.pop("note", None)                       # CutSell writes it, never the model
    dropped, shows_price = [], False
    for name in ("price", "old_price"):
        if name in fields and str(fields[name]).strip():
            if is_said(fields[name], said):
                shows_price = True
            else:
                fields.pop(name)
                dropped.append(f"{name.replace('_', ' ')} {raw['fields'][name]}: not said in the video (TikTok)")
    if template == "offer":
        for name in ("text", "sub"):
            value = str(fields.get(name) or "")
            if _NUMBER.search(value) and not is_said(value, said):
                if name == "text":
                    raise GraphicError(f"the offer \"{value}\" is not said in the video (TikTok: no discounts she "
                                       f"does not say)")
                fields.pop(name)
                dropped.append(f"offer line {value}: not said in the video (TikTok)")
            elif _NUMBER.search(value) and _MONEY.search(value):
                shows_price = True
    if template in ("counter", "social_proof") and _MONEY.search(str(fields.get("prefix") or "") + str(fields.get("suffix") or "")):
        if not is_said(fields.get("to"), said):
            raise GraphicError("that amount is not said in the video (TikTok: a price only when she says it)")
        shows_price = template == "counter"
    if template == "price" and "price" not in fields:
        raise GraphicError("the price is not said in the video (TikTok: a price only when she says it)")
    if shows_price and "note" in TEMPLATES.get(template, {}).get("fields", {}):
        fields["note"] = price_note(said, language)
    out["fields"] = fields
    return out, dropped


# ---------------------------------------------------------------- generated SVG: the whitelist

_SVG_NS = "http://www.w3.org/2000/svg"
ALLOWED_TAGS = {
    "svg", "g", "rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text", "tspan", "defs",
    "linearGradient", "radialGradient", "stop", "clipPath", "mask", "filter", "feGaussianBlur", "feOffset",
    "feBlend", "feColorMatrix", "feMerge", "feMergeNode", "feDropShadow", "animate", "animateTransform",
    "animateMotion", "set", "use", "style", "title",
}
_ATTR_OK = re.compile(r"^[a-zA-Z_:][-a-zA-Z0-9_:.]*$")
_BAD_CSS = re.compile(r"@import|url\(\s*(?!['\"]?#)|expression\(|javascript:|behavior:", re.I)


def sanitize_svg(svg: str) -> str:
    """Only shapes, text, gradients, filters and SMIL / CSS animation. Anything else -- scripts, event
    attributes, links outside the file, foreignObject, external fonts or images, DOCTYPE / entities -- refuses
    the whole graphic (it is never 'cleaned' into something else)."""
    if not svg.strip():
        raise GraphicError("the generated graphic is empty")
    if len(svg.encode("utf-8")) > MAX_SVG_BYTES:
        raise GraphicError("the generated graphic is too big")
    if re.search(r"<!DOCTYPE|<!ENTITY|<\?xml-stylesheet", svg, re.I):
        raise GraphicError("the generated graphic uses a forbidden declaration")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        raise GraphicError("the generated graphic is not valid SVG") from None
    if root.tag not in ("svg", f"{{{_SVG_NS}}}svg"):
        raise GraphicError("the generated graphic must be one <svg>")
    for el in root.iter():
        tag = el.tag.split("}", 1)[-1] if isinstance(el.tag, str) else ""
        if tag not in ALLOWED_TAGS:
            raise GraphicError(f"<{tag or '?'}> is not allowed in a graphic")
        for name, value in el.attrib.items():
            local = name.split("}", 1)[-1]
            if not _ATTR_OK.match(local) or local.lower().startswith("on"):
                raise GraphicError(f"attribute {local} is not allowed")
            if local in ("href",) and not str(value).startswith("#"):
                raise GraphicError("links must stay inside the graphic")
            if "javascript:" in str(value).lower() or _BAD_CSS.search(str(value)):
                raise GraphicError("the graphic refers to something outside it")
        if tag == "style" and _BAD_CSS.search(el.text or ""):
            raise GraphicError("the graphic's style refers to something outside it")
    return svg.strip()


# ---------------------------------------------------------------- the page that draws one graphic

_RUNTIME = """
window.__ready = false;
function fit(el, max) { let s = parseFloat(getComputedStyle(el).fontSize); while (el.scrollWidth > max && s > 12)
  { s -= 2; el.style.fontSize = s + 'px'; } }
function anim(el, frames, ms, delay, easing) { return el.animate(frames, {duration: ms, delay: delay || 0,
  fill: 'both', easing: easing || 'cubic-bezier(.2,.9,.25,1.25)'}); }
window.__seek = function (t) {
  document.getAnimations().forEach(a => { a.pause(); a.currentTime = t * 1000; });
  document.querySelectorAll('svg').forEach(s => { if (s.pauseAnimations) { s.pauseAnimations(); s.setCurrentTime(t); } });
  if (window.onSeek) window.onSeek(t);
};
"""

_CSS = """
@font-face { font-family: 'G'; src: url('FONT'); }
@font-face { font-family: 'GB'; src: url('BOLD'); }
html, body { margin: 0; width: WPX; height: HPX; background: transparent; overflow: hidden; }
#stage { position: absolute; left: 0; top: 0; width: WPX; height: HPX; }
.box { position: absolute; left: 50%; top: YPC; transform: translate(-50%, -50%) scale(SCALE); text-align: center;
  font-family: 'G', sans-serif; color: #fff; }
.pill { background: COLOR; color: #fff; border-radius: 28px; padding: 18px 34px; font-family: 'GB','G',sans-serif;
  font-weight: 800; box-shadow: 0 10px 30px rgba(0,0,0,.35); white-space: nowrap; }
.white { background: #fff; color: #15121F; }
.shadow { text-shadow: 0 4px 18px rgba(0,0,0,.45); }
"""


_FONT_INDEX: dict = {}


def _font_file(font: str) -> str:
    """file:// URL of the caption font's file (matched by its family name, like the export's libass)."""
    from PIL import ImageFont
    from .caption_render import CAPTION_FONTS
    if not _FONT_INDEX:
        for path in sorted(FONTS_DIR.glob("*.[ot]tf")):
            try:
                family, style = ImageFont.truetype(str(path), 20).getname()
            except Exception:
                continue
            for name in (f"{family} {style}", family):
                _FONT_INDEX.setdefault(re.sub(r"[^a-z]", "", name.lower()), path)
    wanted = CAPTION_FONTS.get(font, CAPTION_FONTS.get("montserrat"))[0]
    key = re.sub(r"[^a-z]", "", wanted.lower())
    path = _FONT_INDEX.get(key) or next((p for k, p in _FONT_INDEX.items() if k.startswith(key[:6])), None)
    return path.as_uri() if path else ""


def _e(text) -> str:
    return html.escape(str(text), quote=True)


# ---------------------------------------------------------------- screens (Figma 3246:121, copied in Figma px)
# The Figma cards are drawn on a 390 pt wide phone; the graphic is 720 px wide, so everything is zoomed by
# 720 / 390. Font: Plus Jakarta Sans (the app's font, same files as the iPhone).

ZOOM = WIDTH / 390
INK, GREY, BLUE, SOFT = "#0A0F21", "#737A8C", "#1B46FA", "#EDF0F7"
_PJ = {500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold"}


def _pj_css() -> str:
    return "".join(f"@font-face {{ font-family: 'PJ'; font-weight: {w}; src: url('{(FONTS_DIR / f'PlusJakartaSans-{n}.ttf').as_uri()}'); }}"
                   for w, n in _PJ.items()) + (
        ".scr { zoom: ZOOM; font-family: 'PJ', sans-serif; text-align: left; }"
        ".scr .note { font-weight: 600; }").replace("ZOOM", f"{ZOOM:.4f}")


_PJ_CSS = _pj_css()

_ICON_SEARCH = ('<svg width="14" height="14" viewBox="0 0 14 14" style="flex:none"><circle cx="6" cy="6" r="4.6" '
                'fill="none" stroke="#0A0F21" stroke-width="1.8"/><path d="M9.5 9.5 L13 13" stroke="#0A0F21" '
                'stroke-width="1.8" stroke-linecap="round"/></svg>')
_ICON_BOX = ('<svg width="20" height="20" viewBox="0 0 20 20"><path d="M10 2 L17.5 6 L17.5 14 L10 18 L2.5 14 L2.5 6 Z" '
             'fill="none" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/><path d="M2.5 6 L10 10 L17.5 6 M10 10 '
             'L10 18" fill="none" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/></svg>')
_ICON_CHECK = ('<svg width="16" height="16" viewBox="0 0 16 16"><path d="M2.5 8.5 L6.3 12.3 L13.5 4" fill="none" '
               'stroke="#33C773" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
_STAR = ('<svg class="st" width="24" height="24" viewBox="0 0 24 24" style="margin-right:0.6px"><path d="M12 1.8 L15 8.6 '
         'L22.4 9.3 L16.8 14.2 L18.5 21.5 L12 17.7 L5.5 21.5 L7.2 14.2 L1.6 9.3 L9 8.6 Z" fill="#FFC22E"/></svg>')


def _with_note(body: str, note: str) -> str:
    """'price may vary' under the graphic's main block (Figma 3246:231: SemiBold 13 pt, white 80 %, 14 pt below)."""
    start = body.find('<div class="box" id="b"')
    if start < 0:
        return body
    depth, i = 0, start
    for match in re.finditer(r"<div\b|</div>", body[start:]):
        depth += 1 if match.group(0) == "<div" else -1
        if depth == 0:
            i = start + match.start()
            break
    tag = (f'<div id="note" class="shadow" style="font-family:PJ,sans-serif;font-weight:600;font-size:{13 * ZOOM:.0f}px;'
           f'color:#fff;opacity:.8;margin-top:{14 * ZOOM:.0f}px">{_e(note)}</div>')
    return body[:i] + tag + body[i:]


def _screen_html(spec: GraphicSpec, f: dict) -> tuple[str, str]:
    t = spec.template
    if t == "search":
        body = (f'<div class="box" id="b"><div class="scr" style="width:330px">'
                f'<div id="bar" style="height:48px;border-radius:24px;background:#fff;display:flex;align-items:center;gap:8px;'
                f'padding:0 20px;font-weight:600;font-size:15px;color:{INK};white-space:nowrap;overflow:hidden">{_ICON_SEARCH}'
                f'<span id="q"></span><span id="caret" style="width:1.5px;height:18px;background:{BLUE};flex:none"></span></div>'
                f'<div id="res" style="margin-top:22px;height:60px;border-radius:14px;background:#fff;box-shadow:inset 0 0 0 3px {BLUE};'
                f'display:flex;align-items:center;padding:0 16px;font-weight:800;font-size:15px;color:{INK};white-space:nowrap;'
                f'overflow:hidden">{_e(f["result"])}</div></div></div>')
        typing = max(0.5, min(1.4, spec.seconds * 0.35))
        script = ("anim(document.getElementById('bar'), [{opacity:0, transform:'translateY(-16px)'},{opacity:1, transform:'none'}], 280);"
                  "anim(document.getElementById('res'), [{opacity:0, transform:'translateY(14px) scale(.96)'},{opacity:1, transform:'none'}], 320, %d);"
                  "const Q=%s; window.onSeek=function(t){ const n=Math.max(0, Math.min(Q.length, Math.round((t-0.25)/%f*Q.length)));"
                  " document.getElementById('q').textContent=Q.slice(0,n); document.getElementById('caret').style.opacity=(n<Q.length||Math.floor(t*2)%%2==0)?1:0; };"
                  ) % (int((0.35 + typing) * 1000), json.dumps(f["query"]), typing)
    elif t == "notification":
        time = f'<div style="position:absolute;right:17px;top:18px;font-weight:500;font-size:12px;color:{GREY}">{_e(f["time"])}</div>' if f.get("time") else ""
        text = f'<div style="font-weight:500;font-size:13px;color:{GREY};margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{_e(f["text"])}</div>' if f.get("text") else ""
        body = (f'<div class="box" id="b"><div class="scr" style="width:350px">'
                f'<div id="n" style="position:relative;min-height:86px;box-sizing:border-box;border-radius:22px;background:rgba(255,255,255,.95);padding:16px 60px 16px 70px">'
                f'<div style="position:absolute;left:16px;top:16px;width:40px;height:40px;border-radius:10px;background:{BLUE};display:flex;align-items:center;justify-content:center">{_ICON_BOX}</div>'
                f'<div style="font-weight:800;font-size:16px;color:{INK};white-space:nowrap">{_e(f["title"])}</div>{text}{time}</div>'
                f'<div id="back" style="margin-top:16px;height:70px;border-radius:22px;background:rgba(255,255,255,.55)"></div></div></div>')
        script = ("anim(document.getElementById('n'), [{opacity:0, transform:'translateY(-120px)'},{opacity:1, transform:'none'}], 420, 0, 'cubic-bezier(.2,1.1,.3,1)');"
                  "anim(document.getElementById('back'), [{opacity:0},{opacity:1}], 300, 250);")
    elif t == "message":
        answer = (f'<div style="display:flex;justify-content:flex-end;margin-top:20px"><div id="a" style="max-width:300px;border-radius:22px;background:{BLUE};'
                  f'padding:18px 22px;font-weight:800;font-size:16px;color:#fff">{_e(f["answer"])}</div></div>') if f.get("answer") else ""
        seen = (f'<div id="seen" style="text-align:right;margin-top:8px;padding-right:10px;font-weight:500;font-size:12px;color:{GREY}">{_e(f["seen"])}</div>'
                if f.get("seen") and f.get("answer") else "")
        body = (f'<div class="box" id="b"><div class="scr" style="width:330px">'
                f'<div style="display:flex"><div id="qb" style="max-width:300px;border-radius:22px;background:#383D54;padding:18px 18px;'
                f'font-weight:600;font-size:16px;color:#fff">{_e(f["question"])}</div></div>{answer}{seen}</div></div>')
        later = int(max(500, spec.seconds * 1000 * 0.3))
        script = ("anim(document.getElementById('qb'), [{opacity:0, transform:'translateY(16px) scale(.9)'},{opacity:1, transform:'none'}], 300);"
                  + (f"anim(document.getElementById('a'), [{{opacity:0, transform:'translateY(16px) scale(.9)'}},{{opacity:1, transform:'none'}}], 300, {later});" if answer else "")
                  + (f"anim(document.getElementById('seen'), [{{opacity:0}},{{opacity:1}}], 200, {later + 400});" if seen else ""))
    elif t == "product":
        if not spec.photo_file:
            raise GraphicError("the product card needs one of her product photos")
        body = (f'<div class="box" id="b"><div class="scr" style="width:310px">'
                f'<div id="card" style="border-radius:24px;background:#fff;padding:20px 20px 32px">'
                f'<div style="height:170px;border-radius:16px;background:{SOFT} url(\'{spec.photo_file}\') center/cover no-repeat"></div>'
                f'<div style="margin-top:14px;font-weight:800;font-size:20px;color:{INK};white-space:nowrap;overflow:hidden">{_e(f["name"])}</div>'
                f'<div id="btn" style="margin-top:21px;height:48px;border-radius:22px;background:{BLUE};display:flex;align-items:center;'
                f'justify-content:center;font-weight:800;font-size:15px;color:#fff">{_e(f["button"])}</div></div></div></div>')
        script = ("anim(document.getElementById('card'), [{opacity:0, transform:'translateY(30px) scale(.92)'},{opacity:1, transform:'none'}], 380);"
                  "anim(document.getElementById('btn'), [{transform:'scale(1)'},{transform:'scale(1.05)'},{transform:'scale(1)'}], 500, 700, 'ease-in-out');")
    elif t == "cart_list":
        items = f["items"]
        title = f'<div style="font-weight:800;font-size:18px;color:{INK};height:23px">{_e(f["title"])}</div>' if f.get("title") else '<div style="height:23px"></div>'
        rows = "".join(f'<div class="row" style="display:flex;align-items:center;height:44px;margin-top:{21 if i == 0 else 18}px">'
                       f'<div style="width:44px;height:44px;border-radius:12px;background:{SOFT};flex:none"></div>'
                       f'<div style="margin-left:14px;flex:1;font-weight:700;font-size:16px;color:{INK};white-space:nowrap;overflow:hidden">{_e(item)}</div>'
                       f'<div class="tick" style="width:16px;margin-right:3px">{_ICON_CHECK}</div></div>' for i, item in enumerate(items))
        height = 310 - (3 - len(items)) * 62
        body = (f'<div class="box" id="b"><div class="scr" style="width:330px"><div id="card" style="height:{height}px;box-sizing:border-box;'
                f'border-radius:24px;background:#fff;padding:20px 22px">{title}{rows}</div></div></div>')
        times = list(f.get("times") or ())
        step = min(600, (spec.seconds * 1000 - 900) / max(1, len(items)))
        at = [int(times[i] * 1000) if i < len(times) else int(300 + i * step) for i in range(len(items))]
        script = ("anim(document.getElementById('card'), [{opacity:0, transform:'scale(.92)'},{opacity:1, transform:'none'}], 300);"
                  "const AT=%s; document.querySelectorAll('.row').forEach((r,i)=>{ anim(r,[{opacity:0, transform:'translateX(-30px)'},{opacity:1, transform:'none'}], 280, AT[i]);"
                  " anim(r.querySelector('.tick'),[{transform:'scale(0)'},{transform:'scale(1)'}], 240, AT[i] + 220); });") % json.dumps(at)
    else:   # review
        stars = (f'<div id="stars" style="display:flex;height:33px;align-items:center;margin-bottom:7px">{_STAR * int(f["stars"])}</div>'
                 if f.get("stars") else "")
        author = f'<div style="margin-top:39px;font-weight:600;font-size:14px;color:{GREY}">— {_e(f["author"])}</div>' if f.get("author") else ""
        body = (f'<div class="box" id="b"><div class="scr" style="width:330px"><div id="card" style="box-sizing:border-box;'
                f'border-radius:24px;background:#fff;padding:22px 22px 32px">{stars}'
                f'<div style="font-weight:700;font-size:18px;line-height:23px;color:{INK}">«{_e(f["text"])}»</div>{author}</div></div></div>')
        script = ("anim(document.getElementById('card'), [{opacity:0, transform:'translateY(24px) scale(.94)'},{opacity:1, transform:'none'}], 360);"
                  + ("document.querySelectorAll('.st').forEach((s,i)=>anim(s,[{transform:'scale(0)'},{transform:'scale(1)'}], 220, 250 + i*90));" if stars else ""))
    return body, script


def page_html(spec: GraphicSpec) -> str:
    """The HTML (with its animations) of one graphic, 720 x 1280, transparent."""
    f = dict(spec.fields)
    font = spec.font_file or _font_file(spec.font)
    bold = spec.font_file or _font_file("montserrat") or font
    css = (_CSS.replace("FONT", font).replace("BOLD", bold).replace("WPX", f"{WIDTH}px").replace("HPX", f"{HEIGHT}px")
           .replace("YPC", f"{spec.y * 100:.1f}%").replace("SCALE", f"{spec.scale:g}").replace("COLOR", spec.color))
    out_at = max(0.4, spec.seconds - 0.35) * 1000
    body, script = "", ""
    t = spec.template
    if t == "price" and not f.get("old_price") and not f.get("label"):
        # Figma 3246:231 (card 7): blue pill 200 x 96 pt, radius 40, "$29" ExtraBold 56 white; the note under it
        body = (f'<div class="box" id="b"><div class="scr" style="text-align:center">'
                f'<div id="price" style="display:inline-flex;align-items:center;justify-content:center;min-width:200px;height:96px;'
                f'box-sizing:border-box;padding:0 30px;border-radius:40px;background:{BLUE};font-weight:800;font-size:56px;'
                f'color:#fff;white-space:nowrap">{_e(f["price"])}</div>'
                + (f'<div id="note" class="note" style="margin-top:14px;font-size:13px;color:#fff;opacity:.8">{_e(f["note"])}</div>'
                   if f.get("note") else "") + '</div></div>')
        script = ("anim(document.getElementById('price'), [{transform:'scale(0)'},{transform:'scale(1.08)'},{transform:'scale(1)'}], 450);"
                  + ("anim(document.getElementById('note'), [{opacity:0},{opacity:.8}], 300, 350);" if f.get("note") else ""))
    elif t == "price":
        old = f'<div id="old" class="shadow" style="font-size:38px;text-decoration:line-through;opacity:.85;margin-bottom:6px">{_e(f["old_price"])}</div>' if f.get("old_price") else ""
        label = f'<div id="label" class="pill white" style="font-size:30px;margin-top:14px;display:inline-block">{_e(f["label"])}</div>' if f.get("label") else ""
        body = f'<div class="box" id="b">{old}<div id="price" class="pill" style="font-size:120px;padding:10px 46px;border-radius:40px">{_e(f["price"])}</div><br>{label}</div>'
        script = ("fit(document.getElementById('price'), 640);"
                  "anim(document.getElementById('price'), [{transform:'scale(0) rotate(-12deg)'},{transform:'scale(1) rotate(-3deg)'}], 450);"
                  + ("anim(document.getElementById('label'), [{opacity:0, transform:'translateY(30px)'},{opacity:1, transform:'none'}], 350, 250);" if f.get("label") else "")
                  + ("anim(document.getElementById('old'), [{opacity:0},{opacity:1}], 300, 150);" if f.get("old_price") else ""))
    elif t == "offer":
        sub = f'<div id="sub" class="shadow" style="font-size:40px;margin-top:12px;font-family:GB,G">{_e(f["sub"])}</div>' if f.get("sub") else ""
        body = f'<div class="box" id="b"><div id="burst" class="pill" style="font-size:110px;transform:rotate(-6deg);border-radius:30px">{_e(f["text"])}</div>{sub}</div>'
        script = ("fit(document.getElementById('burst'), 640);"
                  "anim(document.getElementById('burst'), [{transform:'scale(2.4) rotate(-6deg)', opacity:0},{transform:'scale(1) rotate(-6deg)', opacity:1}], 380, 0, 'cubic-bezier(.2,1.4,.4,1)');"
                  "anim(document.getElementById('burst'), [{transform:'scale(1) rotate(-6deg)'},{transform:'scale(1.06) rotate(-4deg)'},{transform:'scale(1) rotate(-6deg)'}], 700, 450, 'ease-in-out');"
                  + ("anim(document.getElementById('sub'), [{opacity:0, transform:'translateY(20px)'},{opacity:1, transform:'none'}], 300, 300);" if f.get("sub") else ""))
    elif t == "checklist":
        title = f'<div class="pill" style="font-size:44px;display:inline-block;margin-bottom:18px">{_e(f["title"])}</div>' if f.get("title") else ""
        rows = "".join(f'<div class="row pill white" style="font-size:40px;text-align:left;margin:10px 0;display:flex;align-items:center;gap:18px"><span class="tick" style="display:inline-flex;width:46px;height:46px;border-radius:23px;background:{spec.color};color:#fff;align-items:center;justify-content:center;font-size:32px">✓</span><span>{_e(i)}</span></div>' for i in f["items"])
        body = f'<div class="box" id="b" style="width:600px">{title}{rows}</div>'
        step = min(600, (spec.seconds * 1000 - 900) / max(1, len(f["items"])))
        script = ("document.querySelectorAll('.row').forEach((r,i)=>{ anim(r,[{opacity:0, transform:'translateX(-60px)'},{opacity:1, transform:'none'}], 300, 200 + i*%d);"
                  " anim(r.querySelector('.tick'),[{transform:'scale(0)'},{transform:'scale(1)'}], 250, 350 + i*%d); });") % (step, step)
    elif t == "counter":
        to, start = f.get("to", 0), f.get("from", 0)
        label = f'<div class="shadow" style="font-size:44px;margin-top:6px;font-family:GB,G">{_e(f["label"])}</div>' if f.get("label") else ""
        body = f'<div class="box" id="b"><div id="num" class="pill" style="font-size:118px;font-variant-numeric:tabular-nums">0</div>{label}</div>'
        script = ("anim(document.getElementById('num'), [{transform:'scale(.5)', opacity:0},{transform:'scale(1)', opacity:1}], 300);"
                  "const P=%s, S=%s, A=%s, B=%s, D=%f; window.onSeek=function(t){ const u=Math.min(1,Math.max(0,(t-0.15)/D));"
                  " const e=1-Math.pow(1-u,3); const v=A+(B-A)*e; const n=Number.isInteger(B)&&Number.isInteger(A)?Math.round(v):v.toFixed(2);"
                  " document.getElementById('num').textContent=P+Number(n).toLocaleString('en-US')+S; fit(document.getElementById('num'),660); };"
                  ) % (json.dumps(f.get("prefix", "")), json.dumps(f.get("suffix", "")), json.dumps(start), json.dumps(to),
                       max(0.6, spec.seconds * 0.6))
    elif t == "link_in_bio":
        body = f'<div class="box" id="b"><div id="l" class="pill" style="font-size:54px">{_e(f.get("text", "Link in bio"))} <span id="arr" style="display:inline-block">↓</span></div></div>'
        script = ("fit(document.getElementById('l'), 640);"
                  "anim(document.getElementById('l'), [{transform:'translateY(80px)', opacity:0},{transform:'none', opacity:1}], 400);"
                  "anim(document.getElementById('arr'), [{transform:'translateY(0)'},{transform:'translateY(14px)'},{transform:'translateY(0)'}], 600, 400, 'ease-in-out').effect.updateTiming({iterations: 6});")
    elif t == "end_card":
        handle = f'<div id="h" class="pill white" style="font-size:42px;display:inline-block;margin-top:16px">{_e(f["handle"])}</div>' if f.get("handle") else ""
        body = f'<div class="box" id="b"><div id="t" class="pill" style="font-size:64px">{_e(f["title"])}</div><br>{handle}</div>'
        script = ("fit(document.getElementById('t'), 650);"
                  "anim(document.getElementById('t'), [{transform:'scale(.3)', opacity:0},{transform:'scale(1)', opacity:1}], 420);"
                  + ("anim(document.getElementById('h'), [{opacity:0, transform:'translateY(30px)'},{opacity:1, transform:'none'}], 300, 300);" if f.get("handle") else ""))
    elif t == "lower_third":
        role = f'<div id="r" style="font-size:32px;background:#fff;color:#15121F;padding:8px 24px;border-radius:0 0 18px 18px;display:inline-block">{_e(f["role"])}</div>' if f.get("role") else ""
        body = (f'<div class="box" id="b" style="left:40px;transform:translateY(-50%) scale({spec.scale:g});transform-origin:left center;text-align:left">'
                f'<div id="n" class="pill" style="font-size:50px;border-radius:18px 18px 18px 0;display:inline-block">{_e(f["name"])}</div><br>{role}</div>')
        script = ("anim(document.getElementById('n'), [{transform:'translateX(-120%)'},{transform:'none'}], 380);"
                  + ("anim(document.getElementById('r'), [{transform:'translateX(-130%)'},{transform:'none'}], 380, 160);" if f.get("role") else ""))
    elif t == "arrow":
        tx, ty = f.get("tx", 0.5), f.get("ty", spec.y)
        label = f'<div id="al" class="pill" style="position:absolute;left:{tx * WIDTH:.0f}px;top:{max(40, ty * HEIGHT - 260):.0f}px;transform:translateX(-50%);font-size:40px">{_e(f["label"])}</div>' if f.get("label") else ""
        body = (f'<svg id="s" width="{WIDTH}" height="{HEIGHT}" style="position:absolute;left:0;top:0">'
                f'<circle id="c" cx="{tx * WIDTH:.0f}" cy="{ty * HEIGHT:.0f}" r="{110 * spec.scale:.0f}" fill="none" stroke="{spec.color}" stroke-width="12" stroke-dasharray="700" stroke-dashoffset="700" stroke-linecap="round"/>'
                f'<path id="a" d="M {tx * WIDTH:.0f} {ty * HEIGHT - 230:.0f} L {tx * WIDTH:.0f} {ty * HEIGHT - 135:.0f} M {tx * WIDTH - 32:.0f} {ty * HEIGHT - 170:.0f} L {tx * WIDTH:.0f} {ty * HEIGHT - 135:.0f} L {tx * WIDTH + 32:.0f} {ty * HEIGHT - 170:.0f}" fill="none" stroke="#fff" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>'
                f'</svg>{label}')
        script = ("anim(document.getElementById('c'), [{strokeDashoffset:700},{strokeDashoffset:0}], 500, 0, 'ease-out');"
                  "anim(document.getElementById('a'), [{transform:'translateY(-40px)', opacity:0},{transform:'none', opacity:1}], 350, 250);"
                  + ("anim(document.getElementById('al'), [{opacity:0},{opacity:1}], 300, 350);" if f.get("label") else ""))
    elif t == "sticker":
        body = f'<div class="box" id="b"><div id="st" class="pill" style="font-size:78px;border:8px solid #fff;transform:rotate(-8deg)">{_e(f["text"])}</div></div>'
        script = ("fit(document.getElementById('st'), 600);"
                  "anim(document.getElementById('st'), [{transform:'scale(0) rotate(-40deg)'},{transform:'scale(1.15) rotate(-4deg)'},{transform:'scale(1) rotate(-8deg)'}], 520);")
    elif t == "countdown":
        n = int(f.get("from", 3))
        go = f.get("text", "GO!")
        each = max(0.3, (spec.seconds - 0.6) / (n + 1))
        body = f'<div class="box" id="b"><div id="cd" class="shadow" style="font-size:240px;font-family:GB,G;font-weight:900;white-space:nowrap;display:inline-block">{n}</div></div>'
        script = ("const N=%d, E=%f, GO=%s; window.onSeek=function(t){ const k=Math.floor(t/E); const el=document.getElementById('cd');"
                  " const txt = k < N ? String(N-k) : GO; if (el.textContent !== txt) { el.textContent = txt; el.style.fontSize='240px'; fit(el, 500); }"
                  " const u=(t%%E)/E; el.style.transform='scale('+(1.3-0.3*Math.min(1,u*3))+')';"
                  " el.style.opacity = k <= N ? String(Math.min(1, 0.2 + u*4)) : '1'; };") % (n, each, json.dumps(go))
    elif t == "quote":
        author = f'<div id="au" style="font-size:32px;margin-top:16px;opacity:.9">— {_e(f["author"])}</div>' if f.get("author") else ""
        body = (f'<div class="box" id="b" style="width:600px"><div id="q" class="pill white" style="white-space:normal;font-size:44px;line-height:1.25;text-align:left;font-family:G,sans-serif;font-weight:600">'
                f'<span style="color:{spec.color};font-size:80px;line-height:0">“</span>{_e(f["text"])}{author}</div></div>')
        script = "anim(document.getElementById('q'), [{opacity:0, transform:'translateY(40px)'},{opacity:1, transform:'none'}], 450);"
    elif t == "before_after":
        before, after = f.get("before", "Before"), f.get("after", "After")
        body = (f'<div id="line" style="position:absolute;left:{WIDTH / 2 - 4:.0f}px;top:0;width:8px;height:{HEIGHT}px;background:#fff;box-shadow:0 0 18px rgba(0,0,0,.4)"></div>'
                f'<div id="bl" class="pill white" style="position:absolute;left:30px;top:{spec.y * HEIGHT:.0f}px;font-size:40px">{_e(before)}</div>'
                f'<div id="al" class="pill" style="position:absolute;right:30px;top:{spec.y * HEIGHT:.0f}px;font-size:40px">{_e(after)}</div>')
        script = ("anim(document.getElementById('line'), [{transform:'scaleY(0)'},{transform:'scaleY(1)'}], 450, 0, 'ease-out');"
                  "anim(document.getElementById('bl'), [{opacity:0, transform:'translateX(-40px)'},{opacity:1, transform:'none'}], 300, 250);"
                  "anim(document.getElementById('al'), [{opacity:0, transform:'translateX(40px)'},{opacity:1, transform:'none'}], 300, 350);")
    elif t in ("strike_list", "benefits", "steps"):
        items = list(f["items"])
        times = list(f.get("times") or [])
        step = min(700, (spec.seconds * 1000 - 1100) / max(1, len(items)))
        when = [int(times[i] * 1000) if i < len(times) else int(250 + i * step) for i in range(len(items))]
        if t == "strike_list":
            rows = "".join(f'<div class="row pill white" style="font-size:42px;margin:10px 0;position:relative;display:inline-block">{_e(i)}<div class="strike" style="position:absolute;left:24px;right:24px;top:50%;height:8px;background:#E5474D;border-radius:4px;transform-origin:left"></div></div><br>' for i in items)
            answer = f'<div id="ans" class="pill" style="font-size:52px;margin-top:22px;display:inline-block">{_e(f["answer"])}</div>' if f.get("answer") else ""
            body = f'<div class="box" id="b" style="width:640px">{rows}{answer}</div>'
            script = (f"const W={json.dumps(when)};"
                      "document.querySelectorAll('.row').forEach((r,i)=>{ anim(r,[{opacity:0, transform:'scale(.6)'},{opacity:1, transform:'none'}], 260, W[i]);"
                      " anim(r.querySelector('.strike'),[{transform:'scaleX(0)'},{transform:'scaleX(1)'}], 260, W[i]+380, 'ease-out');"
                      " anim(r,[{opacity:1},{opacity:.55}], 200, W[i]+640, 'ease-out'); });"
                      + (f"anim(document.getElementById('ans'), [{{opacity:0, transform:'scale(.4)'}},{{opacity:1, transform:'scale(1.08)'}},{{opacity:1, transform:'scale(1)'}}], 520, {max(when) + 800});"
                         f"anim(document.getElementById('ans'), [{{boxShadow:'0 0 0 rgba(255,255,255,0)'}},{{boxShadow:'0 0 46px rgba(255,255,255,.9)'}},{{boxShadow:'0 0 18px rgba(255,255,255,.4)'}}], 900, {max(when) + 1100}, 'ease-in-out');"
                         if f.get("answer") else ""))
        else:
            title = f'<div class="pill" style="font-size:40px;display:inline-block;margin-bottom:16px">{_e(f["title"])}</div><br>' if f.get("title") else ""
            badge = (lambda n: str(n + 1)) if t == "steps" else (lambda n: "✓")
            rows = "".join(f'<div class="row pill white" style="font-size:40px;text-align:left;margin:10px 0;display:flex;align-items:center;gap:18px"><span class="tick" style="display:inline-flex;flex:none;width:54px;height:54px;border-radius:27px;background:{spec.color};color:#fff;align-items:center;justify-content:center;font-size:32px">{badge(n)}</span><span>{_e(i)}</span></div>' for n, i in enumerate(items))
            body = f'<div class="box" id="b" style="width:620px">{title}{rows}</div>'
            script = (f"const W={json.dumps(when)};"
                      "document.querySelectorAll('.row').forEach((r,i)=>{ anim(r,[{opacity:0, transform:'scale(.5)'},{opacity:1, transform:'scale(1.06)'},{opacity:1, transform:'none'}], 340, W[i]);"
                      " anim(r.querySelector('.tick'),[{transform:'scale(0) rotate(-90deg)'},{transform:'none'}], 280, W[i]+120); });")
    elif t == "big_word":
        body = (f'<div id="bg" style="position:absolute;left:0;top:0;width:{WIDTH}px;height:{HEIGHT}px;background:{spec.color}"></div>'
                f'<div class="box" id="b" style="top:50%;width:640px"><div id="w" class="shadow" style="font-family:GB,G;font-weight:900;font-size:110px;line-height:1.05;white-space:normal">{_e(f["text"])}</div></div>')
        script = ("anim(document.getElementById('bg'), [{opacity:0},{opacity:1}], 90);"
                  "anim(document.getElementById('w'), [{transform:'scale(1.8)', opacity:0},{transform:'scale(1)', opacity:1}], 260, 40, 'cubic-bezier(.2,1.3,.4,1)');"
                  "anim(document.getElementById('bg'), [{opacity:1},{opacity:0}], 200, %d, 'ease-in');" % max(300, spec.seconds * 1000 - 260))
    elif t == "social_proof":
        label = f'<div class="shadow" style="font-size:40px;margin-top:8px;font-family:GB,G">{_e(f["label"])}</div>' if f.get("label") else ""
        stars = "".join(f'<span class="star" style="display:inline-block;color:#FFC83D;font-size:70px;margin:0 4px">★</span>' for _ in range(5))
        body = f'<div class="box" id="b"><div>{stars}</div><div id="num" class="pill" style="font-size:96px;font-variant-numeric:tabular-nums;display:inline-block;margin-top:8px">0</div>{label}</div>'
        script = ("document.querySelectorAll('.star').forEach((s,i)=> anim(s,[{transform:'scale(0) rotate(-60deg)'},{transform:'none'}], 260, i*110));"
                  "const S=%s, B=%s, D=%f; window.onSeek=function(t){ const u=Math.min(1,Math.max(0,(t-0.5)/D)); const e=1-Math.pow(1-u,3);"
                  " const v=Number.isInteger(B)?Math.round(B*e):(B*e).toFixed(1); document.getElementById('num').textContent=Number(v).toLocaleString('en-US')+S;"
                  " fit(document.getElementById('num'),640); };") % (json.dumps(f.get("suffix", "")), json.dumps(f["to"]), max(0.6, spec.seconds * 0.5))
    elif t == "affiliate_cta":
        price = f'<div id="p" class="pill" style="font-size:96px;display:inline-block;margin-bottom:16px">{_e(f["price"])}</div><br>' if f.get("price") else ""
        text = f.get("text") or "Tap the orange basket"
        # TikTok puts the product basket at the bottom left: the arrow bounces toward it.
        body = (f'<div class="box" id="b">{price}<div id="t" class="pill white" style="font-size:46px;display:inline-flex;align-items:center;gap:14px">'
                f'<span style="display:inline-flex;width:54px;height:54px;border-radius:14px;background:#FF7A1A;align-items:center;justify-content:center;font-size:34px">🧺</span>{_e(text)}</div></div>'
                f'<svg id="arr" width="150" height="170" viewBox="0 0 150 170" style="position:absolute;left:60px;top:{HEIGHT - 360}px;transform:rotate(30deg);filter:drop-shadow(0 6px 14px rgba(0,0,0,.45))">'
                f'<path d="M75 8 L75 120 M30 80 L75 130 L120 80" fill="none" stroke="#FF7A1A" stroke-width="26" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        script = (("anim(document.getElementById('p'), [{transform:'scale(0)'},{transform:'scale(1)'}], 380);" if f.get("price") else "")
                  + "fit(document.getElementById('t'), 650);"
                  "anim(document.getElementById('t'), [{opacity:0, transform:'translateY(40px)'},{opacity:1, transform:'none'}], 340, 200);"
                  "anim(document.getElementById('arr'), [{opacity:0},{opacity:1}], 200, 400);"
                  "anim(document.getElementById('arr'), [{transform:'rotate(30deg) translateY(0)'},{transform:'rotate(30deg) translateY(30px)'},{transform:'rotate(30deg) translateY(0)'}], 520, 500, 'ease-in-out').effect.updateTiming({iterations: 8});")
    elif t == "problem_solution":
        bl, al = f.get("before_label", "BEFORE"), f.get("after_label", "NOW")
        body = (f'<div class="box" id="b" style="width:620px">'
                f'<div id="bl" style="font-size:30px;font-family:GB,G;color:#fff;letter-spacing:2px" class="shadow">{_e(bl)}</div>'
                f'<div id="bt" class="pill white" style="font-size:44px;white-space:normal;margin:8px 0 6px;border:6px solid #E5474D">{_e(f["before"])}</div>'
                f'<div id="ar" class="shadow" style="font-size:70px;color:#fff;font-family:GB,G">↓</div>'
                f'<div id="al" style="font-size:30px;font-family:GB,G;color:#fff;letter-spacing:2px" class="shadow">{_e(al)}</div>'
                f'<div id="at" class="pill" style="font-size:48px;white-space:normal;margin-top:8px;background:#19B36B">{_e(f["after"])}</div></div>')
        half = max(600, int(spec.seconds * 1000 * 0.45))
        script = ("anim(document.getElementById('bl'), [{opacity:0},{opacity:1}], 200);"
                  "anim(document.getElementById('bt'), [{opacity:0, transform:'translateX(-60px)'},{opacity:1, transform:'none'}], 320, 80);"
                  f"anim(document.getElementById('ar'), [{{opacity:0, transform:'translateY(-30px)'}},{{opacity:1, transform:'none'}}], 260, {half - 200});"
                  f"anim(document.getElementById('al'), [{{opacity:0}},{{opacity:1}}], 200, {half});"
                  f"anim(document.getElementById('at'), [{{opacity:0, transform:'scale(.5)'}},{{opacity:1, transform:'scale(1.06)'}},{{opacity:1, transform:'none'}}], 380, {half + 80});")
    elif t == "hook_question":
        body = (f'<div class="box" id="b" style="width:640px"><div id="q" class="pill white" style="white-space:normal;font-size:50px;line-height:1.2;border-radius:30px">'
                f'{_e(f["text"])}</div></div>')
        script = "anim(document.getElementById('q'), [{opacity:0, transform:'scale(.4)'},{opacity:1, transform:'scale(1.05)'},{opacity:1, transform:'none'}], 380);"
    elif t in SCREENS:
        body, script = _screen_html(spec, f)
    elif t == "generated":
        body = f'<div id="gen" style="position:absolute;left:0;top:0;width:{WIDTH}px;height:{HEIGHT}px">{spec.svg}</div>'
        script = ("const g=document.querySelector('#gen svg'); if(g){ g.setAttribute('width','%d'); g.setAttribute('height','%d'); }"
                  % (WIDTH, HEIGHT))
    if f.get("note") and t not in SCREENS and "id=\"note\"" not in body:
        body = _with_note(body, f["note"])
        script += "anim(document.getElementById('note'), [{opacity:0},{opacity:.8}], 300, 350);"
    if t in SCREENS or f.get("note"):
        css += _PJ_CSS
    # every graphic leaves the same way: a quick fade and shrink at the end
    script += ("document.querySelectorAll('#b, #s, #gen, #line, #bl, #al, #arr').forEach(el => anim(el, [{opacity:1},{opacity:0}], 300, %d, 'ease-in'));"
               % out_at)
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body><div id='stage'>{body}</div>"
            f"<script>{_RUNTIME}</script><script>document.fonts.ready.then(()=>{{ {script} window.__ready=true; }});</script>"
            f"</body></html>")


# ---------------------------------------------------------------- drawing and checking

def draw_frames(spec: GraphicSpec, *, fps: int = FPS, browser=None):
    """RGBA frames (numpy) of the graphic. A headless Chromium with NO network (every request but the local
    fonts is refused) and a time limit."""
    import numpy as np
    from io import BytesIO
    from PIL import Image
    from playwright.sync_api import sync_playwright

    count = max(1, int(round(spec.seconds * fps)))
    frames = []
    owner = None
    if browser is None:
        owner = sync_playwright().start()
        browser = owner.chromium.launch(args=["--disable-gpu", "--no-sandbox"])
    try:
        context = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1,
                                      java_script_enabled=True, offline=True)
        page = context.new_page()
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith("file://")
                   else route.abort())
        page.set_default_timeout(30_000)
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as handle:
            handle.write(page_html(spec))
            html_path = Path(handle.name)
        try:
            page.goto(html_path.as_uri(), wait_until="load")
        finally:
            html_path.unlink(missing_ok=True)
        page.wait_for_function("window.__ready === true", timeout=15_000)
        for i in range(count):
            page.evaluate(f"window.__seek({i / fps:.4f})")
            png = page.screenshot(omit_background=True, type="png")
            frames.append(np.asarray(Image.open(BytesIO(png)).convert("RGBA")))
        context.close()
    finally:
        if owner is not None:
            browser.close()
            owner.stop()
    return frames


SAFE_MARGIN = 0.03
MAX_COVER = 0.45


def review(frames, spec: GraphicSpec) -> list[str]:
    """Problems that keep a graphic out of her video (empty list = fine)."""
    import numpy as np
    problems = []
    if not frames:
        return ["nothing was drawn"]
    alpha = np.stack([f[:, :, 3] for f in frames])
    visible = alpha > 24
    # where it rests (intros slide in from outside the frame, outros may leave it)
    shown = visible[int(len(frames) * 0.35):max(int(len(frames) * 0.75), int(len(frames) * 0.35) + 1)].any(axis=0)
    if not shown.any():
        return ["the graphic is empty"]
    ys, xs = np.where(shown)
    h, w = shown.shape
    if xs.min() < w * SAFE_MARGIN * 0.5 or xs.max() > w * (1 - SAFE_MARGIN * 0.5) or ys.min() < h * SAFE_MARGIN * 0.5 \
            or ys.max() > h * (1 - SAFE_MARGIN * 0.5):
        if spec.template not in FULL_FRAME:
            problems.append("it goes out of the frame")
    middle = visible[len(frames) // 2]
    if middle.mean() > MAX_COVER and spec.template not in FULL_FRAME:
        problems.append("it covers too much of the video")
    if visible[len(frames) // 2].sum() == 0 and visible.sum(axis=(1, 2)).max() == 0:
        problems.append("it is never visible")
    return problems


def encode_side_by_side(frames, destination: str, *, fps: int = FPS) -> str:
    """Picture (left) + matte (right), the Clon layer format the export and the iPhone draw."""
    import numpy as np
    h, w = frames[0].shape[:2]
    process = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                                "rgb24", "-s", f"{w * 2}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                destination], stdin=subprocess.PIPE)
    for f in frames:
        rgb = f[:, :, :3]
        a = f[:, :, 3:4]
        both = np.concatenate([rgb, np.repeat(a, 3, axis=2)], axis=1)
        process.stdin.write(np.ascontiguousarray(both).tobytes())
    process.stdin.close()
    if process.wait(timeout=300) != 0:
        raise GraphicError("the graphic could not be encoded")
    return destination


def make_graphic(spec: GraphicSpec, destination: str, *, browser=None) -> tuple[str, GraphicSpec]:
    """Draw, check (one retry smaller), encode. -> (file, the spec actually drawn)."""
    frames = draw_frames(spec, browser=browser)
    problems = review(frames, spec)
    if problems:
        from dataclasses import replace
        smaller = replace(spec, scale=round(spec.scale * 0.75, 2))
        frames = draw_frames(smaller, browser=browser)
        problems = review(frames, smaller)
        if problems:
            raise GraphicError(f"the {spec.template.replace('_', ' ')} graphic was left out: {problems[0]}")
        spec = smaller
    return encode_side_by_side(frames, destination), spec


def overlay_for(spec: GraphicSpec, *, overlay_id: str, uri: str, start: float, layer: int) -> dict:
    """Her edit's line for the graphic: a full-frame, muted video overlay drawn with its matte."""
    return {"overlay_id": overlay_id, "kind": "video", "uri": uri, "start": round(start, 3),
            "end": round(start + spec.seconds, 3), "x": 0.5, "y": 0.5, "width": 1.0, "source_start": 0.0,
            "source_end": None, "mute_audio": True, "layer": layer, "layout": "full", "edge": "sharp",
            "matte": "side_by_side", "motion_graphic": spec.as_dict()}
