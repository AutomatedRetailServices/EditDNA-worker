"""Is this Amazon product the same one as in her TikTok Shop video? (PO 30 Dec 2026: "auto localiza el producto")

Pure comparison of names: it calls no network and no AI. Whoever searches (Amazon's own API or another service, not
chosen yet) passes the results here as [{"asin", "title", "brand", "in_stock"}].

  sure    one clear match: used by itself.
  ask     probably one of these: she is asked "Is it this one?".
  none    nothing close: the video keeps its TikTok link only.

A wrong product is worse than a question: she would send buyers to something she did not show.
"""
from __future__ import annotations

import re
from typing import Any

from .product_catalog import normalize

SURE, ASK = 0.80, 0.45
LEAD = 0.12       # how far ahead of the second one it must be to be sure
_FILLER = {"the", "and", "with", "for", "of", "a", "an", "in", "to", "by", "new", "official", "store", "shop", "hot",
           "sale", "viral", "tiktok", "amazon", "best", "seller", "free", "shipping", "pcs", "pc", "piece", "pieces"}
# Words that make it ANOTHER product of the same line ("shimmer glass lip plump" is not "lip plump"). If only one of
# the two names has one, it is never sure (31 Dec test with real results: it was sure of the wrong Tarte lip plump).
_VERSION = {"mild", "mini", "travel", "trial", "sample", "refill", "kid", "baby", "men", "zero", "sugar", "free", "light",
            "lite", "plus", "pro", "max", "ultra", "shimmer", "shimmery", "matte", "tinted", "liner", "oil", "balm", "serum",
            "cream", "foam", "mask", "spray", "powder", "duo", "trio", "set", "kit", "bundle", "wardrobe", "case", "replacement",
            "accessory", "book", "handbook", "guide", "wireless", "cordless", "waterproof", "scented", "unscented"}
_UNITS = {"ounce": "oz", "ounces": "oz", "fl": "", "grams": "g", "gram": "g", "milliliter": "ml", "milliliters": "ml",
          "count": "ct", "counts": "ct", "pack": "pk", "packs": "pk", "capsules": "ct", "gummies": "ct"}
_QTY = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fl\s*)?(oz|ounces?|ml|milliliters?|grams?|g|lbs?|counts?|ct|packs?|pk|capsules)\b")


def quantities(text: str) -> dict[str, set[float]]:
    out: dict[str, set[float]] = {}
    for number, unit in _QTY.findall(re.sub(r"(\d)-(?=[a-z])", r"\1 ", str(text or "").lower())):
        out.setdefault(_UNITS.get(unit, unit), set()).add(float(number))
    for number in re.findall(r"\b(?:pack|set) of (\d+)\b", str(text or "").lower()):
        out.setdefault("pk", set()).add(float(number))
    return out


def words(text: str) -> set[str]:
    plain = _QTY.sub(" ", re.sub(r"(\d)-(?=[a-z])", r"\1 ", str(text or "").lower()))
    out = set()
    for word in re.findall(r"[a-z0-9]+", normalize(plain)):
        if word in _FILLER or (len(word) < 2 and not word.isdigit()):
            continue
        out.add(word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word)
    return out


def _version(text: str, brand_words: set[str]) -> set[str]:
    found = {w[:-1] if w.endswith("s") and w[:-1] in _VERSION else w for w in re.findall(r"[a-z]+", normalize(str(text or "").lower()))}
    return (found & _VERSION) - brand_words


def search_text(brand: str | None, name: str) -> str:
    """What to look for: brand + name, without the shop's filler words, at most 12 words."""
    seen, out = set(), []
    for word in re.findall(r"[\w'.-]+", f"{brand or ''} {name or ''}"):
        key = normalize(word)
        if key and key not in _FILLER and key not in seen:
            seen.add(key)
            out.append(word)
    return " ".join(out[:12])


def score(brand: str | None, name: str, candidate: dict[str, Any]) -> float:
    """0..1. Another brand is never the same product; a different size or count is never sure."""
    title = str(candidate.get("title") or "")
    brand_words = words(brand or "")
    if brand_words and not brand_words <= words(f"{candidate.get('brand') or ''} {title}"):
        return 0.0
    wanted, have = words(name) - brand_words, words(title) - brand_words
    if not wanted:
        return 0.0
    value = len(wanted & have) / len(wanted)
    # Model numbers and shades ("511", "2.0", "spf50"): if she has one and the title does not, it is another version.
    codes = {w for w in wanted if any(c.isdigit() for c in w)}
    if codes - have:
        value = min(value, SURE - 0.05)
    mine, theirs = quantities(name), quantities(title)
    if any(unit in theirs and not mine[unit] & theirs[unit] for unit in mine):
        value = min(value, SURE - 0.05)
    version = _version(name, brand_words) ^ _version(title, brand_words)
    if version:
        value = min(value, SURE - 0.05) - 0.05 * min(3, len(version))
    if not brand_words:
        value = min(value, SURE - 0.01)      # no brand known -> always ask
    return round(value, 3)


def choose(brand: str | None, name: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    ranked, seen = [], set()
    for position, candidate in enumerate(candidates or ()):
        asin = str(candidate.get("asin") or "").upper()
        if not re.fullmatch(r"[A-Z0-9]{10}", asin) or asin in seen:
            continue
        seen.add(asin)
        ranked.append((score(brand, name, candidate), candidate.get("in_stock") is not False, -position,
                       {**candidate, "asin": asin}))
    ranked.sort(key=lambda row: row[:3], reverse=True)
    options = [{**row[3], "score": row[0]} for row in ranked if row[0] >= ASK][:3]
    if not options:
        return {"answer": "none", "pick": None, "options": []}
    top = options[0]
    clear = len(options) == 1 or top["score"] - options[1]["score"] >= LEAD
    sure = top["score"] >= SURE and clear and top.get("in_stock") is not False
    return {"answer": "sure" if sure else "ask", "pick": top if sure else None, "options": options}
