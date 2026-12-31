"""Product links and "comment a word, get the link" (PO 30 Dec 2026): the part of the publishing service that needs
no permission from any network. NOTHING here talks to TikTok, Meta, YouTube or Amazon.

  settings   her Amazon Associates Store ID, one word for every video (optional), the networks she picked.
  products   for each product of her catalog: its Amazon product, its TikTok Shop link, a link of her own, which of
             them are on, and the word people comment. Kept once per product, so a correction reaches every video of
             that product, past and future.
  messages   5 versions of the message; the same one is never sent twice in a row.

Money rule: a link without her Store ID is never sent as an Amazon link (she would earn nothing), and every message
with a link says she may earn a commission.

Stored like the kit: one JSON per creator in Redis, compare-and-set.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from .product_catalog import normalize
from .project_store import _redis_client, _scope

NETWORKS = ("tiktok", "instagram", "facebook", "youtube")
LINKS = ("tiktok", "amazon", "custom")
LABELS = {"tiktok": "Shop on TikTok", "amazon": "Shop on Amazon", "custom": "View product"}
ALWAYS = "link"            # LINK works on every video, whatever its own word is
MAX_WORD = 12
MAX_BUTTON = 20
DISCLOSURE = "Ad: I may earn a commission."
DEFAULT_MESSAGES = (
    "Hi {name}! Here is the {product} from my video:",
    "Hey {name}, this is the {product} you asked about:",
    "Hi {name}, thanks for asking! Here is the {product}:",
    "Here you go, {name}. The {product} from the video:",
    "{name}, I saved the {product} link for you:",
)
_ASIN = re.compile(r"/(?:dp|gp/product|gp/aw/d|product)/([A-Z0-9]{10})(?=[/?]|$)", re.I)
_STORE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,60}-\d{2}$")
_SKIP = {"the", "and", "with", "for", "new", "set", "pack", "best", "mini", "size", "women", "men", "link"}

#: What she has to do before connecting, by network. `why` is shown under each step.
GUIDE = (
    {"id": "tiktok_regions", "networks": ("tiktok",), "import_only": True, "title": "Turn off shoppable regions",
     "where": "TikTok", "why": "So we can see which product is in the videos you already posted."},
    {"id": "tiktok_18", "networks": ("tiktok",), "import_only": True, "title": "Turn off Age 18 and older",
     "where": "TikTok", "why": "TikTok blocks those videos from being posted anywhere else."},
    {"id": "fb_page", "networks": ("facebook",), "title": "Get a Facebook Page",
     "where": "Facebook", "why": "Videos can only be posted to a Page, not to a personal profile."},
    {"id": "ig_professional", "networks": ("instagram",), "title": "Switch Instagram to Professional",
     "where": "Instagram", "why": "Instagram only lets Professional accounts connect."},
    {"id": "ig_messages", "networks": ("instagram",), "title": "Allow access to messages",
     "where": "Instagram", "why": "Without it, your link never reaches the person who commented."},
    {"id": "fb_messages", "networks": ("facebook",), "title": "Let people message your Page",
     "where": "Facebook", "why": "Without it, your Page cannot send your link."},
    {"id": "fb_ig_link", "networks": ("facebook", "instagram"), "all": True, "title": "Link Facebook and Instagram",
     "where": "Facebook", "why": "So your messages can have buttons."},
    {"id": "yt_channel", "networks": ("youtube",), "title": "Create a YouTube channel",
     "where": "YouTube", "why": "Your videos need a channel to be posted to."},
    {"id": "amazon_store_id", "networks": NETWORKS, "optional": True, "title": "Add your Amazon Store ID",
     "where": "Amazon Associates", "why": "So Amazon pays you when someone buys from your link."},
    {"id": "amazon_sites", "networks": NETWORKS, "optional": True, "title": "List your social accounts on Amazon",
     "where": "Amazon Associates", "why": "Amazon wants to know every place where your links appear."},
)


def share_key(user_id: str) -> str:
    return f"cutsell:v1:share:{_scope(user_id)}"


def _empty() -> dict[str, Any]:
    return {"store_id": None, "word": None, "networks": [], "steps_done": [], "products": {}, "messages": None}


def load(user_id: str, *, client=None) -> dict[str, Any]:
    raw = _redis_client(client).get(share_key(user_id))
    data = _empty()
    if raw:
        data.update({k: v for k, v in json.loads(raw).items() if k in data})
    return data


def _update(user_id: str, change: Callable[[dict], Any], *, client=None) -> dict[str, Any]:
    from redis.exceptions import WatchError
    target, key = _redis_client(client), share_key(user_id)
    for _ in range(20):
        with target.pipeline() as pipe:
            try:
                pipe.watch(key)
                raw = pipe.get(key)
                data = _empty()
                if raw:
                    data.update({k: v for k, v in json.loads(raw).items() if k in data})
                change(data)
                pipe.multi()
                pipe.set(key, json.dumps(data, ensure_ascii=False))
                pipe.execute()
                return data
            except WatchError:
                continue
    raise RuntimeError("links are busy, try again")


# ------------------------------------------------------------------------------------------------ what she types


def clean_store_id(value: str | None) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text.startswith("onamz"):
        raise ValueError("That is your Amazon Influencer ID. Use your Associates Store ID, like yourname-20.")
    if not _STORE_ID.match(text):
        raise ValueError("Your Store ID looks like yourname-20.")
    return text


def _url(value: str) -> Any:
    text = str(value or "").strip()
    if not text or len(text) > 2000 or re.search(r"\s", text):
        raise ValueError("Paste the whole link.")
    parsed = urlparse(text if "://" in text else "https://" + text)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or "." not in host or parsed.username or parsed.password:
        raise ValueError("Paste the whole link.")
    return parsed


def amazon_asin(value: str) -> str:
    """The product code of an amazon.com link. Her tag, or anyone else's, in the pasted link is ignored."""
    parsed = _url(value)
    host = parsed.hostname.lower()
    if host in ("amzn.to", "a.co", "amzn.com") and not _ASIN.search(parsed.path):
        raise ValueError("Open that short link and paste the long one from Amazon.")
    if host not in ("amazon.com", "www.amazon.com", "m.amazon.com", "smile.amazon.com", "amzn.com"):
        raise ValueError("That is not an amazon.com link.")
    found = _ASIN.search(parsed.path)
    if not found:   # sponsored results wrap the real address: /sspa/click?...&url=%2FName%2Fdp%2FB0...
        found = _ASIN.search(unquote((parse_qs(parsed.query).get("url") or [""])[0]))
    if not found:
        raise ValueError("Open the product on Amazon and paste that link.")
    return found.group(1).upper()


def tiktok_link(value: str) -> str:
    parsed = _url(value)
    host = parsed.hostname.lower()
    if host != "tiktok.com" and not host.endswith(".tiktok.com"):
        raise ValueError("That is not a TikTok link.")
    return parsed.geturl()


def custom_link(value: str) -> str:
    return _url(value)._replace(scheme="https").geturl()


def clean_word(value: str | None) -> str | None:
    text = normalize(value)
    if not text:
        return None
    if not re.fullmatch(r"[a-z0-9ñ]{2,%d}" % MAX_WORD, text):
        raise ValueError(f"Use one word, up to {MAX_WORD} letters.")
    return text


def suggest_word(product_name: str) -> str:
    """'Hydrating Facial Cleanser 16 oz' -> 'cleanser'. The last noun-like word of the name; LINK if there is none."""
    words = [w for w in re.findall(r"[a-z]+", normalize(re.split(r"[,|(\-–]", str(product_name or ""))[0]))
             if 3 <= len(w) <= MAX_WORD and w not in _SKIP]
    return words[-1] if words else ALWAYS


# ------------------------------------------------------------------------------------------------ writes


def set_settings(user_id: str, *, client=None, **values) -> dict:
    clean: dict[str, Any] = {}
    if "store_id" in values:
        clean["store_id"] = clean_store_id(values["store_id"])
    if "word" in values:
        clean["word"] = clean_word(values["word"])
    if "networks" in values:
        clean["networks"] = [n for n in NETWORKS if n in set(values["networks"] or ())]
    if "steps_done" in values:
        known = {s["id"] for s in GUIDE}
        clean["steps_done"] = [s for s in dict.fromkeys(values["steps_done"] or ()) if s in known]
    if "messages" in values:
        texts = [re.sub(r"[ \t]+", " ", str(m or "")).strip()[:200] for m in values["messages"] or ()]
        if texts and (len(texts) != len(DEFAULT_MESSAGES) or not all(texts)):
            raise ValueError(f"Fill in the {len(DEFAULT_MESSAGES)} messages.")
        clean["messages"] = texts or None
    return _update(user_id, lambda data: data.update(clean), client=client)


def set_product(user_id: str, product_id: str, *, client=None, **values) -> dict:
    """Only what is given changes. An empty link removes it."""
    clean: dict[str, Any] = {}
    if "amazon" in values:
        clean["asin"] = amazon_asin(values["amazon"]) if str(values["amazon"] or "").strip() else None
    if "tiktok" in values:
        clean["tiktok"] = tiktok_link(values["tiktok"]) if str(values["tiktok"] or "").strip() else None
    if "custom" in values:
        clean["custom"] = custom_link(values["custom"]) if str(values["custom"] or "").strip() else None
    if "word" in values:
        clean["word"] = clean_word(values["word"])
    if "off" in values:
        clean["off"] = [k for k in LINKS if k in set(values["off"] or ())]
    data = _update(user_id, lambda d: d["products"].setdefault(product_id, {}).update(clean), client=client)
    return data["products"][product_id]


# ------------------------------------------------------------------------------------------------ reads


def word_for(data: dict, product_id: str | None, product_name: str = "") -> str:
    entry = data["products"].get(product_id or "") or {}
    return entry.get("word") or data.get("word") or suggest_word(product_name)


def links_for(data: dict, product_id: str | None) -> dict[str, str]:
    """The links that can really be sent for this product. No Store ID -> no Amazon link."""
    off = set((data["products"].get(product_id or "") or {}).get("off") or ())
    found = {k: _real_link(data, product_id or "", k) for k in LINKS if k not in off}
    return {k: url for k, url in found.items() if url}


def _real_link(data: dict, product_id: str, kind: str) -> str | None:
    """Where a link goes NOW, also when she stopped sending it: links already in someone's messages keep working."""
    entry = data["products"].get(product_id) or {}
    if kind == "amazon":
        if not entry.get("asin") or not data.get("store_id"):
            return None
        return f"https://www.amazon.com/dp/{entry['asin']}?tag={data['store_id']}"
    return entry.get(kind)


# CutSell's own short links (cutsell.ai/l/...). The code points to the PRODUCT, not to an address: when she corrects
# the product, the links already sent follow. Only a number of taps a day is kept, nothing about who tapped.
# NEVER for Amazon: its rules (Commission Statement 2(e)) take the commission away when a link passes through another
# site by itself. The Amazon link is always amazon.com with her Store ID, so its taps are not counted here.


def go_key(code: str) -> str:
    return f"cutsell:v1:go:{code}"


def taps_key(user_id: str) -> str:
    return f"cutsell:v1:go_taps:{_scope(user_id)}"


def short_links(user_id: str, product_id: str, base: str, *, client=None) -> dict[str, str]:
    """{kind: short link} for the links that are on. A code is made once per product and kind."""
    target = _redis_client(client)

    def change(data):
        entry = data["products"].setdefault(product_id, {})
        codes = entry.setdefault("go", {})
        for kind in links_for(data, product_id):
            if kind != "amazon":
                codes.setdefault(kind, secrets.token_urlsafe(8))

    data = _update(user_id, change, client=client)
    codes = data["products"][product_id]["go"]
    out = {}
    for kind, url in links_for(data, product_id).items():
        if kind == "amazon":
            out[kind] = url
            continue
        target.set(go_key(codes[kind]), json.dumps({"user_id": user_id, "product_id": product_id, "kind": kind}))
        out[kind] = f"{base.rstrip('/')}/l/{codes[kind]}"
    return out


def follow(code: str, *, client=None, today: str | None = None) -> str | None:
    """The address behind a short link, counting the tap. None when it no longer exists."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,16}", str(code or "")):
        return None
    target = _redis_client(client)
    raw = target.get(go_key(code))
    if not raw:
        return None
    ref = json.loads(raw)
    url = _real_link(load(ref["user_id"], client=client), ref["product_id"], ref["kind"])
    if url:
        day = today or datetime.now(timezone.utc).date().isoformat()
        target.hincrby(taps_key(ref["user_id"]), f"{ref['product_id']}|{ref['kind']}|{day}", 1)
    return url


def taps(user_id: str, *, client=None) -> dict[str, int]:
    """Taps by product."""
    out: dict[str, int] = {}
    for field, count in _redis_client(client).hgetall(taps_key(user_id)).items():
        product_id = (field.decode() if isinstance(field, bytes) else field).split("|")[0]
        out[product_id] = out.get(product_id, 0) + int(count)
    return out


def account_keys(user_id: str, *, client=None) -> list[str]:
    """Everything stored here for one creator, for account deletion."""
    codes = [c for p in load(user_id, client=client)["products"].values() for c in (p.get("go") or {}).values()]
    return [share_key(user_id), taps_key(user_id)] + [go_key(c) for c in codes]


def asks_for_link(comment: str, word: str) -> bool:
    """True when the comment has her word, or LINK, as a whole word ('Toner please!!' yes, 'stoner' no)."""
    said = set(re.findall(r"[a-z0-9ñ]+", normalize(comment)))
    return bool(said & {ALWAYS, word})


def pick_version(comment_id: str, last: int | None, count: int = len(DEFAULT_MESSAGES)) -> int:
    """One of the versions, always the same for the same comment, and never the one sent just before."""
    seed = int(hashlib.sha256(str(comment_id).encode()).hexdigest()[:8], 16)
    if last is None or not 0 <= last < count or count < 2:
        return seed % count
    return (last + 1 + seed % (count - 1)) % count


def _fill(text: str, name: str, product: str) -> str:
    # Plain replacement, not str.format: whatever a stranger has as a name can never act as a template.
    parts = re.split(r"(\{name\}|\{product\})", text)
    return "".join(name if p == "{name}" else product if p == "{product}" else p for p in parts)


def build_message(data: dict, product_id: str, *, product_name: str, commenter: str, version: int,
                  links: dict[str, str] | None = None) -> dict | None:
    """The message for one comment, or None when there is no link to send (she is told; nothing empty goes out)."""
    links = links_for(data, product_id) if links is None else links   # `links`: her short links
    if not links:
        return None
    texts = data.get("messages") or DEFAULT_MESSAGES
    name = re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", "", str(commenter or ""))).strip()[:30] or "there"
    product = re.sub(r"\s+", " ", str(product_name or "")).strip()[:60] or "product"
    greeting = _fill(texts[version % len(texts)], name, product)
    buttons = [{"title": LABELS[k][:MAX_BUTTON], "url": url} for k, url in links.items()]
    plain = "\n".join([greeting] + [f"{b['title']}: {b['url']}" for b in buttons] + [DISCLOSURE])
    return {"version": version % len(texts), "greeting": greeting, "buttons": buttons, "disclosure": DISCLOSURE,
            "plain": plain}


def guide(networks: list[str], done: list[str] | None = None, *, import_videos: bool = False) -> list[dict]:
    """Every step she needs for the networks she picked, and only those."""
    chosen, done = {n for n in networks if n in NETWORKS}, set(done or ())
    out = []
    for step in GUIDE:
        wanted = set(step["networks"])
        if not (wanted <= chosen if step.get("all") else wanted & chosen):
            continue
        if step.get("import_only") and not import_videos:
            continue
        out.append({"id": step["id"], "title": step["title"], "where": step["where"], "why": step["why"],
                    "optional": bool(step.get("optional")), "done": step["id"] in done})
    return out
