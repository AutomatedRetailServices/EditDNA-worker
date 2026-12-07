"""Mi kit (PO 5 Dec 2026, "como los usuarios hacen folders en Claude con letras, transiciones, FX"): each creator's
own style kit, the folder creators keep for Claude Code, kept by CutSell so every video comes out with her brand.

  files    her fonts, sounds, music, logo, stickers, colour filters (.cube) and transitions (a video with
           transparency); uploaded to HER folder in storage, each with her "I have the right to use this file"
           and the time she ticked it. Never shared between users.
  rules    her rules in words ("yellow captions, whoosh on every cut, logo at the end"), given to Selly with every
           Match request.
  styles   recipes she saved ("save as my style" after a Match she liked): the next video takes it in one tap.

Stored like the posting plan (one JSON per user in Redis, compare-and-set). Removing a file from her kit only
unlinks it: the stored object is not deleted here (deleting stored media needs the PO's OK).
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

MAX_FILES = 60
MAX_STYLES = 20
MAX_RULES = 600
MAX_NAME = 40

#: kind -> (allowed extensions, max bytes, content types)
KINDS: dict[str, tuple] = {
    "font": ((".ttf", ".otf"), 5_000_000, ("font/ttf", "font/otf", "application/x-font-ttf", "application/octet-stream")),
    "sound": ((".m4a", ".mp3", ".wav", ".aac"), 10_000_000, ("audio/mp4", "audio/x-m4a", "audio/mpeg", "audio/wav", "audio/x-wav", "audio/aac")),
    "music": ((".m4a", ".mp3", ".wav", ".aac"), 30_000_000, ("audio/mp4", "audio/x-m4a", "audio/mpeg", "audio/wav", "audio/x-wav", "audio/aac")),
    "logo": ((".png", ".jpg", ".jpeg"), 10_000_000, ("image/png", "image/jpeg")),
    "sticker": ((".png", ".jpg", ".jpeg"), 10_000_000, ("image/png", "image/jpeg")),
    "filter": ((".cube",), 3_000_000, ("application/octet-stream", "text/plain")),
    "transition": ((".mov", ".mp4", ".webm"), 50_000_000, ("video/quicktime", "video/mp4", "video/webm")),
}


def _scope(value: str) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()[:20]


def kit_key(user_id: str) -> str:
    return f"cutsell:v1:kit:{_scope(user_id)}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empty() -> dict:
    return {"rules": "", "styles": [], "files": [], "products": {}}


def _client(client=None):
    from .project_store import _redis_client
    return _redis_client(client)


def load(user_id: str, *, client=None) -> dict:
    raw = _client(client).get(kit_key(user_id))
    data = json.loads(raw) if raw else {}
    base = _empty()
    base.update({k: v for k, v in data.items() if k in base})
    return base


def update(user_id: str, change: Callable[[dict], Any], *, client=None):
    r = _client(client)
    key = kit_key(user_id)
    from redis.exceptions import WatchError
    for _ in range(20):
        with r.pipeline() as pipe:
            try:
                pipe.watch(key)
                raw = pipe.get(key)
                data = _empty()
                if raw:
                    data.update({k: v for k, v in json.loads(raw).items() if k in data})
                result = change(data)
                pipe.multi()
                pipe.set(key, json.dumps(data, ensure_ascii=False))
                pipe.execute()
                return data if result is None else result
            except WatchError:
                continue
    raise RuntimeError("kit update conflict")


def _name(value: str, fallback: str) -> str:
    text = re.sub(r"[\x00-\x1f]", "", re.sub(r"\s+", " ", str(value or ""))).strip()[:MAX_NAME]
    return text or fallback


def kit_prefix(user_id: str) -> str:
    from .uploads import _scope_hash, upload_prefix
    return f"{upload_prefix()}{_scope_hash(user_id)}/kit/"


def check_upload(kind: str, file_name: str, size_bytes: int, rights_confirmed: bool) -> str:
    """-> the file's extension. Raises ValueError with a plain reason."""
    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    if rights_confirmed is not True:
        raise ValueError("rights_confirmation_required")
    ext = Path(str(file_name or "")).suffix.lower()
    allowed, max_bytes, _types = KINDS[kind]
    if ext not in allowed:
        raise ValueError(f"a {kind} must be one of " + ", ".join(allowed))
    if not 0 < int(size_bytes) <= max_bytes:
        raise ValueError(f"a {kind} can be at most {max_bytes // 1_000_000} MB")
    return ext


def new_object_key(user_id: str, kind: str, ext: str) -> str:
    return f"{kit_prefix(user_id)}{kind}/{uuid.uuid4().hex}{ext}"


def presign_upload(user_id: str, *, kind: str, file_name: str, content_type: str, size_bytes: int,
                   rights_confirmed: bool, client=None) -> dict:
    """A short-lived direct upload into HER kit folder (the app uses it; it is never shown to her)."""
    from .config import load_runtime_config
    from .uploads import sign_direct_upload
    ext = check_upload(kind, file_name, size_bytes, rights_confirmed)
    allowed_types = KINDS[kind][2]
    ctype = str(content_type or "").lower()
    if ctype not in allowed_types:
        ctype = allowed_types[0]
    config = load_runtime_config()
    if not config.s3_bucket:
        raise RuntimeError("storage is not configured")
    if client is None:
        import boto3
        client = boto3.client("s3", region_name=config.aws_region or "auto")
    key = new_object_key(user_id, kind, ext)
    signed = sign_direct_upload(client, bucket=config.s3_bucket, key=key, content_type=ctype,
                                size_bytes=int(size_bytes), expires_in=900)
    return {**signed, "uri": f"s3://{config.s3_bucket}/{key}", "content_type": ctype}


def check_uri(user_id: str, kind: str, uri: str) -> tuple[str, str]:
    """Her kit file's own storage (never another user's, never outside the kit folder)."""
    from .storage import parse_s3_uri
    from .storage_routing import is_readable_bucket
    from .config import load_runtime_config
    bucket, key = parse_s3_uri(uri)
    if not is_readable_bucket(bucket, load_runtime_config().s3_bucket or ""):
        raise ValueError("kit file bucket is not allowed")
    if not key.startswith(f"{kit_prefix(user_id)}{kind}/") or ".." in key:
        raise ValueError("kit file is outside her kit")
    if Path(key).suffix.lower() not in KINDS[kind][0]:
        raise ValueError("kit file type does not match its kind")
    return bucket, key


def add_file(user_id: str, *, kind: str, uri: str, name: str, size_bytes: int, rights_confirmed: bool,
             client=None) -> dict:
    check_upload(kind, uri, size_bytes, rights_confirmed)
    check_uri(user_id, kind, uri)
    item = {"file_id": f"kit_{uuid.uuid4().hex[:16]}", "kind": kind, "name": _name(name, kind.title()),
            "uri": uri, "size": int(size_bytes), "rights_at": _now(), "created_at": _now()}

    def change(data):
        if len(data["files"]) >= MAX_FILES:
            raise ValueError(f"at most {MAX_FILES} files in your kit")
        data["files"].append(item)
    update(user_id, change, client=client)
    return item


def remove_file(user_id: str, file_id: str, *, client=None) -> None:
    def change(data):
        kept = [f for f in data["files"] if f.get("file_id") != file_id]
        if len(kept) == len(data["files"]):
            raise KeyError("kit file not found")
        data["files"] = kept
    update(user_id, change, client=client)


def set_rules(user_id: str, rules: str, *, client=None) -> str:
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", "", str(rules or "")).strip()[:MAX_RULES]

    def change(data):
        data["rules"] = text
    update(user_id, change, client=client)
    return text


def save_style(user_id: str, *, name: str, recipe: dict, client=None) -> dict:
    from .reference_style import validate_recipe
    clean = validate_recipe(recipe)
    clean.pop("hook", None)          # a hook belongs to one video's topic, never to a style
    item = {"style_id": f"style_{uuid.uuid4().hex[:12]}", "name": _name(name, "My style"), "recipe": clean,
            "created_at": _now()}

    def change(data):
        if len(data["styles"]) >= MAX_STYLES:
            raise ValueError(f"at most {MAX_STYLES} saved styles")
        data["styles"].append(item)
    update(user_id, change, client=client)
    return item


MAX_PRODUCTS = 200


def set_product(user_id: str, product_key: str, *, name: str = "", price: str = "", benefit: str = "",
                client=None) -> dict:
    """Auto-anuncio (PO 6 Dec, Figma 3202:198): Selly's 3 questions about one product, kept in her kit so she
    is asked only once per product. Her own words: the only numbers a card may show besides what she says."""
    key = re.sub(r"[^A-Za-z0-9_.:-]", "", str(product_key or ""))[:80]
    if not key:
        raise ValueError("product_key is required")
    clean = lambda v, n: re.sub(r"[\x00-\x1f]", "", str(v or "")).strip()[:n]   # noqa: E731
    item = {"name": clean(name, 120), "price": clean(price, 20), "benefit": clean(benefit, 120), "updated_at": _now()}
    if not item["name"]:
        raise ValueError("the product needs a name")

    def change(data):
        products = dict(data.get("products") or {})
        if key not in products and len(products) >= MAX_PRODUCTS:
            raise ValueError(f"at most {MAX_PRODUCTS} products")
        products[key] = item
        data["products"] = products
    update(user_id, change, client=client)
    return item


def remove_style(user_id: str, style_id: str, *, client=None) -> None:
    def change(data):
        kept = [s for s in data["styles"] if s.get("style_id") != style_id]
        if len(kept) == len(data["styles"]):
            raise KeyError("style not found")
        data["styles"] = kept
    update(user_id, change, client=client)


def for_claude(kit: dict) -> dict:
    """What Selly reads about her kit: rules, style names, file names and kinds (never links)."""
    return {"rules": kit.get("rules") or "",
            "styles": [{"style_id": s["style_id"], "name": s["name"]} for s in kit.get("styles") or []],
            "files": [{"file_id": f["file_id"], "kind": f["kind"], "name": f["name"]} for f in kit.get("files") or []]}


def check_font_file(path: str) -> str:
    """A real TrueType / OpenType font (opened by the font engine, not only named so) -> its family name."""
    from PIL import ImageFont
    try:
        family = ImageFont.truetype(str(path), 40).getname()[0]
    except Exception:
        raise ValueError("this font file cannot be read") from None
    family = " ".join(str(family or "").split())
    if not family or any(c in family for c in ",{}\\\n"):
        raise ValueError("this font has no usable name")
    return family[:80]


def parse_cube(text: str) -> tuple[int, list]:
    """A .cube colour filter: (size, rows). Strict: LUT_3D_SIZE 2..65, size^3 rows of 3 numbers 0..1-ish."""
    size, rows = 0, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if upper.startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE", "LUT_3D_INPUT_RANGE")):
            if upper.startswith("LUT_1D_SIZE"):
                raise ValueError("only 3D colour filters are supported")
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError("a colour filter row must have 3 numbers")
        values = [float(p) for p in parts]
        if not all(-0.5 <= v <= 1.5 for v in values):
            raise ValueError("colour filter values out of range")
        rows.append(values)
    if not 2 <= size <= 65 or len(rows) != size ** 3:
        raise ValueError("not a valid 3D colour filter")
    return size, rows
