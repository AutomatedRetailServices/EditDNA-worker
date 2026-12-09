"""Image-generation price/quality test (PO OK 9 Dec 2026, budget < US$0.50, hard stop at US$0.60).

Puts the PO's product (four Christmas pillows, a public listing photo) into three scenes with Google Nano Banana
and OpenAI gpt-image (low and medium quality), and writes every image + what it cost. The API keys come from the
workflow's secrets as environment variables and are never printed. Results are encrypted to the session's public key
before they leave the runner (the repo is public).
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
SOURCE_URL = "https://m.media-amazon.com/images/I/81asarRw30L._AC_SL1500_.jpg"
BUDGET_STOP = float(os.environ.get("IMGTEST_BUDGET", "0.60"))

KEEP = ("Use these exact four pillows from the reference photo: a red-and-green tartan pillow, a navy velvet pillow "
        "with a small embroidered teddy bear, a forest-green velvet pillow with a small embroidered teddy bear, and a "
        "navy-and-green tartan pillow. Keep them exactly as they are: same fabrics, colours, sizes, tartan patterns and "
        "the same embroidered bears. Do not add any logo, brand name or text anywhere. Photorealistic, high-end "
        "interior photography, vertical 2:3 framing.")
SCENES = {
    "library": "A classic American living room library at evening: dark wood bookshelves, a stone fireplace with a "
               "fire, a decorated Christmas tree with warm lights, the four pillows on a brown leather chesterfield "
               "sofa with a tartan throw. Warm, cozy, timeless preppy style.",
    "bedroom": "A cozy traditional bedroom on a snowy Christmas morning: dark wood headboard, crisp white bedding, a "
               "pine garland with red berries, soft window light; the four pillows arranged on the bed.",
    "studio": "A clean product photo: the four pillows stacked and leaning together on a warm beige studio backdrop, "
              "soft natural shadow, a few pine branches and red berries at the base. Nothing else.",
}

# Per-image prices for Nano Banana (Google Gemini API price page, stored copy 27 Oct 2026); OpenAI bills by token.
GEMINI_MODELS = [("gemini-nano-banana-2.1", 0.0336), ("gemini-3.1-flash-lite-image", 0.0336),
                 ("gemini-3.1-flash-image", 0.067)]
# USD per million tokens (invideo price summary, Aug 2026). Tried in order; a model the project cannot use answers
# 403/404 and is not charged (run 1: no access to gpt-image-2).
OPENAI_MODELS = {"gpt-image-2": {"text_in": 5.0, "image_in": 8.0, "image_out": 30.0},
                 "gpt-image-1.5": {"text_in": 5.0, "image_in": 8.0, "image_out": 32.0},
                 "gpt-image-1-mini": {"text_in": 2.0, "image_in": 2.5, "image_out": 8.0}}
ONLY = os.environ.get("IMGTEST_ONLY", "")          # "openai" = run 2 (Google already done in run 1)

spent = 0.0
results: list[dict] = []


def note(**row):
    results.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "file"}), flush=True)


def fetch_source() -> bytes:
    r = requests.get(SOURCE_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    (OUT / "source.jpg").write_bytes(r.content)
    return r.content


def gemini(scene: str, prompt: str, photo: bytes, state: dict) -> None:
    global spent
    key = os.environ.get("GEMINI_API_KEY", "")
    for model, price in GEMINI_MODELS:
        if state.get("model") and state["model"] != model:
            continue
        body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg",
                                                         "data": base64.b64encode(photo).decode()}},
                                        {"text": f"{KEEP} {prompt}"}]}],
                "generationConfig": {"responseModalities": ["IMAGE"]}}
        t = time.time()
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          headers={"x-goog-api-key": key, "content-type": "application/json"}, json=body, timeout=180)
        seconds = round(time.time() - t, 1)
        if r.status_code == 404:
            note(provider="google", model=model, scene=scene, status="model not found (not charged)")
            continue
        if r.status_code != 200:
            note(provider="google", model=model, scene=scene, status=f"http {r.status_code}",
                 error=r.text[:300], seconds=seconds)
            return
        state["model"] = model
        data = r.json()
        parts = [p for c in data.get("candidates", []) for p in c.get("content", {}).get("parts", [])]
        image = next((p.get("inlineData") or p.get("inline_data") for p in parts
                      if (p.get("inlineData") or p.get("inline_data"))), None)
        spent += price
        if not image:
            note(provider="google", model=model, scene=scene, status="no image", usd=price, seconds=seconds,
                 usage=data.get("usageMetadata"))
            return
        name = f"google_{scene}.png"
        (OUT / name).write_bytes(base64.b64decode(image["data"]))
        note(provider="google", model=model, scene=scene, status="ok", usd=price, seconds=seconds, file=name,
             usage=data.get("usageMetadata"))
        return


def openai_image(scene: str, prompt: str, photo: bytes, quality: str, state: dict) -> None:
    global spent
    for model, price in OPENAI_MODELS.items():
        if state.get("openai") and state["openai"] != model:
            continue
        if model in state.get("openai_denied", ()):
            continue
        t = time.time()
        r = requests.post("https://api.openai.com/v1/images/edits",
                          headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"},
                          files={"image[]": ("pillows.jpg", photo, "image/jpeg")},
                          data={"model": model, "prompt": f"{KEEP} {prompt}", "quality": quality,
                                "size": "1024x1536", "n": "1"}, timeout=240)
        seconds = round(time.time() - t, 1)
        if r.status_code in (403, 404):
            state.setdefault("openai_denied", set()).add(model)
            note(provider="openai", model=model, quality=quality, scene=scene, status=f"no access (http {r.status_code}, not charged)")
            continue
        if r.status_code != 200:
            note(provider="openai", model=model, quality=quality, scene=scene, status=f"http {r.status_code}",
                 error=r.text[:300], seconds=seconds)
            return
        state["openai"] = model
        data = r.json()
        usage = data.get("usage") or {}
        details = usage.get("input_tokens_details") or {}
        usd = ((details.get("text_tokens") or 0) * price["text_in"]
               + (details.get("image_tokens") or 0) * price["image_in"]
               + (usage.get("output_tokens") or 0) * price["image_out"]) / 1e6
        spent += usd
        name = f"openai_{quality}_{scene}.png"
        (OUT / name).write_bytes(base64.b64decode(data["data"][0]["b64_json"]))
        note(provider="openai", model=model, quality=quality, scene=scene, status="ok", usd=round(usd, 5),
             seconds=seconds, file=name, usage=usage)
        return


def main() -> None:
    photo = fetch_source()
    state: dict = {}
    for scene, prompt in SCENES.items():
        jobs = [] if ONLY == "openai" else [lambda: gemini(scene, prompt, photo, state)]
        jobs += [lambda: openai_image(scene, prompt, photo, "low", state),
                 lambda: openai_image(scene, prompt, photo, "medium", state)]
        for job in jobs:
            if spent >= BUDGET_STOP:
                note(status="budget stop", spent=round(spent, 4))
                break
            try:
                job()
            except Exception as exc:   # one failure never stops the test
                note(status="error", error=f"{type(exc).__name__}: {str(exc)[:200]}")
    (OUT / "results.json").write_text(json.dumps({"spent_usd_estimate": round(spent, 4), "rows": results}, indent=2))
    print(f"spent ~US${spent:.4f}")


if __name__ == "__main__":
    main()
