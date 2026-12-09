"""Can CutSell read a product's photos, name and price from an Amazon link? (PO 9 Dec 2026). Free: no API.
Prints what it found; the photos leave the runner encrypted (public repo)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import requests

URL = sys.argv[1]
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
OUT.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
                         "Version/18.0 Mobile/15E148 Safari/604.1",
           "Accept-Language": "en-US,en;q=0.9", "Accept": "text/html,application/xhtml+xml"}

asin = (re.search(r"/dp/([A-Z0-9]{10})", URL) or re.search(r"/gp/product/([A-Z0-9]{10})", URL))
clean = f"https://www.amazon.com/dp/{asin.group(1)}" if asin else URL
r = requests.get(clean, headers=HEADERS, timeout=30)
html = r.text
report = {"asin": asin.group(1) if asin else None, "http": r.status_code, "bytes": len(html),
          "blocked": bool(re.search(r"captcha|Robot Check|api-services-support@amazon.com", html, re.I))}
title = re.search(r'<span[^>]*id="productTitle"[^>]*>\s*(.*?)\s*</span>', html, re.S) \
    or re.search(r'<meta name="title" content="([^"]+)"', html)
report["title"] = re.sub(r"\s+", " ", title.group(1)).strip()[:200] if title else None
price = re.search(r'<span class="a-offscreen">\s*(\$[\d,.]+)\s*</span>', html)
report["price"] = price.group(1) if price else None
images: list[str] = []
for m in re.finditer(r'"hiRes":"(https://[^"]+)"', html):
    images.append(m.group(1))
for m in re.finditer(r'"large":"(https://[^"]+)"', html):
    images.append(m.group(1))
dyn = re.search(r'data-a-dynamic-image="([^"]+)"', html)
if dyn:
    images += list(json.loads(dyn.group(1).replace("&quot;", '"')).keys())
og = re.search(r'<meta property="og:image" content="([^"]+)"', html)
if og:
    images.append(og.group(1))
seen, unique = set(), []
for u in images:
    key = re.sub(r"\._[^.]+_\.", ".", u)
    if key not in seen:
        seen.add(key)
        unique.append(u)
report["images_found"] = len(unique)
report["images"] = unique[:8]
for i, u in enumerate(unique[:6]):
    try:
        img = requests.get(u, headers=HEADERS, timeout=30)
        (OUT / f"amazon_{i + 1}.jpg").write_bytes(img.content)
    except Exception as exc:  # noqa: BLE001
        report.setdefault("download_errors", []).append(str(exc)[:120])
(OUT / "amazon.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=2))
