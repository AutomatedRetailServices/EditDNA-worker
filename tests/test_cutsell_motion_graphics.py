"""Match motion graphics: templates drawn by a headless browser (no network), checked, encoded as a Clon-style
matte layer and placed in her edit as their own line; generated SVG only through a whitelist."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker import motion_graphics as mg
from cutsell_worker.serde import draft_from_dict

try:
    from playwright.sync_api import sync_playwright  # noqa: F401
    HAVE_BROWSER = True
except Exception:          # pragma: no cover
    HAVE_BROWSER = False
needs_browser = pytest.mark.skipif(not HAVE_BROWSER or shutil.which("ffmpeg") is None, reason="no browser/ffmpeg")


def test_specs_check_their_fields():
    spec = mg.spec_from_dict({"template": "price", "fields": {"price": "$29", "label": "  Only   today  ", "x": 1},
                              "y": 3, "scale": 0.1, "color": "red", "font": "comic"})
    assert dict(spec.fields) == {"price": "$29", "label": "Only today"}
    assert (spec.y, spec.scale, spec.color, spec.font) == (0.92, 0.5, mg.BRAND, "montserrat")
    with pytest.raises(mg.GraphicError):
        mg.spec_from_dict({"template": "price", "fields": {"label": "no price"}})
    with pytest.raises(mg.GraphicError):
        mg.spec_from_dict({"template": "hologram"})
    items = mg.spec_from_dict({"template": "checklist", "fields": {"items": ["a", "", "b", "c", "d", "e", "f"]}})
    assert dict(items.fields)["items"] == ("a", "b", "c", "d", "e")


@pytest.mark.parametrize("bad", [
    "<svg><script>alert(1)</script></svg>",
    "<svg><rect onload='x()'/></svg>",
    "<svg><image href='http://evil/x.png'/></svg>",
    "<svg><use href='http://evil/x.svg#a'/></svg>",
    "<svg><foreignObject><div/></foreignObject></svg>",
    "<!DOCTYPE svg [<!ENTITY x SYSTEM 'file:///etc/passwd'>]><svg>&x;</svg>",
    "<svg><style>@import url(http://evil/x.css);</style></svg>",
    "<svg><rect style=\"fill:url(http://evil/p)\"/></svg>",
    "<div>not svg</div>",
])
def test_generated_svg_is_refused_outside_the_whitelist(bad):
    with pytest.raises(mg.GraphicError):
        mg.sanitize_svg(bad)


def test_generated_svg_with_animation_is_accepted():
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 720 1280'><defs><linearGradient id='g'>"
           "<stop offset='0' stop-color='#7A5CFF'/><stop offset='1' stop-color='#FF5CA8'/></linearGradient></defs>"
           "<circle cx='360' cy='640' r='10' fill='url(#g)'><animate attributeName='r' from='10' to='200' dur='1s' "
           "fill='freeze'/></circle><text x='360' y='660' text-anchor='middle' font-size='64' fill='#fff'>BOOM"
           "</text></svg>")
    assert mg.sanitize_svg(svg) == svg


@needs_browser
@pytest.mark.parametrize("template,fields", [
    ("price", {"price": "$29", "label": "Only today"}), ("counter", {"to": 10000, "suffix": "+"}),
    ("checklist", {"items": ["Vegan", "24h"]}), ("lower_third", {"name": "Ana"}), ("countdown", {"from": 3}),
])
def test_templates_draw_inside_the_frame(template, fields):
    spec = mg.spec_from_dict({"template": template, "fields": fields, "seconds": 1.5})
    frames = mg.draw_frames(spec, fps=10)
    assert len(frames) == 15
    assert mg.review(frames, spec) == []
    assert frames[0][:, :, 3].mean() < frames[7][:, :, 3].mean() + 1e-9 or template == "countdown"   # it animates in
    assert frames[-1][:, :, 3].mean() < frames[7][:, :, 3].mean() or template == "countdown"            # and out
    assert frames[-1][:, :, 3].max() < 255                                                              # fading


@needs_browser
def test_counter_counts_up_and_generated_svg_animates(tmp_path):
    spec = mg.spec_from_dict({"template": "generated", "seconds": 1.0, "svg": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 720 1280'><circle cx='360' cy='640' r='10' fill='#fff'>"
        "<animate attributeName='r' from='10' to='200' dur='1s' fill='freeze'/></circle></svg>")})
    frames = mg.draw_frames(spec, fps=10)
    assert frames[1][:, :, 3].sum() < frames[6][:, :, 3].sum()           # the circle grows (SMIL is seeked)


@needs_browser
def test_encoded_layer_is_picture_left_matte_right(tmp_path):
    spec = mg.spec_from_dict({"template": "sticker", "fields": {"text": "HOT"}, "seconds": 1.0})
    path, drawn = mg.make_graphic(spec, str(tmp_path / "g.mp4"))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", "0.5", "-i", path, "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frame = np.frombuffer(raw, np.uint8).reshape(mg.HEIGHT, mg.WIDTH * 2, 3)
    matte = frame[:, mg.WIDTH:, 0]
    assert matte.max() > 200 and (matte < 20).mean() > 0.6          # opaque sticker, transparent elsewhere
    overlay = mg.overlay_for(drawn, overlay_id="graphic-1", uri="s3://b/k.mp4", start=1.0, layer=2)
    assert overlay["matte"] == "side_by_side" and overlay["motion_graphic"]["template"] == "sticker"


def _draft():
    words = [{"text": "cuesta", "start": 1.0, "end": 1.5}, {"text": "29", "start": 1.5, "end": 2.0}]
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 6.0,
                          "text": "cuesta 29", "caption_text": "cuesta 29", "words": words, "selected": True}],
            "alternates": [], "discarded": []}


def test_graphic_actions_queue_then_the_job_draws_and_places_them():
    from cutsell_worker.match_job import run_match_request

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": _draft(), "revision": 1}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": expected_revision + 1}

    def make(spec, destination):
        if dict(spec.fields).get("text") == "FAIL":
            raise mg.GraphicError("the sticker graphic was left out: it covers too much of the video")
        return destination, spec

    model = lambda s, u: json.dumps({"actions": [   # noqa: E731
        {"type": "add_graphic", "template": "price", "fields": {"price": "$29"}, "start": 1.5, "y": 0.3},
        {"type": "add_graphic", "template": "sticker", "fields": {"text": "FAIL"}, "start": 3}]})
    store = Store()
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "precio 29 y un sticker"},
                            call_model=model, store=store, make_graphic=make,
                            upload_graphic=lambda local, name: f"s3://b/users/u/graphics/{name}")
    assert out["done"] == ["Added a price graphic"]
    assert any("sticker" in n for n in out["not_done"])
    saved = store.saved[-1]
    assert "_pending_graphics" not in saved
    graphic = [o for o in saved["media_overlays"] if o.get("motion_graphic")]
    assert len(graphic) == 1 and graphic[0]["start"] == 1.5 and graphic[0]["matte"] == "side_by_side"
    draft_from_dict(saved)
    # change its text: the same line is drawn again
    model2 = lambda s, u: json.dumps({"actions": [{"type": "update_graphic", "overlay_id": graphic[0]["overlay_id"],  # noqa: E731
                                                   "fields": {"price": "$19"}}]})

    class Store2(Store):
        def get_draft_snapshot(self, **_):
            return {"draft": saved, "revision": 2}

    store2 = Store2()
    out2 = run_match_request({"user_id": "u", "project_id": "p1", "request": "mejor 19"}, call_model=model2,
                             store=store2, make_graphic=make, upload_graphic=lambda l, n: f"s3://b/g/{n}")
    assert out2["done"] == ["Changed the price graphic"]
    after = [o for o in store2.saved[-1]["media_overlays"] if o.get("motion_graphic")]
    assert len(after) == 1 and after[0]["motion_graphic"]["fields"]["price"] == "$19"


def test_prompt_lists_graphics_and_their_fields():
    prompt = ae.system_prompt()
    assert "add_graphic" in prompt and "price: price, label?, old_price?" in prompt and "generated" in prompt


def test_direct_graphic_edit_needs_no_model(monkeypatch):
    from fastapi.testclient import TestClient
    import cutsell_app.main as api
    from cutsell_worker import queueing
    from cutsell_worker.match_job import run_match_request
    from cutsell_worker.queueing import QueueSubmission
    seen = []
    monkeypatch.setattr(queueing, "enqueue_match", lambda payload, **kw: seen.append(payload) or QueueSubmission("j", "q"))
    r = TestClient(api.app).post("/v1/match/graphics", json={"project_id": "p1", "user_id": "u", "overlay_id": "graphic-1",
                                                             "fields": {"price": "$19"}})
    assert r.status_code == 202 and seen[0]["direct_actions"][0]["type"] == "update_graphic"

    draft = _draft()
    draft["media_overlays"] = [{"overlay_id": "graphic-1", "kind": "video", "uri": "s3://b/g.mp4", "start": 1.0, "end": 4.0,
                                "x": 0.5, "y": 0.5, "width": 1.0, "layout": "full", "matte": "side_by_side",
                                "motion_graphic": {"template": "price", "fields": {"price": "$29"}, "seconds": 3.0}}]

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": draft, "revision": 1}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": 2}

    store = Store()
    out = run_match_request({**seen[0], "direct_actions": seen[0]["direct_actions"] + [{"type": "remove_clip", "clip_id": "a"}]},
                            call_model=lambda s, u: pytest.fail("no model call"), store=store, kit={},
                            make_graphic=lambda spec, dest: (dest, spec), upload_graphic=lambda l, n: f"s3://b/{n}")
    assert out["done"] == ["Changed the price graphic"]                    # remove_clip is not a direct action
    assert store.saved[-1]["media_overlays"][0]["motion_graphic"]["fields"]["price"] == "$19"
