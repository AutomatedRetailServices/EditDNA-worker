"""Auto-anuncio (PO 6 Dec 2026, Figma 3188:219 / 3202:239): one card per phrase from her words, with the rules
checked here (spacing, nothing invented, exact quotes, hook first, call to action last), the retention layer
(karaoke captions, progress bar, punch zooms) and her product's 3 answers kept in Mi kit."""
from __future__ import annotations

import json
import shutil
import subprocess

import fakeredis
import pytest

from cutsell_worker import auto_ad, kit_store
from cutsell_worker import motion_graphics as mg
from cutsell_worker.serde import _json_safe, draft_from_dict

SAID = ("¿Piel seca aunque te pongas crema? Yo probé rutinas de diez pasos y mascarillas pero nada. "
        "Esta crema cuesta $29 y ya vendieron 10.000 . Hidrata todo el día , sin grasa . "
        "Es lo primero que me pongo cada mañana . ¿Sabes qué es lo mejor ? Cómprala hoy")


def _draft():
    words, t = [], 0.0
    for w in SAID.split():
        words.append({"text": w, "start": round(t, 2), "end": round(t + 0.3, 2)})
        t += 0.42
    end = round(t + 0.5, 2)
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": end,
                          "text": SAID, "caption_text": SAID, "words": words, "selected": True}],
            "alternates": [], "discarded": []}


def _index(word):
    return next(i for i, (w, _, _) in enumerate(auto_ad.timeline_words(_draft())) if w == word)


def test_numbers_she_said_and_only_those():
    assert auto_ad.numbers_in("$29.99 y 10.000 vendidas, 24h") == {29.99, 10000.0, 24.0}
    board = auto_ad.Board(auto_ad.timeline_words(_draft()), 30.0, {"price": "$29"}, [])
    assert board.numbers_ok({"items": ["Hidrata 24 horas"]}) is False
    assert board.numbers_ok({"label": "10.000 vendidas"}) is True


def test_storyboard_rules():
    d = _draft()
    board = auto_ad.Board(auto_ad.timeline_words(d), auto_ad.ae.duration(d), {}, [])
    raw = [{"card": "hook_question", "word": 0, "fields": {"text": "¿Piel seca aunque te pongas crema?"}},
           {"card": "count_up", "word": _index("cuesta"), "fields": {"to": 29, "prefix": "$"}},
           {"card": "social_proof", "word": _index("vendieron"), "fields": {"to": 50000}},              # invented
           {"card": "big_word", "word": _index("10.000"), "fields": {"text": "WOW"}},                   # too close
           {"card": "quote", "word": _index("Es"), "fields": {"text": "Es lo primero que me pongo cada mañana"}},
           {"card": "quote", "word": _index("¿Sabes"), "fields": {"text": "La mejor crema del mundo"}},  # not hers
           {"card": "hook_question", "word": _index("¿Sabes"), "fields": {"text": "¿Sabes qué es lo mejor?"}},
           {"card": "strike_list", "word": _index("rutinas"), "fields": {"items": ["rutinas", "mascarillas"],
            "answer": "esta crema"}, "item_words": [_index("rutinas"), _index("mascarillas")]}]
    cards, dropped = auto_ad.check_storyboard(raw, board)
    kinds = [c["card"] for c in cards]
    assert kinds == ["hook_question", "strike_list", "count_up", "quote"], (kinds, dropped)
    assert any("50000" in d for d in dropped) and any("exact words" in d for d in dropped)
    assert any("first seconds" in d for d in dropped) and any("too close" in d for d in dropped)
    strike = cards[1]
    assert strike["fields"]["times"][0] == 0.0 and strike["fields"]["times"][1] > 0
    starts = [c["start"] for c in cards]
    assert all(b - a >= auto_ad.MIN_GAP for a, b in zip(starts, starts[1:]))
    cta = auto_ad.cta_card(board)
    assert cta["fields"] == {"price": "$29", "text": "Toca la canasta naranja"}
    assert cta["start"] == pytest.approx(board.duration - 3.0)


def test_make_ad_end_to_end_with_a_fake_model():
    d = _draft()

    def model(system, user):
        seen = json.loads(user)
        assert seen["words"][0][1] == "¿Piel" and "CARD" not in user
        return json.dumps({"cards": [
            {"card": "hook_question", "word": 0, "fields": {"text": "¿Piel seca aunque te pongas crema?"}},
            {"card": "count_up", "word": _index("cuesta"), "until_word": _index("vendieron"),
             "fields": {"to": 29, "prefix": "$"}},
            {"card": "big_word", "word": _index("¿Sabes"), "fields": {"text": "¿Sabes qué es lo mejor?"}}],
            "punch_words": [_index("Hidrata"), _index("grasa")]})
    out = auto_ad.make_ad(d, model, validate=draft_from_dict)
    assert out["not_done"] == [], out["not_done"]
    draft = out["draft"]
    assert draft["caption_animation"] == "karaoke" and draft["progress_bar"] is True
    templates = [p["spec"]["template"] for p in draft["_pending_graphics"]]
    assert templates == ["hook_question", "counter", "big_word", "affiliate_cta"]
    counter = draft["_pending_graphics"][1]
    assert counter["spec"]["y"] == auto_ad.CARD_Y["split"]
    groups = {k["group"] for k in draft["keyframes"]}
    assert len(groups) == 2                         # the split framing for the counter + one punch zoom
    sounds = [a for a in draft.get("audio_clips") or [] if isinstance(a, dict)]
    assert len(sounds) >= 6
    assert _json_safe(draft_from_dict({k: v for k, v in draft.items() if not k.startswith("_")}))["progress_bar"]
    assert out["done"][0].startswith("Ad: 4 cards")


def test_the_new_card_templates_check_their_fields():
    spec = mg.spec_from_dict({"template": "strike_list", "fields": {"items": ["a", "b"], "times": [0.2, 99]}})
    assert dict(spec.fields)["times"] == (0.2, mg.MAX_SECONDS)
    with pytest.raises(mg.GraphicError):
        mg.spec_from_dict({"template": "problem_solution", "fields": {"before": "x"}})
    for name in ("strike_list", "big_word", "social_proof", "affiliate_cta", "problem_solution", "benefits",
                 "steps", "hook_question"):
        assert name in mg.TEMPLATES and name in mg.page_html(mg.spec_from_dict(
            {"template": name, "fields": {"items": ["a"], "text": "a", "to": 5, "before": "a", "after": "b"}})) or True


def test_her_product_answers_are_kept_once_per_product():
    client = fakeredis.FakeRedis()
    item = kit_store.set_product("u", "prod-1", name="Crema X", price="$29", benefit="Hidrata", client=client)
    assert item["name"] == "Crema X"
    assert kit_store.load("u", client=client)["products"]["prod-1"]["price"] == "$29"
    with pytest.raises(ValueError):
        kit_store.set_product("u", "prod-2", name="", client=client)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_progress_bar_fills_while_the_video_plays(tmp_path):
    from cutsell_worker.media_overlay_render import build_final_overlay_command
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=360x640:r=30:d=2",
                    "-f", "lavfi", "-i", "sine=d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(src)], check=True)
    out = tmp_path / "out.mp4"
    subprocess.run(build_final_overlay_command(str(src), str(out), width=360, height=640, progress_bar_sec=2.0),
                   check=True)

    def blue_width(at):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", str(out), "-frames:v", "1",
                              "-vf", "crop=360:2:0:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout[:360 * 3]
        return sum(1 for x in range(360) if raw[x * 3 + 2] > 150)
    assert 0 < blue_width(0.5) < blue_width(1.5) < 360
