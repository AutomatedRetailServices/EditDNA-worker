"""Match block 2: a reference video's style is MEASURED (cuts, zooms, transitions, pace) and applied on HER words;
nothing of the reference (words, pictures) enters her draft. No model call, no paid compute (fakes)."""
import json
import shutil
import subprocess

import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker import reference_style as rs
from cutsell_worker.serde import draft_from_dict

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """9 s: shot A, a FLASH cut at 3 s, shot B with a PUNCH zoom at 4.5 s, a BLUR cut at 6 s, shot C."""
    path = tmp_path_factory.mktemp("ref") / "ref.mp4"
    graph = ("testsrc2=s=360x640:r=30:d=3,eq=brightness=0.9:enable='gte(t,2.9)'[a];"
             "testsrc=s=360x640:r=30:d=3,hue=h=90,zoompan=z='if(gte(on,45),1.35,1)':d=1:s=360x640:fps=30,"
             "eq=brightness=0.9:enable='lt(t,0.1)',gblur=sigma=12:enable='gte(t,2.85)'[b];"
             "mandelbrot=s=360x640:r=30,trim=duration=3,setpts=PTS-STARTPTS,gblur=sigma=12:enable='lt(t,0.15)'[c];"
             "[a][b][c]concat=n=3:v=1:a=0,format=yuv420p")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-filter_complex", graph, "-c:v", "libx264", "-crf", "18",
                    str(path)], check=True)
    return str(path)


def test_measure_finds_cuts_punch_zoom_and_cut_styles(reference):
    m = rs.measure(reference, frames_for_claude=4)
    assert len(m.cuts) == 2 and abs(m.cuts[0] - 3.0) < 0.2 and abs(m.cuts[1] - 6.0) < 0.2
    assert m.punch_zooms and abs(m.punch_zooms[0] - 4.5) < 0.2      # a zoom jump is not taken for a cut
    assert m.transitions.get("flash") == 1 and m.transitions.get("blur") == 1
    assert len(m.frames_jpeg) == 4
    public = json.dumps(m.public())
    assert "frames" not in public and len(public) < 600              # numbers only


def test_pace_comes_from_the_reference_words(reference):
    words = [{"w": "x", "s": 0.3 + i * 0.4, "e": 0.3 + i * 0.4 + 0.3} for i in range(20)]   # 0.1 s pauses
    m = rs.measure(reference, transcribe=lambda path: {"words": words}, frames_for_claude=0)
    assert m.has_voice and m.pause_p75 == pytest.approx(0.1, abs=0.01)
    assert rs.measured_recipe(m)["pace"]["max_pause"] == pytest.approx(0.15, abs=0.01)


def test_recipe_validation_clamps_and_refuses_invented_options():
    r = rs.validate_recipe({"captions": {"preset": "neon_glow_3000", "font": "anton", "words": 7, "y": 5},
                            "zoom": {"style": "earthquake", "scale": 9}, "transitions": {"style": "star_wipe"},
                            "sound": {"sfx_id": "airhorn", "on": "cuts"}, "music": True,
                            "hook": {"text": "  3 cosas   que nadie te dice  ", "seconds": 99}})
    assert "preset" not in r["captions"] and r["captions"]["font"] == "anton" and r["captions"]["words"] == 3
    assert r["captions"]["y"] == 0.92 and r["zoom"]["style"] == "none" and r["zoom"]["scale"] == 1.6
    assert r["transitions"]["style"] == "none" and r["sound"]["sfx_id"] is None
    assert r["hook"] == {"text": "3 cosas que nadie te dice", "y": 0.18, "scale": 1.2, "seconds": 6.0}
    assert any("music" in x for x in r["not_copied"]) and any("caption style" in x for x in r["not_copied"])


def _her_draft():
    def clip(cid, start, end, words):
        text = " ".join(w["text"] for w in words)
        return {"clip_id": cid, "source_asset_id": "src-1", "source_order": 0, "start": start, "end": end,
                "text": text, "caption_text": text, "words": words, "selected": True}
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [clip("a", 0.0, 4.0, [{"text": "Hola", "start": 0.2, "end": 0.6},
                                              {"text": "chicas", "start": 1.2, "end": 1.6},
                                              {"text": "maravillosa", "start": 2.2, "end": 2.9},
                                              {"text": "crema", "start": 3.3, "end": 3.7}]),
                         clip("b", 5.0, 9.0, [{"text": "cuesta", "start": 5.5, "end": 6.0},
                                              {"text": "29", "start": 6.0, "end": 6.4},
                                              {"text": "dólares", "start": 7.2, "end": 7.8}]),
                         clip("c", 10.0, 13.0, [{"text": "compra", "start": 10.5, "end": 11.0},
                                                {"text": "ya", "start": 11.1, "end": 11.4}])],
            "alternates": [], "discarded": []}


def test_copy_reference_end_to_end_with_fakes(reference):
    from cutsell_worker.match_job import copy_reference
    seen = {}

    def vision(system, content):
        seen["images"] = sum(1 for c in content if c["type"] == "image")
        seen["text"] = next(c["text"] for c in content if c["type"] == "text")
        return json.dumps({"confidence": 0.9, "captions": {"preset": "yellow", "font": "anton", "words": 1, "y": 0.62},
                           "hook": {"text": "La crema que vende sola", "y": 0.15, "scale": 1.3, "seconds": 2.5},
                           "zoom": {"style": "punch", "on": "numbers"}, "not_copied": ["a green-screen background"]})

    words = [{"w": "x", "s": 0.3 + i * 0.45, "e": 0.3 + i * 0.45 + 0.3} for i in range(18)]   # ~0.15 s pauses
    out = copy_reference(_her_draft(), reference, call_vision=vision, transcribe=lambda p: {"words": words},
                         validate=draft_from_dict)
    d = out["draft"]
    draft_from_dict(d)
    assert seen["images"] == rs.FRAMES_FOR_CLAUDE and "crema" in seen["text"]       # her topic, for the new hook
    assert d["caption_preset"] == "yellow" and d["caption_words"] == 1 and d["caption_font"] == "anton"
    assert ae.duration(d) < ae.duration(_her_draft()) - 2.0                            # her pauses cut to its pace
    assert d["text_overlays"][0]["text"] == "La crema que vende sola"
    punches = {k["group"] for k in d["keyframes"] if str(k.get("group", "")).startswith("match-cam")}
    assert punches, "a punch zoom on her number 29"
    assert d["transitions"] and {t["style"] for t in d["transitions"]} <= {"flash", "blur"}
    assert any("pace" in c for c in out["copied"]) and any("captions" in c for c in out["copied"])
    assert "a green-screen background" in out["not_copied"]
    assert d["diagnostics"]["match_recipe"]["version"] == rs.RECIPE_VERSION
    blob = json.dumps(d)
    assert "base64" not in blob and "/9j/" not in blob                                # no reference picture kept


def test_vision_failure_falls_back_to_the_measured_style(reference):
    from cutsell_worker.match_job import copy_reference

    def broken(system, content):
        raise RuntimeError("Anthropic HTTP 500")
    out = copy_reference(_her_draft(), reference, call_vision=broken, transcribe=None, validate=draft_from_dict)
    assert out["draft"].get("transitions"), "transitions are measured, they still copy"
    assert any("captions" in x for x in out["not_copied"])


def test_match_job_with_reference_and_a_request(reference, tmp_path):
    from cutsell_worker.match_job import run_match_request

    class Store:
        def __init__(self):
            self.saved = []

        def get_draft_snapshot(self, *, user_id, project_id):
            return {"draft": _her_draft(), "revision": 7}

        def save_draft_snapshot(self, *, user_id, project_id, draft, expected_revision):
            self.saved.append((draft, expected_revision))
            return {"revision": expected_revision + 1}

    store = Store()
    fetched = []

    def fetch(uri, destination):
        fetched.append(uri)
        shutil.copy(reference, destination)
        return destination

    vision = lambda s, c: json.dumps({"confidence": 0.8, "captions": {"preset": "box"}})   # noqa: E731
    model = lambda s, u: json.dumps({"actions": [{"type": "add_sound", "sfx_id": "tap", "at": 1.0}]})  # noqa: E731
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "y un sonido tap al inicio",
                             "reference_uri": "s3://b/users/u/projects/p1/ref.mp4", "reference_consent": True},
                            call_model=model, store=store, fetch=fetch, call_vision=vision,
                            transcribe=lambda p: {"words": []})
    assert fetched == ["s3://b/users/u/projects/p1/ref.mp4"]
    assert len(store.saved) == 1 and store.saved[0][1] == 7 and out["revision"] == 8         # ONE undo step
    assert any(x.startswith("Copied") for x in out["done"]) and any("tap" in x for x in out["done"])
    assert out["reference"]["cuts"] == 2
    saved = store.saved[0][0]
    assert saved["caption_preset"] == "box" and saved["diagnostics"]["match_reference_consent"]["at"]

    no_consent = run_match_request({"user_id": "u", "project_id": "p1", "request": "copy",
                                    "reference_uri": "s3://b/x.mp4", "reference_consent": False},
                                   call_model=model, store=Store(), fetch=fetch, call_vision=vision)
    assert not no_consent["copied"]


def test_api_requires_consent_and_scope(monkeypatch):
    from fastapi.testclient import TestClient
    import cutsell_app.main as api
    from cutsell_worker import queueing
    from cutsell_worker.queueing import QueueSubmission
    monkeypatch.setattr(queueing, "enqueue_match", lambda payload, **kw: QueueSubmission("j1", "q"))
    body = {"project_id": "p1", "user_id": "u", "request": "copy", "reference_uri": "s3://b/users/u/x.mp4"}
    assert TestClient(api.app).post("/v1/match/requests", json=body).status_code == 422          # no consent
    monkeypatch.setattr(api, "validate_product_source_uri", lambda *a, **k: (_ for _ in ()).throw(ValueError("outside")))
    assert TestClient(api.app).post("/v1/match/requests",
                                    json={**body, "reference_consent": True}).status_code == 422  # not her project
    monkeypatch.setattr(api, "validate_product_source_uri", lambda *a, **k: ("b", "k"))
    assert TestClient(api.app).post("/v1/match/requests", json={**body, "reference_consent": True}).status_code == 202


def test_a_reference_never_turns_her_captions_off():
    r = rs.validate_recipe({"captions": {"enabled": False, "preset": "yellow"}})
    assert "enabled" not in r["captions"] and r["captions"]["preset"] == "yellow"
