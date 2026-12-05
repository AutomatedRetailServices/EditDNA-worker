"""Match v1 / Advanced edit: the action catalogue, checked and applied without any model call."""
import json

import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker.serde import draft_from_dict


def _clip(clip_id, start, end, words, speed=1.0):
    text = " ".join(w["text"] for w in words)
    return {"clip_id": clip_id, "source_asset_id": "src-1", "source_order": 0, "start": start, "end": end,
            "text": text, "caption_text": text, "words": words, "selected": True, "speed": speed}


def _draft():
    return {
        "schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed",
        "selected": [
            _clip("a", 0.0, 4.0, [{"text": "Hola", "start": 0.2, "end": 0.6}, {"text": "chicas", "start": 0.6, "end": 1.1}]),
            _clip("b", 5.0, 9.0, [{"text": "cuesta", "start": 5.5, "end": 6.0}, {"text": "29", "start": 6.0, "end": 6.4}], speed=2.0),
            _clip("c", 10.0, 13.0, [{"text": "ventas", "start": 10.5, "end": 11.0}]),
        ],
        "alternates": [], "discarded": [], "diagnostics": {},
    }


def test_timeline_uses_speed_and_maps_back_to_source():
    rows = ae.timeline(_draft())
    assert [(c["clip_id"], t0, t1) for c, t0, t1 in rows] == [("a", 0.0, 4.0), ("b", 4.0, 6.0), ("c", 6.0, 9.0)]
    clip, source = ae.to_source(_draft(), 5.0)
    assert clip["clip_id"] == "b" and source == 7.0          # 1 s into a 2x part = 2 source seconds


def test_summary_gives_timeline_word_times_and_no_media_links():
    s = ae.summary(_draft())
    assert s["duration"] == 9.0
    assert s["parts"][1]["words"] == [["cuesta", 4.25], ["29", 4.5]]
    assert "uri" not in json.dumps(s)


def test_every_catalogue_action_applies_and_stays_valid():
    actions = [
        {"type": "caption_settings", "preset": "yellow", "font": "anton", "y": 0.5},
        {"type": "add_text", "text": "3 trucos para tu piel", "start": 0, "end": 3, "y": 0.12},
        {"type": "add_zoom", "at": 4.5, "scale": 1.3},
        {"type": "add_sound", "sfx_id": "tap", "at": 4.5},
        {"type": "set_speed", "all": True, "speed": 1.5},
        {"type": "clip_audio", "clip_id": "a", "volume": 1.4},
        {"type": "fix_caption", "clip_id": "c", "text": "ventas totales"},
        {"type": "split_clip", "clip_id": "a", "at": 0.4},   # between "Hola" and "chicas" at 1.5x
        {"type": "video_volume", "volume": 0.8},
        {"type": "clean_voice", "enabled": True},
        {"type": "auto_zoom", "enabled": True},
        {"type": "mirror", "enabled": True},
        {"type": "rotate", "degrees": 90},
    ]
    result = ae.apply_actions(_draft(), actions, validate=draft_from_dict)
    assert result.not_done == [], result.not_done
    assert len(result.done) == len(actions)
    d = result.draft
    assert d["caption_preset"] == "yellow" and d["caption_font"] == "anton"
    assert d["text_overlays"][0]["text"] == "3 trucos para tu piel"
    assert all(c["speed"] == 1.5 for c in d["selected"])
    zoom = [k for k in d["keyframes"] if k["target"] == "video"]
    assert len(zoom) == 4 and zoom[0]["source_time"] == 6.0      # timeline 4.5 s = part b, source 6.0
    assert d["audio_clips"][0]["sfx_id"] == "tap"
    assert len(d["selected"]) == 4                                 # part a was split in two
    draft_from_dict(d)


def test_remove_reorder_restore_trim():
    d = ae.apply_actions(_draft(), [{"type": "remove_clip", "clip_id": "b"}]).draft
    assert [c["clip_id"] for c in d["selected"]] == ["a", "c"]
    d = ae.apply_actions(d, [{"type": "reorder_clips", "clip_ids": ["c", "a"]}]).draft
    assert [c["clip_id"] for c in d["selected"]] == ["c", "a"]
    d2 = ae.apply_actions(_draft(), [{"type": "trim_clip", "clip_id": "a", "start": 0.5, "end": 3.0}]).draft
    assert (d2["selected"][0]["start"], d2["selected"][0]["end"]) == (0.5, 3.0)


def test_bad_actions_are_reported_not_guessed():
    result = ae.apply_actions(_draft(), [
        {"type": "remove_clip", "clip_id": "zzz"},
        {"type": "add_sound", "sfx_id": "bad_bunny_song", "at": 1},
        {"type": "set_speed", "clip_id": "a", "speed": 7},
        {"type": "spin_transition"},
        {"type": "caption_settings", "font": "comic_sans"},
        {"type": "reorder_clips", "clip_ids": ["a", "b"]},
        {"type": "add_zoom", "at": 99},
        {"type": "auto_zoom", "enabled": "yes"},
    ])
    assert result.done == []
    assert len(result.not_done) == 8
    assert result.draft == _draft()


def test_cannot_remove_the_last_part():
    d = _draft()
    d["selected"] = d["selected"][:1]
    assert ae.apply_actions(d, [{"type": "remove_clip", "clip_id": "a"}]).not_done


def test_invalid_final_draft_applies_nothing():
    def refuse(_):
        raise ValueError("boom")
    result = ae.apply_actions(_draft(), [{"type": "video_volume", "volume": 0.5}], validate=refuse)
    assert result.done == [] and result.draft == _draft() and result.not_done[0]["action"] == "all"


def test_adding_a_zoom_keeps_legacy_auto_zooms():
    d = _draft()
    d["zoom_keyframes"] = [{"source_time": 1.0, "duration": 1.5, "scale": 1.1, "source_asset_id": "src-1"}]
    out = ae.apply_actions(d, [{"type": "add_zoom", "at": 7.0}], validate=draft_from_dict).draft
    assert len([k for k in out["keyframes"] if k["target"] == "video"]) == 8


def test_handle_request_with_a_fake_model():
    calls = []

    def fake_model(system, user):
        calls.append((system, json.loads(user)))
        return "```json\n" + json.dumps({"actions": [
            {"type": "caption_settings", "preset": "yellow"},
            {"type": "add_zoom", "at": 4.5}], "cannot": ["Music is not available yet"], "question": None}) + "\n```"

    out = ae.handle_request("subtítulos amarillos, zoom en 29 y música", _draft(), fake_model, validate=draft_from_dict)
    assert out["done"] == ["Changed the captions", "Zoom at 4.5 s"]
    assert out["cannot"] == ["Music is not available yet"]
    system, user = calls[0]
    assert "add_zoom" in system and "yellow" in system and "tap" in system
    assert user["request"].startswith("subtítulos") and user["edit"]["parts"][0]["clip_id"] == "a"


def test_question_and_garbage_replies_change_nothing():
    asked = ae.handle_request("quita lo malo", _draft(),
                              lambda s, u: json.dumps({"actions": [], "question": "¿Cuál parte: 'Hola' o '29'?"}))
    assert asked["question"] and asked["draft"] == _draft()
    junk = ae.handle_request("algo", _draft(), lambda s, u: "lo siento, no puedo")
    assert junk["done"] == [] and junk["draft"] == _draft()
    empty = ae.handle_request("   ", _draft(), lambda s, u: pytest.fail("no call for an empty request"))
    assert empty["question"]


# ---------------------------------------------------------------- the worker job and the API

class _Store:
    def __init__(self, draft):
        self.snapshot = {"draft": draft, "revision": 3}
        self.saved = []

    def get_draft_snapshot(self, *, user_id, project_id):
        return self.snapshot

    def save_draft_snapshot(self, *, user_id, project_id, draft, expected_revision):
        self.saved.append((draft, expected_revision))
        return {"revision": expected_revision + 1}


def test_match_job_saves_one_undo_step_and_reports():
    from cutsell_worker.match_job import REFERENCE_NOT_YET, run_match_request
    store = _Store(_draft())
    reply = json.dumps({"actions": [{"type": "caption_settings", "preset": "yellow"},
                                    {"type": "add_sound", "sfx_id": "nope", "at": 1}], "cannot": []})
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "amarillo", "has_reference": True},
                            call_model=lambda s, u: reply, store=store)
    assert out["done"] == ["Changed the captions"]
    assert out["not_done"] and out["not_done"][0].startswith("add_sound")
    assert REFERENCE_NOT_YET in out["cannot"]
    assert len(store.saved) == 1 and store.saved[0][1] == 3 and out["revision"] == 4
    assert store.saved[0][0]["caption_preset"] == "yellow"


def test_match_job_model_failure_changes_nothing():
    from cutsell_worker.match_job import run_match_request
    store = _Store(_draft())

    def broken(system, user):
        raise RuntimeError("Anthropic HTTP 500")
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "zoom"}, call_model=broken, store=store)
    assert out["done"] == [] and store.saved == [] and out["cannot"]


def test_match_job_question_saves_nothing():
    from cutsell_worker.match_job import run_match_request
    store = _Store(_draft())
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "quita lo malo"},
                            call_model=lambda s, u: json.dumps({"actions": [], "question": "¿Cuál parte?"}),
                            store=store)
    assert out["question"] == "¿Cuál parte?" and store.saved == []


def test_match_api_enqueues_and_limits(monkeypatch):
    from fastapi.testclient import TestClient
    import cutsell_app.main as api
    from cutsell_worker import queueing
    from cutsell_worker.queueing import ProcessingLimitError, QueueSubmission
    seen = []
    monkeypatch.setattr(queueing, "enqueue_match", lambda payload, **kw: seen.append(payload) or QueueSubmission("j1", "q"))
    body = {"project_id": "p1", "user_id": "u", "request": "subtítulos amarillos", "has_reference": False}
    response = TestClient(api.app).post("/v1/match/requests", json=body)
    assert response.status_code == 202 and response.json()["job_id"] == "j1" and seen[0]["request"] == body["request"]
    assert TestClient(api.app).post("/v1/match/requests", json={**body, "request": ""}).status_code == 422

    def full(payload, **kw):
        raise ProcessingLimitError("match_hourly_limit")
    monkeypatch.setattr(queueing, "enqueue_match", full)
    assert TestClient(api.app).post("/v1/match/requests", json=body).status_code == 429
