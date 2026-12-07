"""B-roll with her own photos / videos of the project, any layout (6 Dec, PO "HAZLO TODO"), and her kit pictures
stored where the export accepts a .png."""
from __future__ import annotations

import json

import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker.serde import draft_from_dict

SOURCES = [{"source_asset_id": "src-1", "uri": "s3://media/uploads/u/p1/voice.mov", "original_name": "voice.mov",
            "duration_sec": 30.0},
           {"source_asset_id": "src-2", "uri": "s3://media/uploads/u/p1/crema.jpg", "original_name": "crema.jpg"},
           {"source_asset_id": "src-3", "uri": "s3://media/uploads/u/p1/demo.mp4", "original_name": "demo.mp4",
            "duration_sec": 4.0},
           {"source_asset_id": "src-4", "uri": "s3://media/uploads/u/p1/notes.txt"}]


def _draft():
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 8.0,
                          "text": "", "caption_text": "", "words": [], "selected": True}],
            "alternates": [], "discarded": []}


def test_project_media_lists_her_photos_and_videos_only():
    from cutsell_worker.match_job import project_media
    media = project_media(SOURCES)
    assert [(m["media_id"], m["kind"]) for m in media] == [("src-1", "video"), ("src-2", "photo"), ("src-3", "video")]


def test_add_broll_photo_and_video_in_any_layout():
    from cutsell_worker.match_job import project_media
    kit = {"media": project_media(SOURCES)}
    out = ae.apply_actions(_draft(), [
        {"type": "add_broll", "media_id": "src-2", "start": 1, "end": 3},
        {"type": "add_broll", "media_id": "src-3", "start": 3, "end": 7, "layout": "stacked", "from": 1}],
        validate=draft_from_dict, kit=kit)
    assert out.not_done == [], out.not_done
    photo, video = out.draft["media_overlays"]
    assert photo["kind"] == "photo" and photo["layout"] == "full" and photo["uri"].endswith("crema.jpg")
    assert video["layout"] == "stacked" and video["source_start"] == 1.0 and video["source_end"] == 4.0
    assert video["mute_audio"] is True and video["layer"] > photo["layer"]
    bad = ae.apply_actions(_draft(), [{"type": "add_broll", "media_id": "src-9", "start": 1, "end": 3},
                                      {"type": "add_broll", "media_id": "src-2", "start": 1, "end": 3, "layout": "x"},
                                      {"type": "add_broll", "media_id": "src-3", "start": 1, "end": 3, "from": 3.9}],
                           kit=kit)
    assert bad.done == [] and len(bad.not_done) == 3


def test_claude_sees_her_media_without_links():
    from cutsell_worker.match_job import project_media
    seen = {}

    def model(system, user):
        seen["user"] = json.loads(user)
        return json.dumps({"actions": []})
    ae.handle_request("pon la foto de la crema", _draft(), model, kit={"media": project_media(SOURCES)})
    assert {m["media_id"] for m in seen["user"]["her_media"]} == {"src-1", "src-2", "src-3"}
    assert "s3://" not in json.dumps(seen["user"])


def test_kit_pictures_go_where_a_png_overlay_is_accepted(monkeypatch):
    from cutsell_worker import match_job, timeline_asset_s3
    from cutsell_worker.overlay_uploads import validate_overlay_uri
    monkeypatch.setenv("S3_BUCKET", "media")

    class Client:
        def copy_object(self, **kw):
            self.kw = kw
    monkeypatch.setattr(timeline_asset_s3, "_client", lambda: Client())
    io = match_job.KitIO("u", "p1")
    png = io.copy_into_project("s3://media/kit/logo/l.png", "kit_logo.png")
    assert validate_overlay_uri(png, user_id="u", project_id="p1")[2] == "photo"
    cube = io.copy_into_project("s3://media/kit/filter/w.cube", "kit_lut.cube")
    assert "/overlay-assets/" not in cube


def test_green_screen_photo_or_color_and_back():
    from cutsell_worker.match_job import project_media
    from cutsell_worker.serde import _json_safe
    kit = {"media": project_media(SOURCES)}
    out = ae.apply_actions(_draft(), [{"type": "green_screen", "media_id": "src-2"}], validate=draft_from_dict, kit=kit)
    assert out.not_done == [] and out.draft["background"]["uri"].endswith("crema.jpg")
    assert _json_safe(draft_from_dict(out.draft))["background"]["kind"] == "photo"
    color = ae.apply_actions(_draft(), [{"type": "green_screen", "color": "#00ff88"}], validate=draft_from_dict)
    assert color.draft["background"] == {"kind": "color", "color": "00FF88"}
    back = ae.apply_actions(color.draft, [{"type": "remove_green_screen"}], validate=draft_from_dict)
    assert "background" not in back.draft
    bad = ae.apply_actions(_draft(), [{"type": "green_screen", "media_id": "src-3"},     # a video, not a photo
                                      {"type": "green_screen", "color": "green"}], kit=kit)
    assert bad.done == []
    for raw in ({"kind": "photo", "uri": "s3://m/x.png"}, {"kind": "color", "color": "zz0000"}, {"kind": "video"}):
        with pytest.raises(ValueError):
            draft_from_dict({**_draft(), "background": raw})
    assert "background" not in _json_safe(draft_from_dict(_draft()))


def test_a_second_video_she_attached_is_her_media_first():
    """7 Dec (PO, Figma 3202:303 "Add it to my video"): the new video is offered to the edit as B-roll."""
    from cutsell_worker.match_job import ADDED_VIDEO_ID, added_video_media, run_match_request
    assert added_video_media({}) is None
    assert added_video_media({"added_video_uri": "s3://media/uploads/u/p1/x.txt"}) is None
    seen = {}

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": _draft(), "revision": 1, "sources": SOURCES}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": expected_revision + 1}

    def model(system, user):
        seen["user"] = json.loads(user)
        return json.dumps({"actions": [{"type": "add_broll", "media_id": ADDED_VIDEO_ID, "start": 1, "end": 4}]})
    store = Store()
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "add it as b-roll",
                             "added_video_uri": "s3://media/uploads/u/p1/second.mov", "added_video_seconds": 12},
                            call_model=model, store=store, kit={})
    assert out["not_done"] == [], out["not_done"]
    assert seen["user"]["her_media"][0]["media_id"] == ADDED_VIDEO_ID
    (overlay,) = store.saved[-1]["media_overlays"]
    assert overlay["uri"].endswith("second.mov") and overlay["source_end"] == 3.0


def test_match_request_checks_the_added_video_is_hers():
    from fastapi.testclient import TestClient
    from cutsell_app import main
    client = TestClient(main.app)
    res = client.post("/v1/match/requests", json={"project_id": "p1", "user_id": "u", "request": "add it",
                                                  "added_video_uri": "s3://media/uploads/other/p9/x.mov"})
    assert res.status_code == 422
