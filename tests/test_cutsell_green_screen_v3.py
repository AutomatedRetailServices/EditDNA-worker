"""Green screen v3 (PO 8 Dec 2026): a video behind her in a loop (with or without its sound), where she was moved
with her fingers, and her video straight to Edit with no captions (nothing heard, no paid ASR)."""
from __future__ import annotations

import pytest

from cutsell_worker.serde import _json_safe, draft_from_dict


def _draft(background=None):
    draft = {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
             "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 8.0,
                           "text": "", "caption_text": "", "words": [], "selected": True}],
             "alternates": [], "discarded": []}
    if background is not None:
        draft["background"] = background
    return draft


def _saved(background):
    return _json_safe(draft_from_dict(_draft(background)))["background"]


def test_a_video_background_plays_behind_her_with_or_without_its_sound():
    out = _saved({"kind": "video", "uri": "s3://m/overlay-assets/u/p1/beach.mp4", "media_id": "Beach", "sound": True})
    assert out == {"kind": "video", "uri": "s3://m/overlay-assets/u/p1/beach.mp4", "media_id": "Beach", "sound": True}
    assert _saved({"kind": "video", "uri": "s3://m/x/b.MOV"})["sound"] is False, "muted unless she turns it on"
    for raw in ({"kind": "video", "uri": "s3://m/x/b.gif"}, {"kind": "video"}, {"kind": "photo", "uri": "s3://m/b.mp4"}):
        with pytest.raises(ValueError):
            draft_from_dict(_draft(raw))


def test_where_she_moved_herself_is_kept_and_bounded():
    out = _saved({"kind": "photo", "uri": "s3://m/x/a.jpg", "person": {"x": 0.2, "y": -0.1, "scale": 1.4,
                                                                         "rotation": 12.5}})
    assert out["person"] == {"x": 0.2, "y": -0.1, "scale": 1.4, "rotation": 12.5}
    wild = _saved({"kind": "color", "color": "112233", "person": {"x": 9, "y": -9, "scale": 50, "rotation": 999}})
    assert wild["person"] == {"x": 1.0, "y": -1.0, "scale": 3.0, "rotation": 180.0}
    assert _saved({"kind": "color", "color": "112233", "edge": "sharp"})["edge"] == "sharp"
    assert "edge" not in _saved({"kind": "color", "color": "112233", "edge": "weird"}), "soft is the default"
    assert "person" not in _saved({"kind": "color", "color": "112233",
                                   "person": {"x": 0, "y": 0, "scale": 1, "rotation": 0}}), "Reset = no person"
    for bad in ({"x": "left"}, {"scale": float("nan")}, "big"):
        with pytest.raises(ValueError):
            draft_from_dict(_draft({"kind": "color", "color": "112233", "person": bad}))


def test_straight_to_edit_has_no_captions_and_hears_nothing(tmp_path, monkeypatch):
    import subprocess
    from cutsell_worker import clone_job, draft_store
    video = tmp_path / "me.mov"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=gray:s=320x568:d=2", "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
                    "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)], check=True)
    saved = {}
    monkeypatch.setattr(draft_store, "create_initial_draft", lambda **kw: saved.update(kw) or ({}, True))

    def fetch(uri, destination):
        import shutil
        shutil.copy(video, destination)
        return destination

    def transcribe(*_a, **_k):
        raise AssertionError("no paid ASR for a green screen video")

    result = clone_job.run_clone_job({"user_id": "u", "project_id": "p", "background": {"uri": "s3://b/me.mov"},
                                      "clones": [], "captions": False}, fetch=fetch, transcribe=transcribe)
    assert result["state"] == "draft_ready"
    draft = saved["draft"]
    assert draft["captions_enabled"] is False and draft_from_dict(draft).captions_enabled is False
    assert draft["selected"][0]["end"] == pytest.approx(2.0, abs=0.1), "the whole video, nothing cut"


def test_clone_api_passes_no_captions(monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import cutsell_app.main as api
    import cutsell_worker.queueing as queueing
    captured = {}
    monkeypatch.setattr(api, "validate_product_source_uri", lambda uri, **kw: ("b", uri))
    monkeypatch.setattr(queueing, "enqueue_clone",
                        lambda payload, kind="mix": captured.update(payload, kind=kind)
                        or SimpleNamespace(job_id="j1", queue_name="cutsell"))
    body = {"project_id": "p", "user_id": "u", "background": {"uri": "s3://b/me.mov"}, "captions": False}
    assert TestClient(api.app).post("/v1/clones/jobs", json=body).status_code == 202
    assert captured["captions"] is False
    assert captured["kind"] == "greenscreen", "free: never the month's minutes, only an hourly gate"
    body.pop("captions")
    TestClient(api.app).post("/v1/clones/jobs", json=body)
    assert captured["captions"] is True, "Split screen keeps its captions"
    assert captured["kind"] == "mix"


def test_green_screen_never_spends_her_month():
    from cutsell_worker import usage_limits
    assert "greenscreen" not in usage_limits.MONTHLY_KINDS
    assert usage_limits.HOURLY_LIMITS["greenscreen"] == 30
