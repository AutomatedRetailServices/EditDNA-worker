"""Clon in layers (PO 4 Dec 2026): a clone is a video overlay whose file holds the picture (left half) and the
matte (right half). It is drawn full frame and only the person shows, on real pixels of an exported frame."""
from __future__ import annotations

import subprocess

import pytest

from cutsell_worker.contracts import MediaOverlay
from cutsell_worker.media_overlay_render import LocalMediaOverlay, build_final_overlay_command
from cutsell_worker.serde import _json_safe as to_jsonable, _media_overlay_from_dict

W, H = 360, 640


def _run(command):
    subprocess.run(command, check=True, capture_output=True)


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("clone")
    base = root / "base.mp4"  # blue, with sound
    _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=blue:s={W}x{H}:d=2:r=30",
          "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-shortest", str(base)])
    clone = root / "clone.mp4"  # left: all red picture; right: matte = white box in the middle, black around
    _run(["ffmpeg", "-y", "-loglevel", "error",
          "-f", "lavfi", "-i", f"color=c=red:s={W}x{H}:d=2:r=30",
          "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:d=2:r=30",
          "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
          "-filter_complex",
          f"[1:v]drawbox=x={W // 4}:y={H // 4}:w={W // 2}:h={H // 2}:color=white:t=fill[m];[0:v][m]hstack[v]",
          "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
          str(clone)])
    return root, str(base), str(clone)


def _overlay(path, **kw):
    fields = dict(overlay_id="c1", kind="video", uri="s3://b/clone.mp4", start=0.0, end=2.0, matte="side_by_side",
                  layout="full", edge="sharp")
    fields.update(kw)
    return LocalMediaOverlay(overlay=MediaOverlay(**fields), path=path)


def _frame(root, base, overlays, name, at=1.0):
    output = root / f"{name}.mp4"
    _run(build_final_overlay_command(base, str(output), media_overlays=overlays, width=W, height=H))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{at}", "-i", str(output), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    assert len(raw) == W * H * 3
    return raw


def _pixel(raw, x, y):
    o = (y * W + x) * 3
    return tuple(raw[o:o + 3])


def _close(px, color, tol=60):
    return all(abs(a - b) <= tol for a, b in zip(px, color))


def test_only_the_person_shows_full_frame_where_it_was_recorded(media):
    root, base, clone = media
    raw = _frame(root, base, [_overlay(clone)], "sharp")
    assert _close(_pixel(raw, W // 2, H // 2), (255, 0, 0)), "inside the matte: the clone's picture"
    assert _close(_pixel(raw, 10, 10), (0, 0, 255)), "outside the matte: the video below"
    assert _close(_pixel(raw, W - 10, H - 10), (0, 0, 255))


def test_the_clone_only_shows_in_its_time(media):
    root, base, clone = media
    raw = _frame(root, base, [_overlay(clone, start=1.5, end=2.0)], "late", at=0.5)
    assert _close(_pixel(raw, W // 2, H // 2), (0, 0, 255))


def test_soft_edge_stays_on_the_person(media):
    root, base, clone = media
    raw = _frame(root, base, [_overlay(clone, edge="soft")], "soft")
    assert _close(_pixel(raw, W // 2, H // 2), (255, 0, 0))
    # just outside the matte box there is no red ring
    assert _close(_pixel(raw, W // 4 - 3, H // 2), (0, 0, 255), tol=40)


def test_draft_field_round_trip_and_validation():
    item = {"overlay_id": "c1", "kind": "video", "uri": "s3://b/c.mp4", "start": 0, "end": 2,
            "matte": "side_by_side", "layout": "full"}
    overlay = _media_overlay_from_dict(item)
    assert overlay.matte == "side_by_side"
    assert to_jsonable(overlay)["matte"] == "side_by_side"
    plain = _media_overlay_from_dict({**item, "matte": ""})
    assert "matte" not in to_jsonable(plain), "a normal overlay serializes exactly as before"
    with pytest.raises(ValueError):
        _media_overlay_from_dict({**item, "matte": "checker"})
    with pytest.raises(ValueError):
        _media_overlay_from_dict({**item, "kind": "photo", "uri": "s3://b/c.png", "matte": "side_by_side"})


def test_normal_overlay_command_is_unchanged(media):
    root, base, clone = media
    plain = LocalMediaOverlay(overlay=MediaOverlay(overlay_id="p", kind="video", uri="s3://b/p.mp4", start=0.0,
                                                   end=2.0), path=clone)
    command = " ".join(build_final_overlay_command(base, "out.mp4", media_overlays=[plain], width=W, height=H))
    assert "alphamerge" not in command and "crop=iw/2" not in command


# --- the Clon project (no automatic cut) -----------------------------------------------------------------------

def test_clone_draft_keeps_everything_and_puts_each_clone_on_its_own_line():
    from cutsell_worker.clone_job import build_clone_draft
    from cutsell_worker.serde import draft_from_dict
    draft = build_clone_draft(project_id="p1", source_id="s1", duration=9.0,
                              words=[{"w": "hola", "s": 0.5, "e": 0.9}, {"w": "tú", "s": 4.0, "e": 4.3}],
                              clones=[{"uri": "s3://b/c1.mp4", "duration_sec": 9.0},
                                      {"uri": "s3://b/c2.mp4", "duration_sec": 8.0}])
    timeline = draft_from_dict(draft)
    assert len(timeline.selected) == 1 and timeline.selected[0].start == 0.0 and timeline.selected[0].end == 9.0
    overlays = timeline.media_overlays
    assert [o.overlay_id for o in overlays] == ["clone-1", "clone-2"]
    assert [o.layer for o in overlays] == [1, 2], "each clone on its own line"
    assert all(o.matte == "side_by_side" and o.layout == "full" and not o.mute_audio for o in overlays)
    assert overlays[1].end == 8.0
    assert draft["diagnostics"]["engine"] == "clone" and draft["diagnostics"]["clone"]["cut"] is False
    assert [c["w"] for c in draft["diagnostics"]["simple_engine"]["captions"]] == ["hola", "tú"]


def test_clone_job_hears_all_voices_and_saves_the_draft(media, monkeypatch):
    root, base, clone = media
    from cutsell_worker import clone_job, draft_store
    saved = {}
    monkeypatch.setattr(draft_store, "create_initial_draft",
                        lambda **kw: saved.update(kw) or ({}, True))
    heard = {}

    def transcribe(audio, language_hint=None):
        heard["probe"] = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=channels,sample_rate",
                                         "-of", "csv=p=0", audio], capture_output=True, text=True).stdout.strip()
        return {"language": "es", "words": [{"w": "hola", "s": 0.2, "e": 0.6}]}

    def fetch(uri, destination):
        import shutil
        shutil.copy(base if uri.endswith("bg.mp4") else clone, destination)
        return destination

    result = clone_job.run_clone_job({"user_id": "u", "project_id": "p", "background": {"uri": "s3://b/bg.mp4"},
                                      "clones": [{"uri": "s3://b/c1.mp4"}]}, fetch=fetch, transcribe=transcribe)
    assert result["state"] == "draft_ready" and result["clones"] == 1
    assert heard["probe"] == "16000,1", "captions are heard on the voices mixed, mono 16 kHz"
    draft = saved["draft"]
    assert draft["media_overlays"][0]["matte"] == "side_by_side"
    assert saved["sources"][0]["uri"] == "s3://b/bg.mp4"


def test_clone_api_checks_every_file_is_in_the_project_and_enqueues(monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import cutsell_app.main as api
    import cutsell_worker.queueing as queueing
    seen, captured = [], {}
    monkeypatch.setattr(api, "validate_product_source_uri", lambda uri, **kw: seen.append(uri) or ("b", uri))
    monkeypatch.setattr(queueing, "enqueue_clone",
                        lambda payload, kind="mix": captured.update(payload) or SimpleNamespace(job_id="j1", queue_name="cutsell"))
    body = {"project_id": "p", "user_id": "u", "background": {"uri": "s3://b/bg.mp4", "duration_sec": 9},
            "clones": [{"uri": "s3://b/c1.mp4"}, {"uri": "s3://b/c2.mp4"}]}
    response = TestClient(api.app).post("/v1/clones/jobs", json=body)
    assert response.status_code == 202 and response.json()["job_id"] == "j1"
    assert seen == ["s3://b/bg.mp4", "s3://b/c1.mp4", "s3://b/c2.mp4"]
    assert len(captured["clones"]) == 2
    monkeypatch.setattr(api, "validate_product_source_uri",
                        lambda uri, **kw: (_ for _ in ()).throw(ValueError("outside scope")))
    assert TestClient(api.app).post("/v1/clones/jobs", json=body).status_code == 422
    assert TestClient(api.app).get("/v1/capabilities").json()["clone_layers"] is True
