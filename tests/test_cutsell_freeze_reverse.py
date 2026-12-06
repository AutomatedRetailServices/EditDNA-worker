"""Freeze frame and backwards parts (6 Dec, PO "HAZLO TODO"): made from her own footage as new sources of the
project, so the iPhone preview, the phone export and the server export play them like any other clip."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker.serde import draft_from_dict

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")


def _draft():
    words = [{"text": "Hola", "start": 0.2, "end": 0.6}, {"text": "chicas", "start": 1.4, "end": 1.9}]
    words_b = [{"text": "cuesta", "start": 5.5, "end": 6.0}, {"text": "29", "start": 6.0, "end": 6.4}]
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 4.0,
                          "text": "Hola chicas", "caption_text": "Hola chicas", "words": words, "selected": True},
                         {"clip_id": "b", "source_asset_id": "src-1", "source_order": 0, "start": 5.0, "end": 9.0,
                          "text": "cuesta 29", "caption_text": "cuesta 29", "words": words_b, "selected": True}],
            "alternates": [], "discarded": []}


def test_freeze_goes_in_the_nearest_pause_and_the_edit_gets_longer():
    out = ae.apply_actions(_draft(), [{"type": "freeze", "at": 1.1, "seconds": 2}], validate=draft_from_dict)
    assert out.not_done == [], out.not_done
    d = out.draft
    ids = [c["clip_id"] for c in d["selected"]]
    assert len(ids) == 4 and ids[1] == "match-freeze-1"                  # split in the pause, freeze between
    assert d["selected"][0]["end"] == pytest.approx(1.0) and d["selected"][2]["start"] == pytest.approx(1.0)
    assert ae.duration(d) == pytest.approx(10.0)
    (item,) = d[ae.PENDING_MEDIA]
    assert item == {"kind": "freeze", "clip_id": "match-freeze-1", "source_asset_id": "src-1", "at": 1.0, "seconds": 2.0}
    assert d["broll_sources"][-1]["source_asset_id"] == "src_match-freeze-1"


def test_reverse_replaces_or_rewinds_a_part():
    out = ae.apply_actions(_draft(), [{"type": "reverse", "clip_id": "b"}], validate=draft_from_dict)
    assert out.not_done == [] and [c["clip_id"] for c in out.draft["selected"]] == ["a", "match-reverse-1"]
    assert out.draft[ae.PENDING_MEDIA][0]["replaced"]["clip_id"] == "b"
    rewind = ae.apply_actions(_draft(), [{"type": "reverse", "clip_id": "a", "rewind": True}], validate=draft_from_dict)
    assert [c["clip_id"] for c in rewind.draft["selected"]] == ["a", "match-reverse-1", "b"]
    long = _draft()
    long["selected"][0]["end"] = 14.0
    assert ae.apply_actions(long, [{"type": "reverse", "clip_id": "a"}]).done == []


def _source(path: Path) -> Path:
    # left half red for the first second, then green: the frame shows the time
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=red:s=160x284:r=30:d=1", "-f", "lavfi", "-i", "color=green:s=160x284:r=30:d=9",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _first_pixel(path: str, at: float = 0.0) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", path, "-frames:v", "1",
                           "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          capture_output=True, check=True).stdout


def _seconds(path: str) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                capture_output=True, text=True, check=True).stdout)


class FakeIO:
    def __init__(self, tmp: Path, source: Path):
        self.tmp, self.source, self.uploaded = tmp, source, {}

    def download(self, uri, destination):
        shutil.copy(self.source, destination)
        return destination

    def upload_source(self, local, name):
        keep = self.tmp / f"up-{name}"
        shutil.copy(local, keep)
        self.uploaded[name] = keep
        return f"s3://media/uploads/u/p1/match/{name}"


def test_match_job_makes_the_freeze_and_the_reverse(tmp_path):
    from cutsell_worker.match_job import run_match_request
    source = _source(tmp_path / "src.mp4")

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": _draft(), "revision": 1,
                    "sources": [{"source_asset_id": "src-1", "uri": "s3://media/uploads/u/p1/src.mp4"}]}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": expected_revision + 1}

    model = lambda s, u: json.dumps({"actions": [{"type": "freeze", "at": 0.1, "seconds": 1.5},   # noqa: E731
                                                 {"type": "reverse", "clip_id": "b", "rewind": True}]})
    store, io = Store(), FakeIO(tmp_path, source)
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "congela y rebobina"},
                            call_model=model, store=store, kit={}, io=io)
    assert out["not_done"] == [], out["not_done"]
    d = store.saved[-1]
    assert "_pending_media" not in d
    sources = {s["source_asset_id"]: s["uri"] for s in d["broll_sources"]}
    assert sources["src_match-freeze-1"].endswith("/match/match-freeze-1.mp4")
    freeze = str(io.uploaded["match-freeze-1.mp4"])
    assert _seconds(freeze) == pytest.approx(1.5, abs=0.1)
    red = _first_pixel(freeze)
    assert red[0] > 150 and red[1] < 80                                   # the red frame of the first second
    backwards = str(io.uploaded["match-reverse-1.mp4"])
    assert _seconds(backwards) == pytest.approx(4.0, abs=0.15)
    parsed = draft_from_dict(d)
    assert "src_match-reverse-1" in parsed.user_media_source_ids


def test_a_media_that_cannot_be_made_is_taken_out(tmp_path):
    from cutsell_worker.match_job import make_pending_media
    out = ae.apply_actions(_draft(), [{"type": "reverse", "clip_id": "b"}], validate=draft_from_dict)
    draft, done, failed = make_pending_media(out.draft, [], user_id="u", project_id="p1",
                                             io=FakeIO(tmp_path, tmp_path / "none.mp4"))
    assert done == [] and failed and [c["clip_id"] for c in draft["selected"]] == ["a", "b"]
    assert not any(s["source_asset_id"].startswith("src_match") for s in draft.get("broll_sources") or [])


def test_reversed_video_starts_where_the_part_ends(tmp_path):
    from cutsell_worker.match_job import reverse_video
    source = _source(tmp_path / "src.mp4")
    made = reverse_video(str(source), 0.0, 2.0, str(tmp_path / "rev.mp4"))
    first, last = _first_pixel(made, 0.0), _first_pixel(made, 1.9)
    assert first[1] > 80 and first[0] < 80                               # starts green (second 2)
    assert last[0] > 150 and last[1] < 80                                # ends red (second 0)
