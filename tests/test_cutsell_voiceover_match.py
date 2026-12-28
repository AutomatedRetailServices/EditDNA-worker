"""Voiceover part 2: hears the voice, looks at the clips, and never fails because of the model."""
import json
import shutil
import subprocess

import pytest

from cutsell_worker import voiceover_match as vm


def words(*items):
    return [{"w": w, "s": s, "e": e} for w, s, e in items]


VOICE = [{"uri": "s3://b/u/p/v.m4a", "start": 0.0, "source_in": 0.0, "source_out": 12.0}]
SAID = words(("Look", 0.2, 1), ("result.", 1, 2.4), ("You", 3, 3.4), ("open", 3.4, 4), ("it.", 4, 5), ("Put", 7, 7.5), ("some.", 7.5, 9))
CLIPS = [{"clip_id": "a", "uri": "s3://b/u/p/a.mov", "start": 2.0, "end": 12.0},
         {"clip_id": "b", "uri": "s3://b/u/p/b.mov", "start": 0.0, "end": 9.0}]


def run(answer, clips=CLIPS, said=SAID, voice=VOICE):
    seen = {}

    def ask(content):
        seen["content"] = content
        if isinstance(answer, Exception):
            raise answer
        return (answer if isinstance(answer, str) else json.dumps(answer)), {}

    out = vm.run_voiceover_match({"voice": voice, "clips": clips}, fetch=lambda uri, path: path,
                                 transcribe=lambda path, language_hint=None: {"words": said},
                                 frames=lambda path, start, times: [{"t": t, "jpeg_b64": "AA=="} for t in times], ask=ask)
    return out, seen


def total(out):
    return sum(p["end"] - p["start"] for p in out["pieces"])


def test_action_and_hook_in_seconds_of_each_source():
    out, seen = run({"clips": [{"clip": "V1", "shows": "opens", "kind": "action", "moments": [{"phrase": 2, "from": 1, "to": 3}]},
                               {"clip": "V2", "shows": "face", "kind": "action", "moments": [{"phrase": 3, "from": 2, "to": 6}]}],
                     "hook": {"clip": "V2", "from": 5}})
    assert out["looked"] and out["matched"] == 3
    assert out["pieces"][0] == {"clip_id": "b", "start": 5.0, "end": 8.0}
    assert out["pieces"][1]["clip_id"] == "a" and out["pieces"][1]["start"] == 3.0      # 2.0 (her trim) + 1
    assert out["pieces"][2] == {"clip_id": "b", "start": 2.0, "end": 7.0}
    assert total(out) == pytest.approx(12)
    assert sum(1 for c in seen["content"] if c["type"] == "image") >= 6


@pytest.mark.parametrize("answer", [RuntimeError("down"), "not json", "{}", {"clips": "x", "hook": None}, {"clips": [None, 3], "hook": 7}])
def test_a_bad_answer_plays_her_clips_in_order(answer):
    out, _ = run(answer)
    assert [p["clip_id"] for p in out["pieces"]] == ["a", "b"] and total(out) == pytest.approx(12)
    assert set(out["clips"].values()) == {"ambient"} and out["missing_sec"] == 0


def test_silent_voice_asks_nothing():
    out, seen = run({}, said=[])
    assert "content" not in seen and total(out) == pytest.approx(12)


def test_missing_video():
    out, _ = run(RuntimeError(), clips=[{"clip_id": "a", "uri": "x", "start": 0, "end": 7}])
    assert out["missing_sec"] == 5 and total(out) == pytest.approx(7)


def test_words_follow_the_voice_pieces():
    pieces = [{"uri": "v", "start": 5, "source_in": 1, "source_out": 3}, {"uri": "v", "start": 0, "source_in": 6, "source_out": 8}]
    out = vm.voice_words(pieces, {"v": words(("cut", 0, 0.9), ("one", 1.5, 2), ("two", 6.2, 7))})
    assert [(w["w"], w["s"]) for w in out] == [("two", 0.2), ("one", 5.5)]


def test_too_long_or_empty_is_refused():
    with pytest.raises(ValueError):
        run({}, voice=[{"uri": "v", "start": 0, "source_in": 0, "source_out": 900}])
    with pytest.raises(ValueError):
        run({}, clips=[])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_real_pictures(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x568:d=4", str(video)], check=True)
    got = vm.sample_frames(str(video), 1.0, vm.frame_times(3.0))
    assert len(got) == 3 and all(len(f["jpeg_b64"]) > 1000 for f in got)
    assert vm.sample_frames(str(tmp_path / "none.mp4"), 0, [1]) == []


def test_the_job_reads_her_saved_project_and_does_not_write_it():
    draft = {"selected": [{"clip_id": "clone-001", "source_asset_id": "s1", "start": 0, "end": 8},
                          {"clip_id": "broll_b", "source_asset_id": "src_b", "start": 1, "end": 9}],
             "broll_sources": [{"source_asset_id": "src_b", "uri": "s3://b/b.mov"}],
             "audio_clips": [{"kind": "voice", "asset_id": "v1", "start": 0, "source_in": 0, "source_out": 12},
                             {"kind": "voice", "asset_id": "old", "start": 0, "source_in": 0, "source_out": 99, "muted": True},
                             {"kind": "music", "asset_id": "m", "start": 0, "source_in": 0, "source_out": 99}]}

    class Store:                                           # only a reader: a write would fail
        @staticmethod
        def get_draft_snapshot(user_id, project_id):
            return {"draft": draft, "sources": [{"source_asset_id": "s1", "uri": "s3://b/a.mov"}]}

    asked = []
    out = vm.run_voiceover_job({"user_id": "u", "project_id": "p"}, store=Store,
                               asset_uri=lambda a: asked.append(a) or "s3://b/v.m4a", fetch=lambda uri, path: path,
                               transcribe=lambda path, language_hint=None: {"words": SAID},
                               frames=lambda path, start, times: [], ask=lambda content: ("{}", {}))
    assert asked == ["v1"] and total(out) == pytest.approx(12)
    assert [p["clip_id"] for p in out["pieces"]] == ["clone-001", "broll_b"] and out["pieces"][1]["start"] == 1


def test_a_clip_without_video_is_an_error():
    with pytest.raises(ValueError):
        vm.request_from_draft({"selected": [{"clip_id": "x", "source_asset_id": "gone", "start": 0, "end": 1}]}, [], lambda a: None)
