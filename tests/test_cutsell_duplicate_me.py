"""Duplícate con Selly (PO 10 Dec 2026): her skit's lines -> copies of her in the same room."""
import json

from cutsell_worker import duplicate_me
from cutsell_worker.serde import draft_from_dict


def _clip(i, text, start, words):
    return {"clip_id": f"c{i}", "source_asset_id": "src1", "source_order": 0, "start": start, "end": start + 3.0,
            "text": text, "caption_text": text, "words": words}


def _draft():
    return {"schema_version": "1", "project_id": "p1", "strategy": "storytelling",
            "selected": [
                _clip(1, "Mom, can I go out tonight?", 2.0, [{"text": "Mom", "start": 2.1, "end": 2.4},
                                                              {"text": "tonight", "start": 3.4, "end": 3.9}]),
                _clip(2, "Did you clean your room?", 5.5, [{"text": "Did", "start": 5.6, "end": 5.8},
                                                            {"text": "room", "start": 7.2, "end": 7.6}]),
                _clip(3, "Yes! Well... almost.", 9.0, [{"text": "Yes", "start": 9.1, "end": 9.3}]),
            ],
            "alternates": [], "discarded": []}


class FakeIO:
    def __init__(self):
        self.pictures, self.videos = [], []

    def download(self, uri, destination):
        return destination

    def upload_picture(self, local, name):
        self.pictures.append(name)
        return f"s3://bucket/overlays/u/p/match/{name}"

    def upload_overlay_video(self, local, name):
        self.videos.append(name)
        return f"s3://bucket/overlays/u/p/match/{name}"


def _model(answer):
    return lambda system, user: answer


SOURCES = [{"source_asset_id": "src1", "uri": "s3://bucket/uploads/raw.mp4"}]


def test_asking_for_it():
    for text in ("Duplicate me like the reference", "duplícame", "pon dos copias mías", "two of me talking to each other",
                 "clóname"):
        assert duplicate_me.is_duplicate_request(text), text
    assert not duplicate_me.is_duplicate_request("make the captions bigger")


FAKES = dict(loop=lambda s, a, b, d: d, frames=lambda path, seconds: [(0.2, "AAAA"), (1.2, "BBBB")],
             duration=lambda path: 12.0)


def _vision(answer, seen=None):
    def call(system, content):
        if seen is not None:
            seen.append(content)
        return answer
    return call


def test_dialogue_each_line_gets_its_copy_and_her_video_is_the_room():
    io = FakeIO()
    seen = []
    plan = {"mode": "dialogue", "copies": [{"name": "daughter", "loop": [3.9, 5.4]}, {"name": "mom", "loop": [5.8, 7.2]}],
            "lines": [0, 1, 0]}
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me", _model("unused"), io,
                                   call_vision=_vision(json.dumps(plan), seen), **FAKES)
    draft = out["draft"]
    assert [c["copy"] for c in draft["selected"]] == [0, 1, 0]
    assert "background" not in draft                       # the main take is the room
    people = draft["copies"]["people"]
    assert len(people) == 2 and all(p["person"] == {} for p in people)   # where she stood
    assert io.videos == ["copy1.mp4", "copy2.mp4"] and io.pictures == []
    assert any(block.get("type") == "image" for block in seen[0])        # Selly looked at her frames
    assert out["done"] and not out["cannot"] and not out["not_done"]
    draft_from_dict(draft)


def test_together_before_and_after_keeps_only_the_main_take():
    io = FakeIO()
    plan = {"mode": "together", "copies": [{"name": "before", "loop": [0.5, 4.0]}, {"name": "styled", "loop": [6, 7]}],
            "main": 1, "main_take": [5.0, 12.0]}
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me, before and after", _model("unused"), io,
                                   call_vision=_vision(json.dumps(plan)), **FAKES)
    draft = out["draft"]
    assert [c["clip_id"] for c in draft["selected"]] == ["c2", "c3"]     # the before take is not in the edit
    # (her lines cover most of the main take: Clean Cut's cuts stay)
    assert all(c["copy"] == 1 for c in draft["selected"])
    assert len(draft["copies"]["people"]) == 2
    draft_from_dict(draft)


def test_together_without_speech_makes_one_clip_of_the_main_take():
    draft = _draft()
    draft["selected"] = []
    plan = {"mode": "together", "copies": [{"name": "before", "loop": [0.5, 4.0]}, {"name": "styled", "loop": [6, 7]}],
            "main": 1, "main_take": [4.5, 12.0]}
    out = duplicate_me.make_copies(draft, SOURCES, "duplicate me", _model("unused"), FakeIO(),
                                   call_vision=_vision(json.dumps(plan)), **FAKES)
    (clip,) = out["draft"]["selected"]
    assert (clip["start"], clip["end"], clip["copy"]) == (4.5, 12.0, 1)
    draft_from_dict(out["draft"])


def test_without_selly_s_eyes_the_lines_take_turns_and_she_is_told():
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me", _model("no idea"), FakeIO(),
                                   call_vision=_vision("no idea"), **FAKES)
    assert [c["copy"] for c in out["draft"]["selected"]] == [0, 1, 0]
    assert out["not_done"]


def test_no_video_cannot_be_duplicated():
    out = duplicate_me.make_copies(_draft(), [], "duplicate me", _model("{}"), FakeIO())
    assert out["cannot"]


def test_a_failure_changes_nothing():
    def broken(*args):
        raise RuntimeError("ffmpeg")
    draft = _draft()
    plan = {"mode": "dialogue", "copies": [{"loop": [1, 2]}, {"loop": [3, 4]}], "lines": [0, 1, 0]}
    out = duplicate_me.make_copies(draft, SOURCES, "duplicate me", _model("{}"), FakeIO(),
                                   call_vision=_vision(json.dumps(plan)), loop=broken,
                                   frames=FAKES["frames"], duration=FAKES["duration"])
    assert out["cannot"] and out["draft"] is draft and "copies" not in draft


def test_a_plan_that_does_not_fit_is_refused():
    import pytest
    with pytest.raises(ValueError):
        duplicate_me.validate_plan({"mode": "dialogue", "copies": [{"loop": [0, 1]}] * 2, "lines": [0, 5, 0]}, 3, 10)
    with pytest.raises(ValueError):
        duplicate_me.validate_plan({"mode": "together", "copies": [{"loop": [0, 1]}] * 5, "main": 0,
                                    "main_take": [0, 5]}, 0, 10)


def test_listening_moment_is_her_longest_pause():
    source, start, end = duplicate_me.listening_window([_draft()["selected"][1]])
    assert source == "src1" and start < 6.5 < end   # the pause between 5.8 and 7.2
    assert end - start <= 2.0


def test_room_comes_from_the_start_of_her_video():
    source, at = duplicate_me.room_moment(_draft()["selected"])
    assert source == "src1" and 0 <= at <= 0.5


def test_places_side_by_side():
    for n in (2, 3, 4):
        xs = [p["x"] for p in duplicate_me.placements(n)]
        assert xs == sorted(xs) and len(xs) == n


def test_together_with_little_speech_keeps_the_whole_main_take():
    plan = {"mode": "together", "copies": [{"name": "before", "loop": [0.5, 4.0]}, {"name": "styled", "loop": [6, 7]}],
            "main": 1, "main_take": [5.0, 30.0]}
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me", _model("unused"), FakeIO(),
                                   call_vision=_vision(json.dumps(plan)), **{**FAKES, "duration": lambda p: 30.0})
    (clip,) = out["draft"]["selected"]
    assert (clip["start"], clip["end"]) == (5.0, 30.0)
