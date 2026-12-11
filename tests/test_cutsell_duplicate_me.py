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


def test_each_line_gets_its_copy_and_the_room_is_the_background():
    io = FakeIO()
    answer = json.dumps({"characters": 2, "names": ["daughter", "mom"], "lines": [0, 1, 0]})
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me", _model(answer), io,
                                   still=lambda s, at, d: d, loop=lambda s, a, b, d: d)
    draft = out["draft"]
    assert [c["copy"] for c in draft["selected"]] == [0, 1, 0]
    assert draft["background"] == {"kind": "photo", "uri": "s3://bucket/overlays/u/p/match/room.jpg", "media_id": "room"}
    people = draft["copies"]["people"]
    assert len(people) == 2 and people[0]["person"]["x"] < 0 < people[1]["person"]["x"]
    assert people[0]["start_person"] == people[0]["person"]
    assert io.videos == ["copy1.mp4", "copy2.mp4"] and io.pictures == ["room.jpg"]
    assert out["done"] and not out["cannot"] and not out["not_done"]
    draft_from_dict(draft)   # the server still accepts the draft


def test_a_bad_answer_takes_turns_and_says_so():
    out = duplicate_me.make_copies(_draft(), SOURCES, "duplicate me", _model("no idea"), FakeIO(),
                                   still=lambda s, at, d: d, loop=lambda s, a, b, d: d)
    assert [c["copy"] for c in out["draft"]["selected"]] == [0, 1, 0]
    assert out["not_done"]


def test_one_line_cannot_be_duplicated():
    draft = _draft()
    draft["selected"] = draft["selected"][:1]
    out = duplicate_me.make_copies(draft, SOURCES, "duplicate me", _model("{}"), FakeIO())
    assert out["cannot"] and out["draft"] is draft


def test_a_failure_changes_nothing():
    def broken(*args):
        raise RuntimeError("ffmpeg")
    draft = _draft()
    out = duplicate_me.make_copies(draft, SOURCES, "duplicate me", _model(json.dumps({"characters": 2, "lines": [0, 1, 0]})),
                                   FakeIO(), still=broken, loop=broken)
    assert out["cannot"] and out["draft"] is draft and "copies" not in draft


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
