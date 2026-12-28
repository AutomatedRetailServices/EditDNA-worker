"""Voiceover part 2: her rules, enforced whatever the model answers."""
import random

import pytest

from cutsell_worker.voiceover_plan import ACTION, AMBIENT, Clip, Moment, Phrase, clean_clips, plan


def phrases(*starts, end):
    marks = list(starts) + [end]
    return [Phrase(a, b - 0.1) for a, b in zip(marks, marks[1:])]


def shape(p):
    return [(x.clip, round(x.start, 2), round(x.end, 2)) for x in p.pieces]


def test_ambient_plays_on_without_cuts():
    p = plan(phrases(0, 4, 9, 15, end=20), [Clip("walk", 40)], 20)
    assert shape(p) == [(0, 0, 20)] and p.missing_sec == 0


def test_ambient_clips_change_only_when_a_phrase_starts_and_all_are_seen():
    said = phrases(0, 3, 6, 10, 13, 17, end=20)
    p = plan(said, [Clip("a", 30), Clip("b", 30), Clip("c", 30)], 20)
    assert [x.clip for x in p.pieces] == [0, 1, 2] and all(x.start == 0 for x in p.pieces)
    at = 0
    for x in p.pieces[:-1]:
        at += x.length
        assert any(abs(at - q.start) < 1e-6 for q in said)


def test_action_meets_its_phrase():
    # "you open it" (0) "you put a little" (4) "and look" (8); one clip: opens at 1, puts it on at 9, result at 20
    clip = Clip("cream", 26, ACTION, (Moment(0, 1, 4), Moment(1, 9, 12), Moment(2, 20, 24)))
    p = plan(phrases(0, 4, 8, end=12), [clip], 12)
    assert shape(p) == [(0, 1, 5), (0, 9, 13), (0, 20, 24)] and p.matched == 3


def test_an_action_is_never_cut_in_half():
    clip = Clip("cream", 40, ACTION, (Moment(0, 0, 9), Moment(1, 20, 24)))
    p = plan(phrases(0, 4, end=10), [clip], 10)
    assert shape(p) == [(0, 0, 10)]


def test_time_never_goes_back_inside_a_clip():
    clip = Clip("cream", 30, ACTION, (Moment(0, 15, 18), Moment(1, 2, 5)))
    p = plan(phrases(0, 5, end=10), [clip], 10)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(p.pieces, p.pieces[1:]))


def test_hook_may_show_the_result_then_her_order():
    clips = [Clip("open", 9, ACTION, (Moment(1, 0, 3),)), Clip("apply", 12, ACTION, (Moment(2, 0, 4),)),
             Clip("result", 10, ACTION, (Moment(3, 2, 6),))]
    p = plan(phrases(0, 2.5, 6, 10, end=14), clips, 14, hook={"clip": 2, "start": 3})
    assert p.pieces[0].hook and shape(p)[0] == (2, 3, 5.5)
    assert [x.clip for x in p.pieces[1:]] == [0, 1, 2]


def test_no_hook_when_she_starts_walking():
    clips = [Clip("walk", 30), Clip("result", 10, ACTION, (Moment(2, 0, 4),))]
    p = plan(phrases(0, 2.5, 8, end=12), clips, 12, hook={"clip": 1, "start": 3})
    assert not any(x.hook for x in p.pieces) and shape(p)[0][:2] == (0, 0)


def test_missing_video_is_said_never_looped():
    p = plan(phrases(0, 5, 11, end=20), [Clip("a", 7), Clip("b", 5)], 20)
    assert shape(p) == [(0, 0, 7), (1, 0, 5)] and p.missing_sec == 8


def test_no_words_and_no_clips():
    assert shape(plan([], [Clip("a", 30)], 12)) == [(0, 0, 12)]
    assert plan([], [], 12).missing_sec == 12


def test_odd_answers_become_ambient():
    out = clean_clips([{"kind": "action", "moments": [{"phrase": 9, "start": 1, "end": 2}, {"phrase": "x"}, None]},
                       "nonsense", {"kind": "action", "moments": [{"phrase": 0, "start": 3, "end": 99}]}],
                      [("a", 10), ("b", 10), ("c", 10), ("d", 10)], 2)
    assert [c.kind for c in out] == [AMBIENT, AMBIENT, ACTION, AMBIENT]
    assert out[2].moments == (Moment(0, 3, 10),)


@pytest.mark.parametrize("seed", range(400))
def test_rules_hold_for_any_suggestion(seed):
    r = random.Random(seed)
    marks = [0.0]
    for _ in range(r.randint(0, 14)):
        marks.append(marks[-1] + r.uniform(0.5, 6))
    total = marks[-1] + r.uniform(0.6, 5)
    said = phrases(*marks, end=total)
    clips = []
    for c in range(r.randint(1, 6)):
        length = r.uniform(2, 40)
        moments = {k: Moment(k, s := r.uniform(0, length - 0.1), min(length, s + r.uniform(0, 6)))
                   for k in r.sample(range(len(said)), r.randint(0, min(4, len(said))))}
        clips.append(Clip(str(c), length, ACTION if moments else AMBIENT, tuple(moments[k] for k in sorted(moments))))
    hook = {"clip": r.randint(0, 6), "start": r.uniform(-1, 20)} if r.random() < 0.5 else None
    p = plan(said, clips, total, hook=hook)
    assert sum(x.length for x in p.pieces) + p.missing_sec == pytest.approx(total, abs=0.01)      # covers all the voice
    body = [x for x in p.pieces if not x.hook]
    assert [x.clip for x in body] == sorted(x.clip for x in body)                                  # her order
    for x in p.pieces:
        assert -1e-6 <= x.start < x.end <= clips[x.clip].length + 1e-6                             # real video
    for a, b in zip(body, body[1:]):
        if a.clip == b.clip:
            assert b.start > a.end                                                                 # forward only
            assert clips[a.clip].kind == ACTION                                                    # ambient: no cuts
    assert sum(1 for x in p.pieces if x.hook) <= 1 and all(x.length <= 3.001 for x in p.pieces if x.hook)
    if p.missing_sec > 0.001:
        assert sum(c.length for c in clips) < total                                                # truly not enough
