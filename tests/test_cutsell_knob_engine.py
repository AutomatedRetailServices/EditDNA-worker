"""Match motor (5 Dec): the 8-knob keyframes -- new curves, tilt, blur, opacity, brightness, shake -- in the data
model, in the expressions and in a real ffmpeg render (no model call, no paid compute)."""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from cutsell_worker import keyframes as kf
from cutsell_worker import render

FFMPEG = shutil.which("ffmpeg")


def _key(t, **values):
    return kf.keyframe_from_dict({"keyframe_id": f"k{t}", "target": "video", "source_asset_id": "a",
                                  "source_time": t, **values})


def test_new_knobs_round_trip_and_neutral_values_are_left_out():
    k = _key(1.0, scale=1.2, tilt_x=20, tilt_y=-15, blur=0.5, opacity=0.4, brightness=0.3, shake=0.7,
             shake_speed=12, curve="bezier", bezier=[0.1, 1.4, 0.3, 1.0])
    data = kf.keyframe_to_dict(k)
    assert (data["tilt_x"], data["tilt_y"], data["blur"], data["opacity"]) == (20, -15, 0.5, 0.4)
    assert data["bezier"] == [0.1, 1.4, 0.3, 1.0] and data["curve"] == "bezier"
    assert kf.keyframe_from_dict(data) == k
    plain = kf.keyframe_to_dict(_key(1.0, scale=1.2))
    assert not set(plain) & {"tilt_x", "tilt_y", "blur", "opacity", "brightness", "shake", "shake_speed", "bezier"}


@pytest.mark.parametrize("bad", [{"tilt_x": 90}, {"blur": 2}, {"opacity": -0.1}, {"brightness": 3},
                                 {"shake_speed": 99}, {"bezier": [1.5, 0, 0, 1]}, {"bezier": [0, 0, 1]}])
def test_out_of_range_knobs_are_refused(bad):
    with pytest.raises(ValueError):
        _key(1.0, **bad)


@pytest.mark.parametrize("curve", ["linear", "ease_in", "ease_out", "ease_in_out", "hold", "bounce", "overshoot",
                                   "bezier"])
def test_every_curve_expression_equals_value_at(curve):
    keys = (_key(1.0, scale=1.0, opacity=0.2, curve=curve, bezier=[0.2, 1.6, 0.4, 0.9]),
            _key(2.0, scale=2.0, opacity=1.0))
    points = kf.video_track(keys, source_asset_id="a", start=0, end=5)
    for index in (kf.F_SCALE, kf.F_OPACITY):
        expr = kf.expression(points, index, var="T")
        for t in np.linspace(0.5, 2.5, 41):
            got = _eval(expr, T=float(t))
            assert got == pytest.approx(kf.value_at(points, float(t), index), abs=2e-4), (curve, t)


def test_curve_shapes():
    assert kf._ease(0.99, 4) == 0.0 and kf._ease(1.0, 4) == 1.0          # hold
    assert kf._ease(1.0, 5) == pytest.approx(1.0) and kf._ease(0.8, 5) > 0.9    # bounce lands
    assert max(kf._ease(u / 100, 6) for u in range(101)) > 1.05            # overshoot goes past
    assert kf._ease(0.5, 7, (0.42, 0.0, 0.58, 1.0)) == pytest.approx(0.5, abs=0.01)


def test_old_points_read_neutral_knobs():
    old = ((0.0, 1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 0.0, 0.0, 0.0, 1))
    assert kf.value_at(old, 0.5, kf.F_OPACITY) == 1.0 and kf.value_at(old, 0.5, kf.F_BLUR) == 0.0
    assert kf.value_at(old, 0.5, kf.F_SCALE) == pytest.approx(1.5)
    assert not kf.has_field(old, kf.F_TILT_X)


def _eval(expr, **variables):
    import math as m
    py = expr
    for name in ("clip", "if", "lt", "lte", "gte", "pow", "sin", "cos"):
        py = py.replace(f"{name}(", f"_{name}(")
    env = {"_clip": lambda v, a, b: max(a, min(b, v)), "_if": lambda c, a, b: a if c else b,
           "_lt": lambda a, b: float(a < b), "_lte": lambda a, b: float(a <= b), "_gte": lambda a, b: float(a >= b),
           "_pow": pow, "_sin": m.sin, "_cos": m.cos, "PI": m.pi, **variables}
    return eval(py, env)  # noqa: S307 -- our own generated arithmetic in a test


# ---------------------------------------------------------------- real renders

W, H, FPS = 160, 288, 10


def _source(tmp_path):
    """A 2 s test card: white frame, a black cross through the centre, red top-left square."""
    path = tmp_path / "card.mp4"
    graph = (f"color=white:s={W}x{H}:r={FPS}:d=2,"
             f"drawbox=x={W // 2 - 3}:y=0:w=6:h={H}:color=black:t=fill,"
             f"drawbox=x=0:y={H // 2 - 3}:w={W}:h=6:color=black:t=fill,"
             f"drawbox=x=8:y=8:w=30:h=30:color=red:t=fill,format=yuv420p")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", graph, "-c:v", "libx264", "-qp", "0",
                    str(path)], check=True)
    return path


def _render(src, chain, tmp_path, name):
    out = tmp_path / f"{name}.raw"
    vf = ",".join([f"fps={FPS}", *chain, "format=rgb24"])
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-f", "rawvideo", str(out)],
                   check=True)
    frames = np.frombuffer(out.read_bytes(), dtype=np.uint8)
    return frames.reshape(-1, H, W, 3).astype(float)


def _segment(keys):
    points = kf.video_track(keys, source_asset_id="a", start=0, end=2)
    return SimpleNamespace(start=0.0, end=2.0, source_asset_id="a", transform_keyframes=points, zoom_keyframes=())


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_forward_warp_draws_the_same_picture_as_the_old_warp(tmp_path):
    """Scale / pan / turn through the new knob path equal the old inverse warp (the creator's existing
    keyframes look the same when a knob is added elsewhere)."""
    src = _source(tmp_path)
    keys = (_key(0.0, scale=1.0), _key(1.5, scale=1.6, x=0.1, y=-0.05, rotation=12))
    seg = _segment(keys)
    old = _render(src, render._transform_filters(seg, width=W, height=H, fps=FPS), tmp_path, "old")
    new = _render(src, render._knob_filters(seg.transform_keyframes, seg, width=W, height=H, fps=FPS), tmp_path, "new")
    assert old.shape == new.shape
    assert np.abs(old - new).mean() < 3.0, np.abs(old - new).mean()


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_opacity_brightness_blur_tilt_and_shake_reach_the_picture(tmp_path):
    src = _source(tmp_path)
    still = _render(src, [], tmp_path, "still")

    dark = _render(src, render._transform_filters(_segment((_key(0, opacity=0.0), _key(2, opacity=0.0))),
                                                  width=W, height=H, fps=FPS), tmp_path, "dark")
    assert dark[5].mean() < 25, "opacity 0 fades to black"

    flash = _render(src, render._transform_filters(_segment((_key(0, brightness=1.0), _key(2, brightness=1.0))),
                                                   width=W, height=H, fps=FPS), tmp_path, "flash")
    assert flash[5].mean() > 245, "brightness 1 flashes white"

    blur = _render(src, render._transform_filters(_segment((_key(0, blur=1.0), _key(2, blur=1.0))),
                                                  width=W, height=H, fps=FPS), tmp_path, "blur")
    edge = lambda f: np.abs(np.diff(f[:, :, 1], axis=1)).max()     # noqa: E731
    assert edge(blur[5]) < edge(still[5]) * 0.5, "blur softens the cross"

    tilt = _render(src, render._transform_filters(_segment((_key(0, tilt_y=35), _key(2, tilt_y=35))),
                                                  width=W, height=H, fps=FPS), tmp_path, "tilt")
    # turned about the vertical axis: one side comes closer (taller), the other goes away (black above it)
    left_black = (tilt[5][:12, :20].mean(axis=2) < 30).mean()
    right_black = (tilt[5][:12, -20:].mean(axis=2) < 30).mean()
    assert abs(left_black - right_black) > 0.3, (left_black, right_black)

    shake = _render(src, render._transform_filters(_segment((_key(0, shake=1.0), _key(2, shake=1.0))),
                                                   width=W, height=H, fps=FPS), tmp_path, "shake")
    assert np.abs(shake[3] - shake[4]).mean() > 1.0, "the picture moves frame to frame"
    assert (shake[:, :2, :, :].mean(axis=3) < 30).mean() < 0.05, "and never shows a black edge"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_blur_follows_its_keyframes_over_time(tmp_path):
    src = _source(tmp_path)
    frames = _render(src, render._transform_filters(_segment((_key(0, blur=0.0), _key(0.5, blur=1.0, curve="hold"),
                                                              _key(1.0, blur=0.0))),
                                                    width=W, height=H, fps=FPS), tmp_path, "ramp")
    edge = lambda f: np.abs(np.diff(f[:, :, 1], axis=1)).max()     # noqa: E731
    assert edge(frames[0]) > 200          # sharp at 0 s
    assert edge(frames[4]) < 150          # blurred near 0.4 s (ramping up)
    assert edge(frames[15]) > 200         # sharp again after 1 s


# ---------------------------------------------------------------- transitions

from cutsell_worker import transitions as tr  # noqa: E402
from cutsell_worker import advanced_edit as ae  # noqa: E402
from cutsell_worker.serde import draft_from_dict  # noqa: E402


def _windows(lengths):
    clips, t = [], 0.0
    for i, n in enumerate(lengths):
        clips.append(SimpleNamespace(source_asset_id="a", start=t, end=t + n, speed=1.0, clip_id=f"c{i}"))
        t += n
    return kf.clip_windows(clips), [c.clip_id for c in clips]


def test_every_style_is_neutral_outside_its_window_and_moves_at_the_cut():
    windows, ids = _windows([3.0, 3.0])
    for style in tr.STYLES:
        track = tr.effect_track([tr.Transition("t", "c0", style, 0.4)], windows, ids)
        for index in (kf.F_SCALE, kf.F_X, kf.F_ROTATION, kf.F_BLUR, kf.F_OPACITY, kf.F_BRIGHTNESS, kf.F_SHAKE,
                      kf.F_TILT_Y):
            assert kf.value_at(track, 2.7, index) == pytest.approx(kf.NEUTRAL.get(index, 0.0)), (style, index)
            assert kf.value_at(track, 3.3, index) == pytest.approx(kf.NEUTRAL.get(index, 0.0)), (style, index)
        moved = any(abs(kf.value_at(track, t, i) - kf.NEUTRAL.get(i, 0.0)) > 0.05
                    for t in (2.9, 2.95, 3.0, 3.02, 3.05, 3.1) for i in range(1, 12) if i != 5)
        assert moved, style


def test_transition_never_takes_more_than_the_parts_it_touches_and_skips_the_last_cut():
    windows, ids = _windows([0.3, 3.0])
    track = tr.effect_track([tr.Transition("t", "c0", "flash", 1.0)], windows, ids)
    assert track[0][0] >= 0.3 - 0.15 - 1e-9          # shortened to 0.3 s -> starts 0.15 s before the cut
    assert tr.effect_track([tr.Transition("t", "c1", "flash", 0.4)], windows, ids) == ()


def test_custom_transition_validation():
    good = {"transition_id": "t", "after_clip_id": "c0", "style": "custom", "duration": 0.5,
            "keys": [{"at": -0.5}, {"at": 0, "scale": 1.5, "blur": 1, "curve": "bounce"}, {"at": 0.5}]}
    t = tr.transition_from_dict(good)
    assert tr.transition_from_dict(tr.transition_to_dict(t)) == t
    for bad in ({"keys": [{"at": -0.5, "scale": 2}, {"at": 0.5}]},          # must start neutral
                {"keys": [{"at": -0.5}, {"at": 0, "laser": 1}, {"at": 0.5}]},
                {"keys": [{"at": -0.5}, {"at": 0, "scale": 9}, {"at": 0.5}]},
                {"style": "star_wipe"}, {"duration": 3}):
        with pytest.raises(ValueError):
            tr.transition_from_dict({**good, **bad})


def _draft():
    def clip(cid, start, end, words):
        text = " ".join(w["text"] for w in words)
        return {"clip_id": cid, "source_asset_id": "src-1", "source_order": 0, "start": start, "end": end,
                "text": text, "caption_text": text, "words": words, "selected": True}
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed",
            "selected": [clip("a", 0.0, 4.0, [{"text": "Hola", "start": 0.2, "end": 0.6},
                                              {"text": "chicas", "start": 1.2, "end": 1.6},
                                              {"text": "hoy", "start": 2.2, "end": 2.5},
                                              {"text": "vendo", "start": 3.0, "end": 3.5}]),
                         clip("b", 5.0, 9.0, [{"text": "cuesta", "start": 5.5, "end": 6.0},
                                              {"text": "29", "start": 6.0, "end": 6.4}])],
            "alternates": [], "discarded": [], "diagnostics": {}}


def test_motor_actions_apply_and_stay_valid():
    actions = [
        {"type": "add_transition", "at": 4.1, "style": "whip_left"},
        {"type": "camera", "start": 4.5, "end": 5.5, "keys": [
            {"at": 0, "scale": 1, "curve": "hold"}, {"at": 0.02, "scale": 1.3, "tilt_y": 12, "shake": 0.4,
                                                     "curve": "bounce"},
            {"at": 1, "scale": 1, "tilt_y": 0, "shake": 0}]},
        {"type": "speed_ramp", "clip_id": "a", "from": 1, "to": 2},
    ]
    result = ae.apply_actions(_draft(), actions, validate=draft_from_dict)
    assert result.not_done == [], result.not_done
    d = result.draft
    assert d["transitions"][0]["style"] == "whip_left" and d["transitions"][0]["after_clip_id"] == "a"
    cam = [k for k in d["keyframes"] if k.get("group") == "match-cam-1"]
    assert len(cam) == 3 and cam[1]["curve"] == "bounce" and cam[1]["tilt_y"] == 12
    speeds = [c.get("speed", 1.0) for c in d["selected"]]
    assert speeds[:3] == [1.0, 1.5, 2.0], speeds          # part a in three steps
    parsed = draft_from_dict(d)
    assert parsed.transitions[0].style == "whip_left"
    summary = ae.summary(d)
    assert summary["transitions"] and summary["camera_moves"] == ["match-cam-1"]
    # and they come off again
    off = ae.apply_actions(d, [{"type": "remove_transition", "all": True},
                               {"type": "remove_camera", "group": "match-cam-1"}], validate=draft_from_dict)
    assert off.not_done == [] and off.draft["transitions"] == []
    assert not [k for k in off.draft["keyframes"] if k.get("group") == "match-cam-1"]


def test_bad_motor_actions_are_reported():
    result = ae.apply_actions(_draft(), [
        {"type": "add_transition", "after_clip_id": "b", "style": "flash"},        # no cut after the last part
        {"type": "add_transition", "at": 4, "style": "star_wipe"},
        {"type": "camera", "start": 1, "end": 2, "keys": [{"at": 0.5, "tilt_x": 200}]},
        {"type": "camera", "start": 1, "end": 2, "keys": [{"at": 0.5, "curve": "wiggle"}]},
        {"type": "speed_ramp", "clip_id": "a", "from": 1, "to": 1},
        {"type": "remove_camera", "group": "nope"},
    ])
    assert result.done == [] and len(result.not_done) == 6


def test_render_plan_layers_the_transition_on_her_zoom():
    from cutsell_worker.render_plan import build_render_plan
    d = _draft()
    d["transitions"] = [{"transition_id": "t1", "after_clip_id": "a", "style": "flash", "duration": 0.4}]
    d["keyframes"] = [{"keyframe_id": "k1", "target": "video", "source_asset_id": "src-1", "source_time": 3.5,
                       "scale": 1.4}]
    draft = draft_from_dict(d)
    import cutsell_worker.render_plan as rp
    rp_durations = rp._source_durations
    rp._source_durations = lambda paths: {}
    try:
        plan = build_render_plan(draft, {"src-1": "/nonexistent.mp4"})
    finally:
        rp._source_durations = rp_durations
    first, second = plan[0], plan[1]
    assert first.effect_keyframes and second.effect_keyframes
    assert kf.value_at(first.effect_keyframes, 4.0 - 1e-3, kf.F_BRIGHTNESS) > 0.9     # white at the cut
    assert kf.value_at(second.effect_keyframes, 5.0, kf.F_BRIGHTNESS) > 0.9
    assert kf.value_at(first.effect_keyframes, 3.5, kf.F_BRIGHTNESS) == 0.0
    assert first.transform_keyframes                                                  # her zoom is still there


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_flash_transition_renders_white_at_the_cut_only(tmp_path):
    src = _source(tmp_path)
    windows, ids = _windows([1.0, 1.0])
    effects = tr.effect_track([tr.Transition("t", "c0", "flash", 0.6)], windows, ids)
    seg = SimpleNamespace(start=0.0, end=2.0, source_asset_id="a", transform_keyframes=(), zoom_keyframes=(),
                          effect_keyframes=kf.clip_track(effects, windows[0]))
    frames = _render(src, render._transform_filters(seg, width=W, height=H, fps=FPS), tmp_path, "flash_t")
    centre = lambda f: f[H // 2 - 2:H // 2 + 2, W // 2 - 2:W // 2 + 2].mean()     # noqa: E731 -- the black cross
    assert centre(frames[2]) < 40, "black before the flash"
    assert centre(frames[10]) > 200, "white at the cut"
    assert 80 < centre(frames[9]) < 200, "on its way up just before"
    assert centre(frames[3]) < 60, "and only near it"


def test_tighten_pauses_cuts_silences_never_words():
    d = _draft()          # part a: words at .2-.6, 1.2-1.6, 2.2-2.5, 3.0-3.5 -> gaps of 0.6, 0.6, 0.5
    result = ae.apply_actions(d, [{"type": "tighten_pauses", "max_pause": 0.2}], validate=draft_from_dict)
    assert result.not_done == [], result.not_done
    parts = result.draft["selected"]
    assert ae.duration(result.draft) < ae.duration(d) - 1.2
    spoken = [(w["start"], w["end"]) for p in parts for w in p["words"] if p["start"] <= w["start"] < p["end"]]
    assert len(spoken) == 6
    for p in parts:                           # every word still whole inside its part
        for w in p["words"]:
            if p["start"] <= w["start"] < p["end"]:
                assert w["end"] <= p["end"] + 1e-6
    caption = ae.apply_actions(d, [{"type": "caption_settings", "words": 1}], validate=draft_from_dict)
    assert caption.draft["caption_words"] == 1 and draft_from_dict(caption.draft).caption_words == 1


# ---- 6 Dec: two-shot transitions (xfade) ---------------------------------------------------------------------

def _two_colour_source(path):
    # 0..3 s red, 3..6 s blue (a cut at 2 s -> 4 s jumps from red to blue; the handles are red after 2 s and
    # blue before 4 s, so the crossfade shows both)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:s=180x320:r=30:d=3",
                    "-f", "lavfi", "-i", "color=blue:s=180x320:r=30:d=3", "-f", "lavfi", "-i",
                    "sine=f=440:d=6", "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return str(path)


def _cross_draft(style):
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "s", "source_order": 0, "start": 0.0, "end": 2.0,
                          "text": "", "caption_text": "", "words": [], "selected": True},
                         {"clip_id": "b", "source_asset_id": "s", "source_order": 0, "start": 4.0, "end": 6.0,
                          "text": "", "caption_text": "", "words": [], "selected": True}],
            "alternates": [], "discarded": [], "captions_enabled": False,
            "transitions": [{"transition_id": "t1", "after_clip_id": "a", "style": style, "duration": 0.6}]}


def _pixel(path, at):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-vf",
                          "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return raw[0], raw[2]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_crossfade_shows_both_parts_and_keeps_the_length(tmp_path):
    from cutsell_worker.render import render_preview
    from cutsell_worker.render_plan import build_render_plan
    from cutsell_worker.serde import draft_from_dict
    from cutsell_worker.transitions import STYLE_NAMES
    assert "crossfade" in STYLE_NAMES and "wipe_left" in STYLE_NAMES
    src = _two_colour_source(tmp_path / "s.mp4")
    plan = build_render_plan(draft_from_dict(_cross_draft("crossfade")), {"s": src})
    assert plan[1].cross_in == ("fade", 0.6) and plan[0].cross_in is None
    out = render_preview(plan, str(tmp_path / "out.mp4"), width=180, height=320, fps=30)
    length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                                  capture_output=True, text=True, check=True).stdout)
    assert length == pytest.approx(4.0, abs=0.1)                        # the edit keeps its length
    r, b = _pixel(out, 1.0)
    assert r > 200 and b < 60                                            # before the window: her part, red
    r, b = _pixel(out, 2.0)
    assert 60 < r < 200 and 60 < b < 200                                 # at the cut: both at once
    r, b = _pixel(out, 3.0)
    assert b > 200 and r < 60                                            # after the window: blue


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_wipe_and_no_cross_command_unchanged(tmp_path):
    from cutsell_worker.render import _concat_render_command, render_preview
    from cutsell_worker.render_plan import build_render_plan
    from cutsell_worker.serde import draft_from_dict
    src = _two_colour_source(tmp_path / "s.mp4")
    plain = _cross_draft("crossfade")
    plain["transitions"] = []
    cmd = _concat_render_command(build_render_plan(draft_from_dict(plain), {"s": src}), tmp_path / "o.mp4",
                                 width=180, height=320, fps=30, workdir=tmp_path)
    assert "[vout]" in " ".join(cmd) and "xfade" not in " ".join(cmd)
    plan = build_render_plan(draft_from_dict(_cross_draft("wipe_left")), {"s": src})
    out = render_preview(plan, str(tmp_path / "w.mp4"), width=180, height=320, fps=30)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", "2.0", "-i", out, "-frames:v", "1", "-vf",
                          "scale=2:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    left, right = raw[0:3], raw[3:6]
    assert left != right                                                  # half one part, half the other
