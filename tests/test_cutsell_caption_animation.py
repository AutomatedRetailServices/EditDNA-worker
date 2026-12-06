"""Caption animation (6 Dec, PO "HAZLO TODO"): pop, karaoke and typewriter, in the .ass file and on real frames."""
from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker.caption_render import build_caption_ass
from cutsell_worker.serde import _json_safe, draft_from_dict

WORDS = [(0.0, 0.4, "Hola"), (0.5, 0.9, "chicas"), (0.9, 1.0, "ya")]


def _lines(animation, preset="classic"):
    body = build_caption_ass([(0.0, 1.2, "Hola chicas ya")], [WORDS], preset=preset, duration_sec=2.0,
                             animation=animation)
    return [line for line in body.splitlines() if line.startswith("Dialogue")]


def test_pop_grows_each_phrase():
    (line,) = _lines("pop")
    assert "\\fscx70\\fscy70\\t(0,120,\\fscx100\\fscy100)" in line
    assert len(_lines("none")) == 1 and "fscx" not in _lines("none")[0]


def test_karaoke_lights_the_said_words_and_keeps_them():
    lines = _lines("karaoke")
    assert len(lines) == 3
    assert lines[0].endswith("{\\1c&H0078FF39}Hola{\\1c&H00FFFFFF} chicas ya")
    assert lines[2].endswith("{\\1c&H0078FF39}Hola chicas ya")
    yellow = _lines("karaoke", "yellow")
    assert "{\\1c&H000AD6FF} chicas ya" in yellow[0]          # back to the look's own yellow


def test_typewriter_hides_words_still_to_come_in_place():
    lines = _lines("typewriter")
    assert lines[0].endswith("Hola{\\alpha&HFF&} chicas ya") and lines[2].endswith("Hola chicas ya")


def _draft():
    words = [{"text": "Hola", "start": 0.2, "end": 0.6}, {"text": "chicas", "start": 1.4, "end": 1.9}]
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 4.0,
                          "text": "Hola chicas", "caption_text": "Hola chicas", "words": words, "selected": True}],
            "alternates": [], "discarded": []}


def test_draft_field_and_catalogue():
    assert "caption_animation" not in _json_safe(draft_from_dict(_draft()))
    assert _json_safe(draft_from_dict({**_draft(), "caption_animation": "karaoke"}))["caption_animation"] == "karaoke"
    with pytest.raises(ValueError):
        draft_from_dict({**_draft(), "caption_animation": "spin"})
    out = ae.apply_actions(_draft(), [{"type": "caption_settings", "animation": "typewriter"}], validate=draft_from_dict)
    assert out.not_done == [] and out.draft["caption_animation"] == "typewriter"
    bad = ae.apply_actions(_draft(), [{"type": "caption_settings", "animation": "spin"}], validate=draft_from_dict)
    assert bad.done == []


def test_render_plan_carries_the_animation():
    from cutsell_worker.render_plan import build_render_plan
    plan = build_render_plan(draft_from_dict({**_draft(), "caption_animation": "pop"}), {"src-1": "/tmp/x.mp4"})
    assert plan and all(seg.caption_animation == "pop" for seg in plan)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_animations_on_real_frames(tmp_path):
    from cutsell_worker import render

    def lit(animation, at):
        seg = SimpleNamespace(caption_text="Hola chicas ya", caption_preset="classic", duration_sec=1.2,
                              caption_cues=((0.0, 1.2, "Hola chicas ya"),), caption_cue_words=(tuple(WORDS),),
                              caption_font="anton", caption_x=None, caption_y=None, caption_scale=None,
                              caption_fonts_dir=None, caption_animation=animation)
        flt = render._caption_filter(seg, tmp_path / f"{animation}.mp4")
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=1080x1920:r=50:d=1.2",
                              "-vf", f"{flt},trim=start={at},setpts=PTS-STARTPTS,scale=270:480,format=gray",
                              "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return sum(1 for b in raw if b > 128)
    assert 0 < lit("typewriter", 0.1) < lit("typewriter", 1.0) * 0.6      # only "Hola" at first
    assert abs(lit("typewriter", 1.0) - lit("none", 1.0)) <= lit("none", 1.0) * 0.05
    assert lit("pop", 0.02) < lit("pop", 0.5) * 0.85                         # smaller while it pops in
    assert lit("karaoke", 1.0) < lit("none", 1.0)                            # said words green, not white
