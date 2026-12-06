"""6 Dec: colour adjustments (exposure, contrast, saturation, warmth, vignette) -- draft, catalogue and a real
ffmpeg render."""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker import color_adjust as ca
from cutsell_worker import render
from cutsell_worker.serde import draft_from_dict, result_to_dict as draft_to_dict


def _draft():
    words = [{"text": "hola", "start": 0.2, "end": 0.6}]
    return {"schema_version": "cutsell.v1", "project_id": "p", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "s", "source_order": 0, "start": 0.0, "end": 2.0,
                          "text": "hola", "caption_text": "hola", "words": words, "selected": True}],
            "alternates": [], "discarded": []}


def test_parse_round_trip_and_limits():
    adjust = ca.from_dict({"exposure": 0.3, "temperature": -0.4})
    assert ca.to_dict(adjust) == {"exposure": 0.3, "temperature": -0.4}
    assert ca.from_dict({"exposure": 0}) is None
    for bad in ({"exposure": 3}, {"vignette": -0.1}, {"glow": 1}, ["x"]):
        with pytest.raises(ValueError):
            ca.from_dict(bad)


def test_catalogue_adds_up_and_resets_and_the_draft_keeps_it():
    out = ae.apply_actions(_draft(), [{"type": "color", "saturation": 0.2, "temperature": 0.3},
                                      {"type": "color", "exposure": 0.1}], validate=draft_from_dict)
    assert out.not_done == [] and out.draft["color_adjust"] == {"saturation": 0.2, "temperature": 0.3, "exposure": 0.1}
    parsed = draft_from_dict(out.draft)
    assert draft_to_dict(parsed)["color_adjust"] == {"exposure": 0.1, "saturation": 0.2, "temperature": 0.3}
    reset = ae.apply_actions(out.draft, [{"type": "reset_color"}], validate=draft_from_dict)
    assert "color_adjust" not in reset.draft
    assert "color_adjust" not in draft_to_dict(draft_from_dict(_draft()))           # old drafts unchanged


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
@pytest.mark.parametrize("adjust,check", [
    ({"exposure": 1.0}, lambda base, out: out.mean() > base.mean() + 30),
    ({"saturation": -1.0}, lambda base, out: np.abs(out[..., 0] - out[..., 2]).mean() < 6),
    ({"temperature": 1.0}, lambda base, out: (out[..., 0] - out[..., 2]).mean() > (base[..., 0] - base[..., 2]).mean() + 15),
    ({"vignette": 1.0}, lambda base, out: out[:8, :8].mean() < base[:8, :8].mean() - 20),
])
def test_render_changes_the_picture(adjust, check):
    seg = SimpleNamespace(start=0.0, end=1.0, source_asset_id="a", transform_keyframes=(), zoom_keyframes=(),
                          color_adjust=ca.from_dict(adjust))

    def frame(chain):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=0x6699cc:s=64x64:d=0.2",
                              "-vf", ",".join(chain + ["format=rgb24"]), "-frames:v", "1", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(64, 64, 3).astype(float)
    base = frame(["fps=10"])
    out = frame([c for c in render._insert_zoom(["fps=10"], seg, width=64, height=64)])
    assert check(base, out)
