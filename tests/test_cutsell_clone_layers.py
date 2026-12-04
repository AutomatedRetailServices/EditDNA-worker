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
