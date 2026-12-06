"""Mi kit: her files (with the rights tick and its time), rules and saved styles; used by Match through the
catalogue; a colour filter reaches the export. Storage and the model are faked."""
import json
import shutil
import subprocess
from pathlib import Path

import fakeredis
import pytest

from cutsell_worker import advanced_edit as ae
from cutsell_worker import kit_store
from cutsell_worker.serde import draft_from_dict


@pytest.fixture()
def redis(monkeypatch):
    client = fakeredis.FakeRedis()
    monkeypatch.setattr(kit_store, "_client", lambda client_=None: client)
    monkeypatch.setattr(kit_store, "kit_prefix", lambda user_id: f"uploads/{user_id}/kit/")
    import cutsell_worker.storage_routing as routing
    monkeypatch.setattr(routing, "is_readable_bucket", lambda bucket, current=None: bucket == "media")
    return client


def test_files_need_rights_type_size_and_her_own_folder(redis):
    good = "s3://media/uploads/u1/kit/logo/abc.png"
    item = kit_store.add_file("u1", kind="logo", uri=good, name="  My   logo ", size_bytes=2000, rights_confirmed=True)
    assert item["name"] == "My logo" and item["rights_at"]
    for kwargs, reason in (
        ({"rights_confirmed": False}, "rights"),
        ({"uri": "s3://media/uploads/u2/kit/logo/abc.png"}, "outside"),          # another creator's kit
        ({"uri": "s3://media/uploads/u1/kit/font/abc.png"}, "outside"),          # wrong kind folder
        ({"uri": "s3://other/uploads/u1/kit/logo/abc.png"}, "bucket"),
        ({"uri": "s3://media/uploads/u1/kit/logo/abc.exe"}, "must be one of"),
        ({"size_bytes": 99_000_000}, "at most"),
    ):
        args = {"kind": "logo", "uri": good, "name": "x", "size_bytes": 2000, "rights_confirmed": True, **kwargs}
        with pytest.raises(ValueError, match=reason):
            kit_store.add_file("u1", **args)
    assert len(kit_store.load("u1")["files"]) == 1
    kit_store.remove_file("u1", item["file_id"])
    assert kit_store.load("u1")["files"] == []


def test_rules_and_styles(redis):
    assert kit_store.set_rules("u1", "subtítulos amarillos\x00, logo al final " * 40) .startswith("subtítulos amarillos, logo")
    assert len(kit_store.load("u1")["rules"]) == kit_store.MAX_RULES
    style = kit_store.save_style("u1", name="Mi estilo", recipe={"captions": {"preset": "yellow", "words": 1},
                                                                 "hook": {"text": "about one video"},
                                                                 "transitions": {"style": "flash", "per_minute": 10}})
    saved = kit_store.load("u1")["styles"][0]
    assert saved["name"] == "Mi estilo" and "hook" not in saved["recipe"] and saved["recipe"]["captions"]["words"] == 1
    view = kit_store.for_claude(kit_store.load("u1"))
    assert "uri" not in json.dumps(view) and view["styles"][0]["style_id"] == style["style_id"]


def test_cube_parser_is_strict():
    rows = "\n".join(f"{r/1:.1f} {g/1:.1f} {b/1:.1f}" for b in range(2) for g in range(2) for r in range(2))
    assert kit_store.parse_cube(f"TITLE \"x\"\nLUT_3D_SIZE 2\n{rows}\n")[0] == 2
    for bad in ("LUT_3D_SIZE 2\n0 0 0\n", "LUT_1D_SIZE 4\n", f"LUT_3D_SIZE 2\n{rows}\n9 9 9\n",
                "LUT_3D_SIZE 99\n", "LUT_3D_SIZE 2\n" + "\n".join(["0 0"] * 8)):
        with pytest.raises(ValueError):
            kit_store.parse_cube(bad)


def _draft():
    words = [{"text": "Hola", "start": 0.2, "end": 0.6}, {"text": "chicas", "start": 1.4, "end": 1.9}]
    words_b = [{"text": "cuesta", "start": 5.5, "end": 6.0}, {"text": "29", "start": 6.0, "end": 6.4}]
    return {"schema_version": "cutsell.v1", "project_id": "p1", "strategy": "mixed", "diagnostics": {},
            "selected": [{"clip_id": "a", "source_asset_id": "src-1", "source_order": 0, "start": 0.0, "end": 4.0,
                          "text": "Hola chicas", "caption_text": "Hola chicas", "words": words, "selected": True},
                         {"clip_id": "b", "source_asset_id": "src-1", "source_order": 0, "start": 5.0, "end": 9.0,
                          "text": "cuesta 29", "caption_text": "cuesta 29", "words": words_b, "selected": True}],
            "alternates": [], "discarded": []}


KIT = {"rules": "yellow captions always",
       "styles": [{"style_id": "style_1", "name": "Rápido", "recipe": {"captions": {"preset": "yellow", "words": 1},
                                                                       "pace": {"max_pause": 0.2},
                                                                       "transitions": {"style": "whip_left", "per_minute": 30}}}],
       "files": [{"file_id": "kit_logo", "kind": "logo", "name": "Logo", "uri": "s3://media/kit/logo/l.png"},
                 {"file_id": "kit_snd", "kind": "sound", "name": "Whoosh", "uri": "s3://media/kit/sound/w.m4a"},
                 {"file_id": "kit_lut", "kind": "filter", "name": "Warm", "uri": "s3://media/kit/filter/w.cube"},
                 {"file_id": "kit_font", "kind": "font", "name": "Brand", "uri": "s3://media/kit/font/b.ttf"},
                 {"file_id": "kit_tr", "kind": "transition", "name": "Sparkle", "uri": "s3://media/kit/transition/s.mov"}]}


def test_apply_style_and_kit_files_through_the_catalogue():
    out = ae.apply_actions(_draft(), [{"type": "use_kit_file", "file_id": "kit_logo", "start": 0, "end": 3},
                                      {"type": "use_kit_file", "file_id": "kit_snd", "at": 1.0},
                                      {"type": "use_kit_file", "file_id": "kit_lut"},
                                      {"type": "use_kit_file", "file_id": "kit_tr", "at": 4.0},
                                      {"type": "apply_style", "style_id": "style_1"}],
                           validate=draft_from_dict, kit=KIT)
    assert out.not_done == [], out.not_done
    d = out.draft
    assert d["caption_preset"] == "yellow" and d["caption_words"] == 1 and d["transitions"]
    assert [p["kind"] for p in d[ae.PENDING_KIT]] == ["logo", "sound", "filter", "transition"]
    bad = ae.apply_actions(_draft(), [{"type": "apply_style", "style_id": "nope"},
                                      {"type": "caption_settings", "font": "kit:kit_logo"},
                                      {"type": "use_kit_file", "file_id": "stolen"}], kit=KIT)
    assert bad.done == [] and len(bad.not_done) == 3


def test_her_rules_and_kit_go_to_claude_without_links():
    seen = {}

    def model(system, user):
        seen["user"] = json.loads(user)
        return json.dumps({"actions": []})
    ae.handle_request("pon mi logo", _draft(), model, kit=KIT)
    assert seen["user"]["her_kit"]["rules"] == "yellow captions always"
    assert "s3://" not in json.dumps(seen["user"])


class FakeIO:
    def __init__(self, tmp):
        self.tmp, self.copied = tmp, []

    def download(self, uri, destination):
        name = Path(uri).name
        if name.endswith(".cube"):
            rows = "\n".join("0.5 0.4 0.3" for _ in range(8))
            Path(destination).write_text(f"LUT_3D_SIZE 2\n{rows}\n")
        elif name.endswith(".mov"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=red@0.5:s=320x568:d=1,format=yuva444p10le", "-c:v", "prores_ks",
                            "-profile:v", "4444", destination], check=True)
        elif name.endswith(".ttf"):
            shutil.copy(FONTS / "Anton-Regular.ttf", destination)      # a real font file stands in for hers
        else:
            Path(destination).write_bytes(b"x")
        return destination

    def copy_into_project(self, uri, name):
        self.copied.append(uri)
        return f"s3://media/uploads/u/p1/kit/{name}"

    def register_audio(self, local):
        return "tla_123", 1.5

    def upload(self, local, name):
        assert Path(local).stat().st_size > 0
        return f"s3://media/uploads/u/p1/kit/{name}"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_match_job_uses_her_kit_files(tmp_path):
    from cutsell_worker.match_job import run_match_request

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": _draft(), "revision": 1}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": expected_revision + 1}

    model = lambda s, u: json.dumps({"actions": [   # noqa: E731
        {"type": "use_kit_file", "file_id": "kit_logo", "start": 0, "end": 3},
        {"type": "use_kit_file", "file_id": "kit_snd", "at": 1.0},
        {"type": "use_kit_file", "file_id": "kit_lut"},
        {"type": "use_kit_file", "file_id": "kit_tr", "at": 4.0}]})
    store, io = Store(), FakeIO(tmp_path)
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "mi logo, mi sonido, mi filtro"},
                            call_model=model, store=store, kit=KIT, io=io)
    assert out["not_done"] == [], out["not_done"]
    d = store.saved[-1]
    assert "_pending_kit" not in d
    logo = next(o for o in d["media_overlays"] if o["overlay_id"].startswith("kit-logo"))
    assert logo["kind"] == "photo" and logo["uri"].startswith("s3://media/uploads/u/p1/kit/")
    assert d["audio_clips"][0]["asset_id"] == "tla_123" and d["audio_clips"][0]["kind"] == "music"
    assert d["color_filter"]["uri"].endswith("kit_lut.cube")
    tr = next(o for o in d["media_overlays"] if o["overlay_id"].startswith("kit-transition"))
    assert tr["matte"] == "side_by_side" and tr["start"] < 4.0 < tr["end"]
    parsed = draft_from_dict(d)
    assert parsed.color_filter_uri.endswith(".cube")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_transition_without_transparency_is_refused(tmp_path):
    from cutsell_worker.match_job import transition_to_matte
    plain = tmp_path / "plain.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:s=320x568:d=1",
                    str(plain)], check=True)
    with pytest.raises(ValueError, match="transparent"):
        transition_to_matte(str(plain), str(tmp_path / "out.mp4"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_color_filter_reaches_the_render(tmp_path):
    from types import SimpleNamespace
    from cutsell_worker import render
    cube = tmp_path / "warm.cube"
    cube.write_text("LUT_3D_SIZE 2\n" + "\n".join("1.0 0.0 0.0" for _ in range(8)) + "\n")   # everything red
    seg = SimpleNamespace(start=0.0, end=1.0, source_asset_id="a", transform_keyframes=(), zoom_keyframes=(),
                          color_lut_path=str(cube))
    chain = render._insert_zoom([f"[0:v]scale=64:64", "fps=10"], seg, width=64, height=64)
    assert any(c.startswith("lut3d=") for c in chain)
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=white:s=64x64:d=0.2", "-vf",
                          ",".join(c for c in chain if not c.startswith("[")) + ",format=rgb24", "-frames:v", "1",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    assert out[0] > 200 and out[1] < 40 and out[2] < 40


FONTS = Path(__file__).resolve().parents[1] / "cutsell_worker" / "fonts"


def test_her_font_in_the_captions_through_the_catalogue():
    out = ae.apply_actions(_draft(), [{"type": "caption_settings", "font": "kit:kit_font", "preset": "yellow"}],
                           validate=draft_from_dict, kit=KIT)
    assert out.not_done == [], out.not_done
    assert [p["kind"] for p in out.draft[ae.PENDING_KIT]] == ["font"] and out.draft["caption_preset"] == "yellow"
    same = ae.apply_actions(_draft(), [{"type": "use_kit_file", "file_id": "kit_font"}], kit=KIT)
    assert same.not_done == [] and same.draft[ae.PENDING_KIT][0]["kind"] == "font"
    # one of CutSell's fonts afterwards replaces hers
    mine = {**_draft(), "caption_font_file": {"uri": "s3://media/uploads/u/p1/kit/kit_font.ttf", "family": "Anton"}}
    back = ae.apply_actions(mine, [{"type": "caption_settings", "font": "poppins"}], validate=draft_from_dict, kit=KIT)
    assert "caption_font_file" not in back.draft and back.draft["caption_font"] == "poppins"


def test_caption_font_file_round_trips_and_is_checked():
    from cutsell_worker.serde import result_to_dict  # noqa: F401  (the serializer used for stored drafts)
    from cutsell_worker.serde import _json_safe
    d = {**_draft(), "caption_font_file": {"uri": "s3://media/uploads/u/p1/kit/f.otf", "family": "Brand Sans",
                                           "file_id": "kit_font", "name": "Brand"}}
    parsed = draft_from_dict(d)
    assert parsed.caption_font_file["family"] == "Brand Sans"
    assert _json_safe(parsed)["caption_font_file"]["uri"].endswith(".otf")
    assert "caption_font_file" not in _json_safe(draft_from_dict(_draft()))
    for bad in ({"uri": "s3://m/x.png", "family": "A"}, {"uri": "s3://m/x.ttf", "family": ""},
                {"uri": "s3://m/x.ttf", "family": "A,B"}, "x"):
        with pytest.raises(ValueError):
            draft_from_dict({**_draft(), "caption_font_file": bad})


def test_font_file_must_really_be_a_font(tmp_path):
    assert kit_store.check_font_file(str(FONTS / "Anton-Regular.ttf")) == "Anton"
    assert kit_store.check_font_file(str(FONTS / "Inter-Bold.otf")) == "Inter"
    fake = tmp_path / "fake.ttf"
    fake.write_bytes(b"not a font at all")
    with pytest.raises(ValueError):
        kit_store.check_font_file(str(fake))


def test_match_job_puts_her_font_on_the_captions(tmp_path):
    from cutsell_worker.match_job import run_match_request

    class Store:
        saved = []

        def get_draft_snapshot(self, **_):
            return {"draft": _draft(), "revision": 1}

        def save_draft_snapshot(self, *, draft, expected_revision, **_):
            self.saved.append(draft)
            return {"revision": expected_revision + 1}

    model = lambda s, u: json.dumps({"actions": [{"type": "caption_settings", "font": "kit:kit_font"}]})  # noqa: E731
    store = Store()
    out = run_match_request({"user_id": "u", "project_id": "p1", "request": "subtítulos con mi letra"},
                            call_model=model, store=store, kit=KIT, io=FakeIO(tmp_path))
    assert out["not_done"] == [], out["not_done"]
    font = store.saved[-1]["caption_font_file"]
    assert font["family"] == "Anton" and font["uri"] == "s3://media/uploads/u/p1/kit/kit_font.ttf"
    assert draft_from_dict(store.saved[-1]).caption_font_file["family"] == "Anton"


def test_caption_ass_uses_her_font():
    from cutsell_worker.caption_render import build_caption_ass, font_spec
    assert font_spec("kit:Brand Sans") == ("Brand Sans", 96, 0)
    assert font_spec("kit:") == font_spec("montserrat")
    body = build_caption_ass([(0.0, 1.0, "Hola chicas")], [], preset="classic", duration_sec=1.0, font="kit:Brand Sans")
    assert "Style: Caption,Brand Sans,96," in body


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg")
def test_her_font_reaches_the_rendered_captions(tmp_path, monkeypatch):
    """Her font is drawn: a face only in her kit folder (renamed copy) gives the same pixels as that face drawn from
    CutSell's folder, and different pixels from the default face."""
    from types import SimpleNamespace
    from cutsell_worker import export_job, render

    def fake_download(uri, destination):
        shutil.copy(FONTS / "Pacifico_400Regular.ttf", destination)
        return destination
    monkeypatch.setattr(export_job, "download_source", fake_download)
    monkeypatch.setattr("cutsell_worker.uploads.scoped_upload_prefix", lambda **_: "uploads/u/p1/")
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Seg:
        caption_font: str = "montserrat"
        caption_fonts_dir: str | None = None
    (out,) = export_job._with_caption_font((Seg(),), {"uri": "s3://media/uploads/u/p1/kit/f.ttf"}, user_id="u",
                                           project_id="p1", directory=str(tmp_path))
    assert out.caption_font == "kit:Pacifico" and (Path(out.caption_fonts_dir) / "Anton-Regular.ttf").exists()
    with pytest.raises(ValueError):
        export_job._with_caption_font((Seg(),), {"uri": "s3://media/uploads/OTHER/p9/kit/f.ttf"}, user_id="u",
                                      project_id="p1", directory=str(tmp_path))

    def frame(font, fonts_dir):
        part = tmp_path / f"part-{abs(hash((font, fonts_dir)))}.mp4"
        seg = SimpleNamespace(caption_text="Hola chicas", caption_preset="classic", duration_sec=1.0,
                              caption_cues=((0.0, 1.0, "Hola chicas"),), caption_cue_words=(), caption_font=font,
                              caption_x=None, caption_y=None, caption_scale=None, caption_fonts_dir=fonts_dir,
                              captions_enabled=True)
        flt = render._caption_filter(seg, part) if hasattr(render, "_caption_filter") else None
        assert flt and "subtitles=" in flt
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=1080x1920:d=0.5",
                               "-vf", flt + ",scale=270:480,format=gray", "-frames:v", "1", "-f", "rawvideo", "-"],
                              capture_output=True, check=True).stdout
    hers = frame(out.caption_font, out.caption_fonts_dir)
    ours = frame("kit:Pacifico", str(FONTS))
    default = frame("montserrat", None)
    assert sum(hers) > 0 and hers == ours and hers != default
