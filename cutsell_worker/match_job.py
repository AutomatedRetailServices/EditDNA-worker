"""Match v1 / Advanced edit (PO 5 Dec 2026): one written request ("subtítulos amarillos, zoom cuando digo 29")
applied to a project's saved draft.

The worker reads the draft, asks Claude for actions from the catalogue (advanced_edit.py), applies the ones that
check out and saves the result as ONE autosave step, so the editor's Undo takes the whole request back. The job
result is what the app shows in the chat: what was done, what was not and why, and a question when the request
was unclear.

Block 2 (5 Dec): with a reference video (`reference_uri`, uploaded to her project, `reference_consent` true) the
worker MEASURES its style (reference_style.py), asks Claude to look at 16 frames and choose among CutSell's real
options, and applies the recipe on HER words -- then her written request on top -- all as the same one Undo step.
The job answers what was copied and what could not be. The reference itself never enters her video.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from . import advanced_edit, duplicate_me, reference_style

_LOG = logging.getLogger("cutsell.match")

REFERENCE_NOT_YET = "Copying a reference's style is coming soon. I used your words for now."


def claude_call(model: Optional[str] = None) -> tuple[Callable[[str, str], str], dict]:
    """A (system, user) -> text function on the same Anthropic client the Mix uses, plus a usage dict it fills."""
    from .mix_engine import call_anthropic, cost_usd, model_name
    chosen = model or model_name()
    usage: dict = {"model": chosen, "calls": 0, "cost_usd": 0.0}

    def call(system: str, user: str) -> str:
        body = {"model": chosen, "max_tokens": 2000, "system": system,
                "messages": [{"role": "user", "content": user}]}
        text, used = call_anthropic(body, attempts=2)
        usage["calls"] += 1
        usage["cost_usd"] = round(usage["cost_usd"] + cost_usd(chosen, used), 5)
        return text
    return call, usage


def claude_vision_call(usage: dict, model: Optional[str] = None) -> Callable[[str, list], str]:
    """(system, content blocks with images) -> text, adding to the same usage dict."""
    from .mix_engine import call_anthropic, cost_usd, model_name
    chosen = model or usage.get("model") or model_name()
    usage["model"] = chosen

    def call(system: str, content: list) -> str:
        body = {"model": chosen, "max_tokens": 1500, "system": system,
                "messages": [{"role": "user", "content": content}]}
        text, used = call_anthropic(body, attempts=2)
        usage["calls"] = int(usage.get("calls") or 0) + 1
        usage["cost_usd"] = round(float(usage.get("cost_usd") or 0.0) + cost_usd(chosen, used), 5)
        return text
    return call


def _reference_transcriber(language_hint=None):
    """The reference's own words, only to measure its pace (Deepgram, ~0.006 USD per 90 s). No sound = none."""
    def transcribe(video_path: str) -> dict:
        from .simple_engine.asr import transcribe_words
        wav = str(Path(video_path).with_suffix(".pace.wav"))
        done = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-t",
                               str(reference_style.MAX_REFERENCE_SECONDS), "-i", video_path, "-vn", "-ac", "1",
                               "-ar", "16000", wav], capture_output=True, timeout=300)
        if done.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 2000:
            return {"words": []}
        return transcribe_words(wav, language_hint=language_hint)
    return transcribe


def copy_reference(draft: dict, reference_path: str, *, call_vision: Callable[[str, list], str],
                   transcribe: Optional[Callable] = None, validate=None) -> dict:
    """Measure the reference, get the recipe, apply it on her edit. -> {draft, copied, not_copied, not_done,
    recipe, measures}. Nothing here keeps the reference's words or pictures."""
    measures = reference_style.measure(reference_path, transcribe=transcribe)
    recipe = reference_style.ask_claude_for_recipe(measures, advanced_edit.summary(draft), call_vision)
    measures.frames_jpeg = []                              # the pictures are gone as soon as Claude has looked
    copied: list = []
    not_done: list = []
    current = draft
    for stage in (reference_style.recipe_actions, reference_style.recipe_actions_after_pace):
        for label, actions in stage(recipe, advanced_edit.summary(current)):
            step = advanced_edit.apply_actions(current, actions, validate=validate)
            not_done += step.not_done
            if step.done:
                current = step.draft
                copied.append(label)
    out = dict(current)
    diagnostics = dict(out.get("diagnostics") or {})
    diagnostics["match_recipe"] = recipe                      # numbers and option names only
    out["diagnostics"] = diagnostics
    return {"draft": out, "copied": copied, "not_copied": list(recipe.get("not_copied") or []),
            "not_done": not_done, "recipe": recipe, "measures": measures.public()}


def draw_pending_graphics(draft: dict, *, user_id: str, project_id: str,
                          make: Optional[Callable] = None, upload: Optional[Callable] = None) -> tuple[dict, list, list]:
    """The graphics the actions asked for: drawn (motion_graphics.make_graphic), uploaded to her project and put
    in the edit as their own lines. -> (draft, done lines, not done lines). Nothing pending = unchanged."""
    from . import motion_graphics as mg
    pending = list(draft.pop(advanced_edit.PENDING, None) or [])
    if not pending:
        return draft, [], []
    if make is None:
        make = mg.make_graphic
    if upload is None:
        def upload(local: str, name: str) -> str:
            from .mix_job import _prefix, _put
            return _put(local, f"{_prefix(user_id, project_id)}graphics/{name}", "video/mp4")
    done, failed = [], []
    overlays = [o for o in draft.get("media_overlays") or [] if isinstance(o, dict)]
    layer = max([int(o.get("layer") or 0) for o in overlays] + [0]) + 1
    browser = owner = None
    try:
        if make is mg.make_graphic:
            from playwright.sync_api import sync_playwright
            owner = sync_playwright().start()
            browser = owner.chromium.launch(args=["--disable-gpu", "--no-sandbox"])
        with tempfile.TemporaryDirectory(prefix="match-gfx-") as directory:
            for item in pending:
                try:
                    spec = mg.spec_from_dict(item["spec"])
                    kit_font = item["spec"].get("kit_font")
                    if kit_font:
                        from dataclasses import replace
                        font_local = kit_io().download(kit_font["uri"], str(Path(directory) / f"{kit_font['file_id']}{Path(kit_font['uri']).suffix}"))
                        spec = replace(spec, font_file=Path(font_local).as_uri())
                    photo = item["spec"].get("photo")
                    if photo:
                        from dataclasses import replace
                        photo_local = kit_io().download(photo["uri"], str(Path(directory) / f"photo-{re.sub(r'[^A-Za-z0-9_-]', '', str(photo['media_id']))}{Path(photo['uri'].split('?')[0]).suffix or '.jpg'}"))
                        spec = replace(spec, photo_file=Path(photo_local).as_uri())
                    import hashlib
                    digest = hashlib.sha256(json.dumps(spec.as_dict(), sort_keys=True).encode()).hexdigest()[:12]
                    local = str(Path(directory) / f"{item['overlay_id']}.mp4")
                    if browser is not None:
                        local, spec = make(spec, local, browser=browser)
                    else:
                        local, spec = make(spec, local)
                    uri = upload(local, f"{item['overlay_id']}-{digest}.mp4")
                except Exception as exc:     # mg.GraphicError says why; anything else is reported plainly
                    failed.append(str(exc)[:160] if isinstance(exc, mg.GraphicError)
                                  else f"the {item['spec'].get('template', 'graphic')} graphic could not be drawn")
                    if not item.get("replace"):          # a screen that is not drawn does not move her video either
                        draft["keyframes"] = [k for k in draft.get("keyframes") or []
                                              if str(k.get("group") or "") != advanced_edit.camera_group(item["overlay_id"])]
                    continue
                previous = next((o for o in overlays if str(o.get("overlay_id")) == item["overlay_id"]), None)
                new = mg.overlay_for(spec, overlay_id=item["overlay_id"], uri=uri, start=float(item["start"]),
                                     layer=int(previous.get("layer") or layer) if previous else layer)
                if item["spec"].get("kit_font"):
                    new["motion_graphic"]["kit_font"] = dict(item["spec"]["kit_font"])
                if item["spec"].get("photo"):
                    new["motion_graphic"]["photo"] = dict(item["spec"]["photo"])
                if previous is not None:
                    overlays[overlays.index(previous)] = new
                else:
                    overlays.append(new)
                    layer += 1
                done.append(item["overlay_id"])
    finally:
        if owner is not None:
            browser.close()
            owner.stop()
    draft["media_overlays"] = overlays
    return draft, done, failed


class KitIO:
    """Storage steps for her kit files (tests pass a fake)."""

    def __init__(self, user_id: str = "", project_id: str = ""):
        self.user_id, self.project_id = user_id, project_id

    def download(self, uri: str, destination: str) -> str:
        from .storage import download_source
        return download_source(uri, destination)

    def copy_into_project(self, uri: str, name: str) -> str:
        """Her kit file copied into THIS project's storage (the export only reads the project's own files). Pictures
        go to the project's overlay folder: only there a .png is accepted as a picture on top (overlay_uploads)."""
        from .config import load_runtime_config
        from .mix_job import _prefix
        from .overlay_uploads import overlay_prefix
        from .storage import parse_s3_uri
        from .timeline_asset_s3 import _client
        bucket, key = parse_s3_uri(uri)
        target = load_runtime_config().s3_bucket
        if Path(name).suffix.lower() in (".png", ".jpg", ".jpeg"):
            new_key = f"{overlay_prefix(user_id=self.user_id, project_id=self.project_id)}kit/{name}"
        else:
            new_key = f"{_prefix(self.user_id, self.project_id)}kit/{name}"
        _client().copy_object(Bucket=target, Key=new_key, CopySource={"Bucket": bucket, "Key": key})
        return f"s3://{target}/{new_key}"

    def register_audio(self, local: str) -> tuple[str, float]:
        from . import timeline_asset_registry_store as store
        from .timeline_asset_s3 import s3_persister
        asset = store.create_voice_over_asset(user_id=self.user_id, project_id=self.project_id,
                                              local_source_path=local,
                                              persist_media=s3_persister(user_id=self.user_id, project_id=self.project_id))
        if str(getattr(asset.qualification_status, "value", asset.qualification_status)).lower() != "ready":
            raise ValueError("that sound could not be read")
        return asset.asset_id, float(asset.duration_sec)

    def upload(self, local: str, name: str) -> str:
        from .mix_job import _prefix, _put
        return _put(local, f"{_prefix(self.user_id, self.project_id)}kit/{name}", "video/mp4")

    def upload_picture(self, local: str, name: str) -> str:
        """A picture made by Match (Duplícate's empty room), in the project's overlay folder: the green screen
        background is read (and signed for the iPhone) only from there."""
        from .mix_job import _put
        from .overlay_uploads import overlay_prefix
        return _put(local, f"{overlay_prefix(user_id=self.user_id, project_id=self.project_id)}match/{name}", "image/jpeg")

    def upload_overlay_video(self, local: str, name: str) -> str:
        """A short video made by Match for the iPhone to play (Duplícate's listening loops), in the overlay folder."""
        from .mix_job import _put
        from .overlay_uploads import overlay_prefix
        return _put(local, f"{overlay_prefix(user_id=self.user_id, project_id=self.project_id)}match/{name}", "video/mp4")

    def upload_source(self, local: str, name: str) -> str:
        """A video Match made from her footage (freeze / reverse), stored as one of this project's sources."""
        from .mix_job import _prefix, _put
        return _put(local, f"{_prefix(self.user_id, self.project_id)}match/{name}", "video/mp4")


_KIT_IO: Optional[KitIO] = None


def kit_io() -> KitIO:
    return _KIT_IO or KitIO()


def transition_to_matte(source: str, destination: str, *, max_seconds: float = 2.0) -> tuple[str, float]:
    """Her transition video with transparency -> the side-by-side matte layer (picture | alpha). A video with no
    transparency would cover her whole video, so it is refused (said, never faked)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=pix_fmt,codec_name:format=duration", "-of", "json", source],
                           capture_output=True, text=True, timeout=60)
    info = json.loads(probe.stdout or "{}")
    stream = (info.get("streams") or [{}])[0]
    pix = str(stream.get("pix_fmt") or "")
    codec = str(stream.get("codec_name") or "")
    has_alpha = any(t in pix for t in ("yuva", "rgba", "argb", "bgra", "abgr", "gbrap", "ya")) or codec in ("vp8", "vp9") and "a" in pix
    if not has_alpha:
        raise ValueError("your transition needs a transparent background (a .mov with alpha)")
    seconds = min(max_seconds, float((info.get("format") or {}).get("duration") or max_seconds))
    decoder = ["-c:v", "libvpx-vp9"] if codec == "vp9" else (["-c:v", "libvpx"] if codec == "vp8" else [])
    graph = ("[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black@0,"
             "format=rgba,split[c][a];[a]alphaextract,format=rgb24[m];[c]format=rgb24[p];[p][m]hstack,format=yuv420p")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *decoder, "-i", source, "-t", f"{seconds:.3f}",
                    "-filter_complex", graph, "-an", "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart",
                    destination], check=True, capture_output=True, timeout=300)
    return destination, seconds


def use_pending_kit(draft: dict, *, user_id: str, project_id: str, io: Optional[KitIO] = None) -> tuple[dict, list, list]:
    """Her kit files the actions asked for, copied / registered into this project and placed in the edit."""
    pending = list(draft.pop(advanced_edit.PENDING_KIT, None) or [])
    if not pending:
        return draft, [], []
    io = io or KitIO(user_id, project_id)
    done, failed = [], []
    overlays = [o for o in draft.get("media_overlays") or [] if isinstance(o, dict)]
    audio = [a for a in draft.get("audio_clips") or [] if isinstance(a, dict)]
    layer = max([int(o.get("layer") or 0) for o in overlays] + [0]) + 1
    with tempfile.TemporaryDirectory(prefix="match-kit-") as directory:
        for n, item in enumerate(pending, start=1):
            kind = item["kind"]
            suffix = Path(item["uri"]).suffix.lower()
            try:
                if kind in ("logo", "sticker"):
                    uri = io.copy_into_project(item["uri"], f"{item['file_id']}{suffix}")
                    ids = {str(o.get("overlay_id")) for o in overlays}
                    overlay_id = advanced_edit._new_id(f"kit-{kind}", list(ids))
                    total = advanced_edit.duration(draft)          # the edit may have got shorter after the action
                    start = min(float(item["start"]), max(0.0, total - 0.2))
                    overlays.append({"overlay_id": overlay_id, "kind": "photo", "uri": uri, "start": round(start, 3),
                                     "end": round(max(start + 0.2, min(float(item["end"]), total)), 3),
                                     "x": item["x"], "y": item["y"], "width": item["width"],
                                     "layer": layer, "layout": "float", "edge": "sharp"})
                    layer += 1
                elif kind in ("sound", "music"):
                    local = io.download(item["uri"], str(Path(directory) / f"{item['file_id']}{suffix}"))
                    asset_id, seconds = io.register_audio(local)
                    total = advanced_edit.duration(draft)
                    length = min(seconds, max(0.2, total - float(item["start"]) + 0.5))
                    ids = [str(a.get("audio_id")) for a in audio]
                    audio.append({"audio_id": advanced_edit._new_id(f"kit-{kind}", ids), "kind": "music",
                                  "start": item["start"], "source_in": 0.0, "source_out": round(length, 3),
                                  "asset_id": asset_id, "volume": item["volume"], "duck_video": False})
                elif kind == "filter":
                    from .kit_store import parse_cube
                    local = io.download(item["uri"], str(Path(directory) / f"{item['file_id']}.cube"))
                    parse_cube(Path(local).read_text(encoding="utf-8"))
                    uri = io.copy_into_project(item["uri"], f"{item['file_id']}.cube")
                    draft["color_filter"] = {"uri": uri, "file_id": item["file_id"], "name": item.get("name")}
                elif kind == "font":
                    from .kit_store import check_font_file
                    local = io.download(item["uri"], str(Path(directory) / f"{item['file_id']}{suffix}"))
                    family = check_font_file(local)
                    uri = io.copy_into_project(item["uri"], f"{item['file_id']}{suffix}")
                    draft["caption_font_file"] = {"uri": uri, "family": family, "file_id": item["file_id"],
                                                  "name": item.get("name") or family}
                elif kind == "transition":
                    local = io.download(item["uri"], str(Path(directory) / f"{item['file_id']}{suffix}"))
                    matte, seconds = transition_to_matte(local, str(Path(directory) / f"{item['file_id']}-matte.mp4"))
                    uri = io.upload(matte, f"{item['file_id']}-matte.mp4")
                    start = max(0.0, float(item["cut"]) - seconds / 2)
                    ids = {str(o.get("overlay_id")) for o in overlays}
                    overlays.append({"overlay_id": advanced_edit._new_id("kit-transition", list(ids)), "kind": "video",
                                     "uri": uri, "start": round(start, 3), "end": round(start + seconds, 3), "x": 0.5,
                                     "y": 0.5, "width": 1.0, "source_start": 0.0, "source_end": None, "mute_audio": False,
                                     "layer": layer, "layout": "full", "edge": "sharp", "matte": "side_by_side"})
                    layer += 1
                done.append(item["file_id"])
            except Exception as exc:
                failed.append(f"your {kind} \"{item.get('name') or ''}\": " + (str(exc)[:120] if isinstance(exc, ValueError)
                                                                                  else "could not be used"))
    draft["media_overlays"] = overlays
    draft["audio_clips"] = audio
    return draft, done, failed


def project_media(sources) -> list:
    """Her photos and videos of this project, for add_broll (ids, kinds, names, lengths; the links stay here)."""
    out = []
    for s in sources or []:
        if not isinstance(s, dict) or not s.get("uri") or not s.get("source_asset_id"):
            continue
        ext = Path(str(s["uri"])).suffix.lower()
        kind = "photo" if ext in (".jpg", ".jpeg") else "video" if ext in (".mp4", ".mov", ".m4v", ".webm") else None
        if kind:
            out.append({"media_id": str(s["source_asset_id"]), "kind": kind, "uri": str(s["uri"]),
                        "name": str(s.get("original_name") or "")[:60],
                        "seconds": round(float(s.get("duration_sec") or 0), 2) or None})
    return out[:40]


ADDED_VIDEO_ID = "new-video"


def added_video_media(payload: dict):
    """The second video she attached in Match ("Add it to my video", 7 Dec): her media, first in the list."""
    uri = str(payload.get("added_video_uri") or "")
    if not uri or Path(uri).suffix.lower() not in (".mp4", ".mov", ".m4v", ".webm"):
        return None
    try:
        seconds = round(float(payload.get("added_video_seconds") or 0), 2) or None
    except (TypeError, ValueError):
        seconds = None
    return {"media_id": ADDED_VIDEO_ID, "kind": "video", "uri": uri, "name": "new video",
            "seconds": seconds}


def _even_scale() -> str:
    return "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1,format=yuv420p"


def freeze_video(source: str, at: float, seconds: float, destination: str) -> str:
    """One frame of her video at `at`, held for `seconds`, with a silent sound track."""
    frame = str(Path(destination).with_suffix(".png"))
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, at):.3f}", "-i", source,
                    "-frames:v", "1", frame], check=True, capture_output=True, timeout=120)
    if not Path(frame).exists():
        raise ValueError("no picture at that moment")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-i", frame,
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{seconds:.3f}", "-vf", _even_scale(),
                    "-c:v", "libx264", "-crf", "18", "-r", "30", "-c:a", "aac", "-shortest", "-movflags", "+faststart",
                    destination], check=True, capture_output=True, timeout=300)
    return destination


def reverse_video(source: str, start: float, end: float, destination: str) -> str:
    """Her video from `start` to `end`, played backwards, silent."""
    length = max(0.1, end - start)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
                    "-i", source, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "1:a:0",
                    "-vf", "reverse," + _even_scale(), "-t", f"{length:.3f}", "-c:v", "libx264", "-crf", "18",
                    "-r", "30", "-c:a", "aac", "-movflags", "+faststart", destination],
                   check=True, capture_output=True, timeout=600)
    return destination


def make_pending_media(draft: dict, sources: list, *, user_id: str, project_id: str,
                       io: Optional[KitIO] = None) -> tuple[dict, list, list]:
    """Freeze frames and backwards parts the actions asked for: made from her own footage, stored as sources of
    this project. One that cannot be made is taken out again (the part it replaced comes back)."""
    pending = list(draft.pop(advanced_edit.PENDING_MEDIA, None) or [])
    if not pending:
        return draft, [], []
    io = io or KitIO(user_id, project_id)
    uris = {str(s.get("source_asset_id")): str(s.get("uri") or "") for s in list(sources or []) + list(
        draft.get("broll_sources") or []) if isinstance(s, dict)}
    done, failed, local = [], [], {}
    with tempfile.TemporaryDirectory(prefix="match-media-") as directory:
        for n, item in enumerate(pending, start=1):
            new_id = item["clip_id"]
            try:
                sid = item["source_asset_id"]
                if not uris.get(sid):
                    raise ValueError("that part's video is not available")
                if sid not in local:
                    local[sid] = io.download(uris[sid], str(Path(directory) / f"src-{len(local)}{Path(uris[sid]).suffix or '.mp4'}"))
                made = str(Path(directory) / f"{new_id}.mp4")
                if item["kind"] == "freeze":
                    freeze_video(local[sid], float(item["at"]), float(item["seconds"]), made)
                else:
                    reverse_video(local[sid], float(item["start"]), float(item["end"]), made)
                uri = io.upload_source(made, f"{new_id}.mp4")
                draft["broll_sources"] = [{**s, "uri": uri} if s.get("source_asset_id") == f"src_{new_id}" else s
                                          for s in draft.get("broll_sources") or []]
                done.append(new_id)
            except Exception as exc:
                failed.append(f"{item['kind']}: " + (str(exc)[:120] if isinstance(exc, ValueError) else "could not be made"))
                selected = []
                for clip in draft.get("selected") or []:
                    if clip.get("clip_id") != new_id:
                        selected.append(clip)
                    elif item.get("replaced"):
                        selected.append(item["replaced"])
                draft["selected"] = selected
                draft["broll_sources"] = [s for s in draft.get("broll_sources") or []
                                          if s.get("source_asset_id") != f"src_{new_id}"]
    return draft, done, failed


#: What the editor may ask for directly (no model): graphic text / look, removing a graphic.
DIRECT_ACTIONS = ("update_graphic", "remove_graphic")


def run_match_request(payload: dict, *, call_model: Optional[Callable[[str, str], str]] = None,
                      store=None, fetch: Optional[Callable] = None, call_vision=None, transcribe=None,
                      make_graphic=None, upload_graphic=None, kit=None, io: Optional[KitIO] = None) -> dict:
    """payload: user_id, project_id, request (text), and optionally reference_uri (+ reference_consent) to copy a
    reference's style. Returns the chat answer."""
    from .serde import draft_from_dict
    if store is None:
        from . import draft_store as store
    user_id = str(payload["user_id"]); project_id = str(payload["project_id"])
    request = str(payload.get("request") or "")[:300]
    snapshot = store.get_draft_snapshot(user_id=user_id, project_id=project_id)
    draft = dict(snapshot["draft"]); revision = int(snapshot.get("revision") or 0)
    usage: dict = {}
    if call_model is None:
        call_model, usage = claude_call()
    if kit is None:
        try:
            from . import kit_store
            kit = kit_store.load(user_id)
        except Exception:            # no kit (or Redis hiccup): Match works without it
            kit = {}
    media = project_media(snapshot.get("sources") or [])
    added = added_video_media(payload)
    if added:
        media = [added] + media
    if media:
        kit = {**(kit or {}), "media": media}
    copied: list = []
    not_copied: list = []
    reference_not_done: list = []
    measures: dict = {}
    reference_uri = str(payload.get("reference_uri") or "")
    if reference_uri and payload.get("reference_consent") is True:
        if fetch is None:
            from .mix_job import _fetch as fetch
        if call_vision is None:
            call_vision = claude_vision_call(usage if usage else {"model": None, "calls": 0, "cost_usd": 0.0})
        try:
            with tempfile.TemporaryDirectory(prefix="match-ref-") as directory:
                local = fetch(reference_uri, str(Path(directory) / f"reference{Path(reference_uri).suffix or '.mp4'}"))
                copy = copy_reference(draft, local, call_vision=call_vision,
                                      transcribe=transcribe or _reference_transcriber(payload.get("language_hint")),
                                      validate=draft_from_dict)
            draft = copy["draft"]
            from datetime import datetime, timezone
            diagnostics = dict(draft.get("diagnostics") or {})
            # her "I use this video only as a style reference", with the time (proof of consent; no file kept)
            diagnostics["match_reference_consent"] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            draft["diagnostics"] = diagnostics
            copied, not_copied, measures = copy["copied"], copy["not_copied"], copy["measures"]
            reference_not_done = copy["not_done"]
        except ValueError as exc:
            not_copied = ["That reference is too short (it needs 3 to 90 seconds)." if "short" in str(exc)
                          else "I couldn't read that reference video."]
        except Exception as exc:
            _LOG.warning("match_reference_failed %s", exc.__class__.__name__)
            not_copied = ["I couldn't read that reference video. Nothing from it was applied."]
    generic = request.strip().lower() in ("", "match", "copy this style", "copy", "copy the style")
    direct = [a for a in payload.get("direct_actions") or [] if isinstance(a, dict)
              and a.get("type") in DIRECT_ACTIONS][:4]
    if direct:
        # Edit's own buttons (change a graphic's text): no model call, the same checks and drawing.
        applied = advanced_edit.apply_actions(draft, direct, validate=draft_from_dict, kit=kit)
        out = {"draft": applied.draft, "done": applied.done, "not_done": applied.not_done, "question": None, "cannot": []}
    elif payload.get("auto_ad"):
        # Auto-anuncio (PO 6 Dec): one card per phrase + the retention layer, from her words (auto_ad.py).
        from . import auto_ad
        try:
            out = auto_ad.make_ad(draft, call_model, product=payload.get("product"), kit=kit, validate=draft_from_dict)
        except Exception as exc:
            _LOG.warning("match_auto_ad_failed %s", exc.__class__.__name__)
            out = {"draft": draft, "done": [], "not_done": [], "question": None,
                   "cannot": ["I couldn't make the ad right now. Try again in a moment."]}
    elif payload.get("duplicate") is True or duplicate_me.is_duplicate_request(request):
        # Duplícate con Selly (PO 10 Dec): copies of her in the same room, one per role of her skit.
        if call_vision is None:
            call_vision = claude_vision_call(usage if usage else {"model": None, "calls": 0, "cost_usd": 0.0})
        out = duplicate_me.make_copies(draft, list(snapshot.get("sources") or []), request, call_model,
                                       io or KitIO(user_id, project_id), call_vision=call_vision)
        try:
            draft_from_dict(out["draft"])
        except ValueError as exc:
            out = {"draft": draft, "done": [], "not_done": [], "question": None,
                   "cannot": [f"Your copies would not fit the edit ({str(exc)[:80]})."]}
    elif not (reference_uri and generic):
        try:
            out = advanced_edit.handle_request(request, draft, call_model, validate=draft_from_dict, kit=kit)
        except Exception as exc:   # the model or the network failed: nothing changed by the request, say so plainly
            _LOG.warning("match_request_failed %s", exc.__class__.__name__)
            out = {"draft": draft, "done": [], "not_done": [], "question": None,
                   "cannot": ["I couldn't reach my editor brain for your request. Try again in a moment."]}
    else:
        out = {"draft": draft, "done": [], "not_done": [], "question": None, "cannot": []}
    cannot = list(out["cannot"])
    if payload.get("has_reference") and not reference_uri:
        cannot.append(REFERENCE_NOT_YET)
    out["done"] = [f"Copied {c}" for c in copied] + list(out["done"])
    out["not_done"] = list(reference_not_done) + list(out["not_done"])
    if out["draft"].get(advanced_edit.PENDING):
        pending = {p["overlay_id"]: p for p in out["draft"][advanced_edit.PENDING]}
        without = {k: v for k, v in out["draft"].items() if k != advanced_edit.PENDING}
        drawn_draft, drawn, failed = draw_pending_graphics(dict(out["draft"]), user_id=user_id, project_id=project_id,
                                                           make=make_graphic, upload=upload_graphic)
        try:
            draft_from_dict(drawn_draft)
            out["draft"] = drawn_draft
        except ValueError as exc:
            failed.append(f"the graphics would not fit the edit ({str(exc)[:80]})")
            out["draft"], drawn = without, []
        lines = [("Changed the " if pending[i].get("replace") else "Added a ")
                 + pending[i]["spec"]["template"].replace("_", " ") + " graphic" for i in drawn]
        out["done"] = [d for d in out["done"] if "graphic" not in d] + lines
        out["not_done"] += [{"action": "graphic", "reason": f} for f in failed]
    out["draft"].pop(advanced_edit.PENDING, None)
    if out["draft"].get(advanced_edit.PENDING_KIT):
        before = {k: v for k, v in out["draft"].items() if k != advanced_edit.PENDING_KIT}
        used_draft, used, failed = use_pending_kit(dict(out["draft"]), user_id=user_id, project_id=project_id, io=io)
        try:
            draft_from_dict(used_draft)
            out["draft"] = used_draft
        except ValueError as exc:
            out["draft"], used = before, []
            failed.append(f"your kit files would not fit the edit ({str(exc)[:80]})")
        if failed:
            out["not_done"] += [{"action": "kit", "reason": f} for f in failed]
            if not used:
                out["done"] = [d for d in out["done"] if not d.startswith(("Added your", "Colour filter", "Your transition"))]
    out["draft"].pop(advanced_edit.PENDING_KIT, None)
    if out["draft"].get(advanced_edit.PENDING_MEDIA):
        made_draft, made, failed = make_pending_media(dict(out["draft"]), list(snapshot.get("sources") or []),
                                                      user_id=user_id, project_id=project_id, io=io)
        out["draft"] = made_draft
        if failed:
            out["not_done"] += [{"action": "freeze/reverse", "reason": f} for f in failed]
            if not made:
                out["done"] = [d for d in out["done"] if not d.startswith(("Freeze frame", "Rewind", "Played a part"))]
    out["draft"].pop(advanced_edit.PENDING_MEDIA, None)
    if out["done"]:
        saved = store.save_draft_snapshot(user_id=user_id, project_id=project_id, draft=out["draft"],
                                          expected_revision=revision)
        revision = int(saved.get("revision") or revision + 1)
    _LOG.warning("match_request done=%d not_done=%d cost=%s", len(out["done"]), len(out["not_done"]),
                 json.dumps(usage.get("cost_usd")))
    return {"project_id": project_id, "done": out["done"],
            "not_done": [f"{n['action']}: {n['reason']}" for n in out["not_done"]],
            "cannot": cannot, "question": out["question"], "revision": revision, "usage": usage,
            "copied": copied, "not_copied": not_copied, "reference": measures}
