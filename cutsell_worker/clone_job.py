"""Clon in layers (PO 4 Dec 2026): a Clon video becomes a project WITHOUT the automatic cut.

The phone sends the background (the last take: the creator with her own voice) and one file per clone (picture
in the left half, matte in the right half, the clone's own voice). Nothing is cut: Clon videos are short and acted,
and a cut of the background would put the clones out of step with it. The draft is the whole background as one
clip, each clone as a full-frame video overlay with its own line, its own voice and `matte = "side_by_side"`
(media_overlay_render._append_matte_overlay draws only the person). Captions are heard on ALL the voices mixed.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from .usage_limits import MAX_SOURCE_SECONDS

_LOG = logging.getLogger("cutsell.clone")

MAX_CLONES = 3


class _NoCaptions(Exception):
    """The phone asked for no captions (green screen v3)."""


def mixed_audio(background: str, clones: list[str], destination: str) -> str:
    """All the voices (the background's and every clone's) in one mono 16 kHz file, for the captions."""
    inputs = [background, *clones]
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for path in inputs:
        command += ["-i", path]
    labels = "".join(f"[{i}:a]" for i in range(len(inputs)))
    command += ["-filter_complex", f"{labels}amix=inputs={len(inputs)}:duration=first:normalize=0[a]",
                "-map", "[a]", "-ac", "1", "-ar", "16000", destination]
    subprocess.run(command, check=True, capture_output=True, timeout=600)
    return destination


def clone_overlays(clones: list[dict], *, duration: float) -> list[dict]:
    """One draft media overlay per clone: full frame, its own line (layer), its own voice, soft edge."""
    out = []
    for k, clone in enumerate(clones[:MAX_CLONES]):
        end = min(float(duration), float(clone.get("duration_sec") or duration))
        out.append({
            "overlay_id": f"clone-{k + 1}", "kind": "video", "uri": str(clone["uri"]),
            "start": 0.0, "end": round(max(0.1, end), 3), "x": 0.5, "y": 0.5, "width": 1.0,
            "source_start": 0.0, "source_end": None, "mute_audio": False,
            "layer": k + 1, "layout": "full", "edge": "soft", "matte": "side_by_side",
        })
    return out


def build_clone_draft(*, project_id: str, source_id: str, duration: float, words: list[dict],
                      clones: list[dict], captions: bool = True) -> dict:
    """The draft dict: the whole background as one clip (nothing cut), the clones as overlays, captions on."""
    from .contracts import SCHEMA_VERSION, DraftClip, DraftTimeline, EditStrategy, JobState, ProcessingResult, Word
    from .serde import draft_from_dict, result_to_dict
    from .simple_engine import engine

    words = [w for w in words if 0.0 <= float(w["s"]) < float(w["e"]) <= duration + 0.05]
    text = " ".join(str(w["w"]) for w in words)
    clip = DraftClip(clip_id="clone-001", source_asset_id=source_id, source_order=0, start=0.0,
                     end=round(float(duration), 3), text=text, caption_text=text,
                     words=tuple(Word(str(w["w"]), float(w["s"]), float(w["e"]), None) for w in words), selected=True)
    captions = [{"w": str(w["w"]), "s": float(w["s"]), "e": float(w["e"])} for w in words]
    draft = DraftTimeline(
        schema_version=SCHEMA_VERSION, project_id=project_id, strategy=EditStrategy.MIXED, selected=(clip,),
        alternates=(), discarded=(),
        diagnostics={"engine": "clone", "clone": {"clones": len(clones), "cut": False},
                     "simple_engine": {"asr": "deepgram-nova-3", "cut_duration_sec": round(duration, 3),
                                       "captions": captions, "caption_groups": engine.caption_groups(captions),
                                       "sources": [{"source_asset_id": source_id, "source_order": 0,
                                                    "duration_sec": round(duration, 3),
                                                    "cut_duration_sec": round(duration, 3),
                                                    "splits": [{"start": 0.0, "end": round(duration, 3),
                                                                "visible": True, "reason": "clone"}],
                                                    "log": {}, "usage": []}]}})
    serialized = dict(result_to_dict(ProcessingResult(schema_version=SCHEMA_VERSION, project_id=project_id,
                                                      state=JobState.DRAFT_READY, draft=draft,
                                                      stage_status={}))["draft"])
    serialized["media_overlays"] = clone_overlays(clones, duration=duration)
    if not captions:
        serialized["captions_enabled"] = False
    draft_from_dict(serialized)   # the same validation an edit from the app goes through
    return serialized


def run_clone_job(payload: dict, *, fetch: Optional[Callable] = None, transcribe: Optional[Callable] = None) -> dict:
    from .media_probe import probe_media
    from .source_identity import stable_source_id

    user_id = str(payload["user_id"]); project_id = str(payload["project_id"])
    background = dict(payload["background"]); clones = [dict(c) for c in payload.get("clones") or ()][:MAX_CLONES]
    if fetch is None:
        from .mix_job import _fetch as fetch
    if transcribe is None:
        from .simple_engine.asr import transcribe_words as transcribe
    name = str(background.get("original_name") or "Clon video")
    source_id = stable_source_id(project_id, 0, name)
    with tempfile.TemporaryDirectory(prefix="clone-") as directory:
        work = Path(directory)
        local = fetch(str(background["uri"]), str(work / f"background{Path(str(background['uri'])).suffix or '.mp4'}"))
        duration = float(probe_media(local).duration_sec)
        if duration > MAX_SOURCE_SECONDS:
            raise ValueError("clone video too long")
        locals_ = [fetch(str(c["uri"]), str(work / f"clone-{k + 1}{Path(str(c['uri'])).suffix or '.mp4'}"))
                   for k, c in enumerate(clones)]
        for c, path in zip(clones, locals_):
            c["duration_sec"] = float(probe_media(path).duration_sec)
        words: list[dict] = []
        try:
            if payload.get("captions") is False:
                raise _NoCaptions()   # green screen v3: straight to Edit, nothing heard, no paid ASR
            audio = mixed_audio(local, locals_, str(work / "voices.wav"))
            heard = transcribe(audio, language_hint=payload.get("language_hint"))
            words = [w for w in heard.get("words", []) if float(w["e"]) > float(w["s"])]
        except _NoCaptions:
            pass
        except Exception as exc:   # no captions is better than no video
            _LOG.warning("clone_transcribe_failed %s", exc.__class__.__name__)
        draft = build_clone_draft(project_id=project_id, source_id=source_id, duration=duration, words=words,
                                  clones=clones, captions=payload.get("captions") is not False)
        assets = {"status": "not_generated"}
        try:
            from .timeline_asset_storage import store_timeline_assets
            from .timeline_assets import generate_filmstrip, waveform_peaks
            filmstrip = generate_filmstrip(local, str(work / "strip"), duration_sec=duration, max_frames=24, width=160)
            assets = store_timeline_assets(user_id=user_id, project_id=project_id, source_asset_id=source_id,
                                           filmstrip=filmstrip, waveform=waveform_peaks(local, buckets=256))
        except Exception as exc:
            assets = {"status": "degraded", "reason": exc.__class__.__name__}
        sources = [{"source_asset_id": source_id, "original_name": name, "source_order": 0,
                    "duration_sec": round(duration, 3), "uri": str(background["uri"]), "timeline_assets": assets}]
        from .draft_store import create_initial_draft
        create_initial_draft(user_id=user_id, project_id=project_id, draft=draft, sources=sources)
        try:
            from .timeline_asset_s3 import register_primary_video
            register_primary_video(user_id=user_id, project_id=project_id, source_uri=str(background["uri"]),
                                   original_local_path=local, cut_local_path=local, scratch_dir=directory)
        except Exception:
            pass
    try:
        from .project_tracking import safe_update_project
        safe_update_project(user_id=user_id, project_id=project_id, state="draft_ready", sources=sources)
    except Exception:
        pass
    try:
        from .notifications import publish_notification
        publish_notification(user_id=user_id, project_id=project_id, kind="draft_ready",
                             payload={"clone": True}, idempotency_key="clone-" + project_id)
    except Exception:
        pass
    _LOG.warning("clone_draft_ready clones=%d words=%d seconds=%.1f", len(clones), len(words), duration)
    return {"project_id": project_id, "state": "draft_ready", "clones": len(clones)}
