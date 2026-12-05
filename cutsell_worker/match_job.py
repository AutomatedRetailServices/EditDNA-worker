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
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from . import advanced_edit, reference_style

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
                    continue
                previous = next((o for o in overlays if str(o.get("overlay_id")) == item["overlay_id"]), None)
                new = mg.overlay_for(spec, overlay_id=item["overlay_id"], uri=uri, start=float(item["start"]),
                                     layer=int(previous.get("layer") or layer) if previous else layer)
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


def run_match_request(payload: dict, *, call_model: Optional[Callable[[str, str], str]] = None,
                      store=None, fetch: Optional[Callable] = None, call_vision=None, transcribe=None,
                      make_graphic=None, upload_graphic=None) -> dict:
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
    if not (reference_uri and generic):
        try:
            out = advanced_edit.handle_request(request, draft, call_model, validate=draft_from_dict)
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
