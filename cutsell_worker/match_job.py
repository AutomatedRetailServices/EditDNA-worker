"""Match v1 / Advanced edit (PO 5 Dec 2026): one written request ("subtítulos amarillos, zoom cuando digo 29")
applied to a project's saved draft.

The worker reads the draft, asks Claude for actions from the catalogue (advanced_edit.py), applies the ones that
check out and saves the result as ONE autosave step, so the editor's Undo takes the whole request back. The job
result is what the app shows in the chat: what was done, what was not and why, and a question when the request
was unclear. Copying a reference's style is block 2 of Match: until then a reference is acknowledged, never faked.
"""
from __future__ import annotations

import json
import logging
from typing import Callable, Optional

from . import advanced_edit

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


def run_match_request(payload: dict, *, call_model: Optional[Callable[[str, str], str]] = None,
                      store=None) -> dict:
    """payload: user_id, project_id, request (text), has_reference (bool). Returns the chat answer."""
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
    try:
        out = advanced_edit.handle_request(request, draft, call_model, validate=draft_from_dict)
    except Exception as exc:   # the model or the network failed: nothing changed, say so plainly
        _LOG.warning("match_request_failed %s", exc.__class__.__name__)
        return {"project_id": project_id, "done": [], "not_done": [], "question": None, "revision": revision,
                "cannot": ["I couldn't reach my editor brain. Nothing changed, try again in a moment."],
                "usage": usage}
    cannot = list(out["cannot"])
    if payload.get("has_reference"):
        cannot.append(REFERENCE_NOT_YET)
    if out["done"]:
        saved = store.save_draft_snapshot(user_id=user_id, project_id=project_id, draft=out["draft"],
                                          expected_revision=revision)
        revision = int(saved.get("revision") or revision + 1)
    _LOG.warning("match_request done=%d not_done=%d cost=%s", len(out["done"]), len(out["not_done"]),
                 json.dumps(usage.get("cost_usd")))
    return {"project_id": project_id, "done": out["done"],
            "not_done": [f"{n['action']}: {n['reason']}" for n in out["not_done"]],
            "cannot": cannot, "question": out["question"], "revision": revision, "usage": usage}
