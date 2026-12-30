"""Standalone FastAPI entrypoint for the clean CutSell mobile backend."""
from __future__ import annotations

import json
import logging
import os

from copy import deepcopy
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from cutsell_app.auth_middleware import AuthScopeMiddleware
from cutsell_app.asset_routes import router as asset_router
from cutsell_app.auth_routes import router as auth_router
from cutsell_app.batch_routes import router as batch_router
from cutsell_app.catalog_routes import router as catalog_router
from cutsell_app.mix_routes import router as mix_router
from cutsell_app.plan_routes import router as plan_router
from cutsell_app.account_me_routes import router as account_me_router
from cutsell_app.script_routes import router as script_split_router
from cutsell_app.shop_idea_routes import router as shop_idea_router
from cutsell_app.kit_routes import router as kit_router
from cutsell_app.share_routes import public_router as short_link_router, router as share_router, share_on
from cutsell_app.feedback_routes import router as feedback_router
from cutsell_app.job_retry_routes import router as job_retry_router
from cutsell_app.multipart_routes import router as multipart_router
from cutsell_app.notification_routes import router as notification_router
from cutsell_app.overlay_routes import router as overlay_router
from cutsell_app.pending_review_routes import router as pending_review_router
from cutsell_app.project_routes import router as project_router
from cutsell_app.render_version_routes import router as render_version_router
from cutsell_app.text_routes import router as text_router
from cutsell_app.timeline_routes import router as timeline_router
from cutsell_worker.caption_settings import patch_caption_settings
from cutsell_worker.config import load_runtime_config
from cutsell_worker.draft_edits import (
    DraftEditError,
    patch_audio,
    patch_captions,
    remove_clip,
    reorder_clips,
    restore_clip,
    split_clip,
    swap_take,
    trim_clip,
)
from cutsell_worker.draft_store import (
    DraftConflictError,
    DraftHistoryError,
    get_draft_snapshot,
    redo_draft_snapshot,
    save_draft_snapshot,
    undo_draft_snapshot,
)
from cutsell_worker.jobs import cancel_job, fetch_job_snapshot
from cutsell_worker.queueing import ProcessingLimitError, enqueue_export, enqueue_flow_b, enqueue_video_followup
from cutsell_worker.serde import draft_from_dict
from .clean_audio_routes import router as clean_audio_router
from cutsell_worker.source_identity import stable_source_id
from cutsell_worker.timeline_asset_storage import sign_timeline_assets
from cutsell_worker.overlay_uploads import create_presigned_overlay_download
from cutsell_worker.sfx_library import signed_manifest as signed_sfx_manifest
from cutsell_worker.broll_overlay import is_photo_source
from cutsell_worker.uploads import (
    create_presigned_source_download,
    create_presigned_upload,
    validate_product_source_uri,
)

app = FastAPI(title="CutSell API", version="0.1.0")


@app.exception_handler(ProcessingLimitError)
async def _processing_limit(_request, exc: ProcessingLimitError):
    """PO 5 Nov: any route that queues paid work answers 429 when a limit is reached (the app retries later)."""
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=429, content={"detail": str(exc)}, headers={"Retry-After": "60"})


app.add_middleware(AuthScopeMiddleware)
app.include_router(auth_router)
app.include_router(asset_router)
app.include_router(multipart_router)
app.include_router(text_router)
app.include_router(overlay_router)
app.include_router(project_router)
app.include_router(timeline_router)
app.include_router(render_version_router)
app.include_router(job_retry_router)
app.include_router(feedback_router)
app.include_router(batch_router)
app.include_router(catalog_router)
app.include_router(mix_router)
app.include_router(plan_router)
app.include_router(account_me_router)
app.include_router(notification_router)
app.include_router(pending_review_router)
app.include_router(clean_audio_router)
app.include_router(script_split_router)
app.include_router(shop_idea_router)
app.include_router(kit_router)
app.include_router(share_router)
app.include_router(short_link_router)


class UploadPresignRequest(BaseModel):
    project_id: str
    user_id: str
    original_name: str
    content_type: str | None = None
    size_bytes: int = Field(gt=0)


class UploadPresignResponse(BaseModel):
    method: str
    upload_url: str
    fields: dict[str, str]
    headers: dict[str, str] = {}
    source_uri: str
    object_key: str
    content_type: str
    max_bytes: int
    expires_in: int


class SourceInput(BaseModel):
    original_name: str
    uri: str
    source_order: int = Field(ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    # D-134: optional, descriptive-only iOS media-ingestion metadata (D-133
    # reality) -- e.g. container/codec/width/height/fps/orientation_degrees/
    # mirrored_hint/file_size/audio_track_present/audio_codec/
    # audio_sample_rate/device_model/ios_version/source_filename/
    # capture_origin. Unknown fields are simply absent -- nothing is
    # required. Never consumed by Selection/BestTake/Boundary/Renderer;
    # see docs/CUTSELL_DECISIONS.md D-134 Part 6/Part 8.
    metadata: dict[str, Any] | None = None


class FlowBSubmitRequest(BaseModel):
    project_id: str
    user_id: str
    sources: list[SourceInput] = Field(min_length=1)
    language_hint: str | None = None
    audio_overlap: bool = False
    # D-134: canonical Overlap field (D-129 naming). Optional/`None` so the
    # normalization point (cutsell_worker.serde._normalize_dialogue_overlap)
    # can tell "not sent" apart from "explicitly false" -- see D-134 Part 2.
    # No pacing behavior is implemented; this only lets the request contract
    # carry the field without a future migration rewriting it.
    dialogue_overlap_enabled: bool | None = None
    # Auto Zoom AI ("Choose your style"): on unless the creator turns it off.
    auto_zoom_enabled: bool = True


class FlowBSubmitResponse(BaseModel):
    job_id: str
    queue: str
    state: str = "uploaded"


class ExportSourceInput(BaseModel):
    source_asset_id: str
    original_name: str
    uri: str


class ExportSubmitRequest(BaseModel):
    project_id: str
    user_id: str
    draft: dict[str, Any]
    sources: list[ExportSourceInput] = Field(min_length=1)


class ExportSubmitResponse(BaseModel):
    job_id: str
    queue: str
    state: str = "rendering"


class DraftAutosaveRequest(BaseModel):
    user_id: str
    expected_revision: int = Field(ge=1)
    draft: dict[str, Any]


class DraftHistoryRequest(BaseModel):
    user_id: str
    expected_revision: int = Field(ge=1)


class JobStatusResponse(BaseModel):
    job_id: str
    state: str
    progress: int | None = None
    result: object | None = None
    error: str | None = None


class DraftSwapRequest(BaseModel):
    draft: dict[str, Any]
    selected_clip_id: str
    replacement_clip_id: str


class DraftClipRequest(BaseModel):
    draft: dict[str, Any]
    clip_id: str


class DraftRestoreRequest(DraftClipRequest):
    position: int | None = None


class DraftReorderRequest(BaseModel):
    draft: dict[str, Any]
    ordered_clip_ids: list[str]


class DraftTrimRequest(DraftClipRequest):
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class DraftSplitRequest(DraftClipRequest):
    split_time: float = Field(gt=0)


class DraftAudioRequest(DraftClipRequest):
    muted: bool | None = None
    volume: float | None = None


class CaptionEdit(BaseModel):
    clip_id: str
    text: str


class DraftCaptionRequest(BaseModel):
    draft: dict[str, Any]
    edits: list[CaptionEdit] = Field(min_length=1)


class DraftCaptionSettingsRequest(BaseModel):
    draft: dict[str, Any]
    enabled: bool | None = None
    preset: str | None = None
    font: str | None = None
    x: float | None = None
    y: float | None = None
    scale: float | None = None


def _draft_edit_error(exc: DraftEditError):
    raise HTTPException(status_code=409, detail=str(exc)) from None


def _draft_history_error(exc: Exception):
    raise HTTPException(status_code=409, detail=str(exc)) from None


def _hydrate_snapshot_assets(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Refresh expiring presentation/playback URLs without persisting them in Redis."""
    out = deepcopy(snapshot)
    project_id = str(out.get("project_id") or "")
    user_id = str(out.get("user_id") or "")
    hydrated_sources = []
    for source in out.get("sources") or ():
        item = dict(source)
        assets = dict(item.get("timeline_assets") or {})
        if assets:
            try:
                item["timeline_assets"] = sign_timeline_assets(assets)
            except Exception as exc:
                item["timeline_assets"] = {
                    **assets,
                    "signed_url_status": "degraded",
                    "signed_url_reason": exc.__class__.__name__,
                }

        uri = str(item.get("uri") or "")
        if uri and project_id and user_id:
            try:
                signed = create_presigned_source_download(
                    uri,
                    project_id=project_id,
                    user_id=user_id,
                )
                item["playback_url"] = signed["url"]
                item["playback_expires_in"] = signed["expires_in"]
                item["playback_url_status"] = "ready"
            except Exception as exc:
                item["playback_url"] = None
                item["playback_url_status"] = "degraded"
                item["playback_url_reason"] = exc.__class__.__name__
        hydrated_sources.append(item)
    out["sources"] = hydrated_sources
    # Editor v4: links for what the editor added to the draft itself -- overlay photos/videos and
    # full-screen B-roll videos -- so any phone shows the real media. Not stored (they expire).
    draft = out.get("draft")
    if isinstance(draft, dict) and project_id and user_id:
        draft = deepcopy(draft)
        overlays = []
        for item in draft.get("media_overlays") or ():
            entry = dict(item)
            try:
                signed = create_presigned_overlay_download(
                    str(entry.get("uri") or ""), user_id=user_id, project_id=project_id)
                entry["preview_url"] = signed["url"]
            except Exception:
                entry.pop("preview_url", None)
            overlays.append(entry)
        if overlays:
            draft["media_overlays"] = overlays
        broll = []
        for item in draft.get("broll_sources") or ():
            entry = dict(item)
            try:
                signed = create_presigned_source_download(
                    str(entry.get("uri") or ""), project_id=project_id, user_id=user_id)
                entry["playback_url"] = signed["url"]
                entry["playback_expires_in"] = signed["expires_in"]
            except Exception:
                entry.pop("playback_url", None)
            broll.append(entry)
        if broll:
            draft["broll_sources"] = broll
        # Mi kit colour filter: a short link to the .cube in this project, for the iPhone preview and export.
        color = draft.get("color_filter")
        if isinstance(color, dict) and color.get("uri"):
            try:
                draft["color_filter"] = {**color, "preview_url": _sign_project_file(
                    str(color["uri"]), user_id=user_id, project_id=project_id, suffix=".cube")}
            except Exception:
                draft["color_filter"] = {k: v for k, v in color.items() if k != "preview_url"}
        # Green screen: a short link to her background photo (the iPhone cuts her out and draws it behind).
        background = draft.get("background")
        if isinstance(background, dict) and background.get("uri"):
            try:
                draft["background"] = {**background, "preview_url": create_presigned_overlay_download(
                    str(background["uri"]), user_id=user_id, project_id=project_id)["url"]}
            except Exception:
                draft["background"] = {k: v for k, v in background.items() if k != "preview_url"}
        # Duplícate con Selly (10 Dec): a short link to each copy's listening loop (the iPhone plays it in a loop).
        copies = draft.get("copies")
        if isinstance(copies, dict) and isinstance(copies.get("people"), list):
            people = []
            for one in copies["people"]:
                idle = one.get("idle") if isinstance(one, dict) else None
                if isinstance(idle, dict) and idle.get("uri"):
                    try:
                        idle = {**idle, "preview_url": create_presigned_overlay_download(
                            str(idle["uri"]), user_id=user_id, project_id=project_id)["url"]}
                    except Exception:
                        idle = {k: v for k, v in idle.items() if k != "preview_url"}
                    one = {**one, "idle": idle}
                people.append(one)
            draft["copies"] = {**copies, "people": people}
        # Her Mi kit caption font: a short link for the iPhone to draw the captions in it.
        font_file = draft.get("caption_font_file")
        if isinstance(font_file, dict) and font_file.get("uri"):
            try:
                draft["caption_font_file"] = {**font_file, "preview_url": _sign_project_file(
                    str(font_file["uri"]), user_id=user_id, project_id=project_id,
                    suffix="." + str(font_file["uri"]).rsplit(".", 1)[-1])}
            except Exception:
                draft["caption_font_file"] = {k: v for k, v in font_file.items() if k != "preview_url"}
        out["draft"] = draft
    return out


def _sign_project_file(uri: str, *, user_id: str, project_id: str, suffix: str, seconds: int = 3600) -> str:
    """A GET link to one file of THIS project (never another user's, never another type)."""
    import boto3
    from cutsell_worker.config import load_runtime_config
    from cutsell_worker.storage import parse_s3_uri
    from cutsell_worker.uploads import scoped_upload_prefix
    bucket, key = parse_s3_uri(uri)
    if not key.startswith(scoped_upload_prefix(user_id=user_id, project_id=project_id)) or not key.endswith(suffix):
        raise ValueError("file is outside this project")
    config = load_runtime_config()
    if bucket != config.s3_bucket:
        raise ValueError("file is in another storage")
    client = boto3.client("s3", region_name=config.aws_region or "auto")
    return client.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=seconds)


@app.get("/v1/healthz")
def healthz():
    config = load_runtime_config()
    return {
        "ok": True,
        "service": "cutsell-api",
        "version": "0.1.0",
        "queue_ready": config.queue_ready,
        "storage_ready": config.storage_ready,
        "semantic_ready": config.semantic_ready,
    }


@app.get("/v1/sfx/manifest")
def sfx_manifest():
    """Editor v5 official sound library with short-lived download links. Behind the same bearer
    session as every other non-public route (AuthScopeMiddleware); nothing user-scoped is read."""
    try:
        return signed_sfx_manifest()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@app.post("/v1/uploads/presign", response_model=UploadPresignResponse)
def presign_upload(payload: UploadPresignRequest):
    try:
        result = create_presigned_upload(
            project_id=payload.project_id,
            user_id=payload.user_id,
            original_name=payload.original_name,
            content_type=payload.content_type,
            size_bytes=payload.size_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return UploadPresignResponse(**result)


@app.post("/v1/flow-b/jobs", response_model=FlowBSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_flow_b(payload: FlowBSubmitRequest):
    sources = []
    seen_orders = set()
    for item in payload.sources:
        if item.source_order in seen_orders:
            raise HTTPException(status_code=409, detail="source_order values must be unique")
        seen_orders.add(item.source_order)
        try:
            # B-roll v2: a JPEG is accepted only as a B-roll photo (metadata.clip_type "broll").
            validate_product_source_uri(item.uri, project_id=payload.project_id, user_id=payload.user_id,
                                        allow_photo=is_photo_source(item))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        sources.append({
            "source_asset_id": stable_source_id(payload.project_id, item.source_order, item.original_name),
            "original_name": item.original_name,
            "source_order": item.source_order,
            "duration_sec": item.duration_sec,
            "uri": item.uri,
            # D-134: optional descriptive-only media metadata, forwarded
            # as-is (empty dict when absent) -- see SourceInput.metadata.
            "metadata": item.metadata or {},
        })
    processing_payload = {
        "project_id": payload.project_id,
        "user_id": payload.user_id,
        "sources": sources,
        "language_hint": payload.language_hint,
        "audio_overlap": payload.audio_overlap,
        "auto_zoom_enabled": payload.auto_zoom_enabled,
    }
    # D-134: only forward the canonical field when the client explicitly
    # sent it, so the normalization point's presence-detection (D-134 Part
    # 2, rule 2) is accurate; when absent, `audio_overlap` above (unchanged,
    # always forwarded) drives normalization exactly as it did before D-134.
    if payload.dialogue_overlap_enabled is not None:
        processing_payload["dialogue_overlap_enabled"] = payload.dialogue_overlap_enabled
    try:
        submission = enqueue_flow_b(processing_payload)
    except ProcessingLimitError:
        # 23 Oct: was an unhandled 500; the app retries a 429.
        raise HTTPException(status_code=429, detail="processing_concurrency_limit", headers={"Retry-After": "60"})
    # PO 19 Nov: "no hizo b-roll". One line per cut with how each source was marked (clip_type only: no names,
    # no links, no user data), so a cut with B-roll can be checked while its job is still on the server.
    marks = [str((s.get("metadata") or {}).get("clip_type") or "-") for s in sources]
    kinds = [str((s.get("metadata") or {}).get("broll_kind") or "") for s in sources]
    logging.getLogger("cutsell.flow_b").warning(
        "flowb_submit job=%s sources=%d clip_types=%s broll_kinds=%s", submission.job_id, len(sources),
        ",".join(marks), ",".join(k for k in kinds if k) or "-")
    return FlowBSubmitResponse(job_id=submission.job_id, queue=submission.queue_name)


@app.get("/v1/capabilities")
def capabilities():
    """What this server can do (the app checks before using a newer flow; an older server answers 404)."""
    return {"audio_first": True, "video_ready": True, "idempotent_multipart_complete": True, "mix": True,
            "plan_week": True, "clone_layers": True, "match": True, "match_reference": True,
            "motion_graphics": True, "kit": True, "voiceover_match": voiceover_match_on(), "share": share_on()}


def voiceover_match_on() -> bool:
    """Off until CUTSELL_VOICEOVER_MATCH=1: the app hides "Match with Selly" while this is false."""
    return os.environ.get("CUTSELL_VOICEOVER_MATCH", "").strip() == "1"


class VoiceoverMatchRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    language_hint: Optional[str] = Field(default=None, max_length=8)


@app.post("/v1/voiceover/match", status_code=status.HTTP_202_ACCEPTED)
def submit_voiceover_match(payload: VoiceoverMatchRequest):
    """Voiceover (PO 28 Dec 2026): fit this project's saved clips to its saved voice. The new cut is the job result
    (GET /v1/jobs/{job_id}); the phone applies it as one edit."""
    if not voiceover_match_on():
        raise HTTPException(status_code=404, detail="voiceover_match_off")
    from cutsell_worker.queueing import enqueue_voiceover
    try:
        submission = enqueue_voiceover(payload.model_dump())
    except ProcessingLimitError:
        raise HTTPException(status_code=429, detail="voiceover_hourly_limit", headers={"Retry-After": "300"})
    return {"job_id": submission.job_id, "queue": submission.queue_name}


class CloneFile(BaseModel):
    uri: str
    original_name: str = "Clon video"
    duration_sec: float = Field(default=0.0, ge=0.0)


class CloneSubmitRequest(BaseModel):
    project_id: str
    user_id: str
    background: CloneFile
    clones: list[CloneFile] = Field(default_factory=list, max_length=3)
    language_hint: Optional[str] = None
    # Green screen v3 (PO 8 Dec): her video goes straight to Edit, free -- no captions, so nothing is heard (no ASR).
    captions: bool = True


@app.post("/v1/clones/jobs", status_code=status.HTTP_202_ACCEPTED)
def submit_clone(payload: CloneSubmitRequest):
    """Clon in layers (PO 4 Dec 2026): the background and one file per clone, already uploaded to this project.
    No automatic cut; each clone is its own line in Edit (cutsell_worker.clone_job)."""
    try:
        for item in (payload.background, *payload.clones):
            validate_product_source_uri(item.uri, project_id=payload.project_id, user_id=payload.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    from cutsell_worker.queueing import enqueue_clone
    try:
        submission = enqueue_clone({
            "project_id": payload.project_id, "user_id": payload.user_id,
            "background": payload.background.model_dump(), "clones": [c.model_dump() for c in payload.clones],
            "language_hint": payload.language_hint, "captions": payload.captions,
        }, kind="mix" if payload.captions else "greenscreen")
    except ProcessingLimitError:
        raise HTTPException(status_code=429, detail="processing_concurrency_limit", headers={"Retry-After": "60"})
    return {"job_id": submission.job_id, "queue": submission.queue_name}


class MatchRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    request: str = Field(min_length=1, max_length=300)
    has_reference: bool = False
    # Block 2 (5 Dec): a reference video already uploaded to THIS project, and her "I use this video only as a
    # style reference" (required with it).
    reference_uri: Optional[str] = Field(default=None, max_length=1000)
    reference_consent: bool = False
    language_hint: Optional[str] = Field(default=None, max_length=8)
    # 7 Dec (PO, Figma 3202:303 "Add it to my video"): a second video she attached, already uploaded to THIS
    # project, offered to the edit as her media (B-roll); its length in seconds.
    added_video_uri: Optional[str] = Field(default=None, max_length=1000)
    added_video_seconds: Optional[float] = Field(default=None, ge=0, le=3600)
    # Auto-anuncio (PO 6 Dec): make the ad from her words; `product` = what she typed for this product in Selly's
    # 3 questions (name, price, benefit), the only numbers besides her words a card may show.
    auto_ad: bool = False
    product: Optional["AdProduct"] = None


class AdProduct(BaseModel):
    name: str = Field(default="", max_length=120)
    price: str = Field(default="", max_length=20)
    benefit: str = Field(default="", max_length=120)


MatchRequest.model_rebuild()


@app.post("/v1/match/requests", status_code=status.HTTP_202_ACCEPTED)
def submit_match_request(payload: MatchRequest):
    """Match v1 / Advanced edit (PO 5 Dec 2026): one written request on this project's saved draft. The answer
    (what was done / not done / a question) is the job result (GET /v1/jobs/{job_id})."""
    from cutsell_worker.queueing import enqueue_match
    if payload.reference_uri:
        if not payload.reference_consent:
            raise HTTPException(status_code=422, detail="reference_consent_required")
        try:
            validate_product_source_uri(payload.reference_uri, project_id=payload.project_id, user_id=payload.user_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
    if payload.added_video_uri:
        try:
            validate_product_source_uri(payload.added_video_uri, project_id=payload.project_id, user_id=payload.user_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
    try:
        submission = enqueue_match(payload.model_dump(), timeout=900 if payload.reference_uri or payload.auto_ad else 300)
    except ProcessingLimitError:
        raise HTTPException(status_code=429, detail="match_hourly_limit", headers={"Retry-After": "300"})
    return {"job_id": submission.job_id, "queue": submission.queue_name}


class GraphicEditRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    overlay_id: str = Field(min_length=1, max_length=200)
    fields: dict = Field(default_factory=dict)
    remove: bool = False


@app.post("/v1/match/graphics", status_code=status.HTTP_202_ACCEPTED)
def edit_graphic(payload: GraphicEditRequest):
    """Edit's graphic panel: change an animated graphic's text (drawn again on the worker) or remove it.
    No model call (no per-use cost); the answer is the job result like a Match request."""
    from cutsell_worker.queueing import enqueue_match
    if len(json.dumps(payload.fields)) > 2000:
        raise HTTPException(status_code=422, detail="fields_too_long")
    action = ({"type": "remove_graphic", "overlay_id": payload.overlay_id} if payload.remove
              else {"type": "update_graphic", "overlay_id": payload.overlay_id, "fields": payload.fields})
    try:
        submission = enqueue_match({"project_id": payload.project_id, "user_id": payload.user_id,
                                    "request": "edit graphic", "direct_actions": [action]})
    except ProcessingLimitError:
        raise HTTPException(status_code=429, detail="match_hourly_limit", headers={"Retry-After": "300"})
    return {"job_id": submission.job_id, "queue": submission.queue_name}


class VideoReadyRequest(BaseModel):
    user_id: str
    uri: str
    source_order: int = Field(default=0, ge=0)


@app.post("/v1/projects/{project_id}/video-ready", status_code=status.HTTP_202_ACCEPTED)
def video_ready(project_id: str, payload: VideoReadyRequest):
    """Audio first (iOS build 23): the video of a source cut from its voice only is now on storage."""
    try:
        # B-roll v2: the app may also announce a B-roll photo that finished uploading (nothing to do for it).
        validate_product_source_uri(payload.uri, project_id=project_id, user_id=payload.user_id, allow_photo=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    from .mix_routes import is_mix
    if is_mix(payload.user_id, project_id):
        # a Mix clip's video: the Mix job goes on (it makes the clean clips once every video is here). A job that
        # is still working is only told to look again when it ends (no second job for the same Mix).
        from cutsell_worker import mix_store
        from cutsell_worker.queueing import enqueue_mix
        record = mix_store.load(payload.user_id, project_id)
        if record.get("state") in ("waiting_for_videos", "ready", "needs_retry"):
            submission = enqueue_mix({"user_id": payload.user_id, "mix_id": project_id}, kind="video_ready")
            return {"job_id": submission.job_id, "queue": submission.queue_name}
        mix_store.update(payload.user_id, project_id, lambda d: d.update(rerun=True))
        return {"job_id": None, "queue": "mix"}
    submission = enqueue_video_followup({"project_id": project_id, "user_id": payload.user_id,
                                         "uri": payload.uri, "source_order": payload.source_order})
    return {"job_id": submission.job_id, "queue": submission.queue_name}


@app.get("/v1/projects/{project_id}/draft")
def recover_draft(project_id: str, user_id: str):
    try:
        snapshot = _hydrate_snapshot_assets(get_draft_snapshot(user_id=user_id, project_id=project_id))
        # 22 Oct: opening a cut counts as using its stored copy (kept 3 days after the last use; every opening starts the count again), and the app is told
        # when a copy was removed so it can restore it from the original on the iPhone ("Restoring video…").
        from cutsell_worker import storage_lifecycle
        sources = snapshot.get("sources") or []
        storage_lifecycle.touch([u for source in sources if isinstance(source, dict) for u in storage_lifecycle.media_uris(source)])
        for source in sources:
            if isinstance(source, dict) and source.get("uri"):
                source["available"] = _source_available(str(source["uri"]))
        return snapshot
    except KeyError:
        raise HTTPException(status_code=404, detail="draft not found") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


_AVAILABLE_CACHE: dict[str, tuple[float, bool]] = {}


def _source_available(uri: str) -> bool:
    """Is the stored copy still there (HEAD, cached 10 minutes)? Unknown answers count as available."""
    import time as _time
    hit = _AVAILABLE_CACHE.get(uri)
    # PO 20 Nov 2026 (camera + B-roll cut showed "isn't in Photos anymore"): a video still uploading answers "not
    # found" for a moment (audio-first: the cut is made before the videos arrive). "There" is kept 10 minutes;
    # "missing" only 20 seconds, so the copy shows as soon as it lands.
    if hit and _time.time() - hit[0] < (600 if hit[1] else 20):
        return hit[1]
    available = True
    try:
        from cutsell_worker.storage import parse_s3_uri
        from cutsell_worker.storage_routing import current_bucket, default_client, is_not_found
        bucket, key = parse_s3_uri(uri)
        if bucket != current_bucket():
            return True   # an old cut in the previous storage: never "removed" by this rule
        try:
            default_client().head_object(Bucket=bucket, Key=key)
        except Exception as exc:
            available = not is_not_found(exc)
    except Exception:
        available = True
    if len(_AVAILABLE_CACHE) > 5000:
        _AVAILABLE_CACHE.clear()
    _AVAILABLE_CACHE[uri] = (_time.time(), available)
    return available


def _strip_signed_links(draft: dict[str, Any]) -> dict[str, Any]:
    """Signed links are added when a draft is read; they expire, so they are never stored."""
    out = dict(draft)
    for field_name in ("color_filter", "caption_font_file", "background"):
        signed = out.get(field_name)
        if isinstance(signed, dict) and "preview_url" in signed:
            out[field_name] = {k: v for k, v in signed.items() if k != "preview_url"}
    copies = out.get("copies")
    if isinstance(copies, dict) and isinstance(copies.get("people"), list):
        out["copies"] = {**copies, "people": [
            {**one, "idle": {k: v for k, v in one["idle"].items() if k != "preview_url"}}
            if isinstance(one, dict) and isinstance(one.get("idle"), dict) else one for one in copies["people"]]}
    for key, field in (("media_overlays", "preview_url"), ("broll_sources", "playback_url"),
                       ("broll_sources", "playback_expires_in")):
        items = out.get(key)
        if isinstance(items, list):
            out[key] = [{k: v for k, v in dict(item).items() if k != field} if isinstance(item, dict) else item
                        for item in items]
    return out


@app.put("/v1/projects/{project_id}/draft")
def autosave_draft(project_id: str, payload: DraftAutosaveRequest):
    try:
        draft_from_dict(payload.draft)
        return _hydrate_snapshot_assets(save_draft_snapshot(
            user_id=payload.user_id,
            project_id=project_id,
            draft=_strip_signed_links(payload.draft),
            expected_revision=payload.expected_revision,
        ))
    except DraftConflictError as exc:
        _draft_history_error(exc)
    except KeyError:
        raise HTTPException(status_code=404, detail="draft not found") from None
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@app.post("/v1/projects/{project_id}/draft/undo")
def undo_draft(project_id: str, payload: DraftHistoryRequest):
    try:
        return _hydrate_snapshot_assets(undo_draft_snapshot(
            user_id=payload.user_id, project_id=project_id, expected_revision=payload.expected_revision
        ))
    except (DraftConflictError, DraftHistoryError) as exc:
        _draft_history_error(exc)
    except KeyError:
        raise HTTPException(status_code=404, detail="draft not found") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@app.post("/v1/projects/{project_id}/draft/redo")
def redo_draft(project_id: str, payload: DraftHistoryRequest):
    try:
        return _hydrate_snapshot_assets(redo_draft_snapshot(
            user_id=payload.user_id, project_id=project_id, expected_revision=payload.expected_revision
        ))
    except (DraftConflictError, DraftHistoryError) as exc:
        _draft_history_error(exc)
    except KeyError:
        raise HTTPException(status_code=404, detail="draft not found") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@app.post("/v1/exports/jobs", response_model=ExportSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_export(payload: ExportSubmitRequest):
    try:
        draft = draft_from_dict(payload.draft)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid draft: {exc}") from None
    if draft.project_id != payload.project_id:
        raise HTTPException(status_code=409, detail="draft project does not match export project")
    seen_source_ids = set()
    sources = []
    for item in payload.sources:
        if not item.source_asset_id:
            raise HTTPException(status_code=422, detail="source_asset_id is required")
        if item.source_asset_id in seen_source_ids:
            raise HTTPException(status_code=409, detail="source_asset_id values must be unique")
        seen_source_ids.add(item.source_asset_id)
        try:
            validate_product_source_uri(item.uri, project_id=payload.project_id, user_id=payload.user_id,
                                        allow_photo=True)   # B-roll v2: a B-roll photo source (drawn as its overlay)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        sources.append(item.model_dump())
    required_source_ids = {clip.source_asset_id for clip in draft.selected}
    if not required_source_ids.issubset(seen_source_ids):
        raise HTTPException(status_code=422, detail="export is missing selected source assets")
    submission = enqueue_export({
        "project_id": payload.project_id,
        "user_id": payload.user_id,
        "draft": payload.draft,
        "sources": sources,
    })
    return ExportSubmitResponse(job_id=submission.job_id, queue=submission.queue_name)


@app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str, request: Request):
    # D-269 Stage 14: defense-in-depth ownership check AT this handler's own
    # call site -- D-268 found this route's ownership enforcement lived
    # entirely in AuthScopeMiddleware, invisible here. `auth_user_id` is
    # `None` only when auth is disabled (local/test, see auth_middleware.py);
    # whenever a real authenticated principal exists, this handler now
    # verifies ownership itself too, never relying solely on middleware
    # ordering.
    auth_user_id = getattr(request.state, "auth_user_id", None)
    try:
        snapshot = fetch_job_snapshot(job_id, user_id=auth_user_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job not found") from None
    except PermissionError:
        raise HTTPException(status_code=403, detail="job does not belong to this user") from None
    log_voiceover_outcome(snapshot)
    return JobStatusResponse(**snapshot.__dict__)


def log_voiceover_outcome(snapshot) -> None:
    """One line with what "Match with Selly" did (only numbers: no words, names, ids or links)."""
    result = snapshot.result
    if not isinstance(result, dict) or not {"pieces", "matched", "looked"} <= set(result):
        return
    kinds = list((result.get("clips") or {}).values())
    pieces = [round(float(p["end"]) - float(p["start"]), 1) for p in result["pieces"]]
    logging.getLogger("cutsell.voiceover").warning(
        "voiceover_outcome clips=%d ambient=%d action=%d pieces=%s matched=%d unused=%d missing=%s looked=%s",
        len(kinds), kinds.count("ambient"), kinds.count("action"), pieces, result["matched"],
        len(result.get("unused") or ()), result.get("missing_sec"), result["looked"])


@app.post("/v1/jobs/{job_id}/cancel", response_model=JobStatusResponse)
def cancel_processing_job(job_id: str, request: Request):
    auth_user_id = getattr(request.state, "auth_user_id", None)
    try:
        snapshot = cancel_job(job_id, user_id=auth_user_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job not found") from None
    except PermissionError:
        raise HTTPException(status_code=403, detail="job does not belong to this user") from None
    return JobStatusResponse(**snapshot.__dict__)


@app.post("/v1/draft-edits/swap")
def edit_swap_take(payload: DraftSwapRequest):
    try:
        return swap_take(payload.draft, payload.selected_clip_id, payload.replacement_clip_id)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/remove")
def edit_remove_clip(payload: DraftClipRequest):
    try:
        return remove_clip(payload.draft, payload.clip_id)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/restore")
def edit_restore_clip(payload: DraftRestoreRequest):
    try:
        return restore_clip(payload.draft, payload.clip_id, payload.position)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/reorder")
def edit_reorder_clips(payload: DraftReorderRequest):
    try:
        return reorder_clips(payload.draft, payload.ordered_clip_ids)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/trim")
def edit_trim_clip(payload: DraftTrimRequest):
    try:
        return trim_clip(payload.draft, payload.clip_id, start=payload.start, end=payload.end)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/split")
def edit_split_clip(payload: DraftSplitRequest):
    try:
        return split_clip(payload.draft, payload.clip_id, split_time=payload.split_time)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/audio")
def edit_audio(payload: DraftAudioRequest):
    try:
        return patch_audio(payload.draft, payload.clip_id, muted=payload.muted, volume=payload.volume)
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/captions")
def edit_captions(payload: DraftCaptionRequest):
    try:
        return patch_captions(payload.draft, [edit.model_dump() for edit in payload.edits])
    except DraftEditError as exc:
        _draft_edit_error(exc)


@app.post("/v1/draft-edits/caption-settings")
def edit_caption_settings(payload: DraftCaptionSettingsRequest):
    try:
        return patch_caption_settings(
            payload.draft, enabled=payload.enabled, preset=payload.preset, font=payload.font,
            x=payload.x, y=payload.y, scale=payload.scale,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
