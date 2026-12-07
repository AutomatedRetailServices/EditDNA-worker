"""Mi kit (PO 5 Dec 2026): her fonts, sounds, music, logo, stickers, colour filters and transitions, her rules in
words and her saved styles. Every route is scoped to the signed-in creator (AuthScopeMiddleware binds user_id)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from cutsell_worker import kit_store

router = APIRouter(prefix="/v1/kit", tags=["kit"])


def _guard(call):
    try:
        return call()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from None
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc).strip("'")) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


def _view(user_id: str) -> dict:
    kit = kit_store.load(user_id)
    return {"rules": kit["rules"], "styles": kit["styles"], "products": kit.get("products") or {},
            "files": [{k: f.get(k) for k in ("file_id", "kind", "name", "size", "rights_at", "created_at")}
                      for f in kit["files"]],
            "kinds": {k: {"extensions": list(v[0]), "max_bytes": v[1]} for k, v in kit_store.KINDS.items()}}


@router.get("")
def get_kit(user_id: str):
    return _guard(lambda: _view(user_id))


class RulesRequest(BaseModel):
    user_id: str
    rules: str = Field(default="", max_length=kit_store.MAX_RULES)


@router.put("/rules")
def put_rules(payload: RulesRequest):
    _guard(lambda: kit_store.set_rules(payload.user_id, payload.rules))
    return _view(payload.user_id)


class ProductRequest(BaseModel):
    user_id: str
    product_key: str = Field(min_length=1, max_length=80)
    name: str = Field(default="", max_length=120)
    price: str = Field(default="", max_length=20)
    benefit: str = Field(default="", max_length=120)


@router.put("/products")
def put_product(payload: ProductRequest):
    """Auto-anuncio: Selly's 3 questions for one product (asked once per product)."""
    _guard(lambda: kit_store.set_product(payload.user_id, payload.product_key, name=payload.name,
                                         price=payload.price, benefit=payload.benefit))
    return _view(payload.user_id)


class UploadRequest(BaseModel):
    user_id: str
    kind: str
    file_name: str = Field(max_length=200)
    content_type: str = Field(default="", max_length=100)
    size_bytes: int = Field(gt=0)
    rights_confirmed: bool = False


@router.post("/uploads")
def presign(payload: UploadRequest):
    return _guard(lambda: kit_store.presign_upload(payload.user_id, kind=payload.kind, file_name=payload.file_name,
                                                   content_type=payload.content_type, size_bytes=payload.size_bytes,
                                                   rights_confirmed=payload.rights_confirmed))


class FileRequest(BaseModel):
    user_id: str
    kind: str
    uri: str = Field(max_length=1000)
    name: str = Field(default="", max_length=200)
    size_bytes: int = Field(gt=0)
    rights_confirmed: bool = False


@router.post("/files")
def add_file(payload: FileRequest):
    item = _guard(lambda: kit_store.add_file(payload.user_id, kind=payload.kind, uri=payload.uri, name=payload.name,
                                             size_bytes=payload.size_bytes, rights_confirmed=payload.rights_confirmed))
    return {"file": {k: item[k] for k in ("file_id", "kind", "name", "size", "rights_at", "created_at")},
            **_view(payload.user_id)}


@router.delete("/files/{file_id}")
def remove_file(file_id: str, user_id: str):
    _guard(lambda: kit_store.remove_file(user_id, file_id))
    return _view(user_id)


class StyleRequest(BaseModel):
    user_id: str
    name: str = Field(default="My style", max_length=80)
    project_id: str = Field(min_length=1, max_length=200)


@router.post("/styles")
def save_style(payload: StyleRequest):
    """Save as my style: the recipe of a project's last Match (numbers and option names only)."""
    from cutsell_worker import draft_store

    def run():
        snapshot = draft_store.get_draft_snapshot(user_id=payload.user_id, project_id=payload.project_id)
        recipe = ((snapshot or {}).get("draft") or {}).get("diagnostics", {}).get("match_recipe")
        if not recipe:
            raise ValueError("this video has no Match style to save yet")
        return kit_store.save_style(payload.user_id, name=payload.name, recipe=recipe)
    item = _guard(run)
    return {"style": item, **_view(payload.user_id)}


@router.delete("/styles/{style_id}")
def remove_style(style_id: str, user_id: str):
    _guard(lambda: kit_store.remove_style(user_id, style_id))
    return _view(user_id)
