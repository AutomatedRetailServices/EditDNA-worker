"""Product links, her comment word, her messages and the connect guide (PO 30 Dec 2026). Off until CUTSELL_SHARE=1.
Nothing is posted or sent from here: /preview only shows what a person would receive."""
from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from cutsell_worker import product_catalog, share_links


def share_on() -> bool:
    return os.environ.get("CUTSELL_SHARE", "").strip() == "1"


def _require_on() -> None:
    if not share_on():
        raise HTTPException(status_code=404, detail="not available")


router = APIRouter(prefix="/v1/share", tags=["share"], dependencies=[Depends(_require_on)])


def _guard(call):
    try:
        return call()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


def _product_name(user_id: str, product_id: str) -> str:
    product = product_catalog.load(user_id)["products"].get(product_id)
    if not product:
        raise HTTPException(status_code=404, detail="product not found")
    return str(product.get("name") or "")


def _view(user_id: str) -> dict:
    data = share_links.load(user_id)
    products = []
    for product_id, product in product_catalog.load(user_id)["products"].items():
        entry = data["products"].get(product_id) or {}
        links = share_links.links_for(data, product_id)
        products.append({"product_id": product_id, "name": product.get("name"),
                         "word": share_links.word_for(data, product_id, product.get("name") or ""),
                         "links": links, "off": entry.get("off") or [],
                         "needs_store_id": bool(entry.get("asin")) and not data["store_id"], "ready": bool(links)})
    return {"store_id": data["store_id"], "word": data["word"], "networks": data["networks"],
            "messages": data["messages"] or list(share_links.DEFAULT_MESSAGES), "products": products}


@router.get("")
def get_share(user_id: str):
    return _guard(lambda: _view(user_id))


class SettingsRequest(BaseModel):
    user_id: str
    store_id: str | None = Field(default=None, max_length=80)
    word: str | None = Field(default=None, max_length=40)
    networks: list[str] | None = Field(default=None, max_length=8)
    steps_done: list[str] | None = Field(default=None, max_length=30)
    messages: list[str] | None = Field(default=None, max_length=5)


@router.put("/settings")
def put_settings(payload: SettingsRequest):
    values = payload.model_dump(exclude_unset=True, exclude={"user_id"})
    _guard(lambda: share_links.set_settings(payload.user_id, **values))
    return _view(payload.user_id)


class ProductRequest(BaseModel):
    user_id: str
    product_id: str = Field(min_length=1, max_length=80)
    amazon: str | None = Field(default=None, max_length=2000)
    tiktok: str | None = Field(default=None, max_length=2000)
    custom: str | None = Field(default=None, max_length=2000)
    word: str | None = Field(default=None, max_length=40)
    off: list[str] | None = Field(default=None, max_length=3)


@router.put("/product")
def put_product(payload: ProductRequest):
    _product_name(payload.user_id, payload.product_id)
    values = payload.model_dump(exclude_unset=True, exclude={"user_id", "product_id"})
    _guard(lambda: share_links.set_product(payload.user_id, payload.product_id, **values))
    return _view(payload.user_id)


@router.get("/guide")
def get_guide(user_id: str, import_videos: bool = False):
    data = _guard(lambda: share_links.load(user_id))
    return {"networks": data["networks"],
            "steps": share_links.guide(data["networks"], data["steps_done"], import_videos=import_videos)}


@router.get("/preview")
def preview(user_id: str, product_id: str, version: int = 0, name: str = "Ana"):
    product_name = _product_name(user_id, product_id)
    message = _guard(lambda: share_links.build_message(share_links.load(user_id), product_id,
                                                       product_name=product_name, commenter=name, version=version))
    return {"message": message}


public_router = APIRouter(tags=["share"], dependencies=[Depends(_require_on)])


@public_router.get("/l/{code}")
def open_short_link(code: str):
    """What a person opens from the message. No session; never cached, so a corrected product is followed at once."""
    url = _guard(lambda: share_links.follow(code))
    if not url:
        raise HTTPException(status_code=404, detail="This link is no longer available.")
    return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store"})
