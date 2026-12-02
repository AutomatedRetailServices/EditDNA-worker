"""Read-only links to the app's own design and sound assets (PO 2 Dec).

The approved design media (Selly videos per mode, menu cards, launch screen parts) lives in the
media bucket at ``assets/design/v1/`` (the sounds keep their own route in main.py). The app asks here for short-lived GET links; nothing is uploaded or deleted,
no key or bucket credential leaves the server, and only those two fixed prefixes can be signed.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from cutsell_worker.config import load_runtime_config

router = APIRouter()

DESIGN_PREFIX = "assets/design/v1/"
SFX_PREFIX = "assets/sfx/v1/"
LINK_SECONDS = 6 * 3600
DESIGN_TYPES = (".mp4", ".png")


def _client():
    import boto3

    config = load_runtime_config()
    return boto3.client("s3", region_name=config.aws_region or "auto"), config.s3_bucket


def design_manifest(client, bucket: str) -> dict:
    items = []
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": DESIGN_PREFIX}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            name = obj["Key"][len(DESIGN_PREFIX):]
            if "/" in name or not name.endswith(DESIGN_TYPES):
                continue
            url = client.generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": obj["Key"]}, ExpiresIn=LINK_SECONDS)
            items.append({"name": name, "size": int(obj.get("Size", 0)), "url": url})
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    items.sort(key=lambda row: row["name"])
    return {"version": "v1", "expires_in": LINK_SECONDS, "assets": items}


@router.get("/v1/design/manifest")
def get_design_manifest():
    client, bucket = _client()
    if not bucket:
        raise HTTPException(status_code=503, detail="storage is not configured")
    return design_manifest(client, bucket)
