"""Image generation test (PO 13 Dec 2026): a scene behind a product, cheaply.
Runs inside Modal with the keys stored in Modal secrets (never printed). Generated images go to CutSell's private
storage only (prefix), never to this public repository or its logs. The log shows only model ids, timings, sizes
and HTTP / error codes.

Round 1: background scenes only (no customer photo is sent anywhere).
- OpenAI GPT Image 2, quality low, 1024x1536 (portrait)
- kie.ai Seedream 5.5 text-to-image, 1K, 9:16
"""
import base64, json, os, time, urllib.request, urllib.error
import modal

app = modal.App("cutsell-image-gen-test")
image = modal.Image.debian_slim().pip_install("boto3")

SCENES = {
    "sala": "Empty modern living room, warm afternoon light from a large window, light oak floor, beige wall, a free "
            "empty area in the centre of the floor for a product, photographed for an online shop, realistic photo, "
            "no people, no text, no logos",
    "bano": "Clean bright bathroom counter in white marble with soft morning light, a small plant and a folded towel at "
            "the sides, empty space in the middle for a skincare product, realistic product photo background, no text, "
            "no logos",
    "cocina": "Cozy kitchen counter with light wood and a tiled wall, natural daylight, blurred background, empty space "
              "in front for a product, realistic lifestyle photo, no people, no text, no logos",
    "cuarto": "Minimal bedroom corner with linen bedding, soft neutral colours and warm lamp light, an empty spot on "
              "the nightstand for a product, realistic photo, no people, no text, no logos",
}


def _req(url, body=None, headers=None, method=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"),
                                 headers={**(headers or {}), **({"content-type": "application/json"} if data else {})})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _code(e):
    reason = ""
    try:
        err = json.loads(e.read().decode("utf-8", "replace"))
        reason = (err.get("error") or {}).get("code") or err.get("msg") or ""
    except Exception:
        pass
    return ("HTTP " + str(getattr(e, "code", type(e).__name__)) + " " + str(reason)[:80]).strip()


def _key(*words):
    """The first secret env value whose NAME has all the words (the value is never logged)."""
    for name in sorted(os.environ):
        if all(w in name.upper() for w in words) and os.environ[name].strip():
            return name, os.environ[name].strip()
    return None, ""


@app.function(image=image, secrets=[modal.Secret.from_name("cutsell-worker")], timeout=1800)
def run(prefix):
    import boto3
    s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION") or "us-east-1")
    bucket = os.environ["S3_BUCKET"]
    out = {"results": [], "env_names_kie": [n for n in os.environ if "KIE" in n.upper()]}
    okey_name, okey = _key("OPENAI", "KEY")
    kkey_name, kkey = _key("KIE")
    out["openai_key_name"], out["kie_key_name"] = okey_name, kkey_name

    def save(name, data, ext):
        key = f"{prefix}{name}.{ext}"
        s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType="image/" + ("jpeg" if ext == "jpg" else ext))
        return key

    # OpenAI GPT Image 2, low. Round 1 said "model_not_found" for "gpt-image-2": list the image models this
    # project can use and take the GPT Image 2 family one.
    models = []
    if okey:
        try:
            d = _req("https://api.openai.com/v1/models", headers={"Authorization": "Bearer " + okey}, timeout=60)
            models = sorted(m["id"] for m in d["data"] if "image" in m["id"])
        except urllib.error.HTTPError as e:
            out["openai_models_error"] = _code(e)
    out["openai_image_models"] = models
    print("openai image models:", models)
    pick = next((m for m in ("gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.6-sunburst", "gpt-image-2.5-flare",
                             "gpt-image-2.6-flare", "gpt-image-1.5", "gpt-image-1-mini") if m in models), None)
    out["openai_model_used"] = pick
    if okey and pick:
        for scene, prompt in SCENES.items():
            t0 = time.time()
            row = {"provider": "openai", "model": pick, "quality": "low", "scene": scene}
            try:
                d = _req("https://api.openai.com/v1/images/generations",
                         {"model": pick, "prompt": prompt, "size": "1024x1536", "quality": "low", "n": 1},
                         {"Authorization": "Bearer " + okey})
                img = base64.b64decode(d["data"][0]["b64_json"])
                row.update(key=save(f"openai_low_{scene}", img, "png"), bytes=len(img), usage=d.get("usage"))
            except urllib.error.HTTPError as e:
                row["error"] = _code(e)
            except Exception as e:
                row["error"] = type(e).__name__
            row["seconds"] = round(time.time() - t0, 1)
            out["results"].append(row)
            print(row.get("provider"), row.get("scene"), row.get("seconds"), row.get("error", "ok"), row.get("usage"))

    # kie.ai Seedream 5.5, 1K (round 1 already done: 4 images, 14.4 credits)
    if kkey and False:
        head = {"Authorization": "Bearer " + kkey}
        try:
            credit = _req("https://api.kie.ai/api/v1/chat/credit", headers=head, timeout=60)
            out["kie_credit_before"] = credit.get("data")
        except Exception as e:
            out["kie_credit_before"] = _code(e) if isinstance(e, urllib.error.HTTPError) else type(e).__name__
        for scene, prompt in SCENES.items():
            t0 = time.time()
            row = {"provider": "kie", "model": "seedream/5-5-text-to-image", "size": "1K", "scene": scene}
            try:
                d = _req("https://api.kie.ai/api/v1/jobs/createTask",
                         {"model": "seedream/5-5-text-to-image",
                          "input": {"prompt": prompt, "aspect_ratio": "9:16", "size": "1K", "output_format": "jpeg"}},
                         head)
                task = (d.get("data") or {}).get("taskId")
                if not task:
                    raise RuntimeError("no task: " + str(d.get("code")) + " " + str(d.get("msg"))[:80])
                state, info = "", {}
                for _ in range(90):
                    time.sleep(4)
                    info = _req(f"https://api.kie.ai/api/v1/jobs/recordInfo?taskId={task}", headers=head).get("data") or {}
                    state = str(info.get("state") or "")
                    if state in ("success", "fail"):
                        break
                if state != "success":
                    raise RuntimeError("state " + state + " " + str(info.get("failMsg") or "")[:80])
                urls = json.loads(info.get("resultJson") or "{}").get("resultUrls") or []
                img = urllib.request.urlopen(urls[0], timeout=120).read()
                row.update(key=save(f"kie_seedream55_{scene}", img, "jpg"), bytes=len(img), cost_time=info.get("costTime"))
            except urllib.error.HTTPError as e:
                row["error"] = _code(e)
            except Exception as e:
                row["error"] = str(e)[:120] if isinstance(e, RuntimeError) else type(e).__name__
            row["seconds"] = round(time.time() - t0, 1)
            out["results"].append(row)
            print(row.get("provider"), row.get("scene"), row.get("seconds"), row.get("error", "ok"))
        try:
            out["kie_credit_after"] = _req("https://api.kie.ai/api/v1/chat/credit", headers=head, timeout=60).get("data")
        except Exception:
            pass

    s3.put_object(Bucket=bucket, Key=f"{prefix}resultado_openai.json", Body=json.dumps(out, indent=1).encode(),
                  ContentType="application/json")
    print("openai key:", bool(okey), "| kie key:", bool(kkey), "| kie env names:", out["env_names_kie"],
          "| credit:", out.get("kie_credit_before"), "->", out.get("kie_credit_after"))
    print("ok:", sum(1 for r in out["results"] if "key" in r), "of", len(out["results"]))


@app.function(image=image, secrets=[modal.Secret.from_name("cutsell-worker")], timeout=600)
def fetch(prefix):
    """The test's own generated images (no customer media) + the result json, to be encrypted on the runner."""
    import boto3
    s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION") or "us-east-1")
    bucket = os.environ["S3_BUCKET"]
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])]
    return {k.split("/")[-1]: s3.get_object(Bucket=bucket, Key=k)["Body"].read() for k in keys}


@app.local_entrypoint()
def main(prefix: str = "pruebas/image-gen/", only_fetch: bool = False):
    if not only_fetch:
        run.remote(prefix)
    files = fetch.remote(prefix)
    # Only an encrypted blob leaves the runner (RSA-OAEP + AES-GCM, public key in this folder; the private key
    # never touches the repository).
    import io, zipfile
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    key, nonce = AESGCM.generate_key(bit_length=256), os.urandom(12)
    pub = serialization.load_pem_public_key(open("result_pub.pem", "rb").read())
    wrapped = pub.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    open("result.enc", "wb").write(len(wrapped).to_bytes(2, "big") + wrapped + nonce + AESGCM(key).encrypt(nonce, buf.getvalue(), None))
    print("encrypted files:", len(files))
