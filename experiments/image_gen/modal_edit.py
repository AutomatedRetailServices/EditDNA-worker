"""Exercise (PO 13 Dec 2026): her product photo + a reference post -> the same kind of scene with HER product.
Two steps, so no picture is ever readable in this public repository or its logs:
  keygen: Modal makes an RSA key pair, keeps the private key in a private Modal Dict, prints only the PUBLIC key.
  edit:   the two input pictures arrive here ENCRYPTED with that public key (inputs.enc); only Modal can open
          them. The generated pictures go to private storage and come back as an encrypted blob.
The log shows only model ids, timings, token counts and error codes."""
import base64, io, json, os, time, urllib.request, urllib.error
import modal

app = modal.App("cutsell-image-edit-test")
image = modal.Image.debian_slim().pip_install("boto3", "requests", "cryptography")
KEYS = modal.Dict.from_name("cutsell-image-test-keys", create_if_missing=True)

PROMPT = ("The first image is the product: a 3 ft artificial boxwood topiary with three round balls on a twisted "
          "trunk, in a blue and white floral ceramic pot. The second image is only a style reference. Create a new "
          "realistic photo of a sunny patio entrance like the reference: a white stucco wall, a black glass door on "
          "the left, an olive tree, white and blue hydrangeas, a light stone floor and soft shadows of leaves on the "
          "wall. Place two of the product from the first image at the entrance of the patio corridor, standing on "
          "the floor in front of the wall. Keep the product exactly as in the first image: the same three balls, the "
          "same trunk and the same blue and white floral pot. Do not add any text, price, logo, watermark, sticker, "
          "user interface or person.")


@app.function(image=image, timeout=300)
def keygen():
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    KEYS["private"] = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                        serialization.NoEncryption())
    return key.public_key().public_bytes(serialization.Encoding.PEM,
                                         serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def _open(blob, private_pem):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    n = int.from_bytes(blob[:2], "big")
    key = serialization.load_pem_private_key(private_pem, None).decrypt(
        blob[2:2 + n], padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return AESGCM(key).decrypt(blob[2 + n:14 + n], blob[14 + n:], None)


@app.function(image=image, secrets=[modal.Secret.from_name("cutsell-worker")], timeout=1800)
def edit(inputs_enc: bytes, prefix: str):
    import zipfile, boto3, requests
    files = {i.filename: zipfile.ZipFile(io.BytesIO(_open(inputs_enc, KEYS["private"]))).read(i.filename)
             for i in zipfile.ZipFile(io.BytesIO(_open(inputs_enc, KEYS["private"]))).infolist()}
    s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION") or "us-east-1")
    bucket = os.environ["S3_BUCKET"]
    for name, data in files.items():
        s3.put_object(Bucket=bucket, Key=prefix + "in_" + name, Body=data, ContentType="image/jpeg")
    out = {"results": []}

    def save(name, data, ext):
        s3.put_object(Bucket=bucket, Key=prefix + name + "." + ext, Body=data, ContentType="image/" + ext)

    okey = os.environ.get("OPENAI_API_KEY", "").strip()
    for quality in ("low", "low", "medium"):
        t0, row = time.time(), {"provider": "openai", "model": "gpt-image-2", "quality": quality}
        try:
            r = requests.post("https://api.openai.com/v1/images/edits", headers={"Authorization": "Bearer " + okey},
                              data={"model": "gpt-image-2", "prompt": PROMPT, "size": "1024x1536", "quality": quality},
                              files=[("image[]", ("producto.jpg", files["producto.jpg"], "image/jpeg")),
                                     ("image[]", ("referencia.jpg", files["referencia.jpg"], "image/jpeg"))],
                              timeout=300)
            d = r.json()
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code} {(d.get('error') or {}).get('code')}")
            n = sum(1 for x in out["results"] if x.get("quality") == quality)
            save(f"openai_{quality}_{n + 1}", base64.b64decode(d["data"][0]["b64_json"]), "png")
            row["usage"] = d.get("usage")
        except Exception as e:
            row["error"] = str(e)[:120]
        row["seconds"] = round(time.time() - t0, 1)
        out["results"].append(row)
        print(row)

    kkey = os.environ.get("KIE_API_KEY", "").strip()
    head = {"Authorization": "Bearer " + kkey, "content-type": "application/json"}
    urls = [s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": prefix + "in_" + n}, ExpiresIn=900)
            for n in ("producto.jpg", "referencia.jpg")]          # never printed
    before = requests.get("https://api.kie.ai/api/v1/chat/credit", headers=head, timeout=60).json().get("data")
    for i in range(2):
        t0, row = time.time(), {"provider": "kie", "model": "seedream/5-5-image-to-image", "size": "1.5K"}
        try:
            d = requests.post("https://api.kie.ai/api/v1/jobs/createTask", headers=head, timeout=60, json={
                "model": "seedream/5-5-image-to-image",
                "input": {"prompt": PROMPT, "image_urls": urls, "aspect_ratio": "2:3", "size": "1.5K",
                          "output_format": "jpeg"}}).json()
            task = (d.get("data") or {}).get("taskId")
            if not task:
                raise RuntimeError(f"no task {d.get('code')} {str(d.get('msg'))[:80]}")
            for _ in range(100):
                time.sleep(4)
                info = requests.get(f"https://api.kie.ai/api/v1/jobs/recordInfo?taskId={task}", headers=head,
                                    timeout=60).json().get("data") or {}
                if info.get("state") in ("success", "fail"):
                    break
            if info.get("state") != "success":
                raise RuntimeError(f"state {info.get('state')} {str(info.get('failMsg'))[:80]}")
            img = requests.get(json.loads(info["resultJson"])["resultUrls"][0], timeout=120).content
            save(f"kie_seedream55_{i + 1}", img, "jpeg")
        except Exception as e:
            row["error"] = str(e)[:120]
        row["seconds"] = round(time.time() - t0, 1)
        out["results"].append(row)
        print(row)
    out["kie_credit"] = [before, requests.get("https://api.kie.ai/api/v1/chat/credit", headers=head, timeout=60).json().get("data")]
    print("kie credit:", out["kie_credit"])
    s3.put_object(Bucket=bucket, Key=prefix + "resultado.json", Body=json.dumps(out, indent=1).encode())
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
            if not o["Key"].split("/")[-1].startswith("in_")]
    return {k.split("/")[-1]: s3.get_object(Bucket=bucket, Key=k)["Body"].read() for k in keys}


@app.local_entrypoint()
def main(mode: str = "edit", prefix: str = "pruebas/image-edit/"):
    if mode == "keygen":
        print("PUBLIC KEY (safe to show):")
        print(keygen.remote())
        return
    files = edit.remote(open("inputs.enc", "rb").read(), prefix)
    import zipfile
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
