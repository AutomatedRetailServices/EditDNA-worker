"""Exercise 2 (PO 13 Dec 2026): the reference is an IDEA, not a picture to copy.
1. Selly (Claude Sonnet) looks at her product photo + the reference post and writes the idea in words (where this kind
   of product goes, the mood) and 3 NEW scenes: other places, other architecture, other colours.
2. GPT Image 2 (low) gets ONLY her product photo + one new scene: the reference picture is never sent to it.
Inputs arrive encrypted (private key only in a private Modal Dict); results go back encrypted. Logs: ids, timings,
token counts only."""
import base64, io, json, os, time
import modal

app = modal.App("cutsell-image-idea-test")
image = modal.Image.debian_slim().pip_install("boto3", "requests", "cryptography")
KEYS = modal.Dict.from_name("cutsell-image-test-keys", create_if_missing=True)

IDEA_PROMPT = """You help a TikTok Shop creator make product photos. Image 1 is HER product. Image 2 is a post she likes,
only as INSPIRATION. Do not copy image 2: understand its idea (where this kind of product is placed, how it is shown,
the mood) and invent NEW places for her product.

Answer with JSON only:
{"product": "<exact visual description of the product in image 1: shape, parts, colours, materials, pot/packaging>",
 "idea": "<the idea of image 2 in one sentence, general, without copying its details>",
 "scenes": ["<scene 1>", "<scene 2>", "<scene 3>"]}

Each scene is a full image prompt for a realistic vertical photo: a DIFFERENT place, architecture, colours and light
from image 2 and from each other (for example another style of house, another entrance, a balcony, a hallway inside),
where this product would really be used, showing the product clearly and big enough to see. Say how many of the
product to place (1 or 2) and where. End every scene with: "The product must look exactly like the product photo.
No text, no price, no logo, no watermark, no people." """


def _open(blob, private_pem):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    n = int.from_bytes(blob[:2], "big")
    key = serialization.load_pem_private_key(private_pem, None).decrypt(
        blob[2:2 + n], padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return AESGCM(key).decrypt(blob[2 + n:14 + n], blob[14 + n:], None)


@app.function(image=image, secrets=[modal.Secret.from_name("cutsell-worker")], timeout=1800)
def idea(inputs_enc: bytes):
    import zipfile, requests
    z = zipfile.ZipFile(io.BytesIO(_open(inputs_enc, KEYS["private"])))
    files = {n: z.read(n) for n in z.namelist()}
    out, results = {}, {}
    t0 = time.time()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(files[n]).decode()}}
               for n in ("producto.jpg", "referencia.jpg")] + [{"type": "text", "text": IDEA_PROMPT}]
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=180, headers={
        "x-api-key": os.environ["ANTHROPIC_API_KEY"].strip(), "anthropic-version": "2023-06-01",
        "content-type": "application/json"},
        json={"model": "claude-sonnet-5-5", "max_tokens": 1500, "messages": [{"role": "user", "content": content}]})
    d = r.json()
    print("selly:", r.status_code, d.get("usage"), round(time.time() - t0, 1), "s")
    text = "".join(b.get("text", "") for b in d.get("content", []))
    plan = json.loads(text[text.find("{"):text.rfind("}") + 1])
    out["plan"], out["selly_usage"] = plan, d.get("usage")
    okey = os.environ["OPENAI_API_KEY"].strip()
    for i, scene in enumerate(plan["scenes"][:3]):
        t0 = time.time()
        prompt = "The product (image 1): " + plan["product"] + "\n\n" + scene
        r = requests.post("https://api.openai.com/v1/images/edits", headers={"Authorization": "Bearer " + okey},
                          data={"model": "gpt-image-2", "prompt": prompt, "size": "1024x1536", "quality": "low"},
                          files=[("image[]", ("producto.jpg", files["producto.jpg"], "image/jpeg"))], timeout=300)
        d = r.json()
        row = {"scene": i + 1, "status": r.status_code, "usage": d.get("usage"), "seconds": round(time.time() - t0, 1)}
        print(row)
        if r.status_code == 200:
            results[f"escena_{i + 1}.png"] = base64.b64decode(d["data"][0]["b64_json"])
    results["plan.json"] = json.dumps(out, indent=1, ensure_ascii=False).encode()
    return results


@app.local_entrypoint()
def main():
    files = idea.remote(open("inputs.enc", "rb").read())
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
