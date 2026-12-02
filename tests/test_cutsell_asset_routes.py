import io, json
from cutsell_app import asset_routes as ar


class FakeS3:
    def __init__(self, keys, manifest=None):
        self.keys = keys; self.manifest = manifest; self.signed = []
    def list_objects_v2(self, **kw):
        assert kw["Prefix"] == ar.DESIGN_PREFIX
        return {"Contents": [{"Key": k, "Size": 10} for k in self.keys], "IsTruncated": False}
    def generate_presigned_url(self, op, Params, ExpiresIn):
        assert op == "get_object" and ExpiresIn == ar.LINK_SECONDS
        self.signed.append(Params["Key"]); return "https://signed/" + Params["Key"]
    def get_object(self, Bucket, Key):
        assert Key == ar.SFX_PREFIX + "manifest.json"
        return {"Body": io.BytesIO(json.dumps(self.manifest).encode())}


def test_design_manifest_signs_only_design_media():
    c = FakeS3([ar.DESIGN_PREFIX + "selly_mode_clon.mp4", ar.DESIGN_PREFIX + "card_create.png",
                ar.DESIGN_PREFIX + "notes.txt", ar.DESIGN_PREFIX + "sub/x.mp4"])
    out = ar.design_manifest(c, "cutsell-videos")
    assert [a["name"] for a in out["assets"]] == ["card_create.png", "selly_mode_clon.mp4"]
    assert all(k.startswith(ar.DESIGN_PREFIX) for k in c.signed) and len(c.signed) == 2


def test_routes_are_registered_and_not_public():
    from cutsell_app.main import app
    from cutsell_app.auth_middleware import PUBLIC_PATHS
    paths = set(app.openapi()["paths"])
    assert "/v1/design/manifest" in paths
    assert "/v1/design/manifest" not in PUBLIC_PATHS
