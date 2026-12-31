"""Product links, the comment word, the message and the connect guide (fakeredis, no network)."""
import fakeredis
import pytest

from cutsell_worker import product_catalog, project_store, share_links as sl


@pytest.fixture()
def r(monkeypatch):
    client = fakeredis.FakeRedis()
    for module in (project_store, product_catalog, sl):
        monkeypatch.setattr(module, "_redis_client", lambda c=None, _r=client: _r)
    return client


@pytest.mark.parametrize("url", [
    "https://www.amazon.com/CeraVe-Cleanser/dp/B01MSSDEPK/ref=sr_1_1?tag=someoneelse-20&x=1",
    "amazon.com/dp/B01MSSDEPK", "https://www.amazon.com/gp/product/B01MSSDEPK?psc=1",
    "https://m.amazon.com/gp/aw/d/b01mssdepk",
    "https://www.amazon.com/sspa/click?ie=UTF8&url=%2FCeraVe%2Fdp%2FB01MSSDEPK%2Fref%3Dsr"])
def test_any_amazon_product_link_gives_the_product(url):
    assert sl.amazon_asin(url) == "B01MSSDEPK"


@pytest.mark.parametrize("url", ["https://amazon.com.evil.co/dp/B01MSSDEPK", "https://evil.co/dp/B01MSSDEPK",
                                 "https://www.amazon.com/s?k=toner", "https://amzn.to/3abc", "", "toner",
                                 "https://www.amazon.com@evil.co/dp/B01MSSDEPK", "javascript:alert(1)"])
def test_other_links_are_refused(url):
    with pytest.raises(ValueError):
        sl.amazon_asin(url)


def test_store_id():
    assert sl.clean_store_id(" Swanny-20 ") == "swanny-20" and sl.clean_store_id("") is None
    for bad in ("onamzswanny-20", "swanny", "swanny-20&tag=x-20"):
        with pytest.raises(ValueError):
            sl.clean_store_id(bad)


def test_her_store_id_is_the_only_tag_and_without_it_no_amazon_link(r):
    sl.set_product("u", "p", amazon="https://www.amazon.com/dp/B01MSSDEPK?tag=other-20")
    assert sl.links_for(sl.load("u"), "p") == {}
    assert sl.build_message(sl.load("u"), "p", product_name="Toner", commenter="Ana", version=0) is None
    sl.set_settings("u", store_id="swanny-20")
    assert sl.links_for(sl.load("u"), "p") == {"amazon": "https://www.amazon.com/dp/B01MSSDEPK?tag=swanny-20"}


def test_changing_one_thing_keeps_the_rest_and_users_are_apart(r):
    sl.set_settings("u", store_id="swanny-20", networks=["instagram"])
    sl.set_product("u", "p", amazon="amazon.com/dp/B01MSSDEPK", word="Toner")
    sl.set_product("u", "p", tiktok="https://www.tiktok.com/view/product/1")
    assert set(sl.links_for(sl.load("u"), "p")) == {"tiktok", "amazon"}
    sl.set_product("u", "p", off=["amazon"])
    data = sl.load("u")
    assert set(sl.links_for(data, "p")) == {"tiktok"} and sl.word_for(data, "p") == "toner"
    assert data["store_id"] == "swanny-20" and data["networks"] == ["instagram"]
    sl.set_product("u", "p", tiktok="")
    assert sl.links_for(sl.load("u"), "p") == {} and sl.load("other") == sl._empty()


def test_word():
    assert sl.suggest_word("Hydrating Facial Cleanser, 16 oz") == "cleanser" and sl.suggest_word("X9") == "link"
    assert sl.asks_for_link("TONER please!! 😍", "toner") and sl.asks_for_link("Link?", "toner")
    assert not sl.asks_for_link("stoner vibes", "toner") and not sl.asks_for_link("love it", "toner")
    assert sl.asks_for_link("jabón!", sl.clean_word("Jabón"))
    with pytest.raises(ValueError):
        sl.clean_word("two words")


def test_never_the_same_version_twice_in_a_row_and_stable_per_comment():
    last = None
    seen = set()
    for i in range(300):
        v = sl.pick_version(f"c{i}", last)
        assert v != last and 0 <= v < 5 and v == sl.pick_version(f"c{i}", last)
        seen.add(v)
        last = v
    assert seen == set(range(5))


def test_message_has_the_links_the_commission_note_and_a_name_cannot_inject(r):
    sl.set_settings("u", store_id="swanny-20")
    sl.set_product("u", "p", amazon="amazon.com/dp/B01MSSDEPK", custom="http://mystore.com/x")
    m = sl.build_message(sl.load("u"), "p", product_name="Toner", commenter="{product} http://bad.co/x", version=0)
    assert m["greeting"].count("Toner") == 1 and "." not in m["greeting"] and "/" not in m["greeting"] and "{" not in m["greeting"]
    assert [b["title"] for b in m["buttons"]] == ["Shop on Amazon", "View product"]
    assert m["buttons"][1]["url"] == "https://mystore.com/x" and m["plain"].endswith(sl.DISCLOSURE)


def test_guide_has_every_step_she_needs_and_only_those():
    ids = lambda *a, **k: [s["id"] for s in sl.guide(*a, **k)]
    assert ids(["youtube"]) == ["yt_channel", "amazon_store_id", "amazon_sites"]
    assert ids(["instagram"]) == ["ig_professional", "ig_messages", "amazon_store_id", "amazon_sites"]
    assert "tiktok_18" not in ids(["tiktok"]) and "fb_ig_link" in ids(["facebook", "instagram"])
    assert ids(list(sl.NETWORKS), import_videos=True) == [s["id"] for s in sl.GUIDE]
    assert ids([]) == [] and sl.guide(["youtube"], ["yt_channel"])[0]["done"]


def test_routes_are_off_by_default_then_work(r, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from cutsell_app.share_routes import router
    app = FastAPI()
    app.include_router(router)
    api = TestClient(app)
    monkeypatch.delenv("CUTSELL_SHARE", raising=False)
    assert api.get("/v1/share", params={"user_id": "u"}).status_code == 404
    monkeypatch.setenv("CUTSELL_SHARE", "1")
    pid = product_catalog.create("u", brand="CeraVe", product="Hydrating Toner")["product_id"]
    out = api.put("/v1/share/product", json={"user_id": "u", "product_id": pid, "amazon": "amazon.com/dp/B01MSSDEPK"})
    assert out.json()["products"][0] | {} and out.json()["products"][0]["needs_store_id"] is True
    out = api.put("/v1/share/settings", json={"user_id": "u", "store_id": "swanny-20", "networks": ["instagram"]}).json()
    assert out["products"][0]["ready"] and out["products"][0]["word"] == "toner"
    assert api.put("/v1/share/settings", json={"user_id": "u", "store_id": "onamz-20"}).status_code == 422
    assert api.put("/v1/share/product", json={"user_id": "x", "product_id": pid, "word": "a"}).status_code == 404
    assert len(api.get("/v1/share/guide", params={"user_id": "u"}).json()["steps"]) == 4
    assert "tag=swanny-20" in api.get("/v1/share/preview", params={"user_id": "u", "product_id": pid}).json()["message"]["plain"]


def test_short_links_follow_a_correction_count_taps_and_go_with_the_account(r):
    sl.set_settings("u", store_id="swanny-20")
    sl.set_product("u", "p", amazon="amazon.com/dp/B01MSSDEPK", custom="https://mystore.com/x")
    links = sl.short_links("u", "p", "https://cutsell.ai/")
    assert links == sl.short_links("u", "p", "https://cutsell.ai") and links["custom"].startswith("https://cutsell.ai/l/")
    assert links["amazon"] == "https://www.amazon.com/dp/B01MSSDEPK?tag=swanny-20"     # through us it could lose the commission
    code = links["custom"].rsplit("/", 1)[1]
    assert sl.follow(code) == "https://mystore.com/x"
    sl.set_product("u", "p", custom="https://mystore.com/y", off=["amazon", "custom"])
    assert sl.follow(code) == "https://mystore.com/y"     # already sent: still works
    assert sl.short_links("u", "p", "https://cutsell.ai") == {} and sl.taps("u") == {"p": 2}
    assert sl.follow("nothere12") is None and sl.follow("../../x") is None
    r.delete(*sl.account_keys("u"))
    assert r.keys() == [] and sl.follow(code) is None


def test_the_short_link_is_the_only_new_door_without_a_session(r, monkeypatch):
    from fastapi.testclient import TestClient
    from cutsell_app import auth_middleware
    from cutsell_app.main import app
    monkeypatch.setattr(auth_middleware, "_auth_required", lambda: True)
    monkeypatch.setenv("CUTSELL_SHARE", "1")
    sl.set_settings("u", store_id="swanny-20")
    sl.set_product("u", "p", custom="https://mystore.com/x")
    path = sl.short_links("u", "p", "https://x.co")["custom"].replace("https://x.co", "")
    api = TestClient(app, follow_redirects=False)
    out = api.get(path)
    assert out.status_code == 302 and out.headers["location"] == "https://mystore.com/x"
    assert api.post(path).status_code == 401 and api.get("/v1/share?user_id=u").status_code == 401
    assert api.get("/l/").status_code == 401 and api.get(path + "/x").status_code == 401
    monkeypatch.delenv("CUTSELL_SHARE")
    assert api.get(path).status_code == 404
