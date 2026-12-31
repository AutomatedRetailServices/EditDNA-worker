"""Same product on Amazon? Sure, ask or none (no network, no AI)."""
import pytest

from cutsell_worker import product_match as pm

A = "B00TTD9BRC"


def one(brand, name, title, asin=A, **k):
    return pm.choose(brand, name, [{"asin": asin, "title": title, **k}])["answer"]


@pytest.mark.parametrize("brand,name,title,answer", [
    ("Glow Recipe", "HOT SALE! Watermelon Glow PHA+BHA Pore-Tight Toner 5.07 fl oz",
     "Glow Recipe Watermelon Glow PHA + BHA Pore Tight Toner, 5.07 Fl Oz", "sure"),
    ("CeraVe", "Hydrating Facial Cleanser", "CeraVe Hydrating Facial Cleanser | Moisturizing Face Wash 16 oz", "sure"),
    ("CeraVe", "Hydrating Facial Cleanser 16 oz", "CeraVe Hydrating Facial Cleanser 3 oz travel", "ask"),
    ("Goli", "Ashwagandha Gummies 60 count", "Goli Ashwagandha Gummies Pack of 2, 60 Count", "sure"),
    ("CeraVe", "Hydrating Facial Cleanser", "Cetaphil Hydrating Facial Cleanser 16 oz", "none"),
    ("CeraVe", "Hydrating Facial Cleanser", "CeraVe Moisturizing Cream", "none"),
    ("Levis", "511 slim jeans", "Levis 512 slim jeans", "ask"),
    (None, "Portable Blender USB", "Portable Blender USB rechargeable", "ask"),
    ("Dior", "", "Dior Lip Glow", "none")])
def test_answers(brand, name, title, answer):
    assert one(brand, name, title) == answer


def test_two_equal_results_ask_and_the_sold_out_one_is_never_sure():
    two = [{"asin": "B000000001", "title": "Dior Lip Glow Balm"}, {"asin": "B000000002", "title": "Dior Lip Glow Oil"}]
    out = pm.choose("Dior", "Lip Glow", two)
    assert out["answer"] == "ask" and out["pick"] is None and len(out["options"]) == 2
    assert one("Dior", "Lip Glow", "Dior Lip Glow", in_stock=False) == "ask"


def test_bad_rows_and_repeats_are_ignored():
    rows = [{"title": "Dior Lip Glow"}, {"asin": "x", "title": "Dior Lip Glow"}, {"asin": A, "title": "Dior Lip Glow"},
            {"asin": A.lower(), "title": "Dior Lip Glow"}]
    out = pm.choose("Dior", "Lip Glow", rows)
    assert out["answer"] == "sure" and out["pick"]["asin"] == A and len(out["options"]) == 1
    assert pm.choose("Dior", "Lip Glow", [])["answer"] == "none" and pm.choose("Dior", "Lip Glow", None)["options"] == []


def test_search_text_drops_shop_noise():
    assert pm.search_text("CeraVe", "HOT SALE CeraVe Hydrating Cleanser Free Shipping") == "CeraVe Hydrating Cleanser"


def test_another_version_of_the_same_line_is_never_sure():
    """31 Dec: real search results. It was sure of the wrong one (Tarte shimmer glass)."""
    assert one("Tarte", "maracuja juicy lip plump rose", "tarte maracuja juicy shimmer glass lip plump full size, rose") == "ask"
    goli = [{"asin": "B0F284XV4Z", "title": "Goli Zero Sugar Apple Cider Vinegar Gummies 60 Count"},
            {"asin": "B07R8GD47V", "title": "Goli Apple Cider Vinegar Gummies - Worlds First ACV Gummy with Vitamin B12 60 Count"}]
    out = pm.choose("Goli", "apple cider vinegar gummies 60 count", goli)
    assert out["answer"] == "sure" and out["pick"]["asin"] == "B07R8GD47V"
    bissell = [{"asin": "B0D847DFL3", "title": "Bundle of BISSELL Little Green Portable Carpet Cleaner 1400B + Pet Pro Oxy"},
               {"asin": "B0016HF5GK", "title": "BISSELL Little Green Multi-Purpose Portable Carpet Cleaner, 1400B"}]
    assert pm.choose("Bissell", "Little Green portable carpet cleaner 1400B", bissell)["pick"]["asin"] == "B0016HF5GK"
