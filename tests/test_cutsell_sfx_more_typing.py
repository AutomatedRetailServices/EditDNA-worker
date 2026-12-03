"""PO 3 Dec 2026: Typing 2/3/4 join the official sounds, each with its long file."""
from cutsell_worker.sfx_library import SFX_IDS, sfx_object_key, sound_effect


def test_typing2_is_an_official_sound_with_its_long_file():
    assert {"typing2", "typing2_long"} <= SFX_IDS
    assert sound_effect("typing2").name == "Typing 2"
    assert sfx_object_key("typing2") == "assets/sfx/v1/typing2_3s.m4a"
    assert sfx_object_key("typing2_long") == "assets/sfx/v1/typing2.m4a"


def test_typing3_and_typing4():
    assert sound_effect("typing3").name == "Typing 3" and sound_effect("typing4").name == "Typing 4"
    assert sfx_object_key("typing3_long") == "assets/sfx/v1/typing3.m4a"
    assert sfx_object_key("typing4") == "assets/sfx/v1/typing4_3s.m4a"


def test_the_first_six_sounds_stay_the_same():
    assert sfx_object_key("typing") == "assets/sfx/v1/typing_3s.m4a"
    assert sfx_object_key("typing_long") == "assets/sfx/v1/typing.m4a"
    for sfx_id in ("tap", "good", "wrong", "glass"):
        assert sfx_id in SFX_IDS
