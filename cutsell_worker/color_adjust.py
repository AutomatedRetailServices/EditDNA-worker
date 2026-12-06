"""Colour adjustments for the whole video (PO 6 Dec 2026, "ampliar las cosas para editar"): exposure, contrast,
saturation, warmth and vignette -- the basic grade every editor has. Draft field `color_adjust` (absent = none):

    exposure     -1..1   stops (x 2^exposure)            0 = as recorded
    contrast     -1..1   around mid grey (x 1 + contrast)
    saturation   -1..1   (x 1 + saturation; -1 = black and white)
    temperature  -1..1   cool (blue) .. warm (orange): red x 1 + 0.12 t, blue x 1 - 0.12 t
    vignette      0..1   darker corners

Drawn on HER picture (after framing and her colour filter, before captions and graphics). The iPhone uses Core
Image filters with the same numbers (MatchMotor.colorAdjust)."""
from __future__ import annotations

import math
from dataclasses import dataclass

KEYS = ("exposure", "contrast", "saturation", "temperature", "vignette")
RANGES = {"exposure": (-1.0, 1.0), "contrast": (-1.0, 1.0), "saturation": (-1.0, 1.0), "temperature": (-1.0, 1.0),
          "vignette": (0.0, 1.0)}
WARMTH = 0.12


@dataclass(frozen=True)
class ColorAdjust:
    exposure: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    temperature: float = 0.0
    vignette: float = 0.0

    @property
    def is_neutral(self) -> bool:
        return all(abs(getattr(self, k)) < 1e-4 for k in KEYS)


def from_dict(raw) -> ColorAdjust | None:
    if raw in (None, {}, ""):
        return None
    if not isinstance(raw, dict):
        raise ValueError("color_adjust must be an object")
    values = {}
    for key, value in raw.items():
        if key not in KEYS:
            raise ValueError(f"unknown color_adjust {key}")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"color_adjust {key} must be a number") from None
        low, high = RANGES[key]
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"color_adjust {key} must be between {low} and {high}")
        values[key] = number
    adjust = ColorAdjust(**values)
    return None if adjust.is_neutral else adjust


def to_dict(adjust: ColorAdjust | None) -> dict:
    if adjust is None:
        return {}
    return {k: round(getattr(adjust, k), 4) for k in KEYS if abs(getattr(adjust, k)) >= 1e-4}


def ffmpeg_filters(adjust: ColorAdjust | None) -> list[str]:
    """Per channel v (0..1): ((v x 2^exposure x warmth) - 0.5) x (1 + contrast) + 0.5, then saturation, vignette."""
    if adjust is None or adjust.is_neutral:
        return []
    k = 2.0 ** adjust.exposure
    c = 1.0 + adjust.contrast
    gains = {"r": k * (1 + WARMTH * adjust.temperature), "g": k, "b": k * (1 - WARMTH * adjust.temperature)}
    curve = {ch: f"clip(((val/255)*{g:.5f}-0.5)*{c:.5f}+0.5,0,1)*255" for ch, g in gains.items()}
    out = [f"lutrgb=r='{curve['r']}':g='{curve['g']}':b='{curve['b']}'"]
    if abs(adjust.saturation) >= 1e-4:
        out.append(f"hue=s={max(0.0, 1.0 + adjust.saturation):.4f}")
    if adjust.vignette >= 1e-4:
        out.append(f"vignette=angle={adjust.vignette * math.pi / 3:.4f}")
    return out
