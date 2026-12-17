"""Iris color changer: repaint the iris of the final donor face with a palette color.

The goal is a *believable* eye, not a flat tint, so the original iris is never
replaced. Instead its structure is kept and only its color is remapped:

* Everything is done in CIELAB. The lightness of every pixel (fibres, the dark limbal
  ring, the pupil, eyelid shadow and the catchlight) is kept, so all the fine detail and
  lighting of the original eye survives. Only a gentle lightness shift moves the iris
  toward the brightness of the target color (a dark brown iris cannot become a light blue
  one by hue alone).
* The chroma (a, b) is replaced by the target color, with a small part of the original
  color variation put back so the iris is not one flat shade, and slightly less
  saturation on lighter fibres like a real iris.
* The target chroma is capped at what real irises reach, so a vivid palette color never
  gives neon eyes, and the user's strength slider scales it further.
* The pupil and the darkest pixels (limbal ring, lash shadow) are left alone, as are
  catchlights and the white of the eye (clipped by the iris circle and a "looks like
  sclera" test), so the pupil stays black and the highlights stay white.
* Colors that fall outside sRGB are desaturated instead of clipped, which avoids hue
  shifts and banding.

This is the generalisation of "desaturate the iris, then tint it": the lightness plays
the role of the grayscale version, but the shift and the variation make it look natural.

It works on CPU on a small crop around the eyes (a few milliseconds), no extra VRAM.
Eye geometry comes from the MediaPipe 478-point mesh, like the Eye Symmetry Fix.
Everything is in the 512 px aligned-face crop coordinates.

The palette lives in ``iris_palette.json`` next to this file. Edit that file to add,
remove or rename colors (``{"colors": [{"name": "...", "hex": "#RRGGBB"}, ...]}``); a
missing or broken file falls back to the built-in list below.
"""

from __future__ import annotations

import json
import math
import os
from typing import Sequence

import cv2
import numpy as np

from app.processors.utils import eye_symmetry

# --- Palette -------------------------------------------------------------------------
# (name, hex): the eye color table supplied by the user (approximate hex codes).
DEFAULT_PALETTE: list[tuple[str, str]] = [
    ("Dark Espresso", "#2C1008"),
    ("Dark Brown", "#3B1F0E"),
    ("Medium Brown", "#6A3C1A"),
    ("Light Brown", "#A0724A"),
    ("Milk Chocolate", "#7B4F2E"),
    ("Orange-Amber", "#CC7722"),
    ("Yellow-Amber", "#D4A017"),
    ("Brown-Hazel", "#7A5230"),
    ("Green-Hazel", "#6B7A4A"),
    ("Golden Hazel", "#9C7A30"),
    ("Olive Green", "#7D8B4A"),
    ("True Green", "#4E7C59"),
    ("Blue-Green", "#4A7C89"),
    ("Gray-Green", "#7A9080"),
    ("Sky Blue", "#89B4CC"),
    ("Ice Blue", "#C8D8E8"),
    ("Cornflower Blue", "#6D9BC3"),
    ("Steel Blue", "#5580A0"),
    ("Periwinkle Blue", "#9098C8"),
    ("Medium Gray", "#8E9BA8"),
    ("Steel Gray", "#5C6E7E"),
    ("Stormy Gray", "#6A808A"),
    ("Violet (Rare)", "#8080C0"),
    ("Red / Pink", "#B07070"),
]
DEFAULT_COLOR_NAME = "Sky Blue"

_PALETTE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris_palette.json")
_palette_cache: dict[str, str] | None = None


def _normalize_hex(value: str) -> str | None:
    value = str(value).strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        return None
    try:
        int(value, 16)
    except ValueError:
        return None
    return "#" + value.upper()


def load_palette(force: bool = False) -> dict[str, str]:
    """Ordered ``{name: "#RRGGBB"}``: the JSON file if valid, else the built-in list."""
    global _palette_cache
    if _palette_cache is not None and not force:
        return _palette_cache
    palette: dict[str, str] = {}
    try:
        with open(_PALETTE_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        entries = data.get("colors", data) if isinstance(data, dict) else data
        if isinstance(entries, dict):
            entries = [{"name": k, "hex": v} for k, v in entries.items()]
        for entry in entries:
            name = str(entry.get("name", "")).strip()
            hex_value = _normalize_hex(entry.get("hex", ""))
            if name and hex_value and name not in palette:
                palette[name] = hex_value
    except Exception:
        palette = {}
    if not palette:
        palette = {name: _normalize_hex(h) or h for name, h in DEFAULT_PALETTE}
    _palette_cache = palette
    return palette


def palette_names() -> list[str]:
    return list(load_palette().keys())


def default_color_name() -> str:
    names = palette_names()
    return DEFAULT_COLOR_NAME if DEFAULT_COLOR_NAME in names else names[0]


def hex_for(name: str) -> str:
    palette = load_palette()
    return palette.get(name) or palette[default_color_name()]


def hex_to_rgb(hex_value: str) -> tuple[int, int, int]:
    h = _normalize_hex(hex_value) or "#808080"
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


# --- Tunables ------------------------------------------------------------------------
_MAX_CHROMA = 38.0  # Lab chroma cap: what natural irises reach (keeps colors realistic)
_L_SHIFT_GAIN = 0.75  # how far the iris lightness moves toward the target lightness
_L_SHIFT_LIMITS = (-24.0, 26.0)
_KEEP_ORIGINAL_VARIATION = 0.30  # share of the original (a, b) variation put back
_LIGHT_FIBRE_DESAT = 0.12  # lighter fibres are slightly less saturated
_MIN_OPENNESS = 0.12  # eye height / eye width below which the eye is treated as closed
_IRIS_RADIUS_RANGE = (0.10, 0.36)  # iris radius / eye width
_MAX_ROUNDNESS = 0.35
_EDGE = (1.03, 0.12)  # recolor out to ~1.03 r, feathered over 0.12 r
_MARGIN = 12


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_lab(rgb_u8_or_f: np.ndarray, scale: float) -> np.ndarray:
    arr = np.ascontiguousarray(rgb_u8_or_f.astype(np.float32) / scale)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(lab.astype(np.float32)), cv2.COLOR_LAB2RGB)


def target_lab(color: str | Sequence[int]) -> tuple[float, float, float]:
    """Lab (L 0..100) of a hex string or an (r, g, b) tuple."""
    rgb = hex_to_rgb(color) if isinstance(color, str) else tuple(int(c) for c in color)
    lab = _rgb_to_lab(np.array([[rgb]], dtype=np.float32), 255.0)[0, 0]
    return float(lab[0]), float(lab[1]), float(lab[2])


def _eye_usable(eye: "eye_symmetry._Eye") -> bool:
    if not eye.valid or eye.openness < _MIN_OPENNESS:
        return False
    if not (_IRIS_RADIUS_RANGE[0] <= eye.radius_rel <= _IRIS_RADIUS_RANGE[1]):
        return False
    if eye.roundness > _MAX_ROUNDNESS:
        return False
    poly = np.round(eye.poly).astype(np.int32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(eye.center[0]), float(eye.center[1])), False) >= 0


def _recolor_one_eye(
    roi_lab: np.ndarray,
    eye: "eye_symmetry._Eye",
    t_lab: tuple[float, float, float],
    strength: float,
    out_lab: np.ndarray,
    out_weight: np.ndarray,
) -> None:
    h, w = roi_lab.shape[:2]
    cx, cy = float(eye.center[0]), float(eye.center[1])
    radius = max(float(eye.radius), 2.0)

    # Window around the iris.
    half = int(math.ceil(radius * (_EDGE[0] + 0.35))) + 3
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half + 1)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    win = (slice(y0, y1), slice(x0, x1))
    lab = roi_lab[win]
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    rho = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius

    # Where the iris is: the disc (feathered) inside the eye opening.
    disc = np.clip((_EDGE[0] - rho) / _EDGE[1], 0.0, 1.0)
    opening = cv2.GaussianBlur(eye.open_inner.astype(np.float32) / 255.0, (0, 0), 1.0)[win]
    geo = disc * opening
    if float(geo.max()) < 0.05:
        return

    # References measured on the iris annulus (avoids pupil, limbus and eyelids).
    annulus = (rho > 0.45) & (rho < 0.92) & (eye.open_inner[win] > 0)
    if int(annulus.sum()) < 12:
        return
    ring_L = L[annulus]
    L_ref = float(np.median(ring_L))
    ring_A, ring_B = float(np.median(A[annulus])), float(np.median(B[annulus]))
    inside = (rho < 0.95) & (eye.open_inner[win] > 0)
    L_dark = float(np.percentile(L[inside], 4)) if int(inside.sum()) > 12 else L_ref * 0.4
    L_dark = min(L_dark, L_ref - 4.0)

    # Sclera lightness (to keep the white of the eye and iris <= sclera).
    old_area = np.zeros((h, w), np.uint8)
    cv2.circle(old_area, (int(round(cx)), int(round(cy))), max(1, int(round(1.2 * radius))), 255, -1)
    sclera_px = (eye.open_inner > 0) & (old_area == 0)
    if int(sclera_px.sum()) >= 10:
        sc_L = roi_lab[..., 0][sclera_px]
        L_sclera = float(np.median(sc_L[sc_L >= np.median(sc_L)]))
    else:
        L_sclera = 88.0
    L_sclera = max(L_sclera, L_ref + 6.0)

    # Per-pixel weights.
    spread = max(L_ref - L_dark, 8.0)
    w_not_pupil = _smoothstep((L - L_dark) / spread, 0.22, 0.80)  # pupil/limbus/lash shadow stay
    w_not_highlight = 1.0 - _smoothstep(L, L_ref + 20.0, L_ref + 40.0)  # catchlights stay
    w_not_sclera = 1.0 - _smoothstep(L, 0.90 * L_sclera, 1.0 * L_sclera) * _smoothstep(rho, 0.55, 0.9)
    w = geo * w_not_pupil * w_not_highlight * w_not_sclera * float(strength)
    if float(w.max()) < 0.02:
        return

    tL, tA, tB = t_lab
    t_chroma = math.hypot(tA, tB)
    chroma = min(t_chroma, _MAX_CHROMA)
    if t_chroma > 1e-3:
        ua, ub = tA / t_chroma, tB / t_chroma
    else:
        ua = ub = 0.0

    # Lightness: keep the structure, shift toward the target brightness.
    shift = float(np.clip(_L_SHIFT_GAIN * (tL - L_ref), *_L_SHIFT_LIMITS))
    L_new = L + shift * w_not_pupil
    L_new = np.minimum(L_new, np.maximum(L, 0.93 * L_sclera))  # never brighter than the sclera

    # Chroma: target color, lighter fibres slightly less saturated, original variation kept.
    contrast = np.clip((L - L_ref) / 30.0, -1.0, 1.0)
    scale = np.clip(1.0 - _LIGHT_FIBRE_DESAT * contrast, 0.8, 1.15)
    a_new = chroma * scale * ua + _KEEP_ORIGINAL_VARIATION * (A - ring_A)
    b_new = chroma * scale * ub + _KEEP_ORIGINAL_VARIATION * (B - ring_B)

    # Cool targets (blue/green/gray) get a faint warm ring around the pupil, like real eyes.
    hue = math.degrees(math.atan2(tB, tA)) % 360.0
    warm_diff = min(abs(hue - 75.0), 360.0 - abs(hue - 75.0))
    if warm_diff > 45.0 and chroma > 6.0:
        ring = _smoothstep(rho, 0.18, 0.34) * (1.0 - _smoothstep(rho, 0.42, 0.62))
        mix = 0.14 * ring * min(1.0, (warm_diff - 45.0) / 45.0)
        a_new = a_new * (1.0 - mix) + 7.0 * mix
        b_new = b_new * (1.0 - mix) + 24.0 * mix

    new_lab = np.stack([L_new, a_new, b_new], axis=-1)

    # Gamut: desaturate the pixels that fall outside sRGB instead of clipping them.
    for _ in range(5):
        rgb = _lab_to_rgb(new_lab)
        bad = ((rgb < -0.002) | (rgb > 1.002)).any(axis=2)
        if not bad.any():
            break
        new_lab[bad, 1] *= 0.85
        new_lab[bad, 2] *= 0.85

    # Mix into the iris window: lightness follows the full weight, chroma too.
    wl = w[..., None]
    mixed = lab * (1.0 - wl) + new_lab * wl
    cur_w = out_weight[win]
    take = w > cur_w
    out_lab[win] = np.where(take[..., None], mixed, out_lab[win])
    out_weight[win] = np.maximum(cur_w, w)


def recolor_irises(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    color: str | Sequence[int],
    strength: float = 1.0,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
    """Recolor the irises of a 512 px face (uint8 HxWx3, RGB).

    Returns ``(x0, y0, x1, y1, edited_roi, alpha)`` like ``eye_symmetry.symmetrize_eyes``
    (edited crop as uint8 and a 0..1 mask of the changed pixels), or None when nothing
    should change (no usable eye, strength 0...).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0 or landmarks is None or len(landmarks) < 478:
        return None
    pts = np.asarray(landmarks[:, :2], dtype=np.float32)
    if not np.isfinite(pts).all():
        return None

    contour_idx = eye_symmetry._EYES["left"]["contour"] + eye_symmetry._EYES["right"]["contour"]
    cpts = pts[contour_idx]
    x0 = max(0, int(math.floor(cpts[:, 0].min())) - _MARGIN)
    y0 = max(0, int(math.floor(cpts[:, 1].min())) - _MARGIN)
    x1 = min(rgb.shape[1], int(math.ceil(cpts[:, 0].max())) + _MARGIN)
    y1 = min(rgb.shape[0], int(math.ceil(cpts[:, 1].max())) + _MARGIN)
    if x1 - x0 < 24 or y1 - y0 < 12:
        return None

    roi_u8 = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    shape = roi_u8.shape[:2]
    eyes = [
        eye_symmetry._Eye(name, spec, pts, (x0, y0), shape)
        for name, spec in eye_symmetry._EYES.items()
    ]
    usable = [e for e in eyes if _eye_usable(e)]
    if not usable:
        return None

    roi_lab = _rgb_to_lab(roi_u8, 255.0)
    out_lab = roi_lab.copy()
    out_weight = np.zeros(shape, np.float32)
    t_lab = target_lab(color)
    for eye in usable:
        _recolor_one_eye(roi_lab, eye, t_lab, strength, out_lab, out_weight)
    if float(out_weight.max()) < 0.02:
        return None

    out_rgb = np.clip(_lab_to_rgb(out_lab), 0.0, 1.0)
    edited = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
    # Only touch the pixels that were actually repainted (no color-space round trip noise).
    alpha = np.clip(out_weight * 4.0, 0.0, 1.0).astype(np.float32)
    blended = np.round(
        roi_u8.astype(np.float32) * (1.0 - alpha[..., None]) + edited.astype(np.float32) * alpha[..., None]
    )
    edited_u8 = np.clip(blended, 0, 255).astype(np.uint8)
    changed = (np.abs(edited_u8.astype(np.int16) - roi_u8.astype(np.int16)).max(axis=2) > 0)
    return x0, y0, x1, y1, edited_u8, changed.astype(np.float32)
