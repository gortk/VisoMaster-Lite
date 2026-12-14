"""Eye symmetry fix: the same iris and pupil on both eyes, looking the same way.

Face swappers and restorers often draw two different irises (different size, pupil,
colour, or looking in slightly different directions). This module takes the iris of the
better eye, rebuilds it as a complete disc, and draws it on both eyes with the same
size and the same gaze. Eyelids, lashes and the white of the eye are left alone: only
the iris area, clipped to the eye opening, is repainted.

It works on CPU on a small crop around the eyes (a few milliseconds), so it needs no
extra VRAM. Eye geometry comes from the MediaPipe 478-point face mesh (eye contours and
iris landmarks), which the app already has as the ``FaceLandmark478`` model.

Everything is in the 512 px aligned-face crop coordinates.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# --- MediaPipe 478-point mesh indices -------------------------------------------------
# "image-left" eye = the subject's right eye (landmark 468 is its iris centre).
_EYES = {
    "left": dict(  # eye on the left of the image
        contour=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        iris_center=468,
        iris_ring=[469, 470, 471, 472],
        left_corner=33,
        right_corner=133,
        upper=159,
        lower=145,
    ),
    "right": dict(  # eye on the right of the image
        contour=[362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
        iris_center=473,
        iris_ring=[474, 475, 476, 477],
        left_corner=362,
        right_corner=263,
        upper=386,
        lower=374,
    ),
}

# --- Validity gates (all relative to the eye width) -----------------------------------
_MIN_OPENNESS = 0.17  # eye height / eye width; below this the eye is (nearly) closed
_IRIS_RADIUS_RANGE = (0.12, 0.32)  # iris radius / eye width
_MAX_IRIS_ROUNDNESS = 0.25  # spread of the iris ring radii
_WIDTH_RATIO_RANGE = (0.6, 1.6)  # eye width ratio: rejects strong profile views
_MIN_REFERENCE_VISIBLE = 0.45  # share of the reference iris that must be visible

# --- Iris texture (polar) -------------------------------------------------------------
_ANGLES = 128
_RADII = 36
_U_MAX = 1.15  # polar texture reaches slightly past the iris edge
_WRAP = 2  # wrap-around columns for seamless sampling
_PAINT_EDGE = (1.04, 0.10)  # iris is painted out to ~1.04 r, feathered over 0.10 r
_MIN_GAIN, _MAX_GAIN = 0.8, 1.25  # brightness adaptation limits


class _Eye:
    """Geometry of one eye in ROI coordinates."""

    def __init__(self, name, spec, pts, roi_origin, roi_shape):
        self.name = name
        ox, oy = roi_origin
        offset = np.array([ox, oy], dtype=np.float32)
        self.poly = pts[spec["contour"]] - offset
        self.center = pts[spec["iris_center"]] - offset
        ring = pts[spec["iris_ring"]] - offset
        dists = np.linalg.norm(ring - self.center, axis=1)
        self.radius = float(dists.mean())
        self.roundness = float(dists.std() / max(self.radius, 1e-6))
        left_corner = pts[spec["left_corner"]] - offset
        right_corner = pts[spec["right_corner"]] - offset
        self.width = float(np.linalg.norm(right_corner - left_corner))
        self.valid = self.width >= 8.0
        if not self.valid:
            return
        self.u = (right_corner - left_corner) / self.width
        self.v = np.array([-self.u[1], self.u[0]], dtype=np.float32)  # points "down"
        self.mid = (left_corner + right_corner) / 2.0
        upper = pts[spec["upper"]] - offset
        lower = pts[spec["lower"]] - offset
        self.openness = float(np.linalg.norm(upper - lower) / self.width)
        rel = self.center - self.mid
        self.gaze = np.array(
            [np.dot(rel, self.u), np.dot(rel, self.v)], dtype=np.float32
        ) / self.width
        self.radius_rel = self.radius / self.width

        h, w = roi_shape
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(self.poly).astype(np.int32)], 255)
        self.open_mask = mask
        self.open_inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
        self.open_soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.9)

    def passes_gates(self) -> bool:
        if not self.valid or self.openness < _MIN_OPENNESS:
            return False
        if not (_IRIS_RADIUS_RANGE[0] <= self.radius_rel <= _IRIS_RADIUS_RANGE[1]):
            return False
        if self.roundness > _MAX_IRIS_ROUNDNESS:
            return False
        poly = np.round(self.poly).astype(np.int32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(poly, (float(self.center[0]), float(self.center[1])), False) >= 0

    def visibility(self) -> float:
        """Share of the iris disc that lies inside the eye opening."""
        disc = np.zeros_like(self.open_mask)
        cv2.circle(
            disc,
            (int(round(self.center[0])), int(round(self.center[1]))),
            max(1, int(round(self.radius))),
            255,
            -1,
        )
        area = float((disc > 0).sum())
        return float(((disc > 0) & (self.open_mask > 0)).sum() / area) if area else 0.0


def _iris_texture(roi: np.ndarray, eye: _Eye) -> np.ndarray | None:
    """Complete iris disc in polar form (radii x angles x 3) from the visible part."""
    phi = np.linspace(0.0, 2.0 * math.pi, _ANGLES, endpoint=False, dtype=np.float32)
    u = np.linspace(0.0, _U_MAX, _RADII, dtype=np.float32)
    xs = (eye.center[0] + (u[:, None] * eye.radius) * np.cos(phi)[None, :]).astype(np.float32)
    ys = (eye.center[1] + (u[:, None] * eye.radius) * np.sin(phi)[None, :]).astype(np.float32)
    colors = cv2.remap(roi, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = (
        cv2.remap(
            eye.open_inner.astype(np.float32), xs, ys, cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        > 127.0
    )
    inside_iris = u <= 1.0
    if valid[inside_iris].mean() < _MIN_REFERENCE_VISIBLE:
        return None

    texture = colors.copy()
    previous = None
    for j in range(_RADII):
        row_valid = valid[j]
        if row_valid.sum() >= max(6, int(0.15 * _ANGLES)):
            # Hidden sectors (under the eyelid) get the typical colour of this radius.
            median = np.median(colors[j][row_valid], axis=0)
            texture[j][~row_valid] = median
            previous = median
        elif previous is not None:
            texture[j] = previous
        else:
            texture[j] = colors[j]
    return texture


def _render_iris(
    texture: np.ndarray, center: np.ndarray, radius: float, roi_shape
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """Draw the polar iris texture at ``center`` with ``radius`` (window + alpha)."""
    h, w = roi_shape
    half = int(math.ceil(radius * (_PAINT_EDGE[0] + 0.3))) + 2
    x0 = max(0, int(math.floor(center[0])) - half)
    x1 = min(w, int(math.floor(center[0])) + half + 1)
    y0 = max(0, int(math.floor(center[1])) - half)
    y1 = min(h, int(math.floor(center[1])) + half + 1)
    window = (slice(y0, y1), slice(x0, x1))

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - center[0], yy - center[1]
    rho = np.sqrt(dx * dx + dy * dy) / max(radius, 1e-6)
    phi = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)

    padded = np.concatenate([texture[:, -_WRAP:], texture, texture[:, :_WRAP]], axis=1)
    map_x = (phi / (2.0 * math.pi) * _ANGLES + _WRAP).astype(np.float32)
    map_y = np.clip(rho / _U_MAX * (_RADII - 1), 0, _RADII - 1).astype(np.float32)
    rendered = cv2.remap(padded, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = np.clip((_PAINT_EDGE[0] - rho) / _PAINT_EDGE[1], 0.0, 1.0)
    return window, rendered, alpha.astype(np.float32)


def _sclera_color(roi: np.ndarray, eye: _Eye, old_iris_area: np.ndarray) -> np.ndarray:
    """Typical colour of the white of the eye: the bright half of the visible eye pixels."""
    usable = (eye.open_inner > 0) & (old_iris_area == 0)
    pixels = roi[usable]
    if len(pixels) < 10:
        pixels = roi[eye.open_inner > 0]
    if len(pixels) == 0:
        return np.array([225.0, 220.0, 215.0], dtype=np.float32)
    luma = _luma(pixels)
    bright = pixels[luma >= np.median(luma)]
    return np.median(bright, axis=0).astype(np.float32)


def _luma(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def symmetrize_eyes(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    reference: str = "Auto",
    gaze_mode: str = "Average of both eyes",
    match_brightness: bool = True,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
    """Give both eyes the same iris/pupil, at the same gaze.

    ``rgb`` is the 512 px face (uint8, HxWx3), ``landmarks`` the 478 mesh points in the
    same coordinates. Returns ``(x0, y0, x1, y1, edited_roi, alpha)``: the edited crop
    (uint8) and a 0..1 mask of the pixels that changed, or None when the eyes cannot be
    handled safely (closed, turned away, iris not found...) and nothing should change.
    """
    if landmarks is None or len(landmarks) < 478:
        return None
    pts = np.asarray(landmarks[:, :2], dtype=np.float32)
    if not np.isfinite(pts).all():
        return None

    # Crop around both eyes.
    contour_idx = _EYES["left"]["contour"] + _EYES["right"]["contour"]
    cpts = pts[contour_idx]
    margin = 12
    x0 = max(0, int(math.floor(cpts[:, 0].min())) - margin)
    y0 = max(0, int(math.floor(cpts[:, 1].min())) - margin)
    x1 = min(rgb.shape[1], int(math.ceil(cpts[:, 0].max())) + margin)
    y1 = min(rgb.shape[0], int(math.ceil(cpts[:, 1].max())) + margin)
    if x1 - x0 < 24 or y1 - y0 < 12:
        return None
    roi_u8 = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    roi = roi_u8.astype(np.float32)
    shape = roi.shape[:2]

    eyes = {
        name: _Eye(name, spec, pts, (x0, y0), shape) for name, spec in _EYES.items()
    }
    left, right = eyes["left"], eyes["right"]
    if not (left.passes_gates() and right.passes_gates()):
        return None
    ratio = left.width / right.width
    if not (_WIDTH_RATIO_RANGE[0] <= ratio <= _WIDTH_RATIO_RANGE[1]):
        return None

    # Which eye supplies the iris texture.
    scores = {
        name: eye.visibility() - 0.5 * eye.roundness for name, eye in eyes.items()
    }
    if reference.startswith("Image-left"):
        order = ["left", "right"]
    elif reference.startswith("Image-right"):
        order = ["right", "left"]
    else:
        order = sorted(scores, key=scores.get, reverse=True)
    texture = None
    for name in order:  # fall back to the other eye if the first is unusable
        texture = _iris_texture(roi, eyes[name])
        if texture is not None:
            break
    if texture is None:
        return None

    # Common iris size and gaze (in each eye's own frame).
    radius_rel = float(np.mean([left.radius_rel, right.radius_rel]))
    if gaze_mode.startswith("Average"):
        gaze = (left.gaze + right.gaze) / 2.0
        gazes = {"left": gaze, "right": gaze}
    else:
        gazes = {"left": left.gaze, "right": right.gaze}

    edited = roi.copy()
    for name, eye in eyes.items():
        new_radius = radius_rel * eye.width
        new_center = eye.mid + (gazes[name][0] * eye.u + gazes[name][1] * eye.v) * eye.width

        window, rendered, alpha = _render_iris(texture, new_center, new_radius, shape)
        open_soft = eye.open_soft[window]
        paint = alpha * open_soft

        if match_brightness:
            old_disc = np.zeros(shape, np.uint8)
            cv2.circle(
                old_disc,
                (int(round(eye.center[0])), int(round(eye.center[1]))),
                max(1, int(round(0.85 * eye.radius))),
                255,
                -1,
            )
            old_pixels = (old_disc > 0) & (eye.open_inner > 0)
            core = (alpha >= 0.99) & (eye.open_inner[window] > 0)
            if old_pixels.sum() > 12 and core.sum() > 12:
                gain = float(_luma(roi[old_pixels]).mean() / max(_luma(rendered[core]).mean(), 1.0))
                rendered = np.where(
                    rendered.max(axis=2, keepdims=True) > 235.0,  # keep highlights
                    rendered,
                    rendered * float(np.clip(gain, _MIN_GAIN, _MAX_GAIN)),
                )

        # Remove what is left of the old iris where the new one does not cover it.
        old_area = np.zeros(shape, np.uint8)
        cv2.circle(
            old_area,
            (int(round(eye.center[0])), int(round(eye.center[1]))),
            max(1, int(round(1.2 * eye.radius))),
            255,
            -1,
        )
        old_area = cv2.bitwise_and(old_area, eye.open_mask)
        new_cover = np.zeros(shape, np.uint8)
        cv2.circle(
            new_cover,
            (int(round(new_center[0])), int(round(new_center[1]))),
            max(1, int(round(_PAINT_EDGE[0] * new_radius))),
            255,
            -1,
        )
        leftover = cv2.bitwise_and(old_area, cv2.bitwise_not(new_cover))
        if leftover.sum() > 0.04 * max(1, int((old_area > 0).sum())) * 255:
            # Fill with the colour of the white of this eye (not inpainting: it drags
            # skin colour in from the eyelids).
            sclera = _sclera_color(roi, eye, old_area)
            soft = cv2.GaussianBlur(old_area.astype(np.float32) / 255.0, (0, 0), 0.8)
            soft = np.minimum(soft, eye.open_soft)
            edited = edited * (1.0 - soft[..., None]) + sclera[None, None, :] * soft[..., None]

        region = edited[window]
        edited[window] = region * (1.0 - paint[..., None]) + np.clip(rendered, 0, 255) * paint[..., None]

    edited_u8 = np.clip(np.round(edited), 0, 255).astype(np.uint8)
    changed = (np.abs(edited_u8.astype(np.int16) - roi_u8.astype(np.int16)).max(axis=2) > 0)
    alpha_out = changed.astype(np.float32)
    return x0, y0, x1, y1, edited_u8, alpha_out
