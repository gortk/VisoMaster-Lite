"""Helpers for "Automatic Sharpness" of Auto Blend Softening.

Auto Blend Softening softens the restored face until its sharpness score matches the
sharpness score of the original target face (plus the "Adjust Sharpness" offset). Two
things make that raw target a poor choice, and this module measures both:

* **Noise.** Camera noise inflates the sharpness score (Laplacian variance and edge
  density), so the swap would be matched to grain it then gets again from the ISO
  noise simulation. The measured noise is taken out of both parts of the score:
  the Laplacian variance by subtracting the noise variance (independent signals add
  up), and the edge density by measuring it on a smoothed copy of the face, where
  the noise is negligible and can be removed exactly, then converting back to full
  resolution with a calibrated ratio (``clean_edge_fraction``). Doing the edge part
  at full resolution is not possible on noisy faces: the noise alone already crosses
  the gradient threshold on most pixels, which hides the real edges.
* **Surroundings.** The face can be sharper or softer than the rest of the picture
  (focus, motion, upscaling). ``surround_blur_delta`` compares the edge blur of the
  face with the edge blur around it and returns how much softer the surroundings are.

Everything here is plain numpy/OpenCV and works on small CPU arrays.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# Same kernels / threshold as PipelineProcessor.sharpness_score.
_KERNEL_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
_KERNEL_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_KERNEL_SOBEL_Y = _KERNEL_SOBEL_X.T.copy()
_TENENGRAD_THRESHOLD = 0.05

# Noise model constants (same as FrameWorker.apply_iso_noise).
_LUMA_SIGMA_PER_AMOUNT = 0.577
_CHROMA_VAR_COEF = 0.478
_SIGNAL_SLOPE_BASE = 1.45
_SIGNAL_SLOPE = 0.75
_SIGNAL_NORM = 1.075
_BLUR_OFF_BELOW = 0.3

# Surround bias.
SURROUND_WEIGHT = 0.5  # "bias toward" the surroundings, not a full match
MAX_BLUR_DELTA_PX = 4.0
_MIN_EDGE_PIXELS = 80

# Safety limits of the automatic offset. The noise and blur measurements are only
# reliable on native camera pixels, so they count less on upscaled faces and not at
# all on palette media (GIF dithering looks like noise), and the target can never
# drop far below the face's own score.
_TRUST_FULL_UP_TO = 1.0  # face upscale factor with fully trusted measurements
_TRUST_NONE_FROM = 2.0  # face upscale factor from which they are ignored
_MAX_DROP = (0.15, 0.35)  # largest relative score drop (no trust, full trust)
_MAX_OFFSET = (10.0, 40.0)  # largest negative slider value (no trust, full trust)


def resolve_adjust(
    lap: float,
    edge: float,
    lap_ratio: float,
    edge_ratio: float,
    blur_ratio: float,
    upscale: float,
    palette_media: bool = False,
) -> float:
    """Automatic "Adjust Sharpness" (slider units, always <= 0)."""
    span = _TRUST_NONE_FROM - _TRUST_FULL_UP_TO
    trust = float(np.clip((_TRUST_NONE_FROM - upscale) / span, 0.0, 1.0))
    if palette_media:
        trust = 0.0

    def lerp(pair: tuple[float, float]) -> float:
        return pair[0] + (pair[1] - pair[0]) * trust

    face_score = 100.0 * combined_score(lap, edge)
    target = 100.0 * combined_score(
        lap * (1.0 - trust * (1.0 - lap_ratio)),
        edge * (1.0 - trust * (1.0 - edge_ratio)),
    )
    # The surround bias stays partly active: soft media should still look soft.
    target *= 1.0 - (1.0 - blur_ratio) * (0.5 + 0.5 * trust)
    floor = -min(lerp(_MAX_DROP) * face_score * 10.0, lerp(_MAX_OFFSET))
    return float(np.clip((target - face_score) * 10.0, floor, 0.0))


def _gaussian_noise_blur(noise: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur renormalised to unit variance (as in the ISO noise simulation)."""
    if sigma < _BLUR_OFF_BELOW:
        return noise
    radius = max(1, int(math.ceil(sigma * 3)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    gain = 1.0 / float(np.sum(kernel**2))
    out = np.stack(
        [
            cv2.sepFilter2D(
                plane.astype(np.float32),
                -1,
                kernel.reshape(-1, 1),
                kernel.reshape(1, -1),
                borderType=cv2.BORDER_REFLECT,
            )
            for plane in noise
        ]
    )
    return out * gain


def noise_laplacian_variance(
    amount: float,
    chroma_percent: float,
    grain_size: float,
    mean_luma: float,
) -> float:
    """Laplacian variance (``sharpness_score`` units) that ISO noise alone produces."""
    if amount <= 0.0:
        return 0.0
    gray = _noise_gray_field(amount, chroma_percent, grain_size, mean_luma, size=192)
    lap = cv2.filter2D(gray, -1, _KERNEL_LAP, borderType=cv2.BORDER_REFLECT)
    return float(lap[2:-2, 2:-2].var())


# Edge fraction measured on a copy smoothed with a gaussian of this sigma (pixels), and
# how much larger it is than at full resolution: mean of P(sigma) / P(0) over 40
# synthetic faces (standard deviation 15-20 %). The finest scale at which the noise
# alone crosses the threshold on few pixels is used, so the noise correction is exact.
_EDGE_SCALES = (0.0, 1.0, 1.5, 2.0, 3.0, 4.0)
_EDGE_SCALE_RATIO = {0.0: 1.0, 1.0: 1.149, 1.5: 1.297, 2.0: 1.444, 3.0: 1.714, 4.0: 1.936}
_RELIABLE_NOISE_EDGE = 0.08  # noise edge fraction below which a scale is trusted


def _noise_gray_field(
    amount: float,
    chroma_percent: float,
    grain_size: float,
    mean_luma: float,
    size: int = 256,
) -> np.ndarray:
    """Grayscale (0..1) ISO noise of the given parameters, as ``sharpness_score`` sees it."""
    rng = np.random.default_rng(1234)
    f = float(np.clip(chroma_percent, 0.0, 100.0)) / 100.0
    n = rng.standard_normal((3, size, size)).astype(np.float32)
    n_y = _gaussian_noise_blur(n[0:1], grain_size)[0]
    n_c = _gaussian_noise_blur(n[1:3], grain_size * 1.8 + 0.4)
    cb = n_c[0] * (0.5 * f)
    cr = n_c[1] * (0.5 * f)
    noise = np.stack(
        [n_y + 1.402 * cr, n_y - 0.344 * cb - 0.714 * cr, n_y + 1.772 * cb]
    ) / math.sqrt(1.0 + _CHROMA_VAR_COEF * f * f)
    level = (_SIGNAL_SLOPE_BASE - _SIGNAL_SLOPE * mean_luma) / _SIGNAL_NORM
    sigma = _LUMA_SIGMA_PER_AMOUNT * amount * level
    return (noise * sigma).mean(axis=0) / 255.0


def _edge_fraction(gray: np.ndarray, border: int) -> float:
    gx = cv2.filter2D(gray, -1, _KERNEL_SOBEL_X, borderType=border)
    gy = cv2.filter2D(gray, -1, _KERNEL_SOBEL_Y, borderType=border)
    return float((np.hypot(gx, gy) > _TENENGRAD_THRESHOLD).mean())


def _smooth(gray: np.ndarray, sigma: float) -> np.ndarray:
    return gray if sigma <= 0.0 else cv2.GaussianBlur(gray, (0, 0), sigma)


def clean_edge_fraction(gray: np.ndarray, noise_field: np.ndarray) -> float:
    """Edge fraction (``sharpness_score``'s Tenengrad part) of the image without noise.

    ``gray`` is the 0..1 grayscale image, ``noise_field`` a synthetic grayscale noise
    field with the measured noise parameters. The noise share is removed with
    ``1 - (1 - P) = (1 - p_signal)(1 - p_noise)`` at the finest smoothing scale where
    the noise barely crosses the threshold, then converted to full resolution.
    """
    observed_full = _edge_fraction(gray, cv2.BORDER_CONSTANT)
    scale = _EDGE_SCALES[-1]
    noise_p = 0.0
    for candidate in _EDGE_SCALES:
        noise_p = _edge_fraction(_smooth(noise_field, candidate), cv2.BORDER_REFLECT)
        scale = candidate
        if noise_p <= _RELIABLE_NOISE_EDGE:
            break
    observed = (
        observed_full
        if scale == 0.0
        else _edge_fraction(_smooth(gray, scale), cv2.BORDER_CONSTANT)
    )
    if noise_p >= 0.97:
        return 0.0
    signal = 1.0 - (1.0 - observed) / (1.0 - noise_p)
    return float(np.clip(signal / _EDGE_SCALE_RATIO[scale], 0.0, observed_full))


def combined_score(lap_var: float, edge_fraction: float, comb_weight: float = 0.5) -> float:
    """Same combination as ``sharpness_score`` (before the x100 used by the caller)."""
    return comb_weight * lap_var + (1.0 - comb_weight) * edge_fraction


def estimate_blur_sigma(
    rgb: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, int] | None:
    """Edge blur (gaussian sigma, in pixels) of an image region, see ``_reblur_sigma``.

    Sharp images are measured with a small re-blur; when that reports a clearly soft
    image the measurement is repeated with a wider one, which stays accurate for
    larger blur.
    """
    result = _reblur_sigma(rgb, mask, 1.0, 1.5)
    if result is not None and result[0] > 1.3:
        wide = _reblur_sigma(rgb, mask, 1.5, 3.0)
        if wide is not None:
            return wide
    return result


def _reblur_sigma(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    pre_sigma: float,
    reblur_sigma: float,
) -> tuple[float, int] | None:
    """Edge blur (gaussian sigma, in pixels) of an image region, by edge re-blurring.

    A step edge blurred with sigma s has a peak gradient ratio before / after an extra
    blur of sigma r of sqrt((s^2 + r^2) / s^2), which gives s back. Only strong local
    gradient maxima inside ``mask`` are used, and the median keeps it robust.
    Returns ``(sigma, edge_count)`` or None when there are too few edges.
    """
    x = np.ascontiguousarray(rgb, dtype=np.float32)
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    y1 = cv2.GaussianBlur(y, (0, 0), pre_sigma)
    y2 = cv2.GaussianBlur(y1, (0, 0), reblur_sigma)

    def grad(plane: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        return np.hypot(gx, gy)

    g1, g2 = grad(y1), grad(y2)
    local_max = g1 >= cv2.dilate(g1, np.ones((5, 5), np.uint8))
    sel = local_max & (g2 > 1e-3)
    border = max(3, int(3 * (pre_sigma + reblur_sigma)))
    sel[:border, :] = sel[-border:, :] = False
    sel[:, :border] = sel[:, -border:] = False
    if mask is not None:
        sel &= mask
    values = g1[sel]
    if values.size < _MIN_EDGE_PIXELS:
        return None
    strong = values >= max(4.0, float(np.percentile(values, 60)))
    ratios = (g1[sel] / g2[sel])[strong]
    ratios = ratios[ratios > 1.0001]
    if ratios.size < _MIN_EDGE_PIXELS // 2:
        return None
    ratio = float(np.median(ratios))
    sigma_total = reblur_sigma / math.sqrt(max(ratio * ratio - 1.0, 1e-6))
    sigma = math.sqrt(max(sigma_total**2 - pre_sigma**2, 0.0))
    return float(min(sigma, 12.0)), int(ratios.size)


def surround_blur_delta(
    rgb: np.ndarray, face_box: tuple[float, float, float, float]
) -> float:
    """How much blurrier (gaussian sigma, pixels) the area around the face is.

    ``rgb`` is a region around the face and ``face_box`` the face rectangle in that
    region's coordinates. Returns the extra blur (weighted by ``SURROUND_WEIGHT`` and
    capped) to apply to the face's sharpness target, or 0 when the surroundings are
    as sharp as the face or cannot be measured.
    """
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = face_box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) / 2.0, (y1 - y0) / 2.0

    def box_mask(scale: float) -> np.ndarray:
        m = np.zeros((h, w), dtype=bool)
        xa, xb = int(max(cx - hw * scale, 0)), int(min(cx + hw * scale, w))
        ya, yb = int(max(cy - hh * scale, 0)), int(min(cy + hh * scale, h))
        m[ya:yb, xa:xb] = True
        return m

    face_mask = box_mask(1.1)
    surround_mask = ~box_mask(1.5)
    face = estimate_blur_sigma(rgb, face_mask)
    surround = estimate_blur_sigma(rgb, surround_mask)
    if face is None or surround is None:
        return 0.0
    extra_sq = surround[0] ** 2 - face[0] ** 2
    if extra_sq <= 0.0:
        return 0.0
    return float(min(SURROUND_WEIGHT * math.sqrt(extra_sq), MAX_BLUR_DELTA_PX))


def score_components_np(rgb: np.ndarray) -> tuple[float, float]:
    """``(laplacian_variance, edge_fraction)`` exactly like ``sharpness_score`` (RGB, 0..255)."""
    gray = (np.asarray(rgb, dtype=np.float32) / 255.0).mean(axis=2)
    lap = cv2.filter2D(gray, -1, _KERNEL_LAP, borderType=cv2.BORDER_CONSTANT)
    gx = cv2.filter2D(gray, -1, _KERNEL_SOBEL_X, borderType=cv2.BORDER_CONSTANT)
    gy = cv2.filter2D(gray, -1, _KERNEL_SOBEL_Y, borderType=cv2.BORDER_CONSTANT)
    return float(lap.var()), float((np.hypot(gx, gy) > _TENENGRAD_THRESHOLD).mean())


def clean_score_components(rgb: np.ndarray) -> tuple[float, float, float, float]:
    """``(lap, edge, lap_clean, edge_clean)`` of an RGB image (0..255).

    ``lap`` / ``edge`` are the Laplacian variance and edge fraction exactly as
    ``sharpness_score`` computes them; the ``*_clean`` values have the measured ISO
    noise taken out. Without a measurable noise level they equal the raw values.
    """
    # Imported here: iso_noise_estimator is only needed on the measurement path.
    from app.processors.utils.iso_noise_estimator import estimate_iso_noise

    lap, edge = score_components_np(rgb)
    noise = estimate_iso_noise(rgb)
    if noise is None or noise[0] <= 0.0:
        return lap, edge, lap, edge
    mean_luma = float(np.asarray(rgb, dtype=np.float32).mean() / 255.0)
    noise_lap = noise_laplacian_variance(noise[0], noise[1], noise[2], mean_luma)
    lap_clean = max(lap - noise_lap, 0.2 * lap)
    gray = (np.asarray(rgb, dtype=np.float32) / 255.0).mean(axis=2)
    field = _noise_gray_field(noise[0], noise[1], noise[2], mean_luma)
    edge_clean = clean_edge_fraction(gray, field)
    return lap, edge, lap_clean, min(edge_clean, edge)


def measure_face_context(
    face_rgb: np.ndarray, blur_sigma: float
) -> tuple[float, float, float]:
    """Measurements that only change slowly, for one 512 px target face crop.

    Returns ``(lap_ratio, edge_ratio, blur_ratio)``:

    * ``lap_ratio`` / ``edge_ratio``: the share (0..1) of the face's Laplacian variance
      and edge fraction that is real image detail rather than ISO noise. Multiplying a
      later frame's raw score components by them gives its noise-free sharpness.
    * ``blur_ratio``: how much the noise-free sharpness score drops (0.3..1) when the
      face is blurred by ``blur_sigma`` pixels, i.e. how much softer the target should
      be to follow the softer surroundings (1.0 = no change).
    """
    lap, edge, lap_clean, edge_clean = clean_score_components(face_rgb)
    lap_ratio = float(np.clip(lap_clean / lap, 0.0, 1.0)) if lap > 1e-12 else 1.0
    edge_ratio = float(np.clip(edge_clean / edge, 0.0, 1.0)) if edge > 1e-9 else 1.0

    blur_ratio = 1.0
    if blur_sigma > 0.25:
        base = 100.0 * combined_score(lap_clean, edge_clean)
        blurred = cv2.GaussianBlur(
            np.ascontiguousarray(face_rgb, dtype=np.float32), (0, 0), float(blur_sigma)
        )
        _, _, soft_lap, soft_edge = clean_score_components(np.clip(blurred, 0, 255))
        soft = 100.0 * combined_score(soft_lap, soft_edge)
        if base > 1e-6:
            blur_ratio = float(np.clip(soft / base, 0.3, 1.0))
    return lap_ratio, edge_ratio, blur_ratio
