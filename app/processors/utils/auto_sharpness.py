"""Helpers for "Automatic Sharpness" of Auto Blend Softening.

Auto Blend Softening softens the restored face until its sharpness score matches the
sharpness score of the original target face (plus the "Adjust Sharpness" offset). Two
things make that raw target a poor choice, and this module measures both:

* **Noise.** Camera noise inflates the sharpness score (Laplacian variance and edge
  density), so the swap would be matched to grain it then gets again from the ISO
  noise simulation. ``noise_sharpness_components`` + ``compensate_sharpness`` remove
  the share of the score that the measured noise is responsible for.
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


def noise_sharpness_components(
    amount: float,
    chroma_percent: float,
    grain_size: float,
    mean_luma: float,
    size: int = 192,
) -> tuple[float, float]:
    """Sharpness-score contribution of ISO noise alone.

    Returns ``(laplacian_variance, edge_fraction)`` of the grayscale noise, in the
    same units as ``sharpness_score`` (image scaled to 0..1, grayscale = channel mean).
    """
    if amount <= 0.0:
        return 0.0, 0.0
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
    gray = (noise * sigma).mean(axis=0) / 255.0

    lap = cv2.filter2D(gray, -1, _KERNEL_LAP, borderType=cv2.BORDER_REFLECT)
    gx = cv2.filter2D(gray, -1, _KERNEL_SOBEL_X, borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(gray, -1, _KERNEL_SOBEL_Y, borderType=cv2.BORDER_REFLECT)
    inner = (slice(2, -2), slice(2, -2))
    lap_var = float(lap[inner].var())
    edge_fraction = float((np.hypot(gx, gy)[inner] > _TENENGRAD_THRESHOLD).mean())
    return lap_var, edge_fraction


def compensate_sharpness(
    lap_var: float, edge_fraction: float, noise_lap_var: float, noise_edge_fraction: float
) -> tuple[float, float]:
    """Remove the noise share from a sharpness score's two components.

    The Laplacian variance of independent signals adds up, so the noise variance is
    subtracted. The edge fraction is the share of pixels over a gradient threshold;
    with independent signal and noise, ``1 - (1 - P) = (1 - p_signal)(1 - p_noise)``.
    """
    lap_clean = max(lap_var - noise_lap_var, 0.2 * lap_var)
    if noise_edge_fraction >= 0.98:
        edge_clean = 0.0
    else:
        edge_clean = 1.0 - (1.0 - edge_fraction) / (1.0 - noise_edge_fraction)
    return lap_clean, float(np.clip(edge_clean, 0.0, edge_fraction))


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


def _noise_free_score(rgb: np.ndarray) -> float | None:
    """Sharpness score (x100) of an image with the measured ISO noise taken out."""
    # Imported here: iso_noise_estimator is only needed on the measurement path.
    from app.processors.utils.iso_noise_estimator import estimate_iso_noise

    lap, edge = score_components_np(rgb)
    noise = estimate_iso_noise(rgb)
    if noise is None:
        return None
    mean_luma = float(np.asarray(rgb, dtype=np.float32).mean() / 255.0)
    noise_lap, noise_edge = noise_sharpness_components(
        noise[0], noise[1], noise[2], mean_luma
    )
    lap_clean, edge_clean = compensate_sharpness(lap, edge, noise_lap, noise_edge)
    return 100.0 * combined_score(lap_clean, edge_clean)


def measure_face_context(
    face_rgb: np.ndarray, blur_sigma: float
) -> tuple[float, float, float]:
    """Measurements that only change slowly, for one 512 px target face crop.

    Returns ``(noise_lap_var, noise_edge_fraction, blur_ratio)``:

    * the sharpness-score share of the face's ISO noise (see
      ``noise_sharpness_components``), 0 when the noise cannot be measured;
    * ``blur_ratio``: how much the noise-free sharpness score drops (0.3..1) when the
      face is blurred by ``blur_sigma`` pixels, i.e. how much softer the target
      should be to follow the softer surroundings (1.0 = no change).
    """
    from app.processors.utils.iso_noise_estimator import estimate_iso_noise

    noise = estimate_iso_noise(face_rgb)
    if noise is None:
        noise_lap, noise_edge = 0.0, 0.0
    else:
        mean_luma = float(np.asarray(face_rgb, dtype=np.float32).mean() / 255.0)
        noise_lap, noise_edge = noise_sharpness_components(
            noise[0], noise[1], noise[2], mean_luma
        )

    ratio = 1.0
    if blur_sigma > 0.25:
        base = _noise_free_score(face_rgb)
        blurred = cv2.GaussianBlur(
            np.ascontiguousarray(face_rgb, dtype=np.float32), (0, 0), float(blur_sigma)
        )
        soft = _noise_free_score(np.clip(blurred, 0, 255))
        if base is not None and soft is not None and base > 1e-6:
            ratio = float(np.clip(soft / base, 0.3, 1.0))
    return noise_lap, noise_edge, ratio
