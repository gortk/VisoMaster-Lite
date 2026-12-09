"""Estimate the camera ISO noise of an image region ("Automatic ISO Noise").

The estimate is expressed in the parameters of the ISO noise simulation
(``FrameWorker.apply_iso_noise``), so the simulated noise on the swapped face
matches the noise already present in the target image:

    amount        -> "ISO Noise Simulation"      (0..20)
    chroma_percent-> "ISO Noise: Color Noise"    (0..100)
    grain_size    -> "ISO Noise: Grain Size"     (0..3)

Method (all on the CPU, a few milliseconds for a 512x512 region):

1. Pick *flat* pixels (low gradient of a lightly smoothed luminance, unclipped), so
   image structure does not get mistaken for noise.
2. On those pixels, measure the robust (median based) variance of second differences
   x[i-k] - 2 x[i] + x[i+k] at lag 1 and lag 4 for luminance, Cb and Cr. They cancel
   smooth gradients and keep the noise: Var = s^2 (6 - 8 rho_k + 2 rho_2k) for noise
   with variance s^2 and spatial correlation rho_k.
3. The lag-1 / lag-4 ratio gives the spatial correlation, i.e. the grain size (the
   simulation's grain is gaussian-blurred white noise, rho_k = exp(-k^2 / (4 g^2))).
   With the grain known, lag 4 gives the true noise level and the chroma / luma
   ratio gives the colour noise share.
4. The noise level is converted to the slider scale, taking into account that the
   simulation is signal dependent (stronger in shadows).
"""

from __future__ import annotations

import cv2
import numpy as np

# Limits of the matching sliders.
AMOUNT_MAX = 20.0
GRAIN_MAX = 3.0

# Flat pixel selection.
_MAX_FLAT_GRADIENT = 8.0  # max gradient of the smoothed luminance (levels / 2 px)
_FLAT_PERCENTILE = 40.0  # keep the flattest share of the candidate pixels
_MIN_CANDIDATES = 2500
_MIN_FLAT_PIXELS = 1200
_MIN_SAMPLES_PER_AXIS = 600
_MIN_REGION_SIDE = 48

# Same constants as FrameWorker.apply_iso_noise.
_SIGNAL_SLOPE_BASE = 1.45
_SIGNAL_SLOPE = 0.75
_SIGNAL_NORM = 1.075
_LUMA_SIGMA_PER_AMOUNT = 0.577
_CHROMA_VAR_COEF = 0.478
_BLUR_OFF_BELOW = 0.3  # grain sizes below this are not blurred at all
_CHROMA_GRAIN_SCALE = 1.8
_CHROMA_GRAIN_OFFSET = 0.4

_GRID = np.linspace(0.0, GRAIN_MAX, 241)


def _rho(lag: float, grain: np.ndarray | float) -> np.ndarray:
    """Spatial autocorrelation of gaussian blurred white noise at ``lag`` pixels."""
    g = np.asarray(grain, dtype=np.float64)
    safe = np.maximum(g, 1e-6)
    return np.where(g < _BLUR_OFF_BELOW, 0.0, np.exp(-(lag * lag) / (4.0 * safe * safe)))


# Sensor quantisation (rounding to 8 bit) adds white noise of variance 1/12 per
# channel; this is its variance in the luminance / Cb / Cr planes.
_QUANT_VAR_Y = (0.299**2 + 0.587**2 + 0.114**2) / 12.0
_QUANT_VAR_CB = (0.299**2 + 0.587**2 + 0.886**2) / (1.772**2) / 12.0
_QUANT_VAR_CR = (0.701**2 + 0.587**2 + 0.114**2) / (1.402**2) / 12.0

# Lag used as the "decorrelated" reference. Lag 4 is enough for normal grain; coarse
# grain (>1 px) is still correlated at lag 4, so lag 6 is used instead.
_NEAR_LAG = 1
_FAR_LAG = 4
_FAR_LAG_COARSE = 6
_COARSE_GRAIN = 1.0


def _second_diff_factor(lag: int, grain: np.ndarray | float) -> np.ndarray:
    """Variance of a second difference at ``lag`` for unit-variance grain noise."""
    return 6.0 - 8.0 * _rho(float(lag), grain) + 2.0 * _rho(2.0 * lag, grain)


def _ratio_grid(far_lag: int) -> np.ndarray:
    """Expected near / far second-difference variance ratio per grain size."""
    return _second_diff_factor(_NEAR_LAG, _GRID) / _second_diff_factor(far_lag, _GRID)


_RATIO_GRIDS = {
    _FAR_LAG: _ratio_grid(_FAR_LAG),
    _FAR_LAG_COARSE: _ratio_grid(_FAR_LAG_COARSE),
}


def _grain_from_ratio(ratio: float, far_lag: int) -> float:
    """Invert the near / far variance ratio into a grain size."""
    grid = _RATIO_GRIDS[far_lag]
    white_ratio = float(grid[0])  # 1.0 (no blur)
    blurred_start = float(grid[int(np.searchsorted(_GRID, _BLUR_OFF_BELOW, side="left"))])
    if ratio >= 0.5 * (white_ratio + blurred_start):
        return 0.0
    # The ratio decreases with the grain size: np.interp needs increasing x.
    return float(np.interp(ratio, grid[::-1], _GRID[::-1]))


def _diff_variance(
    plane: np.ndarray, flat: np.ndarray, lag: int, quant_var: float = 0.0
) -> float | None:
    """Robust variance of the second differences at ``lag`` on flat pixels.

    ``quant_var`` is the variance of the 8-bit rounding noise of one pixel; it is
    removed (a second difference of white noise has variance 6x), keeping a floor so
    a clean image cannot go negative.
    """
    variances = []
    for axis in (1, 0):
        if axis == 1:
            d = plane[:, 2 * lag :] - 2.0 * plane[:, lag:-lag] + plane[:, : -2 * lag]
            m = flat[:, 2 * lag :] & flat[:, lag:-lag] & flat[:, : -2 * lag]
        else:
            d = plane[2 * lag :, :] - 2.0 * plane[lag:-lag, :] + plane[: -2 * lag, :]
            m = flat[2 * lag :, :] & flat[lag:-lag, :] & flat[: -2 * lag, :]
        values = d[m]
        if values.size < _MIN_SAMPLES_PER_AXIS:
            continue
        sigma_d = 1.4826 * float(np.median(np.abs(values)))
        variances.append(sigma_d * sigma_d)
    if not variances:
        return None
    variance = float(np.mean(variances))
    return max(variance - 6.0 * quant_var, 0.1 * variance)


def estimate_iso_noise(rgb: np.ndarray) -> tuple[float, float, float] | None:
    """Estimate ``(amount, chroma_percent, grain_size)`` for an RGB region (0..255).

    Returns None when the region has too little flat, unclipped area to measure the
    noise reliably.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    h, w = rgb.shape[:2]
    if h < _MIN_REGION_SIDE or w < _MIN_REGION_SIDE:
        return None

    x = np.ascontiguousarray(rgb, dtype=np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) / 1.772
    cr = (r - y) / 1.402

    # Structure map from a lightly smoothed luminance (the noise averages out).
    smooth = cv2.boxFilter(y, -1, (5, 5), borderType=cv2.BORDER_REFLECT)
    gx = np.zeros_like(smooth)
    gy = np.zeros_like(smooth)
    gx[:, 1:-1] = smooth[:, 2:] - smooth[:, :-2]
    gy[1:-1, :] = smooth[2:, :] - smooth[:-2, :]
    gradient = np.hypot(gx, gy)

    # Unclipped pixels only (clipping removes noise), with a safety margin.
    channel_min = np.minimum(np.minimum(r, g), b)
    channel_max = np.maximum(np.maximum(r, g), b)
    valid = ((channel_min >= 4.0) & (channel_max <= 251.0)).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)).astype(bool)
    valid[:3, :] = False
    valid[-3:, :] = False
    valid[:, :3] = False
    valid[:, -3:] = False

    candidates = valid & (gradient <= _MAX_FLAT_GRADIENT)
    if int(candidates.sum()) < _MIN_CANDIDATES:
        return None
    threshold = float(np.percentile(gradient[candidates], _FLAT_PERCENTILE))
    flat = candidates & (gradient <= threshold)
    if int(flat.sum()) < _MIN_FLAT_PIXELS:
        return None

    far_lag = _FAR_LAG
    v1_y = _diff_variance(y, flat, _NEAR_LAG, _QUANT_VAR_Y)
    v_far_y = _diff_variance(y, flat, far_lag, _QUANT_VAR_Y)
    if v1_y is None or v_far_y is None:
        return None
    if v_far_y <= 1e-6:
        # Perfectly clean region: no noise to reproduce.
        return 0.0, 0.0, 0.0

    # Grain size from the spatial correlation of the luminance noise.
    grain = _grain_from_ratio(float(np.clip(v1_y / v_far_y, 0.02, 1.0)), far_lag)
    if grain > _COARSE_GRAIN:
        far_lag = _FAR_LAG_COARSE
        v_far_coarse = _diff_variance(y, flat, far_lag, _QUANT_VAR_Y)
        if v_far_coarse is not None and v_far_coarse > 1e-6:
            v_far_y = v_far_coarse
            grain = _grain_from_ratio(float(np.clip(v1_y / v_far_y, 0.02, 1.0)), far_lag)
    grain = min(grain, GRAIN_MAX)

    v_far_cb = _diff_variance(cb, flat, far_lag, _QUANT_VAR_CB)
    v_far_cr = _diff_variance(cr, flat, far_lag, _QUANT_VAR_CR)
    if v_far_cb is None or v_far_cr is None:
        return None

    # Luminance noise level, corrected for the correlation left at the far lag.
    sigma_y = float(np.sqrt(v_far_y / float(_second_diff_factor(far_lag, grain))))

    # Chroma noise is blurrier than luminance noise in the simulation.
    chroma_grain = grain * _CHROMA_GRAIN_SCALE + _CHROMA_GRAIN_OFFSET
    chroma_factor = float(_second_diff_factor(far_lag, chroma_grain))
    sigma_cb = float(np.sqrt(v_far_cb / chroma_factor))
    sigma_cr = float(np.sqrt(v_far_cr / chroma_factor))
    # In the simulation sigma_Cb = sigma_Cr = 0.5 * f * sigma_Y.
    chroma_fraction = float(np.clip((sigma_cb + sigma_cr) / sigma_y, 0.0, 1.0))

    # Per-channel noise level of the simulation, then back to the slider scale.
    sigma = sigma_y * float(np.sqrt(1.0 + _CHROMA_VAR_COEF * chroma_fraction**2))
    mean_luma = float(np.clip(y[flat].mean() / 255.0, 0.0, 1.0))
    level = (_SIGNAL_SLOPE_BASE - _SIGNAL_SLOPE * mean_luma) / _SIGNAL_NORM
    amount = sigma / (_LUMA_SIGMA_PER_AMOUNT * level)

    return (
        float(np.clip(amount, 0.0, AMOUNT_MAX)),
        float(np.clip(chroma_fraction * 100.0, 0.0, 100.0)),
        float(np.clip(grain, 0.0, GRAIN_MAX)),
    )
