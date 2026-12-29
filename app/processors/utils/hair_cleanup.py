"""
Remove Forehead Hair: erases donor hair left on the forehead and temples of the
swapped face (hair that comes along with some embeddings), so it blends better.

Works on the aligned 512 px crop, using FaceParser labels of the swapped and the
original face:
  * solid hair is taken from FaceParser's "hair" class,
  * thin strands and wisps, which FaceParser usually calls "skin", are found as
    pixels darker than the skin around them.
Unnatural dark shades left on the forehead and temples are lifted toward a
smooth lighting model of the donor skin, keeping the skin's own texture.

Erased pixels are filled with donor skin and real donor skin texture, but only where the original frame has
skin too. Everywhere else (the person's own fringe, a hat, the background) the
original pixels are used, so skin is never painted over them.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F

# FaceParser classes
_SKIN = 1
_BROWS = (2, 3)
_EYES = (4, 5)
_GLASSES = 6
_EARS = (7, 8, 9)
_HAIR = 17

FILL_SKIN = "Donor Skin"
FILL_ORIGINAL = "Original Face"


def _is_in(labels: torch.Tensor, classes) -> torch.Tensor:
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for c in classes:
        mask |= labels == c
    return mask


def _dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    """x: (1, 1, H, W). Two 1-D passes, so large radii stay cheap."""
    if r <= 0:
        return x
    x = F.max_pool2d(x, (1, 2 * r + 1), stride=1, padding=(0, r))
    return F.max_pool2d(x, (2 * r + 1, 1), stride=1, padding=(r, 0))


def _feather(mask: torch.Tensor, r: int) -> torch.Tensor:
    """Fades a mask outward over about 2 * r pixels; its inside stays at 1."""
    if r <= 0:
        return mask
    return torch.maximum(mask, _blur(_dilate(mask, r), max(1, r // 2)))


def _blur(x: torch.Tensor, r: int) -> torch.Tensor:
    """Cheap near-Gaussian blur: two box passes. x: (1, C, H, W)."""
    for _ in range(2):
        x = F.avg_pool2d(
            x, (1, 2 * r + 1), stride=1, padding=(0, r), count_include_pad=False
        )
        x = F.avg_pool2d(
            x, (2 * r + 1, 1), stride=1, padding=(r, 0), count_include_pad=False
        )
    return x


def _push_pull(img: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Fills the pixels where valid == 0 from the surrounding valid ones.

    img: (1, C, H, W), valid: (1, 1, H, W) in 0..1, H and W powers of two.
    """
    levels = [(img * valid, valid)]
    while levels[-1][1].shape[-1] > 1:
        p, w = levels[-1]
        levels.append((F.avg_pool2d(p, 2), F.avg_pool2d(w, 2)))

    p, w = levels[-1]
    out = p / w.clamp_min(1e-6)
    for p, w in reversed(levels[:-1]):
        up = F.interpolate(out, size=w.shape[-2:], mode="bilinear", align_corners=False)
        conf = (w * 4.0).clamp(0.0, 1.0)
        out = conf * (p / w.clamp_min(1e-6)) + (1.0 - conf) * up
    return out


def _lighting_model(
    img: torch.Tensor, valid: torch.Tensor, lum_w: torch.Tensor
) -> torch.Tensor:
    """Smooth (quadratic) skin color over the crop, ignoring darker outliers."""
    w = F.avg_pool2d(valid, 8)
    color = F.avg_pool2d(img * valid, 8) / w.clamp_min(1e-6)
    w = w[0, 0].flatten().cpu()
    color = color[0].flatten(1).t().cpu()  # (4096, 3)
    weights = lum_w.flatten().cpu()

    def basis(n: int, device) -> torch.Tensor:
        c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n * 2 - 1
        y, x = torch.meshgrid(c, c, indexing="ij")
        return torch.stack((torch.ones_like(x), x, y, x * x, x * y, y * y), -1)

    a = basis(64, "cpu").reshape(-1, 6)
    ridge = torch.diag(torch.tensor([0.0, 0.02, 0.02, 0.5, 0.2, 0.2]))
    robust = w.clone()
    for _ in range(6):
        aw = a * robust[:, None]
        coef = torch.linalg.solve(
            a.t() @ aw + ridge * robust.sum().clamp_min(1.0) * 0.05, aw.t() @ color
        )
        darker = (color - a @ coef) @ weights < -6.0
        robust = torch.where(darker, w * 0.02, w)

    used = color[w > 0.5] if int((w > 0.5).sum()) > 20 else color[w > 0]
    low = torch.quantile(used, 0.05, dim=0).to(img.device).view(1, 3, 1, 1)
    high = torch.quantile(used, 0.97, dim=0).to(img.device).view(1, 3, 1, 1)
    model = basis(512, img.device) @ coef.to(img.device)
    model = model.permute(2, 0, 1).unsqueeze(0)
    return torch.minimum(torch.maximum(model, low), high)


def _skin_texture(
    img: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """High-frequency detail for every pixel, borrowed from clean donor skin.

    Returns (detail, found): found is 0 where no clean skin was within reach.
    """
    inner = -_dilate(-valid, 3)
    detail = img - F.avg_pool2d(
        img, 7, stride=1, padding=3, count_include_pad=False
    )
    detail = detail.clamp(-14.0, 14.0) * inner
    result = detail.clone()
    found = inner.clone()
    for dy, dx in (
        (37, 0), (0, 41), (0, -41), (71, 23), (71, -23),
        (113, 0), (0, 97), (0, -97), (157, 31), (157, -31), (211, 0),
    ):
        # A value at (y, x) is taken from (y + dy, x + dx).
        moved = torch.roll(detail, (-dy, -dx), (2, 3))
        available = torch.roll(inner, (-dy, -dx), (2, 3))
        take = (1.0 - found) * available
        result = result + moved * take
        found = found + take
    return result, found


@lru_cache(maxsize=4)
def _fill_noise(device: torch.device) -> torch.Tensor:
    """Fixed grain (no flicker), generated once per device. Read-only."""
    generator = torch.Generator().manual_seed(1234)
    return torch.randn((1, 1, 512, 512), generator=generator).to(device)


def _forehead_zone(labels: torch.Tensor, reach: int) -> torch.Tensor | None:
    """Soft (1, 1, 512, 512) zone above the eyebrows, lower at the temples."""
    brows = _is_in(labels, _BROWS)
    eyes = _is_in(labels, _EYES)
    ys, xs = torch.nonzero(brows, as_tuple=True)
    if len(ys) >= 50:
        ys, xs = ys.float(), xs.float()
        # Stacked so that the GPU is read once instead of four times.
        brow_mid, brow_low, left, right = torch.stack(
            (
                ys.median(),
                torch.quantile(ys, 0.95),
                torch.quantile(xs, 0.02),
                torch.quantile(xs, 0.98),
            )
        ).tolist()
    else:
        ys, xs = torch.nonzero(eyes, as_tuple=True)
        if len(ys) < 50:
            return None  # no reliable reference (profile, occluded face)
        mid, x_min, x_max = torch.stack(
            (ys.float().median(), xs.min().float(), xs.max().float())
        ).tolist()
        brow_mid = mid - 35.0
        brow_low = brow_mid + 10.0
        left = x_min - 10.0
        right = x_max + 10.0

    h, w = labels.shape
    x = torch.arange(w, device=labels.device, dtype=torch.float32)
    y = torch.arange(h, device=labels.device, dtype=torch.float32)
    # 0 between the outer ends of the brows, 1 from 30 px beyond them.
    side = (torch.maximum(left - x, x - right) / 30.0).clamp(0.0, 1.0)
    limit = brow_mid + side * (brow_low + reach - brow_mid)
    zone = ((limit[None, :] - y[:, None]) / 8.0).clamp(0.0, 1.0)
    return zone[None, None]


@torch.no_grad()
def remove_forehead_hair(
    swap: torch.Tensor,
    original: torch.Tensor,
    labels_swap: torch.Tensor,
    labels_orig: torch.Tensor,
    fill_mode: str = FILL_SKIN,
    sensitivity: float = 0.5,
    expand: int = 4,
    reach: int = 10,
    strength: float = 0.56,
    blend: int = 20,
    shade: float = 0.5,
) -> torch.Tensor:
    """swap / original: (3, 512, 512) in 0..255; labels: (512, 512)."""
    zone = _forehead_zone(labels_swap, reach)
    if zone is None:
        return swap

    img = swap.float().unsqueeze(0)
    orig = original.float().unsqueeze(0)
    lum_w = img.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray = (img * lum_w).sum(1, keepdim=True)

    def m(mask: torch.Tensor) -> torch.Tensor:
        return mask[None, None].float()

    protect = torch.maximum(
        _dilate(m(_is_in(labels_swap, _BROWS)), 3),
        _dilate(m(_is_in(labels_swap, _EYES)), 6),
    )
    protect = torch.maximum(
        protect, _dilate(m(_is_in(labels_swap, (_GLASSES,) + _EARS)), 3)
    )

    hair = m(labels_swap == _HAIR)
    skin = m(labels_swap == _SKIN)
    near_hair = _dilate(hair, 6)

    # Color reference: clean donor skin of the upper face.
    upper = torch.zeros_like(skin)
    eye_pixels = torch.nonzero(_is_in(labels_swap, _EYES))
    bottom = int(eye_pixels[:, 0].float().median()) + 60 if len(eye_pixels) else 300
    upper[:, :, :bottom] = 1.0
    clean = skin * (1.0 - near_hair) * (1.0 - protect) * upper
    if float(clean.sum()) < 500:
        return swap

    # --- Thin strands and wisps (labelled as skin or background) ---
    threshold = 40.0 - 32.0 * min(max(sensitivity, 0.0), 1.0)
    closed = -F.max_pool2d(-_dilate(gray, 7), 15, stride=1, padding=7)
    strands = (closed - gray) > threshold  # dark thin structures
    reference = _push_pull(gray, clean)
    clumps = (reference - gray) > threshold * 2.0  # dense patches of hair
    candidates = (labels_swap == _SKIN) | (labels_swap == 0)
    detail = (strands | clumps) & candidates[None, None]

    mask = torch.maximum(hair, detail.float())
    mask = mask * (1.0 - protect) * (zone > 0).float()

    # Skin used as reference; independent of Expand so large values still work.
    valid = clean * (1.0 - _dilate(mask, 8))
    # Both totals in one GPU read; the common case needs no further one.
    valid_total, mask_total = torch.stack((valid.sum(), mask.sum())).tolist()
    if valid_total < 500:
        valid = clean * (1.0 - mask)
        if float(valid.sum()) < 500:
            return swap

    blend = max(0, int(blend))
    shade = min(max(shade, 0.0), 1.0)
    strength = min(max(strength, 0.0), 1.0)
    # Soften every limit of the edited area, so no edge of it can show.
    soft_zone = _feather(zone, blend // 2)  # fades outward only
    keep = 1.0 - torch.maximum(protect, _blur(protect, 2))
    original_skin = m(labels_orig == _SKIN)
    original_skin = _blur(original_skin, 3) * original_skin

    model = _lighting_model(img, valid, lum_w)
    out = img

    # --- Shades and shadows: shift the tone, keep the texture ---
    if shade > 0.0:
        # Only real hair is left out here, so soft shadows are measured fully.
        solid = torch.maximum(hair, (strands & candidates[None, None]).float())
        weight = skin * (1.0 - _dilate(solid, 3))
        low = _blur(img * weight, 6) / _blur(weight, 6).clamp_min(1e-4)
        deficit = model - low
        darkness = (((deficit * lum_w).sum(1, keepdim=True) - 3.0) / 10.0).clamp(0, 1)
        area = _feather(skin, max(2, blend // 4)) * soft_zone * keep
        correction = _blur(deficit * darkness, 4)
        out = out + correction * area * original_skin * min(1.0, shade * 1.6)

    # --- Hair: replace with skin tone plus real donor texture ---
    if mask_total >= 4:
        alpha = _feather(_dilate(mask, max(0, int(expand))), blend)
        # Strength applies on the face. Where the original frame has no skin, the
        # original pixels are shown fully, so no see-through donor hair is left.
        opacity = original_skin * strength + (1.0 - original_skin)
        if strength <= 0.0:
            opacity = opacity * 0.0
        alpha = (alpha * soft_zone * keep * opacity).clamp(0.0, 1.0)
        if fill_mode == FILL_ORIGINAL:
            fill = orig
        else:
            local = _push_pull(img, valid)
            base = local + (model - local) * (0.35 + 0.65 * shade)
            texture, found = _skin_texture(img, valid)
            noise = _fill_noise(img.device)
            skin_fill = base + texture + noise * 2.0 * (1.0 - found)
            fill = original_skin * skin_fill + (1.0 - original_skin) * orig
        out = out * (1.0 - alpha) + fill * alpha

    return out.squeeze(0).clamp(0.0, 255.0).to(swap.dtype)
