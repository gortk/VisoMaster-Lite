"""Temporal smoothing of the Auto Color reference, independent of worker timing.

Each frame stores the *unsmoothed* statistics of its own target face. The
reference for frame N is rebuilt from the stored frames before N, so frames
that finish early can never influence earlier ones.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict

import torch

_MAX_KEYS = 32
_MAX_FRAMES = 256
_LOCK = threading.Lock()
_HISTORY: OrderedDict[tuple, OrderedDict[int, torch.Tensor]] = OrderedDict()


def _window(alpha: float) -> int:
    """Frames after which an older value weighs less than 1 %."""
    if alpha >= 1.0:
        return 0
    return min(120, math.ceil(math.log(0.01) / math.log(1.0 - alpha)))


def smoothed_stats(
    key: tuple,
    frame_number: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    alpha: float,
    reset_jump: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """mean / std: (3, 1, 1). Returns the smoothed pair on the same device."""
    current = torch.cat((mean, std)).detach().flatten().cpu()  # one GPU read
    with _LOCK:
        frames = _HISTORY.get(key)
        if frames is None:
            frames = _HISTORY[key] = OrderedDict()
            while len(_HISTORY) > _MAX_KEYS:
                _HISTORY.popitem(last=False)
        _HISTORY.move_to_end(key)
        frames[frame_number] = current
        frames.move_to_end(frame_number)
        while len(frames) > _MAX_FRAMES:
            frames.popitem(last=False)
        first = frame_number - _window(alpha)
        earlier = [frames[n] for n in range(first, frame_number) if n in frames]

    smoothed = None
    for stats in (*earlier, current):
        # A large jump in the mean is a scene cut: start again from that frame.
        if smoothed is None or (smoothed[:3] - stats[:3]).abs().max() > reset_jump:
            smoothed = stats
        else:
            smoothed = alpha * stats + (1.0 - alpha) * smoothed

    smoothed = smoothed.to(mean.device)
    return smoothed[:3].view_as(mean), smoothed[3:].view_as(std)
