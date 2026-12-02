from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .sop import SOPResult, proposal_edge, select_object_proposal


def sobel_support(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """Replicated-edge Sobel on native RGB uint8, normalized by positive P99."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or 0 in rgb.shape or rgb.dtype != np.uint8:
        raise ValueError("Expected nonempty native RGB uint8")
    values = rgb.astype(np.float32) / np.float32(255)
    r, g, b = (values[..., i] for i in range(3))
    gray = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    windows = sliding_window_view(np.pad(gray, 1, mode="edge"), (3, 3))
    # Differences between opposite pixels cancel exactly for a constant image.
    dx = windows[..., :, 2] - windows[..., :, 0]
    dy = windows[..., 2, :] - windows[..., 0, :]
    gx = dx[..., 0] + np.float32(2) * dx[..., 1] + dx[..., 2]
    gy = dy[..., 0] + np.float32(2) * dy[..., 1] + dy[..., 2]
    magnitude = np.sqrt(gx * gx + gy * gy)
    if not np.isfinite(magnitude).all():
        raise ValueError("Nonfinite Sobel magnitude")
    positive = magnitude[magnitude > 0]
    if not positive.size:
        return np.zeros_like(magnitude), "constant"
    scale = np.float32(np.percentile(positive, 99, method="linear"))
    return np.clip(magnitude / scale, 0, 1), "valid"


def select_sobel_proposal(
    cam: np.ndarray, masks: np.ndarray, support: np.ndarray, *, weight: float, expected_count: int = 50,
) -> SOPResult:
    if weight == 0:
        return select_object_proposal(cam, masks, expected_count=expected_count)
    if not 0 < weight <= 1:
        raise ValueError("Sobel weight must be in [0,1]")
    if (cam.ndim != 2 or cam.dtype != np.float32 or support.shape != cam.shape or support.dtype != np.float32
            or masks.shape != (expected_count, *cam.shape)):
        raise ValueError("Native CAM, Sobel and proposal shapes or dtypes differ")
    if not np.isfinite(cam).all() or not np.isfinite(support).all() or np.any((support < 0) | (support > 1)):
        raise ValueError("Invalid CAM or normalized Sobel values")
    heatmap = cam.astype(np.float64) * ((1 - weight) + weight * support.astype(np.float64))
    edges = proposal_edge(masks.astype(bool, copy=False), kernel_size=3, iterations=1)
    scores = np.sum(edges * heatmap[None, ...], axis=(1, 2), dtype=np.float64)
    index = int(np.argmax(scores))
    return SOPResult(masks[index].astype(bool, copy=False), index, float(scores[index]), scores)
