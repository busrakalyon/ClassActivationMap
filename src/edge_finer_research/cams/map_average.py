from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# FP32 bilinear interpolation can overshoot a plateau by a few ULPs.
RANGE_ATOL = 8 * np.finfo(np.float32).eps


def validate_normalized_map(values: NDArray, shape: tuple[int, int], *, source: str) -> None:
    if values.dtype != np.float32 or values.shape != shape or values.ndim != 2 or values.size == 0:
        raise ValueError(f"Expected native float32 CAM {shape}, found {values.dtype} {values.shape}: {source}")
    if not np.isfinite(values).all():
        raise ValueError(f"CAM contains NaN or Inf: {source}")
    if values.min() < -RANGE_ATOL or values.max() > 1.0 + RANGE_ATOL:
        raise ValueError(f"CAM outside the normalized [0, 1] range: {source}")


def equal_weight_average(edgecam: NDArray, finer_cam: NDArray) -> NDArray[np.float32]:
    validate_normalized_map(edgecam, edgecam.shape, source="EdgeCAM")
    validate_normalized_map(finer_cam, edgecam.shape, source="Finer-CAM")
    return np.float32(0.5) * edgecam + np.float32(0.5) * finer_cam
