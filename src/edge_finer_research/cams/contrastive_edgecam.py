from __future__ import annotations

from torch import Tensor

from .edgecam import paper_edgecam_tensor
from .finer_cam import BinaryContrastiveCAM


class ContrastiveEdgeCAM(BinaryContrastiveCAM):
    """Research adaptation: EdgeCAM spatial weights on a binary contrastive gradient."""

    def project(self, activation: Tensor, gradient: Tensor) -> Tensor:
        if not activation.isfinite().all().item() or not gradient.isfinite().all().item():
            raise FloatingPointError("Contrastive EdgeCAM received nonfinite activations or gradients")
        maps = paper_edgecam_tensor(
            activation, gradient, epsilon=self.epsilon, apply_relu=True, normalize=self.normalize
        )
        if not maps.isfinite().all().item():
            raise FloatingPointError("Contrastive EdgeCAM produced a nonfinite CAM")
        return maps
