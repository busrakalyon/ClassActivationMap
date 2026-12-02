from __future__ import annotations

import math

import torch
from torch import Tensor

from ..contrastive_edgecam import ContrastiveEdgeCAM
from ..finer_cam import require_finite


def normalize_max(values: Tensor, axes: tuple[int, ...], epsilon: float) -> Tensor:
    maximum = values.amax(dim=axes, keepdim=True)
    valid = maximum > epsilon
    divisor = torch.where(valid, maximum, torch.ones_like(maximum))
    return torch.where(valid, values / divisor, torch.zeros_like(values))


def attention_weights(
    positive: Tensor, *, beta_channel: float, beta_spatial: float, epsilon: float
) -> tuple[Tensor, Tensor]:
    channels = normalize_max(positive.mean(dim=(-2, -1), keepdim=True), (1,), epsilon)
    support = channels * positive if beta_channel else positive
    spatial = normalize_max(support.mean(dim=1), (-2, -1), epsilon)
    return 1 + beta_channel * channels, 1 + beta_spatial * spatial


class GradientAttentionContrastiveCAM(ContrastiveEdgeCAM):
    """One label-free contrastive gradient with attention applied to signed contributions."""

    def __init__(self, model, target_layer, *, beta_channel: float, beta_spatial: float, observer=None, **kwargs):
        if any(not math.isfinite(beta) or beta < 0 for beta in (beta_channel, beta_spatial)):
            raise ValueError("GDA coefficients must be finite and nonnegative")
        self.beta_channel, self.beta_spatial = beta_channel, beta_spatial
        self.observer = observer
        super().__init__(model, target_layer, **kwargs)

    def project(self, activation: Tensor, gradient: Tensor) -> Tensor:
        if activation.dtype != torch.float32 or gradient.dtype != torch.float32:
            raise ValueError("GDA requires FP32 activations and gradients")
        if not (self.beta_channel or self.beta_spatial):
            return super().project(activation, gradient)
        require_finite(activation, "target activations")
        require_finite(gradient, "activation gradients")
        if activation.shape != gradient.shape or activation.ndim != 4:
            raise ValueError("Expected equal [B,C,H,W] activations and gradients")
        # Match paper_edgecam_tensor's operation order up to the signed channel sum.
        squared = gradient.square()
        denominator = 2.0 * squared + activation.sum(dim=(-2, -1), keepdim=True) * gradient.pow(3)
        valid = denominator.abs() > self.epsilon
        alpha = torch.where(valid, squared / torch.where(valid, denominator, 1), 0)
        contributions = (alpha * gradient.clamp_min(0)) * activation
        channels, spatial = attention_weights(
            gradient.clamp_min(0), beta_channel=self.beta_channel, beta_spatial=self.beta_spatial, epsilon=self.epsilon,
        )
        weighted = spatial * (channels * contributions).sum(dim=1)
        require_finite(weighted, "GDA contribution sum")
        if self.observer is not None:
            self.observer(channels, spatial)
        maps = weighted.relu()
        if not self.normalize:
            return maps
        minimum = maps.amin(dim=(-2, -1), keepdim=True)
        span = maps.amax(dim=(-2, -1), keepdim=True) - minimum
        valid_span = span > self.epsilon
        return torch.where(valid_span, (maps - minimum) / torch.where(valid_span, span, 1), 0)
