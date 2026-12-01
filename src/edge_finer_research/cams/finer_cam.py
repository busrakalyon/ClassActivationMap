from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import CAMBatch


def require_finite(values: Tensor, name: str) -> None:
    if not torch.isfinite(values).all().item():
        raise FloatingPointError(f"CAM received nonfinite {name}")


def comparison_logits(logits: Tensor, *, target: int, reference: int, gamma: float) -> Tensor:
    if logits.ndim != 2 or logits.shape[1] != 2 or {target, reference} != {0, 1}:
        raise ValueError("Contrastive CAM requires two logits and one distinct reference class")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    require_finite(logits, "classifier logits")
    scores = logits[:, target] - gamma * logits[:, reference]
    require_finite(scores, "comparison logits")
    return scores


def grad_cam_map(
    activation: Tensor, gradient: Tensor, *, normalize: bool = True, epsilon: float = 1e-8
) -> Tensor:
    """Eq. 1–2 with the contrastive gradient from Eq. 5 as input."""
    if activation.shape != gradient.shape or activation.ndim != 4:
        raise ValueError("Expected equal [B,C,H,W] activation and gradient tensors")
    require_finite(activation, "target activations")
    require_finite(gradient, "activation gradients")
    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    maps = (weights * activation).sum(dim=1)
    require_finite(maps, "weighted channel sum")
    maps = maps.relu()
    if normalize:
        minimum = maps.amin(dim=(-2, -1), keepdim=True)
        span = maps.amax(dim=(-2, -1), keepdim=True) - minimum
        safe_span = torch.where(span > epsilon, span, torch.ones_like(span))
        maps = torch.where(span > epsilon, (maps - minimum) / safe_span, torch.zeros_like(maps))
    return maps


class BinaryContrastiveCAM:
    """Collect label-free binary logit gradients for a single-reference CAM."""

    def __init__(
        self, model: nn.Module, target_layer: nn.Module, *, gamma: float = 0.6,
        target_class: int = 1, reference_class: int = 0, normalize: bool = True,
        epsilon: float = 1e-8, output_size: tuple[int, int] | None = None,
    ) -> None:
        if {target_class, reference_class} != {0, 1}:
            raise ValueError("A binary target and a single distinct reference are required")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Normalization epsilon must be finite and positive")
        self.model = model
        self.gamma = gamma
        self.target_class = target_class
        self.reference_class = reference_class
        self.normalize = normalize
        self.epsilon = epsilon
        self.output_size = output_size
        self._activation: Tensor | None = None
        self._capturing = False
        self._hook = target_layer.register_forward_hook(self._capture_activation)

    def _capture_activation(self, _layer: nn.Module, _inputs: tuple, output: Tensor) -> None:
        if not self._capturing:
            return
        if self._activation is not None:
            raise RuntimeError("CAM target layer ran more than once")
        if not isinstance(output, Tensor):
            raise TypeError("CAM target layer must return a tensor")
        self._activation = output

    def project(self, activation: Tensor, gradient: Tensor) -> Tensor:
        raise NotImplementedError

    def extract(self, images: Tensor, target_classes: Tensor | int) -> CAMBatch:
        targets = torch.as_tensor(target_classes, device=images.device, dtype=torch.long)
        if targets.ndim == 0:
            targets = targets.expand(images.shape[0])
        if targets.shape != (images.shape[0],) or not targets.eq(self.target_class).all().item():
            raise ValueError("Target classes must match the configured binary target")
        if images.dtype != torch.float32:
            raise ValueError("CAM extraction requires FP32 input")
        self.model.eval()
        self._capturing = True
        try:
            with torch.amp.autocast(images.device.type, enabled=False), torch.enable_grad():
                logits = self.model.forward_logits(images)
                activation = self._activation
                if activation is None or not activation.requires_grad:
                    raise RuntimeError("Differentiable target layer activation was not captured")
                if activation.dtype != torch.float32 or logits.dtype != torch.float32:
                    raise ValueError("CAM requires FP32 activations and logits")
                scores = comparison_logits(
                    logits, target=self.target_class, reference=self.reference_class, gamma=self.gamma
                )
                gradient, = torch.autograd.grad(scores.sum(), activation)
                maps = self.project(activation.detach(), gradient)
                if self.output_size is not None and maps.shape[-2:] != self.output_size:
                    maps = F.interpolate(maps[:, None], self.output_size, mode="bilinear",
                                         align_corners=False)[:, 0]
            logits = logits.detach()
            predicted = logits.argmax(dim=1)
            return CAMBatch(maps, logits, predicted, targets, torch.ones_like(targets, dtype=torch.bool))
        finally:
            self._capturing = False
            self._activation = None

    def close(self) -> None:
        self._hook.remove()
        self._activation = None

    def __enter__(self) -> BinaryContrastiveCAM:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class PaperFinerCAM(BinaryContrastiveCAM):
    """Single-reference Finer-CAM with Grad-CAM channel weights."""

    def project(self, activation: Tensor, gradient: Tensor) -> Tensor:
        return grad_cam_map(activation, gradient, normalize=self.normalize, epsilon=self.epsilon)
