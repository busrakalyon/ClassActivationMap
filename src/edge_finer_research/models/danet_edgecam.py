"""Trainable DANet-inspired adapter; EdgeCAM's projection remains unchanged."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def position_context(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    return (query @ key).softmax(dim=-1) @ value


class PositionAttention(nn.Module):
    def __init__(self, channels: int, chunk_size: int):
        super().__init__()
        if chunk_size < 1:
            raise ValueError("PAM query chunk size must be positive")
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.zeros(()))
        self.chunk_size = chunk_size

    def forward(self, x: Tensor) -> Tensor:
        q = self.query(x).flatten(2).transpose(1, 2)
        k = self.key(x).flatten(2)
        v = self.value(x).flatten(2).transpose(1, 2)
        # Every query sees every key. Recompute chunks on backward so splitting
        # also bounds stored attention during training, without changing softmax.
        apply = position_context
        if torch.is_grad_enabled() and q.shape[1] > self.chunk_size:
            def apply(q_part, keys, values):
                return checkpoint(position_context, q_part, keys, values, use_reentrant=False,
                                  preserve_rng_state=False)
        context = torch.cat([apply(part, k, v) for part in q.split(self.chunk_size, dim=1)], dim=1)
        return x + self.scale * context.transpose(1, 2).reshape_as(x)


class ChannelAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        flat = x.flatten(2)
        attention = (flat @ flat.transpose(1, 2)).softmax(dim=-1)
        return x + self.scale * (attention @ flat).reshape_as(x)


class DualAttention(nn.Module):
    def __init__(self, channels: int, chunk_size: int):
        super().__init__()
        self.pam = PositionAttention(channels, chunk_size)
        self.cam = ChannelAttention()

    def forward(self, x: Tensor) -> Tensor:
        # Mean instead of sum preserves the initialized frozen classifier.
        return (self.pam(x) + self.cam(x)) * 0.5


class DANetEdgeCAMModel(nn.Module):
    """Insert after EfficientNet-B0 feature stage 7 (512 input -> 16 x 16)."""
    def __init__(self, base: nn.Module, *, chunk_size: int):
        super().__init__()
        base.requires_grad_(False)
        self.base = base
        base.backbone.features[7] = nn.Sequential(base.backbone.features[7], DualAttention(320, chunk_size))
        self.eval()

    @property
    def attention(self) -> DualAttention:
        return self.base.backbone.features[7][1]

    def train(self, mode: bool = True):
        # Freeze running statistics, stochastic depth and dropout as well.
        super().train(mode)
        self.base.eval()
        self.attention.train(mode)
        return self

    def forward_logits(self, images: Tensor) -> Tensor:
        return self.base.forward_logits(images)

    def forward_train(self, images: Tensor, labels: Tensor) -> Tensor:
        return self.base.forward_train(images, labels)

    def resolve_target_layer(self, path: str) -> nn.Module:
        return self.base.resolve_target_layer(path)
