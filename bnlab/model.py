"""Small CPU-friendly CNN used by the simulation.

Architecture (3x16x16 input), four Conv-BN-ReLU blocks so that BN-statistics
errors compound across layers:
    Conv 3->16  3x3 pad1 + BN1 + ReLU + MaxPool(2)   -> 16 x 8 x 8
    Conv 16->32 3x3 pad1 + BN2 + ReLU + MaxPool(2)   -> 32 x 4 x 4
    Conv 32->64 3x3 pad1 + BN3 + ReLU + MaxPool(2)   -> 64 x 2 x 2
    Conv 64->128 3x3 pad1 + BN4 + ReLU
    Global average pool -> Linear(128, num_classes)

``bn_factory`` lets the same architecture use :class:`GroupBatchNorm2d`
(the simulated distributed layers) or plain :class:`nn.BatchNorm2d`
(the single-card large-batch reference).
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bn import GroupBatchNorm2d, bn_layer_channels

BNFactory = Callable[[int], nn.Module]


def group_bn_factory(num_owners: int, eps: float = 1e-5, momentum: float = 0.1) -> BNFactory:
    def _make(c: int) -> GroupBatchNorm2d:
        return GroupBatchNorm2d(c, num_owners=num_owners, eps=eps, momentum=momentum)

    return _make


def standard_bn_factory(eps: float = 1e-5, momentum: float = 0.1) -> BNFactory:
    def _make(c: int) -> nn.BatchNorm2d:
        return nn.BatchNorm2d(c, eps=eps, momentum=momentum)

    return _make


class SmallCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        bn_factory: Optional[BNFactory] = None,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if bn_factory is None:
            bn_factory = group_bn_factory(num_owners=1)
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = bn_factory(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = bn_factory(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = bn_factory(64)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = bn_factory(128)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc = nn.Linear(128, num_classes)

    def _bn(self, bn: nn.Module, x: torch.Tensor, group_id, num_groups, owner) -> torch.Tensor:
        if isinstance(bn, GroupBatchNorm2d):
            return bn(x, group_id=group_id, num_groups=num_groups, owner=owner)
        return bn(x)

    def forward(
        self,
        x: torch.Tensor,
        group_id: Optional[torch.Tensor] = None,
        num_groups: Optional[int] = None,
        owner: Optional[int] = None,
    ) -> torch.Tensor:
        x = self.pool(F.relu(self._bn(self.bn1, self.conv1(x), group_id, num_groups, owner)))
        x = self.pool(F.relu(self._bn(self.bn2, self.conv2(x), group_id, num_groups, owner)))
        x = self.pool(F.relu(self._bn(self.bn3, self.conv3(x), group_id, num_groups, owner)))
        x = F.relu(self._bn(self.bn4, self.conv4(x), group_id, num_groups, owner))
        x = x.mean(dim=(2, 3))  # global average pooling
        return self.fc(x)

    def group_bn_layers(self):
        return bn_layer_channels(self)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def copy_model_weights(src: nn.Module, dst: nn.Module) -> None:
    """Copy all parameters and buffers from ``src`` into ``dst`` by name."""
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    missing = [k for k in src_state if k not in dst_state]
    extra = [k for k in dst_state if k not in src_state]
    if missing or extra:
        raise RuntimeError(f"state dict mismatch; missing={missing}; extra={extra}")
    dst.load_state_dict({k: v.clone() for k, v in src_state.items()})


def copy_model_parameters(src: nn.Module, dst: nn.Module) -> None:
    """Copy only trainable parameters by name (BN running buffers may differ)."""
    src_p = dict(src.named_parameters())
    dst_p = dict(dst.named_parameters())
    if set(src_p) != set(dst_p):
        raise RuntimeError(
            f"parameter name mismatch; only-src={set(src_p) - set(dst_p)} "
            f"only-dst={set(dst_p) - set(src_p)}"
        )
    with torch.no_grad():
        for name, p in dst_p.items():
            p.copy_(src_p[name])
