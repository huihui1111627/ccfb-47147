"""Grouped BatchNorm for the simulated data-parallel engine.

A :class:`GroupBatchNorm2d` is a normal BN with learnable per-channel
``weight``/``bias`` and per-*owner* running statistics (an owner is a logical
card, a synchronised card-group, or the global sync group).

During a training forward the samples of the global step batch are assigned to
*statistics groups* by ``group_id``.  Samples sharing a group compute one
shared mean/variance (exactly the BN that the corresponding set of simulated
cards / accumulation micro-batches would compute).  The statistics are built
with ordinary differentiable PyTorch reductions (``index_add_``), so the
autograd graph flows through mean/var exactly as in standard BN -- this is what
makes the all-cards-synchronised path numerically identical to a single-card
large-batch BN.

Running stats are updated per owner from the detached group statistics in the
order given by ``owner_of_group`` (group order == micro/card order), matching
sequential per-micro BN running-average updates.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_group_stats(
    x: torch.Tensor,
    group_id: torch.Tensor,
    num_groups: int,
):
    """Biased (group-population-style) mean/var per channel.

    Returns mean [G,C], var [G,C] (clamped at 0), sample counts [G].
    The computation stays in the autograd graph.
    """
    n, c, h, w = x.shape
    spatial = h * w
    sum_ch = x.sum(dim=(2, 3))                 # [N, C]
    sumsq_ch = (x * x).sum(dim=(2, 3))          # [N, C]
    g_sum = x.new_zeros(num_groups, c)
    g_sumsq = x.new_zeros(num_groups, c)
    g_sum.index_add_(0, group_id, sum_ch)
    g_sumsq.index_add_(0, group_id, sumsq_ch)
    counts = torch.bincount(group_id, minlength=num_groups).to(dtype=x.dtype)
    denom = (counts * spatial).unsqueeze(1)    # [G,1]
    mean = g_sum / denom
    var = g_sumsq / denom - mean * mean
    var = var.clamp_min_(0.0)
    return mean, var, counts


class GroupBatchNorm2d(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_owners: int = 1,
        eps: float = 1e-5,
        momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.num_owners = int(num_owners)
        self.eps = float(eps)
        self.momentum = float(momentum)

        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        # One running mean/var vector per statistics owner.
        self.register_buffer("running_mean", torch.zeros(self.num_owners, num_features))
        self.register_buffer("running_var", torch.ones(self.num_owners, num_features))
        self.register_buffer("num_batches_tracked", torch.zeros(self.num_owners, dtype=torch.long))

        # Diagnostics from the most recent training/oracle forward (detached).
        self.group_mean: Optional[torch.Tensor] = None  # [G, C]
        self.group_var: Optional[torch.Tensor] = None    # [G, C]
        self.group_count: Optional[torch.Tensor] = None  # [G] samples per group

    # ------------------------------------------------------------------ stats
    def compute_group_stats(self, x, group_id, num_groups):
        return compute_group_stats(x, group_id, num_groups)

    # ----------------------------------------------------------------- forward
    def forward(
        self,
        x: torch.Tensor,
        group_id: Optional[torch.Tensor] = None,
        num_groups: Optional[int] = None,
        owner: Optional[int] = None,
    ) -> torch.Tensor:
        # Inference: use one owner's running statistics (standard eval BN).
        if not self.training or group_id is None:
            o = 0 if owner is None else int(owner)
            return F.batch_norm(
                x,
                self.running_mean[o],
                self.running_var[o],
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )

        if num_groups is None:
            num_groups = 1
        group_id = group_id.to(device=x.device, dtype=torch.long)
        mean, var, counts = self.compute_group_stats(x, group_id, num_groups)

        # Stash detached diagnostics for logging / running updates.
        self.group_mean = mean.detach()
        self.group_var = var.detach()
        self.group_count = counts.detach()

        g_mean = mean[group_id][:, :, None, None]
        g_var = var[group_id][:, :, None, None]
        x_hat = (x - g_mean) / torch.sqrt(g_var + self.eps)
        return self.weight[None, :, None, None] * x_hat + self.bias[None, :, None, None]

    # ------------------------------------------------------------- running avg
    @torch.no_grad()
    def update_running(self, owner_of_group: Sequence[int], momentum: Optional[float] = None) -> None:
        """Update each owner's EMA from the groups' batch statistics.

        ``owner_of_group[g]`` is the owner that owns group ``g``; groups are
        iterated in ascending order so repeated updates to one owner reproduce
        sequential micro-batch momentum updates.
        """
        if self.group_mean is None or self.group_var is None:
            return
        mom = self.momentum if momentum is None else float(momentum)
        for g, o in enumerate(owner_of_group):
            o = int(o)
            m = self.group_mean[g]
            v = self.group_var[g]
            self.running_mean[o].mul_(1.0 - mom).add_(m, alpha=mom)
            self.running_var[o].mul_(1.0 - mom).add_(v, alpha=mom)
            self.num_batches_tracked[o] += 1

    @torch.no_grad()
    def install_stats(self, mean: torch.Tensor, var: torch.Tensor, owners: Optional[Sequence[int]] = None) -> None:
        """Replace running stats with re-estimated population stats."""
        if owners is None:
            owners = range(self.num_owners)
        for o in owners:
            self.running_mean[o].copy_(mean.to(self.running_mean.dtype))
            self.running_var[o].copy_(var.to(self.running_var.dtype))
            self.num_batches_tracked[o] = 1

    @torch.no_grad()
    def reset_running(self) -> None:
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.num_batches_tracked.zero_()


def bn_layer_channels(model: nn.Module) -> List[tuple[str, GroupBatchNorm2d]]:
    """Return ``(name, module)`` for every GroupBatchNorm2d in ``model``."""
    out: List[tuple[str, GroupBatchNorm2d]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, GroupBatchNorm2d):
            out.append((name, mod))
    return out
