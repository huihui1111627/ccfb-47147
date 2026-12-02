"""Simulated data-parallel training engine.

The engine is a single process that owns one shared model (the DDP-all-reduced
replica state) and a canonical global batch ordered as card -> accumulation
micro-batch -> sample.  :func:`build_plan` maps that ordering onto BN
statistics groups for each simulated strategy; :class:`GroupBatchNorm2d`
then computes exactly the statistics that strategy would.  Card-to-card
communication is never executed -- it is accounted for in :mod:`bnlab.comm`
from the statistic vector sizes and sync topology.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .bn import GroupBatchNorm2d
from .model import SmallCNN, group_bn_factory, standard_bn_factory

MODES = (
    "independent",     # each card computes BN stats from its own micro-batches
    "sync_all",        # all cards synchronise stats per accumulation micro-step
    "sync_group",      # cards synchronise inside groups of `group_cards`
    "accum_merge",     # per card: pool stats across accumulation micro-steps
    "sync_accum",      # all cards + all accumulation steps pooled (global batch)
    "single",          # single-card large batch reference (one BN group)
)


@dataclass
class SimConfig:
    mode: str = "independent"
    num_cards: int = 8
    per_card_batch: int = 8
    accum_steps: int = 1
    group_cards: int = 4
    momentum: float = 0.1
    eps: float = 1e-5
    lr: float = 0.05
    sgd_momentum: float = 0.9
    weight_decay: float = 0.0
    seed: int = 1234
    tag: str = ""

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {MODES}")
        if self.num_cards < 1 or self.per_card_batch < 1 or self.accum_steps < 1:
            raise ValueError("cards / batch / accum must be >= 1")
        if self.mode == "sync_group" and self.num_cards % self.group_cards != 0:
            raise ValueError(
                f"group_cards={self.group_cards} must divide num_cards={self.num_cards}"
            )

    @property
    def global_batch(self) -> int:
        return self.num_cards * self.per_card_batch * self.accum_steps


@dataclass
class StatsPlan:
    group_id: torch.Tensor          # [G] long, statistics group per sample
    num_groups: int
    owner_of_group: List[int]       # running-stats owner for each group
    num_owners: int
    # Human-readable description of the scope of one statistics group.
    scope_desc: str = ""


def build_plan(cfg: SimConfig) -> StatsPlan:
    """Build the BN grouping plan for a config (sample order is canonical)."""
    cfg.validate()
    N, b, A = cfg.num_cards, cfg.per_card_batch, cfg.accum_steps
    G = N * b * A
    gid = np.empty(G, dtype=np.int64)

    if cfg.mode == "single":
        gid[:] = 0
        return StatsPlan(torch.from_numpy(gid), 1, [0], 1, "single global batch")

    if cfg.mode == "independent":
        # One stats group per (card, accumulation micro-batch) of size b.
        for c in range(N):
            for a in range(A):
                s = (c * A + a) * b
                gid[s:s + b] = c * A + a
        n_groups = N * A
        owner = [c for c in range(N) for _ in range(A)]
        return StatsPlan(torch.from_numpy(gid), n_groups, owner, N,
                         f"per-card micro-batch (n={b})")

    if cfg.mode == "sync_all":
        # Per accumulation micro-step, all N cards pool their b samples.
        for a in range(A):
            for c in range(N):
                s = (c * A + a) * b
                gid[s:s + b] = a
        return StatsPlan(torch.from_numpy(gid), A, [0] * A, 1,
                         f"all {N} cards synced per micro-step (n={N * b})")

    if cfg.mode == "sync_group":
        K = cfg.group_cards
        Q = N // K
        # group id = a*Q + q ; each group pools K cards for one micro-step.
        for a in range(A):
            for q in range(Q):
                g = a * Q + q
                for c in range(q * K, (q + 1) * K):
                    s = (c * A + a) * b
                    gid[s:s + b] = g
        owner = [q for a in range(A) for q in range(Q)]
        return StatsPlan(torch.from_numpy(gid), A * Q, owner, Q,
                         f"groups of {K} cards per micro-step (n={K * b})")

    if cfg.mode == "accum_merge":
        # Each card pools all A micro-batches -> one group of size b*A.
        for c in range(N):
            s = c * A * b
            gid[s:s + A * b] = c
        return StatsPlan(torch.from_numpy(gid), N, list(range(N)), N,
                         f"per-card merged over {A} accum steps (n={b * A})")

    if cfg.mode == "sync_accum":
        # Everything pooled: the exact global large batch G.
        gid[:] = 0
        return StatsPlan(torch.from_numpy(gid), 1, [0], 1,
                         f"all cards + {A} accum steps merged (n={G})")

    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# deviation metrics
# ---------------------------------------------------------------------------

def normalized_mean_rmse(est_mean: torch.Tensor, true_mean: torch.Tensor,
                         true_var: torch.Tensor, eps: float = 1e-5) -> float:
    """RMSE of estimated channel means, in units of the true per-channel std."""
    scale = torch.sqrt(true_var + eps)
    err = (est_mean - true_mean) / scale
    return float(torch.sqrt((err ** 2).mean()).item())


def relative_var_rmse(est_var: torch.Tensor, true_var: torch.Tensor,
                       eps: float = 1e-5) -> float:
    err = (est_var - true_var) / (true_var + eps)
    return float(torch.sqrt((err ** 2).mean()).item())


def groups_vs_oracle(bn: GroupBatchNorm2d, oracle_mean: torch.Tensor,
                     oracle_var: torch.Tensor) -> Dict[str, float]:
    """Average deviation of the layer's current group stats vs oracle."""
    gm, gv = bn.group_mean, bn.group_var
    if gm is None:
        return {"dev_batch_mu": float("nan"), "dev_batch_var": float("nan")}
    dm = [normalized_mean_rmse(gm[g], oracle_mean, oracle_var) for g in range(gm.shape[0])]
    dv = [relative_var_rmse(gv[g], oracle_var) for g in range(gv.shape[0])]
    return {"dev_batch_mu": float(np.mean(dm)), "dev_batch_var": float(np.mean(dv))}


def running_vs_oracle(bn: GroupBatchNorm2d, oracle_mean: torch.Tensor,
                      oracle_var: torch.Tensor) -> Dict[str, float]:
    rm = bn.running_mean.detach()
    rv = bn.running_var.detach()
    dm = [normalized_mean_rmse(rm[o], oracle_mean, oracle_var) for o in range(rm.shape[0])]
    dv = [relative_var_rmse(rv[o], oracle_var) for o in range(rv.shape[0])]
    return {"dev_run_mu": float(np.mean(dm)), "dev_run_var": float(np.mean(dv))}


# ---------------------------------------------------------------------------
# evaluation / oracle / recalibration
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_owner(model: SmallCNN, x: np.ndarray, y: np.ndarray, owner: int,
                   batch_size: int = 256) -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for s in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[s:s + batch_size])
        yb = torch.from_numpy(y[s:s + batch_size])
        logits = model(xb, owner=owner)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        loss_sum += float(loss.item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.shape[0])
    return {"acc": correct / total, "loss": loss_sum / total}


@torch.no_grad()
def oracle_population_stats(model: SmallCNN, x_all: np.ndarray) -> Dict[str, tuple]:
    """Exact full-training-set mean/var of every BN input.

    Runs one single-group training-style forward over the whole array so each
    BN's group statistics are the population statistics of its input under the
    current weights (and under population normalisation of earlier layers).

    The BN modules' diagnostic ``group_mean/group_var`` stashes are restored to
    what they were before the oracle pass (usually the latest training step's
    batch stats), so callers can still score *that* batch against the oracle.
    """
    was_training = model.training
    saved_stash = {
        name: (bn.group_mean, bn.group_var, bn.group_count)
        for name, bn in model.group_bn_layers()
    }
    model.train()
    x = torch.from_numpy(np.ascontiguousarray(x_all))
    gid = torch.zeros(x.shape[0], dtype=torch.long)
    model(x, group_id=gid, num_groups=1)
    oracle: Dict[str, tuple] = {}
    for name, bn in model.group_bn_layers():
        oracle[name] = (bn.group_mean[0].detach().clone(),
                        bn.group_var[0].detach().clone())
    for name, bn in model.group_bn_layers():
        bn.group_mean, bn.group_var, bn.group_count = saved_stash[name]
    model.train(was_training)
    return oracle


def recalibrate(model: SmallCNN, train_x: np.ndarray) -> Dict[str, dict]:
    """Re-estimate all inference stats from the full training set (weights frozen).

    Installs the population statistics as every owner's running stats (the
    standard BN-statistics recalibration fix). Returns the oracle stats.
    """
    oracle = oracle_population_stats(model, train_x)
    for name, bn in model.group_bn_layers():
        om, ov = oracle[name]
        bn.install_stats(om, ov, owners=range(bn.num_owners))
    return {name: {"mean": m.numpy().tolist(), "var": v.numpy().tolist()}
            for name, (m, v) in oracle.items()}


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def _layer_log(bn: GroupBatchNorm2d) -> dict:
    gm = bn.group_mean
    gv = bn.group_var
    rm = bn.running_mean.detach()
    rv = bn.running_var.detach()
    return {
        "g_var": [float(v) for v in gv.mean(dim=1).tolist()],
        "g_mu_rms": [float(v) for v in torch.sqrt((gm ** 2).mean(dim=1) + 1e-12).tolist()],
        "r_var": [float(v) for v in rv.mean(dim=1).tolist()],
        "r_mu_rms": [float(v) for v in torch.sqrt((rm ** 2).mean(dim=1) + 1e-12).tolist()],
    }


def train_run(
    cfg: SimConfig,
    data: Dict[str, np.ndarray],
    batches: Sequence[np.ndarray],
    *,
    oracle_every: int = 0,
    log_trajectory: bool = True,
    verbose: bool = False,
    return_model: bool = False,
) -> Dict:
    """Train one simulated configuration and return a JSON-safe result dict."""
    cfg.validate()
    torch.manual_seed(cfg.seed)
    torch.set_grad_enabled(True)

    plan = build_plan(cfg)
    model = SmallCNN(
        num_classes=int(data["num_classes"]),
        bn_factory=group_bn_factory(plan.num_owners, eps=cfg.eps, momentum=cfg.momentum),
        in_channels=int(data["train_x"].shape[1]),
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg.lr, momentum=cfg.sgd_momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, len(batches)), eta_min=cfg.lr * 0.05
    )

    train_x = data["train_x"]
    train_y = data["train_y"]
    history: List[dict] = []
    step_ms: List[float] = []
    t_start = time.perf_counter()

    for step, idx in enumerate(batches):
        t0 = time.perf_counter()
        xb = torch.from_numpy(np.ascontiguousarray(train_x[idx]))
        yb = torch.from_numpy(train_y[idx])

        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb, group_id=plan.group_id, num_groups=plan.num_groups)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        grad_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                grad_sq += float(p.grad.detach().pow(2).sum().item())
        grad_norm = float(np.sqrt(grad_sq))
        optimizer.step()
        scheduler.step()
        for _, bn in model.group_bn_layers():
            bn.update_running(plan.owner_of_group)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        train_acc = float((logits.argmax(dim=1) == yb).float().mean().item())
        rec: Dict = {
            "step": step,
            "loss": float(loss.item()),
            "train_acc": train_acc,
            "grad_norm": grad_norm,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "layers": {name: _layer_log(bn) for name, bn in model.group_bn_layers()},
        }

        # Optional per-step oracle deviation (expensive; showcase runs only).
        if oracle_every and (step % oracle_every == 0 or step == len(batches) - 1):
            oracle = oracle_population_stats(model, train_x)
            devs: Dict[str, dict] = {}
            for name, bn in model.group_bn_layers():
                om, ov = oracle[name]
                d_b = groups_vs_oracle(bn, om, ov)
                d_r = running_vs_oracle(bn, om, ov)
                devs[name] = {**d_b, **d_r}
            rec["dev"] = devs
        history.append(rec)

        if verbose and (step % 20 == 0 or step == len(batches) - 1):
            print(f"  [{cfg.tag or cfg.mode}] step {step:3d}/{len(batches)} "
                  f"loss={loss.item():.4f} acc={train_acc:.3f}")

    wall_s = time.perf_counter() - t_start

    # Final oracle population stats + end-of-training deviation summary.
    oracle_final = oracle_population_stats(model, train_x)
    final_dev: Dict[str, dict] = {}
    oracle_agg: Dict[str, dict] = {}
    for name, bn in model.group_bn_layers():
        om, ov = oracle_final[name]
        final_dev[name] = {**groups_vs_oracle(bn, om, ov), **running_vs_oracle(bn, om, ov)}
        oracle_agg[name] = {
            "mu_rms": float(torch.sqrt((om ** 2).mean()).item()),
            "var_mean": float(ov.mean().item()),
            "mu_mean_abs": float(om.abs().mean().item()),
        }

    # Evaluation with each owner's running stats.
    val_eval = [evaluate_owner(model, data["val_x"], data["val_y"], o)
                for o in range(plan.num_owners)]
    test_eval = [evaluate_owner(model, data["test_x"], data["test_y"], o)
                 for o in range(plan.num_owners)]
    val_accs = [e["acc"] for e in val_eval]
    test_accs = [e["acc"] for e in test_eval]

    # Recalibration without touching weights.
    recal_oracle = recalibrate(model, train_x)
    val_recal = evaluate_owner(model, data["val_x"], data["val_y"], 0)
    test_recal = evaluate_owner(model, data["test_x"], data["test_y"], 0)

    result = {
        "config": asdict(cfg),
        "plan": {
            "num_groups": plan.num_groups,
            "num_owners": plan.num_owners,
            "scope_desc": plan.scope_desc,
            "owner_of_group": list(plan.owner_of_group),
        },
        "steps_run": len(batches),
        "global_batch": cfg.global_batch,
        "train_wall_s": float(wall_s),
        "median_step_ms": float(np.median(step_ms)),
        "val_acc": float(np.mean(val_accs)),
        "val_acc_std": float(np.std(val_accs)),
        "val_acc_per_owner": [float(a) for a in val_accs],
        "test_acc": float(np.mean(test_accs)),
        "test_acc_per_owner": [float(a) for a in test_accs],
        "val_loss": float(np.mean([e["loss"] for e in val_eval])),
        "val_acc_recal": float(val_recal["acc"]),
        "test_acc_recal": float(test_recal["acc"]),
        "val_loss_recal": float(val_recal["loss"]),
        "recal_recovery_pp": float(100.0 * (val_recal["acc"] - np.mean(val_accs))),
        "final_dev": final_dev,
        "oracle_agg": oracle_agg,
        "history": history if log_trajectory else [],
        "recal_oracle_channels": recal_oracle,
    }
    if return_model:
        result["_model"] = model
    return result


# ---------------------------------------------------------------------------
# one-step gradient probe used by the numerical-equivalence verification
# ---------------------------------------------------------------------------

def one_step_grads(model: SmallCNN, x: torch.Tensor, y: torch.Tensor,
                   plan: Optional[StatsPlan] = None,
                   use_group_bn: bool = True) -> Dict[str, torch.Tensor]:
    """Run one forward+backward and return logits and parameter gradients."""
    model.train()
    model.zero_grad(set_to_none=True)
    if use_group_bn and plan is not None:
        logits = model(x, group_id=plan.group_id, num_groups=plan.num_groups)
    else:
        logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    return {"logits": logits.detach(), "loss": float(loss.item()), "grads": grads}
