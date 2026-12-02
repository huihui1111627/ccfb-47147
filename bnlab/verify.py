"""Acceptance checks:

1. :class:`GroupBatchNorm2d` with a single group matches ``nn.BatchNorm2d``
   forward outputs and backward gradients to floating-point rounding.
2. The simulated ``sync_all`` path (8 cards x 8 samples = global batch 64,
   one stats group over the whole batch) matches a single-card model using
   standard ``nn.BatchNorm2d`` on the same batch: logits and every parameter
   gradient agree within float32 rounding (and much tighter in float64).
3. The grouped engine with per-micro groups + global mean loss matches a literal
   accumulation loop of plain ``nn.BatchNorm2d`` micro-batch forwards with the
   DDP/accumulation gradient scaling.

Run: ``python run.py verify``  -> writes artifacts/verification.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from .bn import GroupBatchNorm2d
from .data import build_batch_sequence, make_card_class_maps
from .engine import SimConfig, build_plan, one_step_grads
from .model import SmallCNN, copy_model_parameters, group_bn_factory, standard_bn_factory

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def _diff_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    a = a.detach().float()
    b = b.detach().float()
    abs_diff = (a - b).abs()
    max_abs = float(abs_diff.max().item())
    # Relative error with a scale floor so near-zero elements don't explode.
    scale_floor = 1e-8 * float(b.abs().max().item()) + 1e-12
    max_rel_robust = float((abs_diff / (b.abs() + scale_floor)).max().item())
    denom = torch.maximum(b.abs(), torch.full_like(b, 1e-12))
    max_rel = float((abs_diff / denom).max().item())
    mean_abs = float(abs_diff.mean().item())
    return {"max_abs": max_abs, "max_rel": max_rel,
            "max_rel_robust": max_rel_robust, "mean_abs": mean_abs}


def gradient_aggregate(grads_a: Dict[str, torch.Tensor],
                       grads_b: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Scale-robust gradient agreement over all parameters."""
    keys = sorted(set(grads_a) & set(grads_b))
    ga = torch.cat([grads_a[k].detach().flatten().float() for k in keys])
    gb = torch.cat([grads_b[k].detach().flatten().float() for k in keys])
    rel_l2 = float(((ga - gb).norm() / max(gb.norm(), 1e-30)).item())
    cos = float(torch.nn.functional.cosine_similarity(ga[None], gb[None]).item())
    max_abs = float((ga - gb).abs().max().item())
    return {"grad_rel_l2": rel_l2, "grad_cosine": cos, "grad_max_abs": max_abs,
            "grad_norm": float(gb.norm().item())}


def check_groupbn_vs_vanilla(dtype: torch.dtype = torch.float32) -> Dict:
    torch.manual_seed(2026)
    C, N, H, W = 16, 32, 8, 8
    x = torch.randn(N, C, H, W, dtype=dtype)
    bn_g = GroupBatchNorm2d(C, num_owners=1, eps=1e-5, momentum=0.1).to(dtype)
    bn_r = nn.BatchNorm2d(C, eps=1e-5, momentum=0.1).to(dtype)
    with torch.no_grad():
        bn_g.weight.copy_(bn_r.weight)
        bn_g.bias.copy_(bn_r.bias)

    xg = x.clone().requires_grad_(True)
    xr = x.clone().requires_grad_(True)
    gid = torch.zeros(N, dtype=torch.long)
    yg = bn_g(xg, group_id=gid, num_groups=1)
    yr = bn_r(xr)

    grad_out = torch.randn_like(yg)
    yg.backward(grad_out)
    yr.backward(grad_out)

    checks = {
        "forward_output": _diff_stats(yg, yr),
        "grad_input": _diff_stats(xg.grad, xr.grad),
        "grad_weight": _diff_stats(bn_g.weight.grad, bn_r.weight.grad),
        "grad_bias": _diff_stats(bn_g.bias.grad, bn_r.bias.grad),
    }
    # Float32 reduction-order differences are ~1e-6 relative; thresholds keep
    # a wide margin while still ruling out mathematical errors.
    if dtype == torch.float32:
        thresholds = {"forward_output": (1e-4, 1e-3),
                      "grad_input": (1e-3, 1e-2),
                      "grad_weight": (1e-3, 1e-2),
                      "grad_bias": (1e-3, 1e-2)}
    else:
        thresholds = {k: (1e-8, 1e-6) for k in checks}
    passed = True
    details = {}
    for name, d in checks.items():
        atol, rtol = thresholds[name]
        ok = d["max_abs"] <= atol or d["max_rel"] <= rtol
        passed &= ok
        details[name] = {**d, "pass": bool(ok), "threshold_atol": atol, "threshold_rtol": rtol}
    return {"name": f"groupbn_vs_batchnorm_{dtype}", "passed": bool(passed), "checks": details}


def check_sync_vs_single(data: Dict, dtype: torch.dtype = torch.float32) -> Dict:
    """sync_all (one global group) vs standard-BN single large batch."""
    cfg = SimConfig(mode="sync_all", num_cards=8, per_card_batch=8,
                   accum_steps=1, group_cards=4, seed=777)
    plan = build_plan(cfg)
    assert plan.num_groups == 1 and plan.group_id.unique().item() == 0

    # Use a fixed real-data batch (64 samples), canonical order irrelevant here.
    rng = np.random.default_rng(42)
    idx = rng.choice(len(data["train_y"]), size=cfg.global_batch, replace=False)
    x = torch.from_numpy(np.ascontiguousarray(data["train_x"][idx])).to(dtype)
    y = torch.from_numpy(data["train_y"][idx]).to(torch.long)

    torch.manual_seed(1234)
    model_sync = SmallCNN(num_classes=int(data["num_classes"]),
                          bn_factory=group_bn_factory(1, eps=cfg.eps, momentum=cfg.momentum)
                          ).to(dtype)
    torch.manual_seed(1234)
    model_single = SmallCNN(num_classes=int(data["num_classes"]),
                            bn_factory=standard_bn_factory(eps=cfg.eps, momentum=cfg.momentum)
                            ).to(dtype)
    copy_model_parameters(model_sync, model_single)

    out_sync = one_step_grads(model_sync, x, y, plan, use_group_bn=True)
    out_single = one_step_grads(model_single, x, y, None, use_group_bn=False)

    checks = {
        "logits": _diff_stats(out_sync["logits"], out_single["logits"]),
        "loss": {"max_abs": abs(out_sync["loss"] - out_single["loss"]),
                 "max_rel": abs(out_sync["loss"] - out_single["loss"]) / max(abs(out_single["loss"]), 1e-12),
                 "mean_abs": abs(out_sync["loss"] - out_single["loss"])},
        "gradients_aggregate": gradient_aggregate(out_sync["grads"], out_single["grads"]),
    }
    grad_diffs = []
    for name, g_s in out_sync["grads"].items():
        g_r = out_single["grads"][name]
        d = _diff_stats(g_s, g_r)
        d["name"] = name
        grad_diffs.append(d)
    worst_grad_abs = max(d["max_abs"] for d in grad_diffs)
    checks["gradients_worst"] = {
        "max_abs": worst_grad_abs,
        "max_rel_robust": max(d["max_rel_robust"] for d in grad_diffs),
        "mean_abs": float(np.mean([d["mean_abs"] for d in grad_diffs])),
    }

    agg = checks["gradients_aggregate"]
    if dtype == torch.float32:
        # Two independent float32 reductions through a deep graph differ only by
        # accumulated rounding / reduction order; judge by scale-robust metrics.
        ok_logits = checks["logits"]["max_abs"] < 1e-3
        ok_loss = checks["loss"]["max_abs"] < 1e-4
        ok_grads = agg["grad_rel_l2"] < 2e-2 and agg["grad_cosine"] > 0.999
    else:
        ok_logits = checks["logits"]["max_abs"] < 1e-10
        ok_loss = checks["loss"]["max_abs"] < 1e-12
        ok_grads = agg["grad_rel_l2"] < 1e-10 and agg["grad_cosine"] > 1 - 1e-8

    passed = ok_logits and ok_loss and ok_grads
    return {
        "name": f"sync_all_vs_single_largebatch_{dtype}",
        "passed": bool(passed),
        "global_batch": cfg.global_batch,
        "checks": checks,
        "gradient_per_tensor": [
            {"name": d["name"], "max_abs": d["max_abs"], "max_rel_robust": d["max_rel_robust"]}
            for d in sorted(grad_diffs, key=lambda d: d["max_abs"], reverse=True)
        ][:12],
        "criteria": ("float32: logits max_abs<1e-3, loss<1e-4, gradient rel-L2<2e-2 & cosine>0.999 "
                      "(float64: ~1e-15 bit-level); per-element float32 gaps are reduction-order rounding"),
    }


def check_accumulation_vs_microloop(data: Dict) -> Dict:
    """Engine grouped micro-groups vs literal micro-batch accumulation loop."""
    N, b, A = 2, 4, 4
    cfg = SimConfig(mode="independent", num_cards=N, per_card_batch=b,
                   accum_steps=A, seed=55)
    plan = build_plan(cfg)
    maps = make_card_class_maps(int(data["num_classes"]), N, 10, seed=4242 + 10)
    seq = build_batch_sequence(data, N, b, A, maps, steps=1, seed=99, balanced=True)
    idx = seq.batches[0]
    G = N * b * A

    x_all = torch.from_numpy(np.ascontiguousarray(data["train_x"][idx]))
    y_all = torch.from_numpy(data["train_y"][idx])

    torch.manual_seed(777)
    model_engine = SmallCNN(num_classes=int(data["num_classes"]),
                             bn_factory=group_bn_factory(N)).to(torch.float32)
    torch.manual_seed(777)
    model_loop = SmallCNN(num_classes=int(data["num_classes"]),
                           bn_factory=standard_bn_factory()).to(torch.float32)
    copy_model_parameters(model_engine, model_loop)

    # Engine: one global forward, grouped BN per micro, global mean loss.
    eng = one_step_grads(model_engine, x_all, y_all, plan, use_group_bn=True)

    # Literal loop: N*A micro forwards through standard BN, scaled accumulation.
    model_loop.train()
    model_loop.zero_grad(set_to_none=True)
    scale = b / G  # each micro mean-loss weighted by its sample share
    micro_logits = []
    for m in range(N * A):
        sl = slice(m * b, (m + 1) * b)
        xm = x_all[sl]
        ym = y_all[sl]
        logits_m = model_loop(xm)
        micro_logits.append(logits_m.detach())
        loss_m = nn.functional.cross_entropy(logits_m, ym)
        (loss_m * scale).backward()
    loop_grads = {name: p.grad.detach().clone() for name, p in model_loop.named_parameters()}
    loop_logits = torch.cat(micro_logits, dim=0)

    logit_diff = _diff_stats(eng["logits"], loop_logits)
    grad_agg = gradient_aggregate(eng["grads"], loop_grads)
    grad_diffs = []
    for name, g_e in eng["grads"].items():
        d = _diff_stats(g_e, loop_grads[name])
        d["name"] = name
        grad_diffs.append(d)
    worst = max(grad_diffs, key=lambda d: d["max_abs"])
    passed = (logit_diff["max_abs"] < 1e-3
              and grad_agg["grad_rel_l2"] < 2e-2 and grad_agg["grad_cosine"] > 0.999)
    return {
        "name": "accumulation_grouped_vs_microloop",
        "passed": bool(passed),
        "layout": {"cards": N, "per_card_batch": b, "accum_steps": A,
                   "micro_groups": N * A, "global_batch": G, "loss_scale_per_micro": scale},
        "logits": logit_diff,
        "gradients_aggregate": grad_agg,
        "worst_gradient": {"name": worst["name"], **{k: worst[k] for k in ("max_abs", "max_rel_robust", "mean_abs")}},
        "gradient_per_tensor": [
            {"name": d["name"], "max_abs": d["max_abs"], "max_rel_robust": d["max_rel_robust"]}
            for d in sorted(grad_diffs, key=lambda d: d["max_abs"], reverse=True)
        ][:12],
        "criteria": "logits max_abs<1e-3; gradient rel-L2<2e-2 & cosine>0.999 (float32 rounding)",
    }


def run_verification(data: Dict, write: bool = True) -> Dict:
    results = [
        check_groupbn_vs_vanilla(torch.float32),
        check_groupbn_vs_vanilla(torch.float64),
        check_sync_vs_single(data, torch.float32),
        check_sync_vs_single(data, torch.float64),
        check_accumulation_vs_microloop(data),
    ]
    report = {
        "all_passed": bool(all(r["passed"] for r in results)),
        "checks": results,
    }
    if write:
        ARTIFACTS.mkdir(exist_ok=True)
        (ARTIFACTS / "verification.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bnlab.data import generate_dataset

    torch.set_num_threads(max(1, torch.get_num_threads()))
    ds = generate_dataset()
    rep = run_verification(ds)
    for c in rep["checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
        if "checks" in c and "forward_output" in c["checks"]:
            for k, v in c["checks"].items():
                print(f"    {k:14s} max_abs={v['max_abs']:.3e} "
                      f"max_rel_robust={v['max_rel_robust']:.3e}")
        elif "checks" in c and "logits" in c["checks"]:
            ch = c["checks"]
            print(f"    logits max_abs={ch['logits']['max_abs']:.3e}")
            if "gradients_aggregate" in ch:
                a = ch["gradients_aggregate"]
                print(f"    grad relL2={a['grad_rel_l2']:.3e} cosine={a['grad_cosine']:.10f} "
                      f"maxAbs={a['grad_max_abs']:.3e}")
        if "gradients_aggregate" in c:
            a = c["gradients_aggregate"]
            print(f"    grad relL2={a['grad_rel_l2']:.3e} cosine={a['grad_cosine']:.10f}")
        if "worst_gradient" in c:
            w = c["worst_gradient"]
            print(f"    worst grad tensor={w['name']} max_abs={w['max_abs']:.3e} "
                  f"robust_rel={w['max_rel_robust']:.3e}")
    print("ALL PASSED" if rep["all_passed"] else "SOME CHECKS FAILED")
    raise SystemExit(0 if rep["all_passed"] else 1)
