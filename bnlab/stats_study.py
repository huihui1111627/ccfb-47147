"""Controlled Monte-Carlo study of BN-statistic estimation error.

A trained reference CNN provides BN-input activations over the *full* training
set; their population mean/var are the ground truth.  We then repeatedly draw
the exact same card/partition/accumulation batches used by the training
simulation and compute the statistics under each synchronisation scope.  This
isolates the sampling / class-composition effect from weight drift and gives
smooth deviation-vs-batch-size / concentration / accumulation curves.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from .bn import compute_group_stats
from .data import build_batch_sequence, make_card_class_maps
from .engine import SimConfig, build_plan, normalized_mean_rmse, relative_var_rmse
from .model import SmallCNN

MAP_SEED = 4242
N_CARDS = 8
GROUP_CARDS = 4


@torch.no_grad()
def extract_bn_inputs(model: SmallCNN, x: np.ndarray, batch_size: int = 256) -> Dict[str, torch.Tensor]:
    """Capture every GroupBN layer's input activation over ``x`` (eval pass)."""
    model.eval()
    captured: Dict[str, List[torch.Tensor]] = {name: [] for name, _ in model.group_bn_layers()}
    handles = []

    def make_hook(name):
        def hook(mod, inp):
            captured[name].append(inp[0].detach().cpu())
        return hook

    for name, bn in model.group_bn_layers():
        handles.append(bn.register_forward_pre_hook(make_hook(name)))

    for s in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[s:s + batch_size]))
        model(xb, owner=0)
    for h in handles:
        h.remove()

    return {name: torch.cat(parts, dim=0) for name, parts in captured.items()}


def population_stats(act: torch.Tensor):
    """Full-dataset per-channel mean / biased variance of a BN input."""
    mean = act.mean(dim=(0, 2, 3))
    var = act.var(dim=(0, 2, 3), unbiased=False)
    return mean, var


def _cell_deviation(
    acts: Dict[str, torch.Tensor],
    truth: Dict[str, tuple],
    batch_idx: np.ndarray,
    plan,
) -> Dict[str, float]:
    """Deviation of one drawn global batch's scope stats vs population truth."""
    per_layer_dmu, per_layer_dv = [], []
    layer_dmu, layer_dv = {}, {}
    for name, act in acts.items():
        tm, tv = truth[name]
        x = act[torch.from_numpy(batch_idx)]
        gm, gv, _ = compute_group_stats(x, plan.group_id, plan.num_groups)
        dmus = [normalized_mean_rmse(gm[g], tm, tv) for g in range(gm.shape[0])]
        dvs = [relative_var_rmse(gv[g], tv) for g in range(gv.shape[0])]
        dm, dv = float(np.mean(dmus)), float(np.mean(dvs))
        per_layer_dmu.append(dm)
        per_layer_dv.append(dv)
        layer_dmu[name] = dm
        layer_dv[name] = dv
    return {
        "dmu": float(np.mean(per_layer_dmu)),
        "dv": float(np.mean(per_layer_dv)),
        "dmu_layers": [float(v) for v in per_layer_dmu],
        "dv_layers": [float(v) for v in per_layer_dv],
    }


def run_sampling_study(
    data: Dict[str, np.ndarray],
    model: SmallCNN,
    repeats: int = 40,
    seed: int = 20260303,
    b_values=(2, 4, 8, 16, 32, 64),
    k_values=(1, 2, 4, 10),
    accum_b_values=(2, 4),
) -> Dict:
    """Run the full Monte-Carlo grid and return JSON-safe records."""
    acts = extract_bn_inputs(model, data["train_x"])
    truth = {name: population_stats(a) for name, a in acts.items()}
    y = data["train_y"]

    records: List[Dict] = []

    def run_cell(*, axis: str, b: int, k: int, A: int, scope: str,
                 group_cards: int = GROUP_CARDS, cell_seed: int = 0) -> None:
        cfg = SimConfig(mode=scope, num_cards=N_CARDS, per_card_batch=b,
                        accum_steps=A, group_cards=group_cards, seed=cell_seed)
        plan = build_plan(cfg)
        maps = make_card_class_maps(int(data["num_classes"]), N_CARDS, k,
                                    seed=MAP_SEED + k)
        seq = build_batch_sequence(
            data, N_CARDS, b, A, maps, steps=repeats, seed=seed + cell_seed,
            balanced=False,
        )
        dmu, dv = [], []
        dmu_layers, dv_layers = [], []
        for r in range(repeats):
            dev = _cell_deviation(acts, truth, seq.batches[r], plan)
            dmu.append(dev["dmu"])
            dv.append(dev["dv"])
            dmu_layers.append(dev["dmu_layers"])
            dv_layers.append(dev["dv_layers"])
        dmu_layers = np.asarray(dmu_layers)  # [R, L]
        dv_layers = np.asarray(dv_layers)
        records.append({
            "axis": axis,
            "b": int(b), "k": int(k), "A": int(A), "scope": scope,
            "group_cards": int(group_cards),
            "global_batch": N_CARDS * b * A,
            "repeats": repeats,
            "dmu_mean": float(np.mean(dmu)),
            "dmu_std": float(np.std(dmu)),
            "dv_mean": float(np.mean(dv)),
            "dv_std": float(np.std(dv)),
            "dmu_layer_mean": [float(v) for v in dmu_layers.mean(axis=0)],
            "dv_layer_mean": [float(v) for v in dv_layers.mean(axis=0)],
        })

    # Axis 1: per-card batch size x concentration, A=1.
    for k in k_values:
        for b in b_values:
            run_cell(axis="batch", b=b, k=k, A=1, scope="independent", cell_seed=100 + k * 100 + b)
            run_cell(axis="batch", b=b, k=k, A=1, scope="sync_all", cell_seed=200 + k * 100 + b)
            run_cell(axis="batch", b=b, k=k, A=1, scope="sync_group",
                     group_cards=GROUP_CARDS, cell_seed=300 + k * 100 + b)

    # Axis 2: accumulation steps (per-card merge vs per-micro independent vs global).
    for k in (1, 10):
        for b in (2, 4, 8, 16):
            for A in accum_b_values:
                run_cell(axis="accum", b=b, k=k, A=A, scope="independent",
                         cell_seed=400 + k * 100 + b * 10 + A)
                run_cell(axis="accum", b=b, k=k, A=A, scope="accum_merge",
                         cell_seed=500 + k * 100 + b * 10 + A)
                run_cell(axis="accum", b=b, k=k, A=A, scope="sync_accum",
                         cell_seed=600 + k * 100 + b * 10 + A)

    return {
        "repeats": repeats,
        "num_cards": N_CARDS,
        "group_cards": GROUP_CARDS,
        "layers": list(acts.keys()),
        "activation_shapes": {name: list(a.shape) for name, a in acts.items()},
        "records": records,
        "map_seed": MAP_SEED,
    }


def summarize_study_trends(study: Dict) -> Dict:
    """Compact trend summaries used by the dashboard / report."""
    recs = study["records"]

    def find(axis, **kw):
        out = []
        for r in recs:
            if r["axis"] != axis:
                continue
            if all(r.get(k) == v for k, v in kw.items()):
                out.append(r)
        return out

    # Independent, skew k=1: deviation vs b.
    indep_skew_b = sorted(find("batch", k=1, scope="independent"), key=lambda r: r["b"])
    indep_unif_b = sorted(find("batch", k=10, scope="independent"), key=lambda r: r["b"])
    sync_all_skew_b = sorted(find("batch", k=1, scope="sync_all"), key=lambda r: r["b"])
    # Concentration at b=8.
    conc = sorted(find("batch", b=8, scope="independent"), key=lambda r: r["k"])
    # Accumulation at b=8 (k=1 skew).
    accum = []
    for A in (1, 2, 4):
        if A == 1:
            r = next((x for x in recs if x["axis"] == "batch" and x["b"] == 8
                      and x["k"] == 1 and x["scope"] == "independent"), None)
        else:
            r = next((x for x in recs if x["axis"] == "accum" and x["b"] == 8
                      and x["k"] == 1 and x["A"] == A and x["scope"] == "independent"), None)
        if r:
            accum.append({"A": A, "dv": r["dv_mean"], "dmu": r["dmu_mean"]})
    merge_accum = []
    for A in (2, 4):
        r = next((x for x in recs if x["axis"] == "accum" and x["b"] == 8
                  and x["k"] == 1 and x["A"] == A and x["scope"] == "accum_merge"), None)
        if r:
            merge_accum.append({"A": A, "dv": r["dv_mean"], "dmu": r["dmu_mean"]})
    return {
        "indep_skew_vs_b": [{"b": r["b"], "dmu": r["dmu_mean"], "dv": r["dv_mean"]}
                            for r in indep_skew_b],
        "indep_uniform_vs_b": [{"b": r["b"], "dmu": r["dmu_mean"], "dv": r["dv_mean"]}
                               for r in indep_unif_b],
        "sync_all_skew_vs_b": [{"b": r["b"], "dmu": r["dmu_mean"], "dv": r["dv_mean"]}
                               for r in sync_all_skew_b],
        "concentration_at_b8": [{"k": r["k"], "dmu": r["dmu_mean"], "dv": r["dv_mean"]}
                                for r in conc],
        "accum_independent_b8_skew": accum,
        "accum_merge_b8_skew": merge_accum,
    }
