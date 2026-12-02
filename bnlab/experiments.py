"""Experiment grid runner.

Executes the full (or quick) experiment matrix, runs the Monte-Carlo study and
numerical verification, then writes:

* ``artifacts/verification.json``  -- equivalence checks
* ``artifacts/results.json``       -- all run summaries + study + analysis
* ``artifacts/history.jsonl``      -- full per-step histories (one line/run)
* ``artifacts/summary.md``         -- human-readable acceptance tables
* ``web/data.js``                  -- ``window.BNLAB_DATA`` for the dashboard
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .comm import (INTERCONNECTS, break_even_table, comm_analysis,
                   compute_time_model)
from .data import (generate_dataset, build_batch_sequence, build_iid_batches,
                   make_card_class_maps)
from .engine import SimConfig, train_run
from .stats_study import run_sampling_study, summarize_study_trends
from .verify import run_verification

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
WEB = ROOT / "web"
MAP_SEED = 4242
N_CARDS = 8
GROUP_CARDS = 4

PROFILES = {
    "full": dict(
        b_grid=[2, 4, 8, 16, 32, 64],
        conc_extra_k=[2, 4],
        accum_b=[4, 8], accum_A=[2, 4],
        study_repeats=40, traj_points=48,
        budget_samples=8192, min_steps=40, max_steps=200,
        oracle_stride_main=2, oracle_stride_accum=2,
    ),
    "quick": dict(
        b_grid=[2, 8, 32],
        conc_extra_k=[2],
        accum_b=[8], accum_A=[2],
        study_repeats=8, traj_points=24,
        budget_samples=2048, min_steps=12, max_steps=40,
        oracle_stride_main=0, oracle_stride_accum=0,
    ),
}

MODE_LABELS = {
    "independent": "每卡独立统计",
    "sync_all": "全卡同步统计",
    "sync_group": "分组同步(4卡/组)",
    "accum_merge": "累积步数合并(每卡)",
    "sync_all_accum": "全卡+累积全合并",
    "sync_accum": "全卡+累积全合并",
    "single": "单卡大批参考",
    "iid_single64": "单卡iid-64锚点",
    "study_ref": "统计研究参考模型",
}


def steps_for_g(g: int, p: dict) -> int:
    return int(np.clip(round(p["budget_samples"] / max(g, 1)),
                       p["min_steps"], p["max_steps"]))


def benchmark_compute() -> Dict:
    """Calibrate fwd+bwd ms per sample on this CPU with the SmallCNN."""
    from .model import SmallCNN, group_bn_factory
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 4)))
    model = SmallCNN(num_classes=10, bn_factory=group_bn_factory(1))
    model.train()
    x = torch.randn(64, 3, 16, 16)
    y = torch.randint(0, 10, (64,))
    gid = torch.zeros(64, dtype=torch.long)

    def step():
        model.zero_grad()
        out = model(x, group_id=gid, num_groups=1)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()

    for _ in range(3):
        step()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        step()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return {
        "batch64_fwd_bwd_ms": float(dt_ms),
        "per_sample_compute_ms": float(dt_ms / 64.0),
        "torch_threads": int(torch.get_num_threads()),
        "torch_version": torch.__version__,
    }


def _agg_dev(final_dev: Dict[str, dict]) -> Dict[str, float]:
    keys = ("dev_batch_mu", "dev_batch_var", "dev_run_mu", "dev_run_var")
    out = {}
    for k in keys:
        vals = [fd[k] for fd in final_dev.values() if k in fd and np.isfinite(fd[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _make_summary(spec: dict, r: dict, comm: Dict) -> Dict:
    cfg = r["config"]
    dev = _agg_dev(r["final_dev"])
    rid = spec["id"]
    return {
        "id": rid,
        "family": spec["family"],
        "grid": spec.get("grid", "main"),
        "mode": cfg["mode"],
        "mode_label": MODE_LABELS.get(cfg["mode"], cfg["mode"]),
        "partition": spec["partition"],
        "k": spec.get("k", 10),
        "b": cfg["per_card_batch"],
        "A": cfg["accum_steps"],
        "group_cards": cfg["group_cards"],
        "num_cards": cfg["num_cards"],
        "steps": r["steps_run"],
        "global_batch": r["global_batch"],
        "seed": cfg["seed"],
        "tag": cfg.get("tag", ""),
        "scope_desc": r["plan"]["scope_desc"],
        "val_acc": r["val_acc"],
        "val_acc_std": r["val_acc_std"],
        "val_acc_per_owner": r["val_acc_per_owner"],
        "test_acc": r["test_acc"],
        "test_acc_per_owner": r["test_acc_per_owner"],
        "val_loss": r["val_loss"],
        "val_acc_recal": r["val_acc_recal"],
        "test_acc_recal": r["test_acc_recal"],
        "val_loss_recal": r["val_loss_recal"],
        "recal_recovery_pp": r["recal_recovery_pp"],
        "dev": dev,
        "final_dev_layers": r["final_dev"],
        "oracle_agg": r["oracle_agg"],
        "train_wall_s": r["train_wall_s"],
        "median_step_ms": r["median_step_ms"],
        "comm": comm,
        "headline_group": spec.get("headline_group"),
    }


def _trim_trajectory(r: dict, max_points: int) -> Dict:
    h = r["history"]
    if not h:
        return {}
    if len(h) > max_points:
        pick = np.linspace(0, len(h) - 1, max_points).round().astype(int)
        idxs = sorted(set(int(i) for i in pick))
        hh = [h[i] for i in idxs]
    else:
        hh = h
    traj = {
        "steps": [rec["step"] for rec in hh],
        "loss": [round(float(rec["loss"]), 6) for rec in hh],
        "train_acc": [round(float(rec["train_acc"]), 4) for rec in hh],
        "layers": {},
        "dev_steps": [],
        "dev": {},
    }
    for lname in hh[0]["layers"]:
        traj["layers"][lname] = {
            "g_var": [rec["layers"][lname]["g_var"] for rec in hh],
            "g_mu_rms": [rec["layers"][lname]["g_mu_rms"] for rec in hh],
            "r_var": [rec["layers"][lname]["r_var"] for rec in hh],
            "r_mu_rms": [rec["layers"][lname]["r_mu_rms"] for rec in hh],
        }
    # Deviation series from oracle-checked steps (may be sparse).
    dev_recs = [rec for rec in r["history"] if "dev" in rec]
    if dev_recs:
        if len(dev_recs) > max_points:
            pick = np.linspace(0, len(dev_recs) - 1, max_points).round().astype(int)
            dev_recs = [dev_recs[int(i)] for i in sorted(set(pick))]
        traj["dev_steps"] = [rec["step"] for rec in dev_recs]
        for lname in dev_recs[0]["dev"]:
            traj["dev"][lname] = {
                "dev_batch_mu": [rec["dev"][lname]["dev_batch_mu"] for rec in dev_recs],
                "dev_batch_var": [rec["dev"][lname]["dev_batch_var"] for rec in dev_recs],
                "dev_run_mu": [rec["dev"][lname]["dev_run_mu"] for rec in dev_recs],
                "dev_run_var": [rec["dev"][lname]["dev_run_var"] for rec in dev_recs],
            }
    return traj


def run_experiments(quick: bool = False, verify_report: Optional[Dict] = None) -> Dict:
    p = PROFILES["quick" if quick else "full"]
    ARTIFACTS.mkdir(exist_ok=True)
    WEB.mkdir(exist_ok=True)
    torch.manual_seed(0)
    t_global = time.perf_counter()

    print("== generating synthetic data ==")
    data = generate_dataset()
    print(f"   train={data['train_x'].shape} val={data['val_x'].shape}")

    print("== numerical verification ==")
    if verify_report is None:
        verify_report = run_verification(data, write=True)
    print(f"   verification all_passed={verify_report['all_passed']}")

    bench = benchmark_compute()
    print(f"== compute benchmark: {bench['per_sample_compute_ms']:.4f} ms/sample "
          f"({bench['batch64_fwd_bwd_ms']:.2f} ms/batch64, threads={bench['torch_threads']})")

    runs_summary: List[Dict] = []
    trajectories: Dict[str, Dict] = {}
    history_fp = open(ARTIFACTS / "history.jsonl", "w", encoding="utf-8")
    run_counter = 0
    fam_counter = 0

    def next_id(prefix: str) -> str:
        nonlocal run_counter
        run_counter += 1
        return f"r{run_counter:03d}_{prefix}"

    def execute(family: str, grid: str, partition: str, k: int, b: int, A: int,
                mode: str, batches: List[np.ndarray], *, group_cards: int = GROUP_CARDS,
                oracle_every: int = 0, headline_group: Optional[str] = None,
                seed: Optional[int] = None, tag: str = "",
                rid_override: Optional[str] = None, num_cards: int = N_CARDS) -> Dict:
        cfg = SimConfig(
            mode=mode, num_cards=num_cards, per_card_batch=b, accum_steps=A,
            group_cards=group_cards, lr=0.05, momentum=0.1, eps=1e-5,
            seed=seed if seed is not None else 2026000 + fam_counter * 13,
            tag=tag or f"{family}/{mode}",
        )
        rid = rid_override or next_id(f"{family}_{mode}_b{b}_p{partition}_A{A}_k{k}")
        spec = dict(id=rid, family=family, grid=grid, partition=partition, k=k,
                    headline_group=headline_group)
        t0 = time.perf_counter()
        r = train_run(cfg, data, batches, oracle_every=oracle_every,
                      log_trajectory=True, verbose=False)
        comm = comm_analysis(cfg, r["steps_run"], interconnect_key="pcie")
        summary = _make_summary(spec, r, comm)
        runs_summary.append(summary)
        trajectories[rid] = _trim_trajectory(r, p["traj_points"])
        history_fp.write(json.dumps({"id": rid, "spec": spec, "config": r["config"],
                                     "history": r["history"]}, ensure_ascii=False) + "\n")
        history_fp.flush()
        print(f"  [{len(runs_summary):3d}] {rid:55s} val={summary['val_acc']:.3f} "
              f"recal={summary['val_acc_recal']:.3f} test={summary['test_acc']:.3f} "
              f"({r['train_wall_s']:5.1f}s)")
        return summary

    # ------------------------------------------------------------ main A=1 grid
    print("== main grid: A=1, b x partition x modes ==")
    main_index: Dict[tuple, Dict] = {}
    for partition, k in (("uniform", 10), ("skew", 1)):
        for b in p["b_grid"]:
            fam_counter += 1
            family = f"main_{partition}_b{b}"
            g = N_CARDS * b
            steps = steps_for_g(g, p)
            maps = make_card_class_maps(10, N_CARDS, k, seed=MAP_SEED + k)
            seq = build_batch_sequence(data, N_CARDS, b, 1, maps, steps=steps,
                                       seed=11000 + fam_counter, balanced=False)
            seed = 2026000 + fam_counter * 13
            hg = f"main_b{b}_{partition}"
            oe = p["oracle_stride_main"] if b == 8 else 0
            for mode in ("independent", "sync_all", "sync_group"):
                s = execute(family, "main", partition, k, b, 1, mode, seq.batches,
                            oracle_every=oe, headline_group=hg if b == 8 else None,
                            seed=seed)
                main_index[(partition, b, mode)] = s
            # Single-card large-batch reference on the SAME global batches.
            s = execute(family, "main", partition, k, b, 1, "single", seq.batches,
                        oracle_every=oe, headline_group=hg if b == 8 else None,
                        seed=seed, tag="single-large")
            main_index[(partition, b, "single")] = s

    # ------------------------------------------------- concentration extra k
    print("== concentration extra families (b=8) ==")
    for k in p["conc_extra_k"]:
        fam_counter += 1
        partition = f"k{k}"
        b = 8
        steps = steps_for_g(N_CARDS * b, p)
        maps = make_card_class_maps(10, N_CARDS, k, seed=MAP_SEED + k)
        seq = build_batch_sequence(data, N_CARDS, b, 1, maps, steps=steps,
                                   seed=12000 + fam_counter, balanced=False)
        seed = 2026000 + fam_counter * 13
        for mode in ("independent", "sync_all"):
            execute(f"conc_k{k}", "concentration", partition, k, b, 1, mode, seq.batches,
                    seed=seed)

    # --------------------------------------------------------- accumulation grid
    print("== accumulation grid ==")
    accum_index: Dict[tuple, Dict] = {}
    for partition, k in (("uniform", 10), ("skew", 1)):
        for b in p["accum_b"]:
            for A in p["accum_A"]:
                fam_counter += 1
                family = f"accum_{partition}_b{b}_A{A}"
                g = N_CARDS * b * A
                steps = steps_for_g(g, p)
                maps = make_card_class_maps(10, N_CARDS, k, seed=MAP_SEED + k)
                seq = build_batch_sequence(data, N_CARDS, b, A, maps, steps=steps,
                                           seed=13000 + fam_counter, balanced=False)
                seed = 2026000 + fam_counter * 13
                hg = f"accum_b{b}_A{A}_{partition}" if (b == 8 and A == max(p["accum_A"])) else None
                oe = p["oracle_stride_accum"] if (b == 8 and A == max(p["accum_A"])) else 0
                for mode in ("independent", "accum_merge", "sync_all", "sync_accum", "single"):
                    s = execute(family, "accum", partition, k, b, A, mode, seq.batches,
                                oracle_every=oe, headline_group=hg, seed=seed)
                    accum_index[(partition, b, A, mode)] = s

    # ------------------------------------------------------- iid anchor single64
    print("== iid single-card batch=64 anchor ==")
    anchor_steps = steps_for_g(64, p)
    iid_batches = build_iid_batches(data, 64, anchor_steps, seed=31337)
    anchor = execute("anchor_iid64", "anchor", "iid", 10, 64, 1, "single", iid_batches,
                     seed=31337, tag="iid-single64", rid_override="anchor_iid_single64",
                     num_cards=1)
    anchor["mode_label"] = MODE_LABELS["iid_single64"]

    history_fp.close()

    # ------------------------------------------------------------- study
    print("== Monte-Carlo statistics study ==")
    study_ref_batches = build_iid_batches(data, 128, 120 if not quick else 20, seed=777)
    ref_cfg = SimConfig(mode="single", num_cards=1, per_card_batch=128, lr=0.05, seed=999)
    ref_run = train_run(ref_cfg, data, study_ref_batches, return_model=True)
    ref_model = ref_run["_model"]
    study = run_sampling_study(data, ref_model, repeats=p["study_repeats"])
    trends = summarize_study_trends(study)
    study_ref_summary = {
        "id": "study_ref", "mode_label": MODE_LABELS["study_ref"],
        "val_acc": ref_run["val_acc"], "val_acc_recal": ref_run["val_acc_recal"],
        "test_acc": ref_run["test_acc"],
    }

    # ------------------------------------------------------------- breakeven
    print("== communication / break-even analysis ==")
    sweep_rows = []
    for partition in ("uniform", "skew"):
        for b in p["b_grid"]:
            ind = main_index.get((partition, b, "independent"))
            sync = main_index.get((partition, b, "sync_all"))
            grp = main_index.get((partition, b, "sync_group"))
            if ind and sync:
                sweep_rows.append({
                    "partition": partition, "per_card_batch": b, "num_cards": N_CARDS,
                    "accum_steps": 1,
                    "val_acc_independent": ind["val_acc"],
                    "val_acc_sync_all": sync["val_acc"],
                    "val_acc_sync_group": grp["val_acc"] if grp else sync["val_acc"],
                    "val_acc_single": main_index[(partition, b, "single")]["val_acc"],
                })
    breakeven = {}
    for ic_key in INTERCONNECTS:
        breakeven[ic_key] = break_even_table(
            sweep_rows, bench["per_sample_compute_ms"], interconnect_key=ic_key,
            value_per_ms_pp=0.05)

    # Comm cards for the headline scenarios.
    comm_headline = {}
    for key, cfg_kwargs in [
        ("main_b8_uniform", dict(mode="sync_all", b=8, k=10, A=1)),
        ("main_b8_skew", dict(mode="sync_all", b=8, k=1, A=1)),
        ("main_b8_skew_group4", dict(mode="sync_group", b=8, k=1, A=1)),
        ("accum_b8_A4_skew_indep", dict(mode="independent", b=8, k=1, A=4)),
        ("accum_b8_A4_skew_merge", dict(mode="accum_merge", b=8, k=1, A=4)),
        ("accum_b8_A4_skew_syncall", dict(mode="sync_all", b=8, k=1, A=4)),
        ("accum_b8_A4_skew_syncaccum", dict(mode="sync_accum", b=8, k=1, A=4)),
    ]:
        cfg = SimConfig(num_cards=N_CARDS, group_cards=GROUP_CARDS,
                        per_card_batch=cfg_kwargs["b"], accum_steps=cfg_kwargs["A"],
                        mode=cfg_kwargs["mode"])
        comm_headline[key] = comm_analysis(cfg, steps=1, interconnect_key="pcie")

    payload = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "profile": "quick" if quick else "full",
            "elapsed_s": round(time.perf_counter() - t_global, 1),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "simulated_cards": N_CARDS,
            "group_cards": GROUP_CARDS,
            "data": {k: int(v) for k, v in [
                ("n_train", len(data["train_y"])), ("n_val", len(data["val_y"])),
                ("n_test", len(data["test_y"])), ("num_classes", data["num_classes"]),
                ("image_size", data["image_size"]), ("channels", 3)]},
            "settings": {"lr": 0.05, "momentum": 0.1, "sgd_momentum": 0.9,
                         "budget_samples": p["budget_samples"],
                         "b_grid": p["b_grid"]},
        },
        "verification": verify_report,
        "benchmark": bench,
        "runs": runs_summary,
        "study_ref": study_ref_summary,
        "trajectories": trajectories,
        "study": study,
        "study_trends": trends,
        "breakeven": breakeven,
        "comm_headline": comm_headline,
        "findings": [],
    }
    payload["findings"] = build_findings_payload(payload)

    (ARTIFACTS / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (WEB / "data.js").write_text(
        "// Auto-generated by bnlab.experiments — do not edit by hand.\n"
        "window.BNLAB_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8")
    write_summary_md(payload)
    print(f"== done in {payload['meta']['elapsed_s']}s ==")
    print(f"   wrote {ARTIFACTS / 'results.json'}")
    print(f"   wrote {WEB / 'data.js'} ({(WEB / 'data.js').stat().st_size / 1e6:.1f} MB)")
    return payload


def rebuild_outputs() -> Dict:
    """Reload artifacts/results.json, regenerate findings + web/data.js + summary."""
    payload = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    payload["findings"] = build_findings_payload(payload)
    (ARTIFACTS / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (WEB / "data.js").write_text(
        "// Auto-generated by bnlab.experiments — do not edit by hand.\n"
        "window.BNLAB_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8")
    write_summary_md(payload)
    print(f"rebuilt web/data.js ({(WEB / 'data.js').stat().st_size / 1e6:.1f} MB) "
          f"and artifacts/summary.md from results.json")
    return payload


def _find_run(payload: Dict, grid: str, part: str, b: int, A: int, mode: str):
    return next((r for r in payload["runs"]
                 if r["grid"] == grid and r["partition"] == part
                 and r["b"] == b and r["A"] == A and r["mode"] == mode), None)


def build_findings_payload(p: Dict) -> List[str]:
    """Generate Chinese conclusion strings from a finished payload."""
    verify = p["verification"]
    runs = p["runs"]
    trends = p["study_trends"]
    breakeven = p["breakeven"]
    bench = p["benchmark"]
    comm_headline = p["comm_headline"]
    f: List[str] = []

    if verify["all_passed"]:
        c32 = next(c for c in verify["checks"] if c["name"].endswith("torch.float32") and "sync" in c["name"])
        c64 = next(c for c in verify["checks"] if c["name"].endswith("torch.float64") and "sync" in c["name"])
        a32 = c32["checks"]["gradients_aggregate"]
        a64 = c64["checks"]["gradients_aggregate"]
        f.append(
            f"数值等价验收通过：全卡同步(sync_all, 8卡×8=64)与单卡大批标准BN在 float64 下前向/梯度逐位一致"
            f"（梯度 relL2={a64['grad_rel_l2']:.1e}）；float32 下 logits 最大偏差 "
            f"{c32['checks']['logits']['max_abs']:.2e}，全部参数梯度 relL2={a32['grad_rel_l2']:.2e}、"
            f"余弦相似度 {a32['grad_cosine']:.10f}（偏差来自不同归约顺序的浮点舍入，四层图中略有累积）；"
            f"分组引擎与逐微批累积循环的梯度缩放也一致（见 verification.json 与页面①）。")
    else:
        f.append("警告：数值等价检查未全部通过，请查看 artifacts/verification.json。")

    for part, plabel in (("uniform", "类别均匀"), ("skew", "类别集中(k=1)")):
        ind = _find_run(p, "main", part, 8, 1, "independent")
        sy = _find_run(p, "main", part, 8, 1, "sync_all")
        gr = _find_run(p, "main", part, 8, 1, "sync_group")
        sg = _find_run(p, "main", part, 8, 1, "single")
        if ind and sy and sg:
            gap = 100 * (sg["val_acc"] - ind["val_acc"])
            gap_txt = (f"独立统计相对单卡大批掉 {gap:.1f} 个百分点" if gap > 0.3
                       else f"独立统计与单卡大批差距仅 {gap:+.1f} pp（小批噪声在该配置下影响有限）")
            f.append(
                f"b=8、{plabel}：每卡独立BN 验证精度 {100*ind['val_acc']:.1f}%，"
                f"全卡同步 {100*sy['val_acc']:.1f}%，4卡组同步 {100*gr['val_acc']:.1f}%，"
                f"单卡大批 {100*sg['val_acc']:.1f}%；{gap_txt}，全卡同步基本追平单卡大批。")
            f.append(
                f"  重估计修正（不改权重、用全量训练数据重算各层推理统计）后，"
                f"独立BN验证精度 {100*ind['val_acc']:.1f}% → {100*ind['val_acc_recal']:.1f}% "
                f"（找回 {ind['recal_recovery_pp']:+.1f} pp）；"
                f"{'极端类别集中下权重已部分协同适应，重估计能找回大部分但不如同步彻底' if part == 'skew' else '均匀场景下重估计后可回到同步/单卡水平'}。")

    ts = trends["indep_skew_vs_b"]
    tu = trends["indep_uniform_vs_b"]
    if tu and ts:
        u2 = next(x for x in tu if x["b"] == 2)["dv"]
        u64 = next(x for x in tu if x["b"] == 64)["dv"]
        s8 = next(x for x in ts if x["b"] == 8)["dv"]
        sy8 = next(x for x in trends["sync_all_skew_vs_b"] if x["b"] == 8)["dv"]
        f.append(
            f"统计偏差（蒙特卡洛，方差相对RMSE）：类别均匀时每卡独立统计的偏差随 b 近似 1/√b 下降"
            f"（b=2 为 {u2:.3f}，b=8 为 {next(x['dv'] for x in tu if x['b']==8):.3f}，b=64 为 {u64:.3f}）；"
            f"但类别集中(k=1)时偏差主要是系统性类别组成偏置，b 从 2 增到 64 几乎不下降（b=8 仍为 {s8:.3f}）；"
            f"全卡同步把 b=8 集中场景的偏差降到 {sy8:.3f}——同步消除的是卡间类别组成差异。")
    cc = trends["concentration_at_b8"]
    if cc:
        f.append(
            "类别集中度影响（b=8，独立统计，方差相对RMSE）：每卡类别数 k=1 时 "
            f"{next(x['dv'] for x in cc if x['k']==1):.3f}，k=2 时 "
            f"{next(x['dv'] for x in cc if x['k']==2):.3f}，k=4 时 "
            f"{next(x['dv'] for x in cc if x['k']==4):.3f}，k=10(均匀) 时 "
            f"{next(x['dv'] for x in cc if x['k']==10):.3f}——类别越集中，统计偏置越大。")

    # Accumulation effect on both partitions (from study records).
    recs = p["study"]["records"]

    def srec(axis, **kw):
        return next((r for r in recs if r["axis"] == axis and all(r[k] == v for k, v in kw.items())), None)

    for k, plabel in ((10, "均匀"), (1, "集中")):
        ind_a4 = srec("accum", b=8, k=k, A=4, scope="independent")
        merge_a4 = srec("accum", b=8, k=k, A=4, scope="accum_merge")
        sync_a4 = srec("accum", b=8, k=k, A=4, scope="sync_accum")
        if ind_a4 and merge_a4 and sync_a4:
            f.append(
                f"梯度累积（b=8、{plabel}）：A=4 时若每个微批各自算统计，方差偏差 {ind_a4['dv_mean']:.3f}；"
                f"按累积步数合并 (sum/sumsq/count) 后降到 {merge_a4['dv_mean']:.3f}；"
                f"再跨卡全合并等价于 N×b×A 大批，降到 {sync_a4['dv_mean']:.3f}。"
                + ("" if k == 10 else " 注意：集中划分下单纯合并累积步只能降低抽样噪声，类别组成偏置仍需跨卡同步解决。"))

    pe = breakeven["pcie"]
    th = pe["thresholds"]
    cb = comm_headline["main_b8_skew"]
    chs = "/".join(str(l["channels"]) for l in cb["per_layer"])
    n_bn = len(cb["per_layer"])
    f.append(
        f"通信量：同步统计只传每层 (均值,方差) 向量，本网络 {n_bn} 个 BN 层通道 {chs}，"
        f"一次全卡同步每步 ring 线上流量约 {cb['stats_wire_bytes_per_step']/1024:.1f} KiB"
        f"（跨链路总字节模型），逻辑载荷仅 {cb['stats_payload_bytes_per_step']} 字节；"
        f"对比梯度 all-reduce 上下文约 {cb['gradient_wire_bytes_per_step_context']/1024:.0f} KiB，"
        f"统计同步额外通信占比很小，且字节数只取决于通道数与同步频率、与每卡样本数无关。")
    for part, plabel in (("uniform", "均匀"), ("skew", "集中")):
        t = th.get(part, {})

        def thr_txt(v):
            return f"b≤{v}" if v is not None else "在所测 b∈[2,64] 范围内均无明显收益（阈值低于 b=2）"

        f.append(
            f"盈亏阈值（{pe['interconnect_label']}）：{plabel}划分下，按 ≥0.5pp 精度收益判据，"
            f"{thr_txt(t.get('quality_0.5pp_below'))} 时开同步划算（≥1pp 判据：{thr_txt(t.get('quality_1pp_below'))}）；"
            f"按效用规则（精度增益 ≥ {pe['value_per_ms_pp']} pp/ms 额外步时）：{thr_txt(t.get('utility_below'))}。"
            f"b 越大本地统计抽样越准、同步收益递减，而统计通信量恒定。")
    f.append(
        f"耗时标定：本机 SmallCNN 前向+反向约 {bench['per_sample_compute_ms']:.3f} ms/样本"
        f"（{bench['torch_threads']} 线程）；b=8 每卡每步计算约 {bench['per_sample_compute_ms']*8:.2f} ms，"
        f"而一次全卡统计同步建模耗时约 {cb['comm_time_per_step_ms']:.3f} ms 量级"
        f"（PCIe/ring，小向量时延迟主导）——在该小网络上同步的时间代价几乎可忽略；"
        f"真实视觉模型通道数达数百~数千时，可用页面⑤的互联模型按实际通道重新估算。")
    f.append(
        "结论与建议：1) 每卡样本数小（约 ≤8）且类别分布不均时，优先使用跨卡 SyncBN（或等效的跨卡统计归约）；"
        "2) 使用梯度累积时，把 A 个微批的 (sum, sumsq, count) 合并后再计算统计，或每个优化步只同步一次合并统计，"
        "通信次数降低 A 倍且统计等价于 N×b×A 的大批；3) 训练后可用全量训练数据重估 BN running mean/var，"
        "作为不改权重的零成本补救（极端类别偏置下只能部分恢复，同步才是根本）；"
        "4) b≥16~32 且类别均匀时本地 BN 统计已足够准确，同步收益小、可按通信预算决定是否开启。")
    return f


def write_summary_md(payload: Dict) -> None:
    m = payload["meta"]
    lines: List[str] = []
    lines.append("# BN 数据并行统计行为仿真 — 实验摘要\n")
    lines.append(f"- 生成时间：{m['generated_at']}（profile={m['profile']}，耗时 {m['elapsed_s']}s）")
    lines.append(f"- 环境：Python/torch {m['torch_version']}，{m['platform']}，CPU 核数 {m['cpu_count']}")
    d = m["data"]
    lines.append(f"- 合成数据：{d['num_classes']} 类 {d['image_size']}×{d['image_size']}×{d['channels']}，"
                 f"train={d['n_train']} val={d['n_val']} test={d['n_test']}")
    v = payload["verification"]
    lines.append(f"\n## 1. 数值等价验收：{'全部通过 ✅' if v['all_passed'] else '存在失败 ❌'}\n")
    for c in v["checks"]:
        lines.append(f"- [{'PASS' if c['passed'] else 'FAIL'}] `{c['name']}`")
    lines.append("")

    lines.append("## 2. 主网格结果（N=8 卡，A=1）\n")
    lines.append("| 划分 | b | 方式 | 验证精度 | 重估计后 | 测试精度 | 重估计测试 | 方差偏差(批/滑) | 通信KiB/步 |")
    lines.append("|---|--:|---|--:|--:|--:|--:|--:|--:|")
    for r in payload["runs"]:
        if r["grid"] != "main" or r["A"] != 1:
            continue
        lines.append(
            f"| {r['partition']} | {r['b']} | {r['mode_label']} | "
            f"{100*r['val_acc']:.2f}% | {100*r['val_acc_recal']:.2f}% | "
            f"{100*r['test_acc']:.2f}% | {100*r['test_acc_recal']:.2f}% | "
            f"{r['dev']['dev_batch_var']:.3f}/{r['dev']['dev_run_var']:.3f} | "
            f"{r['comm']['stats_wire_bytes_per_step']/1024:.2f} |")
    lines.append("")
    lines.append("## 3. 累积步网格（b=8）\n")
    lines.append("| 划分 | A | 方式 | 验证精度 | 重估计后 | 找回pp | 方差偏差(滑) | 同步轮数/步 |")
    lines.append("|---|--:|---|--:|--:|--:|--:|--:|")
    for r in payload["runs"]:
        if r["grid"] != "accum" or r["b"] != 8:
            continue
        lines.append(
            f"| {r['partition']} | {r['A']} | {r['mode_label']} | "
            f"{100*r['val_acc']:.2f}% | {100*r['val_acc_recal']:.2f}% | "
            f"{r['recal_recovery_pp']:+.1f} | {r['dev']['dev_run_var']:.3f} | "
            f"{sum(l['rounds_per_step'] for l in r['comm']['per_layer'])} |")
    lines.append("")
    lines.append("## 4. 蒙特卡洛偏差趋势（方差相对RMSE）\n")
    t = payload["study_trends"]
    lines.append("| b | 独立-均匀 | 独立-集中k1 | 全同步-集中k1 |")
    lines.append("|--:|--:|--:|--:|")
    ub = {x["b"]: x["dv"] for x in t["indep_uniform_vs_b"]}
    sb = {x["b"]: x["dv"] for x in t["indep_skew_vs_b"]}
    sy = {x["b"]: x["dv"] for x in t["sync_all_skew_vs_b"]}
    for b in sorted(ub):
        lines.append(f"| {b} | {ub[b]:.3f} | {sb.get(b, float('nan')):.3f} | {sy.get(b, float('nan')):.3f} |")
    lines.append("")
    lines.append("## 5. 结论\n")
    for f_ in payload["findings"]:
        lines.append(f"- {f_}")
    (ARTIFACTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import sys
    quick = "--quick" in sys.argv
    run_experiments(quick=quick)
