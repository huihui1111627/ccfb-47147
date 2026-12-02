"""Communication-volume and per-step time model for BN-statistics sync.

Only *statistics* traffic is modelled here.  The gradient all-reduce that every
data-parallel mode performs is common to all strategies and is reported separately
as context.  Statistic vectors are packed as (mean, var) per channel (or
equivalently (sum, sum-of-squares)); each is one float32 per channel per
statistic.

Ring-allreduce accounting
------------------------
For a ring over ``n`` ranks reducing a vector of ``K`` float32 elements:
  * total bytes transferred over all links  = 2*(n-1)*K*4
  * bytes sent by one rank                  = 2*(n-1)/n * K*4
  * modelled time                           = 2*(n-1)*latency + bytes_per_rank / BW
The critical-path time of one optimizer step sums the ring time of every BN
layer's sync rounds (layers are sequential in the forward); syncs inside
different card-groups of ``sync_group`` run in parallel, so one micro-step
costs one ring of size ``group_cards`` (not the sum over groups).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .engine import SimConfig

# Channel widths of SmallCNN's four BN layers.
BN_CHANNELS = (16, 32, 64, 128)
BYTES_PER_FLOAT = 4
STATS_PER_CHANNEL = 2  # mean + variance


@dataclass
class Interconnect:
    key: str
    label: str
    bandwidth_GBs: float   # per-link / per-rank effective bandwidth
    latency_s: float       # per ring hop / launch latency

    @property
    def bandwidth_Bs(self) -> float:
        return self.bandwidth_GBs * 1e9


INTERCONNECTS: Dict[str, Interconnect] = {
    "nvlink": Interconnect("nvlink", "NVLink / 高带宽互联 (~40 GB/s)", 40.0, 5e-6),
    "pcie": Interconnect("pcie", "PCIe Gen4 x16 (~12 GB/s 有效)", 12.0, 2e-5),
    "eth100g": Interconnect("eth100g", "100GbE (~12.5 GB/s)", 12.5, 2e-5),
    "eth25g": Interconnect("eth25g", "25GbE (~3.1 GB/s)", 3.1, 5e-5),
}


def stats_vector_elements(channels: int) -> int:
    return STATS_PER_CHANNEL * channels


def payload_bytes_per_round(channels: int) -> int:
    """Logical statistic payload size of one layer's sync round."""
    return stats_vector_elements(channels) * BYTES_PER_FLOAT


def ring_total_wire_bytes(k_elements: int, n_ranks: int) -> int:
    """Total bytes put on the wire across all ring links for one allreduce."""
    if n_ranks <= 1:
        return 0
    return int(2 * (n_ranks - 1) * k_elements * BYTES_PER_FLOAT)


def ring_per_rank_bytes(k_elements: int, n_ranks: int) -> float:
    if n_ranks <= 1:
        return 0.0
    return 2.0 * (n_ranks - 1) / n_ranks * k_elements * BYTES_PER_FLOAT


def ring_round_time_s(k_elements: int, n_ranks: int, ic: Interconnect) -> float:
    """Roofline + latency model for one ring allreduce."""
    if n_ranks <= 1:
        return 0.0
    transfer = ring_per_rank_bytes(k_elements, n_ranks) / ic.bandwidth_Bs
    latency = 2.0 * (n_ranks - 1) * ic.latency_s
    return transfer + latency


def rounds_per_step_per_layer(cfg: SimConfig) -> List[int]:
    """Number of statistics sync rounds per optimizer step for each BN layer.

    All BN layers have the same round count (channel counts only change bytes).
    """
    A = cfg.accum_steps
    n_layers = len(BN_CHANNELS)
    if cfg.mode in ("independent", "accum_merge", "single"):
        return [0] * n_layers
    if cfg.mode == "sync_all":
        return [A] * n_layers            # one all-card sync per accumulation micro
    if cfg.mode == "sync_group":
        return [A] * n_layers            # one ring per card-group per micro (parallel)
    if cfg.mode == "sync_accum":
        return [1] * n_layers            # merged stats synced once per optimizer step
    raise ValueError(cfg.mode)


def ring_ranks_for_mode(cfg: SimConfig) -> List[int]:
    """Ring size (ranks per sync ring) for each BN layer."""
    n_layers = len(BN_CHANNELS)
    if cfg.mode == "sync_group":
        return [cfg.group_cards] * n_layers
    if cfg.mode in ("sync_all", "sync_accum"):
        return [cfg.num_cards] * n_layers
    return [1] * n_layers


def comm_analysis(cfg: SimConfig, steps: int,
                  interconnect_key: str = "pcie") -> Dict:
    """Full communication / time accounting for one simulated run."""
    ic = INTERCONNECTS[interconnect_key]
    rounds = rounds_per_step_per_layer(cfg)
    ranks = ring_ranks_for_mode(cfg)

    per_layer = []
    total_payload_bytes = 0      # logical statistic payload (per round, per layer)
    total_wire_bytes = 0         # ring wire bytes summed over all groups/rounds/steps
    sync_rounds_total = 0
    comm_time_per_step_s = 0.0   # critical path per optimizer step
    for li, C in enumerate(BN_CHANNELS):
        k_elems = stats_vector_elements(C)
        payload = payload_bytes_per_round(C)
        r = rounds[li]
        n_ranks = ranks[li]
        # Number of parallel rings per round (sync_group has N/K groups).
        n_rings = (cfg.num_cards // cfg.group_cards) if cfg.mode == "sync_group" else 1
        wire_one_round = ring_total_wire_bytes(k_elems, n_ranks) * n_rings
        wire_run = wire_one_round * r * steps
        payload_run = payload * r * steps
        t_round = ring_round_time_s(k_elems, n_ranks, ic)
        t_step_layer = t_round * r  # rounds are sequential within the layer
        per_layer.append({
            "layer": f"bn{li + 1}",
            "channels": C,
            "payload_bytes_per_round": payload,
            "wire_bytes_per_round": int(wire_one_round),
            "rounds_per_step": r,
            "ring_ranks": n_ranks,
            "parallel_rings": n_rings,
            "ring_round_time_ms": t_round * 1e3,
            "comm_time_per_step_ms": t_step_layer * 1e3,
            "wire_bytes_total_run": int(wire_run),
        })
        total_payload_bytes += payload_run
        total_wire_bytes += wire_run
        sync_rounds_total += r * steps
        comm_time_per_step_s += t_step_layer

    # Context: gradient all-reduce traffic of the whole model (all modes do it).
    # ~24k parameters for SmallCNN; count trainable params via a lightweight estimate.
    grad_bytes_per_allreduce = _model_param_bytes()
    grad_wire_per_step = ring_total_wire_bytes(grad_bytes_per_allreduce // BYTES_PER_FLOAT,
                                               cfg.num_cards) if cfg.num_cards > 1 else 0

    return {
        "mode": cfg.mode,
        "num_cards": cfg.num_cards,
        "accum_steps": cfg.accum_steps,
        "interconnect": ic.key,
        "interconnect_label": ic.label,
        "bandwidth_GBs": ic.bandwidth_GBs,
        "stats_payload_bytes_per_step": int(sum(
            payload_bytes_per_round(C) * rounds[li] for li, C in enumerate(BN_CHANNELS))),
        "stats_wire_bytes_per_step": int(sum(
            (ring_total_wire_bytes(stats_vector_elements(C), ranks[li])
             * ((cfg.num_cards // cfg.group_cards) if cfg.mode == "sync_group" else 1)
             * rounds[li])
            for li, C in enumerate(BN_CHANNELS))),
        "stats_payload_bytes_total": int(total_payload_bytes),
        "stats_wire_bytes_total": int(total_wire_bytes),
        "sync_rounds_total": int(sync_rounds_total),
        "comm_time_per_step_ms": float(comm_time_per_step_s * 1e3),
        "gradient_wire_bytes_per_step_context": int(grad_wire_per_step),
        "gradient_payload_bytes_per_step_context": int(grad_bytes_per_allreduce),
        "per_layer": per_layer,
    }


def _model_param_bytes() -> int:
    """Trainable parameter bytes of SmallCNN (kept in sync with model.py).

    Counts conv/fc weights and BN gamma/beta (conv/fc biases are negligible and
    excluded; this is only the gradient-allreduce context estimate).
    """
    shapes = [
        (16, 3, 3, 3), (16,), (16,),          # conv1 + bn1 gamma/beta
        (32, 16, 3, 3), (32,), (32,),         # conv2 + bn2
        (64, 32, 3, 3), (64,), (64,),         # conv3 + bn3
        (128, 64, 3, 3), (128,), (128,),      # conv4 + bn4
        (10, 128), (10,),                     # fc
    ]
    n_params = sum(int(np_prod(s)) for s in shapes)
    return n_params * BYTES_PER_FLOAT


def np_prod(seq) -> int:
    p = 1
    for x in seq:
        p *= int(x)
    return p


def compute_time_model(per_sample_compute_ms: float, cfg: SimConfig,
                        comm: Dict) -> Dict:
    """Per-card per-step time estimate: compute on b*A samples + stats comm.

    ``per_sample_compute_ms`` is the measured fwd+bwd cost of one sample on the
    target CPU (calibrated by :func:`bnlab.experiments.benchmark_compute`).
    """
    samples_per_card_step = cfg.per_card_batch * cfg.accum_steps
    compute_ms = per_sample_compute_ms * samples_per_card_step
    comm_ms = comm["comm_time_per_step_ms"]
    return {
        "per_sample_compute_ms": per_sample_compute_ms,
        "compute_ms_per_card_step": float(compute_ms),
        "stats_comm_ms_per_step": float(comm_ms),
        "total_ms_per_card_step": float(compute_ms + comm_ms),
        "comm_overhead_pct": float(100.0 * comm_ms / max(compute_ms + comm_ms, 1e-12)),
        "speedup_vs_no_sync_comm": float(compute_ms / max(compute_ms + comm_ms, 1e-12)),
    }


def break_even_table(sweep_rows: List[Dict], per_sample_compute_ms: float,
                     interconnect_key: str = "pcie",
                     value_per_ms_pp: float = 0.05) -> Dict:
    """Compare sync vs independent across per-card batch sizes.

    ``sweep_rows``: one dict per (b, partition) with keys
    ``per_card_batch``, ``partition``, ``val_acc_independent``,
    ``val_acc_sync_all``, ``val_acc_sync_group``, ``val_acc_single`` and the
    matching configs (or precomputed comm).

    Decision rule (explicit utility):
        sync is preferred when  d_acc_pp >= value_per_ms_pp * d_time_ms
    where d_time_ms is the extra per-step stats-comm time of sync over
    independent (independent has zero stats comm).  ``value_per_ms_pp`` is the
    accuracy-equivalent value of one extra millisecond per step (default 0.05
    pp/ms -- a deliberately small time penalty for a short CPU simulation).

    We also report the purely quality-driven crossover where the accuracy gain
    drops below ``min_gain_pp``.
    """
    ic = INTERCONNECTS[interconnect_key]
    rows = []
    for r in sweep_rows:
        b = int(r["per_card_batch"])
        cfg_sync = SimConfig(mode="sync_all", num_cards=r.get("num_cards", 8),
                             per_card_batch=b, accum_steps=r.get("accum_steps", 1))
        comm = comm_analysis(cfg_sync, steps=1, interconnect_key=interconnect_key)
        tm = compute_time_model(per_sample_compute_ms, cfg_sync, comm)
        d_time_ms = tm["stats_comm_ms_per_step"]
        d_acc = 100.0 * (r["val_acc_sync_all"] - r["val_acc_independent"])
        d_acc_group = 100.0 * (r.get("val_acc_sync_group", r["val_acc_sync_all"])
                               - r["val_acc_independent"])
        utility_gain = d_acc - value_per_ms_pp * d_time_ms
        rows.append({
            "per_card_batch": b,
            "partition": r["partition"],
            "d_acc_sync_all_pp": float(d_acc),
            "d_acc_sync_group_pp": float(d_acc_group),
            "d_time_ms": float(d_time_ms),
            "compute_ms": tm["compute_ms_per_card_step"],
            "total_ms_sync": tm["total_ms_per_card_step"],
            "comm_overhead_pct": tm["comm_overhead_pct"],
            "utility_gain": float(utility_gain),
            "sync_worth_it_utility": bool(utility_gain > 0),
            "sync_worth_it_quality_0p5pp": bool(d_acc >= 0.5),
            "sync_worth_it_quality_1pp": bool(d_acc >= 1.0),
        })

    def crossover(partition: str, key: str, predicate) -> Optional[int]:
        sub = sorted([x for x in rows if x["partition"] == partition],
                     key=lambda x: x["per_card_batch"])
        threshold = None
        for x in sub:
            if predicate(x):
                threshold = x["per_card_batch"]
            else:
                break
        return threshold

    thresholds = {}
    for part in sorted({x["partition"] for x in rows}):
        thresholds[part] = {
            "quality_0.5pp_below": crossover(
                part, "q05", lambda x: x["sync_worth_it_quality_0p5pp"]),
            "quality_1pp_below": crossover(
                part, "q1", lambda x: x["sync_worth_it_quality_1pp"]),
            "utility_below": crossover(
                part, "u", lambda x: x["sync_worth_it_utility"]),
        }
    return {
        "interconnect": interconnect_key,
        "interconnect_label": ic.label,
        "value_per_ms_pp": value_per_ms_pp,
        "rows": rows,
        "thresholds": thresholds,
    }
