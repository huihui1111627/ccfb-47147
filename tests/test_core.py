"""Fast core tests for the BN-Lab simulator.

Run from the workspace root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import torch
import torch.nn as nn

from bnlab.bn import GroupBatchNorm2d, compute_group_stats
from bnlab.comm import BN_CHANNELS, comm_analysis, ring_total_wire_bytes
from bnlab.data import generate_dataset, make_card_class_maps
from bnlab.engine import SimConfig, build_plan
from bnlab.model import SmallCNN, copy_model_parameters, group_bn_factory, standard_bn_factory
from bnlab.verify import check_accumulation_vs_microloop, check_sync_vs_single


class TestPlans(unittest.TestCase):
    def _gid_counts(self, cfg):
        plan = build_plan(cfg)
        gid = plan.group_id.numpy()
        return plan, gid

    def test_independent_groups(self):
        cfg = SimConfig(mode="independent", num_cards=8, per_card_batch=8, accum_steps=1)
        plan, gid = self._gid_counts(cfg)
        self.assertEqual(plan.num_groups, 8)
        self.assertEqual(plan.num_owners, 8)
        for g in range(8):
            self.assertEqual((gid == g).sum(), 8)

    def test_independent_accum_groups(self):
        cfg = SimConfig(mode="independent", num_cards=2, per_card_batch=4, accum_steps=4)
        plan, gid = self._gid_counts(cfg)
        self.assertEqual(plan.num_groups, 8)  # N*A micro groups
        self.assertEqual(plan.num_owners, 2)
        for g in range(8):
            self.assertEqual((gid == g).sum(), 4)
        # owner mapping: groups ordered card-major -> owner = group // A
        self.assertEqual(plan.owner_of_group, [0, 0, 0, 0, 1, 1, 1, 1])

    def test_sync_all(self):
        cfg = SimConfig(mode="sync_all", num_cards=8, per_card_batch=8, accum_steps=2)
        plan, gid = self._gid_counts(cfg)
        self.assertEqual(plan.num_groups, 2)       # one sync per micro-step
        self.assertEqual(plan.num_owners, 1)
        for g in range(2):
            self.assertEqual((gid == g).sum(), 64)  # N*b

    def test_sync_group(self):
        cfg = SimConfig(mode="sync_group", num_cards=8, per_card_batch=8,
                        accum_steps=1, group_cards=4)
        plan, gid = self._gid_counts(cfg)
        self.assertEqual(plan.num_groups, 2)
        self.assertEqual(plan.num_owners, 2)
        for g in range(2):
            self.assertEqual((gid == g).sum(), 32)  # K*b

    def test_accum_merge(self):
        cfg = SimConfig(mode="accum_merge", num_cards=8, per_card_batch=8, accum_steps=4)
        plan, gid = self._gid_counts(cfg)
        self.assertEqual(plan.num_groups, 8)
        for g in range(8):
            self.assertEqual((gid == g).sum(), 32)  # b*A

    def test_sync_accum_and_single_one_group(self):
        for mode in ("sync_accum", "single"):
            cfg = SimConfig(mode=mode, num_cards=8, per_card_batch=8, accum_steps=4)
            plan, gid = self._gid_counts(cfg)
            self.assertEqual(plan.num_groups, 1)
            self.assertEqual(len(gid), 256)
            self.assertTrue((gid == 0).all())

    def test_bad_group_size(self):
        with self.assertRaises(ValueError):
            build_plan(SimConfig(mode="sync_group", num_cards=8, group_cards=3))


class TestGroupBNMath(unittest.TestCase):
    def test_single_group_matches_vanilla(self):
        torch.manual_seed(0)
        x0 = torch.randn(24, 8, 6, 6)
        g = GroupBatchNorm2d(8)
        r = nn.BatchNorm2d(8)
        with torch.no_grad():
            g.weight.copy_(r.weight)
            g.bias.copy_(r.bias)
        xg = x0.clone().requires_grad_(True)
        xr = x0.clone().requires_grad_(True)
        yg = g(xg, group_id=torch.zeros(24, dtype=torch.long), num_groups=1)
        yr = r(xr)
        self.assertTrue(torch.allclose(yg, yr, atol=1e-5, rtol=1e-4))
        go = torch.randn_like(yg)
        yg.backward(go)
        yr.backward(go)
        # Input gradients agree to float32 rounding scale.
        self.assertLess((xg.grad - xr.grad).abs().max().item(), 1e-4)
        self.assertLess((g.weight.grad - r.weight.grad).abs().max().item(), 1e-5)
        self.assertLess((g.bias.grad - r.bias.grad).abs().max().item(), 1e-5)

    def test_group_stats_manual(self):
        x = torch.randn(4, 2, 2, 2)
        gid = torch.tensor([0, 0, 1, 1])
        mean, var, counts = compute_group_stats(x, gid, 2)
        for g, idxs in enumerate([[0, 1], [2, 3]]):
            xg = x[idxs]
            self.assertTrue(torch.allclose(mean[g], xg.mean(dim=(0, 2, 3)), atol=1e-6))
            self.assertTrue(torch.allclose(var[g], xg.var(dim=(0, 2, 3), unbiased=False), atol=1e-5))
        self.assertEqual(counts.tolist(), [2, 2])


class TestData(unittest.TestCase):
    def test_dataset_and_maps(self):
        data = generate_dataset(n_train_per_class=32, n_val_per_class=8,
                                n_test_per_class=8, seed=1)
        self.assertEqual(data["train_x"].shape, (320, 3, 16, 16))
        self.assertEqual(len(np.unique(data["train_y"])), 10)
        # every class covered by at least one card for every k; cards may hold
        # ceil(C/N) classes from the coverage round-robin even when k is small.
        for k in (1, 2, 4, 10):
            maps = make_card_class_maps(10, 8, k, seed=7)
            covered = {c for m in maps for c in m}
            self.assertEqual(covered, set(range(10)))
            cap = max(k, int(np.ceil(10 / 8)))
            for m in maps:
                self.assertLessEqual(len(m), cap)
        maps = make_card_class_maps(10, 8, 10, seed=7)
        self.assertTrue(all(len(m) == 10 for m in maps))


class TestComm(unittest.TestCase):
    def test_ring_bytes_scaling(self):
        self.assertEqual(ring_total_wire_bytes(128, 8), 2 * 7 * 128 * 4)
        self.assertEqual(ring_total_wire_bytes(128, 1), 0)

    def test_comm_rounds(self):
        cfg = SimConfig(mode="sync_all", num_cards=8, per_card_batch=8, accum_steps=4)
        c = comm_analysis(cfg, steps=10, interconnect_key="pcie")
        self.assertEqual(c["sync_rounds_total"], len(BN_CHANNELS) * 4 * 10)
        cfg2 = SimConfig(mode="independent", num_cards=8)
        c2 = comm_analysis(cfg2, steps=10)
        self.assertEqual(c2["stats_wire_bytes_per_step"], 0)
        # payload independent of b
        c_b2 = comm_analysis(SimConfig(mode="sync_all", per_card_batch=2), steps=1)
        c_b64 = comm_analysis(SimConfig(mode="sync_all", per_card_batch=64), steps=1)
        self.assertEqual(c_b2["stats_payload_bytes_per_step"],
                         c_b64["stats_payload_bytes_per_step"])


class TestOracleStash(unittest.TestCase):
    def test_oracle_pass_restores_step_batch_stash(self):
        from bnlab.engine import oracle_population_stats
        torch.manual_seed(0)
        model = SmallCNN(num_classes=10, bn_factory=group_bn_factory(1))
        model.train()
        x = torch.randn(8, 3, 16, 16)
        model(x, group_id=torch.zeros(8, dtype=torch.long), num_groups=1)
        before = {n: (bn.group_mean.clone(), bn.group_var.clone())
                  for n, bn in model.group_bn_layers()}
        oracle_population_stats(model, np.random.randn(32, 3, 16, 16).astype(np.float32))
        for n, bn in model.group_bn_layers():
            self.assertTrue(torch.allclose(bn.group_mean, before[n][0], atol=1e-7), n)
            self.assertTrue(torch.allclose(bn.group_var, before[n][1], atol=1e-6), n)


class TestEquivalenceEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_dataset(n_train_per_class=64, n_val_per_class=16,
                                    n_test_per_class=16, seed=3)

    def test_sync_vs_single(self):
        rep = check_sync_vs_single(self.data, torch.float32)
        self.assertTrue(rep["passed"], msg=str(rep["checks"]))

    def test_accumulation_vs_microloop(self):
        rep = check_accumulation_vs_microloop(self.data)
        self.assertTrue(rep["passed"], msg=str(rep))


if __name__ == "__main__":
    unittest.main(verbosity=2)
