"""Falsification controls for the recorded Arm A audit. CPU and development metadata only.

From main under cpujob, set PYTHONPATH to the 15e36b13b checkout followed
by its src, CASMI_SRC to its src, and run this script by path. The audit
itself selects the donor and permutes the observations. A recording stub
replaces inference. Neither a checkpoint nor the stored spectra are opened.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from casmi.v33 import bilateral_pairformer as pair
from casmi.v33 import joint_forward_pairformer as joint

SEED = 2026 + 5 * 17  # train_joint_v33.py, final epoch of 35964
LIVE_CTX = [0, 19, 20, 21, 22]
SCAN_FIELDS = ("scan_ids", "templates", "scan_raw_mz", "scan_suppressed_mz", "scan_instrument_ids")


class _Recorder:
    """Use the gate's real inputs. Names ll_phys/ll_total below are API slots, never learned scores."""

    training = False

    def __init__(self, bags: Sequence[joint.JointBagSpec], keys: Sequence[Sequence[str]]):
        self.by_owner = {b.owner_id: b for b in bags}
        self.by_scans = {tuple(b.scan_ids): b for b in bags}
        self.keys = {b.owner_id: tuple(k) for b, k in zip(bags, keys, strict=True)}
        if len(self.by_owner) != len(bags) or len(self.by_scans) != len(bags):
            raise ValueError("Ambiguous owner or acquisition")
        for b in bags:
            n = len(b.cand_mc_rows)
            if not b.bag_formula or not 0 <= b.target < n or len(set(self.keys[b.owner_id])) != n:
                raise ValueError("Require unique candidate keys and a labeled formula")
        self.counts = Counter()
        self.auc = defaultdict(list)
        self.clusters = defaultdict(list)

    def eval(self):
        return self

    def _record(self, b: joint.JointBagSpec):
        dst = self.by_owner[b.owner_id]
        src = self.by_scans[tuple(b.scan_ids)]
        if dst is src or src.bag_formula != dst.bag_formula:
            raise ValueError("Invalid swap")
        if any(getattr(b, name) is not getattr(src, name) for name in SCAN_FIELDS):
            raise ValueError("Donor acquisition fields did not travel together")
        if b.target != dst.target or not np.array_equal(b.cand_mc_rows, dst.cand_mc_rows):
            raise ValueError("Destination slate changed")
        x = b.ctx_feat
        if np.any(x[:, 1:12]) or np.any(x[:, 16:18]):
            raise ValueError("Old catalogue priors survived")
        if not np.array_equal(x[:, LIVE_CTX], dst.ctx_feat[:, LIVE_CTX]):
            raise ValueError("Destination generation inputs changed")

        keys = self.keys[dst.owner_id]
        donor = self.keys[src.owner_id]
        other = set(donor)
        common = np.array([k in other for k in keys])
        t = b.target
        self.counts["swaps"] += 1
        self.counts["same_answer"] += int(keys[t] == donor[src.target])
        self.counts["same_slate"] += int(len(keys) == len(other) and common.all())
        self.counts["both_answers_on_both_slates"] += int(common[t] and donor[src.target] in keys)
        self.counts["generated_target"] += int(x[t, 0] > 0.5)

        # No probe reads either target. Donor membership is a diagnostic for
        # selection dependence, not a feature available to the physical head.
        probes = {
            "permuted_ppm": b.cand_phys_extra[:, 0],
            "permuted_isotope": b.cand_phys_extra[:, 1],
            "catalogue": 1.0 - x[:, 0],
            "analog_delta_mass": x[:, 19],
            "brics": x[:, 20],
            "other_route_count": x[:, 21],
            "seed_similarity": x[:, 22],
            "in_donor_slate": common,
        }
        rivals = b.formula_ids == b.formula_ids[t]
        rivals[t] = False
        for group, mask in (("all", rivals), ("same_source", rivals & (x[:, 0] == x[t, 0]))):
            if not mask.any():
                continue
            self.clusters[group].append(b.bag_formula)
            for name, score in probes.items():
                s = score[mask]
                self.auc[group, name].append(
                    (np.count_nonzero(s < score[t]) + 0.5 * np.count_nonzero(s == score[t])) / len(s)
                )
        return probes

    def __call__(self, bags, ms, spectra, *, clear_priors, return_debug, prepacked_all=None):
        if not clear_priors or ms is not None or spectra is not None or prepacked_all is not None:
            raise ValueError("Only the cleared metadata path is supported")
        n = [len(b.cand_mc_rows) for b in bags]
        shape = (len(n), max(n))
        ids = torch.zeros(shape, dtype=torch.long)
        ppm, catalogue = torch.zeros(shape), torch.zeros(shape)
        for i, b in enumerate(bags):
            probes = self._record(b)
            ids[i, : n[i]] = torch.as_tensor(b.formula_ids)
            ppm[i, : n[i]] = torch.as_tensor(probes["permuted_ppm"])
            catalogue[i, : n[i]] = torch.as_tensor(probes["catalogue"])
        return {
            "target": torch.tensor([b.target for b in bags]),
            "cand_valid": torch.arange(max(n))[None, :] < torch.tensor(n)[:, None],
            "same_formula": ids[:, :, None] == ids[:, None, :],
            "ll_phys": ppm,
            "ll_total": catalogue,
        }


def decompose(bags, keys) -> dict:
    recorder = _Recorder(bags, keys)
    audit = joint.audit_joint_same_formula_swap(
        recorder, bags, None, None, n_perms=3, batch_size=2, seed=SEED
    )
    result = {"counts": dict(recorder.counts), "allow_promotion": False}
    for group, formulas in recorder.clusters.items():
        _, groups = np.unique(formulas, return_inverse=True)
        row = {"directed_swaps": len(formulas), "formulas": int(groups.max()) + 1}
        for (g, name), values in recorder.auc.items():
            if g == group:
                row[name] = {
                    "auroc": round(float(np.mean(values)), 4),
                    "ci95": joint._swap_cluster_ci95(values, groups, n_bootstrap=200, seed=SEED + 101),
                }
        result[group] = row
    for slot, name in (("ll_phys", "permuted_ppm"), ("ll_total", "catalogue")):
        if "all" not in result or result["all"][name]["auroc"] != audit[slot]["same_formula_auroc"]:
            raise ValueError("No common support or disagreement with the recorded gate")
    return result


def development() -> dict:
    from scripts.v33.verify_blind_split import ARM_A_SHA256, _check_hash, _check_shards

    _check_hash(Path(joint.__file__), "b2fa504511ecdb0b7b457c413f582502d8629de014ed3b79bbb1fcb5c0a71991")
    _check_hash(Path(pair.__file__), "9f27863324c0868995b16f2e6b88cc100aa99b430a2099bed61742fd856f2023")
    from scripts.v33.eval_joint_v33_panel import load_bags_and_meta, validate_panel_bags

    root = Path("data/tmp/v33_blind_20261211")
    manifest = root / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, json.loads(manifest.read_bytes())["dev_sha256"], "development")
    bags, meta = load_bags_and_meta(shards)
    validate_panel_bags(bags, meta, k_cap=128)
    if len(bags) != 2951:
        raise ValueError("Changed development roster")
    report = decompose(bags, [m["metric_keys"] for m in meta])
    if (report["all"]["directed_swaps"], report["all"]["formulas"]) != (3696, 491):
        raise ValueError("Unexpected swap coverage")
    return report


if __name__ == "__main__":
    from casmi.usage import process

    print(json.dumps(dict(development(), usage=process()), indent=2, allow_nan=False))
