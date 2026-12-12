"""Count observed support and attention dimensions on fold-1 training scans only.

Run via python -m scripts.v33.profile_measured_first under cpujob. No model
weights, candidate scores, raw test spectra or identity metrics are involved.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

import numpy as np

from casmi.usage import process
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.joint_forward_pairformer import JointForwardPairformerConfig, _select_bag_obs_peaks
from scripts.v33 import profile_live as profile
from scripts.v33.profile_weak_ions import POSITIONS


def measure(bag, spectra, fixed, pc):
    """Count exact selected coordinates, weighing losses on the untruncated scan axis."""
    if bag.fold_id != 1:
        raise ValueError("Expected only training fold 1")
    scans = np.asarray(bag.scan_ids[: fixed.max_scans_per_bag], dtype=np.int64)
    packed = int((spectra.off[scans + 1] - spectra.off[scans]).sum())

    def select(limit):
        return _select_bag_obs_peaks(
            bag,
            spectra,
            scans,
            max_obs_peaks=limit,
            separate_precursor_peak=fixed.separate_precursor_peak,
            precursor_ppm_tol=fixed.precursor_ppm_tol,
            precursor_min_da=fixed.precursor_min_da,
        )

    full = select(packed)
    n = full["n_obs"]
    first = replace(fixed, measured_first=True)
    old_cap, abs_cap = fixed.peak_limits(pc)
    new_cap, _ = first.peak_limits(pc)
    before, after = min(old_cap, n), min(new_cap, n)
    _, abs_left = first.peak_limits(pc, after)
    if before + abs_cap != after + abs_left:
        raise ValueError("Bilateral budget changed")
    # With equal support there is no need to run a second selector.
    missing_before = missing_after = 0.0
    if n > before:

        def keys(oi):
            return set(zip(oi["obs_scan_idx"], oi["obs_local_pk"], strict=True))

        weights = dict(
            zip(
                zip(full["obs_scan_idx"], full["obs_local_pk"], strict=True),
                full["obs_w_safe"].astype(float),
                strict=True,
            )
        )
        base = keys(select(old_cap))
        kept = keys(full if n == after else select(new_cap))
        if len(base) != before or len(kept) != after or not base <= kept <= weights.keys():
            raise ValueError("Selected coordinates do not nest")
        missing_before = sum(weights[x] for x in weights if x not in base)
        missing_after = sum(weights[x] for x in weights if x not in kept)
    k = min(len(bag.cand_mc_rows), fixed.k_total)
    return dict(
        questions=1,
        scans=len(scans),
        packed=packed,
        eligible=n,
        old=before,
        new=after,
        affected=int(n > before),
        residual=int(n > after),
        no_absence=int(abs_left == 0),
        weight_lost_old=missing_before,
        weight_lost_new=missing_after,
        capacity_old=abs_cap,
        capacity_new=abs_left,
        kp=k * (after + abs_left),
        kp_all=k * (n + abs_cap),
        kpp=k * (after + abs_left) ** 2,
        kpp_all=k * (n + abs_cap) ** 2,
    )


def main():
    pc, fixed = BilateralPairformerConfig(), JointForwardPairformerConfig()
    spectra = profile.load_packed_spectra(profile.DATA / "pretrain_25k" / "spectra")
    shards = sorted(profile._shard(True).parent.glob("bags_shard_*.pt"))
    totals, original, by_scans = Counter(), Counter(), defaultdict(Counter)
    owners, roster = set(), sha256()
    largest = 0
    for part, shard in enumerate(shards):
        for i, bag in enumerate(profile.load_joint_bags(shard)):
            if not bag.owner_id or bag.owner_id in owners:
                raise ValueError("Training owner missing or repeated")
            owners.add(bag.owner_id)
            roster.update(f"{bag.owner_id} {list(map(int, bag.scan_ids))}\n".encode())
            item = measure(bag, spectra, fixed, pc)
            totals.update(item)
            by_scans[item["scans"]].update(item)
            largest = max(largest, item["eligible"])
            if part == 0 and i in POSITIONS:
                original.update(item)
    if len(shards) != 11 or len(owners) != 5355 or original["questions"] != len(POSITIONS):
        raise ValueError("Training roster changed")
    profile._emit(
        "coverage",
        by_scans=by_scans,
        all=totals,
        largest=largest,
        original=original,
        roster_sha256=roster.hexdigest(),
        usage=process(),
    )


if __name__ == "__main__":
    main()
