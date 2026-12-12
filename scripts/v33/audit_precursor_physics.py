"""Count masked catalogue support for precursor hypotheses without reading labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.retrieval.precursor_hypotheses import (
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    generate_precursor_hypotheses,
)
from casmi.usage import process
from casmi.v32.c3 import compute_bag_iso_ppm_scores
from casmi.v32.input import bag_iso_scans, load_test_bags
from scripts.v33.profile_stage_keys import _read


def _hypotheses(bag, cfg):
    return generate_precursor_hypotheses(
        neutral_mass=bag.neutral_mass,
        precursor_mz=bag.precursor_mz,
        adduct=bag.adduct,
        neutral_mass_clusters=bag.neutral_mass_clusters,
        cfg=cfg,
    )


def _summary(bags):
    cfg = PrecursorHypConfig()
    counts = Counter()
    adducts = Counter()
    missing = Counter()
    for bag in bags:
        hyps = {h.hyp_type for h in _hypotheses(bag, cfg)}
        adducts[bag.adduct] += 1
        counts["multi_pmz"] += int(len({s.precursor_mz for s in bag.scans}) > 1)
        counts["multi_neutral"] += int(len(bag.neutral_mass_clusters) > 1)
        if bag.neutral_mass_clusters:
            nm = bag.neutral_mass_clusters[0]
            if nm >= cfg.min_mass_iso_m1 and "iso_m1" not in hyps:
                missing[bag.adduct] += 1
            counts["miss_m1"] += int(nm >= cfg.min_mass_iso_m1 and "iso_m1" not in hyps)
            counts["miss_m2"] += int(nm >= cfg.min_mass_iso_m2_c13 and "iso_m2_c13" not in hyps)
    return dict(n=len(bags), primary=dict(adducts), missing_m1_by_adduct=dict(missing), **counts)


def _paired(bags, store, curated):
    corrected = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)
    counts = Counter()
    examples = {}
    alt_diffs = {False: [], True: []}
    digest = hashlib.sha256()
    from casmi.v33.pass1 import pass1_seed_scores
    from casmi.v33.serve_pipeline import build_cand_phys_extra_12_from_cands

    for bag in bags:
        iso = bag_iso_scans(bag)
        obs = measure_bag_precursor_isotopes(iso) if iso else None
        control = store.retrieve(bag, curated=curated, iso_obs=obs)
        arm = store.retrieve(bag, curated=curated, iso_obs=obs, precursor_hyp_cfg=corrected)
        # A zero additive term isolates the applied physical correction. No model predictions.
        for cfg, rows in ((None, control), (corrected, arm)):
            slots = [{"cands": rows, "iso_obs": obs}]
            (scores,) = pass1_seed_scores(
                [bag], slots, [np.zeros(len(rows))], ppm_offset=0.0, sigma_ppm=2.0, precursor_hyp_cfg=cfg
            )
            lp_iso, lp_ppm = compute_bag_iso_ppm_scores(bag, rows, obs, precursor_hyp_cfg=cfg)
            phys = build_cand_phys_extra_12_from_cands(rows, log_p_iso=lp_iso, log_p_ppm=lp_ppm)
            np.testing.assert_array_equal(scores.seed_scores, lp_iso + lp_ppm)
            np.testing.assert_array_equal(phys[:, 0], np.clip(lp_ppm.astype(np.float32), -20.0, 5.0))
            np.testing.assert_array_equal(phys[:, 1], np.clip(lp_iso.astype(np.float32), -20.0, 5.0))
            counts["physical_slots_checked"] += len(rows)
        digest.update(json.dumps(control, sort_keys=True).encode())
        for rows in (control, arm):
            assert len(rows) == len({c["_isomer_row"] for c in rows})
        assert [c for c in control if not c["is_alt_precursor_hyp"]] == [
            c for c in arm if not c["is_alt_precursor_hyp"]
        ]
        base = {c["smiles"] for c in control}
        trial = {c["smiles"] for c in arm}
        base_keys = {c["metric_key"] for c in control}
        trial_keys = {c["metric_key"] for c in arm}
        base_rows = {c["_isomer_row"] for c in control}
        counts["added_rows"] += sum(c["_isomer_row"] not in base_rows for c in arm)
        counts["added_keys"] += len(trial_keys - base_keys)
        counts["removed_keys"] += len(base_keys - trial_keys)
        counts["added_literals"] += len(trial - base)
        counts["removed_literals"] += len(base - trial)
        counts["new_support"] += int(bool(trial - base))
        counts["control_rows"] += len(control)
        counts["arm_rows"] += len(arm)
        counts["control_alts"] += sum(c["is_alt_precursor_hyp"] for c in control)
        for c in arm:
            if c["smiles"] in base:
                continue
            kind = c["precursor_hyp_type"]
            counts[kind] += 1
            non_halogen = not any(h in c["formula"] for h in ("Cl", "Br"))
            counts["new_nonhalogen"] += int(non_halogen)
            if non_halogen:
                examples.setdefault(
                    kind, (bag.precursor_mz, bag.adduct, c["smiles"], c["formula"], c["exact_mass"])
                )
        _, p = compute_bag_iso_ppm_scores(bag, control, obs)
        _, q = compute_bag_iso_ppm_scores(bag, control, obs, precursor_hyp_cfg=corrected)
        mask = np.asarray([c["is_alt_precursor_hyp"] for c in control], dtype=bool)
        np.testing.assert_array_equal(p[~mask], q[~mask])
        multi = len({s.adduct for s in bag.scans}) > 1
        alt_diffs[multi].extend((q[mask] - p[mask]).tolist())
    print("control hash", digest.hexdigest())
    print("paired", dict(counts))
    print("examples", examples)
    for k, diffs in alt_diffs.items():
        if diffs:
            print(
                "multi_adduct",
                k,
                "count",
                len(diffs),
                "delta ppm p10 p50 p90",
                np.percentile(diffs, [10, 50, 90]),
            )


def _restored_channels(bags, store, curated):
    corrected = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)
    counts = Counter()
    examples = {}
    for bag in bags:
        old_types = {h.hyp_type for h in _hypotheses(bag, PrecursorHypConfig())}
        new_types = {h.hyp_type for h in _hypotheses(bag, corrected)} - old_types
        if not new_types:
            continue
        assert new_types <= {"iso_m1", "iso_m2_c13"}
        counts["owners"] += 1
        cfg_off = replace(corrected, **{f"k_{kind}": 0 for kind in new_types})
        iso = bag_iso_scans(bag)
        obs = measure_bag_precursor_isotopes(iso) if iso else None
        control = store.retrieve(bag, curated=curated, iso_obs=obs, precursor_hyp_cfg=cfg_off)
        arm = store.retrieve(bag, curated=curated, iso_obs=obs, precursor_hyp_cfg=corrected)
        base = {c["smiles"] for c in control}
        trial = {c["smiles"] for c in arm}
        counts["new"] += len(trial - base)
        counts["displaced"] += len(base - trial)
        for c in arm:
            if c["smiles"] in base:
                continue
            kind = c["precursor_hyp_type"]
            counts[kind] += 1
            if "Cl" not in c["formula"] and "Br" not in c["formula"]:
                counts["nonhalogen"] += 1
                examples.setdefault(
                    kind, (bag.precursor_mz, bag.adduct, c["smiles"], c["formula"], c["exact_mass"])
                )
    print("restored only", dict(counts))
    print("channel examples", examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--restored", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    bags, store, curated, _ = _read(root)
    print("train", _summary(bags), flush=True)
    print("unlabelled", _summary(load_test_bags(root / "data/raw/competition/test.parquet")), flush=True)
    if args.paired:
        _paired(bags, store, curated)
    if args.restored:
        _restored_channels(bags, store, curated)
    print("process", process())


if __name__ == "__main__":
    main()
