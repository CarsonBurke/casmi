"""Acquisition-only v33 parity and v10 stepped energy diagnostics. No candidate data."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.data.domains import DOMAIN_INDEX
from casmi.eval.replay import require
from casmi.forward.serve_scorer import load_native_forward_v5
from casmi.retrieval.reflib_v2 import FRAG_MARGIN, TOL_DA, TOL_PPM
from casmi.v32.input import bag_to_serve_scans, load_test_bags
from casmi.v33.joint_forward_pairformer import JointBagSpec, _select_bag_obs_peaks
from casmi.v33.rule4_trace import _hash_packed_scans
from casmi.v33.scan_fusion import fit_mixture, scan_evidence
from casmi.v33.serve_pipeline import CANONICAL_ADDUCT_VOCAB, ServeSpectraPacker
from scripts.v33 import build_joint_bags_from_slates as joint
from scripts.v33.scan_fusion_read import INPUTS
from scripts.v33.weight_physics import INIT_FILE, check_digest

FOLD1 = Path("data/tmp/pretrain_slates_20261211/queries")
FOLD1_INPUTS = "5468f57862cf82bbc9219cb1a4fcd7a66931171c3cd72a14e0b9a7991c6d8c72"
FOLD_A = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
COLUMNS = (
    "scan_precursor_mz",
    "scan_ce",
    "scan_instrument",
    "scan_adduct",
    "scan_raw_mzs",
    "scan_raw_ints",
    "scan_clean_mzs",
    "scan_clean_ints",
)


def fingerprints(sp, ids):
    """Count identical ordered observations, independent of roster order and owner names."""
    full = Counter()
    meta = Counter()
    for bag in ids:
        h = hashlib.sha256()
        if len(bag):
            _hash_packed_scans(h, "", bag, sp)
        full[h.digest()] += 1
        meta[
            tuple(
                (sp.precursor_mz[i], sp.adduct_id[i], sp.domain_id[i], sp.charge[i], sp.ce[i].tobytes())
                for i in bag
            )
        ] += 1
    return full, meta


def legacy_comparison(reference):
    """Rebuild only the observation arrays. Neither candidates nor labels enter this function."""
    acc = {view: joint.CompactSpectraAccumulator() for view in ("legacy-clean", "raw")}
    bags = defaultdict(list)
    manifest = hashlib.sha256()
    for path in sorted(FOLD1.glob("*-f1.parquet")):
        with path.open("rb") as file:
            manifest.update(hashlib.file_digest(file, "sha256").digest())
        for row in pl.read_parquet(path, columns=COLUMNS).iter_rows(named=True):
            for view, pack in acc.items():
                records, _, _ = joint._scans_from_pretrain_query_row(row, peak_view=view)
                keep = []
                for scan in records:
                    sid = pack.add_scan(scan)
                    if sid is not None:
                        keep.append(sid)
                        if len(keep) == 4:
                            break
                bags[view].append(np.array(keep, dtype=np.int64))
    require(manifest.hexdigest() == FOLD1_INPUTS, "changed fold-1 input shards")
    results = {"fold1_inputs_digest": manifest.hexdigest()}
    for view, pack in acc.items():
        sp, ids = pack.build(), bags[view]
        require(len(ids) == INPUTS["fold1"][2], "changed pretrain roster")
        full, meta = fingerprints(sp, ids)
        results[view] = {
            "exact_bags": sum((full & reference[0]).values()),
            "same_metadata": sum((meta & reference[1]).values()),
            "empty_bags": sum(len(b) == 0 for b in ids),
            **precursor_summary(sp, ids),
        }
    return results


def precursor_summary(sp, ids):
    """Presence within the joint model's window and the reference matching control."""
    sizes = np.diff(sp.off)
    require(np.all(sizes > 0), "empty scan in packed fields")
    pmz = np.repeat(sp.precursor_mz, sizes)
    delta = np.abs(sp.mz - pmz)
    in_joint = delta <= np.maximum(0.05, pmz * 50e-6)
    in_reference = delta <= np.maximum(TOL_DA, pmz * TOL_PPM * 1e-6)
    present = np.logical_or.reduceat(in_joint, sp.off[:-1])
    exact = np.logical_or.reduceat(in_reference, sp.off[:-1])
    survival = np.add.reduceat(sp.w * in_joint, sp.off[:-1])
    tic = np.square(sp.w.astype(np.float64))
    precursor_tic = np.add.reduceat(tic * in_joint, sp.off[:-1]) / np.add.reduceat(tic, sp.off[:-1])
    tims = sp.domain_id == DOMAIN_INDEX["timstof"]
    return dict(
        scans=len(sizes),
        peaks=len(sp.mz),
        tims=int(tims.sum()),
        precursor=int(present.sum()),
        reference=int(exact.sum()),
        tims_precursor=int(present[tims].sum()),
        owners_with_precursor=sum(bool(present[b].any()) for b in ids),
        precursor_only=int(np.logical_and.reduceat(in_joint, sp.off[:-1]).sum()),
        mean_sqrt_survival=float(survival.mean()),
        mean_tic_survival=float(precursor_tic.mean()),
    )


def quota_summary(sp, ids):
    """Run the actual observed-peak selector. Keep peaks at/beyond the precursor out of fragment TIC."""

    def select(bag, separate):
        return _select_bag_obs_peaks(
            bag,
            sp,
            bag.scan_ids,
            max_obs_peaks=64,
            separate_precursor_peak=separate,
            precursor_ppm_tol=50,
            precursor_min_da=0.05,
        )

    amounts = Counter()
    owner_fractions = []
    for b in ids:
        bag = JointBagSpec(np.empty(0, np.int64), np.empty(0, np.int64), b)
        a, z = sp.off[b[0]], sp.off[b[-1] + 1]
        require(np.all(np.diff(b) == 1), "non-contiguous scan slice")
        lengths = np.diff(sp.off[b[0] : b[-1] + 2])
        fragment = sp.mz[a:z] < np.repeat(sp.precursor_mz[b] - FRAG_MARGIN, lengths)
        obs = select(bag, True)
        base = select(bag, False) if any(obs["per_scan_surv"]) else obs
        tic = np.square(sp.w[a:z].astype(np.float64))
        # Each scan has equal total TIC before conditioning on being a fragment.
        totals = np.add.reduceat(tic, sp.off[b] - a)
        tic /= np.repeat(totals, lengths)
        tic[~fragment] = 0
        amounts["all_fragment_peaks"] += int(fragment.sum())
        fractions = []
        for label, out in (("joint", obs), ("keep_precursor", base)):
            keep = sp.off[b[out["obs_scan_idx"]]] + out["obs_local_pk"] - a
            amounts[label + "_peaks"] += len(keep)
            amounts[label + "_fragments"] += int(fragment[keep].sum())
            if tic.sum() > 0:
                fractions.append(tic[keep].sum() / tic.sum())
        if fractions:
            owner_fractions.append(fractions)
    x = np.asarray(owner_fractions)
    return dict(**amounts, supported=len(x), mean_owner_fragment_tic=x.mean(axis=0).tolist())


def _cos(x, y):
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / scale) if scale else 0.0


def mixtures(x, y, weights, *, controls_by_weight=None):
    """All rows on the same mass bins in linear TIC. Compare on held-out square-root spectra."""
    active = (x > 0).any(0) | (y > 0)
    x, y = x[:, active], y[active]
    require(len(x) == len(weights) and np.isclose(weights.sum(), 1), "invalid parent weights")
    sx, sy = np.sqrt(x), np.sqrt(y)
    # Forward combines normalized per-energy probabilities. One controlled proxy for each
    # emission is its measured square-root spectrum, L1 normalized across all observed peaks.
    px = sx / sx.sum(axis=1, keepdims=True)
    controls = {
        "learned": weights @ px,
        "uniform": px.mean(0),
        "reversed": weights[::-1] @ px,
        "linear": np.sqrt(weights @ x),
        "linear_uniform": np.sqrt(x.mean(0)),
    }
    for key, alternative in (controls_by_weight or {}).items():
        require(key not in controls and np.isclose(alternative.sum(), 1), "invalid control")
        controls[key] = alternative @ px
    metrics = defaultdict(list)
    for parity in (0, 1):
        fit = np.arange(len(y)) % 2 == parity
        test = ~fit
        if not (x[:, fit].any() and x[:, test].any() and y[fit].any() and y[test].any()):
            return {}
        for name, pred in controls.items():
            metrics[name].append(_cos(pred[test], sy[test]))
        beta = fit_mixture(px[:, fit], sy[fit])
        metrics["sqrt_fit"].append(_cos(beta @ px[:, test], sy[test]))
        beta = fit_mixture(x[:, fit], y[fit])
        metrics["linear_fit"].append(_cos(np.sqrt(beta @ x[:, test]), sy[test]))
    scores = {k: float(np.mean(v)) for k, v in metrics.items()}
    for name in ("uniform", "reversed", "sqrt_fit", "linear_fit", *(controls_by_weight or {})):
        scores["vs_" + name] = scores["learned"] - scores[name]
    return scores


def energy_summary(model, sp, ids):
    """Inspect code-path CE representations and isolate the learned mixture weights."""
    ce, pmz, dom, ads = map(torch.from_numpy, (sp.ce, sp.precursor_mz, sp.domain_id, sp.adduct_id))

    def coefficients(mass, domain, carrier):
        effective, live, log_pi, known = model.obs.calibrate_ce(ce, mass, domain)
        return model.apply_stepped_weights(effective, live, log_pi, known, mass, carrier).exp().numpy(), known

    pi, known = coefficients(pmz, dom, ads)
    proton = CANONICAL_ADDUCT_VOCAB.index("[M+H]+")
    counterfactuals = {
        "pmz300": coefficients(torch.full_like(pmz, 300), dom, ads)[0],
        "orbitrap": coefficients(pmz, torch.full_like(dom, DOMAIN_INDEX["orbitrap"]), ads)[0],
        "proton": coefficients(pmz, dom, torch.full_like(ads, proton))[0],
    }
    n = np.isfinite(sp.ce).sum(1)
    require(np.array_equal(known.numpy().astype(bool), n > 0), "missing CE mismatch")
    require(np.allclose(pi.sum(1), 1) and np.isfinite(pi).all(), "invalid CE mixture")
    mean_ce = np.nansum(sp.ce.astype(np.float64), axis=1) / n.clip(min=1)
    channel = defaultdict(set)
    names = []
    for i, row in enumerate(sp.ce):
        key = (sp.domain_id[i], sp.adduct_id[i], np.float32(mean_ce[i] / 100))
        channel[key].add(tuple(sorted(row[np.isfinite(row)])))
        names.append(key)
    counts = Counter(
        ce_missing=int((n == 0).sum()),
        stepped=int((n > 1).sum()),
        exceeds_slots=int((n > pi.shape[1]).sum()),
        channel_ambiguous=sum(len(channel[key]) > 1 for key in names),
    )
    by_owner = defaultdict(list)
    for b in ids:
        if (n[b] > 1).sum() == 0:
            continue
        ev = scan_evidence(sp, b)
        owner = defaultdict(list)
        aliased = set()
        for i, step in enumerate(ev.ce):
            if len(step) < 2:
                continue
            match = [
                j
                for j in range(len(b))
                if ev.same_source[i, j] and names[b[i]] == names[b[j]] and step != ev.ce[j]
            ]
            if match:
                aliased.update([i, *match])
                owner["collision_sqrt_cos"].append(
                    max(_cos(np.sqrt(ev.full[i]), np.sqrt(ev.full[j])) for j in match)
                )
                if ev.fragments[i].any() and any(ev.fragments[j].any() for j in match):
                    owner["collision_fragment_cos"].append(
                        max(_cos(np.sqrt(ev.fragments[i]), np.sqrt(ev.fragments[j])) for j in match)
                    )
            parents = ev.parents(i)
            if not ev.covered(i, parents):
                continue
            counts["covered_steps"] += 1
            if len(step) != n[b[i]] or len(step) > pi.shape[1]:
                continue
            sources = np.stack([ev.full[[j for j in parents if ev.ce[j][0] == e]].mean(0) for e in step])
            weights = pi[b[i], : len(step)]
            controls = {}
            if step == (20, 40, 60) and ev.domain[i] == DOMAIN_INDEX["timstof"]:
                controls = {
                    key: value[b[i], :3]
                    for key, value in counterfactuals.items()
                    if key != "proton" or ev.adduct[i] != proton
                }
                controls["single40"] = np.array([0.0, 1.0, 0.0])
            scores = mixtures(sources, ev.full[i], weights, controls_by_weight=controls)
            if not scores:
                continue
            counts["usable_steps"] += 1
            if step == (20, 40, 60):
                for j, e in enumerate(step):
                    owner[f"weight_{e:g}"].append(weights[j])
            for key, value in scores.items():
                owner[key].append(value)
        counts["within_bag_ambiguous"] += len(aliased)
        counts["within_bag_owners"] += bool(aliased)
        for key, values in owner.items():
            by_owner[key].append(float(np.mean(values)))
    metrics = {
        k: [
            len(v),
            float(np.mean(v)),
            float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
        ]
        for k, v in by_owner.items()
    }
    return dict(**counts, metrics=metrics)


@torch.inference_mode()
def main():
    check_digest(INIT_FILE, FOLD_A)
    model, cfg, adducts = load_native_forward_v5(INIT_FILE, device=torch.device("cpu"))
    require(cfg.n_energies == 4 and adducts == CANONICAL_ADDUCT_VOCAB, "wrong checkpoint metadata")
    for name, (path, digest, expected) in INPUTS.items():
        check_digest(path, digest)
        scans = [bag_to_serve_scans(b) for b in load_test_bags(path)]
        require(len(scans) == expected, "changed bag count")
        sp, ids, _, _ = ServeSpectraPacker(max_peaks=128).pack_chunk(scans, max_scans_per_bag=4)
        require(all(len(b) for b in ids), "empty serving bag")
        flat = [s for bag in scans for s in bag[:4]]
        require(len(flat) == len(sp.kept), "invalid scan dropped")
        require(
            all(
                s.adduct == adducts[a] and DOMAIN_INDEX[s.domain.lower()] == d
                for s, a, d in zip(flat, sp.adduct_id, sp.domain_id, strict=True)
            ),
            "instrument or adduct remapped",
        )
        report = dict(
            packed=precursor_summary(sp, ids), quota=quota_summary(sp, ids), ce=energy_summary(model, sp, ids)
        )
        if name == "fold1":
            report["builders"] = legacy_comparison(fingerprints(sp, ids))
        print(name, json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    with usage.Scope(whole=True) as scope:
        main()
    print(usage.process(), scope.report())
