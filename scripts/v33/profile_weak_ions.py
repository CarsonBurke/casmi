"""Where weak predictions disappear, using one shared Forward per training slate.

Run from the repository root using python -m scripts.v33.profile_weak_ions
under a CUDA lease. The output is aggregate counts and synchronized costs.
No target, rank, validation roster, optimizer or score tape is used.
"""

from __future__ import annotations

import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from casmi.usage import process
from casmi.v33 import joint_forward_pairformer as live
from casmi.v33 import weak_ions as weak
from casmi.v33.async_pack import materialize_host_batch_to_device
from casmi.v33.bilateral_packer import _has_match_within_tol
from casmi.v33.ion_index import bin_sparse_ions
from scripts.v33 import profile_live as profile
from scripts.v33.eval_joint_v33_panel import load_joint_checkpoint

MODEL = profile.SHARED / "runs/v33_joint_e2e/arm_a_20261211_live/last.pt"
SHARD = profile._shard(True)
PINS = {
    MODEL: "4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c",
    SHARD: "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d",
}
POSITIONS = (0, 2, 4, 5, 8, 9, 11, 13)


@contextmanager
def _time(cost, name, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    start = perf_counter()
    yield
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    cost[name] = (perf_counter() - start) * 1000


def _legacy(out, cfg, n):
    spec, mz, p = live._sparse_discovery_ions(out, 0, cfg)
    if np.any(np.diff(spec) < 0):
        order = np.argsort(spec, kind="stable")
        spec, mz, p = spec[order], mz[order], p[order]
    pos = np.searchsorted(spec, np.arange(n + 1))
    return pos[:-1], pos[1:], mz, p


def _select(pack, pool, cfg, head):
    valid = np.ones(len(pack.bag_cands[0]), dtype=bool)
    return live._discover_bag_absent_bins(
        pack.eff_bags[0],
        pack.spectra,
        pack.bag_scans[0],
        valid,
        pack.bag_fids[0],
        pack.cand_scan_inst_per_bag[0],
        None,
        None,
        None,
        None,
        pack.obs_infos[0],
        cfg,
        sparse_state=pool,
        occupancy_head=head,
    )


def _keys(result, cfg):
    return list(
        zip(
            result["abs_scan_idx"],
            np.rint(result["abs_mz"].astype(float) / cfg.absent_bin_width_da).astype(int),
            strict=True,
        )
    )


def _rematch(out, cfg, inst, mz):
    """Use live absent matcher and logsumexp. Label exact repeated ion sets separately."""
    n = len(mz)
    if not n:
        return np.empty((len(inst), 0), np.float32), []
    dev = out["row_spec"].device
    ids = torch.from_numpy(np.asarray(inst, dtype=np.int64).flatten()).to(dev)
    mass = torch.from_numpy(np.tile(np.asarray(mz, np.float64), len(inst))).to(dev)
    q, row, col = live._match_absent_queries(
        out["row_ion_mz"],
        out["row_item_valid"],
        out["row_spec"],
        ids,
        mass,
        tol_da=cfg.absent_tol_da,
        ppm_tol=cfg.absent_ppm_tol,
    )
    lp = out["row_log_p_det"]
    edge = lp[row, col] - out["z_s_safe"][ids[q]]
    logp, valid = live._safe_scatter_lse(edge, q, ids.numel())
    values = torch.where(valid, logp.clamp(-40, 0).exp().clamp_max(1 - 1e-5), 0.0)
    # Each row identifies its scan and candidate. Use exact sorted lane bytes,
    # independent of the direction of a match or arrival order on the GPU.
    packed = torch.stack((q % n, row * lp.shape[1] + col)).cpu().numpy()
    ordered = np.lexsort((packed[1], packed[0]))
    boundaries = np.bincount(packed[0], minlength=n).cumsum()[:-1]
    signature = [part.tobytes() for part in np.split(packed[1, ordered], boundaries)]
    return values.reshape(len(inst), n).cpu().numpy(), signature


def _present(pack, i):
    sid = pack.bag_scans[0][i]
    sp = pack.spectra
    lo, hi = sp.off[sid : sid + 2]
    peaks = np.asarray(sp.mz[lo:hi], dtype=float)
    raw = pack.eff_bags[0].scan_raw_mz
    extra = raw[i] if raw is not None and i < len(raw) else None
    raw = np.asarray(extra, float) if extra is not None else np.empty(0)
    return peaks, raw, max(50.0, float(sp.precursor_mz[sid]))


def _measure(pack, out, cfg, legacy, positive, winners):
    """All counts are scan-specific. An ion in another acquisition is a distinct observation."""
    census, mass, measured = Counter(), {}, []
    ids = pack.cand_scan_inst_per_bag[0]
    valid = np.ones(len(ids), bool)
    obs = pack.obs_infos[0]
    for i in range(ids.shape[1]):
        peaks, raw, pmz = _present(pack, i)
        census.update(scans=1, packed=len(peaks), raw=len(raw))
        selected = np.zeros(len(peaks), bool)
        selected[obs["obs_local_pk"][obs["obs_scan_idx"] == i]] = True
        precursor = np.abs(peaks - pmz) <= max(cfg.precursor_min_da, cfg.precursor_ppm_tol * 1e-6 * pmz)
        separated = precursor & cfg.separate_precursor_peak & (~precursor).any()
        measured.extend(
            (i, mz, chosen, sep) for mz, chosen, sep in zip(peaks, selected, separated, strict=True)
        )

        rows = [(k, positive.by_instance[v]) for k, v in enumerate(ids[:, i]) if v in positive.by_instance]
        bins, max_p = weak._union_max(rows)
        center = bins.astype(float) * cfg.absent_bin_width_da
        window = (center > 0) & (center <= pmz + cfg.absent_max_above_pmz_da)
        packed_hit = _has_match_within_tol(np.sort(peaks), center, cfg.absent_tol_da, cfg.absent_ppm_tol)
        raw_hit = _has_match_within_tol(np.sort(raw), center, cfg.absent_tol_da, cfg.absent_ppm_tol)
        use = window & ~(packed_hit | raw_hit)
        base_ids, base_p = bin_sparse_ions(legacy, ids[:, i], valid, cfg.absent_bin_width_da)
        passed = np.zeros(len(bins), bool)
        legacy_ids = base_ids[base_p.astype(np.float32).max(axis=0).astype(float) >= cfg.absent_min_p_pred]
        passed[np.isin(bins, legacy_ids)] = True
        strong = max_p.astype(float) >= cfg.absent_min_p_pred
        census.update(
            positive_bins=len(bins),
            outside=int((~window).sum()),
            veto_packed=int((window & packed_hit).sum()),
            veto_raw_only=int((window & raw_hit & ~packed_hit).sum()),
            admissible=int(use.sum()),
            weak=int((use & ~strong).sum()),
            lane_floor=int((use & strong & ~passed).sum()),
            legacy_eligible=int((use & passed).sum()),
            vanished=int((use & ~np.isin(bins, base_ids)).sum()),
        )
        needed = sorted(b for s, b in winners if s == i)
        idx = np.searchsorted(bins, needed)
        if not np.array_equal(bins[idx], needed) or not np.all(use[idx]):
            raise ValueError("Discovery winner outside the mass window or covered by an observation")
        for b, j in zip(needed, idx, strict=True):
            mass[i, b] = (not strong[j], bool(passed[j]))
    if census["admissible"] != census["weak"] + census["lane_floor"] + census["legacy_eligible"]:
        raise ValueError("Inconsistent probability accounting")
    # The final matcher sees the float32 center stored in the physical axis.
    probes = [(i, np.float32(b * cfg.absent_bin_width_da)) for i, b in winners]
    probes += [(s, mz) for s, mz, _, _ in measured]
    p, signature = _rematch(out, cfg, ids[:, [s for s, _ in probes]], [mz for _, mz in probes])
    mx = p.max(axis=0)
    for j, (_, _, chosen, sep) in enumerate(measured, start=len(winners)):
        region = "separate_precursor" if sep else "observed" if chosen else "beyond_quota"
        state = "unsupported" if not mx[j] else "weak" if float(mx[j]) < cfg.absent_min_p_pred else "strong"
        census[region] += 1
        census[f"{region}_{state}"] += 1
    return census, mass, p[:, : len(winners)], signature[: len(winners)]


def _quality(result, cfg, index, mass, p, signature, baseline):
    keys = _keys(result, cfg)
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated scan and bin")
    columns = [index[k] for k in keys]
    support = [signature[j] for j in columns if signature[j]]
    scores = p[:, columns]
    weak = np.array([mass[k][0] for k in keys], dtype=bool)
    maximum = scores.max(axis=0).astype(float)
    return dict(
        slots=len(keys),
        shared=len(set(keys) & baseline),
        weak=int(weak.sum()),
        lane_floor=sum(not any(mass[k]) for k in keys),
        rematch_failed=int((maximum == 0).sum()),
        rematch_flat=int((np.ptp(scores, axis=0) == 0).sum()),
        rematch_weak=int(((maximum > 0) & (maximum < cfg.absent_min_p_pred)).sum()),
        rematch_upgraded=int((weak & (maximum >= cfg.absent_min_p_pred)).sum()),
        repeated_support=len(support) - len(set(support)),
        suppressed=int(result["abs_feat"][:, 14].sum()),
    )


@torch.no_grad()
def inspect(pack, model):
    if len(pack.eff_bags) != 1 or not pack.training:
        raise ValueError("Expected one complete training slate")
    dev = model._device()
    cfg = pack.joint_cfg
    weak_cfg = replace(cfg, absent_min_p_pred=0.0)
    occ_cfg = replace(weak_cfg, absent_rank_mode="occupancy_range")
    cost = {}
    with _time(cost, "physical", dev):
        batch, matching, meta = materialize_host_batch_to_device(pack, dev)
        out = live.score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=meta["edges_cap"],
            hits=cfg.hits,
            identical_numerics=True,
            compact_ions=True,
            discovery_only=True,
        )
    del batch, matching
    head = model.pairformer.peak_det_head
    with _time(cost, "legacy_bins", dev):
        legacy = _legacy(out, cfg, len(pack.inst_mc_rows))
    with _time(cost, "legacy_select", dev):
        base = _select(pack, legacy, cfg, head)
    with _time(cost, "positive_bins", dev):
        positive = live._sparse_discovery_ions(out, 0, weak_cfg)
    results = {"legacy": base}
    for name, case in (("intensity", weak_cfg), ("occupancy", occ_cfg)):
        with _time(cost, name + "_select", dev):
            results[name] = _select(pack, positive, case, head)
        if base["n_abs"] < cfg.max_absent_peaks:
            results[name + "_matched"] = _select(
                pack, positive, replace(case, max_absent_peaks=base["n_abs"]), head
            )
        else:
            results[name + "_matched"] = results[name]
        if results[name + "_matched"]["n_abs"] != base["n_abs"]:
            raise ValueError("Column count differs from legacy")
    winners = sorted({key for result in results.values() for key in _keys(result, cfg)})
    census, mass, p, signature = _measure(pack, out, cfg, legacy, positive, winners)
    census["positive_bytes"] = sum(ids.nbytes + vals.nbytes for ids, vals in positive.by_instance.values())
    census["legacy_bytes"] = sum(v.nbytes for v in legacy)
    baseline = set(_keys(base, cfg))
    index = {k: j for j, k in enumerate(winners)}
    arms = {name: _quality(v, cfg, index, mass, p, signature, baseline) for name, v in results.items()}
    return dict(census=dict(census), arms=arms, ms=cost)


def main():
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires BF16 CUDA and mlq")
    torch.set_num_threads(1)
    for path, digest in PINS.items():
        if profile._sha256(path) != digest:
            raise ValueError(f"Changed profile input {path}")
    device = torch.device("cuda")
    model, info, _ = load_joint_checkpoint(MODEL, device=device)
    cfg = model.joint_cfg
    if (
        not info["used_ema"]
        or info["step"] != 3350
        or (cfg.k_total, cfg.max_absent_peaks, cfg.absent_min_p_pred) != (128, 64, 0.02)
    ):
        raise ValueError("Different EMA or discovery settings")
    profile._emit("setup", model=info, pins={str(k): h for k, h in PINS.items()})
    ms = profile.Heavy3CutMolStore(profile.mol_cache(profile.SHARED / "data/cache"), persistent=True)
    records = []
    cases = profile._cases(model.pairformer.cfg, cfg, ms, training=True, small=False)
    for expected, (i, _, _, packed) in zip(POSITIONS, cases, strict=True):
        desc = profile._describe(i, packed)
        if i != expected or desc["n_candidates"] != 128:
            raise ValueError("Changed slate")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            record = inspect(packed, model)
        profile._emit("slate", **desc, **record)
        records.append(record)
    totals = {k: Counter() for k in records[0]["arms"]}
    census = Counter()
    for rec in records:
        census.update(rec["census"])
        for name, stats in rec["arms"].items():
            totals[name].update(stats)
    costs = {k: sum(r["ms"][k] for r in records) for k in records[0]["ms"]}
    profile._emit(
        "total",
        census=census,
        arms=totals,
        ms=costs,
        usage=process(),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    main()
