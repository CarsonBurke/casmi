from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.cache import random_access
from casmi.core.chem import ELECTRON, adduct_carrier, formula_mass, parse_adduct
from casmi.core.molstore import (
    MAX_K,
    N_ATOM_FEAT,
    N_BOND_FEAT,
    Heavy3CutMolStore,
    MolRecord,
    MolStore,
    mol_cache,
)
from casmi.core.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.models.e2s.isomers import IsomerStore
from casmi.models.e2s.kpack import RaggedShape, _pair_codes, _sort_formulas
from casmi.models.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES, pack_rows, peak_features
from casmi.models.isophys.analog import (
    denoise_keep_mask_abc_iso_np,
    denoise_peaks_abc_iso_np,
    hash_ik14_bytes,
)
from casmi.pipeline.crossfit import ROOT, folds, pack, roster

NEG_BANK_SCHEMA = "isophys_negbank_s2_v3"
NEG_BANK_SCHEMAS_OK = ("isophys_negbank_s2_v2", "isophys_negbank_s2_v3")


@dataclass
class FoldData:
    held: int
    generation: str
    fit_mol_mask: np.ndarray
    held_mol_mask: np.ndarray
    buf_mol_mask: np.ndarray
    fit_bags: np.ndarray
    held_bags: np.ndarray
    bag_mol: np.ndarray
    bag_scans: list[np.ndarray]
    bag_train_scans: list[np.ndarray]
    bag_mass: np.ndarray
    bag_np: np.ndarray
    bag_synth: np.ndarray
    bag_source: np.ndarray
    bag_cluster: np.ndarray
    bag_weights: np.ndarray
    mol_ik14: np.ndarray
    mol_all_ik14s: list[frozenset[bytes]]
    mol_skel: np.ndarray
    mol_smiles: list[str]
    held_ik14_set: set[bytes]
    held_skel_set: set[int]


def load_s2_fold(
    held: int = 0,
    balance: str = "np2",
    *,
    filter_mass_ok: bool = False,
    held_extra: tuple[int, ...] = (),
) -> FoldData:
    gen = folds.generation()
    if gen != "s2":
        raise RuntimeError(f"Expected crossfit fold generation 's2', got {gen!r}")
    held_set = tuple(sorted({int(held), *(int(h) for h in held_extra)}))
    ft = folds.load().sort("mol_id")
    fold_arr = ft["fold"].to_numpy()
    buf_arr = ft["buffer"].to_numpy()
    held_mol_mask = np.isin(fold_arr, held_set)
    buf_bits = sum(1 << h for h in held_set)
    buf_mol_mask = (buf_arr & buf_bits) != 0
    fit_mol_mask = (~held_mol_mask) & (~buf_mol_mask)

    rt = roster.load().sort("bag")
    pk = pack.load()
    row_of = np.asarray(pk["row_of"])
    clean = ~np.asarray(pk["shared"])

    bag_mol = rt["mol_id"].to_numpy().astype(np.int64)
    bag_mass = rt["mass"].to_numpy().astype(np.float64)
    bag_n_heavy = rt["n_heavy"].to_numpy().astype(np.int32)
    bag_np = rt["np"].to_numpy().astype(bool)
    bag_synth = rt["synth"].to_numpy().astype(bool)
    bag_source = np.asarray(rt["source"].to_list(), dtype=object)
    bag_cluster = rt["cluster"].to_numpy().astype(np.int64)
    store_dropped = rt["store_dropped"].to_numpy().astype(bool)
    mass_ok_arr = rt["mass_ok"].to_numpy().astype(bool) if "mass_ok" in rt.columns else np.ones(len(bag_mol), dtype=bool)
    sp_pmz = sp_aid = ad_nmol = ad_delta = ad_absz = None
    if filter_mass_ok:
        sp_meta = SpectrumStore(ROOT / "data/corpus/spectra_store")
        sp_pmz = np.asarray(sp_meta.precursor_mz, dtype=np.float64)
        sp_aid = np.asarray(sp_meta.adduct_id, dtype=np.int32)
        parsed_ads = [parse_adduct(nm) for nm in sp_meta.adducts.names]
        ad_nmol = np.array([p.n_mol if p is not None else 1 for p in parsed_ads], dtype=np.float64)
        ad_delta = np.array([p.delta_mass - p.charge * ELECTRON if p is not None else 0.0 for p in parsed_ads], dtype=np.float64)
        ad_absz = np.array([abs(p.charge) if p is not None else 1 for p in parsed_ads], dtype=np.float64)
        del sp_meta

    raw_scans = rt["scans"].to_list()
    raw_all_scans = rt["all_scans"].to_list() if "all_scans" in rt.columns else raw_scans
    bag_scans: list[np.ndarray] = []
    bag_train_scans: list[np.ndarray] = []
    usable = np.zeros(len(bag_mol), dtype=bool)
    for i, (s_list, all_list) in enumerate(zip(raw_scans, raw_all_scans, strict=True)):
        if store_dropped[i] or not s_list:
            bag_scans.append(np.zeros(0, dtype=np.int64))
            bag_train_scans.append(np.zeros(0, dtype=np.int64))
            continue
        arr = np.asarray(s_list, dtype=np.int64)
        rows = row_of[arr]
        ok = (rows >= 0) & clean[np.clip(rows, 0, len(clean) - 1)]
        kept = arr[ok]
        bag_scans.append(kept)
        if all_list:
            a_arr = np.asarray(all_list, dtype=np.int64)
            a_rows = row_of[a_arr]
            a_ok = (a_rows >= 0) & clean[np.clip(a_rows, 0, len(clean) - 1)]
            a_kept = a_arr[a_ok]
            if filter_mass_ok and len(a_kept) > 0 and sp_pmz is not None and sp_aid is not None and ad_nmol is not None and ad_delta is not None and ad_absz is not None:
                aids = sp_aid[a_kept]
                aid_ok = (aids >= 0) & (aids < len(ad_nmol))
                aids_c = np.clip(aids, 0, len(ad_nmol) - 1)
                exp_m = (ad_nmol[aids_c] * bag_mass[i] + ad_delta[aids_c]) / ad_absz[aids_c]
                ppm_e = np.abs(sp_pmz[a_kept] - exp_m) / np.maximum(exp_m, 50.0) * 1.0e6
                a_good = a_kept[aid_ok & np.isfinite(ppm_e) & (ppm_e <= 12.0)]
                a_kept = a_good if len(a_good) > 0 else kept
            bag_train_scans.append(a_kept if len(a_kept) > 0 else kept)
        else:
            bag_train_scans.append(kept)
        usable[i] = len(kept) > 0

    fit_mask = usable & fit_mol_mask[bag_mol]
    if filter_mass_ok:
        fit_mask = fit_mask & mass_ok_arr
    fit_bags = np.flatnonzero(fit_mask)
    held_bags = np.flatnonzero(usable & held_mol_mask[bag_mol])

    w = np.ones(len(fit_bags), dtype=np.float64)
    if balance == "np2":
        is_np = bag_np[fit_bags] & (~bag_synth[fit_bags])
        is_sy = bag_synth[fit_bags]
        is_e180 = np.array([s == "enveda-180" for s in bag_source[fit_bags]], dtype=bool)
        w = np.where(is_np, 4.0, np.where(is_sy, 0.3, np.where(is_e180, 0.5, 1.0)))
    elif balance == "np3":
        is_np = bag_np[fit_bags] & (~bag_synth[fit_bags])
        is_sy = bag_synth[fit_bags]
        is_e180 = np.array([s == "enveda-180" for s in bag_source[fit_bags]], dtype=bool)
        is_hi = bag_n_heavy[fit_bags] > 30
        w = np.where(
            is_np & is_hi,
            8.0,
            np.where(
                is_np,
                4.0,
                np.where(is_sy, 0.3, np.where(is_e180, 0.5, np.where(is_hi, 1.5, 1.0))),
            ),
        )
    elif balance in ("np3_v3", "np3_v4", "np3_v5", "np3_v6"):
        is_np = bag_np[fit_bags] & (~bag_synth[fit_bags])
        is_sy = bag_synth[fit_bags]
        is_e180 = np.array([s == "enveda-180" for s in bag_source[fit_bags]], dtype=bool)
        is_hi = bag_n_heavy[fit_bags] > 30
        w = np.where(
            is_np & is_hi,
            6.0,
            np.where(
                is_np,
                4.0,
                np.where(is_sy, 0.3, np.where(is_e180, 0.5, np.where(is_hi, 2.0, 1.0))),
            ),
        )
        if balance in ("np3_v4", "np3_v5", "np3_v6"):
            sp_b = SpectrumStore(ROOT / "data/corpus/spectra_store")
            sp_aid_b = np.asarray(sp_b.adduct_id, dtype=np.int32)
            rare_names = {"[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+"}
            rare_ids = {i for i, nm in enumerate(sp_b.adducts.names) if nm in rare_names}
            mh_ids = {i for i, nm in enumerate(sp_b.adducts.names) if nm == "[M+H]+"}
            neg_ids = {i for i, nm in enumerate(sp_b.adducts.names) if nm.endswith("-")}
            is_riken = np.array([s == "riken" for s in bag_source[fit_bags]], dtype=bool)
            has_rare = np.zeros(len(fit_bags), dtype=bool)
            has_neg_only = np.zeros(len(fit_bags), dtype=bool)
            if balance == "np3_v4":
                del sp_b
                for idx_b, b_id in enumerate(fit_bags):
                    if is_riken[idx_b]:
                        continue
                    sc_b = bag_scans[int(b_id)]
                    if len(sc_b) > 0:
                        aids_b = sp_aid_b[sc_b]
                        if any(int(a) in rare_ids for a in aids_b.tolist()):
                            has_rare[idx_b] = True
            else:
                sp_pmz_b = np.asarray(sp_b.precursor_mz, dtype=np.float64)
                sp_off_b = np.asarray(sp_b.peak_off, dtype=np.int64)
                sp_mz_b = sp_b.mz
                sp_in_b = sp_b.intensity
                want_neg = balance == "np3_v6"
                for idx_b, b_id in enumerate(fit_bags):
                    if is_riken[idx_b]:
                        continue
                    sc_b = bag_train_scans[int(b_id)]
                    if len(sc_b) == 0:
                        sc_b = bag_scans[int(b_id)]
                    has_mh_b = False
                    rich_rare = False
                    rich_neg = False
                    for sid in sc_b.tolist():
                        aid_s = int(sp_aid_b[sid])
                        if aid_s in mh_ids:
                            has_mh_b = True
                        is_r_s = aid_s in rare_ids
                        is_n_s = want_neg and (aid_s in neg_ids)
                        if not (is_r_s or is_n_s):
                            continue
                        lo_s = int(sp_off_b[sid])
                        hi_s = int(sp_off_b[sid + 1])
                        if hi_s - lo_s < 3:
                            continue
                        mz_s = sp_mz_b[lo_s:hi_s]
                        in_s = sp_in_b[lo_s:hi_s]
                        frag_m = mz_s < (float(sp_pmz_b[sid]) - 1.5)
                        if int(frag_m.sum()) >= 3:
                            tot_i = float(in_s.sum())
                            if tot_i > 0.0 and float(in_s[frag_m].sum()) / tot_i >= 0.25:
                                if is_r_s:
                                    rich_rare = True
                                if is_n_s:
                                    rich_neg = True
                    if rich_rare:
                        has_rare[idx_b] = True
                    elif want_neg and rich_neg and (not has_mh_b):
                        has_neg_only[idx_b] = True
                del sp_b
            w = np.where(has_rare, w * 2.5, np.where(has_neg_only, w * 1.8, w))
    w /= w.sum()

    st_tbl = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "key", "train_ik14s"]).sort("mol_id")
    mol_smiles = st_tbl["smiles"].to_list()
    mol_ik14 = np.array([k.encode("ascii") if isinstance(k, str) else bytes(k) for k in st_tbl["key"].to_list()], dtype="S14")
    train_ik14s = st_tbl["train_ik14s"].to_list()
    mol_all_ik14s: list[frozenset[bytes]] = []
    for mid, base_k in enumerate(mol_ik14.tolist()):
        s_k = {base_k}
        aliases = train_ik14s[mid]
        if aliases:
            for a in aliases:
                s_k.add(a.encode("ascii") if isinstance(a, str) else bytes(a))
        mol_all_ik14s.append(frozenset(s_k))

    blocked_mols = np.flatnonzero(held_mol_mask | buf_mol_mask)
    held_ik14_set: set[bytes] = set()
    for mid in blocked_mols.tolist():
        held_ik14_set.update(mol_all_ik14s[mid])
    rel = folds.relations()
    if "skeleton" in rel:
        mol_skel = np.asarray(rel["skeleton"], dtype=np.uint64)
        held_skel_set = set(int(x) for x in mol_skel[blocked_mols].tolist() if int(x) != 0)
    else:
        mol_skel = np.zeros(len(mol_ik14), dtype=np.uint64)
        held_skel_set = set()

    return FoldData(
        held=int(held),
        generation=gen,
        fit_mol_mask=fit_mol_mask,
        held_mol_mask=held_mol_mask,
        buf_mol_mask=buf_mol_mask,
        fit_bags=fit_bags,
        held_bags=held_bags,
        bag_mol=bag_mol,
        bag_scans=bag_scans,
        bag_train_scans=bag_train_scans,
        bag_mass=bag_mass,
        bag_np=bag_np,
        bag_synth=bag_synth,
        bag_source=bag_source,
        bag_cluster=bag_cluster,
        bag_weights=w,
        mol_ik14=mol_ik14,
        mol_all_ik14s=mol_all_ik14s,
        mol_skel=mol_skel,
        mol_smiles=mol_smiles,
        held_ik14_set=held_ik14_set,
        held_skel_set=held_skel_set,
    )


def compute_eff_scan_weights(
    mzs: list[np.ndarray],
    ws: list[np.ndarray],
    bin_da: float = 0.05,
    *,
    pmzs: np.ndarray | None = None,
    richness_weight: bool = False,
) -> np.ndarray:
    n = len(mzs)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    dicts: list[dict[int, float]] = []
    norms = np.zeros(n, dtype=np.float64)
    for mz, w in zip(mzs, ws, strict=True):
        d: dict[int, float] = {}
        bins = np.rint(mz / bin_da).astype(np.int64)
        for b, v in zip(bins.tolist(), w.tolist(), strict=True):
            d[b] = d.get(b, 0.0) + v
        s2 = sum(v * v for v in d.values())
        norms[len(dicts)] = math.sqrt(max(s2, 1e-12))
        dicts.append(d)
    sim = np.eye(n, dtype=np.float64)
    for i in range(n):
        di = dicts[i]
        for j in range(i + 1, n):
            dj = dicts[j]
            dot = sum(v * dj[k] for k, v in di.items() if k in dj) if len(di) <= len(dj) else sum(v * di[k] for k, v in dj.items() if k in di)
            c = dot / (norms[i] * norms[j])
            sim[i, j] = sim[j, i] = c
    eff = 1.0 / np.maximum((sim * sim).sum(axis=1), 1.0)
    if richness_weight and pmzs is not None:
        rich = np.ones(n, dtype=np.float64)
        for i, (mz, w) in enumerate(zip(mzs, ws, strict=True)):
            w_tot = float(w.sum())
            if w_tot > 1e-12:
                frag_w = float(w[mz < (float(pmzs[i]) - 0.5)].sum())
                rich[i] = max(0.15, min(1.0, frag_w / w_tot))
        eff = eff * rich
    return eff.astype(np.float32)


def sample_bag_view(scans: np.ndarray, adduct_ids: np.ndarray, rng: np.random.Generator, max_scans: int = 4) -> np.ndarray:
    if len(scans) <= 1:
        return scans
    mode_p = rng.random()
    if mode_p < 0.15:
        return scans[rng.integers(0, len(scans), size=1)]
    if mode_p < 0.35:
        ads = adduct_ids[scans]
        u = np.unique(ads)
        chosen = u[rng.integers(0, len(u))]
        scans = scans[ads == chosen]
    k = min(len(scans), max_scans)
    if len(scans) > k:
        idx = rng.choice(len(scans), size=k, replace=False)
        idx.sort()
        return scans[idx]
    return scans


def extract_and_augment_bag(
    spectra: SpectrumStore,
    scan_ids: np.ndarray,
    rng: np.random.Generator | None,
    *,
    max_peaks: int = 128,
    p_floor: float = 0.5,
    floor_lo: float = 0.002,
    floor_hi: float = 0.03,
    p_ce_drop: float = 0.25,
    ce_bag_std: float = 4.0,
    ce_scan_std: float = 1.5,
    training: bool = True,
    richness_weight: bool = False,
    pre_denoise_abc_iso: bool = False,
    prioritize_denoise_abc_iso: bool = False,
) -> dict[str, list | np.ndarray]:
    n = len(scan_ids)
    apply_floor = bool(training and rng is not None and rng.random() < p_floor)
    floor_cut = float(math.exp(rng.uniform(math.log(floor_lo), math.log(floor_hi)))) if apply_floor else 0.0
    drop_ce = bool(training and rng is not None and rng.random() < p_ce_drop)
    bag_ce_shift = float(rng.normal(0.0, ce_bag_std)) if (training and rng is not None and ce_bag_std > 0.0) else 0.0

    mzs: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    feats: list[np.ndarray] = []
    adduct_id = np.empty(n, dtype=np.int32)
    charge = np.empty(n, dtype=np.int8)
    pmz = np.empty(n, dtype=np.float64)
    car_mass = np.empty(n, dtype=np.float64)
    car_h = np.empty(n, dtype=np.int8)
    ce_in = np.empty((n, MAX_CE_VALUES), dtype=np.float32)
    ce_true = np.empty((n, MAX_CE_VALUES), dtype=np.float32)

    ad_vocab = spectra.adducts
    if not hasattr(spectra, "_isophys_carrier_h"):
        ch = np.zeros(len(ad_vocab.names), dtype=np.int8)
        for i, name in enumerate(ad_vocab.names):
            _, car = adduct_carrier(name)
            ch[i] = int(car.get("H", 0)) if car else 0
        spectra._isophys_carrier_h = ch
    ch_table = spectra._isophys_carrier_h

    for idx, sid in enumerate(scan_ids.tolist()):
        aid = int(spectra.adduct_id[sid])
        if aid < 0:
            raise ValueError(f"Scan {sid} has invalid adduct_id={aid}")
        ch_i = int(ad_vocab.charge[aid])
        adduct_id[idx] = aid
        charge[idx] = ch_i
        p_m = float(spectra.precursor_mz[sid])
        pmz[idx] = p_m
        car_mass[idx] = float(ad_vocab.carrier_mass[aid])
        car_h[idx] = int(ch_table[aid])

        mz_raw, it_raw = spectra.peaks(int(sid))
        mz_arr = np.asarray(mz_raw, dtype=np.float64)
        it_arr = np.asarray(it_raw, dtype=np.float32)
        ok = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0.0) & (mz_arr > 1.0)
        mz_arr, it_arr = mz_arr[ok], it_arr[ok]
        if len(mz_arr) > 0:
            if pre_denoise_abc_iso:
                mz_arr, it_arr = denoise_peaks_abc_iso_np(mz_arr, it_arr, p_m, ch_i)
            top = float(it_arr.max())
            if apply_floor and len(mz_arr) > 2:
                rel = it_arr / max(top, 1e-12)
                keep_f = rel >= floor_cut
                if int(keep_f.sum()) >= 2:
                    mz_arr, it_arr = mz_arr[keep_f], it_arr[keep_f]
                else:
                    top2 = np.sort(np.argpartition(-it_arr, min(2, len(it_arr) - 1))[:2])
                    mz_arr, it_arr = mz_arr[top2], it_arr[top2]
            if len(mz_arr) > max_peaks:
                if prioritize_denoise_abc_iso and not pre_denoise_abc_iso:
                    keep_dn = denoise_keep_mask_abc_iso_np(mz_arr, it_arr, p_m, ch_i)
                    k_idx = np.flatnonzero(keep_dn)
                    if len(k_idx) > max_peaks:
                        top_k = np.sort(k_idx[np.argpartition(-it_arr[k_idx], max_peaks)[:max_peaks]])
                    elif len(k_idx) == max_peaks:
                        top_k = np.sort(k_idx)
                    elif len(k_idx) >= 2:
                        d_idx = np.flatnonzero(~keep_dn)
                        rem = max_peaks - len(k_idx)
                        sel_d = d_idx if len(d_idx) <= rem else d_idx[np.argpartition(-it_arr[d_idx], rem)[:rem]]
                        top_k = np.sort(np.concatenate([k_idx, sel_d]))
                    else:
                        top_k = np.sort(np.argpartition(-it_arr, max_peaks)[:max_peaks])
                else:
                    top_k = np.sort(np.argpartition(-it_arr, max_peaks)[:max_peaks])
                mz_arr, it_arr = mz_arr[top_k], it_arr[top_k]
            order = np.argsort(mz_arr, kind="mergesort")
            mz_arr, it_arr = mz_arr[order], it_arr[order]
            w_arr = np.sqrt(it_arr.astype(np.float64))
            w_arr = (w_arr / max(float(w_arr.sum()), 1e-12)).astype(np.float32)
            f_arr = peak_features(mz_arr, it_arr, p_m, MATCH_PPM, MATCH_ABS)
        else:
            mz_arr = np.array([max(p_m, 100.0)], dtype=np.float64)
            w_arr = np.array([1.0], dtype=np.float32)
            f_arr = peak_features(mz_arr, np.array([1.0], dtype=np.float32), p_m, MATCH_PPM, MATCH_ABS)

        mzs.append(mz_arr)
        ws.append(w_arr)
        feats.append(f_arr)

        c_raw = np.asarray(spectra.ce[sid], dtype=np.float32).copy()
        ce_true[idx] = c_raw
        if drop_ce:
            ce_in[idx] = np.nan
        else:
            c_aug = c_raw.copy()
            fin = np.isfinite(c_aug) & (c_aug > 0.0)
            if training and rng is not None and fin.any():
                scan_jit = float(rng.normal(0.0, ce_scan_std)) if ce_scan_std > 0.0 else 0.0
                c_aug[fin] = np.clip(c_aug[fin] + bag_ce_shift + scan_jit, 2.0, 200.0)
            ce_in[idx] = c_aug

    eff_w = compute_eff_scan_weights(mzs, ws, pmzs=pmz, richness_weight=richness_weight)
    return {
        "mzs": mzs,
        "ws": ws,
        "feats": feats,
        "adduct_id": adduct_id,
        "charge": charge,
        "pmz": pmz,
        "carrier_mass": car_mass,
        "carrier_h": car_h,
        "ce": ce_in,
        "ce_true": ce_true,
        "eff_w": eff_w,
    }


def extract_bag_from_raw_scans(
    raw_scans: list[dict],
    adduct_names: tuple[str, ...],
    *,
    max_peaks: int = 128,
    richness_weight: bool = False,
    pre_denoise_abc_iso: bool = False,
    prioritize_denoise_abc_iso: bool = False,
) -> dict[str, list | np.ndarray]:
    n = len(raw_scans)
    ad_map = {name: i for i, name in enumerate(adduct_names)}
    mzs: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    feats: list[np.ndarray] = []
    adduct_id = np.empty(n, dtype=np.int32)
    charge = np.empty(n, dtype=np.int8)
    pmz = np.empty(n, dtype=np.float64)
    car_mass = np.empty(n, dtype=np.float64)
    car_h = np.empty(n, dtype=np.int8)
    ce_in = np.full((n, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce_true = np.full((n, MAX_CE_VALUES), np.nan, dtype=np.float32)

    for idx, sc in enumerate(raw_scans):
        ad_str = str(sc.get("adduct") or "[M+H]+")
        adduct_id[idx] = ad_map.get(ad_str, -1)
        parsed = parse_adduct(ad_str)
        if parsed is not None:
            ch_i = int(parsed.charge)
            _, car_dict = adduct_carrier(ad_str)
            car_mass[idx] = float(formula_mass(car_dict)) if car_dict is not None else float("nan")
            car_h[idx] = int(car_dict.get("H", 0)) if car_dict is not None else 0
        else:
            ch_i = 1 if "+" in ad_str else -1
            car_mass[idx] = float("nan")
            car_h[idx] = 0
        charge[idx] = ch_i

        mz_arr = np.asarray(sc["mz"], dtype=np.float64)
        it_arr = np.asarray(sc["intensity"], dtype=np.float32)
        p_m_raw = float(sc["precursor_mz"])
        has_pmz = math.isfinite(p_m_raw) and p_m_raw > 0.0
        p_m = p_m_raw if has_pmz else 100.0
        ok = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0.0) & (mz_arr > 1.0)
        if has_pmz:
            ok = ok & (mz_arr <= p_m_raw + 2.5)
        mz_arr, it_arr = mz_arr[ok], it_arr[ok]
        pmz[idx] = p_m
        if len(mz_arr) > 0:
            if pre_denoise_abc_iso:
                mz_arr, it_arr = denoise_peaks_abc_iso_np(mz_arr, it_arr, p_m_raw, ch_i)
            if len(mz_arr) > max_peaks:
                if prioritize_denoise_abc_iso and not pre_denoise_abc_iso:
                    keep_dn = denoise_keep_mask_abc_iso_np(mz_arr, it_arr, p_m_raw, ch_i)
                    k_idx = np.flatnonzero(keep_dn)
                    if len(k_idx) > max_peaks:
                        top_k = np.sort(k_idx[np.argpartition(-it_arr[k_idx], max_peaks)[:max_peaks]])
                    elif len(k_idx) == max_peaks:
                        top_k = np.sort(k_idx)
                    elif len(k_idx) >= 2:
                        d_idx = np.flatnonzero(~keep_dn)
                        rem = max_peaks - len(k_idx)
                        sel_d = d_idx if len(d_idx) <= rem else d_idx[np.argpartition(-it_arr[d_idx], rem)[:rem]]
                        top_k = np.sort(np.concatenate([k_idx, sel_d]))
                    else:
                        top_k = np.sort(np.argpartition(-it_arr, max_peaks)[:max_peaks])
                else:
                    top_k = np.sort(np.argpartition(-it_arr, max_peaks)[:max_peaks])
                mz_arr, it_arr = mz_arr[top_k], it_arr[top_k]
            order = np.argsort(mz_arr, kind="mergesort")
            mz_arr, it_arr = mz_arr[order], it_arr[order]
            w_arr = np.sqrt(it_arr.astype(np.float64))
            w_arr = (w_arr / max(float(w_arr.sum()), 1e-12)).astype(np.float32)
            f_arr = peak_features(mz_arr, it_arr, p_m, MATCH_PPM, MATCH_ABS)
        else:
            mz_arr = np.array([max(p_m, 100.0)], dtype=np.float64)
            w_arr = np.array([1.0], dtype=np.float32)
            f_arr = peak_features(mz_arr, np.array([1.0], dtype=np.float32), p_m, MATCH_PPM, MATCH_ABS)
        mzs.append(mz_arr)
        ws.append(w_arr)
        feats.append(f_arr)

        ce_raw = sc.get("ce")
        if ce_raw is not None:
            vals = (
                [float(ce_raw)]
                if isinstance(ce_raw, (int, float, np.number))
                else [float(x) for x in ce_raw if x is not None]
            )
            vals = [v for v in vals if math.isfinite(v) and v > 0.0][:MAX_CE_VALUES]
            for j, v_ce in enumerate(vals):
                ce_in[idx, j] = v_ce
                ce_true[idx, j] = v_ce

    eff_w = compute_eff_scan_weights(mzs, ws, pmzs=pmz, richness_weight=richness_weight)
    return {
        "mzs": mzs,
        "ws": ws,
        "feats": feats,
        "adduct_id": adduct_id,
        "charge": charge,
        "pmz": pmz,
        "carrier_mass": car_mass,
        "carrier_h": car_h,
        "ce": ce_in,
        "ce_true": ce_true,
        "eff_w": eff_w,
    }


def mol_record_from_store(store: MolStore, idx: int) -> MolRecord:
    return store.record(int(idx))


def make_static_shape(
    *,
    phase: int,
    pair_budget: int,
    row_len: int = 256,
    chunk_len: int = 256,
    edges_per_peak: float = 24.0,
    max_peaks_per_scan: int = 128,
    p1_mols: int = 128,
    p2_mols: int = 96,
) -> RaggedShape:
    up = lambda x: max(64, -(-int(max(x, 1)) // 64) * 64)
    pk_scale = max(1.0, float(max_peaks_per_scan) / 128.0)
    if phase == 1:
        b_scale = min(1.0, max(float(pair_budget) / 800_000.0, 0.25)) if pair_budget < 500_000 else 1.0
        m_scale = (float(p1_mols) / 128.0) * b_scale
        mols = max(32, int(round(128 * m_scale)))
        rows = max(12, int(round(17 * m_scale)))
        frags = up(min(max(pair_budget // 3, int(round(131_072 * m_scale))), int(round(204_800 * m_scale))))
        chunks = frags // chunk_len + rows
        uspectra = max(64, int(round(416 * m_scale)))
        spectra = max(64, int(round(416 * m_scale)))
        upeaks = up(int(round(16_384 * pk_scale * m_scale)))
        peaks = up(int(round(16_384 * pk_scale * m_scale)))
        item_rows = up(min(max(pair_budget // 5, int(round(114_688 * m_scale))), int(round(163_840 * m_scale))))
        pairs_cap = up(min(max(int(pair_budget * 0.65), int(round(458_752 * m_scale))), int(round(557_056 * m_scale))) + 1024)
        formulas = up(int(round(49_152 * m_scale)))
    else:
        m_scale = max(1.0, float(p2_mols) / 96.0)
        mols = int(p2_mols)
        rows = max(18, int(round(17 * m_scale)))
        frags = up(min(max(pair_budget // 4, int(round(204_800 * m_scale))), int(round(229_376 * m_scale))))
        chunks = frags // chunk_len + rows
        uspectra = max(48, int(round(48 * m_scale)))
        spectra = max(512, int(round(512 * m_scale)))
        upeaks = up(int(round(3_584 * pk_scale * m_scale)))
        peaks = up(int(round(28_672 * min(pk_scale, 1.5) * m_scale)))
        item_rows = up(min(max(pair_budget // 4, int(round(163_840 * m_scale))), int(round(212_992 * m_scale))))
        pairs_cap = up(pair_budget + 1024)
        formulas = up(int(round(65_536 * m_scale)))
    bonds = up(mols * 48)
    codes = up(mols * 2048)
    edges = up(int(math.ceil(peaks * edges_per_peak)))
    return RaggedShape(
        rows=rows,
        row_len=row_len,
        chunks=chunks,
        chunk_len=chunk_len,
        mols=mols,
        atoms=rows * row_len,
        bonds=bonds,
        formulas=formulas,
        frags=max(frags, chunks * chunk_len),
        codes=codes,
        uspectra=uspectra,
        upeaks=upeaks,
        spectra=spectra,
        item_rows=item_rows,
        pairs=pairs_cap,
        peaks=peaks,
        edges=edges,
        peak_feats=N_PEAK_FEATURES,
    )


def fits_shape(
    shape: RaggedShape,
    n_mols: int,
    n_atoms: int,
    n_bonds: int,
    n_formulas: int,
    n_frags: int,
    n_codes: int,
    n_uspec: int,
    n_upeaks: int,
    n_inst: int,
    n_item_rows: int,
    n_pairs: int,
    n_peaks: int,
) -> bool:
    return (
        n_mols <= shape.mols
        and n_atoms + n_mols <= shape.rows * (shape.row_len - 16)
        and n_bonds <= shape.bonds
        and n_formulas <= shape.formulas
        and n_frags + shape.rows * shape.chunk_len <= shape.frags
        and n_codes <= shape.codes
        and n_uspec <= shape.uspectra
        and n_upeaks <= shape.upeaks
        and n_inst <= shape.spectra - 1
        and n_item_rows <= shape.item_rows - 1
        and n_pairs <= shape.pairs - 1
        and n_peaks <= shape.peaks - 1
    )


def pack_records_and_scans(
    records: list[MolRecord],
    scans_data: list[dict],
    inst_mol: np.ndarray,
    inst_spec: np.ndarray,
    inst_bag: np.ndarray,
    inst_pair: np.ndarray,
    inst_weight: np.ndarray,
    *,
    row_len: int = 256,
    chunk_len: int = 256,
    edges_per_peak: float = 24.0,
    shape: RaggedShape | None = None,
) -> tuple[dict[str, torch.Tensor], RaggedShape]:
    n_mols = len(records)
    n_inst = len(inst_mol)
    na = np.array([len(r.atom_feat) for r in records], dtype=np.int64)
    nb = np.array([len(r.bonds) for r in records], dtype=np.int64)
    nf = np.array([len(r.frag_lo) for r in records], dtype=np.int64)
    nu = np.array([len(r.formulas) for r in records], dtype=np.int64)
    nc = na * na

    n_uspec = sum(len(s["mzs"]) for s in scans_data)
    s_peaks = np.array([len(m) for s in scans_data for m in s["mzs"]], dtype=np.int64)
    n_upeaks = int(s_peaks.sum())
    n_item_rows = int(nu[inst_mol].sum()) if n_inst else 0
    n_pairs = int(nf[inst_mol].sum()) if n_inst else 0
    n_peaks = int(s_peaks[inst_spec].sum()) if n_inst else 0

    max_rows = shape.rows if shape is not None else max(1, int(np.ceil((na + 1).sum() / row_len)) + n_mols)
    row, off = pack_rows(na + 1, row_len, max_rows)
    n_rows_used = int(row.max()) + 1 if n_mols else 1
    order = np.lexsort((off, row))
    row_total = np.bincount(row, weights=nf, minlength=n_rows_used).astype(np.int64)
    row_padded = ((row_total + chunk_len - 1) // chunk_len) * chunk_len
    n_chunks_used = int((row_padded // chunk_len).sum())
    slot = np.empty(n_mols, dtype=np.int64)
    if n_mols:
        slot[order] = (
            (np.cumsum(row_padded) - row_padded - np.cumsum(row_total) + row_total)[row[order]]
            + np.cumsum(nf[order])
            - nf[order]
        )
    chunk_row_used = np.repeat(np.arange(n_rows_used, dtype=np.int32), (row_padded // chunk_len).astype(np.int64))

    if shape is None:
        up = lambda x: max(64, -(-int(max(x, 1)) // 64) * 64)
        rows_cap = max(n_rows_used, 1)
        chunks_cap = max(n_chunks_used, rows_cap)
        shape = RaggedShape(
            rows=rows_cap,
            row_len=row_len,
            chunks=chunks_cap,
            chunk_len=chunk_len,
            mols=up(n_mols),
            atoms=rows_cap * row_len,
            bonds=up(int(nb.sum())),
            formulas=up(int(nu.sum())),
            frags=max(up(int(nf.sum())), chunks_cap * chunk_len),
            codes=up(int(nc.sum())),
            uspectra=up(n_uspec),
            upeaks=up(n_upeaks),
            spectra=up(n_inst + 1),
            item_rows=up(n_item_rows + 1),
            pairs=up(n_pairs + 1),
            peaks=up(n_peaks + 1),
            edges=up(int(math.ceil(max(n_peaks, 1) * edges_per_peak)) + 256),
            peak_feats=N_PEAK_FEATURES,
        )
    else:
        if n_chunks_used > shape.chunks or int(row_padded.sum()) > shape.frags:
            raise ValueError(f"Batch overflowed static shape chunks/frags ({n_chunks_used}>{shape.chunks}, {int(row_padded.sum())}>{shape.frags})")

    out: dict[str, np.ndarray] = {}
    for name, (dt, dims) in shape.fields().items():
        out[name] = np.zeros(dims, dtype=dt)
    out["n"][:] = (n_mols, n_inst)
    out["m_tok0"][:n_mols] = (row * row_len + off).astype(np.int32)
    out["m_atoms"][:n_mols] = na.astype(np.int32)
    out["m_bonds"][:n_mols] = nb.astype(np.int32)
    out["m_formulas"][:n_mols] = nu.astype(np.int32)
    out["m_frags"][:n_mols] = nf.astype(np.int32)
    out["m_slot0"][:n_mols] = slot.astype(np.int32)
    out["chunk_row"][:n_chunks_used] = chunk_row_used

    a_off = np.r_[0, np.cumsum(na)]
    b_off = np.r_[0, np.cumsum(nb)]
    u_off = np.r_[0, np.cumsum(nu)]
    f_off = np.r_[0, np.cumsum(nf)]
    c_off = np.r_[0, np.cumsum(nc)]

    if n_mols:
        tot_a, tot_b, tot_u, tot_f, tot_c = int(a_off[-1]), int(b_off[-1]), int(u_off[-1]), int(f_off[-1]), int(c_off[-1])
        af = np.concatenate([r.atom_feat for r in records], axis=0) if tot_a else np.zeros((0, N_ATOM_FEAT), np.int8)
        bd = np.concatenate([r.bonds for r in records], axis=0) if tot_b else np.zeros((0, 2), np.int16)
        bf = np.concatenate([r.bond_feat for r in records], axis=0) if tot_b else np.zeros((0, N_BOND_FEAT), np.int8)
        fm = np.concatenate([r.formulas for r in records], axis=0) if tot_u else np.zeros((0, 16), np.int16)
        fmass = np.concatenate([r.formula_mass for r in records], axis=0) if tot_u else np.zeros((0,), np.float64)
        flo = np.concatenate([r.frag_lo for r in records], axis=0) if tot_f else np.zeros((0,), np.uint64)
        fhi = np.concatenate([r.frag_hi for r in records], axis=0) if tot_f else np.zeros((0,), np.uint64)
        fcuts = np.concatenate([r.frag_cuts for r in records], axis=0) if tot_f else np.zeros((0,), np.int8)
        fcb = np.concatenate([r.frag_cut_bonds for r in records], axis=0) if tot_f else np.zeros((0, MAX_K), np.int16)
        fform = np.concatenate([r.frag_formula for r in records], axis=0).astype(np.int32) if tot_f else np.zeros((0,), np.int32)

        if tot_u:
            ord_u = _sort_formulas(u_off.astype(np.int64), f_off.astype(np.int64), fmass, fform)
            fm = fm[ord_u]
            fmass = fmass[ord_u]
        code = np.empty(tot_c, dtype=np.uint8)
        if tot_c:
            bt = bf[:, 0].astype(np.int64) if tot_b else np.zeros(0, np.int64)
            _pair_codes(na, b_off.astype(np.int64), bd, bt, c_off.astype(np.int64), code)

        out["atom_feat"][:tot_a] = af
        out["bonds"][:tot_b] = bd
        out["bond_feat"][:tot_b] = bf
        out["formulas"][:tot_u] = fm
        out["formula_mass"][:tot_u] = fmass
        out["frag_lo"][:tot_f] = flo.view(np.int64)
        out["frag_hi"][:tot_f] = fhi.view(np.int64)
        out["frag_cuts"][:tot_f] = fcuts
        out["frag_cut_bonds"][:tot_f] = fcb
        out["frag_formula"][:tot_f] = fform
        out["code"][:tot_c] = code

    s_ce_true = np.full((shape.uspectra, MAX_CE_VALUES), np.nan, dtype=np.float32)
    out["s_ce"][:] = np.nan
    s_pos = 0
    p_pos = 0
    for sd in scans_data:
        ns = len(sd["mzs"])
        out["s_adduct"][s_pos : s_pos + ns] = sd["adduct_id"]
        out["s_charge"][s_pos : s_pos + ns] = sd["charge"]
        out["s_ce"][s_pos : s_pos + ns] = sd["ce"]
        s_ce_true[s_pos : s_pos + ns] = sd["ce_true"]
        out["s_pmz"][s_pos : s_pos + ns] = sd["pmz"]
        out["s_carrier_mass"][s_pos : s_pos + ns] = sd["carrier_mass"]
        out["s_carrier_h"][s_pos : s_pos + ns] = sd["carrier_h"]
        for m_arr, w_arr, f_arr in zip(sd["mzs"], sd["ws"], sd["feats"], strict=True):
            lp = len(m_arr)
            out["s_peaks"][s_pos] = lp
            out["p_mz"][p_pos : p_pos + lp] = m_arr
            out["p_w"][p_pos : p_pos + lp] = w_arr
            out["p_feat"][p_pos : p_pos + lp] = f_arr
            p_pos += lp
            s_pos += 1

    out["i_mol"][:n_inst] = inst_mol.astype(np.int32)
    out["i_spec"][:n_inst] = inst_spec.astype(np.int32)

    i_bag = np.zeros(shape.spectra, dtype=np.int32)
    i_pair = np.zeros(shape.spectra, dtype=np.int32)
    i_weight = np.zeros(shape.spectra, dtype=np.float32)
    i_bag[:n_inst] = inst_bag.astype(np.int32)
    i_pair[:n_inst] = inst_pair.astype(np.int32)
    i_weight[:n_inst] = inst_weight.astype(np.float32)

    tensors = {k: torch.from_numpy(v) for k, v in out.items()}
    tensors["s_ce_true"] = torch.from_numpy(s_ce_true)
    tensors["i_bag"] = torch.from_numpy(i_bag)
    tensors["i_pair"] = torch.from_numpy(i_pair)
    tensors["i_weight"] = torch.from_numpy(i_weight)
    return tensors, shape


def _max_tanimoto_to_group(cand_fp: np.ndarray, held_fps: np.ndarray) -> float:
    if len(held_fps) == 0:
        return 0.0
    c_bits = int(np.bitwise_count(cand_fp).sum())
    if c_bits == 0:
        return 0.0
    inter = np.bitwise_count(held_fps & cand_fp[None, :]).sum(axis=1)
    h_bits = np.bitwise_count(held_fps).sum(axis=1)
    union = np.maximum(c_bits + h_bits - inter, 1)
    return float((inter / union).max())


def build_negative_bank(
    fold: FoldData,
    out_path: Path,
    *,
    k_pool: int = 32,
    wrong_formula_frac: float = 0.20,
    seed: int = 42,
    workers: int = 4,
    tanimoto_cutoff: float = 0.65,
    s1_hard_dir: Path | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iso = IsomerStore(unmasked=True)
    n_iso_rows = len(iso.ident)
    s1_hard_by_mol: dict[int, np.ndarray] = {}
    if s1_hard_dir is not None:
        meta_p = s1_hard_dir / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"missing s1_hard meta.json at {meta_p}")
        meta = json.loads(meta_p.read_text())
        if meta.get("fold_generation") != fold.generation:
            raise ValueError(f"s1_hard fold_generation mismatch: {meta.get('fold_generation')} vs {fold.generation}")
        if int(meta.get("held", -999)) != int(fold.held):
            raise ValueError(f"s1_hard held fold mismatch: {meta.get('held')} vs {fold.held}")
        h_bags = np.load(s1_hard_dir / "bags.npy")
        h_rows = np.load(s1_hard_dir / "hard.npy", mmap_mode="r")
        for bi, b_val in enumerate(h_bags.tolist()):
            b_i = int(b_val)
            if 0 <= b_i < len(fold.bag_mol):
                mid_h = int(fold.bag_mol[b_i])
                if fold.fit_mol_mask[mid_h] and mid_h not in s1_hard_by_mol:
                    s1_hard_by_mol[mid_h] = np.asarray(h_rows[bi], dtype=np.int64)
    knn = np.load(ROOT / "data/e2s/isomers/anchors/knn.npy", mmap_mode="r")
    a_group = np.load(ROOT / "data/e2s/isomers/anchors/group.npy", mmap_mode="r")
    a_own = np.load(ROOT / "data/e2s/isomers/anchors/own.npy", mmap_mode="r")
    a_fp = np.load(ROOT / "data/e2s/isomers/anchors/fp.npy", mmap_mode="r")
    group_off = iso.group_off
    group_rep = iso.group_rep
    group_mass = iso.group_mass
    ik14 = iso.ik14
    skel = iso.skel
    ident = iso.ident
    iso_fp = iso.fp

    blocked_mols = np.flatnonzero(fold.held_mol_mask | fold.buf_mol_mask)
    held_mols = np.flatnonzero(fold.held_mol_mask)
    blocked_rows_list = []
    own_b = np.asarray(a_own[blocked_mols], dtype=np.int64)
    own_b = own_b[own_b >= 0]
    if len(own_b):
        blocked_rows_list.append(own_b)
    knn_b = np.asarray(knn[blocked_mols], dtype=np.int64).ravel()
    knn_b = knn_b[knn_b >= 0]
    if len(knn_b):
        blocked_rows_list.append(knn_b)
    blocked_ident_set: set[int] = set()
    if blocked_rows_list:
        all_br = np.unique(np.concatenate(blocked_rows_list))
        blocked_ident_set = set(int(x) for x in np.unique(ident[all_br]).tolist())

    held_fp_by_group: dict[int, np.ndarray] = {}
    hg = np.asarray(a_group[held_mols], dtype=np.int64)
    for g_val in np.unique(hg[hg >= 0]).tolist():
        mids_g = held_mols[hg == g_val]
        held_fp_by_group[int(g_val)] = np.asarray(a_fp[mids_g], dtype=np.uint64)

    n_mols = len(fold.fit_mol_mask)
    fit_mols = np.flatnonzero(fold.fit_mol_mask)
    k_over = k_pool * 2
    raw_iso_rows = np.full((n_mols, k_over), -1, dtype=np.int64)
    raw_strata = np.full((n_mols, k_over), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)

    n_wf_over = int(round(k_over * wrong_formula_frac))
    n_sf_over = k_over - n_wf_over
    n_hard_over = max(4, (n_sf_over * 5) // 10)
    n_med_cap = max(n_hard_over + 2, (n_sf_over * 8) // 10)
    held_ik = fold.held_ik14_set
    held_sk = fold.held_skel_set

    def _row_ok(r: int, anchor_ks: frozenset[bytes], anchor_id: int, anchor_sk: int) -> bool:
        if r < 0 or r >= n_iso_rows:
            return False
        rid = int(ident[r])
        if rid == anchor_id or rid in blocked_ident_set:
            return False
        ik = bytes(ik14[r])
        if ik in anchor_ks or ik in held_ik:
            return False
        sk = int(skel[r])
        if sk != 0 and (sk in held_sk or sk == anchor_sk):
            return False
        return True

    mol_skel = fold.mol_skel
    for mid in fit_mols.tolist():
        anchor_ks = fold.mol_all_ik14s[mid]
        own_r = int(a_own[mid])
        anchor_id = int(ident[own_r]) if own_r >= 0 else -1
        anchor_sk = int(mol_skel[mid])
        chosen: list[int] = []
        chosen_st: list[int] = []
        seen: set[int] = set()

        kr = np.asarray(knn[mid], dtype=np.int64)
        s1_r = s1_hard_by_mol.get(mid)
        if s1_r is not None:
            slices_cfg = ((0, s1_r[:48], n_hard_over), (1, kr[:48], n_med_cap))
        else:
            slices_cfg = ((0, kr[:24], n_hard_over), (1, kr[24:64], n_med_cap))
        for st_id, pool_slice, cap in slices_cfg:
            for r in pool_slice.tolist():
                if len(chosen) >= cap:
                    break
                if r in seen or not _row_ok(r, anchor_ks, anchor_id, anchor_sk):
                    continue
                chosen.append(r)
                chosen_st.append(st_id)
                seen.add(r)

        g = int(a_group[mid])
        if g >= 0 and len(chosen) < n_sf_over:
            lo = int(group_off[g])
            nr = int(group_rep[g])
            for _ in range(96):
                if len(chosen) >= n_sf_over or nr <= 0:
                    break
                r = lo + int(rng.integers(0, nr))
                if r in seen or not _row_ok(r, anchor_ks, anchor_id, anchor_sk):
                    continue
                chosen.append(r)
                chosen_st.append(2)
                seen.add(r)

        if n_wf_over > 0 and g >= 0:
            gm = float(group_mass[g])
            tol = max(10e-6 * gm, 0.002)
            g_lo = int(np.searchsorted(group_mass, gm - tol, side="left"))
            g_hi = int(np.searchsorted(group_mass, gm + tol, side="right"))
            if g_hi > g_lo + 1:
                for _ in range(96):
                    if len(chosen) >= k_over:
                        break
                    gg = int(rng.integers(g_lo, g_hi))
                    if gg == g:
                        continue
                    nr = int(group_rep[gg])
                    if nr <= 0:
                        continue
                    r = int(group_off[gg]) + int(rng.integers(0, nr))
                    if r in seen or not _row_ok(r, anchor_ks, anchor_id, anchor_sk):
                        continue
                    chosen.append(r)
                    chosen_st.append(3)
                    seen.add(r)

        if chosen:
            raw_iso_rows[mid, : len(chosen)] = np.asarray(chosen, dtype=np.int64)
            raw_strata[mid, : len(chosen)] = np.asarray(chosen_st, dtype=np.int8)

    uniq_iso = np.unique(raw_iso_rows[raw_iso_rows >= 0])
    neg_iso_rows = np.full((n_mols, k_pool), -1, dtype=np.int64)
    neg_cache_rows = np.full((n_mols, k_pool), -1, dtype=np.int64)
    neg_strata = np.full((n_mols, k_pool), -1, dtype=np.int8)
    neg_ik14_hash = np.zeros((n_mols, k_pool), dtype=np.uint64)
    uniq_cache_list: list[int] = []
    uniq_smiles_list: list[str] = []
    cache_seen: set[int] = set()

    if len(uniq_iso) > 0:
        cache = mol_cache()
        iso_to_cache = np.full(len(uniq_iso), -1, dtype=np.int64)
        uniq_ik_hash = np.zeros(len(uniq_iso), dtype=np.uint64)
        uniq_mks = np.zeros(len(uniq_iso), dtype="S14")
        at_k = np.searchsorted(iso.key_rows, uniq_iso)
        has_k = at_k < len(iso.key_rows)
        has_k[has_k] = iso.key_rows[at_k[has_k]] == uniq_iso[has_k]
        uniq_mks[has_k] = iso.key[at_k[has_k]]
        u_sk = skel[uniq_iso]
        corpus_sk = np.unique(fold.mol_skel[fold.mol_skel != 0])
        need_mk = (~has_k) & ((u_sk == 0) | np.isin(u_sk, corpus_sk))
        if need_mk.any():
            uniq_mks[need_mk] = iso.metric_keys(uniq_iso[need_mk], workers=workers)

        uniq_groups = iso.group_of(uniq_iso)
        chunk_sz = 500_000
        for lo_c in range(0, len(uniq_iso), chunk_sz):
            hi_c = min(lo_c + chunk_sz, len(uniq_iso))
            sub_rows = uniq_iso[lo_c:hi_c]
            sub_smis = iso.smiles(sub_rows)
            found_df = cache.found(pl.Series("smiles", sub_smis))
            smi_to_cache = dict(zip(found_df["smiles"].to_list(), found_df["row"].to_list(), strict=True))
            sub_mks = uniq_mks[lo_c:hi_c].tolist()
            sub_grps = uniq_groups[lo_c:hi_c].tolist()
            for j, (s, mk_b, g_u) in enumerate(zip(sub_smis, sub_mks, sub_grps, strict=True)):
                c_row = smi_to_cache.get(s, -1)
                if c_row < 0:
                    continue
                if mk_b and mk_b in held_ik:
                    continue
                h_fps = held_fp_by_group.get(int(g_u))
                if h_fps is not None and _max_tanimoto_to_group(np.asarray(iso_fp[int(sub_rows[j])], dtype=np.uint64), h_fps) >= tanimoto_cutoff:
                    continue
                iso_to_cache[lo_c + j] = int(c_row)
                ik_b = bytes(ik14[int(sub_rows[j])])
                uniq_ik_hash[lo_c + j] = hash_ik14_bytes(mk_b if mk_b else ik_b)
                if int(c_row) not in cache_seen:
                    cache_seen.add(int(c_row))
                    uniq_cache_list.append(int(c_row))
                    uniq_smiles_list.append(s)

        for mid in fit_mols.tolist():
            anchor_ks = fold.mol_all_ik14s[mid]
            row_r = raw_iso_rows[mid]
            row_st = raw_strata[mid]
            valid_mask = row_r >= 0
            valid_r = row_r[valid_mask]
            valid_st = row_st[valid_mask]
            if len(valid_r) == 0:
                continue
            idxs = np.searchsorted(uniq_iso, valid_r)
            kept_iso = []
            kept_cache = []
            kept_st = []
            kept_ikh = []
            n_wf_cap = max(1, int(round(k_pool * wrong_formula_frac))) if wrong_formula_frac > 0.0 else 0
            n_sf_cap = k_pool - n_wf_cap
            n_s0 = max(2, (n_sf_cap * 55) // 100)
            n_s1 = max(1, (n_sf_cap * 28) // 100)
            st_caps = {0: n_s0, 1: n_s1, 2: max(1, n_sf_cap - n_s0 - n_s1), 3: n_wf_cap}
            st_cnt = {0: 0, 1: 0, 2: 0, 3: 0}
            overflow: list[tuple[int, int, int, np.uint64]] = []
            for r_val, st_val, u_idx in zip(valid_r.tolist(), valid_st.tolist(), idxs.tolist(), strict=True):
                c_row = int(iso_to_cache[u_idx])
                if c_row < 0:
                    continue
                mk_u = bytes(uniq_mks[u_idx])
                if mk_u and mk_u in anchor_ks:
                    continue
                if st_cnt[st_val] < st_caps[st_val] and len(kept_iso) < k_pool:
                    kept_iso.append(r_val)
                    kept_cache.append(c_row)
                    kept_st.append(st_val)
                    kept_ikh.append(uniq_ik_hash[u_idx])
                    st_cnt[st_val] += 1
                else:
                    overflow.append((r_val, c_row, st_val, uniq_ik_hash[u_idx]))
            for r_val, c_row, st_val, ikh_u in overflow:
                if len(kept_iso) >= k_pool:
                    break
                kept_iso.append(r_val)
                kept_cache.append(c_row)
                kept_st.append(st_val)
                kept_ikh.append(ikh_u)
            if kept_iso:
                n_k = len(kept_iso)
                neg_iso_rows[mid, :n_k] = np.asarray(kept_iso, dtype=np.int64)
                neg_cache_rows[mid, :n_k] = np.asarray(kept_cache, dtype=np.int64)
                neg_strata[mid, :n_k] = np.asarray(kept_st, dtype=np.int8)
                neg_ik14_hash[mid, :n_k] = np.asarray(kept_ikh, dtype=np.uint64)

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        schema=np.array(NEG_BANK_SCHEMA),
        held=np.array(fold.held, dtype=np.int64),
        neg_cache_rows=neg_cache_rows,
        neg_iso_rows=neg_iso_rows,
        neg_strata=neg_strata,
        neg_ik14_hash=neg_ik14_hash,
        uniq_cache_rows=np.asarray(uniq_cache_list, dtype=np.int64),
        uniq_smiles=np.asarray(uniq_smiles_list, dtype=object),
    )
    tmp.replace(out_path)
    return out_path


class IndexedNegativeStore:
    def __init__(self, bank_path: Path, *, heavy_3cut: bool = True):
        mm_dir = bank_path.with_suffix(".mmap")
        if mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            schema = (mm_dir / "schema.txt").read_text().strip()
            if schema not in NEG_BANK_SCHEMAS_OK:
                raise ValueError(f"Mismatched negative bank schema in {mm_dir}: {schema!r}")
            self.schema = schema
            self.neg_cache_rows = np.load(mm_dir / "neg_cache_rows.npy", mmap_mode="r")
            self.neg_strata = np.load(mm_dir / "neg_strata.npy", mmap_mode="r") if (mm_dir / "neg_strata.npy").is_file() else None
            self.neg_ik14_hash = np.load(mm_dir / "neg_ik14_hash.npy", mmap_mode="r") if (mm_dir / "neg_ik14_hash.npy").is_file() else None
            self.uniq_cache_rows_sorted = np.load(mm_dir / "uniq_cache_rows_sorted.npy", mmap_mode="r") if (mm_dir / "uniq_cache_rows_sorted.npy").is_file() else None
            self.uniq_cache_rows_orig = np.load(mm_dir / "uniq_cache_rows_orig.npy", mmap_mode="r") if (mm_dir / "uniq_cache_rows_orig.npy").is_file() else None
            for arr_m in (
                self.neg_cache_rows,
                self.neg_strata,
                self.neg_ik14_hash,
                self.uniq_cache_rows_sorted,
                self.uniq_cache_rows_orig,
            ):
                if arr_m is not None:
                    random_access(arr_m)
        else:
            data = np.load(bank_path, allow_pickle=True)
            schema = str(data["schema"].item())
            if schema not in NEG_BANK_SCHEMAS_OK:
                raise ValueError(f"Mismatched negative bank schema in {bank_path}: {schema!r}")
            self.schema = schema
            self.neg_cache_rows = np.asarray(data["neg_cache_rows"], dtype=np.int64)
            self.neg_strata = np.asarray(data["neg_strata"], dtype=np.int8) if "neg_strata" in data.files else None
            self.neg_ik14_hash = np.asarray(data["neg_ik14_hash"], dtype=np.uint64) if "neg_ik14_hash" in data.files else None
            if "uniq_cache_rows" in data.files:
                ucr = np.asarray(data["uniq_cache_rows"], dtype=np.int64)
                ord_ = np.argsort(ucr, kind="mergesort")
                self.uniq_cache_rows_sorted = ucr[ord_]
                self.uniq_cache_rows_orig = ord_.astype(np.int32)
            else:
                self.uniq_cache_rows_sorted = None
                self.uniq_cache_rows_orig = None
        self.cache = mol_cache()
        self.store = (
            Heavy3CutMolStore(self.cache, persistent=True, max_cache_bytes=64 << 20)
            if heavy_3cut
            else MolStore(self.cache)
        )

    def lookup_cache_row_pos(self, c_row: int) -> int:
        if self.uniq_cache_rows_sorted is None or self.uniq_cache_rows_orig is None or len(self.uniq_cache_rows_sorted) == 0:
            return -1
        pos = int(np.searchsorted(self.uniq_cache_rows_sorted, c_row))
        if pos < len(self.uniq_cache_rows_sorted) and int(self.uniq_cache_rows_sorted[pos]) == c_row:
            return int(self.uniq_cache_rows_orig[pos])
        return -1

    @staticmethod
    def ensure_mmap(bank_path: Path) -> Path:
        mm_dir = bank_path.with_suffix(".mmap")
        if mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            return mm_dir
        data = np.load(bank_path, allow_pickle=True)
        schema = str(data["schema"].item())
        tmp_dir = bank_path.with_suffix(".mmap.tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        np.save(tmp_dir / "neg_cache_rows.npy", np.asarray(data["neg_cache_rows"], dtype=np.int64))
        if "neg_strata" in data.files:
            np.save(tmp_dir / "neg_strata.npy", np.asarray(data["neg_strata"], dtype=np.int8))
        if "neg_ik14_hash" in data.files:
            np.save(tmp_dir / "neg_ik14_hash.npy", np.asarray(data["neg_ik14_hash"], dtype=np.uint64))
        if "uniq_cache_rows" in data.files:
            ucr = np.asarray(data["uniq_cache_rows"], dtype=np.int64)
            ord_ = np.argsort(ucr, kind="mergesort")
            np.save(tmp_dir / "uniq_cache_rows_sorted.npy", ucr[ord_])
            np.save(tmp_dir / "uniq_cache_rows_orig.npy", ord_.astype(np.int32))
        (tmp_dir / "schema.txt").write_text(schema + "\n")
        tmp_dir.replace(mm_dir)
        return mm_dir

    def _pick_indices(self, mol_id: int, n_neg: int, rng: np.random.Generator, stratified: bool) -> np.ndarray:
        row = self.neg_cache_rows[mol_id]
        valid_pos = np.flatnonzero(row >= 0)
        if len(valid_pos) == 0:
            return valid_pos
        if len(valid_pos) <= n_neg:
            return valid_pos
        if (not stratified) or (self.neg_strata is None):
            return rng.choice(valid_pos, size=n_neg, replace=False)
        st = self.neg_strata[mol_id, valid_pos]
        s0 = valid_pos[st == 0]
        s1 = valid_pos[st == 1]
        s23 = valid_pos[st >= 2]
        n0 = min(len(s0), max(1, int(round(n_neg * 0.55))))
        n1 = min(len(s1), max(0, int(round(n_neg * 0.25))))
        n23 = min(len(s23), max(0, n_neg - n0 - n1))
        parts: list[np.ndarray] = []
        if n0 > 0:
            parts.append(rng.choice(s0, size=n0, replace=False))
        if n1 > 0:
            parts.append(rng.choice(s1, size=n1, replace=False))
        if n23 > 0:
            parts.append(rng.choice(s23, size=n23, replace=False))
        picked = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        if len(picked) < n_neg:
            rem = np.setdiff1d(valid_pos, picked, assume_unique=True)
            if len(rem) > 0:
                extra = rng.choice(rem, size=min(len(rem), n_neg - len(picked)), replace=False)
                picked = np.concatenate((picked, extra))
        return picked[:n_neg]

    def sample_records(
        self,
        mol_id: int,
        n_neg: int,
        rng: np.random.Generator,
        *,
        stratified: bool = False,
    ) -> list[MolRecord]:
        picks = self._pick_indices(mol_id, n_neg, rng, stratified)
        if len(picks) == 0:
            return []
        row = self.neg_cache_rows[mol_id]
        out: list[MolRecord] = []
        for idx in picks.tolist():
            rec = mol_record_from_store(self.store, int(row[idx]))
            if len(rec.atom_feat) > 0 and len(rec.frag_lo) > 0:
                out.append(rec)
        return out

    def sample_records_with_meta(
        self,
        mol_id: int,
        n_neg: int,
        rng: np.random.Generator,
        *,
        stratified: bool = True,
    ) -> list[tuple[MolRecord, int, int]]:
        picks = self._pick_indices(mol_id, n_neg, rng, stratified)
        if len(picks) == 0:
            return []
        row = self.neg_cache_rows[mol_id]
        ikh_row = self.neg_ik14_hash[mol_id] if self.neg_ik14_hash is not None else None
        out: list[tuple[MolRecord, int, int]] = []
        for idx in picks.tolist():
            c_row = int(row[idx])
            rec = mol_record_from_store(self.store, c_row)
            if len(rec.atom_feat) > 0 and len(rec.frag_lo) > 0:
                ikh = int(ikh_row[idx]) if ikh_row is not None else 0
                out.append((rec, c_row, ikh))
        return out
