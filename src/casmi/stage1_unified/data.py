"""V4-clean per-scan + 10-ppm hard-DB + corpus-vs-corpus dataset for Stage1-Unified v3.

Reuses `casmi.treecross.bienc.prepare_bienc_plan` (100% V4 zero-exposure closure on BOTH owners and decoys,
compact contiguous CountFP + GraphStore) and `GpuFpStore` (zero host I/O FP gathers on GPU), and adds
`build_corpus_negatives` to mix V4-clean corpus-vs-corpus mass-matched hard negatives directly into the
local negative pool so the model cannot exploit a corpus-vs-PubChem shortcut.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

from casmi.inverse.data import FingerprintStore
from casmi.inverse.store import SpectrumPart
from casmi.molgraph import GraphStore
from casmi.spectra import MAX_CE_VALUES
from casmi.stage1_unified.model import ADDUCT_MASS_SHIFT, CORPUS_ADDUCT_ORDER
from casmi.treecross.bienc import (
    DEFAULT_SPECTRA_PART,
    GpuFpStore,
    _madvise_random,
    pack_bienc_molecules,
    prepare_bienc_plan,
)
from casmi.treecross.data import _scan_energy_features

__all__ = [
    "GpuFpStore",
    "UnifiedScanDataset",
    "build_corpus_negatives",
    "compute_minor_adduct_sampling_weights",
    "prepare_bienc_plan",
]

_MAJOR_ADDUCT_IDS: tuple[int, ...] = (
    CORPUS_ADDUCT_ORDER.index("[M+H]+"),
    CORPUS_ADDUCT_ORDER.index("[M-H]-"),
)


def compute_minor_adduct_sampling_weights(
    owner_w: np.ndarray,
    owner_spec_off: np.ndarray,
    owner_spec_rows: np.ndarray,
    sp_add: np.ndarray,
    sp_add_w: np.ndarray,
    minor_adduct_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized owner weights and per-scan adduct weights with minor-adduct upweighting.

    Scans whose adduct is neither `[M+H]+` nor `[M-H]-` (e.g. `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`) have their
    within-owner scan weight scaled by `minor_adduct_mult`, and active owners possessing at least one minor-adduct
    scan have their owner sampling weight scaled by `minor_adduct_mult` (zero-weight owners stay strictly zero).
    """
    ow = np.asarray(owner_w, dtype=np.float64).copy()
    sw = np.asarray(sp_add_w, dtype=np.float64).copy()
    mult = float(minor_adduct_mult)
    if mult <= 0.0:
        raise ValueError(f"minor_adduct_mult must be > 0, got {mult}")
    if mult != 1.0:
        is_minor = ~np.isin(sp_add, _MAJOR_ADDUCT_IDS)
        sw = np.where(is_minor, sw * mult, sw)
        n_owners = len(ow)
        if n_owners > 0 and len(owner_spec_rows) > 0:
            counts = np.diff(owner_spec_off)
            owner_ids = np.repeat(np.arange(n_owners, dtype=np.int64), counts)
            minor_owner_ids = owner_ids[is_minor[owner_spec_rows]]
            if len(minor_owner_ids) > 0:
                has_minor = np.zeros(n_owners, dtype=np.bool_)
                has_minor[minor_owner_ids] = True
                ow = np.where(has_minor, ow * mult, ow)
    ow_sum = float(ow.sum())
    if ow_sum > 0.0:
        ow = ow / ow_sum
    return ow, sw


def build_corpus_negatives(
    plan_dir: Path,
    *,
    max_neg: int = 24,
    ppm_tight: float = 15.0,
    ppm_wide: float = 100.0,
    fallback_da: float = 0.5,
) -> dict:
    """Build V4-clean corpus-vs-corpus mass-matched hard-negative CSR solely from clean training owners.

    Every negative is another clean training owner (`owner_weight > 0`, `key != self_key`, `uid != self_uid`),
    which has already passed `prepare_bienc_plan`'s strict V4 zero-exposure closure (`zero_overlap_verified`).
    Prioritizes closest `|neutral_mass_j - neutral_mass_i|` (same-formula isomers first, then 15-ppm,
    100-ppm, and 0.5-Da fallback). Zero extra molecules added to `fp`/`graph` stores.
    """
    t0 = time.monotonic()
    pd = Path(plan_dir)
    owner_uid = np.load(pd / "owner_uid.npy").astype(np.int32)
    owner_hash = np.load(pd / "owner_hash.npy").astype(np.int64)
    owner_w = np.load(pd / "owner_weight.npy").astype(np.float64)
    owner_spec_off = np.load(pd / "owner_spec_off.npy").astype(np.int64)
    owner_spec_rows = np.load(pd / "owner_spec_rows.npy").astype(np.int64)
    sp_pmz = np.load(pd / "sp_pmz.npy").astype(np.float64)
    sp_add = np.load(pd / "sp_add.npy").astype(np.int64)
    sp_pol = np.load(pd / "sp_pol.npy").astype(np.int64)

    n_owners = len(owner_uid)
    n_add = len(CORPUS_ADDUCT_ORDER)
    shift_lut = np.array([ADDUCT_MASS_SHIFT[nm] for nm in CORPUS_ADDUCT_ORDER], dtype=np.float64)

    # Compute exact neutral mass per owner from its clean scans (median over up to 5 scans)
    owner_mass = np.zeros(n_owners, dtype=np.float64)
    for oid in range(n_owners):
        s0, s1 = int(owner_spec_off[oid]), int(owner_spec_off[oid + 1])
        if s1 <= s0:
            continue
        rows = owner_spec_rows[s0 : min(s1, s0 + 5)]
        pmz_r = sp_pmz[rows]
        add_r = sp_add[rows]
        pol_r = sp_pol[rows]
        known = (add_r >= 0) & (add_r < n_add)
        fb = np.where(pol_r == 1, 1.007276, np.where(pol_r == 0, -1.007276, 0.0))
        sh = np.where(known, shift_lut[np.clip(add_r, 0, n_add - 1)], fb)
        nm = pmz_r - sh
        ok = np.isfinite(nm) & (nm > 10.0)
        if ok.any():
            owner_mass[oid] = float(np.median(nm[ok]))

    active = np.flatnonzero((owner_w > 0.0) & (owner_mass > 10.0))
    act_mass = owner_mass[active]
    ord_m = np.argsort(act_mass, kind="mergesort")
    sorted_oids = active[ord_m]
    sorted_mass = act_mass[ord_m]
    sorted_uid = owner_uid[sorted_oids]
    sorted_hash = owner_hash[sorted_oids]

    off = np.zeros(n_owners + 1, dtype=np.int64)
    out_uids: list[np.ndarray] = []
    out_hashes: list[np.ndarray] = []
    n_with_tight = 0

    for oid in range(n_owners):
        m = float(owner_mass[oid])
        if m <= 10.0 or owner_w[oid] <= 0.0:
            off[oid + 1] = off[oid]
            continue
        self_h = int(owner_hash[oid])
        self_u = int(owner_uid[oid])

        chosen_u: list[int] = []
        chosen_h: list[int] = []
        seen_h = {self_h}
        seen_u = {self_u}

        for wi, tol in enumerate((max(m * ppm_tight * 1e-6, 0.002), max(m * ppm_wide * 1e-6, 0.02), float(fallback_da))):
            lo = int(np.searchsorted(sorted_mass, m - tol, side="left"))
            hi = int(np.searchsorted(sorted_mass, m + tol, side="right"))
            if hi <= lo:
                continue
            cand_m = sorted_mass[lo:hi]
            cand_u = sorted_uid[lo:hi]
            cand_h = sorted_hash[lo:hi]
            dm = np.abs(cand_m - m)
            order = np.argsort(dm, kind="mergesort")
            for idx in order:
                ch = int(cand_h[idx])
                cu = int(cand_u[idx])
                if ch in seen_h or cu in seen_u:
                    continue
                seen_h.add(ch)
                seen_u.add(cu)
                chosen_u.append(cu)
                chosen_h.append(ch)
                if len(chosen_u) >= max_neg:
                    break
            if wi == 0 and len(chosen_u) > 0:
                n_with_tight += 1
            if len(chosen_u) >= max_neg:
                break

        if chosen_u:
            out_uids.append(np.asarray(chosen_u, dtype=np.int32))
            out_hashes.append(np.asarray(chosen_h, dtype=np.int64))
        off[oid + 1] = off[oid] + len(chosen_u)

    c_uid = np.concatenate(out_uids) if out_uids else np.zeros(0, dtype=np.int32)
    c_hash = np.concatenate(out_hashes) if out_hashes else np.zeros(0, dtype=np.int64)
    np.save(pd / "corpus_neg_off.npy", off)
    np.save(pd / "corpus_neg_uid.npy", c_uid)
    np.save(pd / "corpus_neg_hash.npy", c_hash)

    dt = time.monotonic() - t0
    stats = {
        "n_owners": int(n_owners),
        "n_corpus_neg_edges": int(len(c_uid)),
        "owners_with_tight_15ppm": int(n_with_tight),
        "mean_deg": round(float(len(c_uid)) / max(n_owners, 1), 2),
        "seconds": round(dt, 2),
    }
    print(f"[prepare] Built V4-clean corpus-vs-corpus hard negatives: {stats}", flush=True)
    return stats


def _sample_from_csr(
    off: np.ndarray,
    uids: np.ndarray,
    hashes: np.ndarray,
    oid: int,
    n_want: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    lo, hi = int(off[oid]), int(off[oid + 1])
    avail = hi - lo
    if avail <= 0 or n_want <= 0:
        return [], []
    if avail <= n_want:
        idx = np.arange(lo, hi)
    else:
        idx = lo + rng.choice(avail, size=n_want, replace=False)
    return uids[idx].tolist(), hashes[idx].tolist()


class UnifiedScanDataset(IterableDataset):
    """Per-scan + 10-ppm hard-DB batch generator with CE=NaN dropout and optional mass-sorting."""

    def __init__(
        self,
        plan_dir: Path,
        spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
        *,
        batch_size: int = 256,
        k_neg: int = 14,
        n_corpus: int = 6,
        n_mined: int = 3,
        n_foreign: int = 3,
        n_hard: int = 2,
        p_max: int = 92,
        mols_cap: int = 3648,
        graph_rows: int = 896,
        graph_row_len: int = 136,
        ce_dropout: float = 0.35,
        peak_dropout: float = 0.05,
        mass_sort_prob: float = 0.50,
        minor_adduct_mult: float = 1.0,
        gpu_fp: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.plan_dir = Path(plan_dir)
        sp_dir = Path(spectra_part_dir)
        if not sp_dir.is_dir():
            repo_root = Path(__file__).resolve().parents[3]
            if (
                not (repo_root / "data/cache").is_dir()
                and len(repo_root.parents) >= 2
                and (repo_root.parents[1] / "data/cache").is_dir()
                and sp_dir.is_relative_to(repo_root)
            ):
                cand = repo_root.parents[1] / sp_dir.relative_to(repo_root)
                if cand.is_dir():
                    sp_dir = cand
        self.spectra_part_dir = sp_dir
        self.batch_size = int(batch_size)
        self.k_neg = int(k_neg)
        self.n_corpus = int(n_corpus)
        self.n_mined = int(n_mined)
        self.n_foreign = int(n_foreign)
        self.n_hard = int(n_hard)
        self.p_max = int(p_max)
        self.mols_cap = int(mols_cap)
        self.graph_rows = int(graph_rows)
        self.graph_row_len = int(graph_row_len)
        self.ce_dropout = float(ce_dropout)
        self.peak_dropout = float(peak_dropout)
        self.mass_sort_prob = float(mass_sort_prob)
        self.minor_adduct_mult = float(minor_adduct_mult)
        self.gpu_fp = bool(gpu_fp)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * (wid + 1))

        pd = self.plan_dir
        owner_uid = np.load(pd / "owner_uid.npy")
        owner_hash = np.load(pd / "owner_hash.npy")
        owner_w_raw = np.load(pd / "owner_weight.npy").astype(np.float64)
        owner_spec_off = np.load(pd / "owner_spec_off.npy")
        owner_spec_rows = np.load(pd / "owner_spec_rows.npy")
        sp_pmz = np.load(pd / "sp_pmz.npy")
        sp_add = np.load(pd / "sp_add.npy")
        sp_pol = np.load(pd / "sp_pol.npy")
        sp_ce = np.load(pd / "sp_ce.npy")
        sp_add_w_raw = np.load(pd / "sp_add_w.npy")
        owner_w, sp_add_w = compute_minor_adduct_sampling_weights(
            owner_w_raw,
            owner_spec_off,
            owner_spec_rows,
            sp_add,
            sp_add_w_raw,
            minor_adduct_mult=self.minor_adduct_mult,
        )

        mined_off = np.load(pd / "mined_off.npy")
        mined_uid = np.load(pd / "mined_uid.npy", mmap_mode="r")
        mined_hash = np.load(pd / "mined_hash.npy", mmap_mode="r")
        foreign_off = np.load(pd / "foreign_off.npy")
        foreign_uid = np.load(pd / "foreign_uid.npy", mmap_mode="r")
        foreign_hash = np.load(pd / "foreign_hash.npy", mmap_mode="r")
        hard_off = np.load(pd / "hard_off.npy")
        hard_uid = np.load(pd / "hard_uid.npy", mmap_mode="r")
        hard_hash = np.load(pd / "hard_hash.npy", mmap_mode="r")

        corpus_off = corpus_uid = corpus_hash = None
        if self.n_corpus > 0:
            c_off_p = pd / "corpus_neg_off.npy"
            if not c_off_p.is_file():
                raise FileNotFoundError(
                    f"n_corpus={self.n_corpus} requested but {c_off_p} not found; run prepare with build_corpus_negatives"
                )
            corpus_off = np.load(c_off_p)
            corpus_uid = np.load(pd / "corpus_neg_uid.npy", mmap_mode="r")
            corpus_hash = np.load(pd / "corpus_neg_hash.npy", mmap_mode="r")

        sp_part = SpectrumPart.open(self.spectra_part_dir)
        sp_off = sp_part.peak_off
        sp_mz_arr = sp_part.mz
        sp_int_arr = sp_part.inten
        _madvise_random(sp_mz_arr)
        _madvise_random(sp_int_arr)

        fps = None
        if not self.gpu_fp:
            fp_dir = pd / "fp"
            fps = FingerprintStore(
                np.load(fp_dir / "idx.npy", mmap_mode="r"),
                np.load(fp_dir / "val.npy", mmap_mode="r"),
                np.load(fp_dir / "off.npy", mmap_mode="r"),
            )
            _madvise_random(fps.idx)
            _madvise_random(fps.val)

        gr_dir = pd / "graph"
        graphs = GraphStore(
            np.load(gr_dir / "data.npy", mmap_mode="r"),
            np.load(gr_dir / "off.npy", mmap_mode="r"),
        )
        _madvise_random(graphs.data)

        n_owners = len(owner_uid)
        B = self.batch_size
        K = self.k_neg
        P = self.p_max

        while True:
            # 1. Sample B distinct owners (weighted by public/NP, heavy, minor-adduct boosts)
            oids = rng.choice(n_owners, size=B, replace=False, p=owner_w)

            # Pick 1 scan per owner (weighted by sp_add_w)
            p_rows = np.empty(B, dtype=np.int64)
            batch_pmz = np.empty(B, dtype=np.float64)
            for bi, oid in enumerate(oids.tolist()):
                s0, s1 = int(owner_spec_off[oid]), int(owner_spec_off[oid + 1])
                cands = owner_spec_rows[s0:s1]
                if len(cands) == 1:
                    pr = int(cands[0])
                else:
                    sw = sp_add_w[cands].astype(np.float64)
                    sw_sum = float(sw.sum())
                    if sw_sum > 0:
                        pr = int(cands[rng.choice(len(cands), p=sw / sw_sum)])
                    else:
                        pr = int(cands[rng.integers(0, len(cands))])
                p_rows[bi] = pr
                batch_pmz[bi] = float(sp_pmz[pr])

            # With prob mass_sort_prob, sort batch by precursor_mz so roll(1) is mass-local and roll(B//2) is far-mass!
            if rng.random() < self.mass_sort_prob:
                ord_m = np.argsort(batch_pmz, kind="mergesort")
                oids = oids[ord_m]
                p_rows = p_rows[ord_m]
                batch_pmz = batch_pmz[ord_m]

            # 2. Build per-scan peak arrays (B, P)
            mz = np.zeros((B, P), dtype=np.float64)
            w = np.zeros((B, P), dtype=np.float32)
            valid = np.zeros((B, P), dtype=np.bool_)
            adduct = np.zeros(B, dtype=np.int64)
            polarity = np.zeros(B, dtype=np.int64)
            ce = np.full((B, MAX_CE_VALUES), np.nan, dtype=np.float32)
            energy = np.zeros((B, 4), dtype=np.float32)

            drop_ce = rng.random(B) < self.ce_dropout

            for bi in range(B):
                pr = int(p_rows[bi])
                lo, hi = int(sp_off[pr]), int(sp_off[pr + 1])
                if hi > lo:
                    p_mz = np.asarray(sp_mz_arr[lo:hi], dtype=np.float64)
                    # SpectrumPart.inten is ALREADY sqrt(I / I_max); do NOT sqrt again!
                    p_w = np.maximum(np.asarray(sp_int_arr[lo:hi], dtype=np.float32), 0.0)
                    if self.peak_dropout > 0.0 and len(p_w) > 4:
                        keep = rng.random(len(p_w)) >= self.peak_dropout
                        if keep.any():
                            p_mz = p_mz[keep]
                            p_w = p_w[keep]
                    if len(p_w) > P:
                        sel = np.argpartition(p_w, -P)[-P:]
                        sel.sort()
                        p_mz = p_mz[sel]
                        p_w = p_w[sel]
                    s_w = float(p_w.sum())
                    if s_w > 0.0:
                        p_w = p_w / s_w
                        n_pk = len(p_w)
                        mz[bi, :n_pk] = p_mz
                        w[bi, :n_pk] = p_w
                        valid[bi, :n_pk] = True
                        energy[bi] = _scan_energy_features(p_mz, p_w, float(batch_pmz[bi]))

                adduct[bi] = max(int(sp_add[pr]), 0)
                polarity[bi] = int(sp_pol[pr])
                if not drop_ce[bi]:
                    ce[bi] = sp_ce[pr]

            # 3. Assemble unique molecule table: indices 0..B-1 are truths, B..N-1 are deduplicated 10-ppm DB decoys
            truth_uids = owner_uid[oids].astype(np.int64)
            truth_hashes = owner_hash[oids].astype(np.int64)

            mol_uids: list[int] = truth_uids.tolist()
            mol_hashes: list[int] = truth_hashes.tolist()
            uid_to_slot: dict[int, int] = {}
            for bi, u in enumerate(mol_uids):
                if u not in uid_to_slot:
                    uid_to_slot[u] = bi

            cand_slot = np.zeros((B, 1 + K), dtype=np.int64)
            cand_valid = np.zeros((B, 1 + K), dtype=np.bool_)
            cand_hash = np.zeros((B, 1 + K), dtype=np.int64)
            cand_slot[:, 0] = np.arange(B, dtype=np.int64)
            cand_valid[:, 0] = True
            cand_hash[:, 0] = truth_hashes

            max_mols = self.mols_cap - 1
            for bi, oid in enumerate(oids.tolist()):
                if corpus_off is not None and self.n_corpus > 0:
                    u_c, h_c = _sample_from_csr(corpus_off, corpus_uid, corpus_hash, oid, self.n_corpus, rng)
                else:
                    u_c, h_c = [], []
                u_m, h_m = _sample_from_csr(mined_off, mined_uid, mined_hash, oid, self.n_mined, rng)
                u_f, h_f = _sample_from_csr(foreign_off, foreign_uid, foreign_hash, oid, self.n_foreign, rng)
                u_h, h_h = _sample_from_csr(hard_off, hard_uid, hard_hash, oid, self.n_hard, rng)
                d_uids = u_c + u_m + u_f + u_h
                d_hashes = h_c + h_m + h_f + h_h
                k_cur = 1
                seen_local = {int(truth_uids[bi])}
                for du, dh in zip(d_uids, d_hashes, strict=True):
                    if k_cur > K:
                        break
                    if du in seen_local:
                        continue
                    seen_local.add(du)
                    slot = uid_to_slot.get(du)
                    if slot is None:
                        if len(mol_uids) >= max_mols:
                            continue
                        slot = len(mol_uids)
                        uid_to_slot[du] = slot
                        mol_uids.append(du)
                        mol_hashes.append(dh)
                    cand_slot[bi, k_cur] = slot
                    cand_valid[bi, k_cur] = True
                    cand_hash[bi, k_cur] = dh
                    k_cur += 1

            mol_uids_arr = np.asarray(mol_uids, dtype=np.int64)
            mol_hashes_arr = np.asarray(mol_hashes, dtype=np.int64)
            g_pack, fitted = pack_bienc_molecules(
                mol_uids_arr,
                fps,
                graphs,
                mols_cap=self.mols_cap,
                graph_rows=self.graph_rows,
                graph_row_len=self.graph_row_len,
            )
            # Mask any decoy whose graph didn't fit graph_rows (rare very large batch)
            if not fitted.all():
                cand_valid[:, 1:] &= fitted[cand_slot[:, 1:]]

            batch = {
                "mz": torch.from_numpy(mz),
                "w": torch.from_numpy(w),
                "valid": torch.from_numpy(valid),
                "pmz": torch.from_numpy(batch_pmz),
                "adduct": torch.from_numpy(adduct),
                "polarity": torch.from_numpy(polarity),
                "ce": torch.from_numpy(ce),
                "energy": torch.from_numpy(energy),
                "cand_slot": torch.from_numpy(cand_slot),
                "cand_valid": torch.from_numpy(cand_valid),
                "cand_hash": torch.from_numpy(cand_hash),
                "mol_hash": torch.from_numpy(mol_hashes_arr),
                "truth_hash": torch.from_numpy(truth_hashes),
                "mol_uids": torch.from_numpy(mol_uids_arr),
                "n_mols": int(len(mol_uids_arr)),
                "g_feat": torch.from_numpy(g_pack["g_feat"]),
                "g_kind": torch.from_numpy(g_pack["g_kind"]),
                "g_mol": torch.from_numpy(g_pack["g_mol"]),
                "g_bond_pos": torch.from_numpy(g_pack["g_bond_pos"]),
                "g_bond": torch.from_numpy(g_pack["g_bond"]),
                "g_mol_tok": torch.from_numpy(g_pack["g_mol_tok"]),
            }
            if not self.gpu_fp:
                batch["fp_idx"] = torch.from_numpy(g_pack["fp_idx"])
                batch["fp_val"] = torch.from_numpy(g_pack["fp_val"])
                batch["fp_row"] = torch.from_numpy(g_pack["fp_row"])
            yield batch
