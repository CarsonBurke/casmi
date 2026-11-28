"""Joint `{Novel C3 U DB Top-5}` Comparative Verifier (`TreeCross-v8b-rag` + pluggable `Forward-v4.0`).

Scores novel C3 proposals alongside the incumbent Stage-2 DB Top-5 structures in ONE comparative bag:
1. `TreeCross-v8b-rag` (`PeakCompHead` + `FormulaCandComparativeBlock` + full-bag `LibraryDonorReadout`):
   same-formula novel candidates compete directly peak-by-peak against DB Top-5 fragment trees, and
   spectral-library donor evidence (`ctx_gap`/`ctx_fgap`/`tan_rel`) is contextualized across the union.
2. Pluggable forward physics (`Forward-v4.0` today, `DiffFrag-v3` drop-in ready):
   emits exact `15 ppm` absent-predicted-peak disproof AND cross-candidate **differential** absent-ion
   mass (canceling common-mode CE/model errors shared across isomers while sharpening unique cleavages).
"""

from __future__ import annotations

import gc
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import (
    ELEMENT_MASSES,
    formula_vector,
    morgan_cache,
    pack_morgan,
    parse_formula,
    tanimoto,
)
from casmi.compile_cache import pool_size
from casmi.e2s.gpumatch import I_H, I_O, item_table
from casmi.e2s.kpack import pack_store
from casmi.isoformer.fp_sidecar import build_fp_sidecar
from casmi.isoformer.library import PAIR_FEATURES
from casmi.isoformer.library_data import LibrarySidecar
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore

DIFF_ABSENCE_PPM = 15e-6
DIFF_MIN_PROB = 1e-4


@lru_cache(maxsize=16384)
def _safe_formula_vec(formula: str) -> np.ndarray:
    counts = parse_formula(formula) if formula else {}
    if not counts or not 0 < sum(counts.values()) < (1 << 15) or any(n <= 0 for n in counts.values()):
        return np.zeros_like(formula_vector({"C": 1}))
    return formula_vector(counts)


def extend_sidecar_for_candidates(
    base: LibrarySidecar,
    donors: pl.DataFrame,
    reference_structures: pl.DataFrame,
    candidates: pl.DataFrame,
    *,
    reference_store: SpectrumStore | None = None,
    workers: int = 4,
) -> LibrarySidecar:
    """Reuse `base`'s query/donor/peak arrays and compute exact `(candidate_keys, pair, same_key, same_metric_key)`
    for any new candidate set `(bag_id, row, smiles, formula, key)` (e.g. `{Novel C3 U DB Top-5}`)."""
    width = int(base.donor.shape[1])
    cands = (
        candidates.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("row").cast(pl.Int64),
            pl.col("smiles").cast(pl.String),
            pl.col("formula").fill_null("").cast(pl.String),
            pl.col("key").fill_null("").cast(pl.String),
        )
        .unique(subset=["bag_id", "row"], keep="first")
        .sort(["bag_id", "row"])
    )
    if cands.is_empty():
        empty_keys = np.zeros((0, 2), dtype=np.int64)
        return replace(
            base,
            candidate_keys=empty_keys,
            pair=np.zeros((0, width, PAIR_FEATURES), dtype=np.float32),
            same_key=np.zeros((0, width), dtype=bool),
            same_metric_key=np.zeros((0, width), dtype=bool) if base.same_metric_key is not None else None,
        )

    active_bags = cands["bag_id"].unique().implode()
    d = (
        donors.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("lib_row").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            pl.col("formula").cast(pl.String),
            pl.col("rank").cast(pl.Int64),
            pl.col("exact_eligible").cast(pl.Boolean),
        )
        .filter(pl.col("bag_id").is_in(active_bags))
        .sort(["bag_id", "rank", "lib_row"])
        .with_columns(pl.int_range(pl.len()).over("bag_id").alias("_slot"))
        .filter(pl.col("_slot") < width)
    )
    ref_cols = reference_structures.columns
    mk_col = "metric_key" if "metric_key" in ref_cols else "key"
    if not d.is_empty():
        if reference_store is not None and "mol_id" in ref_cols:
            ref_tbl = reference_structures.select(
                pl.col("mol_id").cast(pl.Int64),
                pl.col("smiles").cast(pl.String),
            ).unique("mol_id")
            owners = reference_store.mol_id[d["lib_row"].to_numpy()]
            d = d.with_columns(pl.Series("mol_id", owners, dtype=pl.Int64)).join(
                ref_tbl, on="mol_id", how="left", validate="m:1", maintain_order="left"
            )
        else:
            ref_tbl = reference_structures.select(
                pl.col(mk_col).cast(pl.String).alias("key"),
                pl.col("smiles").cast(pl.String),
            ).unique("key", keep="first")
            d = d.join(ref_tbl, on="key", how="left", validate="m:1", maintain_order="left")
        if d["smiles"].null_count() > 0:
            raise ValueError("donor key/lib_row could not be resolved to reference_structures smiles")

    # Compute packed Morgan fingerprints ONCE per unique SMILES using the shared persistent cache.
    all_smiles = pl.concat(
        [cands["smiles"], d["smiles"]] if not d.is_empty() else [cands["smiles"]]
    ).unique().sort()
    mstore = morgan_cache()
    mrows = mstore.rows(all_smiles, workers=max(1, int(workers)))
    if (mrows < 0).any():
        bad = all_smiles.filter(pl.Series(mrows < 0)).to_list()[:3]
        raise ValueError(f"failed to resolve Morgan fingerprint for candidate/donor SMILES: {bad}")
    idx_arr, _, off_arr = mstore.arrays()
    fps = dict(zip(all_smiles.to_list(), pack_morgan(idx_arr, off_arr, mrows), strict=True))

    C = cands.height
    pair_a = np.zeros((C, width, PAIR_FEATURES), dtype=np.float32)
    same_key = np.zeros((C, width), dtype=bool)
    same_mk = np.zeros((C, width), dtype=bool)

    donor_groups = d.partition_by("bag_id", as_dict=True) if not d.is_empty() else {}
    cand_groups = cands.with_row_index("_cell").partition_by("bag_id", as_dict=True)

    for (bag,), cg in cand_groups.items():
        dg = donor_groups.get((bag,))
        if dg is None or dg.is_empty():
            continue
        cells = cg["_cell"].to_numpy()
        d_rows = dg.select("smiles", "formula", "key", "exact_eligible").rows()
        rc = len(d_rows)
        fp_c = np.stack([fps[s] for s in cg["smiles"].to_list()])
        fp_d = np.stack([fps[s] for s, _, _, _ in d_rows])
        c_vec = np.stack([_safe_formula_vec(f) for f in cg["formula"].to_list()])
        d_vec = np.stack([_safe_formula_vec(f) for _, f, _, _ in d_rows])
        pair_a[cells, :rc, 0] = tanimoto(fp_c, fp_d)
        pair_a[cells, :rc, 1:] = c_vec[:, None] - d_vec[None, :]
        c_keys = cg["key"].to_numpy()[:, None]
        d_keys = np.asarray([k for _, _, k, _ in d_rows], dtype=object)[None, :]
        d_ex = np.asarray([bool(ex) for _, _, _, ex in d_rows], dtype=bool)[None, :]
        lit = (c_keys == d_keys) & (c_keys != "")
        same_mk[cells, :rc] = lit
        same_key[cells, :rc] = lit & d_ex

    cand_keys = np.ascontiguousarray(cands.select("bag_id", "row").to_numpy(), dtype=np.int64)
    return replace(
        base,
        candidate_keys=cand_keys,
        pair=pair_a,
        same_key=same_key,
        same_metric_key=same_mk if base.same_metric_key is not None else None,
    )


def pack_joint_molecules(
    smiles: list[str],
    out_dir: Path,
    *,
    workers: int = 4,
) -> tuple[Path, Path, dict[str, int]]:
    """Pack unique SMILES into `packed/` (via shared `mol_cache`) + CSR `fp_sidecar/` for `TreeCross-v8b-rag`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(s for s in smiles if s))
    smi_to_row = {s: i for i, s in enumerate(uniq)}
    packed_dir = out_dir / "packed"
    fp_dir = out_dir / "fp_sidecar"

    eff_w = pool_size(max(1, int(workers)))
    cache = mol_cache()
    mrows = cache.rows(pl.Series(uniq, dtype=pl.String), workers=eff_w, chunk=256)
    if (mrows < 0).any():
        bad = [uniq[int(i)] for i in np.flatnonzero(mrows < 0)[:3]]
        raise ValueError(f"MolStore could not index SMILES: {bad}")
    store = MolStore(cache)
    pack_store([(store, int(r)) for r in mrows.tolist()], packed_dir, threads=eff_w)
    build_fp_sidecar(
        fp_dir,
        len(uniq),
        np.arange(len(uniq), dtype=np.int64),
        uniq,
        compute_missing=True,
        workers=eff_w,
        packed_header=None,
    )
    return packed_dir, fp_dir, smi_to_row


def _rival_prob_within_ppm(
    query_mz: np.ndarray,
    rival_mz: np.ndarray,
    rival_prob: np.ndarray,
    ppm: float = DIFF_ABSENCE_PPM,
) -> np.ndarray:
    """For each sorted `query_mz[k]`, sum `rival_prob` over rival ions within `+-ppm` of `query_mz[k]`."""
    if len(query_mz) == 0 or len(rival_mz) == 0:
        return np.zeros(len(query_mz), dtype=np.float64)
    lo = np.searchsorted(rival_mz, query_mz * (1.0 - ppm), side="left")
    hi = np.searchsorted(rival_mz, query_mz * (1.0 + ppm), side="right")
    cs = np.empty(len(rival_prob) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(rival_prob, out=cs[1:])
    return cs[hi] - cs[lo]


def differential_absent_disproof(
    n_cands: int,
    records: list[tuple[int, int, int, str, bool, bool, np.ndarray, np.ndarray]],
    *,
    ppm: float = DIFF_ABSENCE_PPM,
) -> dict[str, np.ndarray]:
    """Compute exact `15 ppm` cross-candidate differential absent-ion disproof across `{Novel U DB5}`.

    Each entry in `records` is `(cand_idx, qid, scan_id, formula, is_db, is_db1, unm_mz_sorted, unm_prob)`
    representing one scored `(candidate, scan)` pair's unmatched predicted ions (`prob >= DIFF_MIN_PROB`).

    Returns arrays of shape `(n_cands,)`:
      - `diff_unm_sum`: unmatched cleavage probability mass unique to candidate `i` among same-formula rivals
        (`sum_k max(0, p_i(m_k) - max_{j != i, same formula} p_j(m_k))`), averaged over scans.
      - `diff_unm_max`: single sharpest unique absent-ion excess over same-formula rivals.
      - `diff_unm_vs_db`: unmatched cleavage mass predicted by candidate `i` that NO DB Top-5 candidate predicts.
      - `db1_avoided_unm`: DB Rank-1 unmatched cleavage mass that candidate `i` avoids predicting.
    """
    diff_sum = np.zeros(n_cands, dtype=np.float64)
    diff_max = np.zeros(n_cands, dtype=np.float64)
    diff_vs_db = np.zeros(n_cands, dtype=np.float64)
    db1_avoid = np.zeros(n_cands, dtype=np.float64)
    scan_cnt = np.zeros(n_cands, dtype=np.int64)

    # Group by (qid, scan_id)
    by_qs: dict[tuple[int, int], list[tuple[int, str, bool, bool, np.ndarray, np.ndarray]]] = {}
    for cand_idx, qid, scan_id, formula, is_db, is_db1, mz, pr in records:
        by_qs.setdefault((qid, scan_id), []).append((cand_idx, formula, is_db, is_db1, mz, pr))

    for group in by_qs.values():
        db_items = [it for it in group if it[2]]
        db1_items = [it for it in group if it[3]]
        db1_ref = db1_items[0] if db1_items else (db_items[0] if db_items else None)

        # Partition by formula for same-formula rival comparison
        by_form: dict[str, list[int]] = {}
        for pos, it in enumerate(group):
            by_form.setdefault(it[1], []).append(pos)

        for pos, (cidx, form, is_db, _is_db1, mz_i, pr_i) in enumerate(group):
            scan_cnt[cidx] += 1
            peers = by_form[form]
            if len(mz_i) > 0:
                if len(peers) > 1:
                    rival_max = np.zeros(len(mz_i), dtype=np.float64)
                    for opos in peers:
                        if opos == pos:
                            continue
                        _, _, _, _, mz_j, pr_j = group[opos]
                        if len(mz_j) > 0:
                            np.maximum(rival_max, _rival_prob_within_ppm(mz_i, mz_j, pr_j, ppm), out=rival_max)
                    exc = np.maximum(0.0, pr_i - rival_max)
                else:
                    exc = pr_i
                diff_sum[cidx] += float(exc.sum())
                diff_max[cidx] += float(exc.max())

                # Against DB Top-5 (excluding self if self is DB)
                db_max = np.zeros(len(mz_i), dtype=np.float64)
                for dcidx, _, _, _, mz_d, pr_d in db_items:
                    if is_db and dcidx == cidx:
                        continue
                    if len(mz_d) > 0:
                        np.maximum(db_max, _rival_prob_within_ppm(mz_i, mz_d, pr_d, ppm), out=db_max)
                diff_vs_db[cidx] += float(np.maximum(0.0, pr_i - db_max).sum())

            # DB Rank-1 unmatched cleavage mass avoided by candidate i
            if db1_ref is not None:
                _, _, _, _, mz_1, pr_1 = db1_ref
                if len(mz_1) > 0:
                    covered = _rival_prob_within_ppm(mz_1, mz_i, pr_i, ppm) if len(mz_i) > 0 else np.zeros(len(mz_1))
                    db1_avoid[cidx] += float(np.maximum(0.0, pr_1 - covered).sum())

    valid = scan_cnt > 0
    out = {}
    for name, arr in (
        ("diff_unm_sum", diff_sum),
        ("diff_unm_max", diff_max),
        ("diff_unm_vs_db", diff_vs_db),
        ("db1_avoided_unm", db1_avoid),
    ):
        res = np.full(n_cands, np.nan, dtype=np.float64)
        res[valid] = arr[valid] / scan_cnt[valid]
        out[name] = res
    return out


def _adduct_tables(spectra_store: SpectrumStore, device: torch.device):
    from casmi.chem import adduct_carrier

    charges = np.asarray(spectra_store.adducts.charge, dtype=np.int64)
    cmasses = np.asarray(spectra_store.adducts.carrier_mass, dtype=np.float64)
    chs = np.zeros(len(spectra_store.adducts.names), dtype=np.int64)
    for i, name in enumerate(spectra_store.adducts.names):
        _, carrier = adduct_carrier(name)
        chs[i] = int(carrier.get("H", 0)) if carrier else 0
    return (
        torch.tensor(charges, dtype=torch.long, device=device),
        torch.tensor(cmasses, dtype=torch.float64, device=device),
        torch.tensor(chs, dtype=torch.long, device=device),
    )


def _build_raw_centroids(store_dir: Path, scan_ids: list[int], device: torch.device):
    raw_off = np.load(store_dir / "peak_off.npy", mmap_mode="r")
    raw_mz = np.load(store_dir / "mz.npy", mmap_mode="r")
    raw_int = np.load(store_dir / "intensity.npy", mmap_mode="r")
    uniq = sorted(set(int(s) for s in scan_ids))
    pos_map = {s: i for i, s in enumerate(uniq)}
    chunks = []
    for s in uniq:
        a, b = int(raw_off[s]), int(raw_off[s + 1])
        mz = np.asarray(raw_mz[a:b], dtype=np.float64)
        inten = np.asarray(raw_int[a:b], dtype=np.float64)
        mz = np.unique(mz[np.isfinite(mz) & (mz > 0) & (inten > 0)])
        chunks.append(mz)
    concat = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    offsets = np.r_[0, np.cumsum([len(z) for z in chunks])].astype(np.int32)
    return (
        torch.as_tensor(offsets, device=device, dtype=torch.int32),
        torch.as_tensor(concat, device=device, dtype=torch.float64),
        pos_map,
    )


def _precompute_obs_keys(raw_off: torch.Tensor, raw_obs: torch.Tensor, stride: float = 1e6) -> torch.Tensor:
    if raw_obs.numel() == 0:
        return raw_obs.new_empty((0,), dtype=torch.float64)
    n_scans = raw_off.numel() - 1
    scan_lens = (raw_off[1:] - raw_off[:-1]).long()
    obs_scan = torch.repeat_interleave(torch.arange(n_scans, device=raw_obs.device, dtype=torch.long), scan_lens)
    return obs_scan.double() * stride + raw_obs


def _matched_15ppm_torch(
    ion_mz: torch.Tensor,
    ion_valid: torch.Tensor,
    row_spec: torch.Tensor,
    inst_scan: torch.Tensor,
    raw_off: torch.Tensor,
    raw_obs: torch.Tensor,
    ppm: float = DIFF_ABSENCE_PPM,
    *,
    obs_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact 15 ppm observed-centered absence predicate in pure PyTorch (works on both 5090 & T4 SM75!)."""
    if raw_obs.numel() == 0:
        return ion_valid.clone()
    stride = 1e6
    s_idx = inst_scan[row_spec]  # (R,)
    s_lo = raw_off[s_idx].long()  # (R,)
    s_hi = raw_off[s_idx + 1].long()  # (R,)
    has_peaks = s_hi > s_lo

    if obs_keys is None:
        obs_keys = _precompute_obs_keys(raw_off, raw_obs, stride=stride)

    q_keys = s_idx[:, None].double() * stride + ion_mz
    at = torch.searchsorted(obs_keys, q_keys)
    lo_b = s_lo[:, None]
    hi_b = (s_hi - 1).clamp_min(0)[:, None]
    n_obs = raw_obs.numel()
    idx_hi = at.clamp(min=lo_b, max=hi_b).clamp(0, n_obs - 1)
    idx_lo = (at - 1).clamp(min=lo_b, max=hi_b).clamp(0, n_obs - 1)
    above = raw_obs[idx_hi]
    below = raw_obs[idx_lo]
    m_hi = (at < s_hi[:, None]) & (torch.abs(above - ion_mz) <= ppm * above)
    m_lo = (at > lo_b) & (torch.abs(below - ion_mz) <= ppm * below)
    matched = has_peaks[:, None] & (m_hi | m_lo)
    return ion_valid & ~matched


@torch.inference_mode()
def score_joint_forward_with_diff_absent(
    fwd_ckpt: Path,
    joint_df: pl.DataFrame,
    q_to_spectra: dict[int, list[int]],
    spectra_store: SpectrumStore,
    store_dir: Path,
    device: torch.device,
    *,
    workers: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Score `{Novel C3 U DB Top-5}` with `Forward-v4.0` (+ exact 15 ppm absent-ion + differential absent-ion)."""
    from torch.utils.data import DataLoader

    from casmi.config import apply_overrides
    from casmi.device import cuda_autocast, inference_autocast_dtype
    from casmi.forward.data import item_costs
    from casmi.forward.likelihood import mixture_likelihood, scatter_lse
    from casmi.forward.model import INDEX_FIELDS, ForwardConfig
    from casmi.forward.score import PackedItems, candidate_store
    from casmi.forward.train import TrainConfig, build_model, fit_batch_shape, make_collator

    t0 = time.monotonic()
    state = torch.load(fwd_ckpt, map_location="cpu", weights_only=False)
    config = state["config"]
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)
    train_cfg.model = ForwardConfig(**config["model"])
    model = build_model(train_cfg, pair_lse_backend="scatter")
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    del state, weights
    model = model.to(device).eval()
    load_s = time.monotonic() - t0

    t_cs = time.monotonic()
    store, mol_idx = candidate_store(joint_df["smiles"].to_list(), pool_size(max(1, int(workers))))
    cs_s = time.monotonic() - t_cs

    ok = store.status[mol_idx] != 2
    valid_pos = np.flatnonzero(ok)
    qids_list = joint_df["qid"].to_list()
    forms_list = joint_df["formula"].fill_null("").to_list()
    kinds_list = joint_df["kind"].to_list()
    dbr_list = joint_df["db_rank"].fill_null(0).to_list() if "db_rank" in joint_df.columns else [0] * joint_df.height

    items: list[tuple[int, list[int]]] = []
    used_rows: list[int] = []
    all_scans: list[int] = []
    for pos in valid_pos.tolist():
        specs = q_to_spectra.get(int(qids_list[pos]))
        if specs:
            items.append((int(mol_idx[pos]), list(specs)))
            used_rows.append(pos)
            all_scans.extend(specs)

    n_all = joint_df.height
    fwd_ll = np.full(n_all, np.nan, dtype=np.float64)
    fwd_ex = np.full(n_all, np.nan, dtype=np.float64)
    unm_sum = np.full(n_all, np.nan, dtype=np.float64)
    unm_max = np.full(n_all, np.nan, dtype=np.float64)
    unm_sq = np.full(n_all, np.nan, dtype=np.float64)
    ion_tot = np.full(n_all, np.nan, dtype=np.float64)
    diff_records: list[tuple[int, int, int, str, bool, bool, np.ndarray, np.ndarray]] = []

    t_gpu = time.monotonic()
    dt = inference_autocast_dtype(device, fp32=False) if amp_dtype is None else amp_dtype
    if items:
        from casmi.forward.data import MoleculeSource
        from casmi.forward.train import collate_fitting

        raw_off, raw_obs, scan_map = _build_raw_centroids(store_dir, all_scans, device)
        obs_keys = _precompute_obs_keys(raw_off, raw_obs)
        ad_charge, ad_cmass, ad_ch = _adduct_tables(spectra_store, device)
        elem_masses = torch.tensor(ELEMENT_MASSES, dtype=torch.float64, device=device)

        n_peaks = np.diff(spectra_store.peak_off)
        R = train_cfg.spectra_per_mol
        units = [
            (i, m, specs[j : j + R])
            for i, (m, specs) in enumerate(items)
            for j in range(0, len(specs), R)
        ]
        costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
        shape = fit_batch_shape(costs, train_cfg, min(train_cfg.pair_budget, 250_000))
        collator = make_collator(spectra_store, shape, train_cfg)
        ds = PackedItems(store, collator, units, costs)

        ll_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        ex_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        us_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        um_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        uq_acc = torch.zeros(len(items), device=device, dtype=torch.float64)
        it_acc = torch.zeros(len(items), device=device, dtype=torch.float64)

        empty_f = np.empty(0, dtype=np.float64)
        for b_units in ds.batches:
            owner_all = np.concatenate([np.broadcast_to(np.asarray(i, np.int64), len(specs)) for i, _, specs in b_units])
            scans_all = [int(s) for _, _, specs in b_units for s in specs]
            scan_pos_all = np.asarray([scan_map[s] for s in scans_all], dtype=np.int64)
            parts = collate_fitting(collator, [(MoleculeSource(store, m), specs) for _, m, specs in b_units])
            cur = 0
            for _, batch in parts:
                n = int(batch["n_spectra"])
                owner_np = owner_all[cur : cur + n]
                sc_orig = scans_all[cur : cur + n]
                sc_pos = scan_pos_all[cur : cur + n]
                cur += n
                owner = torch.from_numpy(owner_np).to(device)
                inst_scan = torch.zeros(shape.spectra, device=device, dtype=torch.long)
                inst_scan[:n] = torch.from_numpy(sc_pos).to(device)

                views = {k: torch.as_tensor(v, device=device) for k, v in shape.views(batch["buf"]).items()}
                indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in views.items()}
                with cuda_autocast(device, dt):
                    row_logits, glob, cond, _ = model._ion_logits(indexed)
                    t_noise = model.noise_logits(indexed, glob, cond)
                    residual = None if model.residual is None else model.residual(glob[indexed["spec_mol"]], cond, indexed["res_term"])
                    out = mixture_likelihood(
                        indexed,
                        row_logits,
                        t_noise,
                        model.offset_ppm,
                        model.log_sigma_ppm,
                        model.log_sigma_abs,
                        per_peak=model.per_peak_noise,
                        residual=residual,
                    )
                ll_acc.index_add_(0, owner, out["spec_ll"][:n].double())
                ex_acc.index_add_(0, owner, out["explained"][:n].double())

                # Exact 15 ppm absent-predicted-peak disproof matching phase2_forward_absent_gpu.py!
                rs = indexed["row_spec"]
                R_rows = row_logits.shape[0]
                row_formula = torch.zeros(R_rows, dtype=torch.long, device=device)
                row_has_pair = torch.zeros(R_rows, dtype=torch.bool, device=device)
                pair_row = indexed["pair_row"]
                pair_frag = indexed["pair_frag"]
                p_valid = (
                    (pair_row >= 0) & (pair_row < R_rows)
                    & (pair_frag >= 0) & (pair_frag < indexed["frag_formula"].shape[0])
                )
                pr_v, pf_v = pair_row[p_valid], pair_frag[p_valid]
                row_formula[pr_v] = indexed["frag_formula"][pf_v]
                row_has_pair[pr_v] = True
                fvec = indexed["formula_vec"][row_formula]
                row_mass = (fvec.double() * elem_masses[None, :]).sum(1)
                row_h = fvec[:, I_H].long()
                row_o = fvec[:, I_O].long()

                aid = indexed["adduct_id"].clamp(0, len(ad_charge) - 1)
                spec_pmz = views["precursor_mz"].double()
                ion_mz, ion_valid = item_table(
                    row_mass, row_h, row_o,
                    ad_charge[aid[rs]], ad_cmass[aid[rs]], ad_ch[aid[rs]], spec_pmz[rs],
                )
                ion_valid = (
                    ion_valid
                    & row_has_pair[:, None]
                    & views["spec_valid"].bool()[rs, None]
                    & (rs < n)[:, None]
                    & row_logits.isfinite()
                )
                logits_f = row_logits.float().masked_fill(~ion_valid, -torch.inf)
                z = scatter_lse(logits_f.logsumexp(1), rs, shape.spectra)
                probs = (logits_f - torch.where(z.isfinite(), z, 0.0)[rs, None]).exp().double()
                probs = torch.where(ion_valid, probs, 0.0)

                miss = _matched_15ppm_torch(
                    ion_mz, ion_valid, rs, inst_scan, raw_off, raw_obs, ppm=DIFF_ABSENCE_PPM, obs_keys=obs_keys
                )
                val_miss = torch.where(miss, probs, 0.0)
                s_tot = torch.zeros(shape.spectra, device=device, dtype=torch.float64).index_add(0, rs, probs.sum(1))
                s_unm = torch.zeros(shape.spectra, device=device, dtype=torch.float64).index_add(0, rs, val_miss.sum(1))
                s_sq = torch.zeros(shape.spectra, device=device, dtype=torch.float64).index_add(0, rs, val_miss.square().sum(1))
                s_max = torch.zeros(shape.spectra, device=device, dtype=torch.float64).scatter_reduce(
                    0, rs, val_miss.amax(1), reduce="amax"
                )
                us_acc.index_add_(0, owner, s_unm[:n])
                um_acc.index_add_(0, owner, s_max[:n])
                uq_acc.index_add_(0, owner, s_sq[:n])
                it_acc.index_add_(0, owner, s_tot[:n])

                # Extract compact unmatched ions (prob >= DIFF_MIN_PROB) for exact differential absent-ion disproof
                keep = miss & (probs >= DIFF_MIN_PROB)
                nz = torch.nonzero(keep, as_tuple=False)
                if nz.numel() > 0:
                    nz_spec = rs[nz[:, 0]].cpu().numpy()
                    nz_mz = ion_mz[nz[:, 0], nz[:, 1]].cpu().numpy()
                    nz_pr = probs[nz[:, 0], nz[:, 1]].cpu().numpy()
                    ord_s = np.lexsort((nz_mz, nz_spec))
                    nz_spec, nz_mz, nz_pr = nz_spec[ord_s], nz_mz[ord_s], nz_pr[ord_s]
                    sp_u, sp_idx = np.unique(nz_spec, return_index=True)
                    sp_end = np.r_[sp_idx[1:], len(nz_spec)]
                    present_map = {
                        int(s): (nz_mz[a:b], nz_pr[a:b])
                        for s, a, b in zip(sp_u.tolist(), sp_idx.tolist(), sp_end.tolist(), strict=True)
                    }
                else:
                    present_map = {}

                for s_local in range(n):
                    row_i = used_rows[int(owner_np[s_local])]
                    mz_arr, pr_arr = present_map.get(s_local, (empty_f, empty_f))
                    is_db = kinds_list[row_i] == "db"
                    is_db1 = is_db and (int(dbr_list[row_i]) == 1)
                    diff_records.append((
                        row_i, int(qids_list[row_i]), sc_orig[s_local],
                        forms_list[row_i], is_db, is_db1, mz_arr, pr_arr,
                    ))

        n_spec = torch.tensor([len(s) for _, s in items], device=device, dtype=torch.float64)
        idx_arr = np.asarray(used_rows, dtype=np.int64)
        fwd_ll[idx_arr] = ll_acc.cpu().numpy()
        fwd_ex[idx_arr] = (ex_acc / n_spec).cpu().numpy()
        unm_sum[idx_arr] = (us_acc / n_spec).cpu().numpy()
        unm_max[idx_arr] = (um_acc / n_spec).cpu().numpy()
        unm_sq[idx_arr] = (uq_acc / n_spec).cpu().numpy()
        ion_tot[idx_arr] = (it_acc / n_spec).cpu().numpy()

    gpu_s = time.monotonic() - t_gpu
    t_diff = time.monotonic()
    diff_cols = differential_absent_disproof(n_all, diff_records, ppm=DIFF_ABSENCE_PPM)
    diff_s = time.monotonic() - t_diff

    log_seen = np.log(np.clip(1.0 - unm_sum, 1e-6, 1.0))
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out_df = joint_df.with_columns(
        pl.Series("fwd_ll", fwd_ll),
        pl.Series("fwd_explained", fwd_ex),
        pl.Series("unmatched_sum", unm_sum),
        pl.Series("unmatched_max", unm_max),
        pl.Series("unmatched_sq", unm_sq),
        pl.Series("ion_mass_total", ion_tot),
        pl.Series("log_seen", log_seen),
        pl.Series("diff_unm_sum", diff_cols["diff_unm_sum"]),
        pl.Series("diff_unm_max", diff_cols["diff_unm_max"]),
        pl.Series("diff_unm_vs_db", diff_cols["diff_unm_vs_db"]),
        pl.Series("db1_avoided_unm", diff_cols["db1_avoided_unm"]),
    )
    stats = {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "cand_store_cpu_s": round(cs_s, 2),
        "gpu_infer_s": round(gpu_s, 2),
        "diff_absent_cpu_s": round(diff_s, 2),
        "rows_scored": len(items),
        "rows_total": n_all,
        "ion_mass_min": round(float(np.nanmin(ion_tot)), 5) if len(items) else None,
        "ion_mass_max": round(float(np.nanmax(ion_tot)), 5) if len(items) else None,
    }
    return out_df, stats


def compute_joint_verifier_features(joint_df: pl.DataFrame) -> pl.DataFrame:
    """Compute 100% blind DB-anchored comparative features and joint `{Novel U DB5}` posteriors for novel candidates."""
    df = joint_df.with_columns(
        fwd_fu3=(pl.col("fwd_ll").cast(pl.Float64) - 3.0 * pl.col("unmatched_sum").cast(pl.Float64)),
        fwd_diff3=(pl.col("fwd_ll").cast(pl.Float64) - 3.0 * pl.col("diff_unm_sum").cast(pl.Float64)),
        diff_unm_net=(pl.col("db1_avoided_unm").cast(pl.Float64) - pl.col("diff_unm_vs_db").cast(pl.Float64)),
    )

    # Joint softmax posteriors over the ENTIRE `{Novel C3 U DB Top-5}` union per query!
    # Temperature-scaled using natural model logit scales (tc_rag ~1.0, tc_score ~1.0, fwd_fu3 ~1.0).
    for src, dst in (
        ("tc_rag_score", "tc_rag_joint_p"),
        ("tc_score", "tc_norag_joint_p"),
        ("fwd_fu3", "fwd_fu3_joint_p"),
    ):
        if src not in df.columns:
            continue
        val = pl.when(pl.col(src).is_finite()).then(pl.col(src).cast(pl.Float64)).otherwise(None)
        mx = val.max().over("qid")
        ex = pl.when(val.is_not_null()).then((val - mx).clip(lower_bound=-40.0).exp()).otherwise(0.0)
        df = df.with_columns((ex / ex.sum().over("qid").clip(lower_bound=1e-12)).alias(dst))

    db_df = df.filter(pl.col("kind") == "db")
    nov_df = df.filter(pl.col("kind") == "novel")

    # Summarize DB Top-5 anchors per query (Rank-1 & Max-over-DB5)
    db1 = (
        db_df.sort(["qid", "db_rank"])
        .group_by("qid", maintain_order=True)
        .first()
        .select(
            "qid",
            pl.col("formula").alias("_db1_formula"),
            *(
                pl.col(c).cast(pl.Float64).alias(f"_db1_{c}")
                for c in ("tc_rag_score", "tc_score", "fwd_ll", "fwd_fu3", "unmatched_sum", "diff_unm_sum")
                if c in db_df.columns
            ),
        )
    )
    db_agg = db_df.group_by("qid").agg(
        pl.col("formula").unique().alias("_db5_formulas"),
        *(
            pl.col(c).cast(pl.Float64).max().alias(f"_dbmax_{c}")
            for c in ("tc_rag_score", "tc_score", "fwd_ll", "fwd_fu3", "fwd_diff3")
            if c in db_df.columns
        ),
        *(
            pl.col(c).cast(pl.Float64).min().alias(f"_dbmin_{c}")
            for c in ("unmatched_sum", "diff_unm_sum")
            if c in db_df.columns
        ),
        *(
            pl.col(c).cast(pl.Float64).sum().alias(f"_db_mass_{c}")
            for c in ("tc_rag_joint_p", "tc_norag_joint_p", "fwd_fu3_joint_p")
            if c in db_df.columns
        ),
    )

    out = nov_df.join(db1, on="qid", how="left").join(db_agg, on="qid", how="left")
    exprs = [
        (pl.col("formula") == pl.col("_db1_formula")).fill_null(False).cast(pl.Float64).alias("same_formula_db1"),
        pl.col("_db5_formulas").list.contains(pl.col("formula")).fill_null(False).cast(pl.Float64).alias("same_formula_db5"),
    ]
    for c, short in (
        ("tc_rag_score", "tc_rag"),
        ("tc_score", "tc_norag"),
        ("fwd_ll", "fwd_ll"),
        ("fwd_fu3", "fwd_fu3"),
    ):
        if f"_db1_{c}" in out.columns:
            exprs.append((pl.col(c).cast(pl.Float64) - pl.col(f"_db1_{c}")).alias(f"{short}_gap_db1"))
        if f"_dbmax_{c}" in out.columns:
            exprs.append((pl.col(c).cast(pl.Float64) - pl.col(f"_dbmax_{c}")).alias(f"{short}_gap_dbmax"))
    if "_db1_unmatched_sum" in out.columns:
        exprs.append((pl.col("_db1_unmatched_sum") - pl.col("unmatched_sum").cast(pl.Float64)).alias("unm_gap_db1"))
    if "_dbmin_unmatched_sum" in out.columns:
        exprs.append((pl.col("_dbmin_unmatched_sum") - pl.col("unmatched_sum").cast(pl.Float64)).alias("unm_gap_dbmin"))
    if "_dbmin_diff_unm_sum" in out.columns:
        exprs.append((pl.col("_dbmin_diff_unm_sum") - pl.col("diff_unm_sum").cast(pl.Float64)).alias("diff_unm_gap_dbmin"))
    for pcol in ("tc_rag_joint_p", "tc_norag_joint_p", "fwd_fu3_joint_p"):
        if f"_db_mass_{pcol}" in out.columns:
            exprs.append((1.0 - pl.col(f"_db_mass_{pcol}")).alias(f"novel_mass_{pcol}"))

    drop_cols = [c for c in out.columns if c.startswith(("_db1_", "_dbmax_", "_dbmin_", "_db5_", "_db_mass_"))]
    return out.with_columns(exprs).drop(drop_cols)
