"""Leak-safe kmine2 data pipeline + dense PeakBag builder for IsoFormer.

Leakage guarantees (verified programmatically + in tests):
  - Loads `data/e2s/kmine2` via `ktrain.Groups.load(held_groups, groups, exclude=exclusion(("series-guard-v2",)))`,
    which drops all `series-guard-v2` mols (including all 500 `np500` truths), 622 processed-copy reference scans
    on non-held mols, 58 re-keyed drawn copies, and S2 groups.
  - Holds out `n_val_groups` (default 500) disjoint formula groups from eligible `k >= 2` groups as internal
    validation, filtering `lists_r0.parquet` strictly before `Lists.mined` so train and val share zero groups.
  - Uses `OmniCollator` + `edges_m2.npz` with `solos=False` and `max_units <= 2` per batch (bounding `(B_q, K, P)`
    VRAM cleanly with zero edge overflows).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch

from casmi.batchbuf import views
from casmi.chem import ELEMENT_MASSES
from casmi.data.held_panels import SERIES, exclusion
from casmi.e2s.kpack import PackedSpectra, PackedStore, canonical
from casmi.e2s.ktrain import CostTables, Groups, held_groups, keys_of
from casmi.forward.kinetics import adduct_tables
from casmi.inverse.annotate import A_ERR, A_MATCHED, N_ANN, annotate, ion_deltas
from casmi.isoformer.backbone import BackboneOut
from casmi.isoformer.library_route_plan import NativeRoutePlan
from casmi.isoformer.model import PeakBag
from casmi.kernels.gather import segment_pool
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape, Units
from casmi.omni.contracts import units as decode_units


class PrecomputedBagCPU(NamedTuple):
    """Peak-bag indices + optional subformula annotations precomputed on CPU inside DataLoader workers.

    Eliminates 100% of GPU->CPU syncs, main-thread Python loops, and Numba `annotate` stalls during GPU steps.
    """

    bag_up: torch.Tensor
    bag_valid: torch.Tensor
    bag_scan_idx: torch.Tensor
    bag_local_pos: torch.Tensor
    bag_rank_frac: torch.Tensor
    bag_log_rank: torch.Tensor
    scan_slot: torch.Tensor
    scan_valid: torch.Tensor
    all_slot: torch.Tensor
    all_valid: torch.Tensor
    n_scans_total: torch.Tensor
    n_inst: int
    max_atoms: int
    ann_table: torch.Tensor | None = None
    cand_ann_idx: torch.Tensor | None = None
    cell_slot_inst: torch.Tensor | None = None
    fp_idx: torch.Tensor | None = None
    fp_val: torch.Tensor | None = None
    fp_off: torch.Tensor | None = None
    route_plan: NativeRoutePlan | None = None
    active_rows: torch.Tensor | None = None
    edge_limit: int | None = None
    native_peak_count: int | None = None
    native_row_count: int | None = None
    native_pair_count: int | None = None
    native_chunk_count: int | None = None
    native_formula_count: int | None = None


def adduct_carrier_array(backbone) -> np.ndarray:
    """Return static 1D `(n_adducts,)` float64 scalar carrier mass array (NaN where adduct has no carrier)."""
    tabs = adduct_tables(backbone.cfg.adducts)
    c_arr = (tabs["carrier"].astype(np.float64) * ELEMENT_MASSES[None, :]).sum(axis=-1)
    c_arr[~tabs["has_carrier"]] = float("nan")
    return c_arr


def denoise_packed_spectra_with_raw_peaks(
    spectra: PackedSpectra,
    raw_peaks: np.ndarray,
    denoise_mode: str,
) -> tuple[PackedSpectra, np.ndarray | None, np.ndarray, dict[str, float]]:
    """Apply pure-physics SpecDenoise to `spectra`, adjusting `raw_peaks` so uncut scans stay uncut.

    Also sanitizes `CE <= 0.0` sentinels to `NaN` in the denoised copy so every downstream consumer
    treats `0.0` and `NaN` identically. Returns `(spectra_dn, orig_local_idx, raw_peaks_dn, stats)`.
    """
    from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra

    dcfg = DenoiseConfig.from_mode(denoise_mode)
    if not dcfg.enabled:
        return spectra, None, raw_peaks, {"mode": "raw"}
    orig_npk = np.diff(np.asarray(spectra.off, dtype=np.int64))
    sp_dn, orig_local_idx, stats = denoise_packed_spectra(spectra, dcfg)
    new_npk = np.diff(np.asarray(sp_dn.off, dtype=np.int64))
    dropped = np.maximum(0, orig_npk - new_npk)
    raw_dn = np.maximum(new_npk, np.asarray(raw_peaks, dtype=np.int64) - dropped).astype(np.int32)
    ce_arr = np.asarray(sp_dn.ce, dtype=np.float32)
    if (np.isfinite(ce_arr) & (ce_arr <= 0.0)).any():
        ce_clean = np.where(np.isfinite(ce_arr) & (ce_arr > 0.0), ce_arr, np.nan).astype(np.float32)
        sp_dn = replace(sp_dn, ce=ce_clean)
    return sp_dn, orig_local_idx, raw_dn, stats


def denoise_subset_spectra(
    spectra: PackedSpectra,
    raw_peaks: np.ndarray,
    unique_specs: np.ndarray,
    denoise_cfg,
) -> tuple[PackedSpectra, np.ndarray, np.ndarray]:
    """Build a compact batch-local `PackedSpectra` for `unique_specs` with on-the-fly SpecDenoise (zero global RAM).

    Returns `(mini_spectra, orig_local_idx, mini_raw_peaks)` where scan `i` in `mini_spectra` corresponds
    to physical scan `unique_specs[i]`, with `CE <= 0.0` sanitized to `NaN`.
    """
    from casmi.specuni.denoise import denoise_scan

    specs = np.asarray(unique_specs, dtype=np.int64)
    ns = len(specs)
    off = spectra.off
    mz_all = spectra.mz
    w_all = spectra.w
    pmz_all = spectra.precursor_mz
    chg_all = spectra.charge

    mz_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    new_lens = np.zeros(ns, dtype=np.int64)
    mini_raw = np.zeros(ns, dtype=np.int32)
    enabled = denoise_cfg is not None and bool(denoise_cfg.enabled)

    for i, s_idx in enumerate(specs.tolist()):
        p0 = int(off[s_idx])
        p1 = int(off[s_idx + 1])
        n_orig = p1 - p0
        if n_orig <= 0:
            mini_raw[i] = int(raw_peaks[s_idx])
            continue
        mz_s = np.asarray(mz_all[p0:p1], dtype=np.float64)
        w_s = np.asarray(w_all[p0:p1], dtype=np.float32)
        if enabled:
            mz_o, w_o, loc_o = denoise_scan(
                mz_s, w_s, float(pmz_all[s_idx]), denoise_cfg, charge=int(chg_all[s_idx])
            )
        else:
            mz_o, w_o, loc_o = mz_s, w_s, np.arange(n_orig, dtype=np.int64)
        n_new = len(mz_o)
        new_lens[i] = n_new
        dropped = max(0, n_orig - n_new)
        mini_raw[i] = max(n_new, int(raw_peaks[s_idx]) - dropped)
        mz_chunks.append(mz_o)
        w_chunks.append(w_o)
        idx_chunks.append(loc_o)

    mini_off = np.zeros(ns + 1, dtype=np.int64)
    np.cumsum(new_lens, out=mini_off[1:])
    mini_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float64)
    mini_w = np.concatenate(w_chunks) if w_chunks else np.zeros(0, dtype=np.float32)
    orig_local = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int64)

    ce_sub = np.asarray(spectra.ce[specs], dtype=np.float32).copy()
    bad_ce = np.isfinite(ce_sub) & (ce_sub <= 0.0)
    if bad_ce.any():
        ce_sub[bad_ce] = np.nan

    mini = PackedSpectra(
        mz=mini_mz,
        w=mini_w,
        off=mini_off,
        kept=np.asarray(spectra.kept[specs], dtype=bool),
        adduct_id=np.asarray(spectra.adduct_id[specs], dtype=spectra.adduct_id.dtype),
        charge=np.asarray(spectra.charge[specs], dtype=spectra.charge.dtype),
        ce=ce_sub,
        carrier_mass=np.asarray(spectra.carrier_mass[specs], dtype=spectra.carrier_mass.dtype),
        carrier_h=np.asarray(spectra.carrier_h[specs], dtype=spectra.carrier_h.dtype),
        precursor_mz=np.asarray(spectra.precursor_mz[specs], dtype=spectra.precursor_mz.dtype),
        lib_id=np.asarray(spectra.lib_id[specs], dtype=spectra.lib_id.dtype),
        domain_id=np.asarray(spectra.domain_id[specs], dtype=spectra.domain_id.dtype),
        feat=None,
    )
    return mini, orig_local, mini_raw


def transfer_precomputed(pre: PrecomputedBagCPU, device: torch.device) -> PrecomputedBagCPU:
    """Asynchronously move all tensor fields of `PrecomputedBagCPU` to `device` (`non_blocking=True`)."""
    return PrecomputedBagCPU(
        bag_up=pre.bag_up.to(device, non_blocking=True),
        bag_valid=pre.bag_valid.to(device, non_blocking=True),
        bag_scan_idx=pre.bag_scan_idx.to(device, non_blocking=True),
        bag_local_pos=pre.bag_local_pos.to(device, non_blocking=True),
        bag_rank_frac=pre.bag_rank_frac.to(device, non_blocking=True),
        bag_log_rank=pre.bag_log_rank.to(device, non_blocking=True),
        scan_slot=pre.scan_slot.to(device, non_blocking=True),
        scan_valid=pre.scan_valid.to(device, non_blocking=True),
        all_slot=pre.all_slot.to(device, non_blocking=True),
        all_valid=pre.all_valid.to(device, non_blocking=True),
        n_scans_total=pre.n_scans_total.to(device, non_blocking=True),
        n_inst=pre.n_inst,
        max_atoms=pre.max_atoms,
        ann_table=pre.ann_table.to(device, non_blocking=True) if pre.ann_table is not None else None,
        cand_ann_idx=pre.cand_ann_idx.to(device, non_blocking=True) if pre.cand_ann_idx is not None else None,
        cell_slot_inst=pre.cell_slot_inst.to(device, non_blocking=True) if pre.cell_slot_inst is not None else None,
        fp_idx=pre.fp_idx.to(device, non_blocking=True) if pre.fp_idx is not None else None,
        fp_val=pre.fp_val.to(device, non_blocking=True) if pre.fp_val is not None else None,
        fp_off=pre.fp_off.to(device, non_blocking=True) if pre.fp_off is not None else None,
        route_plan=pre.route_plan.to(device) if pre.route_plan is not None else None,
        active_rows=pre.active_rows.to(device, non_blocking=True) if pre.active_rows is not None else None,
        edge_limit=pre.edge_limit,
        native_peak_count=pre.native_peak_count,
        native_row_count=pre.native_row_count,
        native_pair_count=pre.native_pair_count,
        native_chunk_count=pre.native_chunk_count,
        native_formula_count=pre.native_formula_count,
    )

ROOT = Path(__file__).resolve().parents[3]
KMINE2 = ROOT / "data/e2s/kmine2"
KSEL = ROOT / "data/e2s/ksel"


@dataclass
class SplitData:
    g_train: Groups
    lists_train: odata.Lists
    g_val: Groups
    lists_val: odata.Lists
    store: PackedStore
    spectra: PackedSpectra
    ct: CostTables
    raw_peaks: np.ndarray
    val_groups: np.ndarray


def load_kmine2_splits(
    groups_dir: Path = KMINE2,
    sel_dir: Path = KSEL,
    *,
    n_val_groups: int = 500,
    seed: int = 0,
    lists_path: Path | None = None,
    edges_path: Path | None = None,
    raw_spectra_store: Path | None = None,
) -> SplitData:
    """Load `kmine2` (applying `series-guard-v2` exclusion) or a pre-sealed `omni-np` groups dir and carve out `n_val_groups`."""
    excl = exclusion((SERIES,)) if (groups_dir / "smiles.parquet").exists() else None
    base_held = held_groups(sel_dir, groups_dir)
    g_all = Groups.load(base_held, groups_dir, excl)
    key_all, vocab = odata.list_keys(groups_dir, g_all)

    # Identify eligible k >= 2 groups that appear in the chosen lists parquet
    lp = lists_path if lists_path is not None else (groups_dir / "lists_r0.parquet")
    r0 = pl.read_parquet(lp)
    r0_grps = set(r0["group"].unique().to_list())
    n_spec = np.diff(g_all.spec_off)
    active = (~g_all.held) & (n_spec > 0)
    grp_cnt = np.bincount(g_all.group[active], minlength=len(g_all.g_off) - 1)
    elig = np.array([gi for gi in np.flatnonzero(grp_cnt >= 2) if int(gi) in r0_grps], dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(elig)
    val_grps = np.sort(perm[:n_val_groups])
    is_val_member = np.isin(g_all.group, val_grps)

    # Disjoint formula groups cannot share same-formula rivals, so cloning `g_all` with updated `held` mask
    # is exact and avoids re-reading parquets 3x (~3x faster startup!).
    g_train = replace(g_all, held=g_all.held | is_val_member)
    g_val = replace(g_all, held=g_all.held | ~is_val_member)
    val_list = val_grps.tolist()
    lists_train = _lists_from_df(g_train, key_all, r0.filter(~pl.col("group").is_in(val_list)), vocab)
    lists_val = _lists_from_df(g_val, key_all, r0.filter(pl.col("group").is_in(val_list)), vocab)

    store = PackedStore(groups_dir / "packed")
    spectra = PackedSpectra.load(groups_dir / "spectra")
    ep = edges_path if edges_path is not None else (groups_dir / "edges_m2.npz")
    ct = CostTables(store, spectra, ep)
    raw_peaks = odata.store_peak_counts(spectra, raw_spectra_store)
    return SplitData(g_train, lists_train, g_val, lists_val, store, spectra, ct, raw_peaks, val_grps)


def _lists_from_df(g: Groups, key: np.ndarray, t: pl.DataFrame, vocab: np.ndarray) -> odata.Lists:
    """In-memory twin of `odata.Lists.mined` accepting an already-filtered Polars DataFrame `t`."""
    n = len(t)
    t_key = t["key"].fill_null("").to_numpy().astype(str) if "key" in t.columns else np.full(n, "")
    tk = np.full(n, -1, np.int64)
    if len(vocab):
        at = np.minimum(np.searchsorted(vocab, t_key), len(vocab) - 1)
        tk = np.where((t_key != "") & (vocab[at] == t_key), at, -1)
    if n and np.isin(t["group"].to_numpy(), np.unique(g.group[g.held])).any():
        raise ValueError("mined rows contain a held-out group")
    truth = g.l_kind == odata.TRUTH
    grp_of = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    parts = pl.concat(
        [
            pl.DataFrame(
                {
                    "group": grp_of[truth],
                    "src": 0,
                    "row": g.l_row[truth],
                    "kind": g.l_kind[truth],
                    "owner": g.l_owner[truth],
                    "key": np.asarray(key)[truth],
                    "logw": np.float32(0),
                    "near": np.int64(-1),
                }
            ),
            pl.DataFrame(
                {
                    "group": t["group"].to_numpy(),
                    "src": 1,
                    "row": t["row"].to_numpy(),
                    "kind": t["kind"].to_numpy() if "kind" in t.columns else np.full(n, odata.MINED),
                    "owner": np.full(n, -1, np.int64),
                    "key": tk,
                    "logw": t["logw"].to_numpy().astype(np.float32),
                    "near": t["near"].fill_null(-1).to_numpy() if "near" in t.columns else np.full(n, -1),
                }
            ),
        ],
        how="vertical_relaxed",
    ).with_row_index("i").sort("group", "src", "i")
    gg = parts["group"].to_numpy()
    g_off = np.searchsorted(gg, np.arange(len(g.g_off))).astype(np.int64)
    return odata.Lists(
        g_off=g_off,
        row=parts["row"].to_numpy().astype(np.int64),
        kind=parts["kind"].to_numpy().astype(np.int64),
        owner=parts["owner"].to_numpy().astype(np.int64),
        key=parts["key"].to_numpy().astype(np.int64),
        logw=parts["logw"].to_numpy().astype(np.float32),
        near=parts["near"].to_numpy().astype(np.int64),
        marked=True,
        weighted=bool(parts["logw"].ne(0).any()),
    )


def pack_unit_batches(
    g: Groups,
    lists: odata.Lists,
    ct: CostTables,
    *,
    epoch: int,
    seed: int = 0,
    max_units: int = 2,
    rank_pairs: int = 1_500_000,
    cands: int = 64,
    members: int = 6,
    delete_share: float = 0.55,
    single_dataset: bool = True,
    n_buckets: int = 3,
    rebalance: bool = False,
) -> tuple[odata.UnitStream, tuple[OmniShape, ...], np.ndarray]:
    """Build one epoch of group units (`solos=False`, `U <= max_units`) and `n_buckets` tight `OmniShape`s
    (plus per-batch `bucket_id`) so 75%+ of batches do not pay the outlier-unit padding cost.

    When `rebalance=True`: rotates 40% of `e180` groups per epoch (`(group % 5)` in two rotating shards, so 100%
    of `e180` groups appear across 2.5 epochs without drowning public/NP/heavy molecules!).
    """
    g_use = g
    if rebalance and hasattr(g, "e180"):
        shard_a = (2 * epoch) % 5
        shard_b = (2 * epoch + 1) % 5
        keep_e180 = ((g.group % 5) == shard_a) | ((g.group % 5) == shard_b)
        drop_e180 = g.e180 & (~keep_e180)
        g_use = replace(g, held=g.held | drop_e180)

    ucfg = odata.UnitConfig(
        unit_members="all",
        members=members,
        spectra_per_mol=4,
        spectra_counts=odata.TEST_SPECTRA_COUNTS,
        rank_pairs=rank_pairs,
        delete_share=delete_share,
        delete_near=1,
        single_dataset=single_dataset,
        queries=True,
        seed=seed,
    )
    items = odata.epoch_items(g_use, lists, ct, ucfg, epoch, solos=False)
    return fit_unit_batches(items["units"], lists, ct, max_units=max_units, rank_pairs=rank_pairs, cands=cands,
                            members=members, n_buckets=n_buckets)


def fit_unit_batches(us: odata.UnitStream, lists: odata.Lists, ct: CostTables, *, max_units: int, rank_pairs: int,
                     cands: int, members: int, n_buckets: int = 3, require_geometry: bool = False
                     ) -> tuple[odata.UnitStream, tuple[OmniShape, ...], np.ndarray]:
    """Fit the shared physical batch buffers to a preselected unit stream."""
    # Pack units greedily into batches of at most `max_units` units while staying within `rank_pairs`
    i_mol, i_spec, item_off, _, _ = odata.unit_instances(us, lists)
    pairs_per_inst = ct.frags[i_mol].astype(np.int64)
    unit_pairs = np.add.reduceat(pairs_per_inst, item_off[:-1]) if len(us) else np.zeros(0, np.int64)

    ends = []
    cur_u = 0
    cur_p = 0
    for u_idx in range(len(us)):
        p_u = int(unit_pairs[u_idx])
        if cur_u > 0 and (cur_u >= max_units or cur_p + p_u > rank_pairs):
            ends.append(u_idx)
            cur_u = 0
            cur_p = 0
        cur_u += 1
        cur_p += p_u
    if len(us):
        ends.append(len(us))
    us.ends = np.asarray(ends, np.int64)

    # Vectorised per-batch cap calculation across all `n_batches` packed batches!
    n_batches = len(ends)
    row_len, chunk_len = 256, 256
    starts = np.r_[0, us.ends[:-1]]
    if n_batches == 0:
        raise ValueError("pack_unit_batches produced 0 batches")

    inst_starts = item_off[starts]
    inst_ends = item_off[us.ends]
    b_inst = inst_ends - inst_starts
    all_forms = ct.formulas[i_mol].astype(np.int64)
    all_frags = ct.frags[i_mol].astype(np.int64)
    all_peaks = ct.npk[i_spec].astype(np.int64)
    inst_keys = keys_of(i_mol, i_spec)
    pos = np.minimum(np.searchsorted(ct.keys, inst_keys), len(ct.keys) - 1)
    matched = ct.keys[pos] == inst_keys
    if require_geometry and not matched.all():
        raise ValueError(f"sealed unit stream lacks {int((~matched).sum())} physical edge counts")
    all_edges = np.where(matched, ct.edges[pos].astype(np.int64), all_peaks * 16)

    def _inst_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.r_[0, np.cumsum(arr, dtype=np.int64)]
        return cs[inst_ends] - cs[inst_starts]

    b_item_rows = _inst_sum(all_forms)
    b_pairs = _inst_sum(all_frags)
    b_peaks = _inst_sum(all_peaks)
    b_edges = _inst_sum(all_edges)

    q_starts = us.m_off[starts]
    q_ends = us.m_off[us.ends]
    b_queries = q_ends - q_starts
    sp_starts = us.spec_off[q_starts]
    sp_ends = us.spec_off[q_ends]
    b_uspec = sp_ends - sp_starts
    u_peak_cs = np.r_[0, np.cumsum(ct.npk[us.spec].astype(np.int64))]
    b_upeaks = u_peak_cs[sp_ends] - u_peak_cs[sp_starts]

    col_rows = lists.row[us.col]
    c_starts = us.c_off[starts]
    c_ends = us.c_off[us.ends]
    m_atoms = ct.atoms[col_rows].astype(np.int64)
    m_bonds = ct.mol[col_rows, 3].astype(np.int64)
    m_codes = m_atoms * m_atoms
    m_frags = ct.frags[col_rows].astype(np.int64)
    m_forms = ct.formulas[col_rows].astype(np.int64)

    def _col_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.r_[0, np.cumsum(arr, dtype=np.int64)]
        return cs[c_ends] - cs[c_starts]

    b_mols = c_ends - c_starts
    b_atoms = _col_sum(m_atoms)
    b_bonds = _col_sum(m_bonds)
    b_codes = _col_sum(m_codes)
    b_frags = _col_sum(m_frags)
    b_forms = _col_sum(m_forms)
    b_rows = np.ceil(_col_sum(m_atoms + 1) / (row_len * 0.65)).astype(np.int64) + 8
    b_chunks = _col_sum((m_frags + chunk_len - 1) // chunk_len) + 4

    # Bucket batches by `b_chunks` (quantiles: p60, p92, max) so typical batches run ~4x leaner!
    nb = min(n_buckets, max(1, n_batches // 8))
    if nb == 1:
        bucket = np.zeros(n_batches, dtype=np.int64)
    else:
        qs = np.linspace(0.0, 1.0, nb + 1)[1:-1]
        # Bias splits toward capturing the bulk of small/medium batches tightly
        if nb == 3:
            qs = np.array([0.60, 0.92])
        cuts = np.unique(np.quantile(b_chunks, qs).astype(np.int64))
        bucket = np.searchsorted(cuts, b_chunks, side="left")

    K_mem = int(min(members, us.k.max())) if len(us) else 2
    shapes: list[OmniShape] = []
    uniq_b = np.unique(bucket)
    remap = np.zeros(n_batches, dtype=np.int64)
    for new_id, old_id in enumerate(uniq_b):
        sel = bucket == old_id
        remap[sel] = new_id
        caps = {
            "mols": max(int(b_mols[sel].max()), 1),
            "tokens": max(int((b_atoms[sel] + b_mols[sel]).max()), 1),
            "bonds": max(int(b_bonds[sel].max()), 1),
            "codes": max(int(b_codes[sel].max()), 1),
            "frags": max(int(b_frags[sel].max()), 1),
            "formulas": max(int(b_forms[sel].max()), 1),
            "uspectra": max(int(b_uspec[sel].max()), 1),
            "upeaks": max(int(b_upeaks[sel].max()), 1),
            "spectra": max(int(b_inst[sel].max()) + 1, 2),
            "item_rows": max(int(b_item_rows[sel].max()) + 1, 2),
            "pairs": max(int(b_pairs[sel].max()), 1),
            "peaks": max(int(b_peaks[sel].max()), 1),
            "edges": max(int(b_edges[sel].max()), 1),
        }
        sh = OmniShape.from_caps(caps, row_len, chunk_len, units=max_units, cands=cands, members=K_mem)
        rows = max(sh.rows, int(b_rows[sel].max()))
        chunks = max(sh.chunks, int(b_chunks[sel].max()))
        sh = OmniShape(
            **{
                **sh.__dict__,
                "rows": rows,
                "atoms": rows * row_len,
                "codes": rows * row_len * row_len,
                "chunks": chunks,
                "frags": chunks * chunk_len,
                "queries": max(int(b_queries[sel].max()), 1),
                "raw_peaks": True,
                "drop": True,
                "weighted": lists.weighted,
            }
        )
        shapes.append(canonical(sh))
    return us, tuple(shapes), remap


def precompute_peak_bag_cpu(
    buf_cpu: torch.Tensor,
    shape: OmniShape,
    *,
    p_max: int = 256,
    s_max: int = 12,
    peak_dropout: float = 0.0,
    compute_ann: bool = False,
    adduct_carrier: np.ndarray | None = None,
    layout: dict | None = None,
    rng: np.random.Generator | None = None,
    precompute_cell_slots: bool = False,
    fp_sidecar=None,
    mol_rows: np.ndarray | None = None,
) -> PrecomputedBagCPU:
    """Compute all peak-bag indices and optional Numba subformula annotations 100% on CPU inside DataLoader workers."""
    lay = layout if layout is not None else shape.layout()[0]
    v = views(buf_cpu, lay)
    u = decode_units(v, shape)
    U, K_mem, C = shape.units, shape.members, shape.cands
    B_q = U * K_mem

    n_mols = int(v["n"][0].item())
    n_inst = int(v["n"][1].item())
    m_atoms = v["m_atoms"].numpy()[: max(n_mols, 1)]
    max_atoms = int(m_atoms.max()) if len(m_atoms) else 1

    npk_cpu = v["s_peaks"].numpy().astype(np.int64, copy=False)
    u_valid_cpu = npk_cpu > 0
    s_query_cpu = v["s_query"].numpy().astype(np.int64, copy=False)
    s_start_cpu = np.r_[0, np.cumsum(npk_cpu[:-1])]
    p_w_cpu = v["p_w"].numpy()
    p_mz_cpu = v["p_mz"].numpy()
    s_ce_cpu = v["s_ce"].numpy()
    s_add_cpu = v["s_adduct"].numpy()
    s_chg_cpu = v["s_charge"].numpy()
    s_pol_cpu = (s_chg_cpu > 0).astype(np.int64)
    q_query_cpu = u.query.reshape(B_q).numpy()
    q_active_cpu = u.member.reshape(B_q).numpy()

    q_to_slots: dict[int, list[int]] = {}
    for s_idx in np.flatnonzero(u_valid_cpu):
        qid = int(s_query_cpu[s_idx])
        q_to_slots.setdefault(qid, []).append(int(s_idx))

    all_slots_per_q: list[list[int]] = []
    bag_slots_per_q: list[list[int]] = []
    bag_peaks_per_q: list[list[tuple[int, int, int]]] = []
    if rng is None and peak_dropout > 0.0:
        rng = np.random.default_rng()

    for b in range(B_q):
        if not q_active_cpu[b]:
            all_slots_per_q.append([])
            bag_slots_per_q.append([])
            bag_peaks_per_q.append([])
            continue
        slots = q_to_slots.get(int(q_query_cpu[b]), [])
        all_slots_per_q.append(slots)
        if len(slots) <= s_max:
            sel_slots = slots
        else:
            keys = []
            for s in slots:
                ce_row = s_ce_cpu[s]
                fin = ce_row[np.isfinite(ce_row) & (ce_row > 0.0)]
                mce = float(fin.mean()) if len(fin) else -1.0
                keys.append((int(s_pol_cpu[s]), int(s_add_cpu[s]), mce, -int(npk_cpu[s]), s))
            keys.sort()
            idx = np.linspace(0, len(keys) - 1, s_max).round().astype(int)
            sel_slots = [keys[i][-1] for i in idx]
        bag_slots_per_q.append(sel_slots)

        S_b = len(sel_slots)
        if S_b == 0:
            bag_peaks_per_q.append([])
            continue
        total_p = sum(int(npk_cpu[s]) for s in sel_slots)
        chosen: list[tuple[int, int, int]] = []
        if total_p <= p_max:
            for ls, s in enumerate(sel_slots):
                st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
                for pos in range(ln):
                    chosen.append((st + pos, ls, pos))
        else:
            quota = max(1, p_max // S_b)
            rem: list[tuple[float, int, int, int]] = []
            for ls, s in enumerate(sel_slots):
                st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
                ws = p_w_cpu[st : st + ln]
                order = np.argsort(-ws, kind="stable")
                take = min(quota, ln)
                for pos in order[:take]:
                    chosen.append((st + int(pos), ls, int(pos)))
                for pos in order[take:]:
                    rem.append((-float(ws[pos]), st + int(pos), ls, int(pos)))
            need = p_max - len(chosen)
            if need > 0 and rem:
                rem.sort()
                for _, up, ls, pos in rem[:need]:
                    chosen.append((up, ls, pos))
        if rng is not None and len(chosen) > 8:
            keep_mask = rng.random(len(chosen)) >= peak_dropout
            if keep_mask.sum() >= 4:
                chosen = [c for c, km in zip(chosen, keep_mask, strict=True) if km]
        chosen.sort(key=lambda t: (float(p_mz_cpu[t[0]]), t[1]))
        bag_peaks_per_q.append(chosen)

    max_p_raw = max((len(x) for x in bag_peaks_per_q), default=1)
    p_cap = max(16, ((p_max + 15) // 16) * 16)
    P_bag = min(64, p_cap) if max_p_raw <= 64 else p_cap
    S_bag = max(2, s_max)
    S_all = max(1, max((len(x) for x in all_slots_per_q), default=1))

    bag_up = np.zeros((B_q, P_bag), dtype=np.int64)
    bag_valid = np.zeros((B_q, P_bag), dtype=bool)
    bag_scan_idx = np.zeros((B_q, P_bag), dtype=np.int64)
    bag_local_pos = np.zeros((B_q, P_bag), dtype=np.int64)
    bag_rank_frac = np.zeros((B_q, P_bag), dtype=np.float32)
    bag_log_rank = np.zeros((B_q, P_bag), dtype=np.float32)
    scan_slot = np.zeros((B_q, S_bag), dtype=np.int64)
    scan_valid = np.zeros((B_q, S_bag), dtype=bool)
    all_slot = np.zeros((B_q, S_all), dtype=np.int64)
    all_valid = np.zeros((B_q, S_all), dtype=bool)
    n_scans_total = np.zeros(B_q, dtype=np.float32)

    for b in range(B_q):
        all_s = all_slots_per_q[b]
        n_scans_total[b] = float(len(all_s))
        for j, s in enumerate(all_s):
            all_slot[b, j] = s
            all_valid[b, j] = True
        bs = bag_slots_per_q[b]
        for j, s in enumerate(bs):
            scan_slot[b, j] = s
            scan_valid[b, j] = True
        ranks_by_slot: dict[int, np.ndarray] = {}
        for s in bs:
            st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
            ws = p_w_cpu[st : st + ln]
            order = np.argsort(-ws, kind="stable")
            rk = np.empty(ln, dtype=np.int64)
            rk[order] = np.arange(ln)
            ranks_by_slot[s] = rk
        for j, (up, ls, pos) in enumerate(bag_peaks_per_q[b]):
            s = bs[ls]
            ln = max(1, int(npk_cpu[s]))
            rk = int(ranks_by_slot[s][pos])
            bag_up[b, j] = up
            bag_valid[b, j] = True
            bag_scan_idx[b, j] = ls
            bag_local_pos[b, j] = pos
            bag_rank_frac[b, j] = rk / float(ln)
            bag_log_rank[b, j] = np.log1p(rk)

    ann_table_t: torch.Tensor | None = None
    cand_ann_idx_t: torch.Tensor | None = None
    if compute_ann and adduct_carrier is not None:
        nu = v["m_formulas"].numpy()[:min(n_mols, shape.mols)].astype(np.int64, copy=False)
        f_all = v["formulas"].numpy()
        M_cap = shape.mols
        E_el = f_all.shape[1]
        mol_fvec_cpu = np.zeros((M_cap, E_el), dtype=np.int16)
        present = np.flatnonzero(nu > 0)
        if present.size:
            ends = nu.cumsum()
            starts = (ends - nu)[present]
            mol_fvec_cpu[present] = np.maximum.reduceat(f_all[:ends[-1]], starts, axis=0)

        cand_mol_cpu = u.mol[:, None, :].expand(U, K_mem, C).reshape(B_q, C).numpy()
        cand_valid_cpu = u.live.reshape(B_q, C).numpy()
        s_pmz_cpu = v["s_pmz"].numpy()
        s_cmass_cpu = v["s_carrier_mass"].numpy() if "s_carrier_mass" in v else None
        n_add = len(adduct_carrier) if adduct_carrier is not None else 0

        ann_chunks: list[np.ndarray] = [np.zeros((1, N_ANN + 2), dtype=np.int16)]
        cur_row = 1
        cache: dict[tuple[bytes, int, int], np.ndarray] = {}
        cand_ann_idx = np.zeros((B_q, C, P_bag), dtype=np.int64)
        out_prec = np.zeros((1, N_ANN), dtype=np.int16)

        for b in range(B_q):
            if not bag_valid[b].any() or not cand_valid_cpu[b].any():
                continue
            vp = np.flatnonzero(bag_valid[b])
            ls_arr = bag_scan_idx[b, vp]
            uniq_ls = np.unique(ls_arr)
            mol_ids = cand_mol_cpu[b]
            vc = np.flatnonzero(cand_valid_cpu[b] & (mol_ids >= 0) & (mol_ids < M_cap))
            formulas = mol_fvec_cpu[mol_ids[vc]]
            _, first, group = np.unique(formulas, axis=0, return_index=True, return_inverse=True)
            order = np.argsort(group, kind="stable")
            offsets = np.r_[0, np.bincount(group, minlength=len(first)).cumsum()]
            for f_idx in np.argsort(first):
                fv = formulas[first[f_idx]]
                fb = fv.tobytes()
                fv64 = fv.astype(np.int64)
                c_arr = vc[order[offsets[f_idx]:offsets[f_idx + 1]]]
                for ls in uniq_ls:
                    ls_i = int(ls)
                    slot = int(scan_slot[b, ls_i])
                    pos_in_bag = vp[ls_arr == ls_i]
                    ckey = (fb, b, ls_i)
                    if ckey not in cache:
                        mzs = p_mz_cpu[bag_up[b, pos_in_bag]].astype(np.float64)
                        if s_cmass_cpu is not None:
                            car = float(s_cmass_cpu[slot])
                        else:
                            add_id = int(s_add_cpu[slot])
                            car = float(adduct_carrier[add_id]) if 0 <= add_id < n_add else float("nan")
                        chg = 1 if int(s_chg_cpu[slot]) >= 0 else -1
                        deltas = ion_deltas(chg, car)
                        out_pk = np.zeros((len(pos_in_bag), N_ANN), dtype=np.int16)
                        annotate(fv64, mzs, deltas, out_pk)
                        out_prec.fill(0)
                        annotate(fv64, np.array([float(s_pmz_cpu[slot])], dtype=np.float64), deltas, out_prec)
                        block = np.empty((len(pos_in_bag), N_ANN + 2), dtype=np.int16)
                        block[:, :N_ANN] = out_pk
                        block[:, N_ANN] = out_prec[0, A_MATCHED]
                        block[:, N_ANN + 1] = out_prec[0, A_ERR]
                        ann_chunks.append(block)
                        row_ids = np.arange(cur_row, cur_row + len(pos_in_bag), dtype=np.int64)
                        cur_row += len(pos_in_bag)
                        cache[ckey] = row_ids
                    cand_ann_idx[b, c_arr[:, None], pos_in_bag[None, :]] = cache[ckey][None, :]

        ann_table_t = torch.from_numpy(np.concatenate(ann_chunks, axis=0))
        cand_ann_idx_t = torch.from_numpy(cand_ann_idx)

    cell_slot_inst = None
    if precompute_cell_slots:
        cells, slots = v["i_cell"][:n_inst].numpy(), v["i_spec"][:n_inst].numpy()
        live = cells < shape.cells
        lookup = np.full((shape.cells, shape.uspectra), -1, dtype=np.int64)
        lookup[cells[live], slots[live]] = np.flatnonzero(live)
        cell_slot_inst = torch.from_numpy(lookup)
    fp_idx_t = fp_val_t = fp_off_t = None
    if fp_sidecar is not None and mol_rows is not None:
        padded_rows = np.full(shape.mols, -1, dtype=np.int64)
        n_m = min(len(mol_rows), shape.mols)
        padded_rows[:n_m] = mol_rows[:n_m]
        f_idx, f_val, f_off = fp_sidecar.gather(padded_rows)
        fp_idx_t = torch.from_numpy(f_idx.astype(np.int32, copy=False))
        fp_val_t = torch.from_numpy(f_val)
        fp_off_t = torch.from_numpy(f_off)
    inst_mol = v["i_mol"][:n_inst].numpy()
    slot_end = v["m_slot0"][:n_mols].numpy() + v["m_frags"][:n_mols].numpy()
    chunks = max(1, -(-int(slot_end.max(initial=0)) // shape.chunk_len))
    formulas = int(v["m_formulas"][:n_mols].numpy().sum(dtype=np.int64))
    return PrecomputedBagCPU(
        bag_up=torch.from_numpy(bag_up),
        bag_valid=torch.from_numpy(bag_valid),
        bag_scan_idx=torch.from_numpy(bag_scan_idx),
        bag_local_pos=torch.from_numpy(bag_local_pos),
        bag_rank_frac=torch.from_numpy(bag_rank_frac),
        bag_log_rank=torch.from_numpy(bag_log_rank),
        scan_slot=torch.from_numpy(scan_slot),
        scan_valid=torch.from_numpy(scan_valid),
        all_slot=torch.from_numpy(all_slot),
        all_valid=torch.from_numpy(all_valid),
        n_scans_total=torch.from_numpy(n_scans_total),
        n_inst=n_inst,
        max_atoms=max_atoms,
        native_peak_count=int(npk_cpu[v["i_spec"][:n_inst].numpy()].sum(dtype=np.int64)),
        native_row_count=int(v["m_formulas"].numpy()[inst_mol].sum(dtype=np.int64)),
        native_pair_count=int(v["m_frags"].numpy()[inst_mol].sum(dtype=np.int64)),
        native_chunk_count=chunks,
        native_formula_count=formulas,
        active_rows=torch.from_numpy(np.flatnonzero(u.live.reshape(B_q, C).any(dim=-1).numpy() & bag_valid.any(axis=1))),
        ann_table=ann_table_t,
        cand_ann_idx=cand_ann_idx_t,
        cell_slot_inst=cell_slot_inst,
        fp_idx=fp_idx_t,
        fp_val=fp_val_t,
        fp_off=fp_off_t,
    )


def build_peak_bag(
    v: dict[str, torch.Tensor],
    bb: BackboneOut,
    shape: OmniShape,
    *,
    p_max: int = 256,
    s_max: int = 12,
    ctx_k: int = 32,
    hard_k: int = 8,
    peak_dropout: float = 0.0,
    compute_ann: bool = False,
    pre: PrecomputedBagCPU | None = None,
    ce_dropped: bool = False,
) -> tuple[PeakBag, Units]:
    """Assemble the dense multi-scan `PeakBag` `(B_q, K, P)` from a collated `OmniShape` batch on device.

    When `pre` (`PrecomputedBagCPU`, already moved to `dev` via `transfer_precomputed`) is provided, executes 100%
    asynchronously on GPU with ZERO GPU->CPU syncs, ZERO Python loops, and ZERO main-thread Numba calls!
    """
    dev = v["n"].device
    u = decode_units(v, shape)
    U, K_mem, C = shape.units, shape.members, shape.cands
    B_q = U * K_mem
    Su = shape.uspectra
    npk = v["s_peaks"].long()

    if pre is not None:
        # Fast 100% async GPU path (zero GPU->CPU syncs!)
        bag_up_t = pre.bag_up
        bag_valid_t = pre.bag_valid
        bag_scan_idx_t = pre.bag_scan_idx
        bag_local_pos_t = pre.bag_local_pos
        bag_rank_frac_t = pre.bag_rank_frac
        bag_log_rank_t = pre.bag_log_rank
        scan_slot_t = pre.scan_slot
        scan_valid_t = pre.scan_valid
        all_slot_t = pre.all_slot
        all_valid_t = pre.all_valid
        n_scans_t = pre.n_scans_total
        n_inst = pre.n_inst
        max_atoms_hint: int | None = pre.max_atoms
        P_bag = bag_up_t.shape[1]
        S_all = all_slot_t.shape[1]
        ann_table_t = pre.ann_table
        cand_ann_idx_t = pre.cand_ann_idx
    else:
        max_atoms_hint = None
        # Fallback synchronous path (unit tests or direct callers without DataLoader precompute)
        u_valid = bb.u_valid  # (Su,)
        s_query = v["s_query"].long()  # (Su,)
        q_query = u.query.reshape(B_q)  # (B_q,)
        q_active = u.member.reshape(B_q)  # (B_q,)

        u_valid_cpu = u_valid.cpu().numpy()
        s_query_cpu = s_query.cpu().numpy()
        npk_cpu = npk.cpu().numpy()
        s_start_cpu = np.r_[0, np.cumsum(npk_cpu[:-1])]
        p_w_cpu = v["p_w"].cpu().numpy()
        p_mz_cpu = v["p_mz"].cpu().numpy()
        s_ce_cpu = v["s_ce"].cpu().numpy()
        s_add_cpu = v["s_adduct"].cpu().numpy()
        s_pol_cpu = (v["s_charge"].cpu().numpy() > 0).astype(np.int64)
        q_query_cpu = q_query.cpu().numpy()
        q_active_cpu = q_active.cpu().numpy()

        q_to_slots: dict[int, list[int]] = {}
        for s_idx in np.flatnonzero(u_valid_cpu):
            qid = int(s_query_cpu[s_idx])
            q_to_slots.setdefault(qid, []).append(int(s_idx))

        all_slots_per_q: list[list[int]] = []
        bag_slots_per_q: list[list[int]] = []
        bag_peaks_per_q: list[list[tuple[int, int, int]]] = []
        rng = np.random.default_rng() if peak_dropout > 0.0 else None

        for b in range(B_q):
            if not q_active_cpu[b]:
                all_slots_per_q.append([])
                bag_slots_per_q.append([])
                bag_peaks_per_q.append([])
                continue
            slots = q_to_slots.get(int(q_query_cpu[b]), [])
            all_slots_per_q.append(slots)
            if len(slots) <= s_max:
                sel_slots = slots
            else:
                keys = []
                for s in slots:
                    ce_row = s_ce_cpu[s]
                    fin = ce_row[np.isfinite(ce_row) & (ce_row > 0.0)]
                    mce = float(fin.mean()) if len(fin) else -1.0
                    keys.append((int(s_pol_cpu[s]), int(s_add_cpu[s]), mce, -int(npk_cpu[s]), s))
                keys.sort()
                idx = np.linspace(0, len(keys) - 1, s_max).round().astype(int)
                sel_slots = [keys[i][-1] for i in idx]
            bag_slots_per_q.append(sel_slots)

            S_b = len(sel_slots)
            if S_b == 0:
                bag_peaks_per_q.append([])
                continue
            total_p = sum(int(npk_cpu[s]) for s in sel_slots)
            chosen: list[tuple[int, int, int]] = []
            if total_p <= p_max:
                for ls, s in enumerate(sel_slots):
                    st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
                    for pos in range(ln):
                        chosen.append((st + pos, ls, pos))
            else:
                quota = max(1, p_max // S_b)
                rem: list[tuple[float, int, int, int]] = []
                for ls, s in enumerate(sel_slots):
                    st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
                    ws = p_w_cpu[st : st + ln]
                    order = np.argsort(-ws, kind="stable")
                    take = min(quota, ln)
                    for pos in order[:take]:
                        chosen.append((st + int(pos), ls, int(pos)))
                    for pos in order[take:]:
                        rem.append((-float(ws[pos]), st + int(pos), ls, int(pos)))
                need = p_max - len(chosen)
                if need > 0 and rem:
                    rem.sort()
                    for _, up, ls, pos in rem[:need]:
                        chosen.append((up, ls, pos))
            if rng is not None and len(chosen) > 8:
                keep_mask = rng.random(len(chosen)) >= peak_dropout
                if keep_mask.sum() >= 4:
                    chosen = [c for c, km in zip(chosen, keep_mask, strict=True) if km]
            chosen.sort(key=lambda t: (float(p_mz_cpu[t[0]]), t[1]))
            bag_peaks_per_q.append(chosen)

        max_p_raw = max((len(x) for x in bag_peaks_per_q), default=1)
        p_cap = max(16, ((p_max + 15) // 16) * 16)
        P_bag = min(64, p_cap) if max_p_raw <= 64 else p_cap
        S_bag = max(2, s_max)
        S_all = max(1, max((len(x) for x in all_slots_per_q), default=1))

        bag_up = np.zeros((B_q, P_bag), dtype=np.int64)
        bag_valid = np.zeros((B_q, P_bag), dtype=bool)
        bag_scan_idx = np.zeros((B_q, P_bag), dtype=np.int64)
        bag_local_pos = np.zeros((B_q, P_bag), dtype=np.int64)
        bag_rank_frac = np.zeros((B_q, P_bag), dtype=np.float32)
        bag_log_rank = np.zeros((B_q, P_bag), dtype=np.float32)
        scan_slot = np.zeros((B_q, S_bag), dtype=np.int64)
        scan_valid = np.zeros((B_q, S_bag), dtype=bool)
        all_slot = np.zeros((B_q, S_all), dtype=np.int64)
        all_valid = np.zeros((B_q, S_all), dtype=bool)
        n_scans_total = np.zeros(B_q, dtype=np.float32)

        for b in range(B_q):
            all_s = all_slots_per_q[b]
            n_scans_total[b] = float(len(all_s))
            for j, s in enumerate(all_s):
                all_slot[b, j] = s
                all_valid[b, j] = True
            bs = bag_slots_per_q[b]
            for j, s in enumerate(bs):
                scan_slot[b, j] = s
                scan_valid[b, j] = True
            ranks_by_slot: dict[int, np.ndarray] = {}
            for s in bs:
                st, ln = int(s_start_cpu[s]), int(npk_cpu[s])
                ws = p_w_cpu[st : st + ln]
                order = np.argsort(-ws, kind="stable")
                rk = np.empty(ln, dtype=np.int64)
                rk[order] = np.arange(ln)
                ranks_by_slot[s] = rk
            for j, (up, ls, pos) in enumerate(bag_peaks_per_q[b]):
                s = bs[ls]
                ln = max(1, int(npk_cpu[s]))
                rk = int(ranks_by_slot[s][pos])
                bag_up[b, j] = up
                bag_valid[b, j] = True
                bag_scan_idx[b, j] = ls
                bag_local_pos[b, j] = pos
                bag_rank_frac[b, j] = rk / float(ln)
                bag_log_rank[b, j] = np.log1p(rk)

        n_inst = int(v["n"][1].item())
        bag_up_t = torch.from_numpy(bag_up).to(dev)
        bag_valid_t = torch.from_numpy(bag_valid).to(dev)
        bag_scan_idx_t = torch.from_numpy(bag_scan_idx).to(dev)
        bag_local_pos_t = torch.from_numpy(bag_local_pos).to(dev)
        bag_rank_frac_t = torch.from_numpy(bag_rank_frac).to(dev)
        bag_log_rank_t = torch.from_numpy(bag_log_rank).to(dev)
        scan_slot_t = torch.from_numpy(scan_slot).to(dev)
        scan_valid_t = torch.from_numpy(scan_valid).to(dev)
        all_slot_t = torch.from_numpy(all_slot).to(dev)
        all_valid_t = torch.from_numpy(all_valid).to(dev)
        n_scans_t = torch.from_numpy(n_scans_total).to(dev)
        ann_table_t = None
        cand_ann_idx_t = None

    # Map (cell, spectrum_slot) -> instance index (and instance peak start) on GPU
    cells = shape.cells
    cell_slot_inst = pre.cell_slot_inst if pre is not None else None
    if cell_slot_inst is None:
        i_cell = v["i_cell"][:n_inst].long()
        i_spec = v["i_spec"][:n_inst].long()
        live_inst = i_cell < cells
        cell_slot_inst = torch.full((cells, Su), -1, dtype=torch.int64, device=dev)
        inst_ids = torch.arange(n_inst, device=dev)
        cell_slot_inst[i_cell[live_inst], i_spec[live_inst]] = inst_ids[live_inst]

    inst_npk = torch.where(torch.arange(shape.spectra, device=dev) < n_inst, npk[bb.inst_spec], 0)
    inst_pstart = torch.cumsum(inst_npk, 0) - inst_npk  # (S,)

    cell_grid = torch.arange(B_q * C, device=dev).view(B_q, C)
    bag_slot_per_peak = scan_slot_t.gather(1, bag_scan_idx_t)  # (B_q, P_bag)
    inst_for_peak = cell_slot_inst[
        cell_grid[:, :, None], bag_slot_per_peak[:, None, :].expand(B_q, C, P_bag)
    ]  # (B_q, C, P_bag)
    has_inst = (inst_for_peak >= 0) & bag_valid_t[:, None, :]
    inst_peak = torch.where(
        has_inst, inst_pstart[inst_for_peak.clamp(min=0)] + bag_local_pos_t[:, None, :], -1
    )

    inst_for_all = cell_slot_inst[
        cell_grid[:, :, None], all_slot_t[:, None, :].expand(B_q, C, S_all)
    ]  # (B_q, C, S_all)
    has_all_inst = (inst_for_all >= 0) & all_valid_t[:, None, :]
    all_scan_ll = torch.where(has_all_inst, bb.spec_ll[inst_for_all.clamp(min=0)], 0.0)

    cand_mol = u.mol[:, None, :].expand(U, K_mem, C).reshape(B_q, C)
    cand_valid = u.live.reshape(B_q, C)

    ll_mean_q = all_scan_ll.sum(dim=-1) / n_scans_t.clamp(min=1.0)[:, None]  # (B_q, C)
    ll_unit = ll_mean_q.view(U, K_mem, C)
    mem_mask = u.member[:, :, None] & u.live  # (U, K_mem, C)
    h_unit = torch.where(mem_mask, ll_unit, torch.full_like(ll_unit, -1e9)).amax(dim=1)  # (U, C)
    cols_live = u.live.any(dim=1)  # (U, C)
    h_unit = torch.where(cols_live, h_unit, torch.full_like(h_unit, -1e9))
    k_eff = min(ctx_k, C)
    top_idx = torch.topk(h_unit, k=k_eff, dim=-1).indices  # (U, k_eff)
    ctx_u = torch.zeros((U, C), dtype=torch.bool, device=dev)
    ctx_u.scatter_(1, top_idx, True)
    ctx_u = ctx_u & cols_live
    ctx_mask = ctx_u[:, None, :].expand(U, K_mem, C).reshape(B_q, C)

    hk_eff = min(hard_k, C)
    hard_idx = torch.topk(h_unit, k=hk_eff, dim=-1).indices  # (U, hk_eff)
    hard_u = torch.zeros((U, C), dtype=torch.bool, device=dev)
    hard_u.scatter_(1, hard_idx, True)
    hard_u = hard_u & cols_live
    hard_cols = hard_u[:, None, :].expand(U, K_mem, C).reshape(B_q, C)

    if pre is None and compute_ann and bb.mol_formula_vec is not None and bb.adduct_carrier is not None:
        mol_fvec_cpu = bb.mol_formula_vec.cpu().numpy()
        carrier_cpu = bb.adduct_carrier.cpu().numpy()
        cand_mol_cpu = cand_mol.cpu().numpy()
        cand_valid_cpu = cand_valid.cpu().numpy()
        s_add_cpu = v["s_adduct"].cpu().numpy()
        s_chg_cpu = v["s_charge"].cpu().numpy()
        s_pmz_cpu = v["s_pmz"].cpu().numpy()
        n_add = len(carrier_cpu)

        ann_chunks: list[np.ndarray] = [np.zeros((1, N_ANN + 2), dtype=np.int16)]
        cur_row = 1
        cache: dict[tuple[bytes, int, int], np.ndarray] = {}
        cand_ann_idx = np.zeros((B_q, C, P_bag), dtype=np.int64)
        out_prec = np.zeros((1, N_ANN), dtype=np.int16)

        for b in range(B_q):
            if not bag_valid[b].any() or not cand_valid_cpu[b].any():
                continue
            vp = np.flatnonzero(bag_valid[b])
            ls_arr = bag_scan_idx[b, vp]
            uniq_ls = np.unique(ls_arr)
            vc = np.flatnonzero(cand_valid_cpu[b])
            f_groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
            for c_idx in vc:
                m_idx = int(cand_mol_cpu[b, c_idx])
                if m_idx < 0 or m_idx >= len(mol_fvec_cpu):
                    continue
                fv = mol_fvec_cpu[m_idx]
                fb = fv.tobytes()
                if fb not in f_groups:
                    f_groups[fb] = (fv, [int(c_idx)])
                else:
                    f_groups[fb][1].append(int(c_idx))

            for fb, (fv, c_list) in f_groups.items():
                fv64 = fv.astype(np.int64)
                c_arr = np.asarray(c_list, dtype=np.int64)
                for ls in uniq_ls:
                    ls_i = int(ls)
                    slot = int(scan_slot[b, ls_i])
                    pos_in_bag = vp[ls_arr == ls_i]
                    ckey = (fb, b, ls_i)
                    if ckey not in cache:
                        mzs = p_mz_cpu[bag_up[b, pos_in_bag]].astype(np.float64)
                        add_id = int(s_add_cpu[slot])
                        car = float(carrier_cpu[add_id]) if 0 <= add_id < n_add else float("nan")
                        chg = 1 if int(s_chg_cpu[slot]) >= 0 else -1
                        deltas = ion_deltas(chg, car)
                        out_pk = np.zeros((len(pos_in_bag), N_ANN), dtype=np.int16)
                        annotate(fv64, mzs, deltas, out_pk)
                        out_prec.fill(0)
                        annotate(fv64, np.array([float(s_pmz_cpu[slot])], dtype=np.float64), deltas, out_prec)
                        block = np.empty((len(pos_in_bag), N_ANN + 2), dtype=np.int16)
                        block[:, :N_ANN] = out_pk
                        block[:, N_ANN] = out_prec[0, A_MATCHED]
                        block[:, N_ANN + 1] = out_prec[0, A_ERR]
                        ann_chunks.append(block)
                        row_ids = np.arange(cur_row, cur_row + len(pos_in_bag), dtype=np.int64)
                        cur_row += len(pos_in_bag)
                        cache[ckey] = row_ids
                    cand_ann_idx[b, c_arr[:, None], pos_in_bag[None, :]] = cache[ckey][None, :]

        ann_table_t = torch.from_numpy(np.concatenate(ann_chunks, axis=0)).to(dev)
        cand_ann_idx_t = torch.from_numpy(cand_ann_idx).to(dev)

    raw_pk = v["s_raw_peaks"].float() if "s_raw_peaks" in v else npk.float()
    s_pol = (v["s_charge"] > 0).long()
    peak_slot_t = bag_slot_per_peak
    all_scan_bb_log_rho = bb.log_rho[all_slot_t] * all_valid_t.float()

    # Vectorised spectrum-inferred effective collision energy per unique scan slot (formula-free, always available
    # even when reported CE is NaN on 100% of H1 and 64% of NP500): [f_prec, mean_rel_mz, std_rel_mz, w_entropy].
    with torch.autocast(dev.type, enabled=False):
        up_v = bb.up_valid
        up_s_clamped = bb.up_spec.clamp(0, Su - 1)
        up_w = torch.where(up_v, v["p_w"].float().clamp(min=0.0), 0.0)
        up_pmz = v["s_pmz"].float()[up_s_clamped].clamp(min=1.0)
        up_mz = v["p_mz"].float()
        rel_mz = (up_mz / up_pmz).clamp(0.0, 1.2)
        is_prec = ((up_mz - up_pmz).abs() <= 1.5).float()
        neg_wlogw = -up_w * torch.log(up_w.clamp(min=1e-8))
        e_pack = torch.stack([up_w, up_w * is_prec, up_w * rel_mz, up_w * rel_mz.square(), neg_wlogw], dim=-1)
        e_sums = segment_pool(e_pack, torch.where(up_v, up_s_clamped, Su), Su)
        w_sum = e_sums[:, 0].clamp(min=1e-8)
        f_prec = (e_sums[:, 1] / w_sum).clamp(0.0, 1.0)
        mean_rmz = (e_sums[:, 2] / w_sum).clamp(0.0, 1.2)
        std_rmz = torch.sqrt((e_sums[:, 3] / w_sum - mean_rmz.square()).clamp(min=0.0) + 1e-6)
        h_raw = (e_sums[:, 4] / w_sum + torch.log(w_sum)).clamp(min=0.0)
        w_ent = (h_raw / torch.log(npk.float().clamp(min=2.0))).clamp(0.0, 1.0)
        slot_energy = torch.stack([f_prec, mean_rmz, std_rmz, w_ent], dim=-1) * bb.u_valid[:, None].float()
        scan_energy_t = slot_energy[scan_slot_t] * scan_valid_t[..., None].float()
        all_scan_energy_t = slot_energy[all_slot_t] * all_valid_t[..., None].float()

    bag = PeakBag(
        mz=v["p_mz"][bag_up_t] * bag_valid_t.double(),
        pmz=v["s_pmz"][peak_slot_t].float(),
        w=v["p_w"][bag_up_t].float() * bag_valid_t.float(),
        rank_frac=bag_rank_frac_t,
        log_rank=bag_log_rank_t,
        raw_peaks=raw_pk[peak_slot_t],
        valid=bag_valid_t,
        scan_idx=bag_scan_idx_t,
        adduct=v["s_adduct"][peak_slot_t].long(),
        polarity=s_pol[peak_slot_t],
        ce=v["s_ce"][peak_slot_t].float(),
        gate=bb.gate[bag_up_t],
        scan_valid=scan_valid_t,
        scan_adduct=v["s_adduct"][scan_slot_t].long(),
        scan_polarity=s_pol[scan_slot_t],
        scan_ce=v["s_ce"][scan_slot_t].float(),
        scan_pmz=v["s_pmz"][scan_slot_t].float(),
        scan_raw_peaks=raw_pk[scan_slot_t],
        scan_n_peaks=npk[scan_slot_t].float(),
        inst_peak=inst_peak,
        all_scan_valid=all_valid_t,
        all_scan_adduct=v["s_adduct"][all_slot_t].long(),
        all_scan_polarity=s_pol[all_slot_t],
        all_scan_ce=v["s_ce"][all_slot_t].float(),
        all_scan_pmz=v["s_pmz"][all_slot_t].float(),
        all_scan_raw_peaks=raw_pk[all_slot_t],
        all_scan_n_peaks=npk[all_slot_t].float(),
        all_scan_ll=all_scan_ll,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        ctx_mask=ctx_mask,
        n_scans_total=n_scans_t,
        all_scan_bb_log_rho=all_scan_bb_log_rho,
        ann_table=ann_table_t,
        cand_ann_idx=cand_ann_idx_t,
        hard_cols=hard_cols,
        max_atoms=max_atoms_hint,
        inst_for_all=inst_for_all,
        peak_evidence_offset=(
            bb.peak_evidence_offset[bag_up_t] * bag_valid_t.float() if bb.peak_evidence_offset is not None else None
        ),
        fp_idx=pre.fp_idx if pre is not None else None,
        fp_val=pre.fp_val if pre is not None else None,
        fp_off=pre.fp_off if pre is not None else None,
        scan_energy=scan_energy_t,
        all_scan_energy=all_scan_energy_t,
        ce_dropped=ce_dropped,
    )
    return bag, u
