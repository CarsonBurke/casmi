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

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.data.held_panels import SERIES, exclusion
from casmi.e2s.kpack import PackedSpectra, PackedStore, canonical
from casmi.e2s.ktrain import CostTables, Groups, KShape, held_groups
from casmi.isoformer.backbone import BackboneOut
from casmi.isoformer.model import PeakBag
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape, Units, units as decode_units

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
) -> SplitData:
    """Load `kmine2` with `series-guard-v2` exclusion and carve out `n_val_groups` disjoint formula val groups."""
    excl = exclusion((SERIES,))
    base_held = held_groups(sel_dir, groups_dir)
    g_all = Groups.load(base_held, groups_dir, excl)
    key_all, vocab = odata.list_keys(groups_dir, g_all)

    # Identify eligible k >= 2 groups that appear in lists_r0.parquet
    r0 = pl.read_parquet(groups_dir / "lists_r0.parquet")
    r0_grps = set(r0["group"].unique().to_list())
    n_spec = np.diff(g_all.spec_off)
    active = (~g_all.held) & (n_spec > 0)
    grp_cnt = np.bincount(g_all.group[active], minlength=len(g_all.g_off) - 1)
    elig = np.array([gi for gi in np.flatnonzero(grp_cnt >= 2) if int(gi) in r0_grps], dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(elig)
    val_grps = np.sort(perm[:n_val_groups])
    val_set = set(val_grps.tolist())
    train_held = np.unique(np.r_[base_held, val_grps])

    # Load train Groups with val_grps added to held (so val_grps are excluded from training)
    g_train = Groups.load(train_held, groups_dir, excl)
    key_tr, vocab_tr = odata.list_keys(groups_dir, g_train)
    # Build filtered mined tables in memory (write to scratch only if needed; Lists.mined reads parquet path,
    # so we build Lists directly from the filtered DataFrame using a clean helper!)
    lists_train = _lists_from_df(g_train, key_tr, r0.filter(~pl.col("group").is_in(val_grps.tolist())), vocab_tr)

    # Validation Groups: hold out everything EXCEPT val_grps (so unit_epoch only builds units from val_grps!)
    all_grps = np.arange(len(g_all.g_off) - 1, dtype=np.int64)
    val_held = np.array([gi for gi in all_grps if int(gi) not in val_set], dtype=np.int64)
    g_val = Groups.load(val_held, groups_dir, excl)
    key_va, vocab_va = odata.list_keys(groups_dir, g_val)
    lists_val = _lists_from_df(g_val, key_va, r0.filter(pl.col("group").is_in(val_grps.tolist())), vocab_va)

    store = PackedStore(groups_dir / "packed")
    spectra = PackedSpectra.load(groups_dir / "spectra")
    ct = CostTables(store, spectra, groups_dir / "edges_m2.npz")
    raw_peaks = odata.store_peak_counts(spectra)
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
) -> tuple[odata.UnitStream, OmniShape]:
    """Build one epoch of group units (`solos=False`, `U <= max_units`) and a tight `OmniShape` covering them all."""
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
    items = odata.epoch_items(g, lists, ct, ucfg, epoch, solos=False)
    us = items["units"]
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

    # Compute exact max caps across all packed batches so OmniCollator NEVER overflows
    n_batches = len(ends)
    max_mols = max_atoms = max_bonds = max_codes = max_frags = max_forms = 0
    max_uspec = max_upeaks = max_inst = max_item_rows = max_pairs = max_peaks = max_edges = 0
    max_rows = max_chunks = max_queries = 0
    row_len, chunk_len = 256, 256

    starts = np.r_[0, us.ends[:-1]]
    for b_idx in range(n_batches):
        a, e = int(starts[b_idx]), int(us.ends[b_idx])
        sub = us.slice(a, e)
        im, isp, _, _, _ = odata.unit_instances(sub, lists)
        um = np.unique(im)
        # Distinct (query, spectrum) slots in this batch
        k_spec = np.diff(sub.spec_off)
        n_q = int(len(sub.member))
        n_us = int(k_spec.sum())
        u_specs = sub.spec
        n_up = int(ct.peaks[u_specs].sum())
        max_queries = max(max_queries, n_q)
        max_uspec = max(max_uspec, n_us)
        max_upeaks = max(max_upeaks, n_up)
        max_mols = max(max_mols, len(um))
        na = ct.atoms[um]
        nf = ct.frags[um]
        max_atoms = max(max_atoms, int(na.sum()))
        max_bonds = max(max_bonds, int(ct.bonds[um].sum()))
        max_codes = max(max_codes, int((na * na).sum()))
        max_frags = max(max_frags, int(nf.sum()))
        max_forms = max(max_forms, int(ct.formulas[um].sum()))
        max_inst = max(max_inst, len(im))
        max_item_rows = max(max_item_rows, int(ct.formulas[im].sum()))
        max_pairs = max(max_pairs, int(ct.frags[im].sum()))
        max_peaks = max(max_peaks, int(ct.peaks[isp].sum()))
        max_edges = max(max_edges, int(ct.inst(im, isp).sum()))
        # Conservative upper bound on packed token rows & fragment chunks
        max_rows = max(max_rows, int(np.ceil((na.sum() + len(um)) / (row_len * 0.75))) + 4)
        max_chunks = max(max_chunks, int(np.ceil(nf.sum() / chunk_len)) + len(um))

    caps = {
        "mols": max(max_mols, 1),
        "atoms": max(max_atoms, 1),
        "bonds": max(max_bonds, 1),
        "codes": max(max_codes, 1),
        "frags": max(max_frags, 1),
        "formulas": max(max_forms, 1),
        "uspectra": max(max_uspec, 1),
        "upeaks": max(max_upeaks, 1),
        "spectra": max(max_inst + 1, 2),
        "item_rows": max(max_item_rows + 1, 2),
        "pairs": max(max_pairs, 1),
        "peaks": max(max_peaks, 1),
        "edges": max(max_edges, 1),
    }
    K_mem = int(min(members, us.k.max())) if len(us) else 2
    shape = OmniShape.from_caps(caps, row_len, chunk_len, units=max_units, cands=cands, members=K_mem)
    rows = max(shape.rows, max_rows)
    chunks = max(shape.chunks, max_chunks)
    shape = OmniShape(
        **{
            **shape.__dict__,
            "rows": rows,
            "atoms": rows * row_len,
            "codes": rows * row_len * row_len,
            "chunks": chunks,
            "frags": chunks * chunk_len,
            "queries": max(max_queries, 1),
            "raw_peaks": True,
            "drop": True,
            "weighted": lists.weighted,
        }
    )
    return us, canonical(shape)


def build_peak_bag(
    v: dict[str, torch.Tensor],
    bb: BackboneOut,
    shape: OmniShape,
    *,
    p_max: int = 256,
    s_max: int = 12,
    ctx_k: int = 32,
    peak_dropout: float = 0.0,
) -> tuple[PeakBag, Units]:
    """Assemble the dense multi-scan `PeakBag` `(B_q, K, P)` from a collated `OmniShape` batch on device.

    - Selects up to `s_max` diverse scans per query for `Q_bag` peaks (keeping ALL scans in `all_scan_*` for
      exact kinetic `spec_ll` aggregation!).
    - Stratifies up to `p_max` peaks across the `<= s_max` selected scans (sorted by `(mz, scan_idx)`).
    - Computes the unit-shared hard rival context `ctx_mask` = top-`ctx_k` candidates per unit by unit-max
      frozen `omni-kin2` per-scan `ll` (100% shared across all `m` members of unit `u`, zero label leakage!).
    """
    dev = v["n"].device
    u = decode_units(v, shape)
    U, K_mem, C = shape.units, shape.members, shape.cands
    B_q = U * K_mem

    # 1. Per-query spectrum slots: `s_query[slot]` maps each valid spectrum slot `0..Su-1` to query `0..nq-1`.
    Su = shape.uspectra
    npk = v["s_peaks"].long()
    u_valid = bb.u_valid  # (Su,)
    s_query = v["s_query"].long()  # (Su,)
    q_query = u.query.reshape(B_q)  # (B_q,)
    q_active = u.member.reshape(B_q)  # (B_q,)

    # Move small index metadata to CPU once (only ~20-100 slots per batch!) to build exact stratified peak indices
    # cleanly without nested GPU loops, then gather all bulk features in one vectorized GPU pass.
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

    # Map query_id -> list of valid spectrum slot indices
    q_to_slots: dict[int, list[int]] = {}
    for s_idx in np.flatnonzero(u_valid_cpu):
        qid = int(s_query_cpu[s_idx])
        q_to_slots.setdefault(qid, []).append(int(s_idx))

    # Build per-B_q lists of ALL slots and diverse `<= s_max` bag slots + stratified peaks
    all_slots_per_q: list[list[int]] = []
    bag_slots_per_q: list[list[int]] = []
    bag_peaks_per_q: list[list[tuple[int, int, int]]] = []  # (up_idx, local_scan_idx, local_peak_pos)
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
            # Diverse selection across (polarity, adduct, mean_ce) so veto scans are always kept
            keys = []
            for s in slots:
                ce_row = s_ce_cpu[s]
                fin = ce_row[np.isfinite(ce_row)]
                mce = float(fin.mean()) if len(fin) else -1.0
                keys.append((int(s_pol_cpu[s]), int(s_add_cpu[s]), mce, -int(npk_cpu[s]), s))
            keys.sort()
            idx = np.linspace(0, len(keys) - 1, s_max).round().astype(int)
            sel_slots = [keys[i][-1] for i in idx]
        bag_slots_per_q.append(sel_slots)

        # Stratified peak selection across sel_slots up to p_max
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
        # Deterministic sort by (mz, local_scan_idx)
        chosen.sort(key=lambda t: (float(p_mz_cpu[t[0]]), t[1]))
        bag_peaks_per_q.append(chosen)

    # Dynamic padded dimensions (rounded to 16 for P_bag so flex_attention runs fast!)
    max_p_raw = max((len(x) for x in bag_peaks_per_q), default=1)
    P_bag = max(16, ((max(max_p_raw, 1) + 15) // 16) * 16)
    S_bag = max(1, max((len(x) for x in bag_slots_per_q), default=1))
    S_all = max(1, max((len(x) for x in all_slots_per_q), default=1))

    # Build CPU index tensors and copy once to GPU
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
        # Within-scan intensity ranks for chosen peaks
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

    # Map (cell, spectrum_slot) -> instance index (and instance peak start) on GPU
    n_inst = int(v["n"][1].item())
    i_cell = v["i_cell"][:n_inst].long()
    i_spec = v["i_spec"][:n_inst].long()
    cells = shape.cells
    live_inst = i_cell < cells

    # Build lookup table: (cells, Su) is tiny? Wait: cells <= 768, Su <= 64 -> 49k ints (200 KB)! Super fast!
    cell_slot_inst = torch.full((cells, Su), -1, dtype=torch.int64, device=dev)
    inst_ids = torch.arange(n_inst, device=dev)
    cell_slot_inst[i_cell[live_inst], i_spec[live_inst]] = inst_ids[live_inst]

    # Instance peak starts: cumulative sum of peaks per instance
    inst_npk = torch.where(torch.arange(shape.spectra, device=dev) < n_inst, npk[bb.inst_spec], 0)
    inst_pstart = torch.cumsum(inst_npk, 0) - inst_npk  # (S,)

    # Transfer compact bag indices to GPU
    bag_up_t = torch.from_numpy(bag_up).to(dev)
    bag_valid_t = torch.from_numpy(bag_valid).to(dev)
    bag_scan_idx_t = torch.from_numpy(bag_scan_idx).to(dev)
    bag_local_pos_t = torch.from_numpy(bag_local_pos).to(dev)
    scan_slot_t = torch.from_numpy(scan_slot).to(dev)
    scan_valid_t = torch.from_numpy(scan_valid).to(dev)
    all_slot_t = torch.from_numpy(all_slot).to(dev)
    all_valid_t = torch.from_numpy(all_valid).to(dev)
    n_scans_t = torch.from_numpy(n_scans_total).to(dev)

    # Gather inst_peak (B_q, C, P_bag) and all_scan_ll (B_q, C, S_all)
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

    # Compute unit-shared hard rival context `ctx_mask`: top-`ctx_k` candidates per unit by unit-max per-scan
    # frozen `omni-kin2` ll (100% shared across all m members of unit u -> exact donor-centring cancellation,
    # zero label leak, exact train/eval match!).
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

    # Gather peak & scan physics tensors
    raw_pk = v["s_raw_peaks"].float() if "s_raw_peaks" in v else npk.float()
    s_pol = (v["s_charge"] > 0).long()
    peak_slot_t = bag_slot_per_peak
    bag = PeakBag(
        mz=v["p_mz"][bag_up_t] * bag_valid_t.double(),
        pmz=v["s_pmz"][peak_slot_t].float(),
        w=v["p_w"][bag_up_t].float() * bag_valid_t.float(),
        rank_frac=torch.from_numpy(bag_rank_frac).to(dev),
        log_rank=torch.from_numpy(bag_log_rank).to(dev),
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
    )
    return bag, u
