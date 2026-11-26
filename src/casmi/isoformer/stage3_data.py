"""Stage 3 unified bag dataset & packer (`lists-s3` multi-formula + certified-edit + ABSENT bags).

Reads `b61b422b`'s sealed `lists-s3/` pack (`bags.parquet`, `lists_s3.parquet`, `edges.npz`) against the existing
`data/e2s/kmine2/{packed,spectra}` stores, enforcing disjoint train/val formula-group splits matching Stage 2's
`val_groups` so Stage 3 training never touches any Stage 2 validation group.

Key safety invariants:
  - Auto-audits every external chemistry channel (`ana_wmean`, `lib_sim_max`, `writer_pmi`, `s1p_xe`) on the
    training split before enabling it: any channel with `pos_coverage < 0.25 * neg_coverage` (e.g. strictly
    self-excluded `lib_sim_max` having 0% truth coverage) is masked `valid=False` so the model can never learn
    an inverted/spurious negative weight on library hits.
  - Precomputes `PeakBag` + Numba `annotate` inside DataLoader workers (`PrecomputedBagCPU`) and calls
    `release_random()` periodically so host page cache stays bounded.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.data import (
    PrecomputedBagCPU,
    precompute_peak_bag_cpu,
)
from casmi.isoformer.eval import _pack_read_batches
from casmi.isoformer.library import LibraryEvidence
from casmi.isoformer.library_data import LibrarySidecar, move_library, project_library
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape

EV_CHANNELS: tuple[str, ...] = ("ana_wmean", "lib_sim_max", "writer_pmi", "s1p_xe")


class Stage3MetaBatch(NamedTuple):
    """Per-batch Stage 3 metadata aligned 1:1 with the `(B_q, C)` candidate grid."""

    cand_formula_id: torch.Tensor  # (B_q, C) int64 (-1 where invalid)
    cand_ev: torch.Tensor  # (B_q, C, E_ev) float32
    cand_ev_valid: torch.Tensor  # (B_q, C, E_ev) bool
    truth_idx: torch.Tensor  # (B_q,) int64 (-1 when absent/padding)
    bag_has_truth: torch.Tensor  # (B_q,) bool
    active: torch.Tensor  # (B_q,) bool
    cand_is_edit: torch.Tensor  # (B_q, C) bool (for anti-edit bias audit)
    cand_is_wrong_formula: torch.Tensor  # (B_q, C) bool (for cross-formula audit)
    library_features: LibraryEvidence | None = None


def transfer_s3_meta(meta: Stage3MetaBatch, device: torch.device) -> Stage3MetaBatch:
    return Stage3MetaBatch(*(t.to(device, non_blocking=True) for t in meta[:-1]),
                           move_library(meta.library_features, device))


@dataclass
class Stage3Pack:
    rs: odata.QueryReadSet
    shapes: tuple[OmniShape, ...]
    bucket: np.ndarray
    cell_fid: np.ndarray  # (n_cells,) int64
    cell_ev: np.ndarray  # (n_cells, E_ev) float32
    cell_ev_valid: np.ndarray  # (n_cells, E_ev) bool
    cell_is_true: np.ndarray  # (n_cells,) bool
    cell_is_edit: np.ndarray  # (n_cells,) bool
    cell_is_wf: np.ndarray  # (n_cells,) bool
    unit_has_truth: np.ndarray  # (n_units,) bool
    query_to_bag: np.ndarray  # (n_queries,) original signed bag id
    enabled_ev_channels: tuple[str, ...]
    n_bags: int
    n_present: int
    n_absent: int


def save_stage3_plan(path: Path, train: Stage3Pack, val: Stage3Pack) -> None:
    packs = []
    for pack in (train, val):
        rows = copy(pack.rs)
        rows.store = rows.spectra = None
        packs.append(replace(pack, rs=rows))
    save_atomic(tuple(packs), path)


def audit_ev_channels(lists_df: pl.DataFrame, channels: tuple[str, ...] = EV_CHANNELS) -> tuple[str, ...]:
    """Enable only external chemistry channels with verified non-degenerate positive coverage on training rows."""
    if "is_true" not in lists_df.columns or lists_df.height == 0:
        return ()
    pos = lists_df.filter(pl.col("is_true"))
    neg = lists_df.filter(~pl.col("is_true"))
    if pos.height == 0 or neg.height == 0:
        return ()
    enabled: list[str] = []
    for ch in channels:
        if ch not in lists_df.columns:
            continue
        p_rate = float(pos[ch].is_not_null().mean())
        n_rate = float(neg[ch].is_not_null().mean())
        if p_rate >= 1e-4 and p_rate >= 0.25 * n_rate:
            enabled.append(ch)
    return tuple(enabled)


def build_stage3_pack(
    name: str,
    bags_df: pl.DataFrame,
    lists_df: pl.DataFrame,
    store: PackedStore,
    spectra: PackedSpectra,
    ct: CostTables,
    *,
    cands: int = 64,
    max_units: int = 4,
    eval_pairs: int = 1_100_000,
    enabled_ev_channels: tuple[str, ...] | None = None,
    n_ev_channels: int = 4,
    n_buckets: int = 3,
    seed: int = 0,
) -> Stage3Pack:
    """Pack Stage 3 `bags_df` + `lists_df` into a bucketed `QueryReadSet` with per-cell metadata arrays."""
    b_live = bags_df.filter(pl.col("spectra").list.len() > 0)
    l_live = lists_df.join(b_live.select("bag_id", "bag_has_truth"), on="bag_id", how="inner")
    # Cap width to `cands` cleanly (keep truth + lowest-rank rivals if any bag ever exceeds `cands`)
    ties = [name for name in ("rank", "row", "ik14", "key") if name in l_live]
    l_live = l_live.sort(["bag_id", "is_true", *ties], descending=[False, True, *([False] * len(ties))])
    l_live = l_live.with_columns(pl.cum_count("row").over("bag_id").alias("_pos")).filter(pl.col("_pos") <= cands).drop("_pos")

    # Compact bag_id ordering (sorted by scan count + width for tight bucket packing, or shuffled within buckets later)
    b_stats = (
        l_live.group_by("bag_id")
        .agg(pl.len().alias("_nc"), pl.col("bag_has_truth").first().alias("_ht"))
        .join(b_live.select("bag_id", pl.col("spectra").list.len().alias("_ns")), on="bag_id", how="inner")
        .sort("bag_id")
    )
    rng = np.random.default_rng(seed)
    b_stats = b_stats.with_columns(pl.Series("_rnd", rng.random(b_stats.height))).sort(["_ns", "_nc", "_rnd"]).with_row_index("q_compact")

    l_live = (
        l_live.join(b_stats.select("bag_id", "q_compact"), on="bag_id", how="inner", maintain_order="left")
        .with_columns(pl.Series("_crnd", rng.random(l_live.height)))
        .sort(["q_compact", "bag_id", "_crnd"])
        .drop("_crnd")
        .with_row_index("sel_cell")
    )
    if "formula" in l_live.columns:
        f_vocab = l_live.select("formula").unique(maintain_order=True).with_row_index("_fid")
        l_live = l_live.join(f_vocab, on="formula", how="left", maintain_order="left")
    else:
        l_live = l_live.with_columns(pl.lit(-1, dtype=pl.Int64).alias("_fid"))

    terms = l_live.select("sel_cell", "q_compact", "row", "bag_id").join(
        b_live.select("bag_id", "spectra"), on="bag_id", how="inner", maintain_order="left"
    ).explode("spectra", empty_as_null=False)
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )

    en_ch = enabled_ev_channels if enabled_ev_channels is not None else audit_ev_channels(l_live, EV_CHANNELS[:n_ev_channels])
    n_cells = l_live.height
    cell_ev = np.zeros((n_cells, n_ev_channels), dtype=np.float32)
    cell_ev_v = np.zeros((n_cells, n_ev_channels), dtype=bool)
    for ci, cname in enumerate(EV_CHANNELS[:n_ev_channels]):
        if cname in en_ch and cname in l_live.columns:
            arr = l_live[cname].to_numpy().astype(np.float32)
            ok_v = np.isfinite(arr)
            cell_ev[:, ci] = np.where(ok_v, arr, 0.0)
            cell_ev_v[:, ci] = ok_v

    cell_fid = l_live["_fid"].fill_null(-1).to_numpy().astype(np.int64)
    cell_is_true = l_live["is_true"].fill_null(False).to_numpy().astype(bool)
    cell_is_edit = (
        l_live["is_generated"].fill_null(False).to_numpy().astype(bool)
        if "is_generated" in l_live.columns
        else (l_live["origin"].eq("certified_edit").fill_null(False).to_numpy().astype(bool) if "origin" in l_live.columns else np.zeros(n_cells, dtype=bool))
    )
    cell_is_wf = (
        l_live["is_wrong_formula"].fill_null(False).to_numpy().astype(bool)
        if "is_wrong_formula" in l_live.columns
        else np.zeros(n_cells, dtype=bool)
    )
    unit_has_truth = b_stats["_ht"].to_numpy().astype(bool)

    rs = odata.QueryReadSet(name, store, spectra, cells, cands=cands)
    shapes, bucket = _pack_read_batches(rs, ct, cands=cands, max_units=max_units, eval_pairs=eval_pairs, n_buckets=n_buckets)
    return Stage3Pack(
        rs=rs,
        shapes=shapes,
        bucket=bucket,
        cell_fid=cell_fid,
        cell_ev=cell_ev,
        cell_ev_valid=cell_ev_v,
        cell_is_true=cell_is_true,
        cell_is_edit=cell_is_edit,
        cell_is_wf=cell_is_wf,
        unit_has_truth=unit_has_truth,
        query_to_bag=b_stats["bag_id"].to_numpy(),
        enabled_ev_channels=en_ch,
        n_bags=b_stats.height,
        n_present=int(unit_has_truth.sum()),
        n_absent=int((~unit_has_truth).sum()),
    )


def load_stage3_splits(
    s3_dir: Path,
    val_groups: np.ndarray,
    *,
    fallback_store: PackedStore | None = None,
    fallback_spectra: PackedSpectra | None = None,
    cands: int = 64,
    max_units: int = 4,
    n_ev_channels: int = 4,
    seed: int = 0,
    require_sealed_edges: bool = True,
    require_inherited_val: bool = False,
    blocked_bags: pl.Series | None = None,
    plan: Path | None = None,
    extra_selection_keys: pl.Series | None = None,
    raw_spectra_store: Path | None = None,
) -> tuple[Stage3Pack, Stage3Pack, PackedStore, PackedSpectra, np.ndarray]:
    """Load `s3_dir/{manifest.json,bags.parquet,lists_s3.parquet,edges.npz}` opening the receipt's exact `stores.packed`
    and `stores.spectra` (e.g. `switch-pack/packed` with appended switch rows) independently of any legacy store."""
    import json

    manifest_p = s3_dir / "manifest.json"
    if manifest_p.exists():
        mf = json.loads(manifest_p.read_text())
        stores = mf.get("stores", {})
        p_path = Path(stores["packed"])
        s_path = Path(stores["spectra"])
        store = PackedStore(p_path)
        spectra = PackedSpectra.load(s_path)
    elif fallback_store is not None and fallback_spectra is not None:
        store, spectra = fallback_store, fallback_spectra
    else:
        raise FileNotFoundError(f"Missing {manifest_p} and no fallback stores provided")

    edges_p = s3_dir / "edges.npz"
    if require_sealed_edges and not edges_p.exists():
        raise FileNotFoundError(f"Missing sealed {edges_p} (wait for edge count seal before fitting)")
    if extra_selection_keys is not None and (plan is not None or not require_inherited_val):
        raise ValueError("extra selection keys require building an inherited Stage 3 split")
    raw_peaks = odata.store_peak_counts(spectra, raw_spectra_store)
    if plan is not None:
        tr_pack, val_pack = torch.load(plan, map_location="cpu", weights_only=False)
        for pack in (tr_pack, val_pack):
            pack.rs.store, pack.rs.spectra = store, spectra
        return tr_pack, val_pack, store, spectra, raw_peaks

    ct = CostTables(store, spectra, edges_p if edges_p.exists() else None)

    bags = pl.read_parquet(s3_dir / "bags.parquet")
    lists = pl.read_parquet(s3_dir / "lists_s3.parquet")

    # Sanity-check all candidate rows are in-bounds of the receipt's PackedStore (catches prefix-store mismatch!)
    max_row = int(lists["row"].max()) if lists.height else -1
    n_mols_store = len(store.atom_off) - 1
    if max_row >= n_mols_store:
        raise ValueError(f"lists_s3 row {max_row} >= PackedStore size {n_mols_store} ({store.root})")

    val_list = val_groups.tolist()
    b_val = bags.filter(pl.col("group").is_in(val_list))
    b_tr = bags.filter(~pl.col("group").is_in(val_list))
    # Fallback: if val_groups has < 200 bags in lists_s3, carve a deterministic 10% group holdout from bags
    if require_inherited_val and (b_val.is_empty() or b_tr.is_empty()):
        raise ValueError("the inherited group holdout must retain Stage 3 fit and selection bags")
    if not require_inherited_val and b_val.height < 200:
        all_grps = np.sort(bags["group"].unique().to_numpy())
        rng = np.random.default_rng(seed + 42)
        v_grps = set(rng.permutation(all_grps)[: max(1, len(all_grps) // 10)].tolist())
        b_val = bags.filter(pl.col("group").is_in(list(v_grps)))
        b_tr = bags.filter(~pl.col("group").is_in(list(v_grps)))

    selection_keys = b_val["truth_key"].unique() if require_inherited_val else None
    if extra_selection_keys is not None:
        selection_keys = pl.concat([selection_keys, extra_selection_keys]).unique()
    if blocked_bags is not None:
        blocked_bags = blocked_bags.cast(bags.schema["bag_id"], strict=True)
        if blocked_bags.null_count() or not blocked_bags.is_in(bags["bag_id"].implode()).all():
            raise ValueError("the exclusion receipt contains unknown Stage 3 bag IDs")
        b_tr = b_tr.filter(~pl.col("bag_id").is_in(blocked_bags.implode()))
        b_val = b_val.filter(~pl.col("bag_id").is_in(blocked_bags.implode()))
    l_tr = lists.join(b_tr.select("bag_id"), on="bag_id", how="semi")
    l_val = lists.join(b_val.select("bag_id"), on="bag_id", how="semi")
    if require_inherited_val:
        if b_tr["truth_key"].is_in(selection_keys.implode()).any():
            raise ValueError("an inherited selection identity still owns a Stage 3 fit bag")
        # Formula-window rivals and certified edits can cross the inherited
        # query-group split even when query identities are disjoint.
        l_tr = l_tr.filter(~pl.col("key").is_in(selection_keys.implode()))
    en_ch = audit_ev_channels(l_tr, EV_CHANNELS[:n_ev_channels])

    tr_pack = build_stage3_pack(
        "s3-train", b_tr, l_tr, store, spectra, ct,
        cands=cands, max_units=max_units, enabled_ev_channels=en_ch, n_ev_channels=n_ev_channels, seed=seed,
    )
    val_pack = build_stage3_pack(
        "s3-val", b_val, l_val, store, spectra, ct,
        cands=cands, max_units=max_units, enabled_ev_channels=en_ch, n_ev_channels=n_ev_channels, seed=seed + 1,
    )
    return tr_pack, val_pack, store, spectra, raw_peaks


class Stage3BagDataset(Dataset):
    """Collates packed Stage 3 `QueryReadSet` batches + CPU `PrecomputedBagCPU` + `Stage3MetaBatch` in worker threads."""

    def __init__(
        self,
        store: PackedStore,
        spectra: PackedSpectra,
        pack: Stage3Pack,
        raw_peaks: np.ndarray,
        *,
        p_max: int = 160,
        s_max: int = 12,
        peak_dropout: float = 0.0,
        compute_ann: bool = True,
        adduct_carrier: np.ndarray | None = None,
        batch_order: np.ndarray | None = None,
        library_sidecar: LibrarySidecar | None = None,
        fp_sidecar=None,
        seed: int = 0,
        native_library_routes: bool = False,
        instance_edges: np.ndarray | None = None,
        precompute_cell_slots: bool = False,
    ):
        self.pack = pack
        self.shapes = pack.shapes
        self.layouts = [sh.layout()[0] for sh in pack.shapes]
        self.collators = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in pack.shapes]
        self.starts = np.r_[0, pack.rs.ends[:-1]]
        self.order = np.arange(len(pack.rs.ends), dtype=np.int64) if batch_order is None else batch_order
        self.p_max = p_max
        self.s_max = s_max
        self.peak_dropout = peak_dropout
        self.seed = seed
        self.compute_ann = compute_ann
        self.adduct_carrier = adduct_carrier
        self.n_ev = pack.cell_ev.shape[1]
        self.library_sidecar = library_sidecar
        self.fp_sidecar = fp_sidecar
        self.native_library_routes = native_library_routes
        self.instance_edges = instance_edges
        self.precompute_cell_slots = precompute_cell_slots

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, PrecomputedBagCPU, Stage3MetaBatch]:
        b_idx = int(self.order[idx])
        bk = int(self.pack.bucket[b_idx])
        sh = self.shapes[bk]
        collated = self.collators[bk](
            self.pack.rs, b_idx,
            include_physical_slots=self.library_sidecar is not None,
            include_mols=self.fp_sidecar is not None,
        )
        buf = collated["buf"]
        pre = precompute_peak_bag_cpu(
            buf,
            sh,
            p_max=self.p_max,
            s_max=self.s_max,
            peak_dropout=self.peak_dropout,
            compute_ann=self.compute_ann,
            adduct_carrier=self.adduct_carrier,
            layout=self.layouts[bk],
            rng=np.random.default_rng([self.seed, b_idx]) if self.peak_dropout else None,
            fp_sidecar=self.fp_sidecar,
            mol_rows=collated.get("mols"),
            precompute_cell_slots=self.precompute_cell_slots,
        )
        a, z = self.pack.rs.instances(b_idx)
        counts = self.instance_edges[a:z] if self.instance_edges is not None else None
        if counts is not None:
            pre = pre._replace(edge_limit=int(counts.sum(dtype=np.int64)))

        B_q = sh.units * sh.members
        C = sh.cands
        cids, gpos = self.pack.rs.cells_of(b_idx)

        fid = np.full(B_q * C, -1, dtype=np.int64)
        ev = np.zeros((B_q * C, self.n_ev), dtype=np.float32)
        ev_v = np.zeros((B_q * C, self.n_ev), dtype=bool)
        is_tr = np.zeros(B_q * C, dtype=bool)
        is_ed = np.zeros(B_q * C, dtype=bool)
        is_wf = np.zeros(B_q * C, dtype=bool)

        fid[gpos] = self.pack.cell_fid[cids]
        ev[gpos] = self.pack.cell_ev[cids]
        ev_v[gpos] = self.pack.cell_ev_valid[cids]
        is_tr[gpos] = self.pack.cell_is_true[cids]
        is_ed[gpos] = self.pack.cell_is_edit[cids]
        is_wf[gpos] = self.pack.cell_is_wf[cids]

        is_tr_2d = is_tr.reshape(B_q, C)
        u_a, u_e = int(self.starts[b_idx]), int(self.pack.rs.ends[b_idx])
        n_act = u_e - u_a
        active = np.zeros(B_q, dtype=bool)
        bag_has_truth = np.zeros(B_q, dtype=bool)
        truth_idx = np.full(B_q, -1, dtype=np.int64)
        active[:n_act] = True
        bag_has_truth[:n_act] = self.pack.unit_has_truth[u_a:u_e]
        for q_i in range(n_act):
            if bag_has_truth[q_i]:
                hits = np.flatnonzero(is_tr_2d[q_i])
                if len(hits):
                    truth_idx[q_i] = int(hits[0])
                else:
                    bag_has_truth[q_i] = False

        library_features = None
        if self.library_sidecar is not None:
            library_features = project_library(
                self.library_sidecar, self.pack.rs, b_idx, self.pack.query_to_bag, collated["slot_spec"], pre,
            )
        if self.native_library_routes and library_features is not None:
            pre = pre._replace(route_plan=stage_native_routes(
                views(buf, self.layouts[bk]), sh, pre, library_features, instance_edges=counts,
            ))
        meta = Stage3MetaBatch(
            cand_formula_id=torch.from_numpy(fid.reshape(B_q, C)),
            cand_ev=torch.from_numpy(ev.reshape(B_q, C, self.n_ev)),
            cand_ev_valid=torch.from_numpy(ev_v.reshape(B_q, C, self.n_ev)),
            truth_idx=torch.from_numpy(truth_idx),
            bag_has_truth=torch.from_numpy(bag_has_truth),
            active=torch.from_numpy(active),
            cand_is_edit=torch.from_numpy(is_ed.reshape(B_q, C)),
            cand_is_wrong_formula=torch.from_numpy(is_wf.reshape(B_q, C)),
            library_features=library_features,
        )
        if (idx & 63) == 63:
            release_random()
        return bk, buf, pre, meta
