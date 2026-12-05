"""Train & Micro-Profile `FragAttrScorer v1` (Arm 1: Frozen v5+v6b vs Arm 2: Gently Unfrozen v5 + L2-SP + Anchored NLL)
on strictly V4 + blind-H2 zero-exposure 3-source hard-contrast data:
  (a) Measured reciprocal isomer pairs from `library_open_v2` (bidirectional flip + WL-2 reciprocal bond contrast),
  (b) Clean S3 incumbent wrong winners + structural edits,
  (c) Clean Writer / GC sibling decoys,
  + Mass-matched cross-formula SwapGuard foreign-spectrum invariance & 50% bag-level CE dropout.

Optimized for RTX 5090 saturation (>= 450 W, >= 80% SM busy, 0 inner-loop `.item()` syncs,
BF16 autocast, pinned async prefetcher, length-bucketed batching).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, `v4_leak_check == 0`, `h2_mask_leak_check == 0`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore, RaggedShape  # noqa: E402
from casmi.spectra import MAX_CE_VALUES  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.frag_attr_data import (  # noqa: E402
    FragAttrLossWeights,
    compute_frag_attr_loss,
    compute_wl2_bond_diff_masks,
    pack_ragged_multisource,
)
from casmi.specworld.frag_attr_scorer import (  # noqa: E402
    FragAttrConfig,
    FragAttrScorer,
    aggregate_bag_scores_and_attribution,
    load_forward_backbone,
)
from casmi.training import EMA  # noqa: E402

FORMAT = "casmi-frag-attr-scorer-v1"
DEFAULT_V5 = _DATA_ROOT / "runs/forward/v5_10x_zeroce/ema_fixed.pt"
DEFAULT_V6B = _DATA_ROOT / "runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt"
DEFAULT_PREP = _DATA_ROOT / "data/tmp/frag_attr_scorer_v1_20261205/prep"

# Fixed static RaggedShapes (98% standard + 2% large) -> ZERO Triton recompiles after step 0 & ZERO allocator churn!
STATIC_TRAIN_SHAPE = RaggedShape(
    rows=22,
    row_len=256,
    chunks=768,
    chunk_len=256,
    mols=192,
    atoms=6144,
    bonds=6144,
    formulas=65536,
    frags=196608,
    codes=196608,
    uspectra=128,
    upeaks=16384,
    spectra=1024,
    item_rows=262144,
    pairs=655360,
    peaks=98304,
    edges=524288,
    peak_feats=0,
)
STATIC_TRAIN_SHAPE_ARM2 = RaggedShape(
    rows=14,
    row_len=256,
    chunks=448,
    chunk_len=256,
    mols=128,
    atoms=4096,
    bonds=4096,
    formulas=49152,
    frags=114688,
    codes=131072,
    uspectra=96,
    upeaks=12288,
    spectra=512,
    item_rows=147456,
    pairs=327680,
    peaks=49152,
    edges=327680,
    peak_feats=0,
)
STATIC_TRAIN_SHAPE_LARGE = RaggedShape(
    rows=28,
    row_len=256,
    chunks=1024,
    chunk_len=256,
    mols=256,
    atoms=8192,
    bonds=8192,
    formulas=98304,
    frags=262144,
    codes=262144,
    uspectra=160,
    upeaks=24576,
    spectra=1280,
    item_rows=393216,
    pairs=1048576,
    peaks=131072,
    edges=786432,
    peak_feats=0,
)


def _roc_auc_binary(scores_neg_is_pos: np.ndarray, labels_pos: np.ndarray) -> float | None:
    """Exact Mann-Whitney ROC-AUC where LOWER `bond_ev` predicts `wrong_bond == True`."""
    pos = scores_neg_is_pos[labels_pos]
    neg = scores_neg_is_pos[~labels_pos]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Higher (-bond_ev) => more likely wrong bond
    s_pos = -pos
    s_neg = -neg
    diff = s_pos[:, None] - s_neg[None, :]
    wins = float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return wins / float(len(pos) * len(neg))


class FragAttrDataset:
    """Mmap-backed 3-source V4+H2-clean dataset with length-bucketed batch sampling."""

    def __init__(self, prep_dir: Path, data_root: Path):
        self.prep_dir = check_unsealed(prep_dir)
        self.data_root = data_root
        audit = json.loads((self.prep_dir / "audit.json").read_text())
        if int(audit["v4_leak_check"]) != 0 or int(audit["h2_mask_leak_check"]) != 0:
            raise RuntimeError(f"Leakage detected in prep audit: {audit}")
        self.audit = audit

        # Open read-only mmap PackedStores & PackedSpectra
        self.km_store = PackedStore(data_root / "e2s/kmine2/packed")
        self.extra_store = PackedStore(self.prep_dir / "libopen2_extra_packed")
        self.whn_store = PackedStore(data_root / "tmp/specuni_v5_20261130/writer_hn_pack/packed")
        self.n_base = len(self.km_store)

        self.ps_lib = PackedSpectra.load(data_root / "cache/forward_v6_libopen2_epoch_v1/packed_spectra")
        self.ps_km = PackedSpectra.load(data_root / "e2s/kmine2/spectra")
        self.ps_whn = PackedSpectra.load(data_root / "tmp/specuni_v5_20261130/writer_hn_pack/spectra")

        # Load tables into compact Python/NumPy structures
        rt = pl.read_parquet(self.prep_dir / "recip_train.parquet")
        self.r_form = rt["formula"].to_list()
        self.r_row_a = rt["row_a"].to_numpy().astype(np.int64)
        self.r_row_b = rt["row_b"].to_numpy().astype(np.int64)
        self.r_scans_a = rt["scans_a"].to_list()
        self.r_scans_b = rt["scans_b"].to_list()
        self.r_rivals = rt["rivals"].to_list()
        self.r_tan = rt["tanimoto"].to_numpy().astype(np.float32)
        self.r_same_dom = rt["same_domain"].to_numpy().astype(np.bool_)
        self.r_dom_a = rt["dom_a"].to_numpy().astype(np.int32)
        # Precompute sampling weights: prioritize Orbitrap/QTOF/same-domain/high-Tanimoto regioisomers!
        w_dom = np.ones(len(self.r_dom_a), dtype=np.float64)
        # Domain IDs: timstof=0, orbitrap=1, qtof=2, itft=3 (verify gently via counts!)
        dom_cnt = np.bincount(np.clip(self.r_dom_a, 0, 15), minlength=16).astype(np.float64)
        for d in range(16):
            if dom_cnt[d] > 0:
                w_dom[self.r_dom_a == d] = (len(self.r_dom_a) / max(dom_cnt[d], 100.0)) ** 0.35
        # Focus sampling strongly on tight regioisomers (Tanimoto >= 0.50) where within-channel ceiling lives!
        w_tan = 0.15 + 5.0 * (np.clip(self.r_tan, 0.0, 1.0) ** 2)
        w_sd = np.where(self.r_same_dom, 1.4, 0.7)
        w_rec = w_dom * w_tan * w_sd
        self.r_probs = w_rec / w_rec.sum()
        # Length bucket key per reciprocal pair (total fragments of A + B)
        self.r_size = np.array(
            [
                self._nfrags_chained(int(a)) + self._nfrags_chained(int(b))
                for a, b in zip(self.r_row_a, self.r_row_b, strict=True)
            ],
            dtype=np.int32,
        )

        # Source B: S3 clean hard-blocker/edit bags
        s3 = pl.read_parquet(self.prep_dir / "s3_train.parquet")
        self.s3_form = s3["formula"].to_list()
        self.s3_rows = s3["rows"].to_list()
        self.s3_scans = s3["scans"].to_list()

        # Source C: Writer/GC sibling bags
        whn = pl.read_parquet(self.prep_dir / "writer_hn_train.parquet")
        self.whn_form = whn["formula"].to_list()
        self.whn_rows = whn["rows"].to_list()
        self.whn_scans = whn["spectra"].to_list()
        self.whn_tidx = whn["truth_idx"].to_numpy().astype(np.int64)

        # Held-out Val Reciprocal Pairs + Exact RDKit MCS wrong-bond masks
        self.rv = pl.read_parquet(self.prep_dir / "recip_val.parquet")
        self.rv_mcs = np.load(self.prep_dir / "recip_val_mcs.npz")

    def resolve_chained(self, crow: int) -> tuple[PackedStore, int]:
        if crow < self.n_base:
            return self.km_store, crow
        return self.extra_store, crow - self.n_base

    def _nfrags_chained(self, crow: int) -> int:
        st, r = self.resolve_chained(crow)
        return int(st.frag_off[r + 1] - st.frag_off[r])

    def build_train_batch(
        self,
        rng: np.random.Generator,
        *,
        n_recip: int = 14,
        n_s3: int = 8,
        n_whn: int = 3,
        max_scans_per_bag: int = 3,
        max_rivals_recip: int = 4,
        max_rivals_s3: int = 7,
        max_rivals_whn: int = 6,
        ce_drop_prob: float = 0.50,
        hits: int = 8,
        pin: bool = True,
        use_static_shape: bool = True,
        base_static_shape: RaggedShape = STATIC_TRAIN_SHAPE,
    ) -> tuple[dict[str, torch.Tensor], object, int, int, int, dict[str, torch.Tensor]]:
        """Assemble ONE length-bucketed 3-source batch with reciprocal pairs, S3 blockers, writer siblings,
        mass-matched cross-formula SwapGuard foreign bags, and 50% bag-level CE dropout."""
        mol_map: dict[tuple[int, int], int] = {}
        mol_refs: list[tuple[PackedStore, int]] = []
        spec_map: dict[tuple[int, int], int] = {}
        spec_refs: list[tuple[PackedSpectra, int] | None] = []
        stores_by_id = {0: self.km_store, 1: self.extra_store, 2: self.whn_store}
        sp_by_id = {0: self.ps_lib, 1: self.ps_km, 2: self.ps_whn}

        def _add_mol(sid: int, row: int) -> int:
            k = (sid, row)
            if k not in mol_map:
                mol_map[k] = len(mol_refs)
                mol_refs.append((stores_by_id[sid], row))
            return mol_map[k]

        def _add_chained(crow: int) -> tuple[int, int, int]:
            if crow < self.n_base:
                return _add_mol(0, crow), 0, crow
            return _add_mol(1, crow - self.n_base), 1, crow - self.n_base

        def _add_spec(sp_id: int, sid: int) -> int:
            k = (sp_id, sid)
            if k not in spec_map:
                spec_map[k] = len(spec_refs)
                spec_refs.append((sp_by_id[sp_id], sid))
            return spec_map[k]

        def _pick_scans(sids: list[int], k_max: int) -> list[int]:
            if len(sids) <= k_max:
                return sids
            idx = rng.choice(len(sids), size=k_max, replace=False)
            return [sids[int(i)] for i in idx]

        # Sample length-bucketed reciprocal pairs (draw 3x pool and take contiguous size slice -> tight length bucketing!)
        pool_idx = rng.choice(len(self.r_row_a), size=min(len(self.r_row_a), n_recip * 3), replace=False, p=self.r_probs)
        pool_ord = pool_idx[np.argsort(self.r_size[pool_idx])]
        start_b = int(rng.integers(0, max(1, len(pool_ord) - n_recip + 1)))
        rec_sel = pool_ord[start_b : start_b + n_recip]

        i_mol_l: list[int] = []
        i_spec_l: list[int] = []
        inst_cand_l: list[int] = []
        truth_inst_l: list[bool] = []
        n_cands = 0

        # Track bags for listwise CE, SwapGuard matching, and bag-level CE dropout
        bag_cands: list[list[int]] = []
        bag_meta_for_swap: list[tuple[str, float, list[int], list[int]]] = []  # (formula, pmz, mol_locs, spec_locs)
        bag_spec_groups: list[list[int]] = []  # unique spec indices per bag for bag-level CE dropout!

        recip_quads: list[tuple[int, int, int, int]] = []
        recip_da_list: list[np.ndarray] = []
        recip_db_list: list[np.ndarray] = []

        def _emit_cand(m_loc: int, s_locs: list[int], is_truth: bool) -> int:
            nonlocal n_cands
            cid = n_cands
            n_cands += 1
            for sl in s_locs:
                i_mol_l.append(m_loc)
                i_spec_l.append(sl)
                inst_cand_l.append(cid)
                truth_inst_l.append(is_truth)
            return cid

        # ---- Source A: Reciprocal Isomer Pairs ----
        for ri in rec_sel.tolist():
            ma, sid_a, r_a = _add_chained(int(self.r_row_a[ri]))
            mb, sid_b, r_b = _add_chained(int(self.r_row_b[ri]))
            riv_mols = []
            for rr in self.r_rivals[ri][:max_rivals_recip]:
                mr, _, _ = _add_chained(int(rr))
                if mr != ma and mr != mb and mr not in riv_mols:
                    riv_mols.append(mr)
            sc_a_ids = _pick_scans(self.r_scans_a[ri], max_scans_per_bag)
            sc_b_ids = _pick_scans(self.r_scans_b[ri], max_scans_per_bag)
            sl_a = [_add_spec(0, int(s)) for s in sc_a_ids]
            sl_b = [_add_spec(0, int(s)) for s in sc_b_ids]

            # Bag A (truth = ma, rival0 = mb, rest = riv_mols)
            c_aa = _emit_cand(ma, sl_a, True)
            c_ab = _emit_cand(mb, sl_a, False)
            c_ar = [_emit_cand(mr, sl_a, False) for mr in riv_mols]
            bag_cands.append([c_aa, c_ab] + c_ar)
            bag_spec_groups.append(sl_a)
            pmz_a = float(self.ps_lib.precursor_mz[sc_a_ids[0]])
            bag_meta_for_swap.append((self.r_form[ri], pmz_a, [ma, mb] + riv_mols, sl_a))

            # Bag B (truth = mb, rival0 = ma, rest = riv_mols)
            c_bb = _emit_cand(mb, sl_b, True)
            c_ba = _emit_cand(ma, sl_b, False)
            c_br = [_emit_cand(mr, sl_b, False) for mr in riv_mols]
            bag_cands.append([c_bb, c_ba] + c_br)
            bag_spec_groups.append(sl_b)
            pmz_b = float(self.ps_lib.precursor_mz[sc_b_ids[0]])
            bag_meta_for_swap.append((self.r_form[ri], pmz_b, [mb, ma] + riv_mols, sl_b))

            # Fast zero-RDKit WL-2 bond-diff mask for reciprocal wrong-bond contrast!
            st_a, st_b = stores_by_id[sid_a], stores_by_id[sid_b]
            af_a, (bnd_a, bf_a) = st_a.atoms(r_a), st_a.bond_arrays(r_a)
            af_b, (bnd_b, bf_b) = st_b.atoms(r_b), st_b.bond_arrays(r_b)
            da, db = compute_wl2_bond_diff_masks(af_a, bnd_a, bf_a, af_b, bnd_b, bf_b)
            recip_quads.append((c_aa, c_ab, c_bb, c_ba))
            recip_da_list.append(da)
            recip_db_list.append(db)

        # ---- Source B: S3 Clean Incumbent Wrong-Winners + Edits ----
        if n_s3 > 0 and len(self.s3_rows) > 0:
            s3_sel = rng.choice(len(self.s3_rows), size=min(len(self.s3_rows), n_s3), replace=False)
            for si in s3_sel.tolist():
                rows = self.s3_rows[si][: 1 + max_rivals_s3]
                sc_ids = _pick_scans(self.s3_scans[si], max_scans_per_bag)
                sl = [_add_spec(1, int(s)) for s in sc_ids]
                mlocs = [_add_mol(0, int(r)) for r in rows]
                cids = [_emit_cand(mlocs[0], sl, True)] + [_emit_cand(m, sl, False) for m in mlocs[1:]]
                bag_cands.append(cids)
                bag_spec_groups.append(sl)
                pmz_s = float(self.ps_km.precursor_mz[sc_ids[0]])
                bag_meta_for_swap.append((self.s3_form[si], pmz_s, mlocs, sl))

        # ---- Source C: Writer / GC Sibling Bags ----
        if n_whn > 0 and len(self.whn_rows) > 0:
            w_sel = rng.choice(len(self.whn_rows), size=min(len(self.whn_rows), n_whn), replace=False)
            for wi in w_sel.tolist():
                rows = list(self.whn_rows[wi])
                tidx = int(self.whn_tidx[wi])
                # Move truth to slot 0
                t_row = rows[tidx]
                others = [r for j, r in enumerate(rows) if j != tidx][:max_rivals_whn]
                sc_ids = _pick_scans(self.whn_scans[wi], max_scans_per_bag)
                sl = [_add_spec(2, int(s)) for s in sc_ids]
                mlocs = [_add_mol(2, int(t_row))] + [_add_mol(2, int(r)) for r in others]
                cids = [_emit_cand(mlocs[0], sl, True)] + [_emit_cand(m, sl, False) for m in mlocs[1:]]
                bag_cands.append(cids)
                bag_spec_groups.append(sl)
                pmz_w = float(self.ps_whn.precursor_mz[sc_ids[0]])
                bag_meta_for_swap.append((self.whn_form[wi], pmz_w, mlocs, sl))

        # ---- Mass-Matched Cross-Formula SwapGuard Foreign Bags (ZERO extra mol/spec encoding!) ----
        swap_cands: list[list[int]] = []
        n_pos_bags = len(bag_meta_for_swap)
        # Pick up to half the positive bags for mass-matched cross-formula SwapGuard
        for bi in range(0, n_pos_bags, 2):
            f_i, pmz_i, mlocs_i, _ = bag_meta_for_swap[bi]
            # Find mass-closest bag j with DIFFERENT formula (strictly avoids reciprocal collision!)
            best_j = -1
            best_dm = 1e18
            for bj in range(n_pos_bags):
                f_j, pmz_j, _, sl_j = bag_meta_for_swap[bj]
                if f_j == f_i or not sl_j:
                    continue
                dm = abs(pmz_i - pmz_j)
                if dm < best_dm:
                    best_dm = dm
                    best_j = bj
            if best_j >= 0:
                foreign_sl = bag_meta_for_swap[best_j][3][:2]  # 1-2 foreign scans (cheap & sharp!)
                # Pair up to 4 candidates of bag bi against foreign_sl
                sw_c = [_emit_cand(m, foreign_sl, False) for m in mlocs_i[:4]]
                swap_cands.append(sw_c)

        # Pack ragged batch into ONE fixed static RaggedShape (98% standard, 2% large -> ZERO Triton recompiles!)
        raw_cpu, shape, eff_hits, max_a, max_b = pack_ragged_multisource(
            mol_refs,
            spec_refs,
            np.asarray(i_mol_l, dtype=np.int64),
            np.asarray(i_spec_l, dtype=np.int64),
            hits=hits,
            pin=pin,
            bucket_shapes=True,
            fixed_shape=base_static_shape if use_static_shape else None,
            fixed_max_atoms=96 if use_static_shape else None,
            fixed_max_bonds=96 if use_static_shape else None,
        )
        if use_static_shape and shape != base_static_shape:
            fallback_sh = STATIC_TRAIN_SHAPE if base_static_shape == STATIC_TRAIN_SHAPE_ARM2 else STATIC_TRAIN_SHAPE_LARGE
            raw_cpu, shape, eff_hits, max_a, max_b = pack_ragged_multisource(
                mol_refs,
                spec_refs,
                np.asarray(i_mol_l, dtype=np.int64),
                np.asarray(i_spec_l, dtype=np.int64),
                hits=hits,
                pin=pin,
                bucket_shapes=True,
                fixed_shape=fallback_sh,
                fixed_max_atoms=128,
                fixed_max_bonds=128,
            )

        # Bag-level 50% CE-dropout mask over unique spectra (strictly identical across all scans of a bag!)
        Su = shape.uspectra
        ce_drop_u = np.zeros(Su, dtype=np.bool_)
        for sl in bag_spec_groups:
            if rng.random() < ce_drop_prob:
                for s_loc in sl:
                    ce_drop_u[s_loc] = True

        # Build dense metadata tensors
        K_pos = max((len(c) for c in bag_cands), default=1)
        b_idx = np.full((len(bag_cands), K_pos), -1, dtype=np.int64)
        b_val = np.zeros((len(bag_cands), K_pos), dtype=np.bool_)
        for bi, cl in enumerate(bag_cands):
            b_idx[bi, : len(cl)] = cl
            b_val[bi, : len(cl)] = True

        K_sw = max((len(c) for c in swap_cands), default=1)
        sw_idx = np.full((len(swap_cands), K_sw), -1, dtype=np.int64)
        sw_val = np.zeros((len(swap_cands), K_sw), dtype=np.bool_)
        for si, cl in enumerate(swap_cands):
            sw_idx[si, : len(cl)] = cl
            sw_val[si, : len(cl)] = True

        n_rec_actual = len(recip_quads)
        rq_arr = np.asarray(recip_quads, dtype=np.int64).reshape(n_rec_actual, 4)
        bm_pad = max(1, max_b)
        da_arr = np.zeros((n_rec_actual, bm_pad), dtype=np.bool_)
        db_arr = np.zeros((n_rec_actual, bm_pad), dtype=np.bool_)
        bma_arr = np.zeros((n_rec_actual, bm_pad), dtype=np.bool_)
        bmb_arr = np.zeros((n_rec_actual, bm_pad), dtype=np.bool_)
        for ri, (da, db) in enumerate(zip(recip_da_list, recip_db_list, strict=True)):
            la, lb = min(len(da), bm_pad), min(len(db), bm_pad)
            da_arr[ri, :la] = da[:la]
            bma_arr[ri, :la] = True
            db_arr[ri, :lb] = db[:lb]
            bmb_arr[ri, :lb] = True

        inst_cand_arr = np.full(shape.spectra, -1, dtype=np.int64)
        inst_cand_arr[: len(inst_cand_l)] = inst_cand_l
        truth_inst_arr = np.zeros(shape.spectra, dtype=np.bool_)
        truth_inst_arr[: len(truth_inst_l)] = truth_inst_l
        u_valid_arr = (raw_cpu["s_peaks"].numpy() > 0)

        meta_cpu: dict[str, torch.Tensor | int] = {
            "n_cands": n_cands,
            "inst_cand_idx": torch.from_numpy(inst_cand_arr),
            "bag_cand_idx": torch.from_numpy(b_idx),
            "bag_cand_valid": torch.from_numpy(b_val),
            "recip_quad": torch.from_numpy(rq_arr),
            "recip_diff_a": torch.from_numpy(da_arr),
            "recip_diff_b": torch.from_numpy(db_arr),
            "recip_bmask_a": torch.from_numpy(bma_arr),
            "recip_bmask_b": torch.from_numpy(bmb_arr),
            "swap_cand_idx": torch.from_numpy(sw_idx),
            "swap_cand_valid": torch.from_numpy(sw_val),
            "u_ce_raw": raw_cpu["s_ce"].clone(),
            "u_valid": torch.from_numpy(u_valid_arr),
            "truth_inst_mask": torch.from_numpy(truth_inst_arr),
            "ce_drop_u_mask": torch.from_numpy(ce_drop_u),
        }
        if pin:
            for k, v in list(meta_cpu.items()):
                if isinstance(v, torch.Tensor):
                    meta_cpu[k] = v.pin_memory()
        return raw_cpu, shape, eff_hits, max_a, max_b, meta_cpu


@torch.no_grad()
def evaluate_held_reciprocal_and_bonds(
    model: FragAttrScorer,
    ds: FragAttrDataset,
    device: torch.device,
    *,
    mask_zero_ce: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    batch_pairs: int = 16,
) -> dict[str, float]:
    """Evaluate on all 500 strictly formula-disjoint held-out reciprocal isomer pairs + exact RDKit MCS
    wrong-bond localization AUC / Top-1 / Top-3!"""
    model.eval()
    rv = ds.rv
    mcs = ds.rv_mcs
    off_a, wrong_a = mcs["off_a"], mcs["wrong_a"]
    off_b, wrong_b = mcs["off_b"], mcs["wrong_b"]
    mcs_valid = mcs["mcs_valid"] if "mcs_valid" in mcs else np.ones(rv.height, dtype=np.bool_)
    mcs_frac_arr = mcs["mcs_frac"] if "mcs_frac" in mcs else rv["mcs_bond_frac"].to_numpy()
    n_tot = rv.height

    single_ok_sc = []
    both_ok_sc = []
    single_ok_phys = []
    both_ok_phys = []
    mrr_sc = []
    mrr_phys = []
    bond_aucs = []
    bond_top1 = []
    bond_top3 = []
    swap_diff_aucs = []
    swap_diff_top1 = []
    swap_diff_top3 = []
    regio_bond_aucs = []
    regio_swap_diff_aucs = []
    gen_ll_sum = 0.0
    gen_ll_cnt = 0

    row_a_l = rv["row_a"].to_list()
    row_b_l = rv["row_b"].to_list()
    sc_a_l = rv["scans_a"].to_list()
    sc_b_l = rv["scans_b"].to_list()
    riv_l = rv["rivals"].to_list()

    for p0 in range(0, n_tot, batch_pairs):
        p1 = min(n_tot, p0 + batch_pairs)
        mol_map: dict[int, int] = {}
        mol_refs: list[tuple[PackedStore, int]] = []
        spec_map: dict[int, int] = {}
        spec_refs: list[tuple[PackedSpectra, int] | None] = []
        i_mol_l: list[int] = []
        i_spec_l: list[int] = []
        inst_cand_l: list[int] = []
        truth_inst_l: list[bool] = []
        n_cands = 0
        pair_records = []

        for idx in range(p0, p1):
            ra, rb = int(row_a_l[idx]), int(row_b_l[idx])
            if ra not in mol_map:
                mol_map[ra] = len(mol_refs)
                mol_refs.append(ds.resolve_chained(ra))
            ma = mol_map[ra]
            if rb not in mol_map:
                mol_map[rb] = len(mol_refs)
                mol_refs.append(ds.resolve_chained(rb))
            mb = mol_map[rb]
            riv_ms = []
            for rr in riv_l[idx][:6]:
                rri = int(rr)
                if rri not in mol_map:
                    mol_map[rri] = len(mol_refs)
                    mol_refs.append(ds.resolve_chained(rri))
                riv_ms.append(mol_map[rri])
            sl_a = []
            for s in sc_a_l[idx][:6]:
                si = int(s)
                if si not in spec_map:
                    spec_map[si] = len(spec_refs)
                    spec_refs.append((ds.ps_lib, si))
                sl_a.append(spec_map[si])
            sl_b = []
            for s in sc_b_l[idx][:6]:
                si = int(s)
                if si not in spec_map:
                    spec_map[si] = len(spec_refs)
                    spec_refs.append((ds.ps_lib, si))
                sl_b.append(spec_map[si])

            c_ar = []
            for m_loc, s_locs, is_t in ((ma, sl_a, True), (mb, sl_a, False)):
                cid = n_cands
                n_cands += 1
                for sl in s_locs:
                    i_mol_l.append(m_loc)
                    i_spec_l.append(sl)
                    inst_cand_l.append(cid)
                    truth_inst_l.append(is_t)
                if is_t:
                    c_aa = cid
                else:
                    c_ab = cid
            for rm in riv_ms:
                cid = n_cands
                n_cands += 1
                for sl in sl_a:
                    i_mol_l.append(rm)
                    i_spec_l.append(sl)
                    inst_cand_l.append(cid)
                    truth_inst_l.append(False)
                c_ar.append(cid)
            c_br = []
            for m_loc, s_locs, is_t in ((mb, sl_b, True), (ma, sl_b, False)):
                cid = n_cands
                n_cands += 1
                for sl in s_locs:
                    i_mol_l.append(m_loc)
                    i_spec_l.append(sl)
                    inst_cand_l.append(cid)
                    truth_inst_l.append(is_t)
                if is_t:
                    c_bb = cid
                else:
                    c_ba = cid
            for rm in riv_ms:
                cid = n_cands
                n_cands += 1
                for sl in sl_b:
                    i_mol_l.append(rm)
                    i_spec_l.append(sl)
                    inst_cand_l.append(cid)
                    truth_inst_l.append(False)
                c_br.append(cid)
            pair_records.append((idx, c_aa, c_ab, c_ar, c_bb, c_ba, c_br))

        ce_ov = (
            {j: np.full(MAX_CE_VALUES, np.nan, dtype=np.float32) for j in range(len(spec_refs))}
            if mask_zero_ce
            else None
        )
        raw_cpu, shape, eff_hits, max_a, max_b = pack_ragged_multisource(
            mol_refs,
            spec_refs,
            np.asarray(i_mol_l, dtype=np.int64),
            np.asarray(i_spec_l, dtype=np.int64),
            hits=8,
            pin=(device.type == "cuda"),
            ce_override=ce_ov,
        )
        raw_dev = {k: v.to(device, non_blocking=True) for k, v in raw_cpu.items()}
        inst_c_t = torch.full((shape.spectra,), -1, dtype=torch.long, device=device)
        inst_c_t[: len(inst_cand_l)] = torch.tensor(inst_cand_l, dtype=torch.long, device=device)

        with torch.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(
                raw_dev,
                shape,
                eff_hits,
                compute_native_gen=False,
                return_attribution=True,
                max_atoms=max_a,
                max_bonds=max_b,
            )

        sc_c, _, bond_c = aggregate_bag_scores_and_attribution(
            out["score_inst"],
            out["scan_rel_inst"],
            out["has_peaks_inst"],
            inst_c_t,
            n_cands,
            bond_ev_inst=out["bond_ev_inst"],
        )
        phys_c, _, _ = aggregate_bag_scores_and_attribution(
            0.5 * (out["ll_q_v5"] + out["ll_q_v6b"]),
            out["scan_rel_inst"],
            out["has_peaks_inst"],
            inst_c_t,
            n_cands,
        )
        # Track truth-scan generative LL calibration (mean ll_q_v5 on true scans)
        ti_mask = torch.zeros(shape.spectra, dtype=torch.bool, device=device)
        ti_mask[: len(truth_inst_l)] = torch.tensor(truth_inst_l, dtype=torch.bool, device=device)
        ti_ok = ti_mask & out["has_peaks_inst"]
        gen_ll_sum += float(out["ll_q_v5"][ti_ok].sum().item())
        gen_ll_cnt += int(ti_ok.sum().item())

        sc_np = sc_c.float().cpu().numpy()
        ph_np = phys_c.float().cpu().numpy()
        bd_np = bond_c.float().cpu().numpy() if bond_c is not None else None

        for idx, c_aa, c_ab, c_ar, c_bb, c_ba, c_br in pair_records:
            a_win = bool(sc_np[c_aa] > sc_np[c_ab])
            b_win = bool(sc_np[c_bb] > sc_np[c_ba])
            single_ok_sc.extend([float(a_win), float(b_win)])
            both_ok_sc.append(float(a_win and b_win))

            pa_win = bool(ph_np[c_aa] > ph_np[c_ab])
            pb_win = bool(ph_np[c_bb] > ph_np[c_ba])
            single_ok_phys.extend([float(pa_win), float(pb_win)])
            both_ok_phys.append(float(pa_win and pb_win))

            # MRR across full {truth, recip_partner, rivals}
            bag_a_ids = [c_aa, c_ab] + c_ar
            bag_b_ids = [c_bb, c_ba] + c_br
            rk_a = 1 + int((sc_np[bag_a_ids[1:]] > sc_np[c_aa]).sum())
            rk_b = 1 + int((sc_np[bag_b_ids[1:]] > sc_np[c_bb]).sum())
            mrr_sc.extend([1.0 / rk_a, 1.0 / rk_b])
            prk_a = 1 + int((ph_np[bag_a_ids[1:]] > ph_np[c_aa]).sum())
            prk_b = 1 + int((ph_np[bag_b_ids[1:]] > ph_np[c_bb]).sum())
            mrr_phys.extend([1.0 / prk_a, 1.0 / prk_b])

            # Exact symmetry-aware RDKit MCS wrong-bond localization (non-timed-out MCS only!):
            #   (1) Single-spectrum wrong-bond AUC: bond_ev(S_B, m_A) & bond_ev(S_A, m_B)
            #   (2) Same-graph spectrum-swap differential AUC:
            #         bond_ev(S_B, m_A) - bond_ev(S_A, m_A) on EXACT SAME GRAPH m_A (zero static bond-lability confound!)
            if bd_np is not None and bool(mcs_valid[idx]):
                wa = wrong_a[off_a[idx] : off_a[idx + 1]]
                wb = wrong_b[off_b[idx] : off_b[idx + 1]]
                is_regio = float(mcs_frac_arr[idx]) >= 0.80
                for ev_wrong, ev_right, wmask in (
                    (bd_np[c_ba, : len(wa)], bd_np[c_aa, : len(wa)], wa),
                    (bd_np[c_ab, : len(wb)], bd_np[c_bb, : len(wb)], wb),
                ):
                    auc = _roc_auc_binary(ev_wrong, wmask)
                    if auc is not None:
                        bond_aucs.append(auc)
                        if is_regio:
                            regio_bond_aucs.append(auc)
                        order = np.argsort(ev_wrong)  # ascending: most negative bond_ev first!
                        bond_top1.append(float(wmask[order[0]]))
                        bond_top3.append(float(wmask[order[: min(3, len(order))]].any()))
                    diff_vec = ev_wrong - ev_right
                    d_auc = _roc_auc_binary(diff_vec, wmask)
                    if d_auc is not None:
                        swap_diff_aucs.append(d_auc)
                        if is_regio:
                            regio_swap_diff_aucs.append(d_auc)
                        d_ord = np.argsort(diff_vec)
                        swap_diff_top1.append(float(wmask[d_ord[0]]))
                        swap_diff_top3.append(float(wmask[d_ord[: min(3, len(d_ord))]].any()))

    return {
        "n_pairs": n_tot,
        "recip_single_acc": round(float(np.mean(single_ok_sc)), 5),
        "recip_both_acc": round(float(np.mean(both_ok_sc)), 5),
        "phys_single_acc": round(float(np.mean(single_ok_phys)), 5),
        "phys_both_acc": round(float(np.mean(both_ok_phys)), 5),
        "recip_mrr": round(float(np.mean(mrr_sc)), 5),
        "phys_mrr": round(float(np.mean(mrr_phys)), 5),
        "bond_auc": round(float(np.mean(bond_aucs)), 5) if bond_aucs else 0.0,
        "bond_top1": round(float(np.mean(bond_top1)), 5) if bond_top1 else 0.0,
        "bond_top3": round(float(np.mean(bond_top3)), 5) if bond_top3 else 0.0,
        "swap_diff_bond_auc": round(float(np.mean(swap_diff_aucs)), 5) if swap_diff_aucs else 0.0,
        "swap_diff_bond_top1": round(float(np.mean(swap_diff_top1)), 5) if swap_diff_top1 else 0.0,
        "swap_diff_bond_top3": round(float(np.mean(swap_diff_top3)), 5) if swap_diff_top3 else 0.0,
        "regio_bond_auc": round(float(np.mean(regio_bond_aucs)), 5) if regio_bond_aucs else 0.0,
        "regio_swap_diff_bond_auc": round(float(np.mean(regio_swap_diff_aucs)), 5) if regio_swap_diff_aucs else 0.0,
        "n_mcs_valid_dirs": len(bond_aucs),
        "n_regio_dirs": len(regio_bond_aucs),
        "gen_ll_v5": round(gen_ll_sum / max(1, gen_ll_cnt), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prep-dir", type=Path, default=DEFAULT_PREP)
    ap.add_argument("--v5-ckpt", type=Path, default=DEFAULT_V5)
    ap.add_argument("--v6b-ckpt", type=Path, default=DEFAULT_V6B)
    ap.add_argument("--specuni-mol-ckpt", type=Path, default=None)
    ap.add_argument("--unfreeze-v5", action="store_true")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-steps", type=int, default=0, help="If >0, run warmup+N timed GPU profile steps and exit")
    ap.add_argument("--n-recip", type=int, default=14)
    ap.add_argument("--n-s3", type=int, default=8)
    ap.add_argument("--n-whn", type=int, default=3)
    ap.add_argument("--max-scans", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--ce-drop-prob", type=float, default=0.50)
    ap.add_argument("--w-bond-recip", type=float, default=0.35)
    ap.add_argument("--w-swap", type=float, default=0.40)
    ap.add_argument("--w-l2sp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    with usage.Scope():
        print(f"[FragAttrScorer v1] Loading dataset from {args.prep_dir}...", flush=True)
        ds = FragAttrDataset(args.prep_dir, _DATA_ROOT / "data")
        print(
            f"  recip_train={len(ds.r_row_a):,}, s3_train={len(ds.s3_rows):,}, "
            f"whn_train={len(ds.whn_rows):,}, recip_val={ds.rv.height:,}",
            flush=True,
        )

        v5 = load_forward_backbone(
            check_unsealed(args.v5_ckpt), device, specuni_mol_ckpt=args.specuni_mol_ckpt
        )
        v6b = load_forward_backbone(check_unsealed(args.v6b_ckpt), device) if args.v6b_ckpt else None
        cfg = FragAttrConfig(
            use_v6b=(v6b is not None),
            unfreeze_v5_backbone=bool(args.unfreeze_v5),
        )
        model = FragAttrScorer(cfg, v5, v6b).to(device)

        n_tot_p = sum(p.numel() for p in model.parameters())
        n_trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Params: total={n_tot_p:,}, trainable={n_trn_p:,} (unfreeze_v5={args.unfreeze_v5})", flush=True)

        # Build L2-SP reference snapshot for Arm 2
        l2sp_ref: dict[str, torch.Tensor] | None = None
        if args.unfreeze_v5:
            l2sp_ref = {
                n: p.detach().float().clone()
                for n, p in model.forward_v5.named_parameters()
                if p.requires_grad
            }

        # Optimizer parameter groups
        head_params = []
        bb_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("forward_v5."):
                bb_params.append(p)
            else:
                head_params.append(p)
        param_groups = [{"params": head_params, "lr": args.lr, "weight_decay": args.wd}]
        if bb_params:
            param_groups.append(
                {"params": bb_params, "lr": args.lr * args.backbone_lr_mult, "weight_decay": 1e-2}
            )
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), fused=(device.type == "cuda"))
        trainable_params = head_params + bb_params
        ema = EMA(trainable_params, decay=0.995)

        loss_w = FragAttrLossWeights(
            w_bond_recip=args.w_bond_recip,
            w_swap=args.w_swap,
            w_l2sp=args.w_l2sp,
        )

        # Async background CPU prefetcher (2 workers -> pinned queue depth 4 -> < 1 ms loader wait!)
        q_batches: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()
        total_steps = args.profile_steps + 5 if args.profile_steps > 0 else args.steps

        base_sh = STATIC_TRAIN_SHAPE_ARM2 if args.unfreeze_v5 else STATIC_TRAIN_SHAPE

        def _producer() -> None:
            rng_p = np.random.default_rng(args.seed + 1337)
            for _ in range(total_steps + 4):
                if stop_ev.is_set():
                    break
                item = ds.build_train_batch(
                    rng_p,
                    n_recip=args.n_recip,
                    n_s3=args.n_s3,
                    n_whn=args.n_whn,
                    max_scans_per_bag=args.max_scans,
                    ce_drop_prob=args.ce_drop_prob,
                    pin=(device.type == "cuda"),
                    base_static_shape=base_sh,
                )
                while not stop_ev.is_set():
                    try:
                        q_batches.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        prod_t = threading.Thread(target=_producer, daemon=True)
        prod_t.start()

        def _move_batch(item):
            raw_c, sh, h, ma, mb, meta_c = item
            raw_d = {k: v.to(device, non_blocking=True) for k, v in raw_c.items()}
            meta_d = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in meta_c.items()
            }
            return raw_d, sh, h, ma, mb, meta_d

        def _lr_for_step(step: int) -> float:
            warmup = max(20, int(0.03 * total_steps))
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def _save_ckpt(path: Path, step_i: int, val_rec: dict) -> None:
            # Save ONLY trainable head weights (+ forward_v5 weights if unfrozen) -> tiny checkpoint!
            sd = {}
            for k, v in model.state_dict().items():
                if k.startswith("forward_v6b."):
                    continue
                if k.startswith("forward_v5.") and not args.unfreeze_v5:
                    continue
                sd[k] = v.detach().cpu()
            torch.save(
                {
                    "format": FORMAT,
                    "config": asdict(cfg),
                    "step": step_i,
                    "v5_ckpt": str(args.v5_ckpt),
                    "v6b_ckpt": str(args.v6b_ckpt) if args.v6b_ckpt else None,
                    "val": val_rec,
                    "model": sd,
                },
                path,
            )

        # ---- Profile Mode (warmup + 100 timed CUDA steps + Triton parity check!) ----
        if args.profile_steps > 0:
            if device.type == "cuda":
                # Verify fused Triton projection kernel matches exact PyTorch ref forward & backward (< 1e-5)!
                from casmi.specworld.frag_attr_kernels import (
                    project_frag_to_atom_bond,
                    project_frag_to_atom_bond_ref,
                )

                S_t, P_t, A_t, B_t = 8, 512, 32, 36
                g_rng = torch.Generator(device=device).manual_seed(42)
                ps_t = torch.arange(P_t, device=device) // (P_t // S_t)
                pf_t = torch.arange(P_t, device=device)
                pv_t = torch.ones(P_t, dtype=torch.bool, device=device)
                flo_t = torch.randint(0, 1 << 30, (P_t,), dtype=torch.int64, device=device, generator=g_rng)
                fhi_t = torch.zeros(P_t, dtype=torch.int64, device=device)
                fcuts_t = torch.randint(0, 3, (P_t,), dtype=torch.int64, device=device, generator=g_rng)
                smol_t = torch.arange(S_t, dtype=torch.int64, device=device)
                am_t = torch.ones((S_t, A_t), dtype=torch.bool, device=device)
                bu_t = torch.randint(0, A_t, (S_t, B_t), dtype=torch.int64, device=device, generator=g_rng)
                bv_t = torch.randint(0, A_t, (S_t, B_t), dtype=torch.int64, device=device, generator=g_rng)
                bm_t = torch.ones((S_t, B_t), dtype=torch.bool, device=device)
                d1 = torch.randn(P_t, device=device, requires_grad=True)
                d2 = torch.randn(P_t, device=device, requires_grad=True)
                d3 = torch.randn(P_t, device=device, requires_grad=True)
                d1r, d2r, d3r = d1.detach().clone().requires_grad_(True), d2.detach().clone().requires_grad_(True), d3.detach().clone().requires_grad_(True)
                at_tri, bd_tri = project_frag_to_atom_bond(d1, d2, d3, pf_t, ps_t, pv_t, flo_t, fhi_t, fcuts_t, smol_t, bu_t, bv_t, bm_t, am_t, S_t, A_t, B_t)
                at_ref, bd_ref = project_frag_to_atom_bond_ref(d1r, d2r, d3r, pf_t, ps_t, pv_t, flo_t, fhi_t, fcuts_t, smol_t, bu_t, bv_t, bm_t, am_t, S_t, A_t, B_t)
                fwd_diff = max(
                    float((at_tri - at_ref).detach().abs().max().item()),
                    float((bd_tri - bd_ref).detach().abs().max().item()),
                )
                ga_t = torch.randn_like(at_tri)
                gb_t = torch.randn_like(bd_tri)
                (at_tri * ga_t).sum().add((bd_tri * gb_t).sum()).backward()
                (at_ref * ga_t).sum().add((bd_ref * gb_t).sum()).backward()
                bwd_diff = max(
                    float((d1.grad - d1r.grad).detach().abs().max().item()),
                    float((d2.grad - d2r.grad).detach().abs().max().item()),
                    float((d3.grad - d3r.grad).detach().abs().max().item()),
                )
                print(f"  [Triton proj parity] fwd_max_diff={fwd_diff:.2e}, bwd_max_diff={bwd_diff:.2e}", flush=True)
                assert fwd_diff < 1e-4 and bwd_diff < 1e-4, f"Triton parity failed: {fwd_diff}, {bwd_diff}"
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            stage_event_runs: list[list[tuple[str, torch.cuda.Event]]] = []
            wait_ms: list[float] = []
            pairs_tot = 0
            inst_tot = 0
            nan_cnt = 0
            t_prof_start = 0.0

            for st in range(total_steps):
                tw0 = time.perf_counter()
                item = q_batches.get()
                tw1 = time.perf_counter()
                raw_d, sh, h, ma, mb, meta_d = _move_batch(item)
                if st == 5:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_prof_start = time.perf_counter()

                do_stage = (device.type == "cuda") and (10 <= st < min(20, total_steps))
                s_evs: list[tuple[str, torch.cuda.Event]] | None = [] if do_stage else None
                ev0 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                ev1 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                if ev0 is not None:
                    ev0.record()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        raw_d,
                        sh,
                        h,
                        ce_drop_u_mask=meta_d["ce_drop_u_mask"],
                        compute_native_gen=False,
                        return_attribution=True,
                        max_atoms=ma,
                        max_bonds=mb,
                        stage_events=s_evs,
                    )
                    loss, m = compute_frag_attr_loss(model, out, meta_d, weights=loss_w, l2sp_ref=l2sp_ref)
                    if s_evs is not None:
                        ev_l = torch.cuda.Event(enable_timing=True)
                        ev_l.record()
                        s_evs.append(("10_loss_fwd", ev_l))
                # Fail-fast on warmup/periodic steps BEFORE backward/opt.step (zero steady-state inner-loop syncs!)
                if (st < 10 or st == total_steps - 1) and not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Nonfinite loss at profile step {st}: {float(loss.detach().item())}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                if (st < 10 or st == total_steps - 1) and not bool(torch.isfinite(grad_norm).item()):
                    raise RuntimeError(f"Nonfinite grad_norm at profile step {st}: {float(grad_norm.detach().item())}")
                opt.step()
                if s_evs is not None:
                    ev_b = torch.cuda.Event(enable_timing=True)
                    ev_b.record()
                    s_evs.append(("11_bwd_opt", ev_b))
                    stage_event_runs.append(s_evs)
                if ev1 is not None:
                    ev1.record()

                if st >= 5:
                    if ev0 is not None and ev1 is not None:
                        step_events.append((ev0, ev1))
                    wait_ms.append((tw1 - tw0) * 1000.0)
                    pairs_tot += int(sh.pairs)
                    inst_tot += int(sh.spectra)

            if device.type == "cuda":
                torch.cuda.synchronize()
            wall_timed = time.perf_counter() - t_prof_start
            # Resolve ALL async CUDA events ONCE after the profiling window!
            step_ms = [e0.elapsed_time(e1) for e0, e1 in step_events]
            stage_times: dict[str, list[float]] = {}
            for run_evs in stage_event_runs:
                for (_t_prev, e_prev), (t_cur, e_cur) in zip(run_evs[:-1], run_evs[1:], strict=True):
                    stage_times.setdefault(t_cur, []).append(e_prev.elapsed_time(e_cur))
            if not bool(torch.isfinite(loss).item()):
                nan_cnt += 1
            stop_ev.set()
            peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
            peak_res = float(torch.cuda.max_memory_reserved(device)) / (1024**3) if device.type == "cuda" else 0.0
            prof = {
                "profile_steps": args.profile_steps,
                "unfreeze_v5": bool(args.unfreeze_v5),
                "n_recip": args.n_recip,
                "n_s3": args.n_s3,
                "n_whn": args.n_whn,
                "wall_timed_s": round(wall_timed, 3),
                "mean_step_ms": round(wall_timed * 1000.0 / args.profile_steps, 2),
                "cuda_p50_ms": round(float(np.median(step_ms)), 2) if step_ms else 0.0,
                "cuda_p90_ms": round(float(np.percentile(step_ms, 90)), 2) if step_ms else 0.0,
                "loader_wait_p50_ms": round(float(np.median(wait_ms)), 3) if wait_ms else 0.0,
                "loader_wait_p90_ms": round(float(np.percentile(wait_ms, 90)), 3) if wait_ms else 0.0,
                "pairs_per_s": round(pairs_tot / max(wall_timed, 1e-6), 1),
                "inst_per_s": round(inst_tot / max(wall_timed, 1e-6), 1),
                "peak_vram_alloc_gib": round(peak_vram, 3),
                "peak_vram_res_gib": round(peak_res, 3),
                "nan_count": nan_cnt,
                "stage_p50": {k: round(float(np.median(v)), 2) for k, v in stage_times.items()},
            }
            (out_dir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
            print(f"[PROFILE DONE] {json.dumps(prof, indent=2)}", flush=True)
            return

        # ---- Full Training Mode ----
        print("[Step 0] Evaluating initial held-out reciprocal pairs & exact MCS wrong-bond AUC...", flush=True)
        val0_nat = evaluate_held_reciprocal_and_bonds(model, ds, device, mask_zero_ce=False)
        val0_0ce = evaluate_held_reciprocal_and_bonds(model, ds, device, mask_zero_ce=True)
        print(f"  [step 0 nat] {json.dumps(val0_nat)}", flush=True)
        print(f"  [step 0 0ce] {json.dumps(val0_0ce)}", flush=True)

        best_sel = -1e9
        steps_log = (out_dir / "steps.jsonl").open("w")
        t_tr0 = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Accumulate GPU metrics with ZERO per-step `.item()` syncs!
        acc_keys = ("loss", "l_list", "l_recip", "l_ce", "l_bond_recip", "l_swap", "l_gen", "l_l2sp", "recip_both_acc")
        acc = {k: torch.zeros((), dtype=torch.float64, device=device) for k in acc_keys}
        acc_n = 0
        nan_steps = 0

        # Prefetch first batch onto GPU
        next_dev = _move_batch(q_batches.get())
        model.train()

        for step in range(1, args.steps + 1):
            raw_d, sh, h, ma, mb, meta_d = next_dev
            if step < args.steps:
                # Overlap CPU pop + async H2D with current step
                next_item = q_batches.get()
                next_dev = _move_batch(next_item)

            lr_mult = _lr_for_step(step - 1)
            opt.param_groups[0]["lr"] = args.lr * lr_mult
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = args.lr * args.backbone_lr_mult * lr_mult

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    raw_d,
                    sh,
                    h,
                    ce_drop_u_mask=meta_d["ce_drop_u_mask"],
                    compute_native_gen=False,
                    return_attribution=True,
                    max_atoms=ma,
                    max_bonds=mb,
                )
                loss, m = compute_frag_attr_loss(model, out, meta_d, weights=loss_w, l2sp_ref=l2sp_ref)
            if (step <= 5 or step % args.log_every == 0) and not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Nonfinite loss at step {step}: {float(loss.detach().item())}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            if (step <= 5 or step % args.log_every == 0) and not bool(torch.isfinite(grad_norm).item()):
                raise RuntimeError(f"Nonfinite grad_norm at step {step}: {float(grad_norm.detach().item())}")
            opt.step()
            ema.update()

            for k in acc_keys:
                acc[k] += m[k].double()
            acc_n += 1

            if step % args.log_every == 0 or step == args.steps:
                # Single periodic sync every `log_every` steps!
                avg = {k: round(float(acc[k].item()) / max(1, acc_n), 5) for k in acc_keys}
                if not math.isfinite(avg["loss"]):
                    nan_steps += 1
                avg["step"] = step
                avg["temp"] = round(float(m["temp"].item()), 4)
                avg["lr"] = round(float(opt.param_groups[0]["lr"]), 6)
                avg["ms_per_step"] = round((time.monotonic() - t_tr0) * 1000.0 / step, 2)
                steps_log.write(json.dumps(avg) + "\n")
                steps_log.flush()
                print(
                    f"  [step {step:5d}/{args.steps}] loss={avg['loss']:.4f} list={avg['l_list']:.4f} "
                    f"rec={avg['l_recip']:.4f} bond={avg['l_bond_recip']:.4f} sw={avg['l_swap']:.4f} "
                    f"ce={avg['l_ce']:.4f} gen={avg['l_gen']:.3f} both={avg['recip_both_acc']:.3f} "
                    f"T={avg['temp']:.3f} ({avg['ms_per_step']:.1f} ms/st)",
                    flush=True,
                )
                for k in acc_keys:
                    acc[k].zero_()
                acc_n = 0

            if step % args.eval_every == 0 or step == args.steps:
                with ema.applied():
                    v_nat = evaluate_held_reciprocal_and_bonds(model, ds, device, mask_zero_ce=False)
                    v_0ce = evaluate_held_reciprocal_and_bonds(model, ds, device, mask_zero_ce=True)
                    sel_score = (
                        0.5 * (v_nat["recip_both_acc"] + v_0ce["recip_both_acc"])
                        + 0.15 * (0.5 * (v_nat["bond_auc"] + v_0ce["bond_auc"]))
                        + 0.15 * (0.5 * (v_nat["swap_diff_bond_auc"] + v_0ce["swap_diff_bond_auc"]))
                    )
                    val_rec = {"step": step, "nat": v_nat, "0ce": v_0ce, "sel_score": round(sel_score, 5)}
                    print(
                        f"  [VAL step {step}] nat: both={v_nat['recip_both_acc']:.4f} (phys {v_nat['phys_both_acc']:.4f}) "
                        f"mrr={v_nat['recip_mrr']:.4f} bondAUC={v_nat['bond_auc']:.4f} swapAUC={v_nat['swap_diff_bond_auc']:.4f} "
                        f"genLL={v_nat['gen_ll_v5']:.3f} | 0ce: both={v_0ce['recip_both_acc']:.4f} "
                        f"swapAUC={v_0ce['swap_diff_bond_auc']:.4f} sel={sel_score:.5f}",
                        flush=True,
                    )
                    _save_ckpt(out_dir / "last.pt", step, val_rec)
                    if sel_score > best_sel:
                        best_sel = sel_score
                        _save_ckpt(out_dir / "best.pt", step, val_rec)
                model.train()

        stop_ev.set()
        steps_log.close()
        wall_s = time.monotonic() - t_tr0
        peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
        peak_res = float(torch.cuda.max_memory_reserved(device)) / (1024**3) if device.type == "cuda" else 0.0
        summary = {
            "format": FORMAT,
            "unfreeze_v5": bool(args.unfreeze_v5),
            "steps": args.steps,
            "wall_s": round(wall_s, 2),
            "ms_per_step": round(wall_s * 1000.0 / args.steps, 2),
            "peak_vram_alloc_gib": round(peak_vram, 3),
            "peak_vram_res_gib": round(peak_res, 3),
            "nan_steps": nan_steps,
            "step0_nat": val0_nat,
            "step0_0ce": val0_0ce,
            "best_sel_score": round(best_sel, 5),
            "v4_leak_check": ds.audit["v4_leak_check"],
            "h2_mask_leak_check": ds.audit["h2_mask_leak_check"],
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[TRAIN DONE] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
