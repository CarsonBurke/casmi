"""IsoFormer-E2E v2 10xData + Zero-CE + SpecDenoise ABC Co-Trainer.

Upgrades `IsoFormer-E2E` (`Omni-v5-Cascade` unfrozen `full` + `IsoFormer` axial comparative
cross-encoder) from 1x data (~14.4k S3 bags) to:
  1. `10x_s3` (60% of steps): Streaming `V4ExpandedBagSource` (`235k+` strictly V4-clean owners,
     `1.58M` clean scans, Tanimoto-hard same-formula near-isomers, corpus-vs-corpus hard negatives,
     10-ppm cross-formula rivals, 15% ABSENT bags), with 100%-coverage CountFP (`FpCacheSidecar`),
     on-the-fly `SpecDenoise ABC`, `CE<=0.0` sanitization, `ce_drop_prob=0.45`, and source-level
     `s3_r_iso_perm_loss` + `s3_con_perm_gauge_loss` + `s3_gauge` + `generative_bilateral_loss`.
  2. `10x_donor` (20% of steps): Streaming 10xData Donor-Centred Same-Formula Units across `47,044`
     V4-clean `k>=2` formula groups (`213k+` structures), giving exact algebraic cancellation of any
     candidate prior `b(c)` via `isoformer_loss` + `offdiag_gauge` + `truth_gauge` + `contrastive_s2_loss`.
  3. `s3_rag` (20% of steps): Signed V4-clean `lists-s3-strict` bags with `LibrarySidecar v3` +
     `topology` + `route_events="live"` + on-the-fly `SpecDenoise ABC` (`orig_local_idx` bit-exact
     peak alignment) + certified edits + `lib_aux_weight=0.30` + `s3_r_iso_perm_loss`.

Saves drop-in compatible EMA checkpoint (`best.pt` + `ema_fixed.pt`) bound to
`runs/omni/omni-np/v5-cascade/ema_5176.pt` so `casmi.isoformer.serve.score_packed`, `E2E-TTA`,
and `casmi.v10_native.serve.score_v10_native_orthogonal_physics` run without caller changes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from casmi import receipt
from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.e2s.kpack import PackedSpectra, PackedStore, RaggedCollator, canonical, first_fit, first_unique
from casmi.forward.train import hidden_matrices
from casmi.isoformer.backbone import (
    backbone_trainable_parameters,
    configure_unfreeze,
    extract_backbone,
    load_frozen_omni,
)
from casmi.isoformer.checkpoints import load_checkpoint, row_context_metadata
from casmi.isoformer.data import (
    ROOT,
    PrecomputedBagCPU,
    adduct_carrier_array,
    build_peak_bag,
    denoise_subset_spectra,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.fp_sidecar import FpCacheSidecar
from casmi.isoformer.intensity import truth_instance_mask
from casmi.isoformer.library_data import LibrarySidecar, project_library
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.isoformer.loss import (
    contrastive_s2_loss,
    intensity_aux_loss,
    isoformer_loss,
    library_aux_loss,
    s3_con_perm_gauge_loss,
    s3_r_iso_perm_loss,
    stage3_bag_loss,
)
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.isoformer.stage3_data import Stage3MetaBatch, Stage3Pack, transfer_s3_meta
from casmi.isoformer.train import _backbone_payload, _FitParts, _l2_sp, _update
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape
from casmi.omni.model import mask_ce_by_query
from casmi.specuni.denoise import DenoiseConfig
from casmi.specuni.expanded_data import V4ExpandedBagSource, _build_group_csr
from casmi.training import EMA, lr_at, make_optimizers

DEFAULT_BASE_BACKBONE = "runs/omni/omni-np/v5-cascade/ema_5176.pt"
DEFAULT_BASE_BACKBONE_SHA = "12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337"
DEFAULT_INIT_E2E = "runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt"
DEFAULT_S3_DIR = "data/tmp/iso_unified_20261124/lists-s3-strict"
DEFAULT_S3_PLAN = "data/tmp/e2e_v10_cascade_20261127/plan/s3-plan.pt"
DEFAULT_LIBRARY_SIDECAR = "data/tmp/iso_rag_20261125/e2e-topology-lanes/fit"
DEFAULT_FP_CACHE_INDEX = "data/tmp/e2e_v2_10x_zeroce_20261203/fp_cache_index/row_to_cache.npy"
DEFAULT_PACKED_DIR = "data/tmp/iso_unified_20261124/switch-pack/packed"
DEFAULT_SPECTRA_DIR = "data/e2s/kmine2/spectra"


@dataclass
class Train10xConfig:
    run_dir: str = "runs/isoformer/e2e_v2_10x_zeroce"
    init_e2e_ckpt: str = DEFAULT_INIT_E2E
    backbone_ckpt: str = DEFAULT_BASE_BACKBONE
    backbone_sha256: str = DEFAULT_BASE_BACKBONE_SHA
    s3_dir: str = DEFAULT_S3_DIR
    s3_plan: str = DEFAULT_S3_PLAN
    library_sidecar: str = DEFAULT_LIBRARY_SIDECAR
    fp_cache_index: str = DEFAULT_FP_CACHE_INDEX
    packed_dir: str = DEFAULT_PACKED_DIR
    spectra_dir: str = DEFAULT_SPECTRA_DIR

    # Model & physics recipe
    denoise_mode: str = "ABC"
    ce_drop_prob: float = 0.45
    unfreeze_backbone_mode: str = "full"
    backbone_grad_checkpoint: bool = True
    p_max: int = 160
    s_max: int = 12
    hits: int = 32
    peak_dropout: float = 0.10
    library_dropout: float = 0.20
    omni_r_dropout: float = 0.50

    # Batch geometry for 10xData streams
    x10_bags_per_step: int = 6
    x10_cands: int = 32
    x10_s_max: int = 6
    x10_absent_frac: float = 0.15
    x10_cross_formula_prob: float = 0.50
    x10_tanimoto_hard_frac: float = 0.50
    x10_max_corpus_neg: int = 6

    donor_units_per_step: int = 2
    donor_members: int = 3
    donor_cands: int = 32
    donor_s_max: int = 4

    edge_mult: int = 10
    max_edges_cap: int = 524_288

    # Optimization
    total_steps: int = 5000
    optimizer: str = "normuon"
    lr: float = 2.0e-4
    muon_lr: float = 2.0e-3
    scalar_lr_mult: float = 6.0
    backbone_lr_scale: float = 0.15
    backbone_emission_lr_scale: float = 0.05
    backbone_l2_sp_weight: float = 0.002
    weight_decay: float = 0.02
    muon_wd: float = 0.02
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.06
    schedule: str = "cosine"
    max_grad_norm: float = 1.0
    backbone_max_grad_norm: float = 2.0
    ema_decay_val: float = 0.996

    # Loss weights (proven v10.2 SwapGuard-passing balance + strengthened perm guard)
    absent_bce_weight: float = 0.5
    qce_weight: float = 1.0
    hard_aux_weight: float = 0.5
    r_only_weight: float = 0.5
    s3_ll_att_weight: float = 0.5
    s3_ll_att_scale: float = 0.30
    gauge_weight: float = 0.12
    truth_gauge_weight: float = 0.18
    s3_gauge_weight: float = 0.10
    s3_con_perm_gauge_weight: float = 0.20
    s3_perm_weight: float = 0.25
    s3_perm_p_sd_floor: float = 0.05
    s3_perm_var_weight: float = 1.0
    s3_perm_truth_weight: float = 1.25
    s3_perm_cov_weight: float = 0.5
    s3_perm_z_clip: float = 0.0
    int_aux_weight: float = 0.25
    con_aux_weight: float = 0.25
    lib_aux_weight: float = 0.30
    gen_loss_weight: float = 0.08
    gen_lin_weight: float = 0.5
    gen_miss_weight: float = 0.5

    # Runtime
    seed: int = 0
    workers: int = 3
    compile: bool = True
    log_every: int = 50
    save_every: int = 1000
    stop_after_sec: float = 0.0


def _ladder(val: int, minimum: int) -> int:
    """Coarse 1.5x/2x size ladder so `torch.compile` and `flex_attention` see at most ~3 shapes per dim."""
    v = max(minimum, int(val))
    p = minimum
    while p < v:
        mid = p + (p >> 1)
        if mid >= v:
            return mid
        p <<= 1
    return p


def filter_v4_source_by_fp_coverage(source: V4ExpandedBagSource, row_to_cache: np.ndarray) -> tuple[V4ExpandedBagSource, dict]:
    """Filter `V4ExpandedBagSource` candidate pools to rows with valid CountFPs (0% FP-presence shortcut)."""
    n_rows = len(row_to_cache)
    fp_ok = row_to_cache >= 0

    def _mask_valid(rows: np.ndarray) -> np.ndarray:
        inb = (rows >= 0) & (rows < n_rows)
        safe = np.where(inb, rows, 0)
        return inb & fp_ok[safe]

    o_ok = _mask_valid(source.owner_row)
    n_owner_drop = int((~o_ok).sum())
    w_new = np.where(o_ok, source.owner_weights, 0.0) if n_owner_drop > 0 else source.owner_weights.copy()

    u_ok = _mask_valid(source.univ_grp_rows)
    if not u_ok.all():
        n_g = len(source.univ_grp_off) - 1
        idx_to_grp = np.empty(n_g, dtype=np.int32)
        for g, idx in source.univ_grp_map.items():
            idx_to_grp[idx] = int(g)
        u_grp_all = np.repeat(idx_to_grp, np.diff(source.univ_grp_off))
        u_grp_map, u_grp_off, u_grp_rows, u_grp_kh = _build_group_csr(
            u_grp_all[u_ok], source.univ_grp_rows[u_ok], source.univ_grp_kh[u_ok]
        )
    else:
        u_grp_map, u_grp_off, u_grp_rows, u_grp_kh = (
            source.univ_grp_map, source.univ_grp_off, source.univ_grp_rows, source.univ_grp_kh
        )

    m_ok = _mask_valid(source.mass_sorted_row)
    ms_mass = source.mass_sorted_mass[m_ok]
    ms_row = source.mass_sorted_row[m_ok]
    ms_grp = source.mass_sorted_grp[m_ok]
    ms_kh = source.mass_sorted_kh[m_ok]

    hard_rows = None
    hard_kh = None
    n_hard_keep = 0
    n_hard_tot = 0
    if source.hard_rows is not None:
        h_valid = source.hard_rows >= 0
        n_hard_tot = int(h_valid.sum())
        h_ok = h_valid & _mask_valid(source.hard_rows)
        n_hard_keep = int(h_ok.sum())
        hard_rows = np.where(h_ok, source.hard_rows, -1).astype(np.int32)
        hard_kh = np.where(h_ok, source.hard_kh, 0).astype(np.int64) if source.hard_kh is not None else None

    if n_owner_drop > 0:
        c_ok = _mask_valid(source.corp_grp_rows)
        n_cg = len(source.corp_grp_off) - 1
        c_idx_to_grp = np.empty(n_cg, dtype=np.int32)
        for g, idx in source.corp_grp_map.items():
            c_idx_to_grp[idx] = int(g)
        c_grp_all = np.repeat(c_idx_to_grp, np.diff(source.corp_grp_off))
        c_grp_map, c_grp_off, c_grp_rows, c_grp_kh = _build_group_csr(
            c_grp_all[c_ok], source.corp_grp_rows[c_ok], source.corp_grp_kh[c_ok]
        )
    else:
        c_grp_map, c_grp_off, c_grp_rows, c_grp_kh = (
            source.corp_grp_map, source.corp_grp_off, source.corp_grp_rows, source.corp_grp_kh
        )

    filtered = V4ExpandedBagSource(
        owner_row=source.owner_row,
        owner_group=source.owner_group,
        owner_mass=source.owner_mass,
        owner_kh=source.owner_kh,
        owner_mol_id=source.owner_mol_id,
        owner_scan_off=source.owner_scan_off,
        owner_scans=source.owner_scans,
        owner_scan_add=source.owner_scan_add,
        owner_weights=w_new,
        corp_grp_map=c_grp_map,
        corp_grp_off=c_grp_off,
        corp_grp_rows=c_grp_rows,
        corp_grp_kh=c_grp_kh,
        univ_grp_map=u_grp_map,
        univ_grp_off=u_grp_off,
        univ_grp_rows=u_grp_rows,
        univ_grp_kh=u_grp_kh,
        mass_sorted_mass=ms_mass,
        mass_sorted_row=ms_row,
        mass_sorted_grp=ms_grp,
        mass_sorted_kh=ms_kh,
        hard_rows=hard_rows,
        hard_kh=hard_kh,
        audit_receipt=source.audit_receipt,
    )
    stats = {
        "owners_total": int(len(source.owner_row)),
        "owners_dropped_no_fp": n_owner_drop,
        "univ_rivals_kept": int(len(u_grp_rows)),
        "univ_rivals_frac": round(len(u_grp_rows) / max(1, len(source.univ_grp_rows)), 4),
        "mass_pool_kept": int(len(ms_row)),
        "hard_rivals_kept": n_hard_keep,
        "hard_rivals_frac": round(n_hard_keep / max(1, n_hard_tot), 4),
    }
    return filtered, stats


class _DynamicBatch(NamedTuple):
    kind: str  # "10x_s3" | "10x_donor" | "s3_rag"
    shape: OmniShape
    buf: torch.Tensor
    pre: PrecomputedBagCPU
    meta: Stage3MetaBatch | None = None


def _build_dynamic_shape(
    store: PackedStore,
    mini_spectra: PackedSpectra,
    i_mol: np.ndarray,
    i_spec: np.ndarray,
    *,
    units: int,
    members: int,
    cands: int,
    n_queries: int,
    edge_mult: int = 10,
    max_edges_cap: int = 524_288,
) -> OmniShape:
    """Select from 2 fixed tight bucket shapes (Small/Large) per `(units, members, cands)` to eliminate torch.compile recompiles."""
    mols, im = first_unique(i_mol)
    specs, isp = np.unique(i_spec, return_inverse=True)
    d = lambda off: (off[mols + 1] - off[mols]).astype(np.int64)  # noqa: E731
    na, nb, nu, nf = d(store.atom_off), d(store.bond_off), d(store.formula_off), d(store.frag_off)
    npk = np.diff(mini_spectra.off).astype(np.int64)[specs]

    row_len, chunk_len = 256, 256
    n_inst = len(im)
    b_peaks = int(npk[isp].sum())
    b_tok = int((na + 1).sum())
    row_cap_est = max(8, len(mols) + 4)
    row_id, _ = first_fit(na + 1, row_len, row_cap_est)
    nr = int(row_id.max()) + 1
    row_tot = np.bincount(row_id, weights=nf, minlength=nr).astype(np.int64)
    n_chunks_exact = int((-(-row_tot // chunk_len)).sum())

    need = {
        "mols": len(mols),
        "tokens": b_tok,
        "bonds": int(nb.sum()),
        "codes": int((na * na).sum()),
        "frags": int(nf.sum()),
        "formulas": int(nu.sum()),
        "uspectra": max(len(specs), n_queries),
        "upeaks": int(npk.sum()),
        "spectra": n_inst + 1,
        "item_rows": int(nu[im].sum()) + 1,
        "pairs": int(nf[im].sum()) + 1,
        "peaks": b_peaks + 1,
        "edges": min(max_edges_cap, max(65_536, b_peaks * edge_mult)),
        "rows": nr,
        "chunks": n_chunks_exact,
    }

    # Fixed 2-tier static buckets eliminate dynamic-shape Inductor recompiles completely.
    tiers = (
        {
            "mols": 192, "tokens": 6144, "bonds": 12288, "codes": 262144, "frags": 65536, "formulas": 16384,
            "uspectra": 32, "upeaks": 2048, "spectra": 768, "item_rows": 131072, "pairs": 524288,
            "peaks": 65536, "edges": 393216, "rows": 32, "chunks": 256,
        },
        {
            "mols": 256, "tokens": 12288, "bonds": 24576, "codes": 524288, "frags": 131072, "formulas": 32768,
            "uspectra": 48, "upeaks": 4096, "spectra": 1280, "item_rows": 262144, "pairs": 1048576,
            "peaks": 131072, "edges": max_edges_cap, "rows": 56, "chunks": 512,
        },
    )
    chosen = None
    for t in tiers:
        if all(need[k] <= t[k] for k in need):
            chosen = t
            break
    if chosen is None:
        # Rare extreme outlier fallback: coarse power-of-2 ladder
        chosen = {
            "mols": _ladder(need["mols"], 128),
            "tokens": _ladder(need["tokens"], 4096),
            "bonds": _ladder(need["bonds"], 8192),
            "codes": _ladder(need["codes"], 131072),
            "frags": _ladder(need["frags"], 65536),
            "formulas": _ladder(need["formulas"], 16384),
            "uspectra": _ladder(need["uspectra"], 32),
            "upeaks": _ladder(need["upeaks"], 2048),
            "spectra": _ladder(need["spectra"], 512),
            "item_rows": _ladder(need["item_rows"], 131072),
            "pairs": _ladder(need["pairs"], 524288),
            "peaks": _ladder(need["peaks"], 65536),
            "edges": min(max_edges_cap * 2, _ladder(need["edges"], 262144)),
            "rows": _ladder(need["rows"], 32),
            "chunks": _ladder(need["chunks"], 256),
        }

    caps = {k: chosen[k] for k in (
        "mols", "tokens", "bonds", "codes", "frags", "formulas",
        "uspectra", "upeaks", "spectra", "item_rows", "pairs", "peaks", "edges",
    )}
    sh = OmniShape.from_caps(caps, row_len, chunk_len, units=units, cands=cands, members=members)
    rows = max(sh.rows, chosen["rows"])
    chunks = max(sh.chunks, chosen["chunks"])
    sh = OmniShape(
        **{
            **sh.__dict__,
            "rows": rows,
            "atoms": rows * row_len,
            "codes": rows * row_len * row_len,
            "chunks": chunks,
            "frags": chunks * chunk_len,
            "queries": max(1, int(units * members)),
            "raw_peaks": True,
            "drop": False,
            "weighted": False,
        }
    )
    return canonical(sh)


def _collate_dynamic_units(
    store: PackedStore,
    spectra: PackedSpectra,
    raw_peaks: np.ndarray,
    unit_specs: list[dict],
    *,
    units_cap: int,
    members_cap: int,
    cands_cap: int,
    denoise_cfg: DenoiseConfig,
    p_max: int,
    s_max: int,
    peak_dropout: float,
    adduct_carrier: np.ndarray | None,
    fp_sidecar,
    rng: np.random.Generator,
    edge_mult: int = 24,
    max_edges_cap: int = 1_048_576,
    kind: str = "10x_s3",
) -> _DynamicBatch:
    """Collate dynamic multi-scan units (`members=1` S3-style OR `members>=2` donor-centred) with on-the-fly SpecDenoise."""
    U = units_cap
    K = members_cap
    C = cands_cap
    nu = len(unit_specs)
    assert 1 <= nu <= U

    # 1. Gather unique physical scan IDs and denoise ONLY those scans (zero global RAM!)
    all_phys_scans: list[int] = []
    for u in unit_specs:
        for ms in u["member_scans"]:
            all_phys_scans.extend(ms)
    uniq_phys = np.unique(np.asarray(all_phys_scans, dtype=np.int64))
    mini_sp, _orig_local, mini_raw = denoise_subset_spectra(spectra, raw_peaks, uniq_phys, denoise_cfg)
    phys_to_mini = {int(s): i for i, s in enumerate(uniq_phys.tolist())}

    # 2. Build flat instance arrays `(i_mol, i_spec_mini, i_cell, inst_query)`
    i_mol_l: list[int] = []
    i_spec_l: list[int] = []
    i_cell_l: list[int] = []
    i_query_l: list[int] = []
    q_n = np.zeros(U, dtype=np.int32)
    q_k = np.zeros(U, dtype=np.int32)
    q_truth = np.zeros(U * K, dtype=np.int32)
    q_query = np.zeros(U * K, dtype=np.int32)
    q_prior = np.zeros(U * K * C, dtype=np.uint8)
    col_phys_row = np.full((U, C), -1, dtype=np.int64)

    # S3 metadata arrays (populated when K == 1)
    B_q = U * K
    cand_fid = np.full((B_q, C), -1, dtype=np.int64)
    truth_idx_s3 = np.full(B_q, -1, dtype=np.int64)
    bag_has_truth = np.zeros(B_q, dtype=bool)
    active = np.zeros(B_q, dtype=bool)

    q_counter = 0
    for u_i, u in enumerate(unit_specs):
        rows_u = u["rows"]
        fids_u = u.get("formula_ids")
        m_scans = u["member_scans"]
        m_truth = u["member_truth"]
        m_has_t = u.get("member_has_truth", [t >= 0 for t in m_truth])
        nc = len(rows_u)
        ku = len(m_scans)
        assert 1 <= nc <= C and 1 <= ku <= K
        q_n[u_i] = nc
        q_k[u_i] = ku
        col_phys_row[u_i, :nc] = rows_u

        # Identify truth columns of all members in this unit (for donor-centred q_prior)
        truth_cols = set(int(t) for t, ht in zip(m_truth, m_has_t, strict=True) if ht and 0 <= t < nc)

        for m_i in range(ku):
            slot = u_i * K + m_i
            qid_local = q_counter
            q_counter += 1
            q_query[slot] = qid_local
            active[slot] = True
            t_col = int(m_truth[m_i])
            has_t = bool(m_has_t[m_i]) and (0 <= t_col < nc)
            q_truth[slot] = t_col if has_t else 0
            truth_idx_s3[slot] = t_col if has_t else -1
            bag_has_truth[slot] = has_t
            if fids_u is not None:
                cand_fid[slot, :nc] = fids_u

            # Prior denominator: every live column except OTHER members' truths (exact OmniCollator rule)
            for c_i in range(nc):
                if K == 1 or (c_i not in truth_cols) or (has_t and c_i == t_col):
                    q_prior[slot * C + c_i] = 1

            # Deduplicated mini scans for this member
            scans_m = [phys_to_mini[int(s)] for s in dict.fromkeys(m_scans[m_i])]
            for c_i, r_mol in enumerate(rows_u):
                cell_id = slot * C + c_i
                for s_mini in scans_m:
                    i_mol_l.append(int(r_mol))
                    i_spec_l.append(s_mini)
                    i_cell_l.append(cell_id)
                    i_query_l.append(qid_local)

    i_mol_arr = np.asarray(i_mol_l, dtype=np.int64)
    i_spec_arr = np.asarray(i_spec_l, dtype=np.int64)
    i_cell_arr = np.asarray(i_cell_l, dtype=np.int64)
    i_query_arr = np.asarray(i_query_l, dtype=np.int64)

    shape = _build_dynamic_shape(
        store, mini_sp, i_mol_arr, i_spec_arr,
        units=U, members=K, cands=C, n_queries=q_counter,
        edge_mult=edge_mult, max_edges_cap=max_edges_cap,
    )
    coll = RaggedCollator(store, mini_sp, shape)
    res = coll(i_mol_arr, i_spec_arr, np.zeros(coll.nbytes, dtype=np.uint8), include_mols=True)
    buf = res["buf"]
    mols = res["mols"]
    v = coll.views(buf.numpy())

    n_inst = len(i_mol_arr)
    v["i_cell"][:] = U * K * C
    v["i_cell"][:n_inst] = i_cell_arr
    v["i_nll"][:] = 0
    for f in ("q_truth", "q_n", "q_mol", "q_prior", "q_k", "q_query"):
        if f in v:
            v[f][:] = 0
    v["q_n"][:] = q_n
    if "q_k" in v:
        v["q_k"][:] = q_k
    v["q_truth"][:] = q_truth
    v["q_prior"][:] = q_prior
    v["q_query"][:] = q_query

    # Map physical candidate rows -> batch molecule index (0..nm-1)
    mol_to_local = {int(r): idx for idx, r in enumerate(mols.tolist())}
    for u_i in range(nu):
        nc = int(q_n[u_i])
        for c_i in range(nc):
            v["q_mol"][u_i * C + c_i] = mol_to_local[int(col_phys_row[u_i, c_i])]

    v["n_omni"][:] = (q_counter, nu, 0, 0)
    slot_spec_mini = odata.write_slots(v, mini_sp, i_spec_arr, i_query_arr, q_counter, shape)
    v["s_raw_peaks"][:] = 0
    v["s_raw_peaks"][: len(slot_spec_mini)] = mini_raw[slot_spec_mini]

    layout = shape.layout()[0]
    pre = precompute_peak_bag_cpu(
        buf,
        shape,
        p_max=p_max,
        s_max=s_max,
        peak_dropout=peak_dropout,
        compute_ann=True,
        adduct_carrier=adduct_carrier,
        layout=layout,
        rng=rng if peak_dropout > 0.0 else None,
        fp_sidecar=fp_sidecar,
        mol_rows=mols,
        precompute_cell_slots=True,
    )

    meta = None
    if K == 1:
        meta = Stage3MetaBatch(
            cand_formula_id=torch.from_numpy(cand_fid),
            cand_ev=torch.zeros((B_q, C, 4), dtype=torch.float32),
            cand_ev_valid=torch.zeros((B_q, C, 4), dtype=torch.bool),
            truth_idx=torch.from_numpy(truth_idx_s3),
            bag_has_truth=torch.from_numpy(bag_has_truth),
            active=torch.from_numpy(active),
            cand_is_edit=torch.zeros((B_q, C), dtype=torch.bool),
            cand_is_wrong_formula=torch.zeros((B_q, C), dtype=torch.bool),
            library_features=None,
        )
    return _DynamicBatch(kind=kind, shape=shape, buf=buf, pre=pre, meta=meta)


class Mixed10xIterableDataset(IterableDataset):
    """Infinite streaming dataset interleaving `10x_s3` (60%), `10x_donor` (20%), and `s3_rag` (20%)."""

    # Deterministic 10-step cycle: 6x 10x_s3, 2x 10x_donor, 2x s3_rag
    CYCLE: tuple[str, ...] = (
        "10x_s3", "10x_s3", "10x_s3", "10x_donor", "10x_s3",
        "s3_rag", "10x_s3", "10x_s3", "10x_donor", "s3_rag",
    )

    def __init__(
        self,
        store: PackedStore,
        spectra: PackedSpectra,
        raw_peaks: np.ndarray,
        v4_source: V4ExpandedBagSource,
        s3_pack: Stage3Pack,
        s3_sidecar: LibrarySidecar,
        s3_instance_edges: np.ndarray | None,
        fp_sidecar: FpCacheSidecar,
        adduct_carrier: np.ndarray | None,
        cfg: Train10xConfig,
    ):
        super().__init__()
        self.store = store
        self.spectra = spectra
        self.raw_peaks = raw_peaks
        self.v4 = v4_source
        self.s3_pack = s3_pack
        self.s3_sidecar = s3_sidecar
        self.s3_instance_edges = s3_instance_edges
        self.s3_starts = np.r_[0, s3_pack.rs.ends[:-1]]
        self.fp_sidecar = fp_sidecar
        self.adduct_carrier = adduct_carrier
        self.cfg = cfg
        self.denoise_cfg = DenoiseConfig.from_mode(cfg.denoise_mode)

        # Active owner sampling probabilities (domain-rebalanced)
        ow = np.maximum(0.0, np.asarray(v4_source.owner_weights, dtype=np.float64))
        self.owner_probs = ow / max(1e-12, float(ow.sum()))

        # Build k>=2 formula-group index for 10xData Donor-Centred Units (47k+ groups, 213k+ owners!)
        grp_to_owners: dict[int, list[int]] = {}
        for oid in range(len(v4_source.owner_row)):
            if ow[oid] <= 0.0:
                continue
            g = int(v4_source.owner_group[oid])
            grp_to_owners.setdefault(g, []).append(oid)
        d_grps: list[int] = []
        d_off: list[int] = [0]
        d_oids: list[int] = []
        d_w: list[float] = []
        for g, olist in grp_to_owners.items():
            # Require >=2 distinct key_hashes so donor members have distinct truths
            seen_k: set[int] = set()
            uniq_o: list[int] = []
            for oid in olist:
                kh = int(v4_source.owner_kh[oid])
                if kh not in seen_k:
                    seen_k.add(kh)
                    uniq_o.append(oid)
            if len(uniq_o) >= 2:
                d_grps.append(g)
                d_oids.extend(uniq_o)
                d_off.append(len(d_oids))
                d_w.append(float(np.mean(ow[uniq_o])) * min(4.0, float(len(uniq_o))))
        self.donor_groups = np.asarray(d_grps, dtype=np.int32)
        self.donor_off = np.asarray(d_off, dtype=np.int64)
        self.donor_oids = np.asarray(d_oids, dtype=np.int32)
        dw = np.asarray(d_w, dtype=np.float64)
        self.donor_probs = dw / max(1e-12, float(dw.sum()))

    def _sample_10x_s3(self, rng: np.random.Generator) -> _DynamicBatch:
        cfg = self.cfg
        n_o = len(self.v4)
        oids = rng.choice(n_o, size=cfg.x10_bags_per_step, replace=False, p=self.owner_probs)
        units: list[dict] = []
        for oid in oids.tolist():
            bag = self.v4.sample_bag(
                oid, rng,
                c_max=cfg.x10_cands,
                s_max=cfg.x10_s_max,
                absent_frac=cfg.x10_absent_frac,
                max_corpus_neg=cfg.x10_max_corpus_neg,
                cross_formula_prob=cfg.x10_cross_formula_prob,
                tanimoto_hard_frac=cfg.x10_tanimoto_hard_frac,
            )
            units.append({
                "rows": bag["rows"],
                "formula_ids": bag["formula_ids"],
                "member_scans": [bag["spectra"]],
                "member_truth": [bag["truth_idx"]],
                "member_has_truth": [bag["bag_has_truth"]],
            })
        return _collate_dynamic_units(
            self.store, self.spectra, self.raw_peaks, units,
            units_cap=cfg.x10_bags_per_step, members_cap=1, cands_cap=cfg.x10_cands,
            denoise_cfg=self.denoise_cfg, p_max=cfg.p_max, s_max=cfg.s_max,
            peak_dropout=cfg.peak_dropout, adduct_carrier=self.adduct_carrier,
            fp_sidecar=self.fp_sidecar, rng=rng,
            edge_mult=cfg.edge_mult, max_edges_cap=cfg.max_edges_cap, kind="10x_s3",
        )

    def _sample_owner_scans(self, oid: int, rng: np.random.Generator, s_max: int) -> list[int]:
        s0, s1 = int(self.v4.owner_scan_off[oid]), int(self.v4.owner_scan_off[oid + 1])
        scans_all = self.v4.owner_scans[s0:s1]
        adds_all = self.v4.owner_scan_add[s0:s1]
        n_s = len(scans_all)
        if n_s <= s_max:
            return scans_all.tolist()
        if rng.random() < 0.50:
            pick_add = adds_all[int(rng.integers(0, n_s))]
            sub = scans_all[adds_all == pick_add]
            if len(sub) > s_max:
                return sub[rng.choice(len(sub), size=s_max, replace=False)].tolist()
            if len(sub) > 0:
                return sub.tolist()
        return scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()

    def _sample_10x_donor(self, rng: np.random.Generator) -> _DynamicBatch:
        cfg = self.cfg
        n_dg = len(self.donor_groups)
        g_picks = rng.choice(n_dg, size=cfg.donor_units_per_step, replace=False, p=self.donor_probs)
        units: list[dict] = []
        for g_idx in g_picks.tolist():
            grp = int(self.donor_groups[g_idx])
            o_slice = self.donor_oids[int(self.donor_off[g_idx]) : int(self.donor_off[g_idx + 1])]
            ku = min(cfg.donor_members, len(o_slice))
            chosen_oids = o_slice[rng.choice(len(o_slice), size=ku, replace=False)].tolist()

            seen_rows: set[int] = set()
            seen_kh: set[int] = set()
            cand_rows: list[int] = []
            member_scans: list[list[int]] = []
            for oid in chosen_oids:
                r = int(self.v4.owner_row[oid])
                kh = int(self.v4.owner_kh[oid])
                seen_rows.add(r)
                seen_kh.add(kh)
                cand_rows.append(r)
                member_scans.append(self._sample_owner_scans(oid, rng, cfg.donor_s_max))

            # Fill remaining slots up to donor_cands with Tanimoto-hard + corpus + DB same-formula rivals
            n_rem = cfg.donor_cands - len(cand_rows)
            if n_rem > 0 and self.v4.hard_rows is not None:
                n_hard_want = max(1, n_rem // 2)
                for oid in chosen_oids:
                    hr = self.v4.hard_rows[oid]
                    vpos = np.flatnonzero(hr >= 0)
                    if len(vpos) == 0:
                        continue
                    rng.shuffle(vpos)
                    hkh = self.v4.hard_kh[oid] if self.v4.hard_kh is not None else None
                    for pos in vpos.tolist():
                        r = int(hr[pos])
                        kh = int(hkh[pos]) if hkh is not None else 0
                        if r in seen_rows or (hkh is not None and kh in seen_kh):
                            continue
                        seen_rows.add(r)
                        if hkh is not None:
                            seen_kh.add(kh)
                        cand_rows.append(r)
                        if len(cand_rows) >= ku + n_hard_want:
                            break
                    if len(cand_rows) >= ku + n_hard_want:
                        break

            dummy_grps: list[int] = []
            rem2 = cfg.donor_cands - len(cand_rows)
            if rem2 > 0:
                self.v4._sample_from_group(
                    self.v4.corp_grp_map, self.v4.corp_grp_off, self.v4.corp_grp_rows, self.v4.corp_grp_kh,
                    grp, min(cfg.x10_max_corpus_neg, rem2), seen_kh, seen_rows, rng, cand_rows, dummy_grps,
                )
            rem3 = cfg.donor_cands - len(cand_rows)
            if rem3 > 0:
                self.v4._sample_from_group(
                    self.v4.univ_grp_map, self.v4.univ_grp_off, self.v4.univ_grp_rows, self.v4.univ_grp_kh,
                    grp, rem3, seen_kh, seen_rows, rng, cand_rows, dummy_grps,
                )

            # Uniformly permute candidate columns so truth columns have zero position bias
            nc = len(cand_rows)
            perm = rng.permutation(nc)
            rows_p = [cand_rows[i] for i in perm]
            inv_perm = np.empty(nc, dtype=np.int64)
            inv_perm[perm] = np.arange(nc, dtype=np.int64)
            m_truth = [int(inv_perm[m_i]) for m_i in range(ku)]

            units.append({
                "rows": rows_p,
                "formula_ids": [0] * nc,
                "member_scans": member_scans,
                "member_truth": m_truth,
                "member_has_truth": [True] * ku,
            })

        return _collate_dynamic_units(
            self.store, self.spectra, self.raw_peaks, units,
            units_cap=cfg.donor_units_per_step, members_cap=cfg.donor_members, cands_cap=cfg.donor_cands,
            denoise_cfg=self.denoise_cfg, p_max=cfg.p_max, s_max=cfg.s_max,
            peak_dropout=cfg.peak_dropout, adduct_carrier=self.adduct_carrier,
            fp_sidecar=self.fp_sidecar, rng=rng,
            edge_mult=cfg.edge_mult, max_edges_cap=cfg.max_edges_cap, kind="10x_donor",
        )

    def _collate_s3_rag(self, b_idx: int, rng: np.random.Generator) -> _DynamicBatch:
        """Collate one signed `lists-s3-strict` batch with on-the-fly SpecDenoise ABC + bit-exact LibrarySidecar alignment."""
        pack = self.s3_pack
        rs = pack.rs
        bk = int(pack.bucket[b_idx])
        sh = pack.shapes[bk]
        U, C = sh.units, sh.cands
        a, e = rs.batch(b_idx)
        ia, ie = rs.instances(b_idx)
        nu = e - a
        n = np.diff(rs.u_off[a : e + 1])

        i_mol = rs.i_mol[ia:ie]
        i_spec_phys = rs.i_spec[ia:ie]
        uniq_phys, i_spec_mini = np.unique(i_spec_phys, return_inverse=True)
        mini_sp, orig_local_idx, mini_raw = denoise_subset_spectra(
            self.spectra, self.raw_peaks, uniq_phys, self.denoise_cfg
        )

        # Collate against mini_sp using the exact signed Stage 3 OmniShape (denoised peaks <= raw peaks -> 0 overflow!)
        rc = RaggedCollator(self.store, mini_sp, sh)
        res = rc(i_mol, i_spec_mini, np.zeros(rc.nbytes, dtype=np.uint8), include_mols=True)
        buf = res["buf"]
        v = rc.views(buf.numpy())
        k = np.diff(rs.item_off[a : e + 1])
        unit = np.repeat(np.arange(nu), k)
        ca, ce = int(rs.u_off[a]), int(rs.u_off[e])
        kc = rs.cell_k[ca:ce]
        col = np.repeat(rs.col[ca:ce], kc)
        v["i_cell"][:] = U * C
        v["i_cell"][: ie - ia] = unit * C + col
        v["i_nll"][:] = 0
        for f in ("q_truth", "q_n", "q_mol", "q_prior", "q_query"):
            if f in v:
                v[f][:] = 0
        v["q_n"][:nu] = n
        first = np.r_[0, np.cumsum(kc)[:-1]]
        cu = np.repeat(np.arange(nu), n)
        v["q_mol"][cu * C + rs.col[ca:ce]] = v["i_mol"][first]
        v["q_prior"][cu * C + rs.col[ca:ce]] = 1
        queries, unit_q = first_unique(rs.u_query[a:e])
        v["n_omni"][:] = (len(queries), nu, 0, 0)
        v["q_query"][:nu] = unit_q
        slot_spec_mini = odata.write_slots(v, mini_sp, i_spec_mini, unit_q[unit], len(queries), sh)
        slot_spec_phys = uniq_phys[slot_spec_mini]
        v["s_raw_peaks"][:] = 0
        v["s_raw_peaks"][: len(slot_spec_mini)] = mini_raw[slot_spec_mini]

        layout = sh.layout()[0]
        pre = precompute_peak_bag_cpu(
            buf, sh,
            p_max=self.cfg.p_max, s_max=self.cfg.s_max,
            peak_dropout=self.cfg.peak_dropout,
            compute_ann=True,
            adduct_carrier=self.adduct_carrier,
            layout=layout,
            rng=rng if self.cfg.peak_dropout > 0.0 else None,
            fp_sidecar=self.fp_sidecar,
            mol_rows=res["mols"],
            precompute_cell_slots=True,
        )
        counts = self.s3_instance_edges[ia:ie] if self.s3_instance_edges is not None else None

        B_q = sh.units * sh.members
        cids, gpos = rs.cells_of(b_idx)
        n_ev = pack.cell_ev.shape[1]
        fid = np.full(B_q * C, -1, dtype=np.int64)
        ev = np.zeros((B_q * C, n_ev), dtype=np.float32)
        ev_v = np.zeros((B_q * C, n_ev), dtype=bool)
        is_tr = np.zeros(B_q * C, dtype=bool)
        is_ed = np.zeros(B_q * C, dtype=bool)
        is_wf = np.zeros(B_q * C, dtype=bool)
        fid[gpos] = pack.cell_fid[cids]
        ev[gpos] = pack.cell_ev[cids]
        ev_v[gpos] = pack.cell_ev_valid[cids]
        is_tr[gpos] = pack.cell_is_true[cids]
        is_ed[gpos] = pack.cell_is_edit[cids]
        is_wf[gpos] = pack.cell_is_wf[cids]

        is_tr_2d = is_tr.reshape(B_q, C)
        u_a, u_e = int(self.s3_starts[b_idx]), int(rs.ends[b_idx])
        n_act = u_e - u_a
        active = np.zeros(B_q, dtype=bool)
        bag_has_truth = np.zeros(B_q, dtype=bool)
        truth_idx = np.full(B_q, -1, dtype=np.int64)
        active[:n_act] = True
        bag_has_truth[:n_act] = pack.unit_has_truth[u_a:u_e]
        for q_i in range(n_act):
            if bag_has_truth[q_i]:
                hits = np.flatnonzero(is_tr_2d[q_i])
                if len(hits):
                    truth_idx[q_i] = int(hits[0])
                else:
                    bag_has_truth[q_i] = False

        lib_feats = project_library(
            self.s3_sidecar, rs, b_idx, pack.query_to_bag, slot_spec_phys, pre,
            orig_local_idx=orig_local_idx if self.denoise_cfg.enabled else None,
            spectra_off=mini_sp.off if self.denoise_cfg.enabled else None,
            slot_mini_idx=slot_spec_mini if self.denoise_cfg.enabled else None,
        )
        if lib_feats is not None:
            pre = pre._replace(route_plan=stage_native_routes(
                views(buf, layout), sh, pre, lib_feats, instance_edges=counts,
            ))

        meta = Stage3MetaBatch(
            cand_formula_id=torch.from_numpy(fid.reshape(B_q, C)),
            cand_ev=torch.from_numpy(ev.reshape(B_q, C, n_ev)),
            cand_ev_valid=torch.from_numpy(ev_v.reshape(B_q, C, n_ev)),
            truth_idx=torch.from_numpy(truth_idx),
            bag_has_truth=torch.from_numpy(bag_has_truth),
            active=torch.from_numpy(active),
            cand_is_edit=torch.from_numpy(is_ed.reshape(B_q, C)),
            cand_is_wrong_formula=torch.from_numpy(is_wf.reshape(B_q, C)),
            library_features=lib_feats,
        )
        return _DynamicBatch(kind="s3_rag", shape=sh, buf=buf, pre=pre, meta=meta)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        nw = info.num_workers if info is not None else 1
        rng = np.random.default_rng(self.cfg.seed + 1009 * wid + 17)
        n_s3 = len(self.s3_pack.rs.ends)
        s3_perm = rng.permutation(n_s3)
        s3_ptr = wid % n_s3

        step = wid
        local_cnt = 0
        while True:
            kind = self.CYCLE[step % len(self.CYCLE)]
            if kind == "10x_s3":
                yield self._sample_10x_s3(rng)
            elif kind == "10x_donor":
                yield self._sample_10x_donor(rng)
            else:
                b_idx = int(s3_perm[s3_ptr % n_s3])
                s3_ptr += nw
                if s3_ptr >= n_s3:
                    s3_perm = rng.permutation(n_s3)
                    s3_ptr = wid % n_s3
                yield self._collate_s3_rag(b_idx, rng)
            step += nw
            local_cnt += 1
            if (local_cnt & 63) == 63:
                release_random()


class _DynPrefetcher:
    """Overlap H2D non-blocking transfer with GPU compute for `_DynamicBatch`."""

    def __init__(self, loader: DataLoader, device: torch.device):
        self.loader = loader
        self.device = device

    def _move(self, item: _DynamicBatch) -> _DynamicBatch:
        if self.device.type != "cuda":
            return item
        return _DynamicBatch(
            kind=item.kind,
            shape=item.shape,
            buf=item.buf.to(self.device, non_blocking=True),
            pre=transfer_precomputed(item.pre, self.device),
            meta=transfer_s3_meta(item.meta, self.device) if item.meta is not None else None,
        )

    def __iter__(self):
        if self.device.type != "cuda":
            yield from self.loader
            return
        stream = torch.cuda.Stream(device=self.device)
        it = iter(self.loader)
        try:
            first = next(it)
        except StopIteration:
            return
        with torch.cuda.stream(stream):
            cur = self._move(first)
        while True:
            torch.cuda.current_stream(self.device).wait_stream(stream)
            ready = cur
            try:
                nxt = next(it)
            except StopIteration:
                yield ready
                return
            with torch.cuda.stream(stream):
                cur = self._move(nxt)
            yield ready


def _load_warmstart_e2e(cfg: Train10xConfig, device: torch.device) -> tuple[IsoFormer, IsoFormerConfig, Path, torch.nn.Module, str]:
    """Load base `Omni-v5-Cascade` + apply `E2E v10.2`'s converged `backbone_state` and `IsoFormer` weights."""
    bb_path = Path(cfg.backbone_ckpt)
    if not bb_path.is_absolute():
        bb_path = ROOT / bb_path
    bb_sha = receipt.file_digest(bb_path)["sha256"]
    if cfg.backbone_sha256 and bb_sha != cfg.backbone_sha256:
        raise ValueError(f"Base backbone SHA mismatch: got {bb_sha}, expected {cfg.backbone_sha256}")

    init_path = Path(cfg.init_e2e_ckpt)
    if not init_path.is_absolute():
        init_path = ROOT / init_path
    ck = load_checkpoint(init_path)

    # 1. Build base OmniModel and overlay E2E v10.2's converged backbone_state
    backbone = load_frozen_omni(bb_path, torch.device("cpu"))
    overlay = ck.get("backbone_state")
    if overlay is None:
        raise ValueError(f"{init_path} lacks backbone_state overlay")
    params = dict(backbone_trainable_parameters(backbone, cfg.unfreeze_backbone_mode))
    if params.keys() != overlay.keys():
        raise ValueError(f"Backbone overlay key mismatch for mode={cfg.unfreeze_backbone_mode}")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(overlay[name].to(dtype=param.dtype))
    backbone.to(device)
    configure_unfreeze(backbone, cfg.unfreeze_backbone_mode, checkpoint=cfg.backbone_grad_checkpoint)

    # 2. Build IsoFormer with updated denoise_mode & ce_dropout and load converged E2E v10.2 weights
    mc_dict = dict(ck["model_config"])
    mc_dict["denoise_mode"] = cfg.denoise_mode
    mc_dict["ce_dropout"] = float(cfg.ce_drop_prob)
    mc_dict["library_dropout"] = float(cfg.library_dropout)
    mc_dict["omni_r_dropout"] = float(cfg.omni_r_dropout)
    mcfg = IsoFormerConfig(**mc_dict)
    model = IsoFormer(mcfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    return model, mcfg, bb_path, backbone, bb_sha


_CONDITIONAL_HEAD_PREFIXES: tuple[str, ...] = (
    "library.",
    "library_donor.",
    "library_topology.",
    "absent_head.",
    "intensity_physics.absent_dist_head.",
    "fit_summary_proj.",
    "same_formula_bias.",
    "ev_proj.",
)


def _build_fit_parts(cfg: Train10xConfig, model: IsoFormer, backbone, bb_sha: str) -> _FitParts:
    selected = dict(backbone_trainable_parameters(backbone, cfg.unfreeze_backbone_mode))
    anchors = (
        tuple(p.detach().clone() for p in selected.values())
        if cfg.backbone_l2_sp_weight > 0.0
        else ()
    )
    scales: dict[int, float] = {}
    em_lr_scale = float(cfg.backbone_emission_lr_scale)
    if em_lr_scale > 0.0:
        for name, p in selected.items():
            scales[id(p)] = cfg.backbone_lr_scale if name.startswith("structure.encoder.") else em_lr_scale
    else:
        scales.update((id(p), cfg.backbone_lr_scale) for p in selected.values())

    scalar_mult = float(cfg.scalar_lr_mult)
    if scalar_mult != 1.0:
        for p in model.parameters():
            if p.requires_grad and getattr(p, "scalar", False):
                scales[id(p)] = scales.get(id(p), 1.0) * scalar_mult

    # Route conditionally-active heads (library*, absent*, fit_summary*) to AdamW so NorMuon's
    # matrix stacks stay 100% invariant across 10x_s3, 10x_donor, and s3_rag steps!
    cond_ids = {
        id(p)
        for name, p in model.named_parameters()
        if any(name.startswith(pref) for pref in _CONDITIONAL_HEAD_PREFIXES)
    }
    hidden = [p for p in hidden_matrices(model) if id(p) not in cond_ids]
    bb_hidden_ids = {id(p) for ps in backbone.param_sets().values() for p in ps.hidden}
    hidden.extend(p for p in selected.values() if id(p) in bb_hidden_ids)

    network = torch.nn.ModuleDict({"isoformer": model, "backbone": backbone})
    params = [p for p in model.parameters() if p.requires_grad] + list(selected.values())
    opts = make_optimizers(network, hidden, cfg, lr_scale=scales, params=params)

    # Give sparse 7,168-dim CountFP embedding explicit AdamW weight decay (protects table_perm)
    fp_emb_w = (
        model.mol_contrastive.fp_emb.weight
        if (getattr(model, "mol_contrastive", None) is not None and model.mol_contrastive.fp_emb is not None)
        else None
    )
    if fp_emb_w is not None and fp_emb_w.requires_grad:
        fp_id = id(fp_emb_w)
        for opt in opts:
            if isinstance(opt, torch.optim.AdamW):
                for grp in list(opt.param_groups):
                    if any(id(p) == fp_id for p in grp["params"]) and grp.get("weight_decay", 0.0) == 0.0:
                        grp["params"] = [p for p in grp["params"] if id(p) != fp_id]
                        new_grp = {k: v for k, v in grp.items() if k != "params"}
                        new_grp["params"] = [fp_emb_w]
                        new_grp["weight_decay"] = max(float(cfg.weight_decay), 0.05)
                        opt.param_groups.append(new_grp)
                        break
    return _FitParts(backbone, model, selected, anchors, bb_sha, params, opts)


def run_train_10x(cfg: Train10xConfig, *, profile_steps: int = 0) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch._dynamo.config.recompile_limit = 64
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)

    run_dir = Path(cfg.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    if profile_steps == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    t_wall0 = time.monotonic()

    # 1. Load warm-started model + backbone
    model, mcfg, bb_path, backbone, bb_sha = _load_warmstart_e2e(cfg, device)
    if cfg.compile and device.type == "cuda":
        model.compile_hot_blocks()
    parts = _build_fit_parts(cfg, model, backbone, bb_sha)
    ema = EMA(parts.params, decay=cfg.ema_decay_val)

    # 2. Load shared stores, FP cache index, V4ExpandedBagSource (FP-filtered), and signed S3 plan
    packed_dir = Path(cfg.packed_dir) if Path(cfg.packed_dir).is_absolute() else (ROOT / cfg.packed_dir)
    spectra_dir = Path(cfg.spectra_dir) if Path(cfg.spectra_dir).is_absolute() else (ROOT / cfg.spectra_dir)
    fp_idx_path = Path(cfg.fp_cache_index) if Path(cfg.fp_cache_index).is_absolute() else (ROOT / cfg.fp_cache_index)
    s3_dir = Path(cfg.s3_dir) if Path(cfg.s3_dir).is_absolute() else (ROOT / cfg.s3_dir)
    s3_plan_path = Path(cfg.s3_plan) if Path(cfg.s3_plan).is_absolute() else (ROOT / cfg.s3_plan)
    lib_dir = Path(cfg.library_sidecar) if Path(cfg.library_sidecar).is_absolute() else (ROOT / cfg.library_sidecar)

    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    raw_peaks = odata.store_peak_counts(spectra)
    fp_sc = FpCacheSidecar(fp_idx_path)

    v4_raw = V4ExpandedBagSource.load(
        root=ROOT, packed_dir=packed_dir, spectra=spectra,
        domain_rebalance=True, use_tanimoto_hard=True,
    )
    v4_src, fp_filter_stats = filter_v4_source_by_fp_coverage(v4_raw, fp_sc.row_to_cache)
    del v4_raw

    s3_tr_pack, _s3_val_pack = torch.load(s3_plan_path, map_location="cpu", weights_only=False)
    s3_tr_pack.rs.store, s3_tr_pack.rs.spectra = store, spectra
    s3_sidecar = LibrarySidecar.open(
        lib_dir, s3_dir, spectra_dir, packed_dir,
        donor_readout=mcfg.library_donor_readout,
        flash_analog=mcfg.library_flash_analog,
        topology=mcfg.library_topology,
        topology_fit=True,
    )
    s3_edges_path = s3_dir / "edges.npz"
    s3_inst_edges = None
    if s3_edges_path.is_file():
        from casmi.e2s.ktrain import CostTables

        costs = CostTables(store, spectra, s3_edges_path)
        s3_inst_edges = costs.instance_edges(s3_tr_pack.rs.i_mol, s3_tr_pack.rs.i_spec)
        del costs

    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    ds = Mixed10xIterableDataset(
        store, spectra, raw_peaks, v4_src, s3_tr_pack, s3_sidecar, s3_inst_edges,
        fp_sc, carrier, cfg,
    )
    workers = min(cfg.workers, max(1, grant() - 1))
    loader = DataLoader(
        ds, batch_size=None, num_workers=workers,
        prefetch_factor=3 if workers else None,
        pin_memory=(device.type == "cuda"),
    )

    print(
        f"[E2E-v2-10x] loaded in {time.monotonic() - t_wall0:.1f}s: "
        f"owners={len(v4_src):,} (donor_groups={len(ds.donor_groups):,}), "
        f"fp_filter={fp_filter_stats}, s3_batches={len(s3_tr_pack.rs.ends)}, "
        f"denoise={cfg.denoise_mode}, ce_drop={cfg.ce_drop_prob}, workers={workers}",
        flush=True,
    )

    checkpoint_metadata = row_context_metadata(mcfg.row_context)
    model_config = asdict(mcfg)
    total_steps = max(1, int(cfg.total_steps))
    warmup_steps = max(10, int(total_steps * cfg.warmup_frac))

    if profile_steps == 0:
        (run_dir / "config.json").write_text(json.dumps({
            "train": asdict(cfg),
            "model": model_config,
            "v4_receipt": v4_src.audit_receipt,
            "fp_filter_stats": fp_filter_stats,
            "donor_groups": int(len(ds.donor_groups)),
        }, indent=2) + "\n")

    def _save_ema(step_now: int, *, final: bool = False) -> None:
        with ema.applied():
            ema_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            ema_backbone = _backbone_payload(parts)
        payload = {
            **checkpoint_metadata,
            **ema_backbone,
            "step": step_now,
            "train_config": asdict(cfg),
            "model_config": model_config,
            "backbone_ckpt": str(cfg.backbone_ckpt),
            "fixed_steps": total_steps,
            "model": ema_sd,
            "val": {},
        }
        save_atomic(payload, run_dir / "best.pt")
        if final:
            save_atomic(payload, run_dir / "ema_fixed.pt")
            receipt.write(run_dir / "result.json", {
                "step": step_now,
                "selection": "fixed_steps",
                "checkpoint": "best.pt",
                "denoise_mode": cfg.denoise_mode,
                "ce_drop_prob": cfg.ce_drop_prob,
            })

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    # On-device accumulators (zero per-step GPU->CPU syncs; synced only every log_every steps!)
    acc_gpu = torch.zeros(4, dtype=torch.float64, device=device)  # [x10_s3_ce, donor_ce, s3_rag_ce, abs_bce]
    acc_cnt = [0, 0, 0, 0]
    overflow_tot = torch.zeros((), dtype=torch.int64, device=device)
    step_times: list[float] = []
    gpu_times: list[float] = []
    wait_times: list[float] = []
    max_edge_ratio = 0.0
    opt_step = 0
    t_prev_end = time.perf_counter()

    for item in _DynPrefetcher(loader, device):
        if profile_steps > 0:
            t_s0 = time.perf_counter()
            wait_ms = (t_s0 - t_prev_end) * 1000.0

        sh = item.shape
        v = views(item.buf, sh.layout()[0])
        if cfg.ce_drop_prob > 0.0:
            v = mask_ce_by_query(v, cfg.ce_drop_prob, sh.queries)

        is_donor = item.kind == "10x_donor"
        meta = item.meta

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bb_kw = {"intensity_physics": True, "omni_readout": mcfg.use_omni_readout}
            bb = extract_backbone(
                backbone, v, sh, cfg.hits, read=False,
                carrier_product=mcfg.use_carrier_product, **bb_kw,
            )
            overflow_tot = overflow_tot + bb.edge_overflow.long()
            hard_kw = {"hard_k": 8} if is_donor else {}
            bag, units = build_peak_bag(
                v, bb, sh, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=mcfg.ctx_k,
                peak_dropout=cfg.peak_dropout, compute_ann=mcfg.use_subformula_ann,
                pre=item.pre, ce_dropped=(cfg.ce_drop_prob > 0.0), **hard_kw,
            )
            t_mask = None
            if cfg.gen_loss_weight > 0.0 and bag.inst_for_all is not None:
                if is_donor and units is not None:
                    t_mask = truth_instance_mask(
                        bag.inst_for_all, bag.all_scan_valid,
                        units.truth.reshape(-1), units.member.reshape(-1), bb.spec_ll.shape[0],
                    )
                elif meta is not None:
                    t_mask = truth_instance_mask(
                        bag.inst_for_all, bag.all_scan_valid,
                        meta.truth_idx, meta.bag_has_truth & meta.active, bb.spec_ll.shape[0],
                    )
            gen_kw = (
                {"truth_inst_mask": t_mask, "gen_lin_weight": cfg.gen_lin_weight, "gen_miss_weight": cfg.gen_miss_weight}
                if t_mask is not None
                else {}
            )
            model_kw = {}
            if item.pre.active_rows is not None:
                model_kw["active_rows"] = item.pre.active_rows

            if is_donor:
                out = model(bb, bag, **model_kw, **gen_kw)
            else:
                assert meta is not None
                bag = bag._replace(
                    cand_formula_id=meta.cand_formula_id,
                    cand_ev=meta.cand_ev,
                    cand_ev_valid=meta.cand_ev_valid,
                )
                perm_kw = (
                    {
                        "compute_s3_perm": True,
                        "perm_truth_idx": torch.where(meta.bag_has_truth & meta.active, meta.truth_idx, -1),
                    }
                    if cfg.s3_perm_weight > 0.0
                    else {}
                )
                out = model(
                    bb, bag,
                    library_features=meta.library_features,
                    route_plan=item.pre.route_plan,
                    **model_kw, **gen_kw, **perm_kw,
                )

        # Compute objective in fp32
        if is_donor:
            U, K, C = sh.units, sh.members, sh.cands
            hc = bag.hard_cols.view(U, K, C)[:, 0, :] if bag.hard_cols is not None else None
            lo2 = isoformer_loss(
                out.ll_weighted.view(U, K, C), out.w_eff.view(U, K, C), out.r_iso.view(U, K, C), units,
                qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight, truth_gauge_weight=cfg.truth_gauge_weight,
                hard_cols=hc, hard_aux_weight=cfg.hard_aux_weight, r_only_weight=cfg.r_only_weight,
            )
            loss = lo2.total
            if cfg.int_aux_weight > 0.0 and out.s_int is not None and model.intensity_physics is not None:
                tau_i = torch.exp(model.intensity_physics.log_tau_int.clamp(-2.0, 3.0))
                s_int2 = (out.s_int * tau_i).view(U, K, C)
                lo_int = isoformer_loss(
                    torch.zeros_like(s_int2), torch.ones_like(s_int2), s_int2, units,
                    qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight, truth_gauge_weight=cfg.truth_gauge_weight,
                )
                loss = loss + cfg.int_aux_weight * lo_int.total
            if cfg.con_aux_weight > 0.0 and out.s_con is not None and model.mol_contrastive is not None:
                tau_c = torch.exp(model.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
                l_con = contrastive_s2_loss(
                    out.s_con.view(U, K, C), tau_c, units,
                    qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight, truth_gauge_weight=cfg.truth_gauge_weight,
                )
                loss = loss + cfg.con_aux_weight * l_con
            if cfg.gen_loss_weight > 0.0 and out.gen_loss is not None:
                loss = loss + cfg.gen_loss_weight * out.gen_loss
            step_ce_val = lo2.ce.detach()
            step_abs_val = None
        else:
            assert meta is not None and out.z_absent is not None
            lo3 = stage3_bag_loss(
                out.score, out.z_absent, bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active,
                absent_bce_weight=cfg.absent_bce_weight, r_iso=out.r_iso, r_only_weight=0.0,
                ll_weighted=out.ll_weighted, ll_att_weight=cfg.s3_ll_att_weight, ll_att_scale=cfg.s3_ll_att_scale,
                s3_gauge_weight=cfg.s3_gauge_weight,
            )
            loss = lo3.total
            if cfg.int_aux_weight > 0.0 and out.s_int is not None and model.intensity_physics is not None:
                tau_i = torch.exp(model.intensity_physics.log_tau_int.clamp(-2.0, 3.0))
                loss = loss + cfg.int_aux_weight * intensity_aux_loss(
                    out.s_int, bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active, tau_int=tau_i,
                )
            if cfg.con_aux_weight > 0.0 and out.s_con is not None and model.mol_contrastive is not None:
                tau_c = torch.exp(model.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
                con_mult = 0.50 if item.kind == "10x_s3" else 0.25
                loss = loss + con_mult * cfg.con_aux_weight * intensity_aux_loss(
                    out.s_con, bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active, tau_int=tau_c,
                )
                if cfg.s3_con_perm_gauge_weight > 0.0 and out.s_con_perm is not None:
                    loss = loss + cfg.s3_con_perm_gauge_weight * s3_con_perm_gauge_loss(
                        out.s_con_perm, tau_c, bag.cand_mol, bag.cand_valid,
                        meta.truth_idx, meta.bag_has_truth, meta.active,
                    )
            if cfg.gen_loss_weight > 0.0 and out.gen_loss is not None:
                loss = loss + cfg.gen_loss_weight * out.gen_loss
            if cfg.s3_perm_weight > 0.0 and out.r_iso_perm is not None:
                loss = loss + cfg.s3_perm_weight * s3_r_iso_perm_loss(
                    out.r_iso, out.r_iso_perm, out.perm_cols,
                    bag.cand_mol, bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active,
                    var_weight=cfg.s3_perm_var_weight,
                    truth_contrast_weight=cfg.s3_perm_truth_weight,
                    cov_weight=cfg.s3_perm_cov_weight,
                    p_sd_floor=cfg.s3_perm_p_sd_floor,
                    z_clip=cfg.s3_perm_z_clip,
                )
            if item.kind == "s3_rag" and cfg.lib_aux_weight > 0.0 and out.lib_out is not None and model.library_donor is not None:
                tau_a = torch.exp(model.library_donor.log_tau_analog.clamp(-2.0, 3.0))
                tau_e = torch.exp(model.library_donor.log_tau_exact.clamp(-2.0, 3.0))
                loss = loss + cfg.lib_aux_weight * library_aux_loss(
                    out.lib_out.s_analog, out.lib_out.s_exact,
                    out.lib_out.has_analog, out.lib_out.has_exact,
                    bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active,
                    tau_analog=tau_a, tau_exact=tau_e,
                )
            step_ce_val = lo3.bag_ce.detach()
            step_abs_val = lo3.absent_bce.detach()

        if parts.anchors:
            loss = loss + cfg.backbone_l2_sp_weight * _l2_sp(tuple(parts.selected.values()), parts.anchors)

        torch._assert_async(torch.isfinite(loss), f"nonfinite loss at step {opt_step} kind={item.kind}")
        loss.backward()

        lrs = lr_at(opt_step, total_steps, warmup_steps, cfg) / cfg.lr
        log_now = ((opt_step + 1) % cfg.log_every == 0) or (profile_steps > 0)
        gnorm, components = _update(parts, ema, cfg, lrs, diagnostics=log_now)
        opt_step += 1

        if profile_steps > 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()
            gpu_ms = (t_end - t_s0) * 1000.0
            tot_ms = gpu_ms + wait_ms
            t_prev_end = t_end
            if opt_step > 10:
                step_times.append(tot_ms)
                gpu_times.append(gpu_ms)
                wait_times.append(wait_ms)
            b_pk = max(1, int(item.pre.native_peak_count or 1))
            er = float(bb.table.n.item()) / float(b_pk)
            max_edge_ratio = max(max_edge_ratio, er)
            if opt_step in (1, 5, 10, 15, 20, 30, 40, profile_steps):
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                vram_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"profile step {opt_step}/{profile_steps} [{item.kind}]: tot={tot_ms:.1f}ms "
                    f"(gpu={gpu_ms:.1f}ms, wait={wait_ms:.1f}ms) ce={step_ce_val.item():.4f} gnorm={gnorm.item():.3f} "
                    f"edges={int(bb.table.n.item())}/{sh.edges} (ratio={er:.1f}, ovf={int(overflow_tot.item())}) "
                    f"vram_alloc={vram:.2f}G vram_res={vram_res:.2f}G",
                    flush=True,
                )
            if opt_step >= profile_steps:
                med = float(np.median(step_times)) if step_times else tot_ms
                mean = float(np.mean(step_times)) if step_times else tot_ms
                med_gpu = float(np.median(gpu_times)) if gpu_times else gpu_ms
                med_wait = float(np.median(wait_times)) if wait_times else wait_ms
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                vram_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
                summary = {
                    "profile_steps": profile_steps,
                    "median_step_ms": round(med, 2),
                    "mean_step_ms": round(mean, 2),
                    "median_gpu_ms": round(med_gpu, 2),
                    "median_wait_ms": round(med_wait, 2),
                    "est_5000_steps_min": round(mean * 5000.0 / 60000.0, 2),
                    "est_total_steps_min": round(mean * total_steps / 60000.0, 2),
                    "peak_vram_alloc_gib": round(vram, 3),
                    "peak_vram_reserved_gib": round(vram_res, 3),
                    "max_edge_ratio": round(max_edge_ratio, 2),
                    "edge_overflows": int(overflow_tot.item()),
                }
                print("E2E-V2-10X PROFILE SUMMARY:", json.dumps(summary), flush=True)
                return
            continue

        # On-device scalar accumulation (zero per-step host sync!)
        if item.kind == "10x_s3":
            acc_gpu[0].add_(step_ce_val.double())
            acc_cnt[0] += 1
        elif item.kind == "10x_donor":
            acc_gpu[1].add_(step_ce_val.double())
            acc_cnt[1] += 1
        else:
            acc_gpu[2].add_(step_ce_val.double())
            acc_cnt[2] += 1
        if step_abs_val is not None:
            acc_gpu[3].add_(step_abs_val.double())
            acc_cnt[3] += 1

        if opt_step % cfg.log_every == 0:
            vram_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
            a0, a1, a2, a3, gn_v, ovf_v = torch.cat(
                (acc_gpu, gnorm.double().reshape(1), overflow_tot.double().reshape(1))
            ).tolist()
            rec = {
                "step": opt_step,
                "lr_scale": round(lrs, 4),
                "x10_s3_ce": round(a0 / max(1, acc_cnt[0]), 4),
                "x10_donor_ce": round(a1 / max(1, acc_cnt[1]), 4),
                "s3_rag_ce": round(a2 / max(1, acc_cnt[2]), 4),
                "abs_bce": round(a3 / max(1, acc_cnt[3]), 4),
                "grad_norm": round(gn_v, 3),
                "edge_ovf": int(ovf_v),
                "vram_res_gib": round(vram_res, 2),
                "elapsed_s": round(time.monotonic() - t_wall0, 1),
            }
            rec.update({f"gn/{k}": round(float(val), 4) for k, val in components.items()})
            print(f"step {opt_step}/{total_steps}: {json.dumps(rec)}", flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps({"kind": "train", **rec}) + "\n")
            acc_gpu.zero_()
            acc_cnt = [0, 0, 0, 0]

        if cfg.save_every > 0 and opt_step % cfg.save_every == 0 and opt_step < total_steps:
            _save_ema(opt_step, final=False)

        if opt_step >= total_steps or (cfg.stop_after_sec > 0 and (time.monotonic() - t_wall0) >= cfg.stop_after_sec):
            _save_ema(opt_step, final=True)
            elapsed = time.monotonic() - t_wall0
            vram_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"[E2E-v2-10x] DONE step={opt_step}/{total_steps} wall={elapsed:.1f}s "
                f"edge_ovf={int(overflow_tot.item())} peak_vram_res={vram_res:.2f}GiB "
                f"ckpt={run_dir / 'best.pt'}",
                flush=True,
            )
            return


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer-E2E v2 10xData + Zero-CE + SpecDenoise ABC Trainer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("profile", "train"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", default="runs/isoformer/e2e_v2_10x_zeroce")
        sp.add_argument("--init-e2e-ckpt", default=DEFAULT_INIT_E2E)
        sp.add_argument("--backbone-ckpt", default=DEFAULT_BASE_BACKBONE)
        sp.add_argument("--backbone-sha256", default=DEFAULT_BASE_BACKBONE_SHA)
        sp.add_argument("--s3-dir", default=DEFAULT_S3_DIR)
        sp.add_argument("--s3-plan", default=DEFAULT_S3_PLAN)
        sp.add_argument("--library-sidecar", default=DEFAULT_LIBRARY_SIDECAR)
        sp.add_argument("--fp-cache-index", default=DEFAULT_FP_CACHE_INDEX)
        sp.add_argument("--denoise-mode", default="ABC")
        sp.add_argument("--ce-drop-prob", type=float, default=0.45)
        sp.add_argument("--total-steps", type=int, default=5000)
        sp.add_argument("--x10-bags-per-step", type=int, default=6)
        sp.add_argument("--x10-cands", type=int, default=32)
        sp.add_argument("--x10-s-max", type=int, default=6)
        sp.add_argument("--donor-units-per-step", type=int, default=2)
        sp.add_argument("--donor-members", type=int, default=3)
        sp.add_argument("--donor-cands", type=int, default=32)
        sp.add_argument("--donor-s-max", type=int, default=4)
        sp.add_argument("--edge-mult", type=int, default=10)
        sp.add_argument("--lr", type=float, default=2.0e-4)
        sp.add_argument("--muon-lr", type=float, default=2.0e-3)
        sp.add_argument("--backbone-lr-scale", type=float, default=0.15)
        sp.add_argument("--backbone-emission-lr-scale", type=float, default=0.05)
        sp.add_argument("--backbone-l2-sp-weight", type=float, default=0.002)
        sp.add_argument("--s3-perm-weight", type=float, default=0.25)
        sp.add_argument("--s3-perm-truth-weight", type=float, default=1.25)
        sp.add_argument("--s3-con-perm-gauge-weight", type=float, default=0.20)
        sp.add_argument("--ema-decay", type=float, default=0.996)
        sp.add_argument("--workers", type=int, default=3)
        sp.add_argument("--no-compile", action="store_true")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--log-every", type=int, default=50)
        sp.add_argument("--save-every", type=int, default=1000)
        sp.add_argument("--stop-after-sec", type=float, default=0.0)
        if name == "profile":
            sp.add_argument("--steps", type=int, default=50)

    args = p.parse_args(argv)
    cfg = Train10xConfig(
        run_dir=args.run_dir,
        init_e2e_ckpt=args.init_e2e_ckpt,
        backbone_ckpt=args.backbone_ckpt,
        backbone_sha256=args.backbone_sha256,
        s3_dir=args.s3_dir,
        s3_plan=args.s3_plan,
        library_sidecar=args.library_sidecar,
        fp_cache_index=args.fp_cache_index,
        denoise_mode=args.denoise_mode,
        ce_drop_prob=args.ce_drop_prob,
        total_steps=args.total_steps,
        x10_bags_per_step=args.x10_bags_per_step,
        x10_cands=args.x10_cands,
        x10_s_max=args.x10_s_max,
        donor_units_per_step=args.donor_units_per_step,
        donor_members=args.donor_members,
        donor_cands=args.donor_cands,
        donor_s_max=args.donor_s_max,
        edge_mult=args.edge_mult,
        lr=args.lr,
        muon_lr=args.muon_lr,
        backbone_lr_scale=args.backbone_lr_scale,
        backbone_emission_lr_scale=args.backbone_emission_lr_scale,
        backbone_l2_sp_weight=args.backbone_l2_sp_weight,
        s3_perm_weight=args.s3_perm_weight,
        s3_perm_truth_weight=args.s3_perm_truth_weight,
        s3_con_perm_gauge_weight=args.s3_con_perm_gauge_weight,
        ema_decay_val=args.ema_decay,
        workers=args.workers,
        compile=not args.no_compile,
        seed=args.seed,
        log_every=args.log_every,
        save_every=args.save_every,
        stop_after_sec=args.stop_after_sec,
    )
    if args.cmd == "profile":
        run_train_10x(cfg, profile_steps=args.steps)
    else:
        run_train_10x(cfg, profile_steps=0)


if __name__ == "__main__":
    main()
