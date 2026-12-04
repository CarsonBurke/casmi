"""Phase 1: Fast Zero-Training Physics Falsifiers on v11-Unify Top-8 Same-Formula Finalists.

Tests EVERY differential physics hypothesis BEFORE training IsoDiff-v2 (<= 0.5 GPU-h):
  (a) Observed consensus-subtracted differential peak likelihood ratio + high-disagreement focus
      + exact pairwise WL structural-diff weighting (`u_obs_in`, `u_obs_cut`) on frozen Forward-v5.
  (b) Predicted-but-absent differential disproof (multiplicity-normalized Top-8 union,
      ungated vs scan-explanation-gated, strong-ion thresholded > 0.02 / 0.05, pairwise-WL weighted).
  (c) Dual-Polarity Cross-View Complementarity on W1 C2 dual-polarity, W1 EnvNP dual-polarity,
      and NP500 dual-polarity queries (`[M+H]+` AND `[M-H]-` balanced z-margin + cross-polarity
      agreement vs raw scalar `fwd5_ll`).
  (d) Multi-Energy (`20/40/60 eV`) Breakdown Consistency (low/mid/high CE regime balance + agreement).
  (e) Dual-Engine Differential Consensus (`Forward-v5-10xData-ZeroCE` + `Forward-v4.5-Hybrid-DAG`).
  (f) Official SwapGuard (`NP500-table` vs `NP500-table_perm`) on every signal.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from casmi import batchbuf, compile_cache, usage  # noqa: E402
from casmi.e2s.gpumatch import columns, expand, item_mz  # noqa: E402
from casmi.e2s.kpack import (  # noqa: E402
    COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_instances,
)
from casmi.forward.data import ITEMS, N_PEAK_FEATURES  # noqa: E402
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardModel, scatter_lse  # noqa: E402
from casmi.isodiff_v2.extractor import (  # noqa: E402
    ForwardV5EvidenceExtractor,
    _seg_max,
    _seg_softmax,
    _seg_sum,
    compute_bag_pairwise_wl,
    load_forward_v45,
    load_forward_v5,
)
from casmi.kernels.match_lik import match_likelihood  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specduel.infer import build_full_spectra  # noqa: E402
from casmi.specduel.model import build_comparative_absent_tensor  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v10_native.serve import pack_v10_native_candidates  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
FWD5_CKPT = MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_fixed.pt"
FWD45_CKPT = MAIN_ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"

# Lean ragged chunk capacities (< 2.5 GiB VRAM on RTX 5090 / T4)
CHUNK_CAPS = np.array(
    [64, 1536, 20480, 1536, 12288, 40960, 64, 12288, 256, 81920, 163840, 65536, 524288],
    dtype=np.int64,
)
INFER_HITS = 20
TOP_IONS = 24


def _z_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - float(np.mean(x))) / sd, -4.5, 4.5)


def _pairwise_auc(scores: np.ndarray, is_true: np.ndarray) -> float | None:
    """Within-bag pairwise AUC of truth vs all rivals (0.5 on exact tie)."""
    t_idx = np.flatnonzero(is_true)
    r_idx = np.flatnonzero(~is_true)
    if len(t_idx) == 0 or len(r_idx) == 0:
        return None
    ts = float(scores[t_idx].max())
    rs = scores[r_idx]
    if not (math.isfinite(ts) and np.isfinite(rs).all()):
        return None
    wins = float((ts > rs).sum()) + 0.5 * float((ts == rs).sum())
    return wins / len(rs)


def _ensure_packed_panel(
    panel_name: str,
    top8_df: pl.DataFrame,
    pack_root: Path,
    workers: int,
) -> tuple[PackedStore, np.ndarray]:
    """Return `(PackedStore, mol_row_per_top8_row)` for a panel, reusing existing packed stores."""
    if panel_name in ("sg_right", "sg_perm"):
        store_dir = check_unsealed(DATA / "tmp/verifier_20261122/np500/table/packed")
        return PackedStore(store_dir), top8_df["row"].to_numpy().astype(np.int64)

    pdir = pack_root / panel_name
    mat_pq = pdir / "mat_top8.parquet"
    packed_dir = pdir / "packed"
    if not (mat_pq.is_file() and (packed_dir / "packed.json").is_file()):
        pdir.mkdir(parents=True, exist_ok=True)
        # Pack unique SMILES only once via pack_v10_native_candidates
        base = top8_df.select("qid", "ik14", "smiles", "formula").with_row_index("__rid")
        mat, stats = pack_v10_native_candidates(base, packed_dir, workers=workers)
        mat.select("__rid", "row").write_parquet(mat_pq)
        print(f"  [pack {panel_name}] {json.dumps(stats)}", flush=True)

    mat_df = pl.read_parquet(mat_pq)
    rid_to_row = dict(zip(mat_df["__rid"].to_list(), mat_df["row"].to_list(), strict=True))
    rows = np.array([rid_to_row.get(i, -1) for i in range(top8_df.height)], dtype=np.int64)
    return PackedStore(packed_dir), rows


def _extract_v45_chunk(
    model: ForwardModel,
    raw: dict[str, torch.Tensor],
    shape: RaggedShape,
    hits: int,
    top_ions: int = TOP_IONS,
) -> dict[str, torch.Tensor]:
    """Run frozen Forward-v4.5 (`ForwardModel`) on one ragged chunk and return observed + absent evidence."""
    batch, physical = expand(raw, shape)
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
    R = indexed["row_spec"].shape[0]
    S = batch["spec_valid"].shape[0]
    Q = indexed["peak_spec"].shape[0]
    dev = indexed["row_spec"].device

    with torch.no_grad():
        frag, glob = model.fragment_states(indexed)
        with torch.autocast(dev.type, enabled=False):
            cond = model.cond(
                indexed["adduct_id"],
                indexed["lib_id"],
                indexed["domain_id"],
                indexed["mode"],
                indexed["ce"],
                indexed["precursor_mz"],
            )
            gamma, beta = model.film(cond).chunk(2, -1)
        projected = model.frag_proj(frag)
        if model.cfg.frag_layers:
            projected = model.fragment_context(projected, indexed, glob)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        pair_x = projected[indexed["pair_frag"]]
        h = pair_x * (1.0 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = model.item_hidden(h)
        with torch.autocast(dev.type, enabled=False):
            raw_pair_logits = model.item_out(hidden.float())
            pair_logits = LOGIT_CAP * torch.tanh(raw_pair_logits / LOGIT_CAP)
        row_logits = scatter_lse(pair_logits, pair_row, R).float().contiguous()
        noise = model.noise_logits(indexed, glob, cond).contiguous()

        measured = match_likelihood(
            batch | physical,
            row_logits,
            noise,
            model.offset_ppm,
            model.log_sigma_ppm,
            model.log_sigma_abs,
            edges=shape.edges,
            hits=hits,
            per_peak=True,
            peak_signal=True,
            edge_table=True,
        )
        torch._assert_async(
            (measured["edge_overflow"] == 0) & (measured["hit_overflow"] == 0),
            "Forward-v4.5 fragment matching overflow",
        )

        peak_spec = indexed["peak_spec"]
        spec_valid = batch["spec_valid"]
        peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1)
        signal = measured["peak_signal"]
        supported = signal.isfinite() & peak_valid
        log_ratio = torch.where(supported, signal + batch["log_range"][peak_spec], torch.full_like(signal, -40.0))
        gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))

        # Top-T predicted-but-ABSENT ions
        item_valid_bits = measured["item_valid"]
        col_bits = torch.ones((), dtype=torch.int64, device=dev) << torch.arange(ITEMS, device=dev)
        item_ok = ((item_valid_bits[:, None] & col_bits[None, :]) != 0) & (
            spec_valid[row_spec] & (row_spec < S - 1)
        )[:, None]
        row_lse = row_logits.masked_fill(~item_ok, -torch.inf).logsumexp(dim=-1)
        row_has_valid = item_ok.any(dim=-1)
        inst_max = _seg_max(row_lse, row_spec, S, row_has_valid)
        row_exp = torch.where(
            row_has_valid, torch.exp((row_lse - inst_max[row_spec]).clamp(max=0.0)), torch.zeros_like(row_lse)
        )
        Z_inst = inst_max + _seg_sum(row_exp, row_spec, S).clamp_min(1e-30).log()

        e_peak = measured["e_peak"].long()
        e_item = measured["e_item"].long()
        n_edges = measured["edges"]
        real_e = torch.arange(e_peak.shape[0], device=dev) < n_edges
        item_obs = torch.zeros(R * ITEMS, dtype=torch.bool, device=dev)
        item_obs.scatter_(0, torch.where(real_e, e_item, 0), real_e)
        absent_ok = item_ok & ~item_obs.view(R, ITEMS)
        abs_logits = row_logits.masked_fill(~absent_ok, -torch.inf)
        best_abs_logit, best_abs_col = abs_logits.max(dim=-1)
        row_has_abs = absent_ok.any(dim=-1)
        best_abs_logp = torch.where(row_has_abs, best_abs_logit - Z_inst[row_spec], torch.full_like(best_abs_logit, -31.0))

        shift_c, loss_c, carrier_c = columns(dev, torch.float64)
        best_abs_mz = item_mz(
            physical["row_mass"],
            physical["spec_charge"][row_spec].to(torch.float64),
            physical["spec_carrier_mass"][row_spec],
            shift_c[best_abs_col],
            loss_c[best_abs_col],
            carrier_c[best_abs_col],
        )
        neg_lp_q = ((-best_abs_logp.clamp(-31.0, 0.0)) * 65536.0).to(torch.int64)
        neg_lp_q = torch.where(row_has_abs, neg_lp_q, torch.full_like(neg_lp_q, (1 << 31) - 1))
        sort_key = (row_spec.to(torch.int64) << 32) | neg_lp_q
        order = torch.argsort(sort_key)

        row_counts = _seg_sum(torch.ones(R, dtype=torch.int64, device=dev), row_spec, S)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        t_ar = torch.arange(top_ions, device=dev)[None, :]
        in_seg = (t_ar < row_counts[:, None]) & spec_valid[:, None]
        pos = (row_starts[:, None] + t_ar).clamp(max=R - 1)
        top_row = order[pos]
        top_valid = in_seg & row_has_abs[top_row]
        top_logp = torch.where(top_valid, best_abs_logp[top_row], torch.full((S, top_ions), -31.0, device=dev))
        top_p = torch.where(top_valid, torch.exp(top_logp.clamp(max=0.0)), torch.zeros_like(top_logp))
        top_mz = torch.where(top_valid, best_abs_mz[top_row], torch.zeros((S, top_ions), dtype=torch.float64, device=dev))

    return {
        "spec_ll": measured["spec_ll"],
        "explained": measured["explained"],
        "gain": gain,
        "peak_w": batch["peak_w"],
        "peak_spec": peak_spec,
        "top_mz": top_mz,
        "top_p": top_p,
        "top_valid": top_valid,
    }


def _score_panel_phase1(
    panel_name: str,
    top8_df: pl.DataFrame,
    q_parquet: Path,
    spectra_store_dir: Path,
    pack_root: Path,
    extractor_v5: ForwardV5EvidenceExtractor,
    model_v45: ForwardModel | None,
    device: torch.device,
    workers: int,
    *,
    max_scans: int = 16,
) -> tuple[pl.DataFrame, dict]:
    """Run Phase 1 zero-training physics falsifiers on every Top-8 same-formula bag of one panel."""
    t0 = time.monotonic()
    store, mol_rows = _ensure_packed_panel(panel_name, top8_df, pack_root, workers)
    qdf = pl.read_parquet(check_unsealed(q_parquet), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    q_to_sps = {int(q): [int(s) for s in (sps or ())] for q, sps in qdf.iter_rows()}

    # Stratify-cap extreme multi-scan bags (> max_scans) deterministically preserving polarity & CE diversity
    raw_store = SpectrumStore(check_unsealed(spectra_store_dir))
    modes_arr = np.array([1 if str(m).lower().startswith("pos") else -1 for m in raw_store.meta["mode"].to_list()], dtype=np.int8)
    ce_arr = raw_store.ce
    npk_arr = np.diff(raw_store.peak_off)

    def _cap_scans(sps: list[int]) -> list[int]:
        uniq = list(dict.fromkeys(s for s in sps if 0 <= s < len(raw_store) and npk_arr[s] > 0))
        if len(uniq) <= max_scans:
            return uniq
        keys = []
        for s in uniq:
            cr = np.atleast_1d(ce_arr[s])
            fin = cr[np.isfinite(cr) & (cr > 0.0)]
            mce = float(fin.mean()) if len(fin) else -1.0
            keys.append((int(modes_arr[s]), int(raw_store.adduct_id[s]), mce, -int(npk_arr[s]), s))
        keys.sort()
        idx = np.linspace(0, len(keys) - 1, max_scans).round().astype(int)
        return list(dict.fromkeys(keys[i][-1] for i in idx.tolist()))

    work = top8_df.with_row_index("__row_id").with_columns(pl.Series("__mol_row", mol_rows, dtype=pl.Int64))
    qids_present = sorted(work["qid"].unique().to_list())
    q_scans_capped = {int(q): _cap_scans(q_to_sps.get(int(q), [])) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans_capped.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    # Prepare collator cache keyed by capacity tuple
    collators: dict[tuple[int, ...], tuple[RaggedShape, RaggedCollator, tuple]] = {}

    def _get_collator(caps: np.ndarray):
        key = tuple(caps.tolist())
        if key not in collators:
            rshape = RaggedShape.from_caps(dict(zip(COSTS, caps.tolist(), strict=True)), 256, 256, N_PEAK_FEATURES)
            coll = RaggedCollator(store, packed_spectra, rshape)
            lay = batchbuf.layout(rshape.fields())
            collators[key] = (rshape, coll, lay)
        return collators[key]

    feat_names = (
        "p1_raw_spec_ll",
        "p1_raw_bilat_ll",
        "p1_mean_bilat_ll",
        "p1_obs_cons_all",
        "p1_obs_diff_05",
        "p1_obs_diff_10",
        "p1_obs_diff_20",
        "p1_obs_diff_w",
        "p1_obs_wl_in",
        "p1_obs_wl_cut",
        "p1_abs_cons_ungated",
        "p1_abs_cons_gated",
        "p1_abs_thresh02_gated",
        "p1_abs_thresh05_gated",
        "p1_abs_wl_gated",
        "p1_diff_obs_abs_gated",
        "p1_diff_wl_obs_abs",
        "p1_pol_pos_only",
        "p1_pol_neg_only",
        "p1_pol_balanced_z",
        "p1_pol_agree_min",
        "p1_pol_obs_abs_bal",
        "p1_pol_obs_abs_agree",
        "p1_ce_balanced_z",
        "p1_v45_bilat",
        "p1_v45_obs_abs_gated",
        "p1_v5_v45_cons",
        "p1_expl_max_mean",
    )
    out_cols = {nm: np.full(top8_df.height, np.nan, dtype=np.float64) for nm in feat_names}

    n_bags = 0
    n_inst_total = 0
    amp_dt = torch.float16 if device.type == "cuda" else None

    for (qid,), grp in work.group_by("qid", maintain_order=True):
        q = int(qid)
        sps = q_scans_capped.get(q, [])
        if not sps:
            continue
        rids = grp["__row_id"].to_numpy()
        mrs = grp["__mol_row"].to_numpy()
        ok_m = mrs >= 0
        if int(ok_m.sum()) < 2:
            continue
        rids = rids[ok_m]
        mrs = mrs[ok_m]
        K = len(mrs)
        M = len(sps)
        scan_slots = np.array([scan_to_slot[s] for s in sps], dtype=np.int64)
        mol_refs = [(0, int(mr)) for mr in mrs.tolist()]

        # 1) Exact pairwise WL diff across the K finalists
        _pair_diff, per_cand_form_wl, _na = compute_bag_pairwise_wl([store], mol_refs, device, atom_cap=96)

        peak_lens = (packed_spectra.off[scan_slots + 1] - packed_spectra.off[scan_slots]).astype(np.int64)
        peak_starts = np.r_[0, np.cumsum(peak_lens[:-1])] if M > 1 else np.array([0], dtype=np.int64)
        P_grp = int(peak_lens.sum())

        # Bag-level buffers
        spec_ll = torch.zeros((M, K), dtype=torch.float32, device=device)
        bilat_ll = torch.zeros((M, K), dtype=torch.float32, device=device)
        explained = torch.zeros((M, K), dtype=torch.float32, device=device)
        spec_charge = torch.zeros((M,), dtype=torch.float32, device=device)
        prec_mz = torch.zeros((M,), dtype=torch.float32, device=device)
        ce_vals = torch.zeros((M, 6), dtype=torch.float32, device=device)
        ce_known = torch.zeros((M, 6), dtype=torch.bool, device=device)

        gain = torch.zeros((P_grp, K), dtype=torch.float32, device=device)
        peak_w = torch.zeros((P_grp,), dtype=torch.float32, device=device)
        peak_keep = torch.zeros((P_grp,), dtype=torch.bool, device=device)
        u_obs_pair = torch.zeros((P_grp, K, K, 12), dtype=torch.float32, device=device)

        top_mz = torch.zeros((M, K, TOP_IONS), dtype=torch.float64, device=device)
        top_p = torch.zeros((M, K, TOP_IONS), dtype=torch.float32, device=device)
        top_valid = torch.zeros((M, K, TOP_IONS), dtype=torch.bool, device=device)
        top_u_pair = torch.zeros((M, K, TOP_IONS, K, 12), dtype=torch.float32, device=device)

        # Optional Forward-v4.5 buffers
        v45_ll = torch.zeros((M, K), dtype=torch.float32, device=device) if model_v45 is not None else None
        v45_expl = torch.zeros((M, K), dtype=torch.float32, device=device) if model_v45 is not None else None
        v45_gain = torch.zeros((P_grp, K), dtype=torch.float32, device=device) if model_v45 is not None else None
        v45_pw = torch.zeros((P_grp,), dtype=torch.float32, device=device) if model_v45 is not None else None
        v45_tmz = torch.zeros((M, K, TOP_IONS), dtype=torch.float64, device=device) if model_v45 is not None else None
        v45_tp = torch.zeros((M, K, TOP_IONS), dtype=torch.float32, device=device) if model_v45 is not None else None
        v45_tv = torch.zeros((M, K, TOP_IONS), dtype=torch.bool, device=device) if model_v45 is not None else None

        inst_k = np.repeat(np.arange(K, dtype=np.int64), M)
        inst_mr = np.repeat(mrs, M)
        inst_m = np.tile(np.arange(M, dtype=np.int64), K)
        inst_sc = scan_slots[inst_m]
        n_inst = len(inst_k)
        n_inst_total += n_inst

        costs = Costs.of(store, packed_spectra, inst_mr, inst_sc)
        single_max = np.r_[costs.mol.max(0), costs.spec.max(0), costs.inst.max(0)]
        caps = np.maximum(
            CHUNK_CAPS,
            single_max + np.array([4, 256, 4096, 256, 2048, 8192, 4, 2048, 8, 8192, 16384, 8192, 65536]),
        )
        rshape, coll, (layout, buf_size) = _get_collator(caps)
        ends = pack_instances(costs, rshape)

        for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
            lo, hi = int(lo), int(hi)
            n_ch = hi - lo
            sl_k = inst_k[lo:hi]
            sl_mr = inst_mr[lo:hi]
            sl_m = inst_m[lo:hi]
            sl_sc = inst_sc[lo:hi]
            buf = torch.empty(buf_size, dtype=torch.uint8)
            coll(sl_mr, sl_sc, out=buf.numpy())
            raw_t = batchbuf.views(buf.to(device, non_blocking=True), layout)

            # Build exact row_pair_wl (R, K, 12) for instances in this chunk
            row_chunks = [per_cand_form_wl[int(k_i)] for k_i in sl_k.tolist()]
            cat_wl = torch.cat(row_chunks, dim=0)
            row_wl = torch.zeros((rshape.item_rows, K, 12), dtype=torch.float32, device=device)
            row_wl[: cat_wl.shape[0]] = cat_wl

            with torch.inference_mode():
                with torch.autocast(device.type, dtype=amp_dt, enabled=(amp_dt is not None)):
                    ev = extractor_v5(raw_t, rshape, INFER_HITS, row_pair_wl=row_wl, with_embeddings=False)
                ev45 = None
                if model_v45 is not None:
                    with torch.autocast(device.type, dtype=amp_dt, enabled=(amp_dt is not None)):
                        ev45 = _extract_v45_chunk(model_v45, raw_t, rshape, INFER_HITS, top_ions=TOP_IONS)

            # Unpack chunk back into bag tensors
            m_t = torch.from_numpy(sl_m).to(device)
            k_t = torch.from_numpy(sl_k).to(device)
            spec_ll[m_t, k_t] = ev["spec_ll"][:n_ch]
            bilat_ll[m_t, k_t] = ev["bilateral_ll"][:n_ch]
            explained[m_t, k_t] = ev["explained"][:n_ch]
            spec_charge[m_t] = ev["spec_charge"][:n_ch]
            prec_mz[m_t] = ev["precursor_mz"][:n_ch]
            ce_vals[m_t] = ev["ce_vals"][:n_ch]
            ce_known[m_t] = ev["ce_known"][:n_ch]
            top_mz[m_t, k_t] = ev["top_mz"][:n_ch]
            top_p[m_t, k_t] = ev["top_p"][:n_ch]
            top_valid[m_t, k_t] = ev["top_valid"][:n_ch]
            top_u_pair[m_t, k_t] = ev["top_u_pair"][:n_ch]

            if ev45 is not None and v45_ll is not None:
                v45_ll[m_t, k_t] = ev45["spec_ll"][:n_ch]
                v45_expl[m_t, k_t] = ev45["explained"][:n_ch]
                v45_tmz[m_t, k_t] = ev45["top_mz"][:n_ch]
                v45_tp[m_t, k_t] = ev45["top_p"][:n_ch]
                v45_tv[m_t, k_t] = ev45["top_valid"][:n_ch]

            # Unpack peaks per instance
            p_off = 0
            for idx_i in range(n_ch):
                mi = int(sl_m[idx_i])
                ki = int(sl_k[idx_i])
                pl_i = int(peak_lens[mi])
                ps_i = int(peak_starts[mi])
                if pl_i > 0:
                    gain[ps_i : ps_i + pl_i, ki] = ev["gain"][p_off : p_off + pl_i]
                    u_obs_pair[ps_i : ps_i + pl_i, ki] = ev["u_obs_pair"][p_off : p_off + pl_i]
                    peak_w[ps_i : ps_i + pl_i] = ev["peak_w"][p_off : p_off + pl_i]
                    peak_keep[ps_i : ps_i + pl_i] = ev["peak_keep"][p_off : p_off + pl_i]
                    if ev45 is not None and v45_gain is not None:
                        v45_gain[ps_i : ps_i + pl_i, ki] = ev45["gain"][p_off : p_off + pl_i]
                        v45_pw[ps_i : ps_i + pl_i] = ev45["peak_w"][p_off : p_off + pl_i]
                p_off += pl_i

        # ---- Compute ALL Phase 1 Zero-Training Physics Falsifiers for this bag ----
        cand_ok = torch.ones((M, K), dtype=torch.bool, device=device)
        gpeak_group = torch.repeat_interleave(
            torch.arange(M, dtype=torch.int64, device=device), torch.from_numpy(peak_lens).to(device)
        )
        expl_max_m = explained.amax(dim=1).clamp(0.0, 1.0)  # (M,) candidate-symmetric scan explanation gate!

        # (a) Consensus-subtracted observed differential peaks
        pw = torch.where(peak_keep, peak_w, torch.zeros_like(peak_w))  # (P_grp,)
        gain_bar = gain.mean(dim=1, keepdim=True)  # (P_grp, 1)
        dg_cons = gain - gain_bar  # (P_grp, K)
        disagree = gain.amax(dim=1) - gain.amin(dim=1)  # (P_grp,)

        def _pool_scan(val_pk_k: torch.Tensor) -> torch.Tensor:
            return _seg_sum(val_pk_k, gpeak_group, M)  # (M, K)

        obs_all_mk = _pool_scan(pw[:, None] * dg_cons)
        obs_f05_mk = _pool_scan((pw * (disagree >= 0.5).float())[:, None] * dg_cons)
        obs_f10_mk = _pool_scan((pw * (disagree >= 1.0).float())[:, None] * dg_cons)
        obs_f20_mk = _pool_scan((pw * (disagree >= 2.0).float())[:, None] * dg_cons)
        obs_w_mk = _pool_scan((pw * (disagree / (disagree + 1.0)))[:, None] * dg_cons)

        # Pairwise-WL-weighted observed differential: mean_{j != k} sum_p w_p * (gain_k - gain_j) * u_obs(p, k, j)
        # Note: strictly antisymmetric! A_wl(i, j) = sum_p w_p * [gain_i * u_in(p,i,j) - gain_j * u_in(p,j,i)]
        u_in_mean = u_obs_pair[..., :4].mean(dim=-1)  # (P_grp, K, K)
        u_cut_mean = u_obs_pair[..., 8:12].mean(dim=-1)  # (P_grp, K, K)
        # Anti-symmetrize pair contribution per peak:
        gi_u = gain[:, :, None] * u_in_mean  # (P_grp, K_i, K_j)
        a_wl_in_p = pw[:, None, None] * (gi_u - gi_u.transpose(1, 2))
        obs_wl_in_mk = _seg_sum(a_wl_in_p.sum(dim=-1) / max(1, K - 1), gpeak_group, M)  # (M, K)

        gi_uc = gain[:, :, None] * u_cut_mean
        a_wl_cut_p = pw[:, None, None] * (gi_uc - gi_uc.transpose(1, 2))
        obs_wl_cut_mk = _seg_sum(a_wl_cut_p.sum(dim=-1) / max(1, K - 1), gpeak_group, M)  # (M, K)

        # (b) Multiplicity-normalized Predicted-but-ABSENT differential disproof
        dummy_u = torch.zeros((M, K, TOP_IONS, 16), dtype=torch.float32, device=device)
        dummy_e = torch.zeros((M, K, TOP_IONS, 1), dtype=torch.float32, device=device)
        absent = build_comparative_absent_tensor(
            top_mz, top_p, top_valid, dummy_u, dummy_e, cand_ok, prec_mz,
            absent_per_cand=5, prob_floor=0.005, tol_ppm=15.0, tol_abs=0.003, max_channels=32,
        )
        P_k = absent["P_k"]  # (M, J, K)
        P_dm = absent["P_diff_mean"]  # (M, J, K)
        chan_w = absent["chan_w"]  # (M, J)
        chan_mz = absent["chan_mz"].double()  # (M, J)
        chan_v = absent["chan_valid"]  # (M, J)

        abs_ungated_mk = -(chan_w[:, :, None] * P_dm).sum(dim=1)  # (M, K), higher = fewer absent peaks
        abs_gated_mk = abs_ungated_mk * expl_max_m[:, None]

        # Strong-ion thresholded disproof: penalize P_k > tau when min rival < 0.5*tau (and center!)
        p_min_j = P_k.amin(dim=-1, keepdim=True)  # (M, J, 1)
        pen02 = F.relu(P_k - torch.maximum(torch.full_like(p_min_j, 0.02), 2.0 * p_min_j))
        pen05 = F.relu(P_k - torch.maximum(torch.full_like(p_min_j, 0.05), 2.0 * p_min_j))
        abs_t02_mk = -((chan_w[:, :, None] * (pen02 - pen02.mean(dim=-1, keepdim=True))).sum(dim=1)) * expl_max_m[:, None]
        abs_t05_mk = -((chan_w[:, :, None] * (pen05 - pen05.mean(dim=-1, keepdim=True))).sum(dim=1)) * expl_max_m[:, None]

        # Pairwise-WL-weighted absent disproof: match chan_mz against top_mz to get pairwise u_abs(m, i, j)
        tol_c = torch.clamp(chan_mz * (15.0 * 1e-6), min=0.003)  # (M, J)
        m_abs = (
            ((top_mz[:, None, :, :] - chan_mz[:, :, None, None]).abs() <= tol_c[:, :, None, None])
            & top_valid[:, None, :, :]
            & chan_v[:, :, None, None]
        )  # (M, J, K, T)
        w_m = torch.where(m_abs, top_p[:, None, :, :], torch.zeros_like(m_abs, dtype=torch.float32))
        u_abs_in = top_u_pair[..., :4].mean(dim=-1)  # (M, K_i, T, K_j)
        # (M, J, K_i, T) x (M, K_i, T, K_j) -> (M, J, K_i, K_j)
        p_u_abs = torch.einsum("mjkt,mktl->mjkl", w_m, u_abs_in)  # (M, J, K_i, K_j)
        # Higher p_u_abs(i, j) means candidate i predicts a unique-to-i-vs-j absent peak -> penalty against i!
        a_abs_wl = (chan_w[:, :, None, None] * (p_u_abs.transpose(2, 3) - p_u_abs)).sum(dim=1)  # (M, K_i, K_j)
        abs_wl_mk = (a_abs_wl.sum(dim=-1) / max(1, K - 1)) * expl_max_m[:, None]  # (M, K)

        # Convert scan-level tensors to numpy for clean multi-polarity & multi-CE reductions
        s_ll = spec_ll.cpu().numpy().astype(np.float64)
        b_ll = bilat_ll.cpu().numpy().astype(np.float64)
        o_all = obs_all_mk.cpu().numpy().astype(np.float64)
        o_05 = obs_f05_mk.cpu().numpy().astype(np.float64)
        o_10 = obs_f10_mk.cpu().numpy().astype(np.float64)
        o_20 = obs_f20_mk.cpu().numpy().astype(np.float64)
        o_w = obs_w_mk.cpu().numpy().astype(np.float64)
        o_wlin = obs_wl_in_mk.cpu().numpy().astype(np.float64)
        o_wlcut = obs_wl_cut_mk.cpu().numpy().astype(np.float64)
        a_ung = abs_ungated_mk.cpu().numpy().astype(np.float64)
        a_gat = abs_gated_mk.cpu().numpy().astype(np.float64)
        a_t02 = abs_t02_mk.cpu().numpy().astype(np.float64)
        a_t05 = abs_t05_mk.cpu().numpy().astype(np.float64)
        a_wl = abs_wl_mk.cpu().numpy().astype(np.float64)
        chg = spec_charge.cpu().numpy()
        ce_v = ce_vals.cpu().numpy()
        ce_k = ce_known.cpu().numpy()
        expl_m_np = expl_max_m.cpu().numpy()

        # Combined observed + absent scan score (zero-parameter physics blend)
        oa_mk = o_w + 3.0 * a_gat  # (M, K)
        wl_oa_mk = o_wlin + 3.0 * a_wl

        # (c) Dual-Polarity Cross-View Complementarity
        pos_m = chg > 0
        neg_m = chg < 0
        has_pos = bool(pos_m.any())
        has_neg = bool(neg_m.any())

        def _pol_combine(mat_mk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            p_vec = mat_mk[pos_m].mean(axis=0) if has_pos else np.zeros(K, dtype=np.float64)
            n_vec = mat_mk[neg_m].mean(axis=0) if has_neg else np.zeros(K, dtype=np.float64)
            if has_pos and has_neg:
                zp = _z_vec(p_vec)
                zn = _z_vec(n_vec)
                bal = 0.5 * (zp + zn)
                agree = 0.5 * (zp + zn) + 0.5 * np.minimum(zp, zn)
            elif has_pos:
                bal = _z_vec(p_vec)
                agree = bal
            elif has_neg:
                bal = _z_vec(n_vec)
                agree = bal
            else:
                bal = np.zeros(K, dtype=np.float64)
                agree = bal
            return p_vec, n_vec, bal, agree

        pol_pos, pol_neg, pol_bal_z, pol_agree = _pol_combine(b_ll - b_ll.mean(axis=1, keepdims=True))
        _, _, pol_oa_bal, pol_oa_agree = _pol_combine(oa_mk)

        # (d) Multi-Energy Breakdown Consistency (Low <25, Mid 25-45, High >45 eV)
        ce_reg_vecs = []
        for lo_e, hi_e in ((0.0, 25.0), (25.0, 45.0), (45.0, 999.0)):
            in_reg = np.array(
                [
                    bool(ce_k[m].any() and ((ce_v[m][ce_k[m]] >= lo_e) & (ce_v[m][ce_k[m]] < hi_e)).any())
                    for m in range(M)
                ],
                dtype=bool,
            )
            if in_reg.any():
                ce_reg_vecs.append(_z_vec(oa_mk[in_reg].mean(axis=0)))
        if len(ce_reg_vecs) >= 2:
            arr_ce = np.stack(ce_reg_vecs, axis=0)
            ce_bal_z = arr_ce.mean(axis=0) + 0.3 * arr_ce.min(axis=0)
        elif len(ce_reg_vecs) == 1:
            ce_bal_z = ce_reg_vecs[0]
        else:
            ce_bal_z = _z_vec(oa_mk.mean(axis=0))

        # (e) Forward-v4.5 differential consensus
        if model_v45 is not None and v45_ll is not None and v45_gain is not None:
            v45_expl_max = v45_expl.amax(dim=1).clamp(0.0, 1.0)
            v45_dg = v45_gain - v45_gain.mean(dim=1, keepdim=True)
            v45_dis = v45_gain.amax(dim=1) - v45_gain.amin(dim=1)
            v45_ow = _pool_scan((v45_pw * (v45_dis / (v45_dis + 1.0)))[:, None] * v45_dg)
            abs45 = build_comparative_absent_tensor(
                v45_tmz, v45_tp, v45_tv, dummy_u, dummy_e, cand_ok, prec_mz,
                absent_per_cand=5, prob_floor=0.005, tol_ppm=15.0, tol_abs=0.003, max_channels=32,
            )
            v45_ag = -(abs45["chan_w"][:, :, None] * abs45["P_diff_mean"]).sum(dim=1) * v45_expl_max[:, None]
            v45_bilat_vec = (v45_ll.sum(dim=0) + 2.0 * v45_ag.sum(dim=0)).cpu().numpy().astype(np.float64)
            v45_oa_vec = (v45_ow.sum(dim=0) + 3.0 * v45_ag.sum(dim=0)).cpu().numpy().astype(np.float64)
            v5_v45_vec = 0.65 * _z_vec(oa_mk.sum(axis=0)) + 0.35 * _z_vec(v45_oa_vec)
        else:
            v45_bilat_vec = np.zeros(K, dtype=np.float64)
            v45_oa_vec = np.zeros(K, dtype=np.float64)
            v5_v45_vec = _z_vec(oa_mk.sum(axis=0))

        vals = {
            "p1_raw_spec_ll": s_ll.sum(axis=0),
            "p1_raw_bilat_ll": b_ll.sum(axis=0),
            "p1_mean_bilat_ll": b_ll.mean(axis=0),
            "p1_obs_cons_all": o_all.sum(axis=0),
            "p1_obs_diff_05": o_05.sum(axis=0),
            "p1_obs_diff_10": o_10.sum(axis=0),
            "p1_obs_diff_20": o_20.sum(axis=0),
            "p1_obs_diff_w": o_w.sum(axis=0),
            "p1_obs_wl_in": o_wlin.sum(axis=0),
            "p1_obs_wl_cut": o_wlcut.sum(axis=0),
            "p1_abs_cons_ungated": a_ung.sum(axis=0),
            "p1_abs_cons_gated": a_gat.sum(axis=0),
            "p1_abs_thresh02_gated": a_t02.sum(axis=0),
            "p1_abs_thresh05_gated": a_t05.sum(axis=0),
            "p1_abs_wl_gated": a_wl.sum(axis=0),
            "p1_diff_obs_abs_gated": oa_mk.sum(axis=0),
            "p1_diff_wl_obs_abs": wl_oa_mk.sum(axis=0),
            "p1_pol_pos_only": pol_pos if has_pos else np.full(K, np.nan),
            "p1_pol_neg_only": pol_neg if has_neg else np.full(K, np.nan),
            "p1_pol_balanced_z": pol_bal_z,
            "p1_pol_agree_min": pol_agree,
            "p1_pol_obs_abs_bal": pol_oa_bal,
            "p1_pol_obs_abs_agree": pol_oa_agree,
            "p1_ce_balanced_z": ce_bal_z,
            "p1_v45_bilat": v45_bilat_vec,
            "p1_v45_obs_abs_gated": v45_oa_vec,
            "p1_v5_v45_cons": v5_v45_vec,
            "p1_expl_max_mean": np.full(K, float(expl_m_np.mean()), dtype=np.float64),
        }
        for nm, arr in vals.items():
            out_cols[nm][rids] = arr
        n_bags += 1

    res_df = top8_df.with_columns([pl.Series(nm, arr, dtype=pl.Float64) for nm, arr in out_cols.items()])
    dt = time.monotonic() - t0
    meta = {
        "panel": panel_name,
        "bags": n_bags,
        "rows": int(top8_df.height),
        "instances": n_inst_total,
        "wall_s": round(dt, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3) if device.type == "cuda" else 0.0,
    }
    print(f"  [Phase 1 {panel_name}] {json.dumps(meta)}", flush=True)
    return res_df, meta


def _summarize_slice(df: pl.DataFrame, owners: pl.DataFrame, mask: np.ndarray, cols: list[str]) -> dict:
    """Compute within-formula Top-8 pairwise AUC & Top-8 MRR across all signals for a query slice."""
    qset = set(owners.filter(pl.Series(mask))["qid"].to_list())
    sub = df.filter(pl.col("qid").is_in(list(qset)))
    out: dict[str, dict] = {}
    for col in cols:
        aucs = []
        mrrs = []
        t1s = []
        for _, grp in sub.group_by("qid", maintain_order=True):
            t = grp["is_true"].to_numpy().astype(bool)
            if not t.any() or t.all():
                continue
            sc = grp[col].to_numpy().astype(np.float64)
            auc = _pairwise_auc(sc, t)
            if auc is None:
                continue
            aucs.append(auc)
            # Standalone Top-8 rank
            order = np.lexsort((grp["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
            t_ord = t[order]
            rk = int(np.flatnonzero(t_ord)[0]) + 1
            mrrs.append(1.0 / rk)
            t1s.append(1.0 if rk == 1 else 0.0)
        out[col] = {
            "n_comp": len(aucs),
            "pair_auc": round(float(np.mean(aucs)), 5) if aucs else float("nan"),
            "top8_mrr": round(float(np.mean(mrrs)), 5) if mrrs else float("nan"),
            "top8_t1": round(float(np.mean(t1s)), 5) if t1s else float("nan"),
        }
    return out


def _eval_phase1_swapguard(sg_r: pl.DataFrame, sg_p: pl.DataFrame, cols: list[str]) -> dict:
    """Compute Top-8 SwapGuard perm_mrr & median_rho between SG_right and SG_perm."""
    out: dict[str, dict] = {}
    for col in cols:
        def _mrr(d: pl.DataFrame) -> float:
            vals = []
            for _, g in d.group_by("qid", maintain_order=True):
                t = g["is_true"].to_numpy().astype(bool)
                if not t.any():
                    vals.append(0.0)
                    continue
                sc = g[col].to_numpy().astype(np.float64)
                order = np.lexsort((g["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
                rk = int(np.flatnonzero(t[order])[0]) + 1
                vals.append(1.0 / rk)
            return float(np.mean(vals)) if vals else 0.0

        j = sg_r.select("qid", "ik14", pl.col(col).alias("sr")).join(
            sg_p.select("qid", "ik14", pl.col(col).alias("sp")), on=["qid", "ik14"], how="inner"
        )
        rhos = []
        for _, g in j.group_by("qid"):
            a = g["sr"].to_numpy()
            b = g["sp"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                r = spearmanr(a[ok], b[ok]).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
        r_mrr = _mrr(sg_r)
        p_mrr = _mrr(sg_p)
        med_rho = float(np.median(rhos)) if rhos else float("nan")
        out[col] = {
            "right_top8_mrr": round(r_mrr, 5),
            "perm_top8_mrr": round(p_mrr, 5),
            "med_rho": round(med_rho, 4),
            "n_rho": len(rhos),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top8-dir", type=Path, default=DATA / "tmp/isodiff_v2_20261203/top8")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/isodiff_v2_20261203/phase1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-v45", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_root = out_dir / "packs"
    workers = compile_cache.pool_size(args.workers)

    if args.pack_only:
        for pname in ("h1", "np500", "w1"):
            t8_df = pl.read_parquet(check_unsealed(args.top8_dir / f"{pname}_top8.parquet"))
            _ensure_packed_panel(pname, t8_df, pack_root, workers)
        print("[Phase 1] Packing complete.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_all = time.monotonic()
    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)

        print(f"[Phase 1] Loading frozen Forward-v5 ({FWD5_CKPT}) on {device}...", flush=True)
        fwd5 = load_forward_v5(check_unsealed(FWD5_CKPT), device)
        ext5 = ForwardV5EvidenceExtractor(fwd5, top_ions=TOP_IONS).to(device).eval()
        fwd45 = None if args.skip_v45 else load_forward_v45(check_unsealed(FWD45_CKPT), device)

        panels_cfg = [
            (
                "h1",
                args.top8_dir / "h1_top8.parquet",
                DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            ),
            (
                "np500",
                args.top8_dir / "np500_top8.parquet",
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            (
                "sg_right",
                args.top8_dir / "sg_right_top8.parquet",
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            (
                "sg_perm",
                args.top8_dir / "sg_perm_top8.parquet",
                DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            (
                "w1",
                args.top8_dir / "w1_top8.parquet",
                DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet",
                DATA / "corpus/spectra_store",
            ),
        ]

        scored_dfs: dict[str, pl.DataFrame] = {}
        panel_meta: dict[str, dict] = {}
        for pname, t8_p, q_p, s_dir in panels_cfg:
            t8_df = pl.read_parquet(check_unsealed(t8_p))
            res_df, meta = _score_panel_phase1(
                pname, t8_df, q_p, s_dir, pack_root, ext5, fwd45, device, workers
            )
            res_df.write_parquet(out_dir / f"{pname}_phase1.parquet")
            scored_dfs[pname] = res_df
            panel_meta[pname] = meta

        eval_cols = [
            "p1_raw_spec_ll",
            "p1_raw_bilat_ll",
            "p1_mean_bilat_ll",
            "p1_obs_cons_all",
            "p1_obs_diff_05",
            "p1_obs_diff_10",
            "p1_obs_diff_20",
            "p1_obs_diff_w",
            "p1_obs_wl_in",
            "p1_obs_wl_cut",
            "p1_abs_cons_ungated",
            "p1_abs_cons_gated",
            "p1_abs_thresh02_gated",
            "p1_abs_thresh05_gated",
            "p1_abs_wl_gated",
            "p1_diff_obs_abs_gated",
            "p1_diff_wl_obs_abs",
            "p1_pol_pos_only",
            "p1_pol_neg_only",
            "p1_pol_balanced_z",
            "p1_pol_agree_min",
            "p1_pol_obs_abs_bal",
            "p1_pol_obs_abs_agree",
            "p1_ce_balanced_z",
            "p1_v45_bilat",
            "p1_v45_obs_abs_gated",
            "p1_v5_v45_cons",
        ]

        w1_o = pl.read_parquet(check_unsealed(args.top8_dir / "w1_owners.parquet"))
        h1_o = pl.read_parquet(check_unsealed(args.top8_dir / "h1_owners.parquet"))
        np_o = pl.read_parquet(check_unsealed(args.top8_dir / "np500_owners.parquet"))

        slices = {
            "w1_all": _summarize_slice(scored_dfs["w1"], w1_o, np.ones(w1_o.height, dtype=bool), eval_cols),
            "w1_envnp": _summarize_slice(scored_dfs["w1"], w1_o, (w1_o["pool"] == "np").to_numpy(), eval_cols),
            "w1_c2": _summarize_slice(scored_dfs["w1"], w1_o, (w1_o["cls"] == "C2").to_numpy(), eval_cols),
            "w1_c3": _summarize_slice(scored_dfs["w1"], w1_o, (w1_o["cls"] == "C3").to_numpy(), eval_cols),
            "w1_c2_dual_pol": _summarize_slice(
                scored_dfs["w1"], w1_o, ((w1_o["cls"] == "C2") & w1_o["dual_polarity"]).to_numpy(), eval_cols
            ),
            "w1_envnp_dual_pol": _summarize_slice(
                scored_dfs["w1"], w1_o, ((w1_o["pool"] == "np") & w1_o["dual_polarity"]).to_numpy(), eval_cols
            ),
            "w1_multi_ce": _summarize_slice(scored_dfs["w1"], w1_o, w1_o["multi_ce"].to_numpy(), eval_cols),
            "h1_all": _summarize_slice(scored_dfs["h1"], h1_o, np.ones(h1_o.height, dtype=bool), eval_cols),
            "np500_all": _summarize_slice(scored_dfs["np500"], np_o, np.ones(np_o.height, dtype=bool), eval_cols),
            "np500_dual_pol": _summarize_slice(scored_dfs["np500"], np_o, np_o["dual_polarity"].to_numpy(), eval_cols),
            "np500_na": _summarize_slice(scored_dfs["np500"], np_o, np_o["has_na"].to_numpy(), eval_cols),
        }
        sg_diag = _eval_phase1_swapguard(scored_dfs["sg_right"], scored_dfs["sg_perm"], eval_cols)

        report = {
            "wall_s": round(time.monotonic() - t_all, 2),
            "usage": scope.report(),
            "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3) if device.type == "cuda" else 0.0,
            "panels": panel_meta,
            "slices": slices,
            "swapguard_top8": sg_diag,
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")

        # Print compact decision summary table
        print("\n=== PHASE 1 ZERO-TRAINING PHYSICS FALSIFIERS SUMMARY (Top-8 Pairwise AUC) ===", flush=True)
        hdr = f"{'Signal':24s} | {'W1':>7s} | {'EnvNP':>7s} | {'C2_DP':>7s} | {'NP_DP':>7s} | {'W1_C3':>7s} | {'H1':>7s} | {'NP500':>7s} | {'NP_Na':>7s} | {'SG_rho':>6s}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for c in eval_cols:
            print(
                f"{c:24s} | "
                f"{slices['w1_all'][c]['pair_auc']:7.4f} | "
                f"{slices['w1_envnp'][c]['pair_auc']:7.4f} | "
                f"{slices['w1_c2_dual_pol'][c]['pair_auc']:7.4f} | "
                f"{slices['np500_dual_pol'][c]['pair_auc']:7.4f} | "
                f"{slices['w1_c3'][c]['pair_auc']:7.4f} | "
                f"{slices['h1_all'][c]['pair_auc']:7.4f} | "
                f"{slices['np500_all'][c]['pair_auc']:7.4f} | "
                f"{slices['np500_na'][c]['pair_auc']:7.4f} | "
                f"{sg_diag[c]['med_rho']:6.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
