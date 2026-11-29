"""Shared-molecule GPU scorer for TreeCross-TTA (`TreeCross-v7b-rag`) across all 5 sealed panels.

Reuses `model.mol` (GraphTower + CountFP) and Triton 2-cut `match_fragments` ONCE per chunk,
skips inactive views per chunk (e.g. NaN-CE views on known-CE chunks; stepped views on
single-CE chunks), and runs full-bag copy-closed Flash v3 RAG (`apply_rag_head`) on every
view for `h1-k128`, `np500-k128`, and `w1`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.device import inference_autocast_dtype
from casmi.inverse.annotate import N_ANN, TOL_ABS, TOL_PPM, annotate, formula_counts, ion_deltas
from casmi.inverse.fragments import N_FRAGMENT_STATS
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.molgraph import MAX_ATOMS
from casmi.spectra import MAX_CE_VALUES
from casmi.treecross.data import ROOT, _scan_energy_features
from casmi.treecross.eval import PackedEvalMols, _load_adduct_deltas
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer
from casmi.treecross.rag import apply_rag_head, assemble_sidecar_for_treecross
from casmi.treecross.tta import (
    TreeCrossViewSpec,
    default_treecross_tta_views,
    encode_treecross_molecules,
    evaluate_treecross_view,
)

CKPT_DEFAULT = Path("runs/treecross/v7b-rag/ema_fixed.pt")
FLASH_ROOT = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars"
FP_ROOT = ROOT / "data/tmp/gemini_20261125/fp_sidecars"
TC_REF_DIR = ROOT / "data/tmp/gemini_20261125/treecross_v7"


def _load_treecross(ckpt_path: Path, device: torch.device) -> TreeCrossFormer:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TreeCrossConfig(**ck["model_config"])
    model = TreeCrossFormer(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _tc_view_is_noop(view: TreeCrossViewSpec, has_nan_ce: bool, has_stepped_ce: bool) -> bool:
    if view.name == "stock":
        return False
    if view.grass_mode == "none" and not view.veto_dead_scans:
        if view.ce_mode == "fill_nan" and not has_nan_ce:
            return True
        if view.ce_mode in ("step_idx", "step_nan") and not has_stepped_ce:
            return True
    return False


@torch.no_grad()
def score_panel_treecross_tta(
    panel: str,
    model: TreeCrossFormer,
    queries_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    fp_sidecar_dir: Path,
    device: torch.device,
    out_dir: Path,
    view_specs: list[TreeCrossViewSpec],
    *,
    id_col: str = "bag_id",
    row_col: str = "row",
    chunk_cands: int = 64,
    batch_queries: int = 8,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    library_sidecar: LibrarySidecar | None = None,
    stock_ref_path: Path | None = None,
    limit_chunks: int = 0,
) -> dict:
    """Run shared-molecule multi-view TreeCross-TTA (+ optional full-bag RAG) on one panel."""
    t0 = time.perf_counter()
    cfg = model.cfg
    P = max(cfg.p_max, int(eval_p_max))
    S = max(cfg.s_max, int(eval_s_max))
    A = max(cfg.a_max, 96)
    use_rag = bool(library_sidecar is not None and model.lib_readout is not None)
    mols = PackedEvalMols(packed_dir, fp_sidecar_dir)
    add_deltas = _load_adduct_deltas(None)

    sp_off = np.load(spectra_dir / "off.npy", mmap_mode="r")
    sp_mz = np.load(spectra_dir / "mz.npy", mmap_mode="r")
    sp_w = np.load(spectra_dir / "w.npy", mmap_mode="r")
    sp_pmz = np.load(spectra_dir / "precursor_mz.npy", mmap_mode="r")
    sp_add = np.load(spectra_dir / "adduct_id.npy", mmap_mode="r")
    sp_ce = np.load(spectra_dir / "ce.npy", mmap_mode="r")
    sp_chg = np.load(spectra_dir / "charge.npy", mmap_mode="r") if (spectra_dir / "charge.npy").exists() else None

    if device.type == "cuda":
        from casmi.kernels.fragment_match import log1p_table, match_fragments

        log1p_t = log1p_table(device)
    else:
        log1p_t = None

    q_map = {row[id_col]: row["spectra"] for row in queries_df.select(id_col, "spectra").iter_rows(named=True)}
    cands_with_idx = cands_df.with_row_index("_out_idx")
    if "formula" not in cands_with_idx.columns:
        cands_with_idx = cands_with_idx.with_columns(pl.lit("").alias("formula"))

    groups = cands_with_idx.group_by([id_col, "formula"], maintain_order=True).agg(pl.col("_out_idx"), pl.col(row_col))
    g_qids = groups[id_col].to_list()
    g_forms = groups["formula"].to_list()
    g_oidx = groups["_out_idx"].to_list()
    g_rows = groups[row_col].to_list()
    f_vecs = formula_counts(g_forms)

    eff_c = max(16, chunk_cands)
    work_items: list[tuple[int, np.ndarray, np.ndarray]] = []
    for gi in range(len(g_qids)):
        oi = np.asarray(g_oidx[gi], dtype=np.int64)
        rw = np.asarray(g_rows[gi], dtype=np.int64)
        for c0 in range(0, len(oi), eff_c):
            work_items.append((gi, oi[c0 : c0 + eff_c], rw[c0 : c0 + eff_c]))
    if len(work_items) > batch_queries:
        work_items.sort(key=lambda item: int(item[2].min()) if len(item[2]) > 0 else 0)

    chunks_all = [work_items[w0 : w0 + batch_queries] for w0 in range(0, len(work_items), batch_queries)]
    n_chunks_total = len(chunks_all)
    if limit_chunks > 0:
        chunks_all = chunks_all[:limit_chunks]
    n_chunks = len(chunks_all)

    vnames = [v.name for v in view_specs]
    n_rows = cands_df.height
    scores_by_v = {vn: np.full(n_rows, np.nan, dtype=np.float32) for vn in vnames}
    bi_by_v = {vn: np.full(n_rows, np.nan, dtype=np.float32) for vn in vnames}
    # For RAG, compute `apply_rag_head` incrementally OR cache `h_base` in fp16 for ALL views?
    # Note: for W1 (340k rows), 16 views * 340k * 256 * 2B = 2.78 GiB if all kept simultaneously.
    # Instead, let's check memory: for h1/np500 (<65k rows) it's <500 MB; for W1 we can keep fp16
    # only for views that actually differ or flush RAG per view? Actually, `h_base` is per-chunk
    # and we need full bags for RAG! Wait: 340k * 256 * 2B = 174 MB per view -> 10 unique views = 1.7 GB!
    # Even leaner: store h_base on disk memmap or only keep compact production+key RAG views (or all 12 = 2.0 GB)!
    h_by_v: dict[str, np.ndarray] = (
        {vn: np.zeros((n_rows, cfg.d_cross), dtype=np.float16) for vn in vnames} if use_rag else {}
    )
    bag_peaks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _prep_chunk(chunk: list[tuple[int, np.ndarray, np.ndarray]]):
        B_q = len(chunk)
        C = max(len(x[1]) for x in chunk)
        all_rows = np.unique(np.concatenate([x[2] for x in chunk]))
        r2m = {int(r): i for i, r in enumerate(all_rows.tolist())}
        mol_pack = mols.gather_molecules(all_rows, a_max=A, max_cuts=2)

        cand_mol = np.zeros((B_q, C), dtype=np.int64)
        cand_valid = np.zeros((B_q, C), dtype=np.bool_)
        peak_sid_np = np.full((B_q, P), -1, dtype=np.int64)
        peak_lpos_np = np.full((B_q, P), -1, dtype=np.int64)
        mz = np.zeros((B_q, P), dtype=np.float64)
        pmz = np.zeros((B_q, P), dtype=np.float32)
        w = np.zeros((B_q, P), dtype=np.float32)
        peak_valid = np.zeros((B_q, P), dtype=np.bool_)
        scan_idx = np.zeros((B_q, P), dtype=np.int64)
        adduct = np.zeros((B_q, P), dtype=np.int64)
        polarity = np.zeros((B_q, P), dtype=np.int64)
        ce = np.full((B_q, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
        ann = np.zeros((B_q, P, N_ANN), dtype=np.int16)

        s_valid = np.zeros((B_q, S), dtype=np.bool_)
        s_add = np.zeros((B_q, S), dtype=np.int64)
        s_pol = np.zeros((B_q, S), dtype=np.int64)
        s_ce = np.full((B_q, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_energy = np.zeros((B_q, S, 4), dtype=np.float32)
        s_deltas = np.full((B_q, S, 2), np.nan, dtype=np.float64)

        for bi, (gi, _oi, rw) in enumerate(chunk):
            nc = len(rw)
            cand_mol[bi, :nc] = [r2m[int(r)] for r in rw.tolist()]
            cand_valid[bi, :nc] = True
            sids = list(q_map.get(g_qids[gi], ()))
            if len(sids) > 1:
                def _sk(s_id: int) -> tuple[int, int, float, int, int]:
                    chg_x = int(sp_chg[s_id]) if sp_chg is not None else 1
                    pol_x = 1 if chg_x > 0 else (0 if chg_x < 0 else 2)
                    ce_v = sp_ce[s_id]
                    ce_arr = np.atleast_1d(np.asarray(ce_v, dtype=np.float64))
                    fin = ce_arr[np.isfinite(ce_arr)]
                    n_pk = int(sp_off[s_id + 1] - sp_off[s_id])
                    return (pol_x, int(sp_add[s_id]), float(fin.mean()) if len(fin) else -1.0, -n_pk, int(s_id))

                sids = sorted(sids, key=_sk)
            if len(sids) > S:
                pick = np.linspace(0, len(sids) - 1, S).round().astype(np.int64)
                sids = [sids[int(k)] for k in pick]
            n_sc = len(sids)
            if n_sc == 0:
                continue
            p_cur = 0
            fvec = f_vecs[gi]
            for s_i, sid in enumerate(sids):
                lo, hi = int(sp_off[sid]), int(sp_off[sid + 1])
                if hi <= lo:
                    continue
                p_mz = np.asarray(sp_mz[lo:hi], dtype=np.float64)
                p_w = np.maximum(np.asarray(sp_w[lo:hi], dtype=np.float32), 0.0)
                lpos = np.arange(hi - lo, dtype=np.int64)
                if float(p_w.sum()) <= 0:
                    continue
                rem_scans = max(1, n_sc - s_i)
                quota_i = (P - p_cur) // rem_scans if s_i < n_sc - 1 else (P - p_cur)
                take = min(len(p_w), quota_i)
                if len(p_w) > take:
                    sel = np.argpartition(p_w, -take)[-take:]
                    sel.sort()
                    p_mz, p_w, lpos = p_mz[sel], p_w[sel], lpos[sel]
                n_take = len(p_w)
                if n_take == 0 or p_cur + n_take > P:
                    continue
                p_w = p_w / max(float(p_w.sum()), 1e-8)

                pmz_s = float(sp_pmz[sid])
                add_s = int(sp_add[sid])
                chg_s = int(sp_chg[sid]) if sp_chg is not None else 1
                pol_s = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
                ce_raw = sp_ce[sid]
                ce_s = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
                if np.ndim(ce_raw) == 0:
                    ce_s[0] = float(ce_raw)
                else:
                    l_c = min(len(ce_raw), MAX_CE_VALUES)
                    ce_s[:l_c] = ce_raw[:l_c]

                dlt = add_deltas[add_s] if 0 <= add_s < len(add_deltas) else ion_deltas(chg_s if chg_s != 0 else 1, np.nan)
                s_valid[bi, s_i] = True
                s_add[bi, s_i] = max(add_s, 0)
                s_pol[bi, s_i] = pol_s
                s_ce[bi, s_i] = ce_s
                s_energy[bi, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)
                s_deltas[bi, s_i] = dlt

                sl = slice(p_cur, p_cur + n_take)
                mz[bi, sl] = p_mz
                pmz[bi, sl] = pmz_s
                w[bi, sl] = p_w
                peak_valid[bi, sl] = True
                scan_idx[bi, sl] = s_i
                adduct[bi, sl] = max(add_s, 0)
                polarity[bi, sl] = pol_s
                ce[bi, sl] = ce_s
                peak_sid_np[bi, sl] = int(sid)
                peak_lpos_np[bi, sl] = lpos
                if fvec.sum() > 0:
                    ann_sub = np.zeros((n_take, N_ANN), dtype=np.int16)
                    annotate(fvec, p_mz, dlt, ann_sub)
                    ann[bi, sl] = ann_sub
                p_cur += n_take

        return (
            chunk, B_q, C, mol_pack, cand_mol, cand_valid, peak_sid_np, peak_lpos_np,
            mz, pmz, w, peak_valid, scan_idx, adduct, polarity, ce, ann,
            s_valid, s_add, s_pol, s_ce, s_energy, s_deltas,
        )

    def _iter_prepared():
        if device.type != "cuda" or n_chunks < 8:
            for ch in chunks_all:
                yield _prep_chunk(ch)
            return
        with ThreadPoolExecutor(max_workers=1) as ex:
            q_futs: deque = deque()
            it = iter(chunks_all)
            for _ in range(min(2, n_chunks)):
                q_futs.append(ex.submit(_prep_chunk, next(it)))
            while q_futs:
                res = q_futs.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q_futs.append(ex.submit(_prep_chunk, nxt))
                yield res

    amp_dt = inference_autocast_dtype(device, fp32=False)
    print(f"[TreeCross-TTA] {panel}: {n_chunks}/{n_chunks_total} chunks, {len(vnames)} views, use_rag={use_rag}", flush=True)

    mol_s = 0.0
    view_s: dict[str, float] = {vn: 0.0 for vn in vnames}
    view_runs: dict[str, int] = {vn: 0 for vn in vnames}
    warm_start = min(3, n_chunks)

    for ch_i, (
        chunk, B_q, C, mol_pack, cand_mol, cand_valid, peak_sid_np, peak_lpos_np,
        mz, pmz, w, peak_valid, scan_idx, adduct, polarity, ce, ann,
        s_valid, s_add, s_pol, s_ce, s_energy, s_deltas,
    ) in enumerate(_iter_prepared()):
        if use_rag:
            for bi, (gi, _oi, _rw) in enumerate(chunk):
                qid_k = int(g_qids[gi])
                if qid_k not in bag_peaks:
                    bag_peaks[qid_k] = (
                        peak_sid_np[bi].copy(),
                        peak_lpos_np[bi].copy(),
                        w[bi].copy(),
                        peak_valid[bi].copy(),
                    )

        batch = {
            "n_mols": mol_pack["n_mols"],
            "cand_mol": torch.from_numpy(cand_mol).to(device),
            "cand_valid": torch.from_numpy(cand_valid).to(device),
            "mz": torch.from_numpy(mz).to(device),
            "pmz": torch.from_numpy(pmz).to(device),
            "w": torch.from_numpy(w).to(device),
            "peak_valid": torch.from_numpy(peak_valid).to(device),
            "scan_idx": torch.from_numpy(scan_idx).to(device),
            "adduct": torch.from_numpy(adduct).to(device),
            "polarity": torch.from_numpy(polarity).to(device),
            "ce": torch.from_numpy(ce).to(device),
            "ann": torch.from_numpy(ann).to(device),
            "s_valid": torch.from_numpy(s_valid).to(device),
            "s_add": torch.from_numpy(s_add).to(device),
            "s_pol": torch.from_numpy(s_pol).to(device),
            "s_ce": torch.from_numpy(s_ce).to(device),
            "s_energy": torch.from_numpy(s_energy).to(device),
            "mol_n_frags": torch.from_numpy(mol_pack["f_len"].astype(np.float32)).to(device),
            **{
                k: torch.from_numpy(mol_pack[k]).to(device)
                for k in (
                    "fp_idx", "fp_val", "fp_row", "g_feat", "g_kind", "g_mol",
                    "g_bond_pos", "g_bond", "g_mol_tok", "g_tok", "g_len", "mol_bond_adj",
                )
            },
        }

        frag_code = torch.zeros((B_q, C, P), dtype=torch.uint8, device=device)
        frag_stat = torch.zeros((B_q, C, P, N_FRAGMENT_STATS), dtype=torch.float32, device=device)
        frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool, device=device)
        if device.type == "cuda" and mol_pack["f_len"].sum() > 0:
            f_start_t = torch.from_numpy(mol_pack["f_start"]).to(device)
            f_len_t = torch.from_numpy(mol_pack["f_len"]).to(device)
            f_hi_off_t = torch.from_numpy(mol_pack["f_hi_off"]).to(device)
            f_lo_t = torch.from_numpy(mol_pack["f_lo"]).to(device)
            f_hi_t = torch.from_numpy(mol_pack["f_hi"]).to(device)
            f_cuts_t = torch.from_numpy(mol_pack["f_cuts"]).to(device)
            f_masses_t = torch.from_numpy(mol_pack["f_masses"]).to(device)
            s_deltas_t = torch.from_numpy(s_deltas).to(device)
            s_ok = batch["s_valid"] & (~torch.isnan(s_deltas_t[..., 0]))
            for s_i in range(S):
                active_b = torch.nonzero(s_ok[:, s_i], as_tuple=False).squeeze(-1)
                if active_b.numel() == 0:
                    continue
                is_s = batch["peak_valid"][active_b] & (batch["scan_idx"][active_b] == s_i)
                if not is_s.any():
                    continue
                Ba = active_b.numel()
                q_mz = torch.where(is_s, batch["mz"][active_b], torch.full_like(batch["mz"][active_b], -1e9)).contiguous()
                n_q = torch.full((Ba,), P, dtype=torch.int32, device=device)
                deltas_s = s_deltas_t[active_b, s_i].contiguous()
                pair_bc = torch.nonzero(batch["cand_valid"][active_b], as_tuple=False)
                if pair_bc.numel() == 0:
                    continue
                p_b, p_c = pair_bc[:, 0], pair_bc[:, 1]
                p_mol = batch["cand_mol"][active_b[p_b], p_c].to(torch.int32)
                p_spec = p_b.to(torch.int32)
                p_dest = torch.arange(len(p_b), dtype=torch.int32, device=device)
                o_code = torch.zeros((len(p_b), P), dtype=torch.uint8, device=device)
                o_atoms = torch.zeros((len(p_b), P, MAX_ATOMS), dtype=torch.uint8, device=device)
                o_stat = torch.zeros((len(p_b), P, N_FRAGMENT_STATS), dtype=torch.float32, device=device)
                match_fragments(
                    p_mol, p_spec, p_dest, f_start_t, f_len_t, f_start_t, f_hi_off_t,
                    f_masses_t, f_cuts_t, f_lo_t, f_hi_t, q_mz, n_q, deltas_s, log1p_t,
                    o_code, o_atoms, o_stat, TOL_PPM, TOL_ABS,
                )
                b_glob = active_b[p_b]
                m_s = is_s[p_b]
                frag_code[b_glob, p_c] = torch.where(m_s, o_code, frag_code[b_glob, p_c])
                frag_stat[b_glob, p_c] = torch.where(m_s[..., None], o_stat, frag_stat[b_glob, p_c])
                frag_atoms[b_glob, p_c] = torch.where(m_s[..., None], o_atoms[..., :A].bool(), frag_atoms[b_glob, p_c])

        batch["frag_code"] = frag_code
        batch["frag_stat"] = frag_stat
        batch["frag_atoms"] = frag_atoms

        n_ce_s = torch.isfinite(batch["s_ce"]).sum(dim=-1)
        has_nan_ce = bool(((n_ce_s == 0) & batch["s_valid"]).any().item())
        has_stepped_ce = bool(((n_ce_s >= 2) & batch["s_valid"]).any().item())

        with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda" and amp_dt is not None)):
            if device.type == "cuda" and ch_i >= warm_start:
                torch.cuda.synchronize()
            tm0 = time.perf_counter()
            mcache = encode_treecross_molecules(model, batch)
            if device.type == "cuda" and ch_i >= warm_start:
                torch.cuda.synchronize()
            if ch_i >= warm_start:
                mol_s += time.perf_counter() - tm0

            chunk_res: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
            for vs in view_specs:
                if _tc_view_is_noop(vs, has_nan_ce, has_stepped_ce):
                    chunk_res[vs.name] = chunk_res["stock"]
                    continue
                tv0 = time.perf_counter()
                sc, bi_t, hb = evaluate_treecross_view(model, mcache, batch, vs, return_h=use_rag)
                sc_np = sc.float().cpu().numpy()
                bi_np = bi_t.float().cpu().numpy()
                hb_np = hb.to(torch.float16).cpu().numpy() if (use_rag and hb is not None) else None
                if ch_i >= warm_start:
                    view_s[vs.name] += time.perf_counter() - tv0
                    view_runs[vs.name] += 1
                chunk_res[vs.name] = (sc_np, bi_np, hb_np)

        for bi, (_gi, oi, _rw) in enumerate(chunk):
            ln = len(oi)
            for vn, (sc_np, bi_np, hb_np) in chunk_res.items():
                scores_by_v[vn][oi] = sc_np[bi, :ln]
                bi_by_v[vn][oi] = bi_np[bi, :ln]
                if use_rag and hb_np is not None:
                    h_by_v[vn][oi] = hb_np[bi, :ln]

        if (ch_i + 1) % 100 == 0 or (ch_i + 1) == n_chunks:
            print(f"  [{panel}] chunk {ch_i+1}/{n_chunks} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Full-bag copy-closed Flash v3 RAG pass across ALL views reusing assembled LibraryEvidence ONCE per bag batch!
    rag_by_v: dict[str, np.ndarray] = {}
    if use_rag and library_sidecar is not None:
        rag_by_v = {vn: np.full(n_rows, np.nan, dtype=np.float32) for vn in vnames}
        b_all = cands_df[id_col].to_numpy().astype(np.int64)
        r_all = cands_df[row_col].to_numpy().astype(np.int64)
        f_list = cands_df["formula"].fill_null("").to_list() if "formula" in cands_df.columns else [""] * n_rows
        f2i: dict[str, int] = {}
        f_all = np.empty(len(f_list), dtype=np.int64)
        for i, fv in enumerate(f_list):
            v_id = f2i.get(fv)
            if v_id is None:
                v_id = len(f2i)
                f2i[fv] = v_id
            f_all[i] = v_id
        ord_b = np.argsort(b_all, kind="mergesort")
        b_s = b_all[ord_b]
        st = np.flatnonzero(np.r_[True, np.diff(b_s) != 0])
        en = np.r_[st[1:], len(b_s)]
        bag_groups = [(int(b_s[s_i]), ord_b[s_i:e_i]) for s_i, e_i in zip(st.tolist(), en.tolist(), strict=True) if int(b_s[s_i]) in bag_peaks]

        rag_bs = 16
        for g0 in range(0, len(bag_groups), rag_bs):
            sub_g = bag_groups[g0 : g0 + rag_bs]
            B = len(sub_g)
            C_b = max(len(idx) for _, idx in sub_g)
            bag_ids_np = np.full((B,), -1, dtype=np.int64)
            cand_rows_np = np.full((B, C_b), -1, dtype=np.int64)
            cand_valid_np = np.zeros((B, C_b), dtype=bool)
            fid_np = np.full((B, C_b), -1, dtype=np.int64)
            p_sid_np = np.full((B, P), -1, dtype=np.int64)
            p_lpos_np = np.full((B, P), -1, dtype=np.int64)
            p_w_np = np.zeros((B, P), dtype=np.float32)
            p_val_np = np.zeros((B, P), dtype=bool)
            for j, (bid, idx) in enumerate(sub_g):
                nc = len(idx)
                bag_ids_np[j] = bid
                cand_rows_np[j, :nc] = r_all[idx]
                cand_valid_np[j, :nc] = True
                fid_np[j, :nc] = f_all[idx]
                psid, plp, pw, pv = bag_peaks[bid]
                p_sid_np[j] = psid
                p_lpos_np[j] = plp
                p_w_np[j] = pw
                p_val_np[j] = pv

            lib_ev = assemble_sidecar_for_treecross(library_sidecar, bag_ids_np, cand_rows_np, p_sid_np, p_lpos_np, p_val_np)
            lib_ev = move_library(lib_ev, device)
            pv_t = torch.from_numpy(p_val_np).to(device)
            cv_t = torch.from_numpy(cand_valid_np).to(device)
            pw_t = torch.from_numpy(p_w_np).to(device)
            fid_t = torch.from_numpy(fid_np).to(device)

            # Reuse `lib_ev` ONCE across ALL views!
            for vn in vnames:
                h_np = np.zeros((B, C_b, cfg.d_cross), dtype=np.float16)
                for j, (_bid, idx) in enumerate(sub_g):
                    h_np[j, : len(idx)] = h_by_v[vn][idx]
                h_t = torch.from_numpy(h_np).to(device=device, dtype=torch.float32)
                with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda" and amp_dt is not None)):
                    rag_sc, _ = apply_rag_head(model, h_t, lib_ev, pv_t, cv_t, pw_t, fid_t)
                rag_np = rag_sc.float().cpu().numpy()
                for j, (_bid, idx) in enumerate(sub_g):
                    rag_by_v[vn][idx] = rag_np[j, : len(idx)]

        h_by_v.clear()

    # Check exact stock parity vs archived TreeCross-v7b parquet!
    parity = {}
    if stock_ref_path is not None and stock_ref_path.exists():
        ref_cols = [id_col, "ik14", "tc_score"] + (["tc_rag_score"] if use_rag else [])
        ref_df = pl.read_parquet(stock_ref_path, columns=[c for c in ref_cols if c in pl.read_parquet_schema(stock_ref_path)])
        cur = cands_df.select(id_col, "ik14").with_columns(cur_s=pl.Series(scores_by_v["stock"]))
        if use_rag:
            cur = cur.with_columns(cur_r=pl.Series(rag_by_v["stock"]))
        # Match unique (id_col, ik14) rows cleanly
        j = cur.filter(pl.col("cur_s").is_finite()).join(ref_df.unique(subset=[id_col, "ik14"]), on=[id_col, "ik14"], how="inner")
        if j.height > 0:
            ds = np.abs(j["cur_s"].to_numpy() - j["tc_score"].to_numpy())
            parity["norag_med_diff"] = float(np.median(ds))
            parity["norag_max_diff"] = float(np.max(ds))
            if use_rag and "tc_rag_score" in j.columns:
                dr = np.abs(j["cur_r"].to_numpy() - j["tc_rag_score"].to_numpy())
                parity["rag_med_diff"] = float(np.median(dr))
                parity["rag_max_diff"] = float(np.max(dr))

    out_dir.mkdir(parents=True, exist_ok=True)
    key_cols = [c for c in ("bag_id", "qid", "ik14", "formula", "is_true") if c in cands_df.columns]
    cols = [cands_df[c] for c in key_cols]
    for vn in vnames:
        cols.append(pl.Series(f"s_{vn}", scores_by_v[vn]))
        if use_rag:
            cols.append(pl.Series(f"rag_{vn}", rag_by_v[vn]))
    tag = panel if limit_chunks == 0 else f"{panel}_prof{limit_chunks}"
    out_pq = out_dir / f"{tag}.parquet"
    pl.DataFrame(cols).write_parquet(out_pq)

    wall_s = time.perf_counter() - t0
    warm_ch = max(1, n_chunks - warm_start)
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    meta = {
        "panel": panel,
        "tag": tag,
        "n_chunks_run": n_chunks,
        "n_chunks_total": n_chunks_total,
        "views": vnames,
        "use_rag": use_rag,
        "wall_s": round(wall_s, 2),
        "ms_mol_warm": round(1000.0 * mol_s / warm_ch, 2),
        "ms_per_view_warm": {vn: round(1000.0 * view_s[vn] / max(1, view_runs[vn]), 2) for vn in vnames if view_runs[vn] > 0},
        "peak_vram_gib": round(peak_vram, 3),
        "stock_parity": parity,
        "output": str(out_pq),
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TreeCross-TTA] {tag} done in {wall_s:.1f}s | mol={meta['ms_mol_warm']}ms/ch | parity={parity}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    ap.add_argument("--panels", nargs="+", default=["h1-k128", "np500-k128", "np500-table", "np500-table_perm"])
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("data/tmp/e2e_tta_20261129/treecross"))
    ap.add_argument("--eval-s-max", type=int, default=8)
    ap.add_argument("--eval-p-max", type=int, default=128)
    ap.add_argument("--limit-chunks", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_treecross(args.ckpt, device)
    all_v = {v.name: v for v in default_treecross_tta_views()}
    if args.views:
        view_specs = [all_v[n] for n in args.views]
        if not any(v.name == "stock" for v in view_specs):
            view_specs.insert(0, all_v["stock"])
    else:
        view_specs = list(default_treecross_tta_views())

    results = []
    for panel in args.panels:
        if panel == "h1-k128":
            h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
            h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
            b_df = pl.read_parquet(h1_in / "bags.parquet")
            c_df = pl.read_parquet(h1_in / "lists_s3.parquet")
            if "formula" not in c_df.columns:
                h1_f = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
                c_df = c_df.join(h1_f.cast({"qid": c_df.schema["qid"], "row": c_df.schema["row"]}), on=["qid", "row"], how="left")
            lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
            lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
            p_ids = lbl_b["bag_id"].implode()
            b_df = b_df.filter(pl.col("bag_id").is_in(p_ids))
            c_df = c_df.filter(pl.col("bag_id").is_in(p_ids)).join(lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
            lib = LibrarySidecar.open(FLASH_ROOT / "h1-k128-r25", h1_in, h1_in / "read-table/spectra", h1_in / "read-table/packed", donor_readout=True, flash_analog=True)
            res = score_panel_treecross_tta(
                panel, model, b_df, c_df, h1_in / "read-table/spectra", h1_in / "read-table/packed", FP_ROOT / "h1-k128",
                device, args.out_dir, view_specs, id_col="bag_id", eval_s_max=args.eval_s_max, eval_p_max=args.eval_p_max,
                library_sidecar=lib, stock_ref_path=TC_REF_DIR / "gate_v7b/h1_k128.parquet", limit_chunks=args.limit_chunks,
            )
        elif panel == "np500-k128":
            np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
            np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
            b_df = pl.read_parquet(np_in / "bags.parquet")
            c_df = pl.read_parquet(np_in / "lists_s3.parquet")
            lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
            lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
            p_ids = lbl_b["bag_id"].implode()
            b_df = b_df.filter(pl.col("bag_id").is_in(p_ids))
            c_df = c_df.filter(pl.col("bag_id").is_in(p_ids)).join(lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
            lib = LibrarySidecar.open(FLASH_ROOT / "np500-k128-r25", np_in, np_in / "read-table/spectra", np_in / "read-table/packed", donor_readout=True, flash_analog=True)
            res = score_panel_treecross_tta(
                panel, model, b_df, c_df, np_in / "read-table/spectra", np_in / "read-table/packed", FP_ROOT / "np500",
                device, args.out_dir, view_specs, id_col="bag_id", eval_s_max=args.eval_s_max, eval_p_max=args.eval_p_max,
                library_sidecar=lib, stock_ref_path=TC_REF_DIR / "gate_v7b/np500_k128.parquet", limit_chunks=args.limit_chunks,
            )
        elif panel in ("np500-table", "np500-table_perm"):
            sub = "table" if panel == "np500-table" else "table_perm"
            tdir = ROOT / "data/tmp/verifier_20261122/np500" / sub
            b_df = pl.read_parquet(tdir / "queries.parquet")
            tbl = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
            prop = pl.read_parquet(tdir / "scores/kin2.parquet", columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
            c_df = (
                tbl.join(prop, on=["qid", "ik14"], how="left")
                .with_columns(pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9))
                .with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("qid").alias("_rk"))
                .filter((pl.col("_rk") <= 64) & pl.col("ok"))
                .sort(["qid", "_rk", "ik14"])
            )
            ref_name = "np500_table_k64.parquet" if sub == "table" else "np500_table_perm_k64.parquet"
            res = score_panel_treecross_tta(
                panel, model, b_df, c_df, tdir / "spectra", tdir / "packed", FP_ROOT / "np500",
                device, args.out_dir, view_specs, id_col="qid", eval_s_max=args.eval_s_max, eval_p_max=args.eval_p_max,
                library_sidecar=None, stock_ref_path=TC_REF_DIR / "gate_v7b" / ref_name, limit_chunks=args.limit_chunks,
            )
        elif panel == "w1":
            w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
            w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
            b_df = pl.read_parquet(w1_in / "bags.parquet")
            c_df = pl.read_parquet(w1_in / "lists_s3.parquet")
            if "formula" not in c_df.columns:
                rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
                c_df = c_df.join(rt_f.cast({"qid": c_df.schema["qid"], "row": c_df.schema["row"]}), on=["qid", "row"], how="left")
            lib = LibrarySidecar.open(FLASH_ROOT / "w1-r25", w1_in, w1_pk / "spectra", w1_pk / "packed", donor_readout=True, flash_analog=True)
            res = score_panel_treecross_tta(
                panel, model, b_df, c_df, w1_pk / "spectra", w1_pk / "packed", FP_ROOT / "w1",
                device, args.out_dir, view_specs, id_col="bag_id", eval_s_max=args.eval_s_max, eval_p_max=args.eval_p_max,
                library_sidecar=lib, stock_ref_path=TC_REF_DIR / "gate_v7b_w1/w1.parquet", limit_chunks=args.limit_chunks,
            )
        else:
            raise ValueError(f"unknown panel {panel!r}")
        results.append(res)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(json.dumps({"results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
