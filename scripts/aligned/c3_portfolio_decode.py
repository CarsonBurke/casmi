"""Phase 2A Zero-Shot Multi-Prompt DB-Seed + Measured-Analog C3 Portfolio Decoder (512 draws = 8 x 64).

Tests whether breaking single-prompt draw saturation and feeding top-4 E2E-v5 / writer DB decoys (with guarded
`v4-mle` simulated fragment peaks -> exact ModiFinder `p_analog` + rank-calibrated `c_feat`) alongside measured
`clean_lib` analogs lifts C3 de novo reach@25/@100/@512 and canonical C3 MRR@25 at the exact same 512-draw budget.

8 portfolio slices per query (64 draws each, total 512 draws):
  0 (T=1.00): clean_lib top-4 [L1, L2, L3, L4]         (baseline single-prompt arm)
  1 (T=1.15): clean_lib top-4 [L1, L2, L3, L4]         (diversity / anti-collapse)
  2 (T=1.00): focused DB seed #1 [DB1, L1, L2, L3]
  3 (T=1.00): focused DB seed #2 [DB2, L1, L2, L3]
  4 (T=1.00): focused DB seed #3 [DB3, L1, L2, L3]
  5 (T=1.00): focused DB seed #4 [DB4, L1, L2, L3]
  6 (T=1.00): pure DB seeds [DB1, DB2, DB3, DB4]
  7 (T=1.15): blind (k=0, novel out-of-family scaffolds)

Emits `<panel>_w0p00.npz` (with extra `slice_id` and `seed_ik14`) + `<panel>_meta.parquet` directly compatible with
`scripts/aligned/stage1_guided_eval.py` and `stage1_guided_decode.py --rescore-dir`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import (  # noqa: E402
    N_CARRIERS,
    AnalogStore,
    calc_carrier_cos,
    fill_decoy_absent,
    fill_peak_analog,
)
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates, _cuda  # noqa: E402
from casmi.aligned.synth import (  # noqa: E402
    AS_DOMAIN,
    AS_LIB,
    DATABASE,
    DB_TO_ROW,
    TOP_ITEMS,
    Conditions,
    Gathered,
    GraphRecords,
    adduct_lines,
    fit_shape,
    precursor_mz,
)
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import ABSENT, c_feat_dim, context_len, evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_MASSES  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from casmi.forward.train import TrainConfig, make_collator  # noqa: E402
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, SpectrumStore  # noqa: E402
from casmi.structure.graph import graph_cache  # noqa: E402
from scripts.aligned.build_synth_v4_clean import (  # noqa: E402
    DEFAULT_CKPT as DEFAULT_TEACHER_CKPT,
    KineticPackedRecords,
    KineticSimShape,
    KineticSimulation,
    load_v4_teacher,
)
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    CHUNK,
    ENCODE,
    _load_analog_list,
    _load_clean_z,
    _load_np500,
)

DEFAULT_RUN = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v3_synth"
DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG_STORE = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_NP500_DB = ROOT / "data/tmp/writer_analog_20261124/eval/analog_v3_synth/analog_mixed/np500_db.parquet"
DEFAULT_NP500_E2E = ROOT / "data/tmp/gemini_20261125/e2e_v5/np500-table-k64.parquet"
DEFAULT_NP500_CANDS = ROOT / "data/tmp/writer_lossless_20261123/cands/np500_db"
DEFAULT_CLEANZ_DB = ROOT / "data/tmp/writer_analog_20261124/eval/analog_v3_synth/analog_mixed/clean_z.parquet"

PRESETS: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[str, ...]]] = {
    "v1": (
        ("lib_t100", "lib_t115", "db1_lib", "db2_lib", "db3_lib", "db4_lib", "db_all4", "blind_t115"),
        (1.00, 1.15, 1.00, 1.00, 1.00, 1.00, 1.00, 1.15),
        ("lib", "lib", "db1", "db2", "db3", "db4", "db_all4", "blind"),
    ),
    "v2": (
        ("lib_t100_a", "lib_t100_b", "lib_t100_c", "db1_lib", "db2_lib", "db3_lib", "db4_lib", "db_all4"),
        (1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00),
        ("lib", "lib", "lib", "db1", "db2", "db3", "db4", "db_all4"),
    ),
}
SLICE_NAMES, SLICE_TEMPS, SLICE_KINDS = PRESETS["v1"]


def _select_top4_db_seeds(panel: str, qids: np.ndarray, truth_keys: list[str],
                          db_path: Path, e2e_path: Path | None, score_col: str) -> tuple[list[list[str]], list[str]]:
    """Return per-query top-4 non-truth DB decoy `ik14`s (strictly asserting 0 truth keys!) and deduplicated ik14 list."""
    db = pl.read_parquet(db_path, columns=["qid", "ik14", "is_true", "writer_canon"]).filter(~pl.col("is_true"))
    if e2e_path is not None and e2e_path.exists():
        e2e = pl.read_parquet(e2e_path, columns=["qid", "ik14", "score"])
        db = db.join(e2e, on=["qid", "ik14"], how="inner")
        col = "score"
    else:
        col = score_col
    top4 = (
        db.filter(pl.col(col).is_not_null())
        .sort(["qid", col], descending=[False, True], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(4)
    )
    by_q: dict[int, list[str]] = {}
    for qid, ik in top4.select("qid", "ik14").iter_rows():
        by_q.setdefault(int(qid), []).append(str(ik))

    truth_by_q = {int(q): str(tk)[:14] for q, tk in zip(qids.tolist(), truth_keys, strict=True)}
    per_q: list[list[str]] = []
    uniq_set: set[str] = set()
    for q in qids.tolist():
        tk = truth_by_q[int(q)]
        iks = [ik for ik in by_q.get(int(q), []) if ik[:14] != tk][:4]
        assert tk not in [x[:14] for x in iks], f"LEAK: truth key {tk} entered DB seeds for qid={q}!"
        per_q.append(iks)
        uniq_set.update(iks)
    return per_q, sorted(uniq_set)


def _ik14_graph_rows(iks: list[str]) -> np.ndarray:
    """Map deduplicated `ik14` list -> drawn-graph cache rows (`-1` where absent)."""
    s = pl.Series("ik14", iks)
    db = (
        pl.scan_parquet(DATABASE).select("ik14").with_row_index("db_row")
        .join(s.to_frame().lazy().unique(), on="ik14", how="semi")
        .collect(engine="streaming")
    )
    db_row = s.to_frame().join(db, on="ik14", how="left", maintain_order="left")["db_row"]
    to_row = np.load(DB_TO_ROW, mmap_mode="r")
    return np.where(db_row.is_null().to_numpy(), -1, to_row[db_row.fill_null(0).to_numpy().astype(np.int64)]).astype(np.int64)



def seed_inputs(keys: list[str], by_key: dict[str, np.ndarray], store: Candidates) -> tuple:
    rows = store.rows(pl.Series("ik14", keys, dtype=pl.String))
    formula = (store.formula[rows] if store.formula is not None
               else np.asarray([by_key[k] for k in keys], np.int16).reshape(len(rows), len(ELEMENT_MASSES)))
    graph_rows = _ik14_graph_rows(keys) if keys else np.empty(0, dtype=np.int64)
    return rows, formula, graph_rows, SpectrumStore().adducts

def _simulate_db_seed_bank(
    uniq_iks: list[str],
    ik_to_formula: dict[str, np.ndarray],
    cand_store: Candidates,
    teacher_ckpt: Path,
    device: torch.device,
    top_k: int = 96,
    inputs: tuple | None = None,
) -> dict[str, np.ndarray]:
    """Simulate monoisotopic `[M+H]+` (carrier 0) & `[M-H]-` (carrier 3) stepped 20/40/60 eV spectra for all unique
    DB seed molecules using guarded `v4-mle`, returning a mini carrier peak bank compatible with `fill_peak_analog`."""
    t0 = time.monotonic()
    n = len(uniq_iks)
    cand_rows, formulas, gr, adducts = inputs if inputs is not None else seed_inputs(uniq_iks, ik_to_formula, cand_store)
    masses = formulas.astype(np.float64) @ np.asarray(ELEMENT_MASSES, np.float64)
    ok_idx = np.flatnonzero(gr >= 0)
    print(f"[db_sim] {n} unique DB seeds, {len(ok_idx)} with drawn graph records", flush=True)

    ad_pos = adducts.names.index("[M+H]+")
    ad_neg = adducts.names.index("[M-H]-")
    lines = adduct_lines(adducts)
    ce_stepped = np.full((1, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce_stepped[0, :3] = (20.0, 40.0, 60.0)

    # Simulate 2 conditions ([M+H]+, [M-H]-) per ok seed molecule
    m_ok = len(ok_idx)
    mz_out = np.zeros((n, 2, top_k), dtype=np.float32)
    w_out = np.zeros((n, 2, top_k), dtype=np.float32)
    if m_ok > 0:
        wrapper, _, _, _ = load_v4_teacher(teacher_ckpt, adducts, device, with_isotopes=False)
        cond_ad = np.tile(np.array([ad_pos, ad_neg], dtype=np.int16), (m_ok, 1))
        cond_pmz = precursor_mz(lines, cond_ad, masses[ok_idx, None])
        conds = Conditions(
            adducts,
            cond_ad.reshape(-1),
            cond_pmz.reshape(-1),
            Gathered(ce_stepped, np.zeros(m_ok * 2, dtype=np.int64)),
            np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), m_ok * 2),
            np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), m_ok * 2),
        )
        tcfg = TrainConfig(pair_budget=600_000 if device.type == "cuda" else 200_000, workers=0)
        source = GraphRecords(graph_cache().root, gr[ok_idx], formulas, ok_idx)
        spec_n = np.full(m_ok, 2, dtype=np.int64)
        base_shape = fit_shape(source, spec_n, tcfg, tcfg.pair_budget)
        sim_shape = KineticSimShape(base_shape)
        ds = KineticPackedRecords(source, np.arange(m_ok) * 2, spec_n,
                                  make_collator(conds, base_shape, tcfg), sim_shape, chunk=256)
        sim = KineticSimulation(wrapper, sim_shape, ds, workers=0, top_items=TOP_ITEMS, k=top_k, use_graph=False)
        for owner, _, mz, lp, _ in sim:
            p = np.exp(np.clip(lp.astype(np.float64), -40.0, 0.0))
            p = np.where(mz > 0, p, 0.0)
            p_max = np.maximum(p.max(axis=1, keepdims=True), 1e-12)
            w = (p / p_max).astype(np.float32)
            for idx_i, ow in enumerate(owner.tolist()):
                mi = int(ok_idx[ow // 2])
                ci = int(ow % 2)
                mz_out[mi, ci] = mz[idx_i]
                w_out[mi, ci] = w[idx_i]
        del sim, wrapper
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Pack into flat carrier-class CSR `(cc_off, cc_mz, cc_w)` with N_CARRIERS slots per molecule:
    # 0=pos_H ([M+H]+ -> ci=0), 3=neg_H ([M-H]- -> ci=1); leave 1=pos_Na and 2=pos_K empty so charge carriers never mix.
    off_list = [0]
    mz_parts, w_parts = [], []
    cur = 0
    for i in range(n):
        for cc in range(N_CARRIERS):
            ci = 0 if cc == 0 else (1 if cc == 3 else -1)
            if ci >= 0:
                m_row = mz_out[i, ci]
                w_row = w_out[i, ci]
                keep = (m_row > 0) & (w_row > 0)
                if keep.any():
                    mk = m_row[keep]
                    wk = w_row[keep]
                    ord_m = np.argsort(mk, kind="mergesort")
                    mz_parts.append(mk[ord_m].astype(np.float32))
                    w_parts.append(wk[ord_m].astype(np.float32))
                    cur += len(ord_m)
            off_list.append(cur)
    cc_off = np.asarray(off_list, dtype=np.int64)
    cc_mz = np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32)
    cc_w = np.concatenate(w_parts) if w_parts else np.zeros(0, dtype=np.float32)
    print(f"[db_sim] simulated {m_ok} seeds in {time.monotonic() - t0:.1f}s (bank peaks={len(cc_mz):,})", flush=True)
    return {
        "cand_rows": cand_rows.astype(np.int64),
        "formulas": formulas,
        "masses": masses,
        "cc_off": cc_off,
        "cc_mz": cc_mz,
        "cc_w": cc_w,
    }


def _fill_hybrid_context_chunk(
    rows: dict[str, np.ndarray],
    config,
    formulas: np.ndarray,
    slice_kind: str,
    an_store: AnalogStore,
    an_chunk: list[tuple[np.ndarray, np.ndarray]],
    ref_pack: WriterPack,
    db_seed_ids_chunk: list[list[int]],
    db_bank: dict[str, np.ndarray],
    cand_store: Candidates,
) -> dict[str, np.ndarray]:
    """Fill `(c_tok, c_formula, c_feat, p_analog)` for one portfolio slice `slice_kind` over `n` queries."""
    n = len(formulas)
    K = config.context
    la = context_len(config.max_len)
    is_v2 = bool(getattr(config, "context_v2", False))
    ctx = {
        "c_tok": np.full((n, K, la), config.pad, dtype=np.uint8),
        "c_formula": np.zeros((n, K, formulas.shape[1]), dtype=np.int16),
        "c_feat": np.zeros((n, K, c_feat_dim(config)), dtype=np.float32),
        "p_analog": np.zeros((n, config.peaks, K, 4), dtype=np.float32),
    }
    if slice_kind == "blind":
        return ctx

    v = {**rows, **ctx}
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    ref_m_sp = np.asarray(ref_pack.m_sp)
    ref_sp_off = np.asarray(ref_pack.sp_off)
    ref_sp_tok = ref_pack.sp_tok
    ref_m_f = np.asarray(ref_pack.m_formula)

    cand_sp = np.asarray(cand_store.sp)
    cand_off = np.asarray(cand_store.off)
    cand_tok = cand_store.tok

    for i in range(n):
        q_mass = float(formulas[i].astype(np.float64) @ el_mass)
        lib_m, lib_s = an_chunk[i]
        db_ids = db_seed_ids_chunk[i]

        if slice_kind == "lib":
            # Pure clean_lib top-4 (slot_kind = 0.0)
            fill_analog_slots(v, i, i, q_mass, lib_m[:K], lib_s[:K], ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
            continue

        # Hybrid or pure-DB slice: assign which slots get DB seeds vs clean_lib measured analogs
        if slice_kind in ("db1", "db2", "db3", "db4"):
            rank_idx = int(slice_kind[2:]) - 1
            db_slots = [db_ids[rank_idx]] if rank_idx < len(db_ids) else []
            lib_take = K - len(db_slots)
        else:  # slice_kind == "db_all4": pure DB seeds [DB1..DB4]
            db_slots = db_ids[:K]
            lib_take = 0

        # Place clean_lib measured analogs first into trailing slots [len(db_slots) : K] (slot_kind = 0.0)
        if lib_take > 0 and len(lib_m) > 0:
            sel_m = np.full(K, -1, dtype=np.int64)
            sel_s = np.zeros((K, 2), dtype=np.float32)
            cnt = min(lib_take, len(lib_m))
            sel_m[len(db_slots) : len(db_slots) + cnt] = lib_m[:cnt]
            sel_s[len(db_slots) : len(db_slots) + cnt] = lib_s[:cnt]
            fill_analog_slots(v, i, i, q_mass, sel_m, sel_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store,
                              preserve_slots=True, slot_kind=0.0)

        # Fill DB seed slots [0 : len(db_slots)] with canonical tokens + v4-mle carrier peak alignment (slot_kind = 1.0)
        if db_slots:
            a_mols = np.full(K, -1, dtype=np.int64)
            a_masses = np.zeros(K, dtype=np.float64)
            for slot_r, sid in enumerate(db_slots):
                cr = int(db_bank["cand_rows"][sid])
                if cr < 0 or not cand_store.canonical[cr] or int(cand_sp[cr + 1]) <= int(cand_sp[cr]):
                    continue
                sp_i = int(cand_sp[cr])
                a0, b0 = int(cand_off[sp_i]), int(cand_off[sp_i + 1])
                ln = b0 - a0
                if ln <= 0 or ln > la:
                    continue
                v["c_tok"][i, slot_r, :ln] = cand_tok[a0:b0]
                v["c_formula"][i, slot_r] = db_bank["formulas"][sid]
                a_mols[slot_r] = sid
                a_masses[slot_r] = float(db_bank["masses"][sid])

            if (a_mols >= 0).any():
                q_peaks = int((v["p_slot"][i] != ABSENT).sum())
                out_frac = np.zeros((1, K, 2), dtype=np.float32)
                tmp_pa = np.zeros((1, config.peaks, K, 4), dtype=np.float32)
                fill_peak_analog(
                    i, 0, q_peaks,
                    v["p_slot"], v["p_mz"], v["p_w"], v["s_adduct"],
                    an_store.adduct_carrier, q_mass, a_mols, a_masses,
                    db_bank["cc_off"], db_bank["cc_mz"], db_bank["cc_w"],
                    tmp_pa, out_frac,
                )
                out_abs = np.zeros((1, K), dtype=np.float32)
                if is_v2:
                    fill_decoy_absent(
                        i, 0, q_peaks,
                        v["p_slot"], v["p_mz"], v["s_adduct"],
                        an_store.adduct_carrier, q_mass, a_mols, a_masses,
                        db_bank["cc_off"], db_bank["cc_mz"], db_bank["cc_w"],
                        out_abs,
                    )
                for slot_r in range(len(db_slots)):
                    sid = int(a_mols[slot_r])
                    if sid >= 0:
                        v["p_analog"][i, :, slot_r, :] = tmp_pa[0, :, slot_r, :]
                        fd = float(out_frac[0, slot_r, 0])
                        if is_v2:
                            # Exact carrier cosine matching Phase 2B `fill_synth_iso_slot` training distribution!
                            sim_cos = float(calc_carrier_cos(
                                i, q_peaks, v["p_slot"], v["p_mz"], v["p_w"], v["s_adduct"],
                                an_store.adduct_carrier, sid, db_bank["cc_off"], db_bank["cc_mz"], db_bank["cc_w"],
                            ))
                            v["c_feat"][i, slot_r, 0] = sim_cos
                            v["c_feat"][i, slot_r, 1] = sim_cos
                            v["c_feat"][i, slot_r, 2] = fd
                            v["c_feat"][i, slot_r, 3] = 0.0
                            v["c_feat"][i, slot_r, 4] = out_abs[0, slot_r]
                            v["c_feat"][i, slot_r, 5] = 1.0
                        else:
                            cal_sim = float(np.clip(0.35 + 0.50 * fd, 0.35, 0.85))
                            v["c_feat"][i, slot_r, 0] = cal_sim
                            v["c_feat"][i, slot_r, 1] = cal_sim
                            v["c_feat"][i, slot_r, 2] = fd
                            v["c_feat"][i, slot_r, 3] = 0.0
    return ctx


def _cast_decoder_bf16(model, dtype: torch.dtype) -> None:
    """Keep decoder linear weights/biases resident in `dtype` (bf16 on 5090) to halve autoregressive memory bandwidth."""
    if dtype not in (torch.bfloat16, torch.float16):
        return
    stacks = [model.remaining, model.decoder, model.output]
    if getattr(model, "ctx_attn", None) is not None:
        stacks.append(model.ctx_attn)
    for stack in stacks:
        for layer in stack.modules():
            if isinstance(layer, torch.nn.Linear):
                for field in ("weight", "bias"):
                    param = getattr(layer, field)
                    if param is not None:
                        setattr(layer, field, torch.nn.Parameter(param.detach().to(dtype), requires_grad=False))


def decode_portfolio(
    model,
    vocab,
    source_pack,
    ref_pack: WriterPack,
    qids: np.ndarray,
    formula: np.ndarray,
    spectra: list[np.ndarray],
    an_store: AnalogStore,
    an_list: list[tuple[np.ndarray, np.ndarray]],
    db_seed_ids: list[list[int]],
    db_bank: dict[str, np.ndarray],
    cand_store: Candidates,
    out_dir: Path,
    panel_name: str,
    draws_per_slice: int = 64,
    q_batch: int = 32,
    preset: str = "v1",
    slice_range: tuple[int, int] | None = None,
) -> dict:
    device = next(model.parameters()).device
    dtype = inference_autocast_dtype(device, fp32=False)
    if dtype is not None:
        _cast_decoder_bf16(model, dtype)
    n = len(qids)
    slice_names, slice_temps, slice_kinds = PRESETS[preset]
    first, stop = slice_range or (0, len(slice_names))
    if not 0 <= first < stop <= len(slice_names):
        raise ValueError("portfolio slice interval is outside the preset")
    total_draws = (stop - first) * draws_per_slice
    L = model.config.max_len
    fields = evidence_fields(model.config)
    peaks_start = 1 + model.config.spectra
    counts = torch.as_tensor(formula, device=device)
    heavy = model.heavy(counts)

    ids_out = np.empty((n, total_draws, L), dtype=np.uint8)
    sc_out = np.empty((n, total_draws), dtype=np.float32)
    sp_out = np.zeros((n, total_draws), dtype=np.float32)
    done_out = np.empty((n, total_draws), dtype=bool)
    slice_ids_arr = np.repeat(np.arange(first, stop, dtype=np.uint8), draws_per_slice)

    # Precompute base query evidence rows once across all 8 slices
    t0 = time.monotonic()
    base_chunks = []
    for a in range(0, n, ENCODE):
        z = min(a + ENCODE, n)
        base_chunks.append((a, z, hypothesis_rows(source_pack, model.config, spectra[a:z], formula[a:z])))

    # Group slices by temperature so we capture at most 1-2 CUDA graphs total!
    temp_groups: dict[float, list[int]] = {}
    for sid in range(first, stop):
        temp_groups.setdefault(slice_temps[sid], []).append(sid)

    gws: GuidedDecodeWorkspace | None = None
    slice_timings: dict[str, float] = {}
    cached_kind = None
    for temp, sids in temp_groups.items():
        if gws is not None:
            gws.close()
            gws = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for sid in sids:
            ts = time.monotonic()
            kind = slice_kinds[sid]
            if kind != cached_kind:
                cached_kind = kind
                mem_c_all, msk_c_all, cm_all, cmk_all = [], [], [], []
                for a, z, rows in base_chunks:
                    ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
                    ctx_np = _fill_hybrid_context_chunk(
                        rows, model.config, formula[a:z], slice_kinds[sid], an_store, an_list[a:z], ref_pack,
                        db_seed_ids[a:z], db_bank, cand_store,
                    )
                    c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
                    c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
                    c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
                    p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
                    c_present = (c_tok != model.config.pad).any(-1)
                    with cuda_autocast(device, dtype):
                        mc, mkc = model.encode(counts[a:z], **ev_t, p_analog=p_an, c_present=c_present)
                        cm, cmk = model.encode_context(counts[a:z], mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"])
                    mem_c_all.append(mc.clone())
                    msk_c_all.append(mkc.clone())
                    cm_all.append(cm.clone())
                    cmk_all.append(cmk.clone())
                mem_cond = torch.cat(mem_c_all, 0)
                mask_cond = torch.cat(msk_c_all, 0)
                ctx_mem = torch.cat(cm_all, 0)
                ctx_mask = torch.cat(cmk_all, 0)

            if gws is not None:
                gws.rng.manual_seed(sid * 10007)

            offset = (sid - first) * draws_per_slice
            dst = slice(offset, offset + draws_per_slice)
            for a in range(0, n, q_batch):
                z = min(a + q_batch, n)
                bs = z - a
                idx = torch.arange(a, z, device=device)
                if bs < q_batch:
                    idx = torch.cat([idx, torch.full((q_batch - bs,), z - 1, device=device, dtype=torch.long)], 0)
                mc_b, mkc_b, cm_b, cmk_b, hv_b = mem_cond[idx], mask_cond[idx], ctx_mem[idx], ctx_mask[idx], heavy[idx]
                if gws is None:
                    gws = GuidedDecodeWorkspace(
                        model, vocab, mc_b, mkc_b, None, None, model.token_atoms,
                        width=draws_per_slice, length=L, guidance=0.0, temperature=temp, graph_chunk=CHUNK,
                        ctx_mem=cm_b, ctx_mask=cmk_b, use_prior=False,
                        compact_cross=(q_batch > 1), grouped_cross=(q_batch > 1),
                    )
                    gws.rng.manual_seed(sid * 10007)
                else:
                    gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)
                ids_b, sc_b, _, dn_b = gws.sample_rounds(hv_b, 1)
                ids_out[a:z, dst] = ids_b[:bs].numpy()
                sc_out[a:z, dst] = sc_b[:bs].numpy()
                done_out[a:z, dst] = dn_b[:bs].numpy()
            dt_s = time.monotonic() - ts
            slice_timings[slice_names[sid]] = dt_s
            print(f"[{panel_name}/slice {sid}:{slice_names[sid]} T={temp:.2f}] {n} queries x {draws_per_slice} draws in {dt_s:.1f}s (complete={done_out[:, dst].mean():.4f})", flush=True)

    if gws is not None:
        gws.close()

    out_path = out_dir / f"{panel_name}_w0p00.npz"
    np.savez(
        out_path,
        qids=qids,
        ids=ids_out,
        score_cond=sc_out,
        score_prior=sp_out,
        done=done_out,
        slice_id=slice_ids_arr,
    )
    return {
        "panel": panel_name,
        "preset": preset,
        "queries": n,
        "total_draws": total_draws,
        "draws_per_slice": draws_per_slice,
        "slices": list(slice_names[first:stop]),
        "temps": list(slice_temps[first:stop]),
        "slice_range": [first, stop],
        "slice_seconds": slice_timings,
        "complete_share": float(done_out.mean()),
        "seconds": time.monotonic() - t0,
    }



def graph_signature(rows: np.ndarray) -> str:
    import hashlib

    from casmi.cache import CSRCache
    from casmi.structure.graph import GROUPS

    digest = hashlib.sha256()
    cache = graph_cache()
    cols = CSRCache(cache.root, None, GROUPS).columns()
    for row in np.unique(rows[rows >= 0]):
        atom = slice(cols["atom_off"][row], cols["atom_off"][row + 1])
        bond = slice(cols["bond_off"][row], cols["bond_off"][row + 1])
        for key, at in (("atom", atom), ("bond", bond), ("bond_feat", bond)):
            array = cols[key][at]
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def cached_seed_bank(path: Path, teacher: Path, keys: list[str], formulas: dict,
                     candidates: Candidates) -> dict[str, np.ndarray]:
    from casmi import receipt
    from casmi.cache import locked
    from scripts.editsearch.c3_preference import atomic_output

    inputs = seed_inputs(keys, formulas, candidates)
    rows, effective_formula, graph_rows, adducts = inputs
    identity = {
        "keys": keys, "formula": effective_formula.tolist(), "candidate_rows": rows.tolist(),
        "graph_rows": graph_rows.tolist(), "graph_payload": graph_signature(graph_rows),
        "teacher": receipt.file_digest(teacher), "adduct_names": list(adducts.names),
        "adduct_lines": adduct_lines(adducts).tolist(), "vocab": list(candidates.vocab),
        "source": receipt.source_digests(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = path.with_suffix(".json")
    with locked(path.with_suffix(".lock")):
        if stamp.exists():
            saved = json.loads(stamp.read_text())
            if saved != {"binding": identity, "arrays": receipt.file_digest(path)}:
                raise ValueError("the stored C3 seed spectra bind a different set of physical candidates or teacher")
            with np.load(path, allow_pickle=False) as bank:
                return dict(bank)
        data = _simulate_db_seed_bank(keys, formulas, candidates, teacher, torch.device("cuda"), inputs=inputs)
        atomic_output(path, lambda f: np.savez(f, **data))
        receipt.write(stamp, {"binding": identity, "arrays": receipt.file_digest(path)})
        return data


def archived_seeds(path: Path, qids: np.ndarray, held_keys: list[str]) -> tuple[list[list[str]], list[str]]:
    frame = pl.read_parquet(path, columns=["qid", "seed_ik14"])
    if not np.array_equal(frame["qid"].to_numpy(), qids):
        raise ValueError("the original portfolio seed order differs from the current physical queries")
    per_query = frame["seed_ik14"].to_list()
    for keys, truth in zip(per_query, held_keys, strict=True):
        if len(keys) > 4 or len(set(keys)) != len(keys) or any(k[:14] == truth for k in keys):
            raise ValueError("the original portfolio seed roster contains a duplicate or held truth")
    return per_query, sorted({key for keys in per_query for key in keys})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG_STORE)
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--panel", choices=("np500", "clean_z"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws-per-slice", type=int, default=64)
    ap.add_argument("--q-batch", type=int, default=32)
    ap.add_argument("--preset", choices=tuple(PRESETS), default="v1")
    ap.add_argument("--db-scores", type=Path, default=None, help="Override DB decoy parquet (defaults to analog_v3_synth)")
    ap.add_argument("--slice-range", type=int, nargs=2, metavar=("FIRST", "STOP"))
    ap.add_argument("--seed-bank", type=Path, help="Reuse signed simulation arrays across disjoint portfolio slices")
    ap.add_argument("--seed-roster", type=Path, help="Use an exact archived ordered seed menu for a paired regeneration")
    ap.add_argument("--selftest", action="store_true", help="CPU 4-query sanity check (no GPU, no writes)")
    args = ap.parse_args()
    if args.slice_range and not 0 <= args.slice_range[0] < args.slice_range[1] <= len(PRESETS[args.preset][0]):
        ap.error("slice range must be a nonempty half-open interval within the preset")

    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    if args.panel == "np500":
        cap = PEAKS_LOSSLESS
        source_pack, qids, formula, spectra, meta = _load_np500(pack.vocab, cap, 9)
        cand_store = Candidates(DEFAULT_NP500_CANDS)
        db_path, e2e_path, score_col = (args.db_scores or DEFAULT_NP500_DB), DEFAULT_NP500_E2E, "writer_canon"
    else:
        source_pack = pack
        qids, formula, spectra, meta = _load_clean_z(pack, 9)
        cand_store = Candidates(CANDS["holdout"])
        db_path, e2e_path, score_col = (args.db_scores or DEFAULT_CLEANZ_DB), None, "writer_canon"

    an_list = _load_analog_list(args.analog_store, args.panel, "mixed", qids)
    assert an_list is not None

    if args.selftest:
        qids, formula, spectra, meta = qids[:4], formula[:4], spectra[:4], meta.head(4)
        an_list = an_list[:4]
        per_q_iks, uniq_iks = _select_top4_db_seeds(args.panel, qids, meta["key"].to_list(), db_path, e2e_path, score_col)
        ik_to_id = {ik: i for i, ik in enumerate(uniq_iks)}
        ik_to_formula = {ik: formula[qi] for qi, iks in enumerate(per_q_iks) for ik in iks}
        db_seed_ids = [[ik_to_id[ik] for ik in iks] for iks in per_q_iks]
        db_bank = _simulate_db_seed_bank(uniq_iks, ik_to_formula, cand_store, args.teacher_ckpt, torch.device("cpu"))
        from casmi.aligned.writer import WriterConfig
        cfg = WriterConfig(vocab=len(pack.vocab.tokens), pad=pack.vocab.pad, adducts=len(pack.adduct_deltas),
                           sources=2, lossless=True, context=4, context_v2=(args.preset == "v2"))
        rows = hypothesis_rows(source_pack, cfg, spectra, formula)
        s_names, _, s_kinds = PRESETS[args.preset]
        for sid, (sname, skind) in enumerate(zip(s_names, s_kinds, strict=True)):
            ctx = _fill_hybrid_context_chunk(rows, cfg, formula, skind, an_store, an_list, pack, db_seed_ids, db_bank, cand_store)
            assert not np.isnan(ctx["c_feat"]).any() and not np.isnan(ctx["p_analog"]).any()
            active = (ctx["c_tok"] != cfg.pad).any(-1).sum(-1).tolist()
            fd_mean = float(ctx["c_feat"][:, 0, 2].mean())
            extra = f" slot0_absent={float(ctx['c_feat'][:, 0, 4].mean()):.3f} slot0_kind={float(ctx['c_feat'][:, 0, 5].mean()):.1f}" if cfg.context_v2 else ""
            print(f"[selftest] slice {sid}:{sname:10s} active_slots={active} slot0_frac_direct={fd_mean:.3f}{extra}")
        print("[selftest] PASS")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    from casmi.cuda_graph import use_expandable_segments
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    with usage.Scope() as scope, torch.inference_mode():
        t0 = time.monotonic()
        truths = meta["key"].to_list()
        if args.seed_roster is None:
            per_q_iks, uniq_iks = _select_top4_db_seeds(args.panel, qids, truths, db_path, e2e_path, score_col)
        else:
            per_q_iks, uniq_iks = archived_seeds(args.seed_roster, qids, truths)
        ik_to_id = {ik: i for i, ik in enumerate(uniq_iks)}
        ik_to_formula = {ik: formula[qi] for qi, iks in enumerate(per_q_iks) for ik in iks}
        db_seed_ids = [[ik_to_id[ik] for ik in iks] for iks in per_q_iks]
        # Save exact seed ik14 table so CPU eval can audit verbatim DB-seed re-emission rate!
        seed_df = pl.DataFrame({"qid": qids.tolist(), "seed_ik14": per_q_iks})
        seed_df.write_parquet(args.out / f"{args.panel}_seeds.parquet")
        meta.write_parquet(args.out / f"{args.panel}_meta.parquet")

        if args.seed_bank is None:
            db_bank = _simulate_db_seed_bank(uniq_iks, ik_to_formula, cand_store, args.teacher_ckpt, torch.device("cuda"))
        else:
            db_bank = cached_seed_bank(args.seed_bank, args.teacher_ckpt, uniq_iks, ik_to_formula, cand_store)
        model, state, _ = _cuda(args.run)
        rep = decode_portfolio(
            model, pack.vocab, source_pack, pack, qids, formula, spectra,
            an_store, an_list, db_seed_ids, db_bank, cand_store,
            args.out, args.panel, draws_per_slice=args.draws_per_slice, q_batch=args.q_batch, preset=args.preset,
            slice_range=args.slice_range,
        )
        rep["run"] = str(args.run)
        rep["step"] = int(state["step"])
        if args.slice_range:
            from casmi import receipt

            rep["checkpoint"] = receipt.file_digest(args.run / "best.pt")
            rep["draw_archive"] = receipt.file_digest(args.out / f"{args.panel}_w0p00.npz")
            rep["q_batch"] = args.q_batch
            rep["teacher"] = receipt.file_digest(args.teacher_ckpt)
            rep["seed_bank"] = None if args.seed_bank is None else receipt.file_digest(args.seed_bank.with_suffix(".json"))
            rep["analog_store"] = receipt.file_digest(args.analog_store / "meta.json")
        rep["unique_db_seeds"] = len(uniq_iks)
        rep["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        rep["total_seconds"] = time.monotonic() - t0
        rep["scope"] = scope.report()
        (args.out / f"{args.panel}_summary.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
