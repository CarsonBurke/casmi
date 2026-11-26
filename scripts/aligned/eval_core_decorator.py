"""Strictly NON-ORACLE evaluation of `CoreDecorator` (`analog_v5_edit`) on `z_np` (n=204) & `np500` (n=500).

Pipeline (matched 512-draw budget = 8 non-oracle cores x 64 draws/core):
  1. Extract up to 8 strictly NON-ORACLE feasible cores per query from `16+16` donors (`clean_lib` top-16 measured
     analogs + `analog_v4_24k` / `E2E-v5` top-16 non-truth DB decoys), strictly asserting 0 truth-key leakage.
  2. Batched resident-bf16 GPU decoding (`CoreDecorator.sample_batch`, `draws=64`, `q_batch=16` -> 1,024 parallel
     sequences on GPU) with `clean_lib` top-4 analog context.
  3. Reconstruct full molecules via `apply_edit_program(core_mol, items)` -> canonical stereo-free SMILES -> `metric_key`,
     deduplicate per query.
  4. Core-size-agnostic canonical rescoring (NEVER rank across different cores by edit-program log-prob!): rescore
     every unique completed molecule on identical canonical footing with `analog_v4_24k` (`slot_kind=0`, `clean_lib`
     top-4 analogs -> exact `writer_canon` + `writer_prior` -> `PMI`), merge with DB decoys, and compare against
     `analog_v4_24k` portfolio (`c3_portfolio_v4_24k`):
       - Standalone `CoreDecorator` reach (`r@1, r@25, r@100, r@512`) & C3 MRR@25 (canon + PMI)
       - Exact rescue count on `analog_v4_24k`'s missed queries (`179` `z_np` misses / `295` `np500` misses!)
       - Union reach & canonical C3 MRR@25 (`CoreDecorator U analog_v4_24k`!)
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
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.core_edit import (  # noqa: E402
    MAX_CORE_ATOMS,
    apply_edit_program,
    core_graph_arrays,
    extract_non_oracle_cores,
    mol_element_counts,
)
from casmi.aligned.decorator import CoreDecorator, DecoratorConfig  # noqa: E402
from casmi.aligned.pack import PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates, ListReader, _cuda  # noqa: E402
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import (  # noqa: E402
    N_ELEMENTS,
    Writer,
    c_feat_dim,
    config_of,
    context_len,
    evidence_fields,
)
from casmi.chem import ELEMENT_MASSES, metric_key  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from scripts.aligned.stage1_guided_decode import _load_analog_list, _load_clean_z, _load_np500  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_CKPT = ROOT / "data/tmp/writer_analog_20261124/runs/core_decorator_v1/best.pt"
DEFAULT_RESCORER = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/eval/core_decorator_v1"

PANEL_CFG = {
    "z_np": {
        "analog_panel": "clean_z",
        "db_parquet": ROOT / "data/tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed/clean_z.parquet",
        "e2e_parquet": None,
        "cands": CANDS["holdout"],
        "baseline_port": ROOT / "data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/clean_z_w0p00_canon.parquet",
    },
    "np500": {
        "analog_panel": "np500",
        "db_parquet": ROOT / "data/tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed/np500_db.parquet",
        "e2e_parquet": ROOT / "data/tmp/gemini_20261125/e2e_v5/np500-table-k64.parquet",
        "cands": ROOT / "data/tmp/writer_lossless_20261123/cands/np500_db",
        "baseline_port": ROOT / "data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/np500_w0p00_canon.parquet",
    },
}


def _mol_smiles(pack: WriterPack, mol_idx: int) -> str:
    sp = int(pack.m_sp[mol_idx])
    a, b = int(pack.sp_off[sp]), int(pack.sp_off[sp + 1])
    toks = pack.vocab.tokens
    return "".join(toks[int(t)] for t in pack.sp_tok[a + 1 : b - 1])


def _cand_smiles(cands: Candidates, vocab_toks: tuple[str, ...], ik14: str) -> str | None:
    r = int(cands.rows(pl.Series("ik14", [ik14]))[0])
    if r < 0:
        return None
    sp = int(cands.sp[r])
    if sp >= int(cands.sp[r + 1]):
        return None
    a, b = int(cands.off[sp]), int(cands.off[sp + 1])
    return "".join(vocab_toks[int(t)] for t in cands.tok[a + 1 : b - 1])


def _gather_non_oracle_cores(
    panel: str,
    pack: WriterPack,
    qids: np.ndarray,
    formulas: np.ndarray,
    truth_keys: list[str],
    an_list: list[tuple[np.ndarray, np.ndarray]],
    *,
    max_cores: int = 8,
    n_lib_donors: int = 16,
    n_db_donors: int = 16,
) -> list[list[tuple[str, Chem.Mol, int, int]]]:
    pcfg = PANEL_CFG[panel]
    db_df = pl.read_parquet(pcfg["db_parquet"], columns=["qid", "ik14", "is_true", "writer_canon"]).filter(~pl.col("is_true"))
    if pcfg["e2e_parquet"] is not None and pcfg["e2e_parquet"].exists():
        e2e = pl.read_parquet(pcfg["e2e_parquet"], columns=["qid", "ik14", "score"])
        db_df = db_df.join(e2e, on=["qid", "ik14"], how="inner")
        scol = "score"
    else:
        scol = "writer_canon"
    top_db = (
        db_df.filter(pl.col(scol).is_not_null())
        .sort(["qid", scol], descending=[False, True], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(n_db_donors)
    )
    db_by_q: dict[int, list[str]] = {}
    for qid, ik in top_db.select("qid", "ik14").iter_rows():
        db_by_q.setdefault(int(qid), []).append(str(ik))

    # Map needed DB ik14s -> SMILES in bulk via Candidates store
    cands = Candidates(pcfg["cands"])
    uniq_iks = sorted({ik for iks in db_by_q.values() for ik in iks})
    cand_rows = cands.rows(pl.Series("ik14", uniq_iks))
    toks = pack.vocab.tokens
    ik_to_smi: dict[str, str] = {}
    for ik, cr in zip(uniq_iks, cand_rows.tolist(), strict=True):
        if cr < 0:
            continue
        sp = int(cands.sp[cr])
        if sp >= int(cands.sp[cr + 1]):
            continue
        a, b = int(cands.off[sp]), int(cands.off[sp + 1])
        ik_to_smi[ik] = "".join(toks[int(t)] for t in cands.tok[a + 1 : b - 1])

    m_keys = pack.molecules["key"].to_list()
    per_q_cores: list[list[tuple[str, Chem.Mol, int, int]]] = []
    for i, (qid, tk) in enumerate(zip(qids.tolist(), truth_keys, strict=True)):
        tk14 = str(tk)[:14]
        donors: list[tuple[int, str]] = []
        # 1. Measured clean_lib analogs (strictly non-truth!)
        nb_m, _ = an_list[i]
        for rank_idx, m in enumerate(nb_m.tolist()[:n_lib_donors]):
            if m < 0:
                continue
            if str(m_keys[m])[:14] == tk14:
                continue
            donors.append((rank_idx, _mol_smiles(pack, int(m))))
        # 2. Same-formula DB decoys (strictly non-truth!)
        for rank_idx, ik in enumerate(db_by_q.get(int(qid), [])[:n_db_donors]):
            assert ik[:14] != tk14, f"LEAK: truth {tk14} in DB donors for qid={qid}"
            smi = ik_to_smi.get(ik)
            if smi:
                donors.append((rank_idx, smi))
        cores = extract_non_oracle_cores(donors, formulas[i], max_cores=max_cores, min_frac=0.40)
        per_q_cores.append(cores)
    return per_q_cores


def _rescore_canonical(
    rescorer: Writer,
    pack: WriterPack,
    source_pack,
    an_store: AnalogStore,
    qids: np.ndarray,
    formulas: np.ndarray,
    spectra: list[np.ndarray],
    an_list: list[tuple[np.ndarray, np.ndarray]],
    cand_map: dict[int, list[tuple[str, str, int]]],  # qid -> [(mk14, canon_smi, draw_hits)]
    device: torch.device,
) -> dict[tuple[int, str], tuple[float, float, float]]:
    """Rescore every unique completed molecule on identical canonical footing with `analog_v4_24k` (`slot_kind=0`).
    Returns `(qid, mk14) -> (writer_canon, writer_prior, pmi)`."""
    vocab = pack.vocab
    cfg = rescorer.config
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    m_sp, sp_off, sp_tok, m_f = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok, np.asarray(pack.m_formula)
    ev_keys = evidence_fields(cfg)
    la = context_len(cfg.max_len)

    # Encode all unique SMILES once
    q_to_idx = {int(q): i for i, q in enumerate(qids.tolist())}
    scores: dict[tuple[int, str], tuple[float, float, float]] = {}

    rescorer.eval()
    dtype = inference_autocast_dtype(device, fp32=False)
    for qi, qid in enumerate(qids.tolist()):
        items = cand_map.get(int(qid), [])
        if not items:
            continue
        enc_list: list[tuple[str, np.ndarray]] = []
        for mk, smi, _ in items:
            enc = vocab.encode(smi)
            if enc is not None and len(enc) <= cfg.max_len:
                enc_list.append((mk, enc))
        if not enc_list:
            continue

        # Encode query evidence + clean_lib top-4 context once!
        rows = hypothesis_rows(source_pack, cfg, [spectra[qi]], formulas[qi : qi + 1])
        ctx = {
            "c_tok": np.full((1, cfg.context, la), cfg.pad, dtype=np.uint8),
            "c_formula": np.zeros((1, cfg.context, N_ELEMENTS), dtype=np.int16),
            "c_feat": np.zeros((1, cfg.context, c_feat_dim(cfg)), dtype=np.float32),
            "p_analog": np.zeros((1, cfg.peaks, cfg.context, 4), dtype=np.float32),
            "c_idx": np.zeros(1, dtype=np.int64),
        }
        v = {**rows, **ctx}
        nb_m, nb_s = an_list[qi]
        q_mass = float(formulas[qi].astype(np.float64) @ el_mass)
        fill_analog_slots(v, 0, 0, q_mass, nb_m, nb_s, m_sp, sp_off, sp_tok, m_f, an_store, slot_kind=0.0)

        f_t = torch.as_tensor(formulas[qi : qi + 1], device=device)
        ev_t = {k: torch.as_tensor(v[k], device=device) for k in ev_keys}
        c_tok_t = torch.as_tensor(v["c_tok"], device=device)
        c_f_t = torch.as_tensor(v["c_formula"], device=device)
        c_feat_t = torch.as_tensor(v["c_feat"], device=device)
        p_an_t = torch.as_tensor(v["p_analog"], device=device)
        c_pres_t = (c_tok_t != cfg.pad).any(-1)

        with torch.inference_mode(), cuda_autocast(device, dtype):
            mem_c, mask_c = rescorer.encode(f_t, **ev_t, p_analog=p_an_t, c_present=c_pres_t)
            ctx_m, ctx_mk = rescorer.encode_context(f_t, mem_c[:, 1 + cfg.spectra :], c_tok_t, c_f_t, c_feat_t, p_an_t, p_w=ev_t["p_w"])
            mem_p, mask_p = rescorer.encode_formula(f_t)

            # Score candidates in chunks of 128 via `rescorer.read` (identical to `Scorer`!)
            for s0 in range(0, len(enc_list), 128):
                chunk = enc_list[s0 : s0 + 128]
                B = len(chunk)
                max_l = max(len(e) for _, e in chunk)
                toks_np = np.full((B, max_l), cfg.pad, dtype=np.int64)
                for j, (_, e) in enumerate(chunk):
                    toks_np[j, : len(e)] = e
                tok_t = torch.as_tensor(toks_np, device=device)
                owner = torch.zeros(B, dtype=torch.long, device=device)
                lp_c = -rescorer.read(tok_t, owner, f_t, mem_c, mask_c, ctx_m, ctx_mk)[:, 0]
                lp_p = -rescorer.read(tok_t, owner, f_t, mem_p, mask_p)[:, 0]

                for j, (mk, _) in enumerate(chunk):
                    wc = float(lp_c[j].item())
                    wp = float(lp_p[j].item())
                    scores[(int(qid), mk)] = (wc, wp, wc - wp)
    return scores


def eval_panel(
    panel: str,
    model: CoreDecorator,
    rescorer: Writer,
    pack: WriterPack,
    an_store: AnalogStore,
    out_dir: Path,
    *,
    max_cores: int = 8,
    draws_per_core: int = 64,
    q_batch: int = 16,
    temperature: float = 1.0,
) -> dict:
    t0 = time.monotonic()
    device = next(model.parameters()).device
    dtype = inference_autocast_dtype(device, fp32=False)
    pcfg = PANEL_CFG[panel]

    if panel == "z_np":
        qids, formulas, spectra, meta = _load_clean_z(pack, model.writer.config.spectra)
        keep = (meta["pool"] == "z_np").to_numpy()
        qids = qids[keep]
        formulas = formulas[keep]
        spectra = [s for s, k in zip(spectra, keep.tolist()) if k]
        meta = meta.filter(pl.col("pool") == "z_np")
        source_pack = pack
    else:
        source_pack, qids, formulas, spectra, meta = _load_np500(pack.vocab, PEAKS_LOSSLESS, model.writer.config.spectra)

    truth_keys = meta["key"].to_list()
    an_list = _load_analog_list(an_store.path, pcfg["analog_panel"], "mixed", qids)
    assert an_list is not None

    print(f"[{panel}] extracting non-oracle top-{max_cores} cores for {len(qids)} queries...", flush=True)
    per_q_cores = _gather_non_oracle_cores(panel, pack, qids, formulas, truth_keys, an_list, max_cores=max_cores)
    n_pairs = sum(len(cs) for cs in per_q_cores)
    q_with_core = sum(1 for cs in per_q_cores if cs)
    print(f"[{panel}] {q_with_core}/{len(qids)} queries have >=1 feasible core ({n_pairs} total query-core pairs)", flush=True)

    # Flatten query-core pairs for batched resident-bf16 GPU decoding
    flat_pairs: list[tuple[int, int, str, Chem.Mol]] = []
    for qi, cs in enumerate(per_q_cores):
        for ci, (csmi, cmol, _, _) in enumerate(cs):
            flat_pairs.append((qi, ci, csmi, cmol))

    cfg = model.writer.config
    ev_keys = evidence_fields(cfg)
    la = context_len(cfg.max_len)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    m_sp, sp_off, sp_tok, m_f = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok, np.asarray(pack.m_formula)

    # Pre-encode query evidence once per query
    q_ev_cache: dict[int, dict[str, np.ndarray]] = {}
    for qi in range(len(qids)):
        if not per_q_cores[qi]:
            continue
        rows = hypothesis_rows(source_pack, cfg, [spectra[qi]], formulas[qi : qi + 1])
        ctx = {
            "c_tok": np.full((1, cfg.context, la), cfg.pad, dtype=np.uint8),
            "c_formula": np.zeros((1, cfg.context, N_ELEMENTS), dtype=np.int16),
            "c_feat": np.zeros((1, cfg.context, c_feat_dim(cfg)), dtype=np.float32),
            "p_analog": np.zeros((1, cfg.peaks, cfg.context, 4), dtype=np.float32),
            "c_idx": np.zeros(1, dtype=np.int64),
        }
        v = {**rows, **ctx}
        nb_m, nb_s = an_list[qi]
        q_mass = float(formulas[qi].astype(np.float64) @ el_mass)
        fill_analog_slots(v, 0, 0, q_mass, nb_m, nb_s, m_sp, sp_off, sp_tok, m_f, an_store, slot_kind=0.0)
        q_ev_cache[qi] = v

    # Decode in batches of `q_batch` query-core pairs!
    model.eval()
    dvoc = model.dvoc
    cand_hits: dict[int, dict[str, tuple[str, int]]] = {int(q): {} for q in qids.tolist()}
    n_total_draws = 0
    n_valid_draws = 0
    t_dec = time.monotonic()

    for s0 in range(0, len(flat_pairs), q_batch):
        chunk = flat_pairs[s0 : s0 + q_batch]
        B = len(chunk)
        f_np = np.stack([formulas[qi] for qi, _, _, _ in chunk], 0)
        cf_np = np.zeros((B, N_ELEMENTS), dtype=np.int16)
        az_np = np.zeros((B, MAX_CORE_ATOMS), dtype=np.uint8)
        af_np = np.zeros((B, MAX_CORE_ATOMS, 5), dtype=np.int8)
        adj_np = np.zeros((B, MAX_CORE_ATOMS, MAX_CORE_ATOMS), dtype=np.uint8)
        ev_np = {k: np.concatenate([q_ev_cache[qi][k] for qi, _, _, _ in chunk], 0) for k in (*ev_keys, "c_tok", "c_formula", "c_feat", "p_analog")}

        for b_i, (_, _, _, cmol) in enumerate(chunk):
            g = core_graph_arrays(cmol, MAX_CORE_ATOMS)
            cf_np[b_i] = g["core_formula"]
            az_np[b_i] = g["atom_z"]
            af_np[b_i] = g["atom_feat"]
            adj_np[b_i] = g["adj"]

        f_t = torch.as_tensor(f_np, device=device)
        cf_t = torch.as_tensor(cf_np, device=device)
        az_t = torch.as_tensor(az_np, device=device)
        af_t = torch.as_tensor(af_np, device=device)
        adj_t = torch.as_tensor(adj_np, device=device)
        ev_t = {k: torch.as_tensor(v, device=device) for k, v in ev_np.items()}

        with cuda_autocast(device, dtype):
            ids, _, done = model.sample_batch(
                f_t, ev_t, cf_t, az_t, af_t, adj_t,
                draws=draws_per_core, temperature=temperature, seed=100 + s0,
            )

        for b_i, (qi, _, _, cmol) in enumerate(chunk):
            qid = int(qids[qi])
            bucket = cand_hits[qid]
            for d_i in range(draws_per_core):
                n_total_draws += 1
                if not done[b_i, d_i]:
                    continue
                items = dvoc.decode_program(ids[b_i, d_i])
                if not items:
                    continue
                recon = apply_edit_program(cmol, items)
                if recon is None:
                    continue
                if not np.array_equal(mol_element_counts(recon), formulas[qi]):
                    continue
                smi = Chem.MolToSmiles(recon, isomericSmiles=False, canonical=True)
                if "." in smi:
                    continue
                mk = metric_key(smi)
                if not mk:
                    continue
                n_valid_draws += 1
                mk14 = mk[:14]
                if mk14 in bucket:
                    bucket[mk14] = (bucket[mk14][0], bucket[mk14][1] + 1)
                else:
                    bucket[mk14] = (smi, 1)

    dec_s = time.monotonic() - t_dec
    print(
        f"[{panel}] decoded {n_total_draws:,} draws in {dec_s:.1f}s | valid={n_valid_draws:,} ({100*n_valid_draws/max(1,n_total_draws):.1f}%)",
        flush=True,
    )

    # Canonical rescore all unique completed molecules using `analog_v4_24k` (`slot_kind=0`)
    cand_map = {
        qid: [(mk14, smi, cnt) for mk14, (smi, cnt) in bucket.items()]
        for qid, bucket in cand_hits.items()
    }
    t_rs = time.monotonic()
    scores = _rescore_canonical(rescorer, pack, source_pack, an_store, qids, formulas, spectra, an_list, cand_map, device)
    print(f"[{panel}] rescored {len(scores):,} unique molecules with analog_v4_24k in {time.monotonic()-t_rs:.1f}s", flush=True)

    # Save rescored candidates parquet
    out_rows = []
    truth_by_q = {int(q): str(tk)[:14] for q, tk in zip(qids.tolist(), truth_keys, strict=True)}
    for qid, items in cand_map.items():
        tk14 = truth_by_q[qid]
        for mk14, smi, cnt in items:
            sc = scores.get((qid, mk14))
            if sc is None:
                continue
            out_rows.append({
                "qid": qid,
                "ik14": mk14,
                "smiles": smi,
                "draws": cnt,
                "is_true": mk14 == tk14,
                "writer_canon": sc[0],
                "writer_prior": sc[1],
                "pmi": sc[2],
            })
    df_edit = pl.DataFrame(out_rows) if out_rows else pl.DataFrame(schema={
        "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "draws": pl.Int64,
        "is_true": pl.Boolean, "writer_canon": pl.Float64, "writer_prior": pl.Float64, "pmi": pl.Float64,
    })
    df_edit.write_parquet(out_dir / f"{panel}_core_edit.parquet")

    # Merge with DB decoys (`~is_true`!) to compute exact C3 MRR@25 and compare against `analog_v4_24k` portfolio!
    db_decoys = (
        pl.read_parquet(pcfg["db_parquet"], columns=["qid", "ik14", "is_true", "writer_canon", "writer_prior"])
        .filter(~pl.col("is_true"))
        .with_columns(
            qid=pl.col("qid").cast(pl.Int64),
            pmi=pl.col("writer_canon") - pl.col("writer_prior"),
        )
    )

    def _c3_metrics(cand_df: pl.DataFrame, score_col: str) -> dict:
        n_q = len(qids)
        r1 = r25 = r100 = r_any = 0
        rr25_sum = 0.0
        # Join cand_df with db_decoys per qid (strictly deduplicating ik14, keeping higher score if duplicate)
        comb = pl.concat([
            cand_df.select("qid", "ik14", "is_true", pl.col(score_col).alias("s")),
            db_decoys.filter(pl.col("qid").is_in(qids.tolist())).select("qid", "ik14", "is_true", pl.col(score_col).alias("s")),
        ]).filter(pl.col("s").is_not_null())
        # Deduplicate ik14 per qid (if a generated candidate equals a DB decoy, `is_true` stays False since DB decoys are ~is_true)
        comb = comb.group_by(["qid", "ik14"]).agg(pl.col("is_true").any(), pl.col("s").max())
        # Rank within each qid
        ranked = comb.sort(["qid", "s"], descending=[False, True]).with_columns(
            rank=pl.int_range(1, pl.len() + 1).over("qid")
        )
        hits_gen = cand_df.filter("is_true").select("qid").unique()
        r_any = len(hits_gen)
        true_ranks = ranked.filter("is_true").select("qid", "rank")
        for _, rk in true_ranks.iter_rows():
            if rk == 1:
                r1 += 1
            if rk <= 25:
                r25 += 1
                rr25_sum += 1.0 / rk
            if rk <= 100:
                r100 += 1
        return {
            "n_q": n_q,
            "reach_any": r_any,
            "reach_rate": round(r_any / n_q, 4),
            "r1": round(r1 / n_q, 4),
            "r25": round(r25 / n_q, 4),
            "r100": round(r100 / n_q, 4),
            "c3_mrr25": round(rr25_sum / n_q, 4),
        }

    standalone_canon = _c3_metrics(df_edit, "writer_canon")
    standalone_pmi = _c3_metrics(df_edit, "pmi")

    # Compare & Union with baseline `analog_v4_24k` portfolio!
    union_info = {}
    base_path = pcfg["baseline_port"]
    if base_path is not None and base_path.exists():
        b_df = pl.read_parquet(base_path).with_columns(qid=pl.col("qid").cast(pl.Int64))
        if "ik14" not in b_df.columns and "key" in b_df.columns:
            b_df = b_df.with_columns(ik14=pl.col("key").str.slice(0, 14))
        b_df = b_df.filter(pl.col("qid").is_in(qids.tolist()))
        b_hits = set(b_df.filter(pl.col("ik14") == pl.col("qid").replace_strict(truth_by_q))["qid"].to_list()) if "is_true" not in b_df.columns else set(b_df.filter("is_true")["qid"].to_list())
        e_hits = set(df_edit.filter("is_true")["qid"].to_list())
        rescued = e_hits - b_hits
        union_hits = b_hits | e_hits
        # Union C3 MRR@25 (combining baseline generated + core_edit generated, same canonical `writer_canon` / `pmi`!)
        if "writer_canon" in b_df.columns and "writer_prior" in b_df.columns:
            b_clean = b_df.with_columns(
                is_true=(pl.col("ik14") == pl.col("qid").replace_strict(truth_by_q)),
                pmi=pl.col("writer_canon") - pl.col("writer_prior"),
            ).select("qid", "ik14", "is_true", "writer_canon", "pmi")
            u_df = pl.concat([
                b_clean,
                df_edit.select("qid", "ik14", "is_true", "writer_canon", "pmi"),
            ])
            u_canon = _c3_metrics(u_df, "writer_canon")
            u_pmi = _c3_metrics(u_df, "pmi")
            b_canon = _c3_metrics(b_clean, "writer_canon")
            b_pmi = _c3_metrics(b_clean, "pmi")
        else:
            u_canon = u_pmi = b_canon = b_pmi = {}
        union_info = {
            "baseline_hits": len(b_hits),
            "edit_hits": len(e_hits),
            "rescued_from_baseline_misses": len(rescued),
            "baseline_misses_total": len(qids) - len(b_hits),
            "union_hits": len(union_hits),
            "union_reach_rate": round(len(union_hits) / len(qids), 4),
            "baseline_c3_canon": b_canon,
            "baseline_c3_pmi": b_pmi,
            "union_c3_canon": u_canon,
            "union_c3_pmi": u_pmi,
        }

    res = {
        "panel": panel,
        "n_q": int(len(qids)),
        "q_with_core": int(q_with_core),
        "n_query_core_pairs": int(n_pairs),
        "total_draws": int(n_total_draws),
        "valid_draws": int(n_valid_draws),
        "valid_rate": round(n_valid_draws / max(1, n_total_draws), 4),
        "unique_rescored": int(len(df_edit)),
        "standalone_canon": standalone_canon,
        "standalone_pmi": standalone_pmi,
        "union": union_info,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / f"{panel}_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{panel} SUMMARY] {json.dumps(res, indent=2)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--rescorer", type=Path, default=DEFAULT_RESCORER)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--panels", nargs="+", default=["z_np", "np500"], choices=["z_np", "np500"])
    ap.add_argument("--max-cores", type=int, default=8)
    ap.add_argument("--draws-per-core", type=int, default=64)
    ap.add_argument("--q-batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    wcfg = config_of(ckpt["writer_config"])
    dcfg = DecoratorConfig(**ckpt["dec_config"])
    writer = Writer(wcfg, pack.vocab)
    model = CoreDecorator(writer, pack.vocab, dcfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()

    rc = torch.load(args.rescorer, map_location="cpu", weights_only=False)
    rescorer = Writer(config_of(rc["config"]), pack.vocab)
    rescorer.load_state_dict(rc["model"], strict=True)
    rescorer.to(device).eval()

    all_res = {}
    for panel in args.panels:
        all_res[panel] = eval_panel(
            panel, model, rescorer, pack, an_store, args.out,
            max_cores=args.max_cores, draws_per_core=args.draws_per_core,
            q_batch=args.q_batch, temperature=args.temperature,
        )
    (args.out / "all_summary.json").write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
