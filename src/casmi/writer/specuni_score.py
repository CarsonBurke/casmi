"""Reusable `SpecUni` C3 candidate scorer, reranking metrics, and Goodhart audit helpers.

Packs arbitrary de-novo SMILES hypotheses via the shared persistent `mol_cache()` (`MolStore` +
`pack_store`) and scores them with `SpecUni` (`NoRAG`, FP16, `K_chunk=32`, T4-safe fragment chunking).
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

from casmi import compile_cache
from casmi.e2s.kpack import PackedSpectra, pack_store
from casmi.molstore import MolStore, mol_cache
from casmi.v8_unify.serve_specuni import score_specuni_live

DEFAULT_SPECUNI_V3 = Path("runs/specuni/v3_rag6ep/ema_stage2b.pt")


def pack_cands_and_spectra(
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    out_dir: Path,
    *,
    workers: int = 4,
    max_peaks: int = 160,
) -> tuple[Path, Path, pl.DataFrame, pl.DataFrame]:
    """Pack unique candidate SMILES and referenced spectra into `PackedStore` + `PackedSpectra`.

    Returns ``(packed_dir, spectra_dir, mat_cands, pack_queries)`` where ``mat_cands`` has
    columns ``(qid, ik14, formula, row, _orig_idx)`` for every row whose SMILES could be
    indexed in `mol_cache` and whose query has at least one spectrum.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_w = compile_cache.pool_size(max(1, int(workers)))

    smiles_list = cands_df["smiles"].to_list()
    uniq_smiles = sorted(set(s for s in smiles_list if s))
    smi_to_packed: dict[str, int] = {}

    if uniq_smiles:
        cache = mol_cache()
        mrows = cache.rows(pl.Series(uniq_smiles, dtype=pl.String), workers=eff_w, chunk=256)
        ok_mask = mrows >= 0
        ok_smiles = [s for s, ok in zip(uniq_smiles, ok_mask.tolist(), strict=True) if ok]
        ok_mrows = mrows[ok_mask]
        store = MolStore(cache)
        packed_dir = out_dir / "packed"
        pack_store([(store, int(r)) for r in ok_mrows.tolist()], packed_dir, threads=eff_w)
        smi_to_packed = {s: i for i, s in enumerate(ok_smiles)}
    else:
        packed_dir = out_dir / "packed"
        packed_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate and sort referenced spectrum IDs
    qids_present = sorted(set(int(q) for q in cands_df["qid"].to_list()))
    q_scans_clean: dict[int, list[int]] = {}
    all_spec_ids: set[int] = set()
    for q in qids_present:
        scans = list(dict.fromkeys(int(s) for s in q_to_spectra.get(q, ())))
        if scans:
            q_scans_clean[q] = scans
            all_spec_ids.update(scans)

    spectra_dir = out_dir / "spectra"
    spec_ids_arr = np.array(sorted(all_spec_ids), dtype=np.int64)
    PackedSpectra.write(spectra_store, spectra_dir, ids=spec_ids_arr, max_peaks=max_peaks, features=False)

    # Build aligned mat_cands & pack_queries
    qids_col = cands_df["qid"].to_list()
    ik14_col = cands_df["ik14"].to_list()
    form_col = cands_df["formula"].to_list() if "formula" in cands_df.columns else ["C"] * cands_df.height
    rows_out = []
    for idx, (q, ik, smi, fm) in enumerate(zip(qids_col, ik14_col, smiles_list, form_col, strict=True)):
        qi = int(q)
        r = smi_to_packed.get(smi)
        if r is not None and qi in q_scans_clean:
            rows_out.append((qi, str(ik), str(fm), int(r), idx))

    if rows_out:
        mat_cands = pl.DataFrame(
            rows_out,
            schema={"qid": pl.Int64, "ik14": pl.String, "formula": pl.String, "row": pl.Int64, "_orig_idx": pl.Int64},
            orient="row",
        )
    else:
        mat_cands = pl.DataFrame(
            schema={"qid": pl.Int64, "ik14": pl.String, "formula": pl.String, "row": pl.Int64, "_orig_idx": pl.Int64}
        )

    pack_queries = pl.DataFrame(
        {"qid": list(q_scans_clean.keys()), "spectra": list(q_scans_clean.values())},
        schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)},
    )
    return packed_dir, spectra_dir, mat_cands, pack_queries


def score_cands_with_specuni(
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    ckpt_path: Path,
    device: torch.device,
    *,
    workers: int = 4,
    batch_queries: int = 4,
    chunk_k: int = 32,
    s_max: int = 12,
    max_frags_per_unit: int = 120_000,
    work_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Score arbitrary `(qid, ik14, smiles, formula)` rows with `SpecUni` (NoRAG, FP16).

    Returns ``(specuni_score, specuni_fwd, specuni_p_absent, telemetry)`` aligned 1:1 with ``cands_df``.
    """
    t0 = time.monotonic()
    n_total = cands_df.height
    sc_out = np.full(n_total, np.nan, dtype=np.float64)
    fw_out = np.full(n_total, np.nan, dtype=np.float64)
    pa_out = np.full(n_total, np.nan, dtype=np.float64)
    if n_total == 0:
        return sc_out, fw_out, pa_out, {"wall_s": 0.0, "rows_scored": 0, "rows_total": 0}

    cleanup = work_dir is None
    tmp_dir = Path(tempfile.mkdtemp(prefix="specuni_c3_")) if work_dir is None else Path(work_dir)
    try:
        t_pack = time.monotonic()
        packed_dir, spectra_dir, mat_cands, pack_queries = pack_cands_and_spectra(
            cands_df, q_to_spectra, spectra_store, tmp_dir, workers=workers, max_peaks=160
        )
        pack_s = round(time.monotonic() - t_pack, 2)

        if mat_cands.height > 0:
            # score_specuni_live expects unique (qid, ik14); deduplicate defensively and scatter back
            dedup = mat_cands.unique(["qid", "ik14"], keep="first", maintain_order=True)
            su_sc, _su_nr, su_fw, su_pa, tel = score_specuni_live(
                ckpt_path,
                packed_dir,
                spectra_dir,
                dedup.select("qid", "ik14", "formula", "row"),
                pack_queries,
                None,
                device,
                id_col="qid",
                chunk_k=chunk_k,
                batch_queries=batch_queries,
                s_max=s_max,
                use_tta=False,
                max_frags_per_unit=max_frags_per_unit,
            )
            scored_map = dedup.select("qid", "ik14").with_columns(
                __sc=pl.Series(su_sc, dtype=pl.Float64),
                __fw=pl.Series(su_fw, dtype=pl.Float64),
                __pa=pl.Series(su_pa, dtype=pl.Float64),
            )
            joined = mat_cands.select("qid", "ik14", "_orig_idx").join(
                scored_map, on=["qid", "ik14"], how="left", maintain_order="left"
            )
            idx = joined["_orig_idx"].to_numpy()
            sc_out[idx] = joined["__sc"].to_numpy()
            fw_out[idx] = joined["__fw"].to_numpy()
            pa_out[idx] = joined["__pa"].to_numpy()
        else:
            tel = {"wall_s": 0.0, "peak_vram_gib": 0.0, "rows_scored": 0}
    finally:
        if cleanup:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    tel = dict(tel)
    tel["pack_s"] = pack_s
    tel["total_wall_s"] = round(time.monotonic() - t0, 2)
    tel["rows_scored"] = int(np.isfinite(sc_out).sum())
    tel["rows_total"] = int(n_total)
    return sc_out, fw_out, pa_out, tel


def eval_rerank_metrics(df: pl.DataFrame, n_queries: int, score_col: str) -> dict:
    """Exact MRR@25, Top-1, Top-5, Top-25, reach for a candidate table sorted descending by `score_col`."""
    hits_df = df.filter(pl.col("is_true"))
    if hits_df.is_empty():
        return {"reach": 0, "top1": 0, "top5": 0, "top25": 0, "mrr25": 0.0}
    ranked = (
        df.with_columns(pl.col(score_col).cast(pl.Float64).fill_nan(None).alias("__sc"))
        .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(rank=pl.col("__sc").cum_count().over("qid"))
        .filter(pl.col("is_true"))
        .group_by("qid")
        .agg(pl.col("rank").min().alias("rank"))
    )
    ranks = ranked["rank"].to_numpy()
    top1 = int((ranks <= 1).sum())
    top5 = int((ranks <= 5).sum())
    top25 = int((ranks <= 25).sum())
    mrr25 = float(np.sum(np.where(ranks <= 25, 1.0 / ranks, 0.0)) / max(int(n_queries), 1))
    return {
        "reach": int(len(ranks)),
        "top1": top1,
        "top5": top5,
        "top25": top25,
        "mrr25": round(mrr25, 5),
    }


def eval_goodhart_audit(
    audit_df: pl.DataFrame,
    score_col: str,
    *,
    compute_tanimoto_rho: bool = True,
) -> dict:
    """Compute Goodhart rate (`max decoy > truth`), truth Top-1/Top-3/MRR, margin, and decoy Tanimoto rho.

    `audit_df` must contain `qid`, `smiles`, `is_true`, and `score_col`, with exactly 1 truth row
    and `>= 1` decoy rows per miss query.
    """
    RDLogger.DisableLog("rdApp.*")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) if compute_tanimoto_rho else None

    n_misses = 0
    goodhart_cnt = 0
    top1_cnt = 0
    top3_cnt = 0
    rr_sum = 0.0
    margins: list[float] = []
    rhos: list[float] = []

    for _qid, g in audit_df.group_by("qid", maintain_order=True):
        scores = g[score_col].cast(pl.Float64).to_numpy()
        is_t = g["is_true"].to_numpy()
        if not is_t.any() or (~is_t).sum() == 0:
            continue
        t_idx = int(np.flatnonzero(is_t)[0])
        t_sc = float(scores[t_idx])
        d_mask = ~is_t
        d_scores = scores[d_mask]
        if not np.isfinite(t_sc) or not np.isfinite(d_scores).any():
            continue
        valid_d = d_scores[np.isfinite(d_scores)]
        n_misses += 1
        max_d = float(valid_d.max())
        margin = t_sc - max_d
        margins.append(margin)
        rank = 1 + int((valid_d > t_sc).sum())
        if max_d > t_sc:
            goodhart_cnt += 1
        if rank == 1:
            top1_cnt += 1
        if rank <= 3:
            top3_cnt += 1
        rr_sum += 1.0 / rank

        if mgen is not None and len(valid_d) >= 4:
            smiles = g["smiles"].to_list()
            t_mol = Chem.MolFromSmiles(smiles[t_idx])
            if t_mol is not None:
                t_fp = mgen.GetFingerprint(t_mol)
                d_tans = []
                d_scs = []
                for smi, sc, isn in zip(smiles, scores.tolist(), is_t.tolist(), strict=True):
                    if isn or not np.isfinite(sc):
                        continue
                    dm = Chem.MolFromSmiles(smi)
                    if dm is None:
                        continue
                    d_tans.append(float(DataStructs.TanimotoSimilarity(t_fp, mgen.GetFingerprint(dm))))
                    d_scs.append(float(sc))
                if len(d_tans) >= 4 and np.std(d_tans) > 0 and np.std(d_scs) > 0:
                    rho, _ = spearmanr(d_scs, d_tans)
                    if np.isfinite(rho):
                        rhos.append(float(rho))

    if n_misses == 0:
        return {"n_misses": 0}
    out = {
        "n_misses": n_misses,
        "goodhart_count": goodhart_cnt,
        "goodhart_rate": round(goodhart_cnt / n_misses, 4),
        "truth_top1": round(top1_cnt / n_misses, 4),
        "truth_top3": round(top3_cnt / n_misses, 4),
        "truth_mrr": round(rr_sum / n_misses, 5),
        "median_margin": round(float(np.median(margins)), 4),
    }
    if rhos:
        rhos_np = np.asarray(rhos, dtype=np.float64)
        out["decoy_tan_rho_med"] = round(float(np.median(rhos_np)), 4)
        out["decoy_tan_rho_pos_share"] = round(float((rhos_np > 0).mean()), 4)
        out["decoy_tan_rho_n"] = int(len(rhos_np))
    return out
