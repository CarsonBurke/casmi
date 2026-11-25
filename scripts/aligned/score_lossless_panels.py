"""Score one writer checkpoint across all lossless-A/B panels in a single GPU lease (one model load, shared
CUDA graph pool, high GPU busy share):
  1. `w1_all`: W1 shortlist (1.37M rows, `writer_canon`) -> board-matched dev mix (`boardw` + `+2q`)
  2. `clean_z`: novel_z `z_np + z_other` whole buckets (1.91M rows, `writer_canon`, `writer_prior`, `writer_pmi`)
  3. `np500`: np500 DB same-formula pools (303k rows: right spectra with prior, permuted spectra, and `top30` control)
  4. `h1`: CASMI 2022 external panel (52k rows across 105 queries: full spectra with prior, and `top30` control)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.holdout import NOVEL_Z
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired, WriterPack
from casmi.aligned.score import CANDS, Candidates, ListReader, _cuda, plan
from casmi.e2s.evaluate import SPLIT_QUERIES, W1_SHORT
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"


def _bounds(qid: np.ndarray) -> np.ndarray:
    b = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    assert len(b) - 1 == len(np.unique(qid)), "table rows must be grouped by query"
    return b


def score_w1_all(model, pack: WriterPack, reader_no_prior: ListReader, out: Path) -> dict:
    t0 = time.monotonic()
    store = Candidates(CANDS["w1_all"])
    t = pl.read_parquet(W1_SHORT, columns=["qid", "ik14"])
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = _bounds(qid)
    mol_id = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    ev = pack.queries.filter(set="eval")
    by_mol = {int(m): np.asarray(rows, np.int64) for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    spectra = [by_mol.get(int(mol_id[int(q)])) for q in qid[bounds[:-1]]]
    formula = store.formula[cand]
    scores = reader_no_prior.read(plan(pack, model.config, store, cand, bounds, spectra, formula, random=False),
                                  log=lambda m: print(f"[w1_all] {m}, {time.monotonic() - t0:.0f}s", flush=True))
    t.with_columns(q=pl.Series(scores["writer_canon"]).fill_nan(None)).write_parquet(out / "w1_all_q.parquet")
    return {"rows": t.height, "scored": int(np.isfinite(scores["writer_canon"]).sum()), "seconds": time.monotonic() - t0}


def score_clean_z(model, pack: WriterPack, reader_prior: ListReader, out: Path) -> dict:
    t0 = time.monotonic()
    where = CANDS["holdout"]
    store = Candidates(where)
    hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"]))
    keep_qids = set(hq["qid"].to_list())
    t = pl.read_parquet(where / "table.parquet", columns=["qid", "ik14", "is_true"]).filter(
        pl.col("qid").is_in(list(keep_qids))
    )
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = _bounds(qid)
    by_q = {int(q): (int(mol), np.asarray(rows, np.int64))
            for q, mol, rows in hq.select("qid", "mol", "spectra").iter_rows()}
    queries = [by_q[int(q)] for q in qid[bounds[:-1]]]
    formula = np.zeros((t.height, pack.m_formula.shape[1]), np.int16)
    for g, (mol, _) in enumerate(queries):
        formula[bounds[g] : bounds[g + 1]] = pack.m_formula[mol]
    scores = reader_prior.read(
        plan(pack, model.config, store, cand, bounds, [rows for _, rows in queries], formula, random=False),
        log=lambda m: print(f"[clean_z] {m}, {time.monotonic() - t0:.0f}s", flush=True),
    )
    t.with_columns(
        writer_canon=pl.Series(scores["writer_canon"]).fill_nan(None),
        writer_prior=pl.Series(scores["writer_prior"]).fill_nan(None),
        writer_pmi=pl.Series(scores["writer_pmi"]).fill_nan(None),
    ).write_parquet(out / "clean_z.parquet")
    return {"rows": t.height, "queries": len(queries), "scored": int(np.isfinite(scores["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def _external_acquired(spectra: SpectrumStore, q_spectra: list[np.ndarray], vocab, peaks: int) -> tuple[Acquired, list[np.ndarray]]:
    """Build `Acquired` over the union of referenced spectrum rows with valid adducts and remap query lists."""
    flat = np.unique(np.concatenate([s for s in q_spectra if len(s)])) if any(len(s) for s in q_spectra) else np.zeros(0, np.int64)
    valid = flat[spectra.adduct_id[flat] >= 0]
    remap = np.full(len(spectra), -1, np.int64)
    remap[valid] = np.arange(len(valid), dtype=np.int64)
    mapped = []
    for s in q_spectra:
        if len(s) == 0:
            mapped.append(np.zeros(0, np.int64))
        else:
            r = remap[s]
            mapped.append(r[r >= 0])
    return Acquired.of(spectra, valid, vocab, peaks=peaks), mapped


def score_np500(model, vocab, cands_dir: Path, reader_prior: ListReader, reader_no_prior: ListReader, out: Path) -> dict:
    t0 = time.monotonic()
    store = Candidates(cands_dir / "np500_db")
    t = pl.read_parquet(cands_dir / "np500_db/table.parquet")
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = _bounds(qid)
    formula = store.formula[cand]
    sp_store = SpectrumStore(NP500_SPECTRA)
    q_right = dict(pl.read_parquet(NP500_DIR / "queries.parquet").select("qid", "spectra").iter_rows())
    q_perm = dict(pl.read_parquet(NP500_DIR / "queries_perm.parquet").select("qid", "spectra").iter_rows())
    qids_ord = [int(q) for q in qid[bounds[:-1]]]
    raw_right = [np.asarray(q_right[q], np.int64) for q in qids_ord]
    raw_perm = [np.asarray(q_perm[q], np.int64) for q in qids_ord]
    cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS

    acq_full, sp_right = _external_acquired(sp_store, raw_right, vocab, peaks=cap)
    s_right = reader_prior.read(plan(acq_full, model.config, store, cand, bounds, sp_right, formula, random=False),
                                log=lambda m: print(f"[np500 right] {m}, {time.monotonic() - t0:.0f}s", flush=True))

    acq_perm, sp_perm = _external_acquired(sp_store, raw_perm, vocab, peaks=cap)
    s_perm = reader_no_prior.read(plan(acq_perm, model.config, store, cand, bounds, sp_perm, formula, random=False),
                                  log=lambda m: print(f"[np500 perm] {m}, {time.monotonic() - t0:.0f}s", flush=True))

    acq_t30, sp_t30 = _external_acquired(sp_store, raw_right, vocab, peaks=30)
    s_t30 = reader_no_prior.read(plan(acq_t30, model.config, store, cand, bounds, sp_t30, formula, random=False),
                                 log=lambda m: print(f"[np500 top30] {m}, {time.monotonic() - t0:.0f}s", flush=True))

    t.with_columns(
        writer_canon=pl.Series(s_right["writer_canon"]).fill_nan(None),
        writer_prior=pl.Series(s_right["writer_prior"]).fill_nan(None),
        writer_pmi=pl.Series(s_right["writer_pmi"]).fill_nan(None),
        writer_perm=pl.Series(s_perm["writer_canon"]).fill_nan(None),
        writer_top30=pl.Series(s_t30["writer_canon"]).fill_nan(None),
    ).write_parquet(out / "np500_db.parquet")
    return {"rows": t.height, "queries": len(qids_ord), "scored": int(np.isfinite(s_right["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def score_h1(model, vocab, cands_dir: Path, reader_prior: ListReader, reader_no_prior: ListReader, out: Path) -> dict:
    t0 = time.monotonic()
    store = Candidates(cands_dir / "h1")
    t = pl.read_parquet(cands_dir / "h1/table.parquet")
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = _bounds(qid)
    formula = store.formula[cand]
    sp_store = SpectrumStore(H1_DIR / "input/test/spectra_store")
    qs = read_queries(H1_DIR / "input/test/queries.parquet")
    q_sp = dict(qs.select("qid", "spectra").iter_rows())
    qids_ord = [int(q) for q in qid[bounds[:-1]]]
    raw_sp = [np.asarray(q_sp[q], np.int64) for q in qids_ord]
    cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS

    acq_full, sp_full = _external_acquired(sp_store, raw_sp, vocab, peaks=cap)
    s_full = reader_prior.read(plan(acq_full, model.config, store, cand, bounds, sp_full, formula, random=False),
                               log=lambda m: print(f"[h1 full] {m}, {time.monotonic() - t0:.0f}s", flush=True))

    acq_t30, sp_t30 = _external_acquired(sp_store, raw_sp, vocab, peaks=30)
    s_t30 = reader_no_prior.read(plan(acq_t30, model.config, store, cand, bounds, sp_t30, formula, random=False),
                                 log=lambda m: print(f"[h1 top30] {m}, {time.monotonic() - t0:.0f}s", flush=True))

    t.with_columns(
        writer_canon=pl.Series(s_full["writer_canon"]).fill_nan(None),
        writer_prior=pl.Series(s_full["writer_prior"]).fill_nan(None),
        writer_pmi=pl.Series(s_full["writer_pmi"]).fill_nan(None),
        writer_top30=pl.Series(s_t30["writer_canon"]).fill_nan(None),
    ).write_parquet(out / "h1.parquet")
    return {"rows": t.height, "queries": len(qids_ord), "scored": int(np.isfinite(s_full["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--cands", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", default="w1_all,clean_z,np500,h1")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    model, state, device = _cuda(args.run)
    pack = WriterPack(args.pack)
    if model.config.lossless and "peaks_kept" in pack.build and not pack.build.get("isotopes", False):
        raise ValueError(f"lossless model requires isotope-annotated 128-peak pack, got {args.pack}")

    pool = torch.cuda.graph_pool_handle()
    reader_prior = ListReader(model, device, lambda: pool, prior=True)
    reader_no_prior = ListReader(model, device, lambda: pool, prior=False, overlap=True)
    report: dict = {"run": str(args.run), "step": int(state["step"]), "lossless": bool(model.config.lossless), "panels": {}}

    with usage.Scope() as scope, torch.inference_mode():
        if "w1_all" in panels:
            report["panels"]["w1_all"] = score_w1_all(model, pack, reader_no_prior, args.out)
        if "clean_z" in panels:
            report["panels"]["clean_z"] = score_clean_z(model, pack, reader_prior, args.out)
        if "np500" in panels:
            report["panels"]["np500"] = score_np500(model, pack.vocab, args.cands, reader_prior, reader_no_prior, args.out)
        if "h1" in panels:
            report["panels"]["h1"] = score_h1(model, pack.vocab, args.cands, reader_prior, reader_no_prior, args.out)

    report["seconds"] = time.monotonic() - t0
    report["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["scope"] = scope.report()
    (args.out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
