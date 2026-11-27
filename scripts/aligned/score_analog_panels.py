"""Score an analog-conditioned writer checkpoint across all 5 evaluation panels in multiple analog modes
(`analog_mixed`, `analog_noe180`, `blind`, `placebo`) in a single GPU lease (one model load, shared CUDA graph pool):

  1. `w1_all`: W1 shortlist (1.37M rows, `writer_canon`) -> board-matched dev mix (`boardw` + `+2q`)
  2. `clean_z`: novel_z `z_np + z_other` whole buckets (1.91M rows, `writer_canon`, `writer_prior`, `writer_pmi`)
  3. `np500`: np500 DB same-formula pools (303k rows: right spectra with prior, plus `perm` & `top30` on `analog_mixed` and `blind`)
  4. `h1`: CASMI 2022 external panel (52k rows across 105 queries: full spectra with prior, plus `top30` on `analog_mixed` and `blind`)

Every analog lookup uses the leak-free query-level `eval_analogs/*.parquet` tables built strictly from each query's
exposed `<= 9` spectra against `clean_lib`. `placebo` cyclically shifts the query analog list by +17 queries (so every
query receives real-distribution analogs from a different query) to separate true ModiFinder/scaffold transfer from
any prior/distribution shift.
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
from casmi.aligned.analog_store import AnalogStore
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
PLACEBO_SHIFT = 17


def _bounds(qid: np.ndarray) -> np.ndarray:
    b = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    assert len(b) - 1 == len(np.unique(qid)), "table rows must be grouped by query"
    return b


def _load_analog_map(store_path: Path, name: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    df = pl.read_parquet(store_path / "eval_analogs" / f"{name}.parquet")
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for qid, nb, sf, sl in df.iter_rows():
        out[int(qid)] = (
            np.asarray(nb, np.int32),
            np.stack([np.asarray(sf, np.float32), np.asarray(sl, np.float32)], -1),
        )
    return out


def _make_analogs_arg(
    mode: str,
    an_store: AnalogStore | None,
    ref_pack: WriterPack,
    panel_base: str,
    qids_ord: list[int],
    store_path: Path | None,
) -> tuple[AnalogStore, list[tuple[np.ndarray, np.ndarray]], WriterPack] | None:
    if mode == "blind" or an_store is None or store_path is None:
        return None
    name = f"{panel_base}_noe180" if mode == "analog_noe180" else panel_base
    by_q = _load_analog_map(store_path, name)
    empty = (np.full(0, -1, np.int32), np.zeros((0, 2), np.float32))
    an_list = [by_q.get(int(q), empty) for q in qids_ord]
    if mode == "placebo" and len(an_list) > 1:
        shift = PLACEBO_SHIFT % len(an_list) or 1
        an_list = an_list[shift:] + an_list[:shift]
    return (an_store, an_list, ref_pack)


def _external_acquired(spectra: SpectrumStore, q_spectra: list[np.ndarray], vocab, peaks: int) -> tuple[Acquired, list[np.ndarray]]:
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


def score_w1_all(model, pack: WriterPack, reader_no_prior: ListReader, mode: str,
                 an_store: AnalogStore | None, store_path: Path | None, out: Path) -> dict:
    t0 = time.monotonic()
    store = Candidates(CANDS["w1_all"])
    t = pl.read_parquet(W1_SHORT, columns=["qid", "ik14"])
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = _bounds(qid)
    mol_id = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    ev = pack.queries.filter(set="eval")
    by_mol_sp = {int(m): np.asarray(rows, np.int64) for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pqid = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}
    qids_w1 = [int(q) for q in qid[bounds[:-1]]]
    spectra = [by_mol_sp.get(int(mol_id[q])) for q in qids_w1]
    pack_qids = [by_mol_pqid.get(int(mol_id[q]), -1) for q in qids_w1]
    analogs = _make_analogs_arg(mode, an_store, pack, "eval", pack_qids, store_path)
    formula = store.formula[cand]
    scores = reader_no_prior.read(
        plan(pack, model.config, store, cand, bounds, spectra, formula, random=False, analogs=analogs),
        log=lambda m: print(f"[{mode}/w1_all] {m}, {time.monotonic() - t0:.0f}s", flush=True),
    )
    t.with_columns(q=pl.Series(scores["writer_canon"]).fill_nan(None)).write_parquet(out / "w1_all_q.parquet")
    return {"rows": t.height, "scored": int(np.isfinite(scores["writer_canon"]).sum()), "seconds": time.monotonic() - t0}


def score_clean_z(model, pack: WriterPack, reader_prior: ListReader, mode: str,
                  an_store: AnalogStore | None, store_path: Path | None, out: Path) -> dict:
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
    qids_ord = [int(q) for q in qid[bounds[:-1]]]
    queries = [by_q[q] for q in qids_ord]
    formula = np.zeros((t.height, pack.m_formula.shape[1]), np.int16)
    for g, (mol, _) in enumerate(queries):
        formula[bounds[g] : bounds[g + 1]] = pack.m_formula[mol]
    analogs = _make_analogs_arg(mode, an_store, pack, "clean_z", qids_ord, store_path)
    scores = reader_prior.read(
        plan(pack, model.config, store, cand, bounds, [rows for _, rows in queries], formula, random=False, analogs=analogs),
        log=lambda m: print(f"[{mode}/clean_z] {m}, {time.monotonic() - t0:.0f}s", flush=True),
    )
    t.with_columns(
        writer_canon=pl.Series(scores["writer_canon"]).fill_nan(None),
        writer_prior=pl.Series(scores["writer_prior"]).fill_nan(None),
        writer_pmi=pl.Series(scores["writer_pmi"]).fill_nan(None),
    ).write_parquet(out / "clean_z.parquet")
    return {"rows": t.height, "queries": len(queries), "scored": int(np.isfinite(scores["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def score_np500(model, pack: WriterPack, cands_dir: Path, reader_prior: ListReader, reader_no_prior: ListReader,
                mode: str, an_store: AnalogStore | None, store_path: Path | None, out: Path, *, perm_k64: bool = False) -> dict:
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
    cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS
    analogs = _make_analogs_arg(mode, an_store, pack, "np500", qids_ord, store_path)

    acq_full, sp_right = _external_acquired(sp_store, raw_right, pack.vocab, peaks=cap)
    s_right = reader_prior.read(
        plan(acq_full, model.config, store, cand, bounds, sp_right, formula, random=False, analogs=analogs),
        log=lambda m: print(f"[{mode}/np500 right] {m}, {time.monotonic() - t0:.0f}s", flush=True),
    )
    cols = {
        "writer_canon": pl.Series(s_right["writer_canon"]).fill_nan(None),
        "writer_prior": pl.Series(s_right["writer_prior"]).fill_nan(None),
        "writer_pmi": pl.Series(s_right["writer_pmi"]).fill_nan(None),
    }
    if mode in ("analog_mixed", "analog_noe180", "blind"):
        use = np.arange(t.height)
        if perm_k64:
            from scripts.aligned.pmi_margin_eval import nominal_rows

            table = NP500_DIR / "table_perm"
            roster = nominal_rows(table / "table.parquet", table / "scores/kin2.parquet")
            aligned = t.with_row_index("input_row").join(roster, on=["qid", "ik14"], how="semi")
            use = aligned["input_row"].sort().to_numpy()
            if not len(use) or len(use) != len(roster):
                raise ValueError("strict permutation nomination is outside the NP500 writer roster")
        perm_qid = qid[use]
        perm_bounds = _bounds(perm_qid)
        raw_perm = [np.asarray(q_perm[int(q)], np.int64) for q in perm_qid[perm_bounds[:-1]]]
        acq_perm, sp_perm = _external_acquired(sp_store, raw_perm, pack.vocab, peaks=cap)
        s_perm = reader_no_prior.read(
            plan(acq_perm, model.config, store, cand[use], perm_bounds, sp_perm, formula[use], random=False, analogs=None),
            log=lambda m: print(f"[{mode}/np500 perm] {m}, {time.monotonic() - t0:.0f}s", flush=True),
        )
        perm = np.full(t.height, np.nan, dtype=np.float64)
        perm[use] = s_perm["writer_canon"]
        acq_t30, sp_t30 = _external_acquired(sp_store, raw_right, pack.vocab, peaks=30)
        s_t30 = reader_no_prior.read(
            plan(acq_t30, model.config, store, cand, bounds, sp_t30, formula, random=False, analogs=analogs),
            log=lambda m: print(f"[{mode}/np500 top30] {m}, {time.monotonic() - t0:.0f}s", flush=True),
        )
        cols["writer_perm"] = pl.Series(perm).fill_nan(None)
        cols["writer_top30"] = pl.Series(s_t30["writer_canon"]).fill_nan(None)
    t.with_columns(**cols).write_parquet(out / "np500_db.parquet")
    return {"rows": t.height, "queries": len(qids_ord), "scored": int(np.isfinite(s_right["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def score_h1(model, pack: WriterPack, cands_dir: Path, reader_prior: ListReader, reader_no_prior: ListReader,
             mode: str, an_store: AnalogStore | None, store_path: Path | None, out: Path) -> dict:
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
    analogs = _make_analogs_arg(mode, an_store, pack, "h1", qids_ord, store_path)

    acq_full, sp_full = _external_acquired(sp_store, raw_sp, pack.vocab, peaks=cap)
    s_full = reader_prior.read(
        plan(acq_full, model.config, store, cand, bounds, sp_full, formula, random=False, analogs=analogs),
        log=lambda m: print(f"[{mode}/h1 full] {m}, {time.monotonic() - t0:.0f}s", flush=True),
    )
    cols = {
        "writer_canon": pl.Series(s_full["writer_canon"]).fill_nan(None),
        "writer_prior": pl.Series(s_full["writer_prior"]).fill_nan(None),
        "writer_pmi": pl.Series(s_full["writer_pmi"]).fill_nan(None),
    }
    if mode in ("analog_mixed", "analog_noe180", "blind"):
        acq_t30, sp_t30 = _external_acquired(sp_store, raw_sp, pack.vocab, peaks=30)
        s_t30 = reader_no_prior.read(
            plan(acq_t30, model.config, store, cand, bounds, sp_t30, formula, random=False, analogs=analogs),
            log=lambda m: print(f"[{mode}/h1 top30] {m}, {time.monotonic() - t0:.0f}s", flush=True),
        )
        cols["writer_top30"] = pl.Series(s_t30["writer_canon"]).fill_nan(None)
    t.with_columns(**cols).write_parquet(out / "h1.parquet")
    return {"rows": t.height, "queries": len(qids_ord), "scored": int(np.isfinite(s_full["writer_canon"]).sum()),
            "seconds": time.monotonic() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--cands", type=Path, required=True)
    ap.add_argument("--analog-store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", default="analog_mixed,analog_noe180,blind,placebo")
    ap.add_argument("--panels", default="w1_all,clean_z,np500,h1")
    ap.add_argument("--np500-perm-k64", action="store_true",
                    help="Score only actual permuted Kin2 K64 nominations on the NP500 swap pass")
    args = ap.parse_args()

    t0 = time.monotonic()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    torch.set_float32_matmul_precision("high")
    model, state, device = _cuda(args.run)
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store) if model.config.context > 0 else None

    pool = torch.cuda.graph_pool_handle()
    reader_prior = ListReader(model, device, lambda: pool, prior=True)
    reader_no_prior = ListReader(model, device, lambda: pool, prior=False)
    report: dict = {"run": str(args.run), "step": int(state["step"]), "context": int(model.config.context),
                    "np500_perm_k64": args.np500_perm_k64, "modes": {}}

    with usage.Scope() as scope, torch.inference_mode():
        for mode in modes:
            mode_dir = args.out / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            mrep: dict = {}
            if "w1_all" in panels:
                mrep["w1_all"] = score_w1_all(model, pack, reader_no_prior, mode, an_store, args.analog_store, mode_dir)
            if "clean_z" in panels:
                mrep["clean_z"] = score_clean_z(model, pack, reader_prior, mode, an_store, args.analog_store, mode_dir)
            if "np500" in panels:
                mrep["np500"] = score_np500(model, pack, args.cands, reader_prior, reader_no_prior, mode,
                                             an_store, args.analog_store, mode_dir, perm_k64=args.np500_perm_k64)
            if "h1" in panels:
                mrep["h1"] = score_h1(model, pack, args.cands, reader_prior, reader_no_prior, mode, an_store, args.analog_store, mode_dir)
            report["modes"][mode] = mrep

    report["seconds"] = time.monotonic() - t0
    report["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["scope"] = scope.report()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(modes)
    (args.out / f"summary_{tag}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
