"""Arm 2 of pre-registration A: the per-peak-gate forward model (runs/forward/fgate_v1) on arm 1's shortlist.

Two extra Stage-2 scores on the sf_lists_a shortlist (data/tmp/chain_sf_20261109/sf/shortlist.parquet):
  fg.fwd_ll       the model's own likelihood (`fg_ll` of casmi.studies.fgate_standalone)
  fg.fwd_readout  W1's per-peak readout protocol (casmi.forward.readout of the W1 tree: Stage 2's folds, listwise
                  over the query's scored shortlist, popularity weights, np/pub) on fgate's gate-free densities, with
                  the two cross-candidate features replaced by the rival5 context of casmi.studies.readout_context:
                  relative to the mean of the 5 strongest *other* same-formula shortlist candidates at the peak
                  (floored at -30), reach over those others.
The readout_context study itself fits only truth-present formula groups, with a per-group loss; a Stage-2 feature
has to exist for every shortlist row without reading the labels, hence W1's protocol with the study's context.

    fgate.py split            CPU   sf shortlist -> PARTS chunks of whole queries, balanced by candidate-spectra
    fgate.py score K          GPU   main src: forward_scores_with_peaks on chunk K
    fgate.py union            CPU   main src: one peak dump of the chunks + rival5 rel / reach per density
    fgate.py readout          GPU   W1 tree: the readout fit, out of fold -> fg/scores/fgate.parquet
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/tmp/chain_sf_20261109"
E = ROOT / "data/eval_v2g"
A = D / "fg"
KEYS = ["qid", "ik14"]
PARTS = 5
CKPT = ROOT / "runs/forward/fgate_v1/best.pt"
UNION = A / "peaks/union"


def split() -> None:
    from casmi.queries import read_queries

    short = pl.read_parquet(D / "sf/shortlist.parquet")
    ns = read_queries(ROOT / "data/splits/queries.parquet").select("qid", pl.col("spectra").list.len().alias("ns"))
    load = short.join(ns, on="qid", how="left").group_by("qid", maintain_order=True).agg(pl.col("ns").sum())
    cut = np.cumsum(load["ns"].to_numpy()) / load["ns"].sum()
    part = dict(zip(load["qid"].to_list(), np.minimum((cut * PARTS - 1e-9).astype(int), PARTS - 1).tolist(), strict=True))
    p = short["qid"].replace_strict(part).to_numpy()
    (A / "cands").mkdir(parents=True, exist_ok=True)
    stats = {}
    for k in range(PARTS):
        chunk = short.filter(pl.Series(p == k)).select(*KEYS, "smiles")
        chunk.write_parquet(A / f"cands/chunk{k}.parquet")
        stats[k] = {"rows": chunk.height, "queries": chunk["qid"].n_unique()}
    print(json.dumps(stats))


def score(k: int) -> None:
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    use_expandable_segments()
    start = time.monotonic()
    part = pl.read_parquet(A / f"cands/chunk{k}.parquet")
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    spectra = {int(q): [int(s) for s in sp] for q, sp in queries.select("qid", "spectra").iter_rows()}
    used = {q: spectra[q] for q in part["qid"].unique().to_list()}
    forward_scores_with_peaks(CKPT, part, used, SpectrumStore(ROOT / "data/corpus/spectra_store"), 2,
                              peaks=A / f"peaks/part{k}")
    print(json.dumps({"part": k, "rows": part.height, "queries": len(used), "seconds": time.monotonic() - start}), flush=True)


def union() -> None:
    from casmi.studies.readout_context import contexts, grouped

    parts = [A / f"peaks/part{k}" for k in range(PARTS)]
    tmp = UNION.with_name(".union")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    assert len({(p / "max_peaks.txt").read_text() for p in parts}) == 1
    shutil.copy2(parts[0] / "max_peaks.txt", tmp / "max_peaks.txt")
    dens = np.concatenate([np.load(p / "dens.npy") for p in parts])
    desc = np.concatenate([np.load(p / "desc.npy") for p in parts])
    w = np.concatenate([np.load(p / "w.npy") for p in parts])
    cands, queries, scores, c0, q0 = [], [], [], 0, 0
    for p in parts:
        cands.append(pl.read_parquet(p / "cands.parquet").with_columns(pl.col("peak_off") + c0))
        queries.append(pl.read_parquet(p / "queries.parquet").with_columns(pl.col("peak_off") + q0))
        scores.append(pl.read_parquet(p / "scores.parquet"))
        c0 += len(np.load(p / "dens.npy", mmap_mode="r"))
        q0 += len(np.load(p / "w.npy", mmap_mode="r"))
    cands, queries, scores = pl.concat(cands), pl.concat(queries), pl.concat(scores)
    short = pl.read_parquet(D / "sf/shortlist.parquet", columns=[*KEYS, "formula"])
    assert cands.select(KEYS).sort(KEYS).equals(short.select(KEYS).sort(KEYS)), "the chunks are not the shortlist"
    assert queries["qid"].is_unique().all() and c0 == len(dens) and q0 == len(w) == len(desc)

    # rival5 context over the supported rows of each (query, formula) group of the shortlist; no labels read.
    t = (short.join(cands, on=KEYS, how="left", maintain_order="left").join(scores.select(*KEYS, "fwd_ll"), on=KEYS,
                                                                           how="left", maintain_order="left")
         .with_columns(supported=(pl.col("peak_off").is_not_null() & pl.col("fwd_ll").is_not_null()
                                  & (pl.col("n_peaks") > 0)).fill_null(False),
                       group=pl.struct("qid", "formula").rank("dense").cast(pl.Int64) - 1))
    sup = np.flatnonzero(t["supported"].to_numpy())
    ids = t["group"].to_numpy()
    n_ctx = int(ids.max()) + 1
    off = t["peak_off"].fill_null(0).to_numpy().astype(np.int64)
    npk = t["n_peaks"].fill_null(0).to_numpy().astype(np.int64)
    assert npk[sup].sum() == len(dens), "supported rows do not tile dens.npy"
    ctx_start, ctx_rows = grouped(ids, sup, n_ctx)
    rel, reach = contexts(dens.astype(np.float32), off, npk, ctx_start, ctx_rows, ctx_start, ctx_rows, off[ctx_rows],
                          np.ones(len(ctx_rows), np.bool_), 1, np.zeros(1, np.float32), np.full(n_ctx, -1, np.int64),
                          len(dens))
    np.save(tmp / "dens.npy", dens)
    np.save(tmp / "desc.npy", desc)
    np.save(tmp / "w.npy", w)
    np.save(tmp / "rel.npy", rel.astype(np.float16))
    np.save(tmp / "reach.npy", reach.astype(np.float16))
    cands.write_parquet(tmp / "cands.parquet")
    queries.write_parquet(tmp / "queries.parquet")
    shutil.rmtree(UNION, ignore_errors=True)
    tmp.rename(UNION)
    (A / "scores").mkdir(exist_ok=True)
    scores.select(*KEYS, "fwd_ll").write_parquet(A / "scores/fg_ll.parquet")
    size = t.filter("supported").group_by("group").len()["len"]
    fin = np.isfinite(rel)
    stats = {"rows": t.height, "supported": len(sup), "densities": len(dens), "groups": n_ctx,
             "supported_rows_in_singleton_groups": int((size == 1).sum()),
             "rel_finite_share": float(fin.mean()), "rel_mean_finite": float(rel[fin].mean()), "reach_mean": float(reach.mean())}
    (D / "checks/fgate_union.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


def readout() -> None:
    import torch

    import casmi.forward.readout as R

    class Rival5Table(R.PeakTable):
        """W1's table with `rel` and `reach` read from the precomputed rival5 context (aligned with dens.npy)."""

        def _contrast(self, device, chunk: int = 64) -> None:
            self.rel = torch.from_numpy(np.load(UNION / "rel.npy")).to(device)
            self.reach5 = torch.from_numpy(np.load(UNION / "reach.npy")).to(device)

        def features(self, rows, cand, dpos, qpos):
            d = self.dens[dpos].float()
            return torch.cat([torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(self.rel[dpos].float() / 8),
                                           self.reach5[dpos].float()], 1), self.desc[qpos]], 1)

    R.PeakTable = Rival5Table
    out = A / "scores/readout_rival5.parquet"
    sys.argv = ["casmi.forward.readout", "--peaks", str(UNION), "--scores", str(A / "scores/fg_ll.parquet"),
                "--pool", str(E / "pool.parquet"), "--rerank", str(D / "sf/ranked_stage1.parquet"),
                "--train-pools", "np=1", "pub=1", "--out", str(out), "--model-out", str(A / "models/readout_rival5.pt")]
    R.main()
    t = pl.read_parquet(A / "scores/fg_ll.parquet").join(pl.read_parquet(out), on=KEYS, how="left")
    assert t.height == pl.read_parquet(D / "sf/shortlist.parquet", columns=KEYS).height
    t.select(*KEYS, "fwd_ll", "fwd_readout").write_parquet(A / "scores/fgate.parquet")
    print(t.select(pl.len(), pl.col("fwd_ll").null_count().alias("ll_null"), pl.col("fwd_readout").null_count().alias("ro_null")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "score", "union", "readout"])
    ap.add_argument("k", nargs="?", type=int)
    a = ap.parse_args()
    {"split": split, "score": lambda: score(a.k), "union": union, "readout": readout}[a.cmd]()
