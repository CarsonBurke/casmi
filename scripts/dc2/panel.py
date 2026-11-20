"""A c2 checkpoint's served read of every roster identity of a held series panel (Enveda, NP).

    PYTHONPATH=src python scripts/dc2/panel.py spell PANEL OUT              # CPU: the panel's candidate store
    PYTHONPATH=src python scripts/dc2/panel.py read RUN PANEL CANDS OUT     # GPU (mlq): RUN/best.pt on every identity
    PYTHONPATH=src python scripts/dc2/panel.py twoterm PANEL OUT ARM=READ_DIR ...  # CPU: standalone q + c b, cross-fit

PANEL is `data/bench/<panel>` (catalogue-v1/rosters.parquet, input-v1/input/{queries.parquet,spectra_store}). A query's
candidates are its formula's identity representatives in the panel's isomer store (`casmi.e2s.isomers`, unmasked;
rows r in [isomer_start, isomer_stop) with ident[r] == r; the roster's metric identities). Drawings of one identity
are one structure, so the representative's read is the identity's.

The read is the served one, `casmi.aligned.serve.likelihoods`: each structure's RDKit canonical spelling
(`write_candidates`), read by `ListReader` with the formula-only pass, the query's own spectra (known adducts) and its
formula, at `casmi.device.amp_dtype` precision. `spell` builds the store once per panel on the CPU, so the GPU jobs
read it. Writes OUT/eval.parquet: (qid, isomer_row, q_cond, q_prior), the panel's score join, which
`scripts/dc2/twoterm.py --join qid isomer_row` reads; and OUT/read.json (cost, coverage).

`twoterm` is the standalone half of the two-term sweep on a panel, which needs no stage 2: PMI + w b (PMI = q_cond -
q_prior, b = q_prior, w = 1 is q) over every identity, the truth being the roster's catalogue_row (its own identity
representative). RR@25 counts ties half and an unscored truth as 0. w is cross-fitted over 5 folds by a hash of the
truth formula (`twoterm.FOLDS`), as on bench v3. The fused half reads stage 2 from bench's incumbent pack.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
ISOMERS = ROOT / "data/e2s/isomers"
WORKERS = 8


def roster(panel: Path) -> pl.DataFrame:
    """(qid, formula, spectra): the panel's queries in qid order, each with its own spectrum-store rows."""
    r = pl.read_parquet(panel / "catalogue-v1/rosters.parquet").select("qid", "formula", "molecule_id",
                                                                         "isomer_start", "isomer_stop")
    q = pl.read_parquet(panel / "input-v1/input/queries.parquet", columns=["molecule_id", "spectra"])
    return r.join(q, on="molecule_id", how="left", validate="1:1").sort("qid")


def pairs(panel: Path) -> tuple[pl.DataFrame, dict]:
    """(qid, isomer_row, formula, smiles) per roster identity, grouped by query; the store's build."""
    from casmi.e2s.isomers import IsomerStore

    store = IsomerStore.open(ISOMERS, unmasked=True)
    manifest = json.loads((panel / "catalogue-v1/manifest.json").read_text())
    if store.meta["build"] != manifest["isomer_store"]:
        raise ValueError(f"isomer store {store.meta['build']} is not the roster's {manifest['isomer_store']}")
    t = roster(panel)
    qid, row, formula = [], [], []
    for q, f, a, b in t.select("qid", "formula", "isomer_start", "isomer_stop").iter_rows():
        reps = a + np.flatnonzero(store.ident[a:b] == np.arange(a, b))
        qid.append(np.full(len(reps), q, np.uint32))
        row.append(reps)
        formula += [f] * len(reps)
    rows = np.concatenate(row)
    out = pl.DataFrame({"qid": np.concatenate(qid), "isomer_row": rows.astype(np.int64), "formula": formula})
    expected = pl.read_parquet(panel / "catalogue-v1/rosters.parquet", columns=["qid", "metric_identities"])
    got = out.group_by("qid").len().join(expected, on="qid")
    if not (got["len"] == got["metric_identities"]).all():
        raise ValueError("identity representatives differ from the roster's metric identities")
    return out, {"isomer_store": store.meta["build"], "store": store}


def spell(panel: Path, out: Path) -> None:
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import write_candidates

    start = time.monotonic()
    t, meta = pairs(panel)
    unique = t.select("isomer_row").unique().sort("isomer_row")
    smiles = meta["store"].smiles(unique["isomer_row"].to_numpy())
    rows = unique.select(ik14=pl.col("isomer_row").cast(pl.String)).with_columns(smiles=pl.Series(smiles))
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        written = write_candidates(out / "cands", rows, vocab().tokens, 0, WORKERS)
    report = {"pairs": t.height, "structures": unique.height, "isomer_store": meta["isomer_store"], **written,
              "seconds": time.monotonic() - start, "scope": scope.report()}
    (out / "spell.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, default=str), flush=True)


def read(run: Path, panel: Path, cands: Path, out: Path) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.score import Candidates, ListReader, plan
    from casmi.aligned.serve import Served
    from casmi.inverse.annotate import formula_counts
    from casmi.receipt import file_digest
    from casmi.spectra import SpectrumStore

    start = time.monotonic()
    t, meta = pairs(panel)
    spell_report = json.loads((cands.parent / "spell.json").read_text())
    if spell_report["isomer_store"] != meta["isomer_store"] or spell_report["pairs"] != t.height:
        raise ValueError("the candidate store was spelled for another roster")
    queries = roster(panel).select("qid", "spectra")
    served = Served.load(run, queries, SpectrumStore(panel / "input-v1/input/spectra_store"))
    store = Candidates(cands)
    c = store.rows(t["isomer_row"].cast(pl.String))
    formula = formula_counts(t["formula"].to_list())
    readable = (formula.sum(1) > 0) & store.canonical[c]
    r, c, formula = t.filter(pl.Series(readable)), c[readable], formula[readable]
    qid = r["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        reader = ListReader(served.model, served.device, prior=True)
        tic = time.monotonic()
        with torch.inference_mode():
            p = plan(served.acquired, served.model.config, store, c, bounds,
                     [served.own.get(int(q)) for q in qid[bounds[:-1]]], formula, random=False)
            scores = reader.read(p, log=lambda m: print(f"writer: {m}, {time.monotonic() - start:.0f}s", flush=True))
        read_s = time.monotonic() - tic
    # The GPU's work first, before anything can fail on it: the served columns (`serve.likelihoods`) per readable row.
    q_cond, q_prior = scores["writer_canon"], scores["writer_prior"]
    np.savez(out / "scores.npz", qid=qid, isomer_row=r["isomer_row"].to_numpy(), q_cond=q_cond, q_prior=q_prior)
    got = r.select("qid", "isomer_row", q_cond=pl.Series(q_cond), q_prior=pl.Series(q_prior))
    t.select("qid", "isomer_row").join(got, on=["qid", "isomer_row"], how="left", maintain_order="left").with_columns(
        pl.col("q_cond", "q_prior").fill_nan(None)).write_parquet(out / "eval.parquet")
    report = {"checkpoint": file_digest(Path(run) / "best.pt"), "step": served.step, "panel": str(panel),
              "pairs": t.height, "readable": int(readable.sum()), "scored": int(np.isfinite(q_cond).sum()),
              "precision": str(reader.steps[0].dtype).removeprefix("torch."), "batches": reader.batches,
              "gpu_s": reader.gpu_s, "read_s": read_s, "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "scope": scope.report(), "main": usage.process()}
    (out / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)


def truth_rr(t: pl.DataFrame, truth: pl.DataFrame, score: np.ndarray) -> np.ndarray:
    """Per query (truth's qid order), the truth identity's reciprocal rank by `score` among the query's identities,
    0 past 25 or when the truth is unscored; ties count half."""
    x = t.select("qid", "isomer_row", s=pl.Series(score).fill_nan(None))
    tr = x.join(truth, on=["qid", "isomer_row"], how="semi").select("qid", ts="s")
    r = (x.join(tr, on="qid", how="left").group_by("qid")
         .agg(rank=1 + (pl.col("s") > pl.col("ts")).sum() + 0.5 * ((pl.col("s") == pl.col("ts")).sum() - 1),
              ts=pl.col("ts").first()))
    rr = r.select("qid", rr=pl.when(pl.col("ts").is_null() | (pl.col("rank") > 25)).then(0.0)
                  .otherwise(1 / pl.col("rank")))
    return truth.select("qid").join(rr, on="qid", how="left")["rr"].fill_null(0.0).to_numpy()


def twoterm(panel: Path, out: Path, reads: dict[str, Path]) -> dict:
    import hashlib

    from twoterm import FOLDS, W

    from casmi.bench.__main__ import paired_intervals

    truth = (pl.read_parquet(panel / "catalogue-v1/rosters.parquet", columns=["qid", "catalogue_row", "formula"])
             .sort("qid").rename({"catalogue_row": "isomer_row"}))
    fold = np.array([int.from_bytes(hashlib.sha256(f.encode()).digest()[:8], "little") % FOLDS
                     for f in truth["formula"].to_list()])
    pq, summary = truth.select("qid"), {}
    for arm, read in reads.items():
        t = pl.read_parquet(read / "eval.parquet")
        q, b = t["q_cond"].fill_null(np.nan).to_numpy(), t["q_prior"].fill_null(np.nan).to_numpy()
        grid = {w: truth_rr(t, truth, q - b + w * b) for w in W}
        rr = np.stack([grid[w] for w in W], 1)
        cf, chosen = np.empty(len(truth)), []
        for k in range(FOLDS):
            held = fold == k
            best = int(np.argmax(rr[~held].mean(0)))
            cf[held] = rr[held, best]
            chosen.append(W[best])
        prior_alone = truth_rr(t, truth, b)
        pq = pq.with_columns(pl.Series(f"{arm}:q", grid[1.0]), pl.Series(f"{arm}:s_cf", cf),
                             pl.Series(f"{arm}:pmi", grid[0.0]), pl.Series(f"{arm}:b", prior_alone))
        summary[arm] = {"q": float(grid[1.0].mean()), "crossfit": float(cf.mean()), "chosen_w": chosen,
                        "pmi_alone": float(grid[0.0].mean()), "b_alone": float(prior_alone.mean()),
                        "grid": {str(w): float(grid[w].mean()) for w in W},
                        "scored": int(t["q_cond"].is_not_null().sum()), "rows": t.height}
        print(arm, json.dumps({k: v for k, v in summary[arm].items() if k != "grid"}), flush=True)
    strata = np.zeros(len(truth), np.int64)
    pairs = {}
    names = [c for c in pq.columns if c != "qid"]
    for i, x in enumerate(names):  # same order across arms, and each arm's orders against each other
        for y in names[i + 1:]:
            (ax, ox), (ay, oy) = x.split(":"), y.split(":")
            if ox == oy or ax == ay:
                d = (pq[x] - pq[y]).to_numpy()[:, None]
                pairs[f"{x} - {y}"] = {"delta": float(d.mean()), "ci95": paired_intervals(d, strata, 2000)[0].tolist()}
    out.mkdir(parents=True, exist_ok=True)
    pq.write_parquet(out / "queries.parquet")
    (out / "twoterm.json").write_text(json.dumps({"arms": summary, "paired": pairs}, indent=1) + "\n")
    for k, v in pairs.items():
        print(f"{k:<40} {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spell")
    s.add_argument("panel", type=Path)
    s.add_argument("out", type=Path)
    r = sub.add_parser("read")
    r.add_argument("run", type=Path)
    r.add_argument("panel", type=Path)
    r.add_argument("cands", type=Path, help="the panel's `spell` OUT/cands")
    r.add_argument("out", type=Path)
    t = sub.add_parser("twoterm")
    t.add_argument("panel", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("arms", nargs="+", help="ARM=READ_DIR")
    args = ap.parse_args()
    if args.cmd == "spell":
        spell(args.panel, args.out)
    elif args.cmd == "read":
        read(args.run, args.panel, args.cands, args.out)
    else:
        twoterm(args.panel, args.out, {k: Path(v) for k, v in (a.split("=", 1) for a in args.arms)})


if __name__ == "__main__":
    main()
