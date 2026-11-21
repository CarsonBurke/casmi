"""CPU self-test of `casmi.inverse.embed` staging and reading, without the model.

Real bags, rosters and row mapping; synthetic embeddings, so the expected answer is known:
- "oracle": random unit vectors per embedded row; each bag's spectra are its truth's own catalogue vector, so every
  truth has model rank 1, and a served hit exactly when the roster holds it.
- "keyed": each embedded row's vector is a fixed function of its identity (the database row the embedder reads for
  a catalogue position, via `CatalogueBlocks`' own mapping; the SMILES for a non-catalogue row), spectra random.
  The expected ranks are recomputed from provenance alone (cat_row -> database row through the store, SMILES), not
  through the reader's dense mapping, so a rival mapped to the wrong embedding changes ranks.
Bags: the first 50 enveda bags, every np bag whose truth the served roster lacks (formula outside the window,
including an empty window), and np bags to 150 in all.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.inverse import embed
from casmi.roster import Roster

ROSTER = Path("data/roster/v2")
SPLITS = Path("data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits")
D = 32
FREQ = np.random.default_rng(1).uniform(1e-4, 1e-2, D)
PHASE = np.random.default_rng(2).uniform(0, 2 * np.pi, D)


def keyed(keys: np.ndarray) -> np.ndarray:
    """A unit vector per integer key, as the stored fp16 rounds it."""
    v = np.sin((keys.astype(np.float64) % 2**31)[:, None] * FREQ + PHASE)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)


def smiles_keys(smiles: pl.Series) -> np.ndarray:
    return smiles.hash(seed=7).to_numpy() % (2**31 - 1) + 2**40  # disjoint from database rows


def choose(roster: Roster) -> np.ndarray:
    prov = pl.scan_parquet(ROSTER / "provenance/np.parquet").group_by("qid").agg(pl.col("is_truth").any())
    with_truth = set(prov.filter("is_truth").select("qid").collect()["qid"].to_list())
    np_bags = roster.queries("np")["qid"].to_list()
    lacking = [q for q in np_bags if q not in with_truth]
    rest = [q for q in np_bags if q in with_truth][: 100 - len(lacking)]
    return np.array(roster.queries("enveda")["qid"].head(50).to_list() + lacking + rest)


def build(out: Path, mode: str, roster: Roster, qids: np.ndarray) -> None:
    embed.prepare(ROSTER, ["enveda", "np"], out, qids=qids, workers=2)
    ranges = np.load(out / "ranges.npy")
    bags = pl.read_parquet(out / "bags.parquet")
    others = pl.read_parquet(out / "other.parquet")
    dense = embed.Dense(roster.store)
    total = int((ranges[:, 1] - ranges[:, 0]).sum())
    rng = np.random.default_rng(0)
    if mode == "keyed":
        blocks = embed.CatalogueBlocks(dense, None, ranges)
        cat = keyed(np.asarray(dense.db_row[dense.rows(blocks.dense_of(np.arange(total)))], np.int64))
        oth = keyed(smiles_keys(others["smiles"]))
    else:
        cat = rng.standard_normal((total, D)).astype(np.float32)
        oth = rng.standard_normal((others.height, D)).astype(np.float32)
        cat /= np.linalg.norm(cat, axis=1, keepdims=True)
        oth /= np.linalg.norm(oth, axis=1, keepdims=True)
    np.save(out / "catalogue.npy", cat.astype(np.float16))
    np.save(out / "other.npy", oth.astype(np.float16))
    n_scans = (bags["scan_hi"] - bags["scan_lo"]).to_numpy()
    if mode == "oracle":
        truth = embed.out_rows(ranges, dense.of_rows(bags["truth_row"].to_numpy()))
        spec = np.repeat(cat[truth].astype(np.float16).astype(np.float32), n_scans, axis=0)
    else:
        spec = rng.standard_normal((int(n_scans.sum()), D)).astype(np.float32)
    np.save(out / "spectra.npy", spec)
    prep = json.loads((out / "prepare.json").read_text())
    (out / "manifest.json").write_text(json.dumps(prep | {"checkpoint": "synthetic"}))


def expected(out: Path, roster: Roster) -> pl.DataFrame:
    """Per bag, the truth's rank by mean and max score recomputed from provenance and the keyed vectors."""
    bags = pl.read_parquet(out / "bags.parquet")
    spectra = np.load(out / "spectra.npy")
    db_row = roster.store.db_row
    res = []
    for pop in ("enveda", "np"):
        prov = pl.scan_parquet(ROSTER / f"provenance/{pop}.parquet").filter(
            pl.col("qid").is_in(bags["qid"].implode())).select("qid", "cat_row", "smiles", "is_truth").collect()
        groups = {q: g for (q,), g in prov.group_by("qid")}
        for qid, lo, hi, t_row in bags.filter(pl.col("pop") == pop).select("qid", "scan_lo", "scan_hi", "truth_row").iter_rows():
            g = groups.get(qid, prov.clear())
            cat = g["cat_row"].to_numpy()
            keys = np.where(cat >= 0, np.asarray(db_row[np.maximum(cat, 0)], np.int64), smiles_keys(g["smiles"].fill_null("")))
            v = keyed(keys)
            truth = g["is_truth"].to_numpy()
            t = keyed(np.array([db_row[t_row]], np.int64))[0] if not truth.any() else v[truth][0]
            s, st = v[~truth] @ spectra[lo:hi].T, t @ spectra[lo:hi].T
            res.append({"qid": qid, "exp_in": bool(truth.any()),
                        "exp_mean": int((s.mean(1) > st.mean()).sum()) + 1, "exp_max": int((s.max(1) > st.max()).sum()) + 1})
    return pl.DataFrame(res)


def main(root: Path) -> None:
    roster = Roster.open(ROSTER)
    qids = choose(roster)
    for mode in ("oracle", "keyed"):
        out = root / f"selftest_{mode}"
        if out.exists():
            shutil.rmtree(out)
        build(out, mode, roster, qids)
        sys.argv = ["embed", "read", str(out), "--regime", f"synthetic-{mode}", "--splits", str(SPLITS), "--workers", "2"]
        embed.main()
        per = pl.read_parquet(out / "read_per_bag.parquet")
        res = json.loads((out / "read.json").read_text())
        assert per.height == len(qids) and set(per["qid"].to_list()) == set(qids.tolist()), "every bag is read"
        lacking = int((~per["truth_in_roster"]).sum())
        print(mode, "bags", per.height, "truth not in roster", lacking, "empty rosters", int((per["n"] == 0).sum()),
              "truth_row disagreements", res["truth_row_disagreements"])
        assert lacking > 0, "the selection holds truths outside the served roster"
        if mode == "oracle":
            assert (per["mean_rank"] == 1).all() and (per["max_rank"] == 1).all(), "oracle truths have model rank 1"
            for p, r in res["mean"].items():
                hit = per.filter(pl.col("pop") == p)["truth_in_roster"].mean()
                assert r["all"]["@25"][0] == round(hit, 4) and r["all"]["model@25"][0] == 1.0, (p, r["all"])
        else:
            cmp = per.join(expected(out, roster), on="qid")
            assert (cmp["truth_in_roster"] == cmp["exp_in"]).all()
            bad = cmp.filter((pl.col("mean_rank") != pl.col("exp_mean")) | (pl.col("max_rank") != pl.col("exp_max")))
            print("keyed: rank mismatches", bad.height, "of", cmp.height,
                  "| median model rank/roster", float((per["mean_rank"] / per["n"].clip(1)).median()))
            assert bad.is_empty(), bad
        shutil.rmtree(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
