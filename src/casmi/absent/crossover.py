"""Crossover proposals: joins of the single-cut pieces of a writer's draws under the query's formula.

In the series-absent regime (novel_z clean z) writer A knows the pieces but not their arrangement: its 512 draws at
the truth formula hold every BRICS fragment of the truth for .54 of queries and write the truth for .18. Single-cut
crossover (`data/tmp/writer_20261120/novel_crossover.py`) makes the truth for .31 of z_other and .16 of z_np: one
side of a single cut of one draw (`casmi.generate.products.cuts`; both sides of each cut are taken, the other side
as the whole draw less the core) joined at its attachment to the complementary side of a cut of another, with the
two sides' formulas summing to the query formula. A query's draws admit a median of about 14,000 such pairs.

`build` enumerates them per query, orders the joins by donor rank (a join's key is the worse of its two pieces'
best draw ranks, then the better), couples them in that order (`casmi.generate.cuts.couple`, RDKit sanitised),
keys each product by InChIKey14 and keeps the first `--max-cands` distinct products that are none of the query's
draws. Output `proposals.parquet`: qid, ik14, smiles, source ("draw": a distinct draw of A, by its sampled order;
"cross": a join), rank (draw rank, or join order), key_hi, key_lo, is_true.

    python -m casmi.absent.crossover build --out data/tmp/writer_20261120/xover --max-cands 20000 --workers 4
    python -m casmi.absent.crossover cap --out data/tmp/writer_20261120/xover --n N   # proposals_N.parquet
    python -m casmi.aligned.score cands --lists proposals --rows OUT/proposals_N.parquet --store OUT/cands_N
    python -m casmi.aligned.score run --run runs/aligned/ab/novel-z --lists proposals --store OUT/cands_N --out OUT/a_N
    python -m casmi.one.fread prepare --cands OUT/cands_N --queries Q.parquet --out OUT/f_N   (then read, finish)
    python -m casmi.absent.crossover read --out data/tmp/writer_20261120/xover --n N

`cap` keeps the draws and the first N crossover products, less any the hold-out's database bucket holds (they are
scored there already). `read` ranks each query's truth, if proposed, among the bucket (its inserted truth removed)
and the proposals, by three scores: S1 = F + .1 x A_pmi (K1's clean-z pick, fixed), S2 = F, S3 = A canon. Arms:
D (bucket + draws) and X (bucket + draws + crossover). RR@25 with expected ties; a null rival is level with the
truth and a null or unproposed truth scores 0 (`casmi.aligned.holdout.bucket_ranks`' rule).

What was withheld: A trained under the novel_z hold-out (no training structure carries a half-core of a z truth or
any structure of its series); the proposer sees only A's draws for the query and the query formula, nothing of the
truth. The truth's formula is the query formula, as A's archived draws were made at it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import operator
import re
from collections import Counter
from functools import reduce
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import usage
from casmi.generate.cuts import HYDROGEN, couple
from casmi.generate.products import cuts
from casmi.metric import expected_rr

ROOT = Path(__file__).resolve().parents[3]
NOVEL = ROOT / "data/tmp/writer_20261120/reach_novel"
_TOK = re.compile(r"([A-Z][a-z]?)(\d*)")
Formula = tuple[tuple[str, int], ...]
SCHEMA = {"qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String, "source": pl.String, "rank": pl.UInt32,
          "key_hi": pl.UInt32, "key_lo": pl.UInt32}


def formula(f: str) -> Formula:
    c: Counter = Counter()
    for el, n in _TOK.findall(f):
        c[el] += int(n or 1)
    return tuple(sorted(c.items()))


def minus(a: Formula, b: Formula) -> Formula | None:
    c = Counter(dict(a))
    c.subtract(dict(b))
    if any(v < 0 for v in c.values()):
        return None
    return tuple(sorted((e, v) for e, v in c.items() if v))


def ik14(mol: Chem.Mol) -> str | None:
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def pieces(draws: list[str]) -> dict[str, tuple[Formula, int]]:
    """Every single-cut side of the draws: piece SMILES (attachment `*`) -> (formula, best draw rank, 1-based)."""
    out: dict[str, tuple[Formula, int]] = {}
    for rank, s in enumerate(draws, 1):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        whole = formula(CalcMolFormula(m))
        try:
            _, dc = cuts(s)
        except Exception:  # noqa: BLE001 - `cuts` rejects some drawings by raising
            continue
        for core, other, _n, f in dc:  # both sides: `cuts` does not always list a cut both ways
            fc = formula(f)
            for piece, fp in ((core, fc), (other, minus(whole, fc))):
                if fp is not None and piece not in out:
                    out[piece] = (fp, rank)
    return out


def joins(draws: list[str], target: Formula) -> list[tuple[int, int, str, str]]:
    """Formula-complementary piece pairs (key_hi, key_lo, a, b), each unordered pair once, by donor rank."""
    by_f: dict[Formula, list[tuple[str, int]]] = {}
    for p, (f, r) in pieces(draws).items():
        by_f.setdefault(f, []).append((p, r))
    out = []
    for f, ps in by_f.items():
        g = minus(target, f)
        if g is None or g not in by_f or g < f:
            continue
        for a, ra in ps:
            for b, rb in by_f[g]:
                if f == g and b <= a:
                    continue
                if a == HYDROGEN and b == HYDROGEN:
                    continue
                out.append((max(ra, rb), min(ra, rb), a, b))
    out.sort()
    return out


def _join(a: str, b: str) -> str | None:
    if a == HYDROGEN:
        a, b = b, a
    return couple(a, [b])


def propose(task: tuple[int, list[str], str, int]) -> pl.DataFrame:
    """One query's proposals: its distinct draws, then up to `max_cands` new joins in donor-rank order."""
    RDLogger.DisableLog("rdApp.*")
    qid, draws, target_formula, max_cands = task
    target = formula(target_formula)
    out, seen = [], set()
    for rank, s in enumerate(draws, 1):
        m = Chem.MolFromSmiles(s)
        k = ik14(m) if m is not None else None
        if k and k not in seen:
            seen.add(k)
            out.append({"qid": qid, "ik14": k, "smiles": Chem.MolToSmiles(m), "source": "draw", "rank": rank,
                        "key_hi": rank, "key_lo": rank})
    n = 0
    for hi, lo, a, b in joins(draws, target):
        if n >= max_cands:
            break
        s = _join(a, b)
        if s is None:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None or formula(CalcMolFormula(m)) != target:
            continue
        k = ik14(m)
        if not k or k in seen:
            continue
        seen.add(k)
        n += 1
        out.append({"qid": qid, "ik14": k, "smiles": s, "source": "cross", "rank": n, "key_hi": hi, "key_lo": lo})
    return pl.DataFrame(out, schema=SCHEMA, orient="row")


def build(out: Path, max_cands: int, workers: int, clean_z: bool) -> dict:
    t = pl.read_parquet(NOVEL / "truths.parquet").select("qid", "ik14", "pool", "clean")
    if clean_z:
        t = t.filter(pl.col("clean") & pl.col("pool").is_in(["z_np", "z_other"]))
    s = pl.read_parquet(NOVEL / "seeds.parquet").filter(pl.col("source") == "az").sort("qid", "rank")
    draws = s.group_by("qid", maintain_order=True).agg("smiles")
    # the query formula: A drew at the truth's formula, so every draw carries it; read it off the first valid draw
    x = t.join(draws, on="qid", how="inner")
    tasks = []
    for qid, sm in zip(x["qid"].to_list(), x["smiles"].to_list(), strict=True):
        f = next((CalcMolFormula(m) for m in map(Chem.MolFromSmiles, sm) if m is not None), None)
        if f is not None:
            tasks.append((qid, sm, f, max_cands))
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        p = pl.concat(pool.imap_unordered(propose, tasks, chunksize=1))
    if p["qid"].n_unique() != len(tasks):
        raise RuntimeError(f"proposals cover {p['qid'].n_unique()} of {len(tasks)} queries")
    p = (p.join(t.select("qid", truth="ik14"), on="qid").with_columns(is_true=pl.col("ik14") == pl.col("truth"))
         .drop("truth").sort("qid", "source", "rank", descending=[False, True, False]))
    out.mkdir(parents=True, exist_ok=True)
    p.write_parquet(out / "proposals.parquet")
    q = p.group_by("qid").agg(draw=(pl.col("is_true") & (pl.col("source") == "draw")).any(),
                              cross=(pl.col("is_true") & (pl.col("source") == "cross")).any(),
                              n_cross=(pl.col("source") == "cross").sum())
    report = {"queries": len(tasks), "max_cands": max_cands, "rows": p.height,
              "truth_in_draws": float(q["draw"].mean()), "truth_in_cross": float(q["cross"].mean()),
              "truth_in_either": float((q["draw"] | q["cross"]).mean()),
              "n_cross_median": float(q["n_cross"].median()), "scope": scope.report()}
    (out / "build.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


BUCKET = ROOT / "data/aligned/cands_holdout/table.parquet"
RUNS = (ROOT / "data").resolve().parent / "runs"
A_SCORES = RUNS / "aligned/ab/novel-z/holdout_bucket/scores"
F_SCORES = RUNS / "one/forward/f0/holdout_bucket/scores/f_ll.parquet"
PMI_WEIGHT = .1  # K1's pick on clean z (agents/objective/k1_out.txt: F + a x prior + b x pmi at a 0, b .1)
SCORERS = {"S1": {"F": 1.0, "pmi": PMI_WEIGHT}, "S2": {"F": 1.0}, "S3": {"canon": 1.0}}


def cap(out: Path, n: int) -> dict:
    p = pl.read_parquet(out / "proposals.parquet")
    held = pl.read_parquet(BUCKET, columns=["qid", "ik14", "is_true"]).filter(~pl.col("is_true")).drop("is_true")
    keep = p.filter((pl.col("source") == "draw") | (pl.col("rank") <= n))
    kept = keep.join(held, on=["qid", "ik14"], how="anti")
    kept.write_parquet(out / f"proposals_{n}.parquet")
    report = {"n": n, "rows": kept.height, "in_bucket_dropped": keep.height - kept.height,
              "draw_rows": int((kept["source"] == "draw").sum()), "cross_rows": int((kept["source"] == "cross").sum())}
    (out / f"proposals_{n}.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _scored(table: pl.DataFrame, a_dir: Path, f_path: Path) -> pl.DataFrame:
    """`table` (qid, ik14, ...) with canon, pmi (A, table order, every row) and F (`casmi.one.fread`, table order
    less its dropped queries)."""
    for name, col in (("writer_canon", "canon"), ("writer_pmi", "pmi")):
        a = pl.read_parquet(a_dir / f"{name}.parquet", columns=["qid", "ik14", "score"])
        assert a.height == table.height and (a["qid"] == table["qid"]).all() and (a["ik14"] == table["ik14"]).all(), name
        table = table.with_columns(a["score"].fill_nan(None).alias(col))
    f = pl.read_parquet(f_path, columns=["qid", "ik14", "score"]).rename({"score": "F"})
    assert f.group_by("qid", "ik14").len()["len"].max() == 1
    return table.join(f, on=["qid", "ik14"], how="left", maintain_order="left")


def _rr(rows: pl.DataFrame, weights: dict[str, float]) -> pl.DataFrame:
    """Per query of `rows` (qid, is_true, score columns): the truth's expected RR@25 under the weighted score."""
    s = reduce(operator.add, [pl.col(c) * w for c, w in weights.items()])  # a null term leaves the score null
    r = rows.with_columns(s=s)
    t = r.filter("is_true").select("qid", ts="s")
    assert t["qid"].is_unique().all()
    c = (r.filter(~pl.col("is_true")).join(t, on="qid")
         .group_by("qid").agg(better=(pl.col("s") > pl.col("ts")).sum(),
                              tied=((pl.col("s") == pl.col("ts")) | pl.col("s").is_null()).sum()))
    c = t.join(c, on="qid", how="left").with_columns(pl.col("better", "tied").fill_null(0))
    rr = expected_rr(c["better"].to_numpy(), c["tied"].to_numpy())
    return c.select("qid", rr=pl.Series(np.where(c["ts"].is_null().to_numpy(), 0.0, rr)))


def read(out: Path, n: int, boot: int = 2000) -> dict:
    q = (pl.read_parquet(NOVEL / "truths.parquet").filter(pl.col("clean") & pl.col("pool").is_in(["z_np", "z_other"]))
         .select("qid", "pool"))
    bt = pl.read_parquet(BUCKET, columns=["qid", "ik14", "is_true"])
    bucket = _scored(bt, A_SCORES, F_SCORES).filter(~pl.col("is_true")).join(q.select("qid"), on="qid", how="semi")
    pt = pl.read_parquet(out / f"cands_{n}" / "table.parquet", columns=["qid", "ik14", "is_true"])
    props = _scored(pt, out / f"a_{n}" / "scores", out / f"f_{n}" / "scores" / "f_ll.parquet").join(
        pl.read_parquet(out / f"proposals_{n}.parquet", columns=["qid", "ik14", "source"]), on=["qid", "ik14"])
    cols = ["qid", "ik14", "is_true", "canon", "pmi", "F"]
    arms = {"D": pl.concat([bucket.select(cols), props.filter(pl.col("source") == "draw").select(cols)]),
            "X": pl.concat([bucket.select(cols), props.select(cols)])}
    src = props.filter("is_true").select("qid", truth_source="source")
    per = q.join(src, on="qid", how="left")
    for arm, rows in arms.items():
        for name, w in SCORERS.items():
            per = per.join(_rr(rows, w).rename({"rr": f"{arm}_{name}"}), on="qid", how="left")
    per = per.with_columns(pl.selectors.starts_with("D_", "X_").fill_null(0.0))
    per.write_parquet(out / f"read_{n}.parquet")
    rng = np.random.default_rng(0)
    res: dict = {"n": n, "queries": per.height}
    for cell, part in (("clean z", per), *((p, per.filter(pl.col("pool") == p)) for p in ("z_np", "z_other"))):
        r = {k: float(part[k].mean()) for k in part.columns if k[:2] in ("D_", "X_")}
        for name in SCORERS:
            d = (part[f"X_{name}"] - part[f"D_{name}"]).to_numpy()
            b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)]
            r[f"X-D {name}"] = [float(d.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
        for s_ in ("draw", "cross"):
            g = part.filter(pl.col("truth_source") == s_)
            r[f"present {s_}"] = {"n": g.height, **{k: float(g[k].mean()) for k in g.columns if k[:2] in ("D_", "X_")}}
        res[cell] = r
    (out / f"read_{n}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "cap", "read"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-cands", type=int, default=20000)
    ap.add_argument("--n", type=int, help="cap, read: crossover products kept per query")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--all", action="store_true", help="build: every hold-out query, not clean z only")
    args = ap.parse_args()
    if args.stage == "build":
        res = build(args.out, args.max_cands, args.workers, not args.all)
    elif args.stage == "cap":
        res = cap(args.out, args.n)
    else:
        res = read(args.out, args.n)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
