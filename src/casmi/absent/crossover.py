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
"cross": a join), rank (draw rank, or join order), key_hi, key_lo, is_true; assembled from `parts/QID.parquet`,
written per query as it finishes (a rerun proposes only the queries without a part).

    python -m casmi.absent.crossover build --out data/tmp/writer_20261120/xover --max-cands 20000 --workers 4
    python -m casmi.absent.crossover cap --out data/tmp/writer_20261120/xover --n N   # proposals_N.parquet
    python -m casmi.aligned.score cands --lists proposals --rows OUT/proposals_N.parquet --store OUT/cands_N
    python -m casmi.aligned.score run --run runs/aligned/ab/novel-z --lists proposals --store OUT/cands_N --out OUT/a_N
    python -m casmi.one.fread prepare --cands OUT/cands_N --queries Q.parquet --out OUT/f_N   (then read, finish)
    python -m casmi.absent.crossover read --out data/tmp/writer_20261120/xover --n N

`cap` keeps the draws and the first N crossover products, less any the hold-out's database bucket holds (they are
scored there already). `read` ranks each query's truth among the bucket and the proposals by three scores:
S1 = F + .1 x A_pmi (K1's clean-z pick, fixed), S2 = F, S3 = A canon. Arms: D (bucket + draws) and X (bucket +
draws + crossover). Modes: C3, the truth a row only if proposed (the hold-out as it is), and C2, the truth listed
in the bucket. RR@25 with expected ties; a null rival is level with the truth and a null or unproposed truth
scores 0 (`casmi.aligned.holdout.bucket_ranks`' rule). The channel split: one offset on every proposal row's S1,
chosen per absent share P on half the queries and read on the other (`read`).

This is the placement redesign on out-of-fold writes: A never trained on a hold-out structure, F is an evidence
score that knows nothing of who proposed a row (S2 has no self-preference at all; S1 carries A's spectral channel),
and P(absent) enters as a separate term, the offset chosen for it.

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
import time
from collections import Counter
from functools import partial, reduce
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
    """The plain InChIKey14: a twentieth of `casmi.chem.metric_key`'s cost (no tautomer canonicalisation). Proposals
    are deduplicated by it at build; the metric key is taken where it decides a rank (`read`)."""
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def truth_keys(smiles: str) -> frozenset[str]:
    """Every plain InChIKey14 a drawing of the truth can have: those of its enumerated tautomers, stereo removed,
    and its metric key. A proposal is the truth (same metric key) exactly when its plain key is among them, up to
    the enumerator's tautomer limit."""
    from rdkit.Chem.MolStandardize import rdMolStandardize

    from casmi.chem import metric_key

    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    keys = {ik14(t) for t in rdMolStandardize.TautomerEnumerator().Enumerate(mol)} | {ik14(mol), metric_key(smiles)}
    return frozenset(k for k in keys if k)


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
                if f == g and b < a:  # one formula on both sides: each unordered pair once, self-pairs (dimers) kept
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


def _propose_part(task: tuple[int, list[str], str, int, str | None], parts: Path) -> tuple[int, float]:
    """`propose` for one query, written to parts/QID.parquet (whole or not at all); its qid and CPU seconds."""
    tic = time.process_time()
    path = parts / f"{task[0]}.parquet"
    propose(task).write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    return task[0], time.process_time() - tic


def propose(task: tuple[int, list[str], str, int, str | None]) -> pl.DataFrame:
    """One query's proposals: its distinct draws, then up to `max_cands` new joins in donor-rank order, each marked
    `is_true` against the truth's drawings (`truth_keys`; none given: all false)."""
    RDLogger.DisableLog("rdApp.*")
    qid, draws, target_formula, max_cands, truth = task
    truths = truth_keys(truth) if truth else frozenset()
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
    return pl.DataFrame(out, schema=SCHEMA, orient="row").with_columns(is_true=pl.col("ik14").is_in(list(truths)))


MATE_SAMPLE = 250  # clean z_mate queries read beside clean z (seed 0): the familiar-series contrast


def panel() -> pl.DataFrame:
    """The read's queries (qid, pool): clean z (z_np, z_other; series-absent by construction), clean z_series (a
    training series member exists) and `MATE_SAMPLE` clean z_mate queries (a held z structure shares a half-core)."""
    t = pl.read_parquet(NOVEL / "truths.parquet").filter("clean").select("qid", "pool")
    mates = t.filter(pl.col("pool") == "z_mate").sort("qid")
    mates = mates.sample(min(MATE_SAMPLE, mates.height), seed=0)
    return pl.concat([t.filter(pl.col("pool").is_in(["z_np", "z_other", "z_series"])), mates]).sort("qid")


def build(out: Path, max_cands: int, workers: int) -> dict:
    t = pl.read_parquet(NOVEL / "truths.parquet").select("qid", "smiles").join(panel(), on="qid")
    s = pl.read_parquet(NOVEL / "seeds.parquet").filter(pl.col("source") == "az").sort("qid", "rank")
    draws = s.group_by("qid", maintain_order=True).agg("smiles")
    # the query formula: A drew at the truth's formula, so every draw carries it; read it off the first valid draw
    x = t.rename({"smiles": "truth"}).join(draws, on="qid", how="inner")
    tasks = []
    for qid, truth, sm in zip(x["qid"].to_list(), x["truth"].to_list(), x["smiles"].to_list(), strict=True):
        f = next((CalcMolFormula(m) for m in map(Chem.MolFromSmiles, sm) if m is not None), None)
        if f is not None:
            tasks.append((qid, sm, f, max_cands, truth))
    # Each query's proposals go to parts/ as it finishes: memory stays one query's, a stopped build resumes from the
    # parts it has, and progress is visible. (The first build held every query's frames until one concatenation:
    # about 1 MB a query, 4.2 GB at its end.)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    todo = [task for task in tasks if not (parts / f"{task[0]}.parquet").is_file()]
    print(f"{len(tasks)} queries, {len(tasks) - len(todo)} already proposed", flush=True)
    tic, cpu = time.monotonic(), 0.0
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        for i, (_qid, cpu_s) in enumerate(pool.imap_unordered(partial(_propose_part, parts=parts), todo, chunksize=1), 1):
            cpu += cpu_s
            if i % 25 == 0 or i == len(todo):
                left = (time.monotonic() - tic) / i * (len(todo) - i)
                print(f"{i}/{len(todo)} proposed, {cpu / i:.1f} CPU-s a query, about {left / 60:.0f} min left", flush=True)
    files = sorted(parts.glob("*.parquet"))
    if {int(f.stem) for f in files} != {task[0] for task in tasks}:
        raise RuntimeError(f"proposals cover {len(files)} of {len(tasks)} queries")
    (pl.scan_parquet(files).sort("qid", "source", "rank", descending=[False, True, False])
     .sink_parquet(out / "proposals.parquet"))
    p = pl.read_parquet(out / "proposals.parquet", columns=["qid", "source", "is_true"])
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


def _rr(rows: pl.DataFrame, weights: dict[str, float], offset: float = 0.0) -> pl.DataFrame:
    """Per query of `rows` (qid, is_true, prop, score columns): the truth's expected RR@25 under the weighted score,
    each proposal row (`prop`) shifted by `offset` (+-inf: every proposal above or below every catalogue row)."""
    s = reduce(operator.add, [pl.col(c) * w for c, w in weights.items()])  # a null term leaves the score null
    if np.isneginf(offset):  # proposals last: an unscored proposal too, so this is the catalogue-only order
        s = pl.when("prop").then(s.fill_null(0.0) - 1e12).otherwise(s)
    elif offset:  # a large finite shift stands for +inf: scores are log-likelihood sums of at most thousands of nats
        s = s + pl.when("prop").then(pl.lit(float(min(offset, 1e9)))).otherwise(0.0)
    r = rows.with_columns(s=s)
    t = r.filter("is_true").select("qid", ts="s")
    assert t["qid"].is_unique().all()
    c = (r.filter(~pl.col("is_true")).join(t, on="qid")
         .group_by("qid").agg(better=(pl.col("s") > pl.col("ts")).sum(),
                              tied=((pl.col("s") == pl.col("ts")) | pl.col("s").is_null()).sum()))
    c = t.join(c, on="qid", how="left").with_columns(pl.col("better", "tied").fill_null(0))
    rr = expected_rr(c["better"].to_numpy(), c["tied"].to_numpy())
    return c.select("qid", rr=pl.Series(np.where(c["ts"].is_null().to_numpy(), 0.0, rr)))


# The channel split as one offset on every proposal row, in the score's units (nats); +-inf: proposals last or first.
OFFSETS = (-np.inf, -64.0, -32.0, -16.0, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, np.inf)
P_ABSENT = tuple(round(x, 2) for x in np.linspace(0, 1, 11))


def CELLS(pool: np.ndarray) -> list[tuple[str, np.ndarray]]:  # noqa: N802 - a table of masks
    z = np.isin(pool, ["z_np", "z_other"])
    cells = [("clean z", z), *((p, pool == p) for p in ("z_np", "z_other", "z_series", "z_mate"))]
    return [(c, m) for c, m in cells if m.any()]


SERIES = NOVEL / "series_members.parquet"  # per qid, A's training molecules carrying a half-core of the truth


def _series(per: pl.DataFrame) -> pl.DataFrame:
    if not SERIES.exists():
        return per.with_columns(series=pl.lit(None, pl.Boolean))
    m = pl.read_parquet(SERIES).select("qid", series=pl.col("members") > 0)
    return per.join(m, on="qid", how="left", maintain_order="left")


TOP = 32  # proposals per query and scorer keyed by metric key: with the truth at rank <= 25, at most 24 rows are above


def _metric_keys(smiles: list[str]) -> list[str | None]:
    from casmi.chem import metric_key

    RDLogger.DisableLog("rdApp.*")
    return [metric_key(x) for x in smiles]


def _metric_dedupe(props: pl.DataFrame, catalogue: pl.DataFrame, workers: int = 4) -> tuple[pl.DataFrame, dict]:
    """Proposals as the competition key sees them, where it decides a rank: each query's best `TOP` proposals under
    every scorer get their metric key (`casmi.chem.metric_key`); a proposal whose metric key a catalogue row of its
    query holds, or an earlier proposal (draws first, then join order) holds, is dropped. The rest keep their plain
    key: a duplicate there sits below `TOP` other proposals, so below rank 25 unless the truth is too."""
    top = pl.lit(False)
    for w in SCORERS.values():
        sc = reduce(operator.add, [pl.col(c) * v for c, v in w.items()])
        top = top | (sc.rank("ordinal", descending=True).over("qid") <= TOP).fill_null(False)
    props = props.with_row_index("i").with_columns(top=top)
    need = props.filter("top")
    with mp.get_context("forkserver").Pool(workers) as pool:
        chunks = [need["smiles"][i:i + 512].to_list() for i in range(0, need.height, 512)]
        keys = [k for part in pool.map(_metric_keys, chunks) for k in part]
    props = props.join(need.select("i", mk=pl.Series(keys, dtype=pl.String)), on="i", how="left", maintain_order="left")
    props = props.with_columns(key=pl.coalesce("mk", "ik14"))
    listed = props.join(catalogue.select("qid", key="ik14"), on=["qid", "key"], how="semi")["i"]
    order = props.sort(["qid", pl.col("source") != "draw", "rank"])
    order = order.filter(pl.col("i").is_in(listed.implode()).not_())
    # a key once a query, and the truth once (its drawings are one metric key whether or not they were keyed here)
    repeat = order.filter((pl.int_range(pl.len()).over("qid", "key") > 0)
                          | (pl.col("is_true") & (pl.col("is_true").cum_sum().over("qid") > 1)))["i"]
    drop = pl.concat([listed, repeat]).unique()
    report = {"keyed": need.height, "plain_differs": int((need["ik14"] != pl.Series(keys, dtype=pl.String)).sum()),
              "listed_dropped": listed.len(), "repeat_dropped": repeat.len(),
              "truth_dropped": int(props.filter(pl.col("i").is_in(drop.implode()))["is_true"].sum())}
    return props.filter(~pl.col("i").is_in(drop.implode())).drop("i", "top", "mk", "key"), report


def _boot(d: np.ndarray, rng: np.random.Generator, boot: int) -> list[float]:
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)]
    return [float(d.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def read(out: Path, n: int, boot: int = 2000) -> dict:
    """Two modes per query. C3 (the hold-out as it is): the truth is a row only if proposed. C2 (the truth listed):
    the bucket's inserted truth is a catalogue row and a proposal of the same key is dropped. A mixture at absent
    share P reads P x C3 + (1 - P) x C2; the proposal offset is chosen per P on one half of the queries (by qid
    parity) and read on the other, both ways."""
    q = panel()
    cols = ["qid", "ik14", "is_true", "canon", "pmi", "F", "prop"]
    bt = pl.read_parquet(BUCKET, columns=["qid", "ik14", "is_true"])
    bucket = (_scored(bt, A_SCORES, F_SCORES).join(q.select("qid"), on="qid", how="semi")
              .with_columns(prop=pl.lit(False)))
    pt = pl.read_parquet(out / f"cands_{n}" / "table.parquet", columns=["qid", "ik14", "is_true"])
    props = (_scored(pt, out / f"a_{n}" / "scores", out / f"f_{n}" / "scores" / "f_ll.parquet")
             .join(pl.read_parquet(out / f"proposals_{n}.parquet", columns=["qid", "ik14", "source", "rank", "smiles"]),
                   on=["qid", "ik14"], maintain_order="left")
             .with_columns(prop=pl.lit(True)))
    props, dedupe = _metric_dedupe(props, bucket.filter(~pl.col("is_true")))
    arm_props = {"D": props.filter(pl.col("source") == "draw"), "X": props}
    modes = {}
    for arm, pr in arm_props.items():
        modes[(arm, "C3")] = pl.concat([bucket.filter(~pl.col("is_true")).select(cols), pr.select(cols)])
        modes[(arm, "C2")] = pl.concat([bucket.select(cols), pr.filter(~pl.col("is_true")).select(cols)])
    per = q.join(props.filter("is_true").group_by("qid").agg(truth_source=pl.col("source").min()), on="qid",
                 how="left", maintain_order="left")
    grid: dict[tuple, np.ndarray] = {}
    for (arm, mode), rows in modes.items():
        for name, w in SCORERS.items():
            for off in (OFFSETS if name == "S1" else (0.0,)):
                r = q.select("qid").join(_rr(rows, w, off), on="qid", how="left", maintain_order="left").fill_null(0.0)
                grid[(arm, mode, name, off)] = r["rr"].to_numpy()
                if off == 0.0:
                    per = per.with_columns(pl.Series(f"{arm}_{mode}_{name}", r["rr"].to_numpy()))
    per = _series(per)
    per.write_parquet(out / f"read_{n}.parquet")
    rng = np.random.default_rng(0)
    res: dict = {"n": n, "queries": per.height, "pmi_weight": PMI_WEIGHT, "dedupe": dedupe}
    pool = per["pool"].to_numpy()
    for cell, m in CELLS(pool):
        r: dict = {}
        for name in SCORERS:
            for mode in ("C3", "C2"):
                d_, x_ = grid[("D", mode, name, 0.0)][m], grid[("X", mode, name, 0.0)][m]
                r[f"{mode} {name}"] = {"D": float(d_.mean()), "X": float(x_.mean()), "X-D": _boot(x_ - d_, rng, boot)}
        for src in ("draw", "cross"):
            g = m & (per["truth_source"] == src).fill_null(False).to_numpy()
            r[f"C3 present {src}"] = {"n": int(g.sum()), **{f"{a} {name}": float(grid[(a, "C3", name, 0.0)][g].mean())
                                                           for a in ("D", "X") for name in SCORERS}}
        # the loss budget's question: crossover-only truths with and without a training series member
        for fam in (True, False):
            g = m & (per["truth_source"] == "cross").fill_null(False).to_numpy() & (per["series"] == fam).fill_null(False).to_numpy()
            r[f"C3 present cross, series {'in' if fam else 'not in'} training"] = {
                "n": int(g.sum()), **{f"X {name}": float(grid[("X", "C3", name, 0.0)][g].mean()) if g.any() else None
                                      for name in SCORERS}}
        res[cell] = r
    # the channel split against the absent share, on clean z: S1 with the proposal offset cross-fitted over qid
    # parity halves
    z = CELLS(pool)[0][1]
    grid = {k: v[z] for k, v in grid.items()}
    half = (per["qid"].to_numpy()[z] % 2).astype(bool)
    split = {}
    for arm in ("D", "X"):
        for P in P_ABSENT:
            mix = {off: P * grid[(arm, "C3", "S1", off)] + (1 - P) * grid[(arm, "C2", "S1", off)] for off in OFFSETS}
            held = np.zeros(len(half))
            chosen = []
            for fit in (half, ~half):
                best = max(OFFSETS, key=lambda o: mix[o][fit].mean())
                chosen.append(best)
                held[~fit] = mix[best][~fit]
            split[f"{arm} P={P}"] = {"chosen": [str(c) for c in chosen], "held": float(held.mean()),
                                     "offset 0": float(mix[0.0].mean()), "proposals last": float(mix[-np.inf].mean()),
                                     "by offset": {str(o): float(v.mean()) for o, v in mix.items()}}
    res["split"] = split
    (out / f"read_{n}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


REACH_K = (1, 10, 25, 128, 512)


def reach(out: Path, n: int) -> dict:
    """Step 1, A alone: is the truth among each query's best k proposals when draws and crossover products are
    ranked together by A's teacher-forced score (canon) or its spectral part (pmi), against the draws ranked alone
    and A's direct rate (the truth among its distinct draws at all)? Each query's best `TOP` per score are keyed by
    metric key first (`_metric_dedupe`, catalogue left out: within proposals only)."""
    q = panel()
    pt = pl.read_parquet(out / f"cands_{n}" / "table.parquet", columns=["qid", "ik14", "is_true"])
    props = pt
    for name, col in (("writer_canon", "canon"), ("writer_pmi", "pmi")):
        a = pl.read_parquet(out / f"a_{n}" / "scores" / f"{name}.parquet", columns=["qid", "ik14", "score"])
        assert a.height == pt.height and (a["ik14"] == pt["ik14"]).all() and (a["qid"] == pt["qid"]).all(), name
        props = props.with_columns(a["score"].fill_nan(None).alias(col))
    props = props.join(pl.read_parquet(out / f"proposals_{n}.parquet", columns=["qid", "ik14", "source", "rank", "smiles"]),
                       on=["qid", "ik14"], maintain_order="left").with_columns(F=pl.lit(0.0))
    props, dedupe = _metric_dedupe(props, pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String}))
    per = q.join(props.filter("is_true").group_by("qid").agg(truth_source=pl.col("source").min()), on="qid",
                 how="left", maintain_order="left")
    for arm, rows in (("D", props.filter(pl.col("source") == "draw")), ("X", props)):
        for col in ("canon", "pmi"):
            # the truth's rank among the arm's proposals by the score; ties count half (null scores last)
            r = (rows.with_columns(s=pl.col(col).fill_null(-np.inf)).join(
                rows.filter("is_true").select("qid", ts=pl.col(col).fill_null(-np.inf)), on="qid")
                .group_by("qid").agg(rank=1 + (pl.col("s") > pl.col("ts")).sum()
                                     + ((pl.col("s") == pl.col("ts")) & ~pl.col("is_true")).sum() / 2))
            per = per.join(r.rename({"rank": f"{arm}_{col}"}), on="qid", how="left", maintain_order="left")
    per = _series(per)
    per.write_parquet(out / f"reach_{n}.parquet")
    res: dict = {"n": n, "queries": per.height, "dedupe": dedupe}
    pool = per["pool"].to_numpy()
    for cell, m in CELLS(pool):
        part = per.filter(pl.Series(m))
        r = {"direct (truth among A's draws)": float((part["truth_source"] == "draw").fill_null(False).mean()),
             "proposed (draws or crossover)": float(part["truth_source"].is_not_null().mean())}
        for c in ("D_canon", "D_pmi", "X_canon", "X_pmi"):
            r[c] = {f"@{k}": float((part[c] <= k).fill_null(False).mean()) for k in REACH_K}
        x = part.filter(pl.col("truth_source") == "cross")
        r["crossover truths"] = {"n": x.height, **{c: {f"@{k}": (x[c] <= k).mean() for k in (25, 128, 512)}
                                                  for c in ("X_canon", "X_pmi")},
                                 "median rank canon": x["X_canon"].median(), "median rank pmi": x["X_pmi"].median(),
                                 **{f"series {'in' if fam else 'not in'} training": {
                                     "n": (y := x.filter(pl.col("series") == fam)).height,
                                     **{c: {f"@{k}": (y[c] <= k).mean() for k in (25, 128, 512)} for c in ("X_canon", "X_pmi")}}
                                    for fam in (True, False)}}
        res[cell] = r
    (out / f"reach_{n}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "cap", "reach", "read"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-cands", type=int, default=20000)
    ap.add_argument("--n", type=int, help="cap, read: crossover products kept per query")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "build":
        res = build(args.out, args.max_cands, args.workers)
    elif args.stage == "cap":
        res = cap(args.out, args.n)
    elif args.stage == "reach":
        res = reach(args.out, args.n)
    else:
        res = read(args.out, args.n)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
