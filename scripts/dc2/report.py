"""dc2's bench comparison: served c2, the MLE continuation and the listwise continuation on identical bench rows.

    PYTHONPATH=src python scripts/dc2/report.py OUT ARM=READ_DIR ...      # CPU

Each arm's q is its read of the eval side (`scripts/dc2/read.py`), joined to bench v3 dev rows by (qid, drawing_id):
the key-representative drawing of each metric key; the bench's read cache collapses a key's aliases to their best
finite score, so a key scores by its representative in every arm alike (`served` is the origin's own read of these
rows, equal to the released q on every one of them). Per arm and roster, three orders:
  q          the arm's q alone (standalone)
  stage2_q   W1 stage 2 + 2 x q, z-scored within (query, formula) (`casmi.fusion.fused`, the served fusion)
  release    the archived .510 issued order with each (query, formula) group's listed rows reordered by that
             fusion (`casmi.fusion.reordered`); c2's written inserts keep their archived slots
Paired, stratum-preserving query bootstrap (`casmi.bench.__main__.summarize`) of each arm against the others.
The swap read (eval side vs swap side): per query of a shared formula, the truth's rank among its truth-formula rows by
q with its own spectra and with a same-formula query's spectra, and the 2x2 interaction over the query pairs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.bench import Bench
from casmi.bench.__main__ import projected_rr, summarize
from casmi.fusion import fused, reordered, z

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/bench/v3"
SIDE = ROOT / "data/aligned/c2tables/v1/eval"


def arm_q(bench: Bench, rows: pl.DataFrame, read: Path) -> np.ndarray:
    t = pl.read_parquet(read / "eval.parquet").select("qid", "drawing_id", "q_cond")
    j = rows.join(t.with_columns(pl.col("qid").cast(pl.UInt32), pl.col("drawing_id").cast(pl.Int32)),
                  on=["qid", "drawing_id"], how="left", maintain_order="left")
    return j["q_cond"].fill_null(np.nan).to_numpy()


def orders(rows: pl.DataFrame, q: np.ndarray) -> dict[str, np.ndarray]:
    t = rows.with_columns(q=pl.Series(q).fill_nan(None))
    listed = t.filter(pl.col("stage2").is_not_nan())
    s2q = fused(listed.select("row", "qid", "formula", "stage2", "q"), "q", 2.0, ["stage2"])
    out = {"q": q, "stage2_q": np.full(len(rows), np.nan)}
    out["stage2_q"][s2q["row"].to_numpy()] = s2q["stage2"].to_numpy()
    # The release: listed rows (finite stage 2, not written) keep their release slots, reordered by the fusion's key.
    rel = (t.filter(pl.col("release").is_not_nan() & pl.col("stage2").is_not_nan() & ~pl.col("written"))
           .with_columns(key=z("stage2") + 2.0 * z("q")))
    re = reordered(rel.select("row", "qid", "formula", "release", "key"), ["release"], ["key"])
    out["release"] = rows["release"].to_numpy().copy()
    out["release"][re["row"].to_numpy()] = re["release"].to_numpy()
    return out


def per_query(bench: Bench, scores: dict[str, np.ndarray], roster: str) -> pl.DataFrame:
    cache = bench.read_cache
    projection = [np.load(cache / f"{roster}_{name}.npy", mmap_mode="r") for name in ("row_to_key", "key_off", "key_truth")]
    mask = bench.row_mask(roster)
    t = bench.queries.select("query_id", "qid", "panel", "stratum", "pool", "cls").with_columns(
        truth_retrieved=pl.read_parquet(cache / f"incumbents_{roster}.parquet")["truth_retrieved"])
    for name, values in scores.items():
        rr, scored = projected_rr(*projection, values[mask])
        t = t.with_columns(pl.Series(name, rr), pl.Series(f"{name}_truth_scored", scored))
    return t


def swap_read(reads: dict[str, Path]) -> dict:
    pairs = pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "is_true", "truth_formula"])
    out = {}
    for arm, read in reads.items():
        own = pl.read_parquet(read / "eval.parquet").join(pairs, on=["qid", "drawing_id"]).filter("truth_formula")
        swap = pl.read_parquet(read / "swap.parquet").join(pairs, on=["qid", "drawing_id"])
        own = own.join(swap.select("qid").unique(), on="qid", how="semi")

        def rank(t):
            truth = t.filter("is_true").select("qid", tq="q_cond")
            r = (t.join(truth, on="qid").group_by("qid")
                 .agg(rank=1 + (pl.col("q_cond") > pl.col("tq")).sum() + 0.5 * ((pl.col("q_cond") == pl.col("tq")).sum() - 1),
                      n=pl.len()))
            return r

        a, b = rank(own), rank(swap)
        m = a.join(b, on="qid", suffix="_swap")
        # 2x2 over (A, B) partner pairs: s(A spec, A truth) + s(B spec, B truth) > s(A spec, B truth) + s(B spec, A truth).
        # s(B spec, A truth) is the swap side's A truth; s(A spec, B truth) needs B truth on A's own read: same formula.
        keys = pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "metric_key", "is_true", "truth_formula"])
        e = pl.read_parquet(read / "eval.parquet").join(keys, on=["qid", "drawing_id"]).filter("truth_formula")
        s = pl.read_parquet(read / "swap.parquet").join(keys, on=["qid", "drawing_id"])
        out[arm] = {"queries": len(m), "own_rr": float((1 / m["rank"]).mean()), "swap_rr": float((1 / m["rank_swap"]).mean()),
                    "own_top1": float((m["rank"] == 1).mean()), "swap_top1": float((m["rank_swap"] == 1).mean()),
                    "cands_mean": float(m["n"].mean())}
        out[arm]["interaction_2x2"] = interaction(e, s)
    return out


def interaction(own: pl.DataFrame, swap: pl.DataFrame) -> dict:
    """Per partner pair (A, B = A's partner): own[A] holds A's spectra on A's formula rows (incl. B's truth key where
    listed), swap[A] holds B's spectra on A's formula rows."""
    from scripts.dc2.read import swap_pairs

    _, partner = swap_pairs()
    truth = own.filter("is_true").select("qid", "metric_key")
    tk = dict(truth.iter_rows())
    o = {(q, k): v for q, k, v in own.select("qid", "metric_key", "q_cond").iter_rows()}
    s = {(q, k): v for q, k, v in swap.select("qid", "metric_key", "q_cond").iter_rows()}
    wins = n = 0
    for a, b in partner.items():
        ka, kb = tk.get(a), tk.get(b)
        if ka is None or kb is None or ka == kb:
            continue
        # A's spectra on {A truth, B truth} (own[A]); B's spectra on {A truth, B truth} (swap[A] holds B's spectra)
        vals = [o.get((a, ka)), o.get((a, kb)), s.get((a, ka)), s.get((a, kb))]
        if any(v is None or not np.isfinite(v) for v in vals):
            continue
        aa, ab, ba, bb = vals
        wins += (aa + bb) > (ab + ba)
        n += 1
    return {"pairs": n, "rate": wins / n if n else None}


def main() -> None:
    out = Path(sys.argv[1])
    reads = dict(a.split("=", 1) for a in sys.argv[2:])
    reads = {k: Path(v) for k, v in reads.items()}
    root = json.loads((PACK / "binding.json").read_text())
    bench = Bench(PACK / "dev", Path(root["request"]["data"]))
    n = bench.query_off[-1]
    qid = np.repeat(bench.queries["qid"].to_numpy(), np.diff(bench.query_off))
    rows = pl.DataFrame({"row": np.arange(n), "qid": qid, "drawing_id": bench.rows["drawing_id"],
                         "formula": bench.rows["formula_code"], "stage2": bench.rows["stage2"],
                         "release": bench.rows["release"], "written": bench.rows["written"]})
    bench.queries = bench.queries  # noqa: PLW0127
    scores = {}
    for arm, read in reads.items():
        for name, values in orders(rows, arm_q(bench, rows, read)).items():
            scores[f"{arm}:{name}"] = values
    out.mkdir(parents=True, exist_ok=True)
    report = {"arms": {k: str(v) for k, v in reads.items()}, "rosters": {}}
    for roster in ("predicted", "truth", "all"):
        pq = per_query(bench, scores, roster)
        pq.write_parquet(out / f"queries_{roster}.parquet")
        cells = {}
        for name in ("q", "stage2_q", "release"):
            names = tuple(f"{arm}:{name}" for arm in reads)
            for first in names:
                rest = tuple(x for x in names if x != first)
                cells[first] = summarize(pq, (first, *rest), 2000)
        report["rosters"][roster] = cells
    report["swap"] = swap_read(reads)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["swap"], indent=1))


if __name__ == "__main__":
    main()
