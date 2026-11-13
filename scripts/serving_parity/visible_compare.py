"""CPU: fp16 vs bf16 serving parity on the visible placeholder test, and against the Kaggle T4 submission.

For each precision variant (`stored`: the rehearsal panel as saved; `bf16`/`fp16`: visible_neural.py reruns
with visible_stage1.py's Stage-1 scores) the panel's Stage-2 rows get that variant's inverse, forward and
readout evidence, are scored by the A3 overlay's Stage-2 LightGBM (5-booster mean, as served), placed above
the unshortlisted tail (`above_shortlist`, with the panel's shortlist membership) and turned into answers both
as the kernel does (`submit.top_answers`, tautomer-deduplicated) and as the panel scored them (no dedupe).
Reports per-producer differences, visible MRR@25, truth-rank changes, and top-25 overlap / top-1 agreement
with each other and with the Kaggle T4 run's submission.csv. Also applies the same evidence swap to the
masked (C2-like) panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import submit
from casmi.chem import metric_key
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import KEYS, above_shortlist, predict

INV = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max"]
FWD = ["fwd_ll", "fwd_explained"]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", type=Path, required=True, help="data/tmp/lb_diag_20261108")
    ap.add_argument("--work", type=Path, required=True, help="data/tmp/serving_parity_20261109")
    ap.add_argument("--kaggle", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    W, D = args.work, args.diag
    s2 = W / "tree/data/models/ranker_s2"
    queries = read_queries(D / "phases/prepare/queries.parquet")
    truth = pl.read_parquet(D / "visible_truth.parquet").filter(pl.col("n_ik") == 1)
    truth = truth.with_columns(pl.Series("tkey", [metric_key(s) for s in truth["normalized_smiles"]]))
    qtruth = queries.select("qid", "molecule_id").join(truth.select("molecule_id", "tkey"), on="molecule_id")
    tkey = dict(qtruth.select("qid", "tkey").iter_rows())
    mol_of = dict(queries.select("qid", "molecule_id").iter_rows())
    keycache: dict[str, str | None] = {}


    def key(s: str) -> str | None:
        if s not in keycache:
            keycache[s] = metric_key(s)
        return keycache[s]


    def rr_of(lists: dict[int, list[str]]) -> dict[int, float]:
        out = {}
        for q, t in tkey.items():
            guesses = lists.get(q, [])[:MAX_RANK]
            out[q] = next((1.0 / i for i, s in enumerate(guesses, 1) if key(s) == t), 0.0)
        return out


    def variant(name: str) -> dict:
        if name == "stored":
            return {}
        d = W / f"visible_{name}"
        return {"inverse": pl.read_parquet(d / "inverse.parquet").select(*KEYS, *INV),
                "fwd": pl.read_parquet(d / "fwd.parquet").select(*KEYS, *FWD),
                "readout": pl.read_parquet(d / "readout.parquet").select(*KEYS, "fwd_readout"),
                "stage1": pl.read_parquet(W / f"stage1_{name}.parquet")}


    def swap(table: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
        cols = [c for c in new.columns if c not in KEYS]
        j = table.select(KEYS).join(new, on=KEYS, how="left", validate="1:1", maintain_order="left")
        assert j.height == table.height
        return table.with_columns(j[c].cast(table.schema[c]).alias(c) for c in cols)


    kaggle = pl.read_csv(args.kaggle)
    kaggle_lists = {}
    qid_of = {m: q for q, m in mol_of.items()}
    for m, s in kaggle.iter_rows():
        if m in qid_of:
            kaggle_lists[qid_of[m]] = s.split(";") if s else []
    kaggle_rr = rr_of(kaggle_lists)
    report: dict = {"kaggle": {"mrr": float(np.mean(list(kaggle_rr.values()))), "n": len(kaggle_rr),
                               "top1": float(np.mean([v == 1 for v in kaggle_rr.values()]))}}
    print(f"kaggle T4 submission: visible MRR {report['kaggle']['mrr']:.4f} (n {len(kaggle_rr)})", flush=True)
    # Pool divergence: Kaggle answers absent from the rehearsal's guided pool (by query and SMILES string).
    local_pool = pl.read_parquet(D / "panel/pool.parquet", columns=["qid", "smiles"])
    kp = pl.DataFrame([(q, s, i) for q, ss in kaggle_lists.items() for i, s in enumerate(ss, 1)],
                      schema={"qid": pl.UInt32, "smiles": pl.String, "rank": pl.Int64}, orient="row")
    kp = kp.join(local_pool.with_columns(pl.col("qid").cast(pl.UInt32), hit=pl.lit(True)).unique(["qid", "smiles"]),
                 on=["qid", "smiles"], how="left")
    report["kaggle"]["answers_in_local_pool"] = float(kp["hit"].fill_null(False).mean())
    report["kaggle"]["top1_in_local_pool"] = float(kp.filter(pl.col("rank") == 1)["hit"].fill_null(False).mean())
    print(f"kaggle answers found in local guided pool: {report['kaggle']}", flush=True)

    names = ["stored", "bf16", "fp16"]
    V = {n: variant(n) for n in names}
    for panel in ("panel", "panel_masked"):
        rows0 = pl.read_parquet(D / panel / "stage2_rows.parquet")
        pool0 = pl.read_parquet(D / panel / "pool.parquet")
        member = pool0.select(KEYS).join(rows0.select(KEYS).with_columns(m=pl.lit(True)), on=KEYS, how="left",
                                         maintain_order="left")["m"].fill_null(False).to_numpy()
        assert member.sum() == rows0.height
        res, rowsv, lists, flat = {}, {}, {}, {}
        for n in names:
            v, rows, pool = V[n], rows0, pool0
            if v:
                rows = swap(swap(swap(rows, v["inverse"]), v["fwd"]), v["readout"])
                pool = swap(pool, v["stage1"])
                rows = swap(rows, v["stage1"])
            s1 = pool["score"].to_numpy()
            short_new = pool.select(pl.col("score").rank("ordinal", descending=True).over("qid") <= 500)["score"].to_numpy()
            score2 = predict(s2, rows)
            ranked = pool.with_columns(pl.Series("score", above_shortlist(s1, member, score2)))
            ans = submit.top_answers(ranked.select("qid", "ik14", "smiles", "score"), "score", args.workers)
            lists[n] = dict(ans.iter_rows())
            top = (ranked.sort("qid", "score", "ik14", descending=[False, True, False])
                   .group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK)))
            flat[n] = dict(top.iter_rows())
            rr, rr_flat = rr_of(lists[n]), rr_of(flat[n])
            rowsv[n] = rows.with_columns(pl.Series("s2", score2))
            res[n] = {"rr": rr, "rr_flat": rr_flat}
            report[f"{panel}/{n}"] = {
                "mrr_dedup": float(np.mean(list(rr.values()))), "mrr_nodedup": float(np.mean(list(rr_flat.values()))),
                "top1_dedup": float(np.mean([x == 1 for x in rr.values()])),
                "shortlist_membership_changed_rows": int((short_new != member).sum()), "n": len(rr)}
            print(f"{panel}/{n}: {report[f'{panel}/{n}']}", flush=True)

        def overlap(a: dict, b: dict, k: int) -> float:
            return float(np.mean([len(set(a.get(q, [])[:k]) & set(b.get(q, [])[:k])) / k for q in tkey]))

        def top1(a: dict, b: dict) -> float:
            return float(np.mean([(a.get(q, [None])[:1] == b.get(q, [None])[:1]) for q in tkey]))

        pairs = [("bf16", "stored"), ("fp16", "stored"), ("fp16", "bf16")]
        if panel == "panel":
            pairs += [("stored", "kaggle"), ("bf16", "kaggle"), ("fp16", "kaggle")]
            lists["kaggle"], res["kaggle"] = kaggle_lists, {"rr": kaggle_rr}
        for a, b in pairs:
            da = np.array([res[a]["rr"][q] - res[b]["rr"][q] for q in tkey])
            report[f"{panel}/{a}-{b}"] = {
                "mrr_delta": float(da.mean()), "queries_rr_changed": int((np.abs(da) > 1e-12).sum()),
                "max_abs_rr_change": float(np.abs(da).max()),
                "top25_overlap": overlap(lists[a], lists[b], 25), "top5_overlap": overlap(lists[a], lists[b], 5),
                "top1_agree": top1(lists[a], lists[b])}
            print(f"{panel}/{a}-{b}: {report[f'{panel}/{a}-{b}']}", flush=True)
        # Per-producer differences on identical rows (and on the truth rows), and Stage-2 score / truth rank.
        for a, b in [("bf16", "stored"), ("fp16", "stored"), ("fp16", "bf16")]:
            out = {}
            for c in [*INV, *FWD, "fwd_readout", "score", "s2"]:
                x, y = rowsv[a][c].cast(pl.Float64).to_numpy(), rowsv[b][c].cast(pl.Float64).to_numpy()
                ok = np.isfinite(x) & np.isfinite(y)
                d = np.abs(x[ok] - y[ok])
                out[c] = {"median_abs": float(np.median(d)), "p99_abs": float(np.quantile(d, .99)),
                          "max_abs": float(d.max()), "scale_iqr": float(np.subtract(*np.quantile(y[ok], [.75, .25])))}
            report[f"{panel}/producers/{a}-{b}"] = out
            print(f"{panel}/producers/{a}-{b}: " + ", ".join(f"{c} med {v['median_abs']:.2g} max {v['max_abs']:.2g}"
                                                            for c, v in out.items()), flush=True)
        # Truth rank (by served answers) per variant: changes between variants.
        for a, b in [("fp16", "bf16"), ("fp16", "stored")] + ([("fp16", "kaggle"), ("stored", "kaggle")]
                                                              if panel == "panel" else []):
            ch = [(q, res[a]["rr"][q], res[b]["rr"][q]) for q in tkey if abs(res[a]["rr"][q] - res[b]["rr"][q]) > 1e-12]
            report[f"{panel}/truth_rank_changes/{a}-{b}"] = [
                {"molecule_id": mol_of[q], f"rank_{a}": (round(1 / x) if x else None), f"rank_{b}": (round(1 / y) if y else None)}
                for q, x, y in ch]
    (args.work / "visible_compare.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
