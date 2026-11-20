"""Count exact edit reach of the original D14 wave-one policy on the far-96 dev misses."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.judge_search import DRAWINGS, EXCHANGES, KEY, WIDTH, EditProposer, bind_queries, file_hash

D24 = Path("tmp/denovo_edit_miss_20261120")
BUDGETS = (14, 16, 32, 64, 128)


def measure(rows, target, *, drawing_cap, key_cap):
    retained = rows.filter(pl.col("proposal_order") < drawing_cap).group_by("qid", maintain_order=True).head(key_cap)
    n = target.select("qid").join(retained.group_by("qid").len(), on="qid", how="left")["len"].fill_null(0)
    hits = retained.join(target, on=KEY, how="semi")
    return {"drawings_cap": drawing_cap, "keys_cap": key_cap, "n_queries": len(target),
            "hits": len(hits), "mean_pool": n.mean(), "median_pool": n.median(), "max_pool": n.max(),
            "queries_with_edits": int((n > 0).sum())}


def run(data, out):
    root = data / D24
    receipt = json.loads((root / "result.json").read_text())
    bound = root / "readout.parquet"
    if file_hash(bound) != receipt["outputs"]["readout.parquet"]:
        raise ValueError("The historical D24 dev label binding changed")
    target = pl.read_parquet(bound, columns=["qid", "key", "headline", "cls", "stock_present"]).filter(
        pl.col("headline") & (pl.col("cls") == "C3") & ~pl.col("stock_present"),
    ).select("qid", metric_key="key")
    if len(target) != 96 or target["qid"].n_unique() != 96:
        raise ValueError("Expected the frozen 96 unique absent C3 dev queries")

    queries, order, anchors = bind_queries(data, target["qid"].to_list())
    if order.join(target, on=KEY, how="semi").height:
        raise ValueError("An evaluation target occurs in the parent source")
    parents = anchors.filter("parent")
    candidates, cost = EditProposer(data, out, parents, "seed_graphs").expand(
        parents, order, 1, width=max(BUDGETS), drawings=max(BUDGETS), exchanges=EXCHANGES, key_workers=4,
    )
    candidates = candidates.sort("qid", "proposal_order")
    parents.write_parquet(out / "parents.parquet")
    queries.write_parquet(out / "queries.parquet")
    candidates.write_parquet(out / "edits.parquet")

    return {"pilot": measure(candidates, target, drawing_cap=DRAWINGS, key_cap=WIDTH),
            "larger": [measure(candidates, target, drawing_cap=max(BUDGETS), key_cap=k) for k in BUDGETS],
            "parents": len(parents), "exchange_cap": EXCHANGES, "search": cost,
            "label_binding_sha256": file_hash(bound),
            "outputs": {name: file_hash(out / name) for name in ("parents.parquet", "queries.parquet", "edits.parquet")},
            "gpu_s": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with Scope() as scope:
        result = run(args.data, args.out)
    result.update(scope=scope.report(), main=process())
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
