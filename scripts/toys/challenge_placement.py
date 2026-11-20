"""Certified upper bounds on the gain an off-shortlist truth can earn in a frozen submission."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process


def answers(path):
    with path.open(newline="") as stream:
        labels = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(stream)}
    assert len(labels) == 400 and all(len(row) == 25 for row in labels.values())
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with Scope(whole=True) as scope:
        old = args.data / "tmp/aligned_20261116/agents/submit2/kout_latest"
        new = args.data / "tmp/insert_20261119/v4_out"
        v1, v4 = answers(old / "submission.csv"), answers(new / "submission.csv")
        reference = answers(old / "writer/plain.csv")
        v4_plain = answers(new / "writer/plain.csv")
        ids = pl.read_parquet(args.data / "test/queries.parquet", columns=["molecule_id"])[
            "molecule_id"
        ].to_list()
        assert set(ids) == v1.keys() == v4.keys() == reference.keys() == v4_plain.keys()
        short = pl.read_parquet(old / "writer/ranked.parquet", columns=["qid", "smiles"])
        grouped = short.group_by("qid").agg(pl.col("smiles")).sort("qid")
        assert grouped["qid"].to_list() == list(range(len(reference)))
        rows = []
        for qid, molecule in enumerate(ids):
            old_plain = reference[molecule]
            shortlist = set(grouped["smiles"][qid])
            # The unmodified W1 answer and fused answer identify this query's shortlist in both archives.
            if not set(old_plain + v1[molecule]) <= shortlist:
                raise ValueError(f"Submission and shortlist text differ at {molecule}")
            ranks = [i for i, s in enumerate(v4[molecule], 1) if s not in shortlist]
            early = min(ranks, default=0)
            rows.append(
                (
                    molecule,
                    qid,
                    early,
                    len(ranks),
                    1 / early if early else 0,
                    np.mean([1 / r for r in ranks]) if ranks else 0,
                )
            )
        table = pl.DataFrame(
            rows,
            schema=["molecule_id", "qid", "first_outside", "n_outside", "gross_upper", "uniform_rr"],
            orient="row",
        )
        caps = -np.sort(-table["gross_upper"].to_numpy())
        result = {
            "queries": len(table),
            "v1_v4_plain_order_changed": sum(reference[k] != v4_plain[k] for k in ids),
            "v1_v4_plain_set_changed": sum(set(reference[k]) != set(v4_plain[k]) for k in ids),
            "has_outside": int((caps > 0).sum()),
            "all_mean": float(caps.mean()),
            "average_outside": table["n_outside"].mean(),
            "uniform_if_on_answer_list": table["uniform_rr"].mean(),
            "rank_histogram": table["first_outside"].value_counts().sort("first_outside").to_dicts(),
            "prevalence": {},
        }
        for h in (0.05, 0.1, 0.2, 0.32):
            k = round(len(table) * h)
            result["prevalence"][str(h)] = {
                "max_all_query_gross": caps[:k].sum() / len(caps),
                "if_independent_perfect_first": h * caps.mean(),
                "min_gross": 0,
            }
        table.write_parquet(args.out / "placement_queries.parquet")
    result.update(scope=scope.report(), process=process())
    (args.out / "placement.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
