"""Relatedness of bench's series panels (np-series, enveda-series), label-free and through truths.

Links are computed fresh with netseed's modified-cosine search, panel queries against each other, with exactly the
eval/test settings (relate_eval.py reads netseed's frozen links), so all sets are comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.library import reference_store
from casmi.studies.netseed import annotated, own_spectra, query_peaks, search
from casmi.usage import Scope

from relate_eval import DATA, all_truth_relations, delta_label, summarise, with_truth_relations
from truthrel import Truths


def panel_pairs(name: str, workers: int, out: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    queries = pl.read_parquet(DATA / f"bench/{name}/v1/queries.parquet")
    if "domain" not in queries.columns:
        queries = queries.with_columns(domain=pl.lit("timstof"))
    assert queries["qid"].to_list() == list(range(queries.height))
    scans = pl.read_parquet(DATA / f"bench/{name}/v1/scans.parquet", columns=["qid", "spectrum_row"])
    bags = scans.group_by("qid").agg(spectra=pl.col("spectrum_row").sort()).sort("qid")
    path = out / f"links_{name}.parquet"
    if path.exists():
        links = pl.read_parquet(path)
    else:
        peaks = query_peaks(bags, reference_store(), workers)
        links, _ = annotated(*search(peaks, peaks, own_spectra(peaks), threads=workers), peaks, peaks)
        links.write_parquet(path)
    links = links.filter(pl.col("query") != pl.col("neighbour")).with_columns(
        a=pl.min_horizontal("query", "neighbour"), b=pl.max_horizontal("query", "neighbour"))
    pairs = (links.sort("score", descending=True).group_by("a", "b", maintain_order=True)
             .agg(pl.col("score").first(), pl.col("delta").first().abs(), pl.col("matched").first()))
    return queries, pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=50)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    summary: dict = {}
    with Scope() as scope:
        structures = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "smiles"])
        for name in ("np-series", "enveda-series"):
            queries, pairs = panel_pairs(name, args.workers, args.out)
            smiles = queries.join(structures, on="mol_id", how="left")["smiles"].to_list()
            truths = Truths(smiles)
            truths.tan = truths.tanimoto_matrix()
            mass = queries["mass"].to_numpy()
            pairs = pairs.with_columns(label=pl.Series(delta_label(
                pairs["delta"].to_numpy(), np.maximum(mass[pairs["a"].to_numpy()], mass[pairs["b"].to_numpy()]))))
            pairs = with_truth_relations(pairs, truths)
            pairs.write_parquet(args.out / f"pairs_{name}.parquet")
            members = np.arange(queries.height)
            all_truth_relations(truths, members)
            for size in (250, 400, queries.height):
                summary[f"{name}@{size}"] = summarise(pairs, queries.height, truths, members, rng, size,
                                                      1 if size == queries.height else args.draws)
            domain = queries["domain"].to_numpy()
            for dom in np.unique(domain):
                sub = np.flatnonzero(domain == dom)
                if len(sub) >= 250:
                    summary[f"{name}[{dom}]@250"] = summarise(pairs, len(sub), truths, sub, rng, 250, args.draws)
    summary["usage"] = scope.report()
    (args.out / "summary_panels.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("linked_share", "oracle_related_share")}
                      for k, v in summary.items() if k != "usage"}, indent=1))


if __name__ == "__main__":
    main()
