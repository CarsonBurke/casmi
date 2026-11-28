"""Test candidate fingerprint L2 scaling on frozen V6 NP500 scores."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit.report import PERM, PHYSICAL, RIGHT_K64, exact_identity, score_k64
from scripts.specworld.evaluate_stage1 import DATA
from scripts.specworld.substructure_families import BITS, packed_nnz

REPLAY = "np500-perm-on-right"


def slate(prep, panel, inputs):
    rows = pl.read_parquet(inputs.bind(prep / f"{panel}-rows.parquet"), columns=list(PHYSICAL))
    packed = np.load(inputs.bind(prep / f"{panel}-fingerprints.npy"), mmap_mode="r", allow_pickle=False)
    if packed.dtype != np.uint8 or packed.shape != (len(rows), BITS // 8):
        raise ValueError(f"{panel}: unexpected packed fingerprint layout")
    count = packed_nnz(packed.view(np.uint64))
    if np.any(count == 0):
        raise ValueError(f"{panel}: fingerprint with undefined L2 normalization")
    return rows.with_columns(pl.Series("nnz", count))


def measure(prep, v6, out):
    start = time.perf_counter()
    inputs = Inputs()
    checksums = dict(line.split(maxsplit=1)[::-1] for line in
                     inputs.bind(v6 / "artifact-digests.sha256").read_text().splitlines())
    native = json.loads(inputs.bind(v6 / "eval/fixed.json", checksums["eval/fixed.json"]).read_text())
    queries = pl.read_parquet(inputs.bind(prep / "query-roles.parquet")).filter(pl.col("panel") == RIGHT_K64)
    if len(queries) != 500 or queries["truth_formula"].n_unique() != 500 or queries["qid"].n_unique() != 500:
        raise ValueError("NP500 query bootstrap requires one distinct formula per query")
    slates = {p: slate(prep, p, inputs) for p in (RIGHT_K64, PERM)}
    metrics, tables = {}, {}
    for lane, panel in ((RIGHT_K64, RIGHT_K64), (PERM, PERM), (REPLAY, RIGHT_K64)):
        key = f"eval/{lane}-k64.parquet"
        scores = pl.read_parquet(inputs.bind(v6 / key, checksums[key]), columns=[*PHYSICAL, "expanded"])
        exact_identity(slates[panel], scores, PHYSICAL, f"{lane}: packed fingerprint and score roles")
        joined = scores.join(slates[panel], on=list(PHYSICAL), validate="1:1")
        joined = joined.with_columns(normalized=pl.col("expanded") / pl.col("nnz").cast(pl.Float64).sqrt())
        ranked, per_query = score_k64(DATA, panel, joined.with_columns(
            score=pl.col("expanded"), ll=pl.col("normalized"),
        ), inputs)
        raw = ranked["mrr_at_25"]["pathion"]
        if not np.isclose(raw, native["mrr"][lane]["expanded"], rtol=0, atol=1e-12):
            raise ValueError(f"{lane}: native V6 MRR changed")
        metrics[lane] = {"queries": ranked["queries"], "drawings": ranked["nominated_drawings"],
                         "native": raw, "l2": ranked["mrr_at_25"]["pathion_ll"],
                         "paired": paired((per_query["pathion_ll"] - per_query["pathion"]).to_numpy(),
                                          per_query["bag_id"].to_numpy())}
        tables[lane] = joined
    matched = tables[RIGHT_K64].join(tables[REPLAY], on=list(PHYSICAL), suffix="_swap", validate="1:1")
    correlations = matched.group_by("qid").agg(
        native=pl.corr("expanded", "expanded_swap", method="spearman"),
        l2=pl.corr("normalized", "normalized_swap", method="spearman"),
        nnz_abs_null_native=pl.corr("nnz", pl.col("expanded_swap").abs(), method="spearman"),
        nnz_abs_null_l2=pl.corr("nnz", pl.col("normalized_swap").abs(), method="spearman"),
    )
    rho = {}
    for name in correlations.columns[1:]:
        usable = correlations.filter(pl.col(name).is_finite())[name]
        rho[name] = {"median": usable.median(), "queries": len(usable)}
    if not np.isclose(rho["native"]["median"], native["rho"]["expanded"], rtol=0, atol=1e-12):
        raise ValueError("native V6 matched rho changed")
    both = correlations.filter(pl.col("native").is_finite() & pl.col("l2").is_finite())
    sample = np.random.default_rng(0).integers(len(both), size=(2000, len(both)), dtype=np.int32)
    rho_delta = np.median(both["l2"].to_numpy()[sample], axis=1) - np.median(both["native"].to_numpy()[sample], axis=1)
    report = {"mrr_at_25": metrics, "median_spearman": rho,
              "paired_rho_ci95": np.quantile(rho_delta, (.025, .975)).tolist(), "inputs": inputs.digests,
              "wall_s": time.perf_counter() - start}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prep", "v6", "out"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: check_unsealed(Path(path)))
    args = parser.parse_args()
    measure(args.prep, args.v6, args.out)
