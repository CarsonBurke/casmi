"""Read fitted source priors on the frozen series catalogue rosters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.metric import grouped_rr
from casmi.prior2.choice import score
from casmi.prior2.packed_store import PackedStore
from scripts.prior2.admit import alias_pairs

BOARD_SHARES = (.40, .60, .78, .90)
ARMS = ("popularity", "np_first", "plant", "measurement")


def describe(rows):
    frame = rows.select("annotated", "popularity_bin", *ARMS)
    cells = {}
    for name, subset in (
        ("all", frame),
        ("annotated", frame.filter("annotated")),
        ("unannotated", frame.filter(~pl.col("annotated"))),
        ("obscure_annotated", frame.filter(pl.col("annotated") & (pl.col("popularity_bin") == 0))),
        ("obscure_unannotated", frame.filter(~pl.col("annotated") & (pl.col("popularity_bin") == 0))),
    ):
        if not len(subset):
            cells[name] = {"n": 0}
            continue
        cells[name] = {
            "n": len(subset),
            "rr25": subset.select(pl.col(ARMS).mean()).row(0, named=True),
            "paired_delta_vs_np_first": subset.select(
                *[(pl.col(arm) - pl.col("np_first")).mean().alias(arm)
                  for arm in ARMS if arm != "np_first"]
            ).row(0, named=True),
        }
    if cells["annotated"]["n"] and cells["unannotated"]["n"]:
        a = cells["annotated"]["paired_delta_vs_np_first"]
        u = cells["unannotated"]["paired_delta_vs_np_first"]
        cells["annotated_share_sensitivity"] = {
            str(share): {arm: share * a[arm] + (1 - share) * u[arm] for arm in a}
            for share in BOARD_SHARES
        }
        cells["break_even_share"] = {
            arm: (float(-u[arm] / (a[arm] - u[arm]))
                  if a[arm] != u[arm] and 0 <= -u[arm] / (a[arm] - u[arm]) <= 1 else None)
            for arm in a
        }
    return cells


def load_model(path):
    header = json.loads((path / "fit.json").read_text())
    parameters = path / "model.npz"
    if receipt.file_digest(parameters) != header["output"]:
        raise ValueError("prior2 parameters differ from their fit publication")
    with np.load(parameters) as model:
        if tuple(model["heads"]) != ARMS[2:]:
            raise ValueError("prior2 head order changed")
        return model["coefficients"] * model["scale"][:, None]


def signed_table(path, header, expected):
    signature = receipt.file_digest(path)
    if signature != header[expected]:
        raise ValueError(f"{path} differs from its signed publication")
    return pl.read_parquet(path)


def annotated_aliases(store, rows):
    mask = (store.flags[rows] & (COCONUT | LOTUS)) != 0
    aliases, representative = alias_pairs(store)
    order = np.argsort(rows)
    selected = np.isin(representative, rows)
    at = np.searchsorted(rows, representative[selected], sorter=order)
    np.logical_or.at(mask, order[at], (store.flags[aliases[selected]] & (COCONUT | LOTUS)) != 0)
    return mask


def series(data, store, model, workers):
    reserve = data / "bench/series-guard/confirmation-v1"
    reservation = json.loads((reserve / "manifest.json").read_text())
    roles = signed_table(reserve / "members.parquet", reservation["outputs"], "members.parquet").filter(
        pl.col("role") == "dev"
    )
    provenance = (data / "tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse"
                  / "provenance-catalogue-v1")
    windows = signed_table(
        provenance / "queries.parquet",
        json.loads((provenance / "manifest.json").read_text())["outputs"],
        "queries.parquet",
    ).select("pop", pl.col("local").cast(pl.UInt32).alias("qid"), "truth_in_window")

    inputs = []
    for arm in ("np", "enveda"):
        base = data / "bench" / f"{arm}-series"
        header = json.loads((base / "v1/manifest.json").read_text())
        groups = roles.filter(pl.col("arm") == f"{arm}-series").select(
            pl.col("panel_qid").alias("qid"), "cluster"
        )
        queries = signed_table(base / "v1/queries.parquet", header["outputs"], "queries.parquet")
        prior_header = json.loads((base / "prior-v1/report.json").read_text())
        prior = signed_table(base / "prior-v1/per-query.parquet", prior_header, "per_query").select(
            "qid", "truth_pop", pl.col("popularity_rr").alias("popularity"), pl.col("np_first_rr").alias("np_first")
        )
        rows = (
            queries.join(groups, on="qid", validate="1:1").join(prior, on="qid", validate="1:1")
            .join(windows.filter(pl.col("pop") == arm), on="qid", validate="1:1")
            .select("pop", "qid", "cluster", "catalogue_row", "truth_pop", "popularity", "np_first", "truth_in_window")
        )
        if len(rows) != len(groups):
            raise ValueError(f"{arm} development roster differs from its reservation")
        inputs.append(rows)
    rows = pl.concat(inputs)
    rows = rows.with_columns(pl.Series("group", store.group_of(rows["catalogue_row"].to_numpy()))).sort(
        "group", "pop", "qid"
    )
    ids = rows["catalogue_row"].to_numpy()
    query_groups = rows["group"].to_numpy()
    groups = np.unique(query_groups)
    offsets = np.r_[0, np.cumsum(store.group_rep[groups], dtype=np.int64)]
    pack = PackedStore(store.path / "fp.npy", workers)
    out = []
    row_at = 0
    group_at = 0
    while group_at < len(groups):
        stop = max(group_at + 1, int(np.searchsorted(offsets, offsets[group_at] + (1 << 17), side="right") - 1))
        batch = groups[group_at:stop]
        physical = np.concatenate([np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g])
                                   for g in batch])
        utilities = score(pack.take(physical), model)
        for i, group in enumerate(batch, start=group_at):
            first = offsets[i] - offsets[group_at]
            last = offsets[i + 1] - offsets[group_at]
            local = utilities[first:last]
            while row_at < len(rows) and query_groups[row_at] == group:
                truth = physical[first:last] == ids[row_at]
                if truth.sum() != 1:
                    raise ValueError("the signed truth is missing from its formula representatives")
                out.append([grouped_rr(np.array([0]), truth, local[:, head])[0] for head in range(local.shape[1])])
                row_at += 1
        group_at = stop
    readings = np.asarray(out)
    return rows.with_columns(
        pl.Series("plant", readings[:, 0]), pl.Series("measurement", readings[:, 1]),
        pl.Series("annotated", annotated_aliases(store, ids)),
        pl.when(pl.col("truth_pop") < 1.5).then(0).otherwise(1).alias("popularity_bin"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=.05) as scope:
        store = IsomerStore.open(args.data / "e2s/isomers", unmasked=True)
        predictions = series(args.data, store, load_model(args.model), args.workers)
        cells = {}
        for name in ("np", "enveda"):
            panel = predictions.filter(pl.col("pop") == name)
            cells[name] = {
                "all_bags_known_only": describe(panel),
                "in_window_known_only": describe(panel.filter("truth_in_window")),
            }
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    receipt.write(args.out, {
        "panels": cells, "fit": receipt.file_digest(args.model / "fit.json"),
        "builder": receipt.file_digest(Path(__file__)),
        "scope": scope.report(), "process": usage.process(),
        "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
    })


if __name__ == "__main__":
    main()
