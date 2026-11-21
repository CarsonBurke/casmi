"""Pair bench's archived static prior and strict inverse on the series development bags."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.metric import MAX_RANK

INVERSE_RUN = "tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse"
PROVENANCE = f"{INVERSE_RUN}/provenance-catalogue-v1"
INVERSE = "roster/v2/scores/guarded-w1-inverse-ema-v1"
RESERVATION = "bench/series-guard/confirmation-v1"


def read(data, path, files, *, manifest="manifest.json", binding="outputs", columns=None):
    path = Path(path)
    header_path = path.with_name(manifest)
    header = json.loads((data / header_path).read_text())
    expected = header[binding]
    if binding == "outputs":
        expected = expected[path.name]
    digest = receipt.file_digest(data / path)
    if digest != expected:
        raise ValueError(f"{path} does not match {header_path}")
    files[str(path)] = digest
    files[str(header_path)] = receipt.file_digest(data / header_path)
    return pl.read_parquet(data / path, columns=columns)


def summarize(rows, rng):
    inverse = pl.col("inverse_rr")
    prior = pl.col("np_first_rr")
    delta = (prior - inverse).alias("delta")
    gain = (pl.max_horizontal(inverse, prior) - inverse).alias("selector_gain")
    sums = (
        rows.group_by("cluster")
        .agg(pl.len(), delta.sum(), gain.sum())
        .sort("cluster")
        .drop("cluster")
        .to_numpy()
    )
    n_clusters = len(sums)
    samples = np.empty((2000, 2))
    for sample in samples:
        draw = sums[rng.integers(n_clusters, size=n_clusters)].sum(axis=0)
        sample[:] = draw[1:] / draw[0]
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    return rows.select(
        pl.len().alias("n"),
        pl.col("cluster").n_unique().alias("clusters"),
        pl.col("identities").median().alias("median_identities"),
        pl.col("popularity_rr", "np_member_rr", "np_first_rr", "inverse_rr").mean(),
        gain.mean(),
        ((prior == 1) & (inverse < 1)).sum().alias("prior_only_top1"),
        ((inverse == 1) & (prior < 1)).sum().alias("inverse_only_top1"),
    ).row(0, named=True) | {
        "prior_minus_inverse_ci95": intervals[:, 0].tolist(),
        "selector_gain_ci95": intervals[:, 1].tolist(),
    }


def measure(data):
    files = {}
    roles = read(data, f"{RESERVATION}/members.parquet", files).filter(pl.col("role") == "dev")
    reservation = json.loads((data / RESERVATION / "manifest.json").read_text())
    queries = read(
        data, f"{PROVENANCE}/queries.parquet", files,
        columns=["qid", "pop", "local", "cls", "truth_row", "truth_in_window", "truth_metric"],
    ).with_columns(pl.col("local").cast(pl.UInt32))
    provenance = json.loads((data / PROVENANCE / "manifest.json").read_text())
    inverse_header = json.loads((data / INVERSE / "manifest.json").read_text())
    inverse_policy = tuple(inverse_header[key] for key in ("negative_regime", "scope_name", "tie_break"))
    if inverse_policy != ("strict", "truth_formula", "isomer_row"):
        raise ValueError("the archive must be the strict truth-formula inverse with archived tie breaking")
    roster_path = f"{INVERSE_RUN}/plan/roster.json"
    files[roster_path] = receipt.file_digest(data / roster_path)
    roster = json.loads((data / roster_path).read_text())
    if (
        inverse_header["roster"] != files[roster_path]
        or roster["outputs"]["queries.parquet"] != provenance["inputs"]["queries.parquet"]
        or roster["isomer_build"] != provenance["isomer_build"]
    ):
        raise ValueError("the inverse and provenance archives do not use the same roster release")
    head = read(data, f"{INVERSE}/top64.parquet", files, columns=["qid", "isomer_row", "rank"])
    head = head.rename({"isomer_row": "truth_row"})
    rng = np.random.default_rng(0)
    report = {}
    for population, expected_inverse in (("np", .50795), ("enveda", .83776)):
        arm = f"{population}-series"
        split_path = f"bench/{arm}/v1/manifest.json"
        truth_path = f"bench/{arm}/v1/queries.parquet"
        truth = read(
            data, truth_path, files,
            columns=["qid", "key", "catalogue_row", "np_db"],
        ).rename({"qid": "local"})
        prior_dir = f"bench/{arm}/prior-v1"
        prior_header = json.loads((data / prior_dir / "report.json").read_text())
        for name in (split_path, truth_path):
            reserved_digest = next(
                digest for path, digest in reservation["inputs"].items() if path.endswith(f"/data/{name}")
            )
            if reserved_digest != files[name]:
                raise ValueError(f"{name} differs from the reserved release")
        if (
            prior_header["split"] != files[split_path]
            or roster["inputs"][split_path] != files[split_path]
            or prior_header["isomers_build"] != roster["isomer_build"]
        ):
            raise ValueError(f"{arm} prior and inverse do not bind to the same catalogue and panel")
        prior = read(
            data, f"{prior_dir}/per-query.parquet", files, manifest="report.json", binding="per_query"
        ).rename({"qid": "local"})
        if inverse_header["counts"][population]["rows"] != prior["identities"].sum():
            raise ValueError(f"{arm} inverse and prior candidate counts differ")
        dev = roles.filter(pl.col("arm") == arm).select(pl.col("panel_qid").alias("local"), "cluster")
        rows = (
            queries.filter(pl.col("pop") == population)
            .join(dev, on="local", validate="1:1")
            .join(truth, on="local", validate="1:1")
            .join(prior, on="local", validate="1:1")
            .join(head, on=["qid", "truth_row"], how="left", validate="1:1")
            .with_columns(inverse_rr=pl.when(pl.col("rank") <= MAX_RANK).then(1 / pl.col("rank")).otherwise(0.0))
            .sort("local")
        )
        invalid = (pl.col("truth_row") != pl.col("catalogue_row")) | (pl.col("key") != pl.col("truth_metric"))
        if len(rows) != len(dev) or rows.filter(invalid.fill_null(True) | (pl.col("cls") != "C2")).height:
            raise ValueError(f"{arm} does not bind to the archived truth representatives and development roles")
        if abs(rows["inverse_rr"].mean() - expected_inverse) > 0.000005:
            raise ValueError(f"{arm} inverse archive diverges from published RR")
        arm_report = {"dev": summarize(rows, rng), "in_window": summarize(rows.filter(pl.col("truth_in_window")), rng)}
        if population == "np":
            # Restrict matched strata to comparable catalogue-size support.
            bands = [
                ("all", pl.lit(True)),
                ("le100", pl.col("identities") <= 100),
                ("101_to_500", pl.col("identities").is_between(101, 500)),
                ("gt500", pl.col("identities") > 500),
            ]
            for band, condition in bands:
                arm_report[band + "_by_annotation"] = {
                    str(annotated): summarize(rows.filter(condition & (pl.col("np_db") == annotated)), rng)
                    for annotated in (False, True)
                }
        report[arm] = arm_report
    return {"panels": report, "inputs": files, "inverse": inverse_header["checkpoint"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=0.05) as scope:
        result = measure(args.data)
    receipt.write(args.out, result | {
        "builder": receipt.file_digest(Path(__file__)),
        "scope": scope.report(),
        "process": usage.process(),
        "io": {k: int(v) for k, v in (
            line.split(": ") for line in Path("/proc/self/io").read_text().splitlines()
        ) if k in ("read_bytes", "write_bytes")},
    })


if __name__ == "__main__":
    main()
