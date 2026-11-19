"""Read full formula-bucket coverage and truth-popularity sensitivity for the four frozen toys."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process


def library_counts(data, mol_ids, library):
    """Count representatives once per formula. Combine corpus metric-equivalent anchors with library key aliases."""
    store = data / "e2s/isomers"

    def arr(name):
        return np.load(store / f"{name}.npy", mmap_mode="r")

    groups, own = arr("anchors/group"), arr("anchors/own")
    assert np.array_equal(library["mol_id"].to_numpy(), np.arange(len(library)))
    measured = library.filter(pl.col("n_spectra") > 0)
    ids = measured["mol_id"].to_numpy()
    anchored = np.unique(own[ids[ids < len(own)]])
    anchored = anchored[anchored >= 0]
    aliases = (
        pl.concat([measured["key"], measured["train_ik14s"].explode(empty_as_null=False)])
        .drop_nulls()
        .unique()
    )
    keys = set(aliases.to_numpy().astype("S14").tolist())
    counts = {}
    off, rep = arr("group_off"), arr("group_rep")
    raw, key_rows, canonical = arr("ik14"), arr("key_rows"), arr("key")
    for g in np.unique(groups[mol_ids]):
        if g < 0:
            counts[g] = 0
            continue
        lo, hi = int(off[g]), int(off[g] + rep[g])
        # Only as-yet uncounted representatives are added by the other identity mappings.
        covered = np.fromiter((key in keys for key in raw[lo:hi].tolist()), bool, hi - lo)
        a, b = np.searchsorted(anchored, [lo, hi])
        covered[anchored[a:b] - lo] = True
        a, b = np.searchsorted(key_rows, [lo, hi])
        covered[key_rows[a:b] - lo] |= np.fromiter(
            (key in keys for key in canonical[a:b].tolist()), bool, b - a
        )
        counts[g] = int(covered.sum())
    assert np.all(library["n_spectra"].to_numpy()[mol_ids] > 0)
    nr = arr("anchors/isomers")[mol_ids]
    nm = np.array([counts[g] for g in groups[mol_ids]]) - (own[mol_ids] >= 0)
    assert ((nm >= 0) & (nm <= nr)).all()
    return pl.DataFrame({"mol_id": mol_ids, "rivals": nr, "measured": nm})


def standardize(scores, target):
    """Poststratify to supported target weight only. ESS is over endpoints, before pair clustering."""
    grouped = scores.group_by("pop_bin").agg(pl.len().alias("n"), pl.col("top1", "rr").mean())
    strata = grouped.join(target, on="pop_bin")
    mass = strata["mass"].sum()
    if not mass:
        return dict(n=scores.height, contributing=0, supported_mass=0.0, ess=0.0, top1=None, rr=None)
    weight = strata["mass"].to_numpy() / mass
    return dict(
        n=scores.height,
        contributing=int(strata["n"].sum()),
        supported_mass=mass,
        ess=1 / np.sum(weight**2 / strata["n"].to_numpy()),
        top1=float(weight @ strata["top1"].to_numpy()),
        rr=float(weight @ strata["rr"].to_numpy()),
    )


def run(data, out):
    lib = pl.read_parquet(
        data / "library/structures.parquet", columns=["mol_id", "key", "train_ik14s", "n_spectra"]
    )
    q = pl.read_parquet(out / "question_queries.parquet", columns=["qid", "pool"]).rename({"qid": "mol_id"})
    q = q.with_columns(qid=pl.col("mol_id").cast(pl.Int64), toy=pl.lit("questions"))
    panels = pl.read_parquet(out / "relation_panels.parquet").filter(pl.col("split") == "test")
    pairs = (
        panels.select("qid", "pool", key=pl.col("candidates").list.first())
        .join(lib.select("key", "mol_id"), on="key", validate="m:1")
        .drop("key")
        .with_columns(toy=pl.lit("relations"))
    )
    holds = pl.read_parquet(data / "aligned/holdouts/novel_z.parquet").filter(pl.col("kind") == "structure")
    meta = pl.concat([q, pairs.select(q.columns)]).join(
        lib.select("mol_id", "n_spectra"), on="mol_id", validate="m:1"
    )
    meta = meta.join(
        library_counts(data, meta["mol_id"].unique().to_numpy(), lib), on="mol_id", validate="m:1"
    )
    meta = meta.join(
        holds.select(pl.col("mol_id").cast(pl.UInt32), "acyclic"), on="mol_id", how="left", validate="m:1"
    )
    meta = meta.with_columns(
        pop_bin=pl.col("n_spectra")
        .cut([1, 5, 20, 100], labels=["1", "2–5", "6–20", "21–100", "101+"])
        .cast(pl.String)
    )
    qrank = pl.read_parquet(out / "question_ranks.parquet")
    ref = qrank.filter((pl.col("arm") == "reference") & (pl.col("pool") == "measured")).select(
        "qid", toy=pl.lit("questions"), compared=pl.col("keys") - 1, reference_top1="top1"
    )
    rrank = pl.read_parquet(out / "relation_predictions.parquet").filter(pl.col("fraction") == 1)
    ref = ref.with_columns(compared_db=pl.col("compared"))
    rref = (
        pl.read_parquet(out / "relation_reference.parquet")
        .filter(pl.col("width") == 8)
        .join(
            rrank.filter((pl.col("width") == 8) & (pl.col("model") == "joint")).select("qid", "actual"),
            on="qid",
            validate="1:1",
        )
        .select("qid", toy=pl.lit("relations"), compared=pl.col("actual") - 1, reference_top1="top1")
    )
    # The pair toy can offer a measured corpus isomer absent from the database.
    # Count only distinct catalogue rivals of this query among the actually compared options.
    anchors = data / "e2s/isomers/anchors"
    own = np.load(anchors / "own.npy", mmap_mode="r")
    group = np.load(anchors / "group.npy", mmap_mode="r")
    opts = (
        panels.join(rref.select("qid"), on="qid", how="semi")
        .select("qid", key=pl.col("candidates").list.slice(1, 7))
        .explode("key", empty_as_null=False)
        .join(lib.select("key", "mol_id"), on="key", validate="m:1")
        .join(pairs.select("qid", truth="mol_id"), on="qid", validate="m:1")
    )
    cm, tm = opts["mol_id"].to_numpy(), opts["truth"].to_numpy()
    same = (own[cm] >= 0) & (own[cm] != own[tm]) & (group[cm] == group[tm])
    in_db = (
        opts.with_columns(db=pl.Series(own[cm]), valid=pl.Series(same))
        .filter("valid")
        .group_by("qid")
        .agg(compared_db=pl.col("db").n_unique())
    )
    rref = rref.join(in_db, on="qid", how="left").with_columns(pl.col("compared_db").fill_null(0))
    meta = meta.join(
        pl.concat([ref, rref], how="vertical_relaxed"), on=["qid", "toy"], how="left", validate="1:1"
    )
    assert meta.filter(pl.col("compared_db") > pl.col("measured")).is_empty()
    bucket = qrank.filter((pl.col("pool") == "bucket") & (pl.col("arm") == "oracle")).select("qid", "keys")
    assert (
        meta.filter(pl.col("toy") == "questions")
        .join(bucket, on="qid", validate="1:1")
        .select((pl.col("rivals") + 1 == pl.col("keys")).all())
        .item()
    )
    meta.write_parquet(out / "panel_support.parquet")
    target = (
        meta.filter(pl.col("pool") == "z_np")
        .group_by("pop_bin")
        .len()
        .select("pop_bin", mass=pl.col("len") / pl.col("len").sum())
    )
    pop = meta.select("qid", "toy", "pop_bin")
    core = pl.read_parquet(out / "relation_core_predictions.parquet").filter(pl.col("fraction") == 1)
    cells = []
    for contest in ("far", "measured", "bucket", "zero_pop"):
        sub = qrank.filter(
            (pl.col("pool") == contest)
            & pl.col("cell").str.starts_with("z")
            & pl.col("arm").is_in(["tree8", "joint8", "bernoulli_flat", "PMI", "F", "reference"])
        )
        cells.append(sub.select("qid", "arm", "top1", "rr", toy=pl.lit("questions"), sample=pl.lit(contest)))
    for width in (2, 8):
        for label, mask in [
            ("all", pl.lit(True)),
            ("np", pl.col("pool") == "np"),
            ("strong", pl.col("high")),
        ]:
            sub = rrank.filter(
                (pl.col("width") == width)
                & mask
                & pl.col("model").is_in(["joint", "unary_graph", "unary", "W1"])
            )
            cells.append(
                sub.select(
                    "qid",
                    arm="model",
                    top1="top1",
                    rr="rr",
                    toy=pl.lit("relations"),
                    sample=pl.lit(f"{label}{width}"),
                )
            )
        sub = core.filter((pl.col("width") == width) & pl.col("exact"))
        cells.append(
            sub.select(
                "qid",
                arm="model",
                top1="top1",
                rr="rr",
                toy=pl.lit("relations"),
                sample=pl.lit(f"exact{width}"),
            )
        )
    all_scores = pl.concat(cells, how="vertical_relaxed").join(pop, on=["qid", "toy"], validate="m:1")
    rows = []
    for (toy, sample, arm), scores in all_scores.group_by("toy", "sample", "arm"):
        rows.append(dict(toy=toy, sample=sample, arm=arm, **standardize(scores, target)))
    pl.DataFrame(rows).sort("toy", "sample", "arm").write_parquet(out / "popularity_standardized.parquet")
    print("target", target.sort("pop_bin").rows())
    assert core.filter((pl.col("model") == "core") & (pl.col("width") == 8)).height == len(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with Scope(whole=True) as scope:
        run(a.data, a.out)
    (a.out / "panel_coverage_usage.json").write_text(
        json.dumps({"scope": scope.report(), "main": process()}, indent=2) + "\n"
    )
