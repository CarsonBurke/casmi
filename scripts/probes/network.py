"""Read transform-constrained query connectivity from the frozen netseed scan links."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.receipt import file_digest
from casmi.studies.netseed import TAILORING
from casmi.usage import Scope, process

DATA = Path("data")
ARCHIVE = DATA / "tmp/netseed_20261110"
EVAL = DATA / "eval_lists/v1/queries.parquet"
RAW = DATA / "raw/competition/test.parquet"
THRESHOLDS = (0.60, 0.70, 0.80)
DELTAS = tuple(sorted(TAILORING, key=lambda f: formula_mass(parse_formula(f))))
DELTA_MASS = np.array([formula_mass(parse_formula(f)) for f in DELTAS])
DELTA_COUNTS = np.stack([formula_vector(parse_formula(f)) for f in DELTAS])


def hypotheses(mass_diff, pmz_a, pmz_b, different_adduct):
    """Nearest compatible elemental mass or neutral-zero adduct label."""
    tol = np.maximum((pmz_a + pmz_b) * 1e-5, 0.002)
    absolute = np.abs(mass_diff)
    at = np.searchsorted(DELTA_MASS, absolute).clip(1, len(DELTA_MASS) - 1)
    at -= np.abs(absolute - DELTA_MASS[at - 1]) < np.abs(absolute - DELTA_MASS[at])
    match = np.where(np.abs(absolute - DELTA_MASS[at]) <= tol, at, -1)
    return np.where((absolute <= tol) & different_adduct, len(DELTAS), match)


def visible():
    raw = pl.read_parquet(RAW, columns=["spectrum_id", "molecule_id", "precursor_mz", "adduct", "ionization_mode"])
    stored = pl.read_parquet(DATA / "test/spectra.parquet", columns=[
        "spec_id", "spectrum_id", "molecule_id", "precursor_mz", "adduct", "mode",
    ])
    assert stored["spec_id"].to_list() == list(range(raw.height))
    assert raw.rename({"ionization_mode": "mode"}).equals(stored.drop("spec_id"))
    queries = pl.read_parquet(DATA / "test/queries.parquet").rename({"mol_id": "qid"})
    assert set(queries["molecule_id"]) == set(raw["molecule_id"])
    return queries, stored


def evaluation():
    queries = pl.read_parquet(EVAL, columns=["qid", "spectra", "formula", "key", "pool"])
    spectra = pl.scan_parquet(DATA / "corpus/spectra_store/meta.parquet").with_row_index("row").filter(
        pl.col("row").is_in(queries["spectra"].explode(empty_as_null=False).implode())
    ).select(pl.col("row").alias("spec_id"), "precursor_mz", "adduct", "mode").collect()
    return queries, spectra


def bind(queries, spectra, kind):
    roster = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls("spectra")
    outer = pl.read_parquet(ARCHIVE / f"best_{kind}_{kind}.parquet", columns=["query", "q_row"]).cast(pl.Int64)
    assert outer.sort(["query", "q_row"]).equals(
        roster.cast(pl.Int64).rename({"qid": "query", "spectra": "q_row"}).sort(["query", "q_row"])
    )
    spectra = spectra.select(pl.col("spec_id").cast(pl.Int64), "precursor_mz", "adduct", "mode")
    links = pl.read_parquet(ARCHIVE / f"links_{kind}_{kind}.parquet").filter(
        (pl.col("query") != pl.col("neighbour")) & (pl.col("score") >= min(THRESHOLDS))
    ).with_columns(
        pair_a=pl.min_horizontal("query", "neighbour"),
        pair_b=pl.max_horizontal("query", "neighbour"),
    )
    for endpoint, row, owner in (("a", "q_row", "query"), ("b", "l_row", "neighbour")):
        fields = spectra.rename({k: f"{k}_{endpoint}" for k in ("precursor_mz", "adduct", "mode")}).join(
            roster.cast(pl.Int64), left_on="spec_id", right_on="spectra", validate="1:m"
        )
        n = links.height
        links = links.join(fields, left_on=[row, owner], right_on=["spec_id", "qid"], validate="m:1")
        assert links.height == n
    assert (links["mode_a"] == links["mode_b"]).all()
    assert (links["matched"] >= 6).all()
    return links


def mass_labels(links):
    a = [parse_adduct(k) for k in links["adduct_a"]]
    b = [parse_adduct(k) for k in links["adduct_b"]]
    pmz_a, pmz_b = (links[f"precursor_mz_{side}"].to_numpy() for side in ("a", "b"))
    good = np.array([x is not None and y is not None and x.n_mol == y.n_mol == 1
                     and abs(x.charge) == 1 and x.charge == y.charge for x, y in zip(a, b, strict=True)])
    diff = np.array([x.neutral_mass(p) - y.neutral_mass(q) if ok else np.nan
                     for x, y, p, q, ok in zip(a, b, pmz_a, pmz_b, good, strict=True)])
    different = np.array([x.delta != y.delta if ok else False for x, y, ok in zip(a, b, good, strict=True)])
    assert np.allclose(diff[good], links["delta"].to_numpy()[good], atol=1e-9, rtol=0)
    label = hypotheses(diff, pmz_a, pmz_b, different)
    return links.with_columns(label=pl.Series(label), direction=pl.Series(np.where(diff >= 0, 1, -1))).filter(
        pl.col("label") >= 0
    )


def evaluated(links, queries):
    by_id = {qid: (formula_vector(parse_formula(f)), key)
             for qid, f, key in queries.select("qid", "formula", "key").iter_rows()}
    correct = []
    for a, b, label, direction in links.select("query", "neighbour", "label", "direction").iter_rows():
        af, ak = by_id[a]
        bf, bk = by_id[b]
        correct.append(ak == bk if label == len(DELTAS) else np.array_equal(af - bf, direction * DELTA_COUNTS[label]))
    structural = (pl.scan_parquet(ARCHIVE / "seeds_eval.parquet").select(
        pl.min_horizontal("qid", "neighbour").alias("pair_a"),
        pl.max_horizontal("qid", "neighbour").alias("pair_b"),
        "one",
    ).group_by("pair_a", "pair_b").agg(pl.col("one").any()).collect())
    return links.with_columns(exact=pl.Series(correct, dtype=pl.Boolean)).join(
        structural, on=["pair_a", "pair_b"], how="left", validate="m:1"
    )


def counts(rows, n):
    endpoints = set(rows["query"]) | set(rows["neighbour"])
    return {"pairs": rows.height, "networked": len(endpoints), "fraction": len(endpoints) / n}


def summarize(queries, spectra, kind):
    raw = bind(queries, spectra, kind)
    selected = mass_labels(raw).sort(
        ["score", "matched", "q_row", "l_row"], descending=[True, True, False, False]
    ).unique(["pair_a", "pair_b"], keep="first", maintain_order=True)
    if kind == "eval":
        selected = evaluated(selected, queries)
    results = {}
    for threshold in THRESHOLDS:
        active = selected.filter(pl.col("score") >= threshold)
        info = counts(active, queries.height)
        info["spectral_only"] = counts(raw.filter(pl.col("score") >= threshold).unique(
            ["pair_a", "pair_b"]), queries.height)
        for name, probe in (("biosynthetic", active.filter(pl.col("label") < len(DELTAS))),
                            ("adduct", active.filter(pl.col("label") == len(DELTAS)))):
            info[name] = counts(probe, queries.height)
            if kind == "eval":
                info[name] |= {"correct": int(probe["exact"].sum()), "precision": probe["exact"].mean()}
        if kind == "eval":
            bios = active.filter((pl.col("label") < len(DELTAS)) & pl.col("exact"))
            info["exact_with_cached_structural_check"] = bios["one"].count()
            info["exact_and_one_exchange"] = int(bios["one"].sum())
            pools = {qid: pool for qid, pool in queries.select("qid", "pool").iter_rows()}
            for pool in sorted(set(pools.values())):
                within = active.filter(pl.Series([pools[a] == pools[b] == pool for a, b in
                                                  active.select("query", "neighbour").iter_rows()], dtype=pl.Boolean))
                info[f"within_{pool}"] = counts(within, sum(p == pool for p in pools.values())) | {
                    "correct": int(within["exact"].sum()), "precision": within["exact"].mean(),
                }
        info["labels"] = {(*DELTAS, "adduct")[label]: n
                          for label, n in active.group_by("label").len().sort("label").iter_rows()}
        results[str(threshold)] = info
    return {"queries": queries.height, "spectra": spectra.height, "scores": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with Scope() as scope:
        out = {k: summarize(*loader(), k) for k, loader in (("test", visible), ("eval", evaluation))}
        paths = (RAW, EVAL, DATA / "test/queries.parquet", DATA / "test/spectra.parquet",
                 DATA / "corpus/spectra_store/meta.parquet", ARCHIVE / "seeds_eval.parquet",
                 *(ARCHIVE / f"{name}_{kind}_{kind}.parquet" for name in ("links", "best") for kind in ("eval", "test")))
        out["inputs"] = {str(p): file_digest(p) for p in paths}
    out["usage"] = {"scope": scope.report(), "process": process()}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for kind in ("test", "eval"):
        print(kind, {x: (v["pairs"], v["networked"], v["biosynthetic"].get("precision"))
                     for x, v in out[kind]["scores"].items()})


if __name__ == "__main__":
    main()
