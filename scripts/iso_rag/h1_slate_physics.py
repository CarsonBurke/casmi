"""Read native H1 edge multiplicities and spectral scores on the complete frozen slate."""

from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.ktrain import keys_of
from casmi.omni.evaluate import count_basis
from scripts.iso_rag.c1_census import checked, read
from scripts.omni_np.evaluate import H1_DOMINANT_ADDUCTS, ID, h1_groups, h1_query_conditions, query_rr

PACK = Path("tmp/omni_np_20261124/eval/h1")
READ = Path("tmp/omni_np_20261124/read/h1.json")
ARCHIVE = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
SPECTRA = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store/meta.parquet")
FROZEN = Path("tmp/simdata_20261124/h1-compact/panel.parquet")
CHANNELS = ("kin2", "kin2_ll", "kin2_cell", "omni_np", "np_ll", "np_cell", "edges_per_scan", "zero_edge_share")


def counted_candidates(rows: pl.DataFrame, bags: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Join each candidate–scan to counted native geometry, with full ledger parity."""
    scan_rows = (rows.select(*ID, "row").join(bags.select("qid", "spectra"), on="qid", validate="m:1")
                 .explode("spectra", empty_as_null=False))
    codes = keys_of(scan_rows["row"].to_numpy(), scan_rows["spectra"].to_numpy())
    with np.load(path, allow_pickle=False) as data:
        keys, counts = data["keys"], data["edges"]
    idx = np.searchsorted(keys, codes)
    if (len(codes) != len(keys) or len(keys) != len(counts) or np.any(keys[1:] <= keys[:-1])
            or np.any(idx == len(keys)) or not np.array_equal(keys[idx], codes)
            or not np.unique(idx).size == len(keys)):
        raise ValueError("candidate–scan pairs differ from the native count ledger")
    return scan_rows.with_columns(edge_count=pl.Series(counts[idx])).group_by(ID).agg(
        edges_per_scan=pl.col("edge_count").mean(), zero_edge_share=-(pl.col("edge_count") == 0).mean()
    )


def strata(queries: pl.DataFrame) -> dict[str, pl.Expr]:
    common = pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)
    heavy = pl.col("query_mass") >= 550
    return h1_groups(queries) | {
        f"{mass}_{adduct}": m & a
        for mass, m in (("light", ~heavy), ("heavy", heavy))
        for adduct, a in (("common", common), ("minor", ~common))
    } | {
        f"{mass}_{ion}": m & (pl.col("adduct") == ion)
        for mass, m in (("light", ~heavy), ("heavy", heavy))
        for ion in queries["adduct"].unique().sort()
    }


def same_formula_auc(rows: pl.DataFrame) -> pl.DataFrame:
    """Use the best same-formula physical drawing per competition key and count ties half."""
    keys = rows.group_by("qid", "mkey").agg(pl.col("is_true").any(), *(
        pl.col(c).filter(pl.col(c).is_finite()).max() for c in CHANNELS
    )).with_columns(*(pl.col(c).filter("is_true").max().over("qid").alias(f"{c}_truth") for c in CHANNELS))
    return keys.group_by("qid").agg(
        pl.len().alias("same_formula_keys"),
        *(pl.col(c).filter("is_true").max().alias(f"{c}_truth") for c in CHANNELS),
        *((.5 * (pl.col(c) == pl.col(f"{c}_truth")).cast(pl.Float64)
           + (pl.col(c) < pl.col(f"{c}_truth")).cast(pl.Float64))
          .filter(~pl.col("is_true")).mean().alias(f"{c}_auc") for c in CHANNELS),
    )


def run(data: Path, out: Path) -> dict:
    record = read(data / READ)

    def signed(path: Path) -> Path:
        return checked(data / path, record["inputs"][str(Path("data") / path)])

    pack = data / PACK
    signed(PACK / "build.json")
    count_path = pack / "count.json"
    count = read(count_path)
    if count["basis"] != count_basis(pack, count["basis"]["adducts"]):
        raise ValueError("H1 count basis differs from the matched native pack")
    rows = pl.read_parquet(signed(PACK / "table.parquet"))
    bags = pl.read_parquet(signed(PACK / "queries.parquet"))
    frozen = pl.read_parquet(signed(FROZEN), columns=[*ID, "mkey", "is_true"])
    original = pl.read_parquet(signed(ARCHIVE), columns=[
        *ID, "formula", "query_mass", "omni_total", "omni_ll", "omni_r_cell",
    ]).rename({"omni_total": "kin2", "omni_ll": "kin2_ll", "omni_r_cell": "kin2_cell"})
    np_scores = pl.read_parquet(signed(PACK / "scores/omni-np_channels.parquet"),
                                columns=[*ID, "score", "ll", "r_cell"]).rename(
        {"score": "omni_np", "ll": "np_ll", "r_cell": "np_cell"}
    )
    if (rows.height != 76_600 or bags.height != 154 or bags["spectra"].list.len().sum() != 1997
            or not rows["ok"].all() or not rows.select(frozen.columns).sort(ID).equals(frozen.sort(ID))
            or rows.filter("is_true")["qid"].n_unique() != 145
            or not np_scores.select(ID).sort(ID).equals(rows.select(ID).sort(ID))):
        raise ValueError("H1 does not match the frozen complete archive")
    queries = h1_query_conditions(bags, pl.read_parquet(signed(SPECTRA), columns=["mol_id", "adduct"]), original)
    queries = queries.with_columns(n_scans=pl.col("spectra").list.len()).drop("spectra")
    edge_path = pack / "edges.npz"
    rows = (rows.join(original, on=ID, validate="1:1").join(np_scores, on=ID, validate="1:1")
            .join(counted_candidates(rows, bags, edge_path), on=ID, validate="1:1"))
    if rows.height != frozen.height:
        raise ValueError("the archived scorer tables omit candidates")
    truth_formula = rows.filter("is_true").select("qid", "formula").unique()
    if truth_formula.height != 145:
        raise ValueError("multiple exact formulas for a truth key in the archive")
    same_formula = rows.join(truth_formula, on=["qid", "formula"], how="semi")
    full = query_rr(queries, rows, CHANNELS)
    local = query_rr(queries, same_formula, CHANNELS)
    for label, frame, source in (
        ("all", full, record["groups"]["all"]["mrr_at_25"]),
        ("same formula", local, record["groups"]["all"]["truth_formula_diagnostic"]["mrr_at_25"]),
    ):
        if any(not isclose(frame[c].mean(), source[c], abs_tol=1e-12) for c in ("kin2", "omni_np")):
            raise ValueError(f"H1 {label} score parity failed")
    per = (full.join(local.select("qid", *(pl.col(c).alias(f"{c}_local_rr") for c in CHANNELS)),
                     on="qid", validate="1:1")
           .join(same_formula_auc(same_formula), on="qid", how="left", validate="1:1"))
    metrics = {}
    for label, cond in strata(queries).items():
        part = per.filter(cond)
        metrics[label] = {
            "queries": len(part), "truth_present": int(part["truth_present"].sum()),
            "mrr25": {c: part[c].mean() for c in CHANNELS},
            "same_formula_mrr25": {c: part[f"{c}_local_rr"].mean() for c in CHANNELS},
            "same_formula_mean_auc": {c: part[f"{c}_auc"].mean() for c in CHANNELS},
            "median_same_formula_keys": part["same_formula_keys"].median(),
            "median_truth_edges_per_scan": part["edges_per_scan_truth"].median(),
        }
    out.mkdir(exist_ok=False, parents=True)
    queries_path = out / "queries.parquet"
    per.write_parquet(queries_path)
    manifest = {"scope": "frozen H1 complete slate; expected MRR@25; exact-key within-formula AUC",
                "inputs": record["inputs"] | {str(p.relative_to(data)): receipt.file_digest(p)
                                             for p in (data / READ, count_path, edge_path)},
                "groups": metrics, "outputs": {queries_path.name: receipt.file_digest(queries_path)},
                "source": receipt.source_digests()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        metrics = run(args.data, args.out)
    names = ("all", "mass_ge550", "heavy_common", "heavy_minor", "light_common", "light_minor")
    print(json.dumps({name: metrics[name] for name in names}, indent=2))
    print(json.dumps(scope.report(), sort_keys=True))


if __name__ == "__main__":
    main()
