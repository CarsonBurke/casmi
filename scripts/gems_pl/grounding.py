"""Stage the measured subformula grounding channel for low-ambiguity mass windows."""

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.quality import explained_share, formula_vector
from casmi.spectra import SpectrumStore


KEYS = ("case_id", "hypothesis", "formula")


def stage(data: Path, roster: Path, out: Path) -> dict:
    manifest = json.loads((roster / "manifest.json").read_text())
    paths = {k: signed(roster / f"{k}.parquet", manifest["outputs"][f"{k}.parquet"])
             for k in ("cases", "open", "inserts")}
    cases = pl.read_parquet(paths["cases"]).filter(pl.col("open_size").is_between(1, 7))
    chosen = cases["case_id"].implode()
    rivals = (pl.scan_parquet(paths["open"]).filter(pl.col("case_id").is_in(chosen))
              .select(*KEYS).unique().collect())
    inserted = pl.read_parquet(paths["inserts"], columns=list(KEYS)).filter(pl.col("case_id").is_in(chosen))
    query = pl.concat((rivals, inserted)).unique().sort(*KEYS)
    query = query.join(cases.select("case_id", "source_scan", "precursor_mz", "store"), on="case_id", validate="m:1")
    stores = {name: SpectrumStore(data / name) for name in cases["store"].unique().to_list()}
    estimates = np.empty(len(query), np.float64)

    @cache
    def peaks(store_name, scan):
        mz, intensity = stores[store_name].peaks(scan)
        if len(mz) > 60:
            best = np.argsort(-intensity, kind="stable")[:60]
            mz, intensity = mz[best], intensity[best]
        return mz, intensity

    vectors = {f: formula_vector(f) for f in query["formula"].unique()}
    for i, (f, adduct, source, scan, precursor) in enumerate(
            query.select("formula", "hypothesis", "store", "source_scan", "precursor_mz").iter_rows()):
        mz, intensity = peaks(source, scan)
        estimates[i] = explained_share(vectors[f], adduct, precursor, mz, intensity)
    values = query.select(*KEYS).with_columns(pl.Series("grounded", estimates, nan_to_null=True)).sort(*KEYS)
    scores_path = out / "grounded.parquet"
    values.write_parquet(scores_path)
    best_rival = rivals.join(values, on=list(KEYS), validate="1:1").group_by("case_id").agg(
        rival=pl.col("grounded").max())
    true = inserted.join(values, on=list(KEYS), validate="1:1").group_by("case_id").agg(true=pl.col("grounded").max())
    paired = true.join(best_rival, on="case_id", validate="1:1").drop_nulls()
    # Shared-formula isomers receive the same score by construction.
    threshold = [
        {"min_grounded": cut, "rivals_passing": best_rival.filter(pl.col("rival") >= cut).height,
         "truths_passing": true.filter(pl.col("true") >= cut).height}
        for cut in (.6, .8, .9, .95, .98)]
    return {"input": receipt.file_digest(roster / "manifest.json"), "rows": len(values), "cases": len(cases),
            "open_nonempty": len(best_rival), "with_truth": len(true), "finite_paired": len(paired),
            "strict_true_better": paired.filter(pl.col("true") > pl.col("rival")).height,
            "ties": paired.filter(pl.col("true") == pl.col("rival")).height,
            "thresholds": threshold, "scores": receipt.file_digest(scores_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp, usage.Scope() as scope:
        out = Path(tmp)
        report = stage(args.data, args.roster, out) | {"usage": scope.report()}
        receipt.write(out / "manifest.json", report)
        out.rename(args.out)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
