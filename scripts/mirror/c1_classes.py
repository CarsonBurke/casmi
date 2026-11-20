"""Each C1 query's same-mol library rows as copy, processed copy or independent acquisition; the C1 queries left with
no independent reference; and the test-instrument incidence of high truth-reference similarity.

    PYTHONPATH=src python scripts/mirror/c1_classes.py OUT_DIR

Reads OUT_DIR/c1_same_mol.parquet (`eval_copies.py`). A processed copy of an own spectrum: every peak of the smaller
spectrum within 1 mDa of a peak of the larger, the matched intensities at cosine >= .99, and the smaller with at least
PROCESSED_MIN peaks. Below 8 peaks the subset test is not specific: one dominant peak makes the cosine automatic, and
np queries (whose spectra have no copy in any library) pass it against public references at 4-7 peaks.
Writes:
  c1_rows.parquet   per (C1 qid, same-mol same-mode row outside the own list): kind (copy, processed, independent,
                    over all own spectra in that order), removed (by the split's or eval's mirror rule), kept (by the
                    served library mask), the pair statistics of its closest own spectrum
  c1_indep.parquet  per C1 qid: any same-mol row outside the query library (any mode, adduct, resolution: what the
                    split's `libs >= 2` counts), indep (one that is not a copy or processed copy of an own record),
                    indep_hr (and high resolution)
  classes.json      counts, and np-examples molecules against public references (same mol and mode, test adducts, every spectrum):
                    per-molecule max entropy similarity
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import TEST_ADDUCTS
from casmi.data.library import reference_store
from casmi.data.mirrors import Mirrors
from casmi.eval.library import _pair_sims
from casmi.queries import read_queries

sys.path.insert(0, str(Path(__file__).parent))
from eval_copies import SPLITS, full_lists  # noqa: E402

PROCESSED_MIN = 8


def main() -> None:
    out = Path(sys.argv[1])
    with usage.Scope() as scope:
        store = reference_store()
        meta = store.meta
        group = Mirrors.open().group
        q = read_queries(SPLITS / "queries.parquet")
        c1 = q.filter(pl.col("cls") == "C1")

        pairs = pl.read_parquet(out / "c1_same_mol.parquet").with_columns(
            processed=(pl.col("share1e3") == 1) & (pl.col("mcos1e3") >= 0.99)
            & (pl.min_horizontal("n_own", "n_row") >= PROCESSED_MIN))
        rows = (pairs.sort("ent", descending=True).group_by("qid", "row", maintain_order=True).agg(
            pl.col("pool", "lib", "removed_split", "removed_eval", "kept", "ent", "share1e3", "mcos1e3", "n_own",
                   "n_row").first(),
            any_copy=pl.col("copy").any(), any_processed=pl.col("processed").any())
            .with_columns(kind=pl.when("any_copy").then(pl.lit("copy")).when("any_processed").then(pl.lit("processed"))
                          .otherwise(pl.lit("independent")),
                          removed=pl.col("removed_split") | pl.col("removed_eval"))
            .drop("any_copy", "any_processed").sort("qid", "row"))
        rows.write_parquet(out / "c1_rows.parquet")

        full = full_lists(q, meta).join(c1.select("qid"), on="qid")
        own_grp = full.with_columns(grp=pl.Series(group[full["spectrum"].to_numpy()])).group_by("qid").agg("grp")
        processed = rows.filter(pl.col("kind") == "processed")["row"].implode()
        qlib = full.join(meta.with_row_index("spectrum").select("spectrum", "lib"), on="spectrum").group_by("qid").agg(
            qlib=pl.col("lib").first())
        m = meta.with_row_index("row").select("row", "mol_id", "lib", "high_res")
        other = (c1.select("qid", "pool", "mol_id").join(qlib, on="qid").join(m, on="mol_id")
                 .filter(pl.col("lib") != pl.col("qlib")))
        other = (other.with_columns(grp=pl.Series(group[other["row"].to_numpy()])).join(own_grp, on="qid", suffix="_own")
                 .with_columns(indep=~pl.col("grp").is_in(pl.col("grp_own")) & ~pl.col("row").is_in(processed)))
        indep = c1.select("qid", "pool").join(other.group_by("qid").agg(
            any=pl.len() > 0, indep=pl.col("indep").any(), indep_hr=(pl.col("indep") & pl.col("high_res")).any()),
            on="qid", how="left").fill_null(False)
        indep.write_parquet(out / "c1_indep.parquet")

        t = meta.with_row_index("row").filter(pl.col("adduct").is_in(TEST_ADDUCTS)).select("row", "mol_id", "mode", "lib")
        p = (t.filter(pl.col("lib") == "enveda-np-examples")
             .join(t.filter(~pl.col("lib").str.starts_with("enveda")), on=["mol_id", "mode"], suffix="_ref"))
        ent, _ = _pair_sims(p["row"].to_numpy().astype(np.int64), p["row_ref"].to_numpy().astype(np.int64), store.mz,
                            store.intensity, store.peak_off, store.precursor_mz, store.mz, store.intensity,
                            store.peak_off, store.precursor_mz)
        mx = p.with_columns(ent=pl.Series(ent)).group_by("mol_id").agg(pl.col("ent").max())["ent"]
        n_np = t.filter(pl.col("lib") == "enveda-np-examples")["mol_id"].n_unique()
        e180 = set(t.filter(pl.col("lib") == "enveda-180")["mol_id"].to_list())
        report = {
            "processed_min": PROCESSED_MIN,
            "kinds": rows.group_by("pool", "kind", "kept").agg(pl.len(), pl.col("qid").n_unique()).sort(
                "pool", "kind", "kept").to_dicts(),
            "indep": indep.group_by("pool").agg(pl.len(), pl.col("any", "indep", "indep_hr").sum()).sort("pool").to_dicts(),
            "incidence": {"np_mols": n_np, "with_public_ref": mx.len(), "median": float(mx.median()),
                          "ge_93": int((mx >= 0.93).sum()), "ge_95": int((mx >= 0.95).sum()), "max": float(mx.max()),
                          "np_mols_with_e180": len(e180 & set(t.filter(pl.col("lib") == "enveda-np-examples")["mol_id"].to_list()))},
        }
    report["usage"] = scope.report()
    (out / "classes.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
