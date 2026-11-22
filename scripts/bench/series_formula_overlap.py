"""Measure formula overlap against the writer fit rows retained by the signed series guard."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.catalogue import signed
from casmi.data import held_panels
from scripts.bench.series import c2_fit_rows

ARMS = ("enveda-series", "np-series")


def build(data: Path, out: Path) -> dict:
    bench, corpus = data / "bench", data / "corpus"
    structures_path = corpus / "structures.parquet"
    spectra_path = corpus / "spectra_store/meta.parquet"
    writer_path = data / "aligned/wpack2/spectra.parquet"
    audit_path = bench / "series-guard/weights-v3/report.json"
    guard_path = bench / "series-guard/v2/manifest.json"
    audited = json.loads(audit_path.read_text())
    base = json.loads(guard_path.read_text())
    signed(writer_path, base["fit"])
    signed(structures_path, base["corpus"])
    signed(spectra_path, audited["inputs"]["role1_mapping"]["corpus_spectrum_meta"])
    audit = audited["role1_collateral"]
    guard = held_panels.exclusion(corpus=corpus, bench=bench)
    owners = pl.read_parquet(spectra_path, columns=["mol_id"])["mol_id"].to_numpy()
    structures = pl.read_parquet(structures_path, columns=["mol_id", "formula"])
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(structures))):
        raise ValueError("the corpus does not use dense physical owner IDs")
    fit = c2_fit_rows(data)["spectrum_row"].to_numpy()
    retained = fit[~guard.spectra[fit]]
    if (len(fit), len(fit) - len(retained)) != (audit["original_role1_scans"], audit["combined_role1_veto"]):
        raise ValueError("the active fit mask disagrees with the prior scan audit")
    count = np.bincount(owners[retained], minlength=len(structures))
    formulas = (structures.with_columns(fit_scans=pl.Series(count)).filter(pl.col("fit_scans") > 0)
                .group_by("formula").agg(pl.col("fit_scans").sum(),
                                        pl.len().alias("fit_owners")))

    reserved = bench / "series-guard/confirmation-v1"
    reservation = json.loads((reserved / "manifest.json").read_text())
    members = pl.read_parquet(signed(reserved / "members.parquet", reservation["outputs"]["members.parquet"]),
                              columns=["arm", "panel_qid", "role"])
    sources = {str(path.relative_to(data)): receipt.file_digest(path) for path in
               (structures_path, spectra_path, writer_path, audit_path, guard_path, reserved / "manifest.json")}
    definition = held_panels.PANELS[held_panels.SERIES]
    guard_tables = {str(path.relative_to(held_panels.ROOT / "data")): sha
                    for path, sha in (*definition.corpus, *definition.scaffolds, *definition.scans)}
    guard_tables[str(held_panels.SCAFFOLDS[0].relative_to(held_panels.ROOT / "data"))] = held_panels.SCAFFOLDS[1]
    tables = []
    for arm in ARMS:
        manifest = bench / arm / "v1/manifest.json"
        expected = json.loads(manifest.read_text())["outputs"]["queries.parquet"]
        queries = pl.read_parquet(signed(manifest.with_name("queries.parquet"), expected), columns=["qid", "formula"])
        roles = members.filter(pl.col("arm") == arm).rename({"panel_qid": "qid"})
        queries = (queries.join(roles, on="qid", how="left", validate="1:1")
                   .join(formulas, on="formula", how="left", validate="m:1")
                   .with_columns(pl.col("fit_scans", "fit_owners").fill_null(0))
                   .with_columns(formula_shared=pl.col("fit_scans") > 0))
        if queries["role"].null_count() or len(roles) != len(queries):
            raise ValueError("the role ledger and formula panel differ")
        sources[str(manifest.relative_to(data))] = receipt.file_digest(manifest)
        tables.append(queries)
    rows = pl.concat(tables)
    cells = (rows.group_by("arm", "role", "formula_shared").agg(pl.len().alias("queries"))
             .sort("arm", "role", "formula_shared").to_dicts())
    incremental = (formulas.join(rows.select("formula").unique(), on="formula", how="semi")["fit_scans"].sum())
    rows.select("arm", "qid", "fit_scans", "fit_owners", "formula_shared").sort("arm", "qid").write_parquet(
        out / "per-query.parquet")
    return {"reference_population": "wpack2 ROLE_TRAIN after joint SERIES guard",
            "fit_scans": len(fit), "vetoed_fit_scans": len(fit) - len(retained), "retained_fit_scans": len(retained),
            "additional_scans_under_formula_veto": incremental, "cells": cells, "inputs": sources,
            "guard_tables": guard_tables, "outputs": {"per-query.parquet": receipt.file_digest(out / "per-query.parquet")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=f".{a.out.name}-") as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True) as scope:
            result = build(a.data.resolve(), stage)
        receipt.write(stage / "manifest.json", result | {"scope": scope.report(),
                      "builder": receipt.file_digest(Path(__file__))})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
