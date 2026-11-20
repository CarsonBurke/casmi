"""Prepare the prospective archive for a blinded local W1-compatible read."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.data.library import panel_withheld
from casmi.data.test_set import convert
from casmi.exclusions import SCHEMA
from casmi.spectra import SpectrumStore


def wire(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Give every molecule and scan a synthetic ID, keeping answers in a separate table."""
    identifiers = (
        rows.group_by("qid").agg(pl.col("accession").min())
        .sort("accession").with_row_index("ordinal")
        .select("qid", molecule_id=pl.lit("m_") + pl.col("ordinal").cast(pl.String).str.pad_start(6, "0"))
    )
    ordered = rows.join(identifiers, on="qid", validate="m:1").sort("molecule_id", "accession").with_row_index("scan")
    intensity = pl.col("base_peak_intensity") if "base_peak_intensity" in rows.columns else pl.lit(None, pl.Float64)
    blind = ordered.select(
        "molecule_id", spectrum_id=pl.lit("s_") + pl.col("scan").cast(pl.String).str.pad_start(6, "0"),
        ms2_mzs="raw_mz", ms2_normalized_intensities="raw_intensity", base_peak_intensity=intensity,
        adduct="adduct", ionization_mode="mode", instrument_type="instrument", precursor_mz="precursor_mz",
        collision_energy_orig=pl.col("ce").list.eval(pl.element().cast(pl.String)).list.join(","),
        collision_energy_orig_units="ce_units",
        collision_energy_ev=pl.when(pl.col("ce_units").str.to_lowercase() == "ev").then(pl.col("ce")),
    )
    answers = ordered.select("molecule_id", "qid", "key", "formula", "panel").unique().sort("molecule_id")
    if len(answers) != len(identifiers):
        raise ValueError("a prospective bag points to multiple truth identities")
    return blind, answers


def prepare(panel: Path, out: Path, data: Path, refs: Path) -> dict:
    panel, out, data, refs = (p.resolve() for p in (panel, out, data, refs))
    out.parent.mkdir(parents=True, exist_ok=True)
    source = receipt.file_digest(panel)
    parent = json.loads((panel.parent / "manifest.json").read_text())
    if parent["config"]["outputs"][panel.stem]["file"] != source:
        raise ValueError("the prospective panel changed after freezing")
    request = {"panel": source, "refs": str(refs), "data": str(data)}
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            saved = json.loads((out / "binding.json").read_text())
            if saved["request"] != request:
                raise ValueError("different inputs own this calibration directory")
            return saved
        tmp = out.with_name(f".{out.name}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            with usage.Scope(whole=True) as scope:
                rows = pl.read_parquet(panel)
                blind, answers = wire(rows)
                blind.write_parquet(tmp / "blind.parquet")
                answers.write_parquet(tmp / "answers.parquet")
                convert(tmp / "blind.parquet", tmp / "input", data / "corpus")
                scans = SpectrumStore(tmp / "input" / "spectra_store")
                mols, spectra = panel_withheld(rows.select("key", "accession"), scans, root=refs)
                n = len(answers)
                guard = pl.DataFrame({
                    "molecule_id": answers["molecule_id"], "withheld_spectra": [spectra] * n,
                    "withheld_mols": [mols] * n, "absent": [[]] * n, "fold": [None] * n,
                }, schema=SCHEMA)
                guard.write_parquet(tmp / "exclusions.parquet")
                built = pl.read_parquet(tmp / "input/queries.parquet")
                result = {
                    "request": request,
                    "source": receipt.source_digests(),
                    "inputs": {
                        "refs": {p.name: receipt.file_digest(p) for p in (
                            refs / "structures.parquet", refs / "spectra_store/meta.parquet",
                            refs / "spectra_store/mz.npy", refs / "spectra_store/intensity.npy",
                            refs / "spectra_store/peak_off.npy",
                        )},
                    },
                    "queries": len(answers),
                    "queries_with_readable_scans": len(built),
                    "scans": len(blind),
                    "withheld_reference_molecules": len(mols),
                    "withheld_reference_scans": len(spectra),
                    "outputs": {str(p.relative_to(tmp)): receipt.file_digest(p) for p in tmp.rglob("*") if p.is_file()},
                    "usage": scope.report(),
                    "process": usage.process(),
                }
                receipt.write(tmp / "binding.json", result)
                tmp.rename(out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.panel, args.out, args.data, args.refs), indent=2))
