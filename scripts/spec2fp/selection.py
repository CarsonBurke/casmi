"""Annotate only the signed internal selection scans absent from the shared archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.annotate import ALTS, annotate_spectra_iso
from casmi.aligned.pack import (
    PEAKS_LOSSLESS,
    acquisitions,
    adduct_deltas,
    formula_counts,
    kept_peaks,
    peak_offsets,
)
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import PANELS_INPUT, checked, panel_inputs, reference_guard
from scripts.spec2fp.population import GUARD, KEY_ARCHIVE


def build(data: Path, population: Path, out: Path, workers: int) -> dict:
    population_path = population / "population.json"
    source = json.loads(population_path.read_text())
    guard_path = checked(data / GUARD / "manifest.json", source["guard"])
    guard = json.loads(guard_path.read_text())
    selection_path = checked(data / GUARD / "selection-scans.npy", guard["outputs"]["selection-scans.npy"])
    selection = np.load(selection_path, allow_pickle=False)
    known = pl.read_parquet(checked(population / "selection.parquet", source["outputs"]["selection.parquet"]),
                            columns=["spec_row"])["spec_row"].to_numpy()
    corpus = SpectrumStore(data / "corpus/spectra_store")
    checked(corpus.path / "meta.parquet", guard["inputs"]["corpus/spectra_store/meta.parquet"])
    inputs = {}
    panels = {name: panel_inputs(data, name, inputs) for name in PANELS_INPUT}
    _, blocked, embargo = reference_guard(data, SpectrumStore(data / "library/spectra_store"), panels, workers)
    if embargo != source["extra_embargo"]:
        raise ValueError("the selection supplement saw a different physical holdout")
    missing = np.setdiff1d(selection[~blocked[selection]], known)
    owners = corpus.mol_id[missing]
    archive = checked(data / KEY_ARCHIVE, guard["inputs"][KEY_ARCHIVE])
    identity = pl.read_parquet(archive, columns=["mol_id", "formula", "metric_key"])
    if not np.array_equal(identity["mol_id"], np.arange(len(identity))):
        raise ValueError("physical corpus identities have changed")
    protected = pl.read_parquet(checked(data / GUARD / "outer-keys.parquet",
                                         guard["outputs"]["outer-keys.parquet"]))["metric_key"]
    internal_keys = identity["metric_key"].gather(owners)
    if internal_keys.is_in(protected.implode()).any():
        raise ValueError("an outer key appears in the internal selection rows")
    fit_path = checked(population / "fit.parquet", source["outputs"]["fit.parquet"])
    fit_owners = pl.read_parquet(fit_path, columns=["mol_id"])["mol_id"].unique()
    fit_keys = identity["metric_key"].gather(fit_owners)
    if internal_keys.is_in(fit_keys.implode()).any():
        raise ValueError("the supplementary selection acquisitions share a fit metric key")
    formulas = formula_counts(identity["formula"].gather(owners).to_list())
    adducts = corpus.adduct_id[missing]
    supported = (formulas.sum(-1) > 0) & (formulas.max(-1) <= 255) & (adducts >= 0)
    supported &= np.abs(corpus.adducts.charge[np.maximum(adducts, 0)]) == 1
    rows = missing[supported]
    formulas = formulas[supported]
    offsets = peak_offsets(corpus, rows, PEAKS_LOSSLESS)
    mz, weight = kept_peaks(corpus, rows, offsets, PEAKS_LOSSLESS)
    n = len(mz)
    alt = np.zeros((n, ALTS, len(ELEMENTS)), dtype=np.uint8)
    fit = np.zeros(n, dtype=np.uint8)
    kind = np.zeros((n, ALTS), dtype=np.uint8)
    err = np.zeros((n, ALTS), dtype=np.int16)
    numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    deltas = adduct_deltas(corpus.adducts)[corpus.adduct_id[rows]]
    annotate_spectra_iso(formulas, deltas, mz, offsets, alt, err, kind, fit)
    arrays = {"spec_row": rows, "mol_id": corpus.mol_id[rows], "formula": formulas, "peak_off": offsets,
              "p_mz": mz.astype(np.float32), "p_w": weight, "p_alt": alt, "p_kind": kind, "p_n": fit,
              "p_err": err, **acquisitions(corpus, rows)}
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    return {"population": receipt.file_digest(population_path), "guard": source["guard"], "archive_scans": len(known),
            "scans": len(rows), "owners": int(np.unique(corpus.mol_id[rows]).size), "peaks": n,
            "blocked_scans": int(blocked[selection].sum()), "unsupported_scans": int((~supported).sum()),
            "annotated_weight_share": float(weight[fit > 0].sum() / max(weight.sum(), 1e-12)),
            "outputs": {p.name: receipt.file_digest(p) for p in out.glob("*.npy")},
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--population", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".selection-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), args.population, stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "selection.json", result)
        stage.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("outputs", "sources")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
