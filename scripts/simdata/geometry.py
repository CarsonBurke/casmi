"""Stage query-independent palette support for a compact guarded forward fit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.forward.rearrangement import Palette, support
from casmi.forward.refit import PreparedFit, signed
from casmi.forward.resident_data import ResidentInputs


def build_support(store, palette: Palette, counts: np.ndarray, views: np.ndarray, names: list[str], workers: int):
    def expand(chunk):
        result = []
        for mol, adduct in chunk:
            lo, hi = store.formula_off[mol:mol + 2]
            result.append(support(palette, counts[mol], store.formulas[lo:hi], store.formula_mass[lo:hi], names[adduct]))
        return result

    if not len(views):
        raise ValueError("no acquisition in the admitted geometry population")
    first = expand(views[:1])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = (views[lo:lo + 128] for lo in range(1, len(views), 128))
        terms = first + list(chain.from_iterable(pool.map(expand, chunks)))
    off = np.r_[0, np.cumsum([len(term_id) for term_id, _ in terms])]
    ids, mass = (np.concatenate(column) for column in zip(*terms, strict=True))
    return off, ids, mass


def build(fit_path: Path, resident_path: Path, palette_path: Path, out: Path, workers: int) -> dict:
    fit = PreparedFit.open(fit_path)
    fit.require_whole_source()
    inputs = ResidentInputs.open(resident_path, fit_path)
    fit_id = receipt.file_digest(fit_path / "manifest.json")
    resident_id = receipt.file_digest(resident_path / "manifest.json")
    palette_meta = json.loads((palette_path / "manifest.json").read_text())
    if palette_meta["fit"] != fit_id or palette_meta["resident"] != resident_id:
        raise ValueError("palette and geometry must use the same guarded fit and resident layout")
    palette = Palette.load(signed(palette_path / "palette.npz", palette_meta["output"]))
    corpus = fit.data / "corpus"
    meta = pl.read_parquet(corpus / "spectra_store/meta.parquet", columns=["mol_id"])
    owner = np.searchsorted(inputs.owners, meta["mol_id"][inputs.scans].to_numpy())
    names = (corpus / "spectra_store/adducts.txt").read_text().splitlines()
    acq = inputs.spectra.adduct_id
    if (acq < 0).any() or (acq >= len(names)).any():
        raise ValueError("an admitted compact scan lacks its recorded adduct")
    views, inverse = np.unique(np.stack((owner, acq), axis=-1), axis=0, return_inverse=True)
    formulae = pl.read_parquet(corpus / "structures.parquet", columns=["formula"])["formula"][inputs.owners]
    distinct, fi = np.unique(formulae, return_inverse=True)
    counts = np.stack([formula_vector(parse_formula(f)) for f in distinct]).astype(np.int16)[fi]
    offsets, ids, mass = build_support(inputs.store, palette, counts, views, names, workers)
    np.savez(out / "geometry.npz", view=views.astype(np.int32), scan_view=inverse.astype(np.int32),
             off=offsets, term=ids, mz=mass)
    lengths = np.diff(offsets)
    return {"fit": fit_id, "resident": resident_id, "palette": receipt.file_digest(palette_path / "manifest.json"),
            "terms": palette.terms, "instances": len(views), "scans": len(inverse),
            "total_ions": len(ids), "empty": int((lengths == 0).sum()),
            "counts": np.quantile(lengths, [0, .5, .9, .99, 1]).tolist(),
            "geometry": receipt.file_digest(out / "geometry.npz")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "resident", "palette", "out"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        result = build(args.fit, args.resident, args.palette, staged, grant())
        result.update(scope=scope.report(), source=receipt.source_digests())
        receipt.write(staged / "manifest.json", result)
        staged.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "source"}, indent=2))


if __name__ == "__main__":
    main()
