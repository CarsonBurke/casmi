"""Prepare the immutable compact inputs used by the guarded forward fit."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np

from casmi import receipt, usage
from casmi.e2s.kpack import CODE_GROUP, PackedSpectra, PackedStore, pack_store
from casmi.forward.refit import PreparedFit
from casmi.molstore import COLUMNS, GROUPS, MolStore
from casmi.spectra import SpectrumStore


class SpectrumRows:
    """One compact chunk, retaining the original spectrum and condition values."""

    def __init__(self, spectra: SpectrumStore, ids: np.ndarray):
        self.spectra, self.ids, self.adducts = spectra, ids, spectra.adducts
        for label in ("adduct_id", "lib_id", "domain_id", "ce", "precursor_mz"):
            setattr(self, label, getattr(spectra, label)[ids])

    def peaks(self, row: int):
        return self.spectra.peaks(int(self.ids[row]))


def pack_spectra(spectra: SpectrumStore, ids: np.ndarray, out: Path, max_peaks: int, power: float) -> None:
    out.mkdir()
    lengths = np.minimum(spectra.peak_off[ids + 1] - spectra.peak_off[ids], max_peaks)
    offsets = np.r_[0, np.cumsum(lengths)]
    np.save(out / "off.npy", offsets, allow_pickle=False)
    fields = {}
    for start in range(0, len(ids), 32768):
        stop = min(start + 32768, len(ids))
        chunk = PackedSpectra.build(SpectrumRows(spectra, ids[start:stop]), max_peaks=max_peaks, power=power)
        if not np.array_equal(np.diff(chunk.off), lengths[start:stop]):
            raise ValueError("packed spectra changed selected peak counts")
        for key, column in vars(chunk).items():
            if key == "off" or column is None:
                continue
            peak_axis = key in {"mz", "w", "feat"}
            count = int(offsets[-1]) if peak_axis else len(ids)
            if key not in fields:
                fields[key] = np.lib.format.open_memmap(out / f"{key}.npy", "w+", dtype=column.dtype,
                                                       shape=(count, *column.shape[1:]))
            lo, hi = (offsets[start], offsets[stop]) if peak_axis else (start, stop)
            fields[key][lo:hi] = column
    for column in fields.values():
        column.flush()


def file_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def sealed_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def expected_files() -> set[str]:
    molecules = {*COLUMNS, *(name for name in GROUPS if name is not None), "code", CODE_GROUP}
    spectra = set(PackedSpectra.__dataclass_fields__) - {"feat"}
    return {"owner_rows.npy", "scan_rows.npy", "molecules/packed.json"} | (
        {f"molecules/{name}.npy" for name in molecules} | {f"spectra/{name}.npy" for name in spectra})


def seal(directory: Path, manifest: dict) -> dict:
    if set(manifest["files"]) != expected_files():
        raise ValueError("resident inputs do not provide the complete native record layout")
    stamps = {}
    for name, entry in manifest["files"].items():
        path = directory / name
        before = sealed_stamp(path)
        digest = {k: entry[k] for k in ("bytes", "sha256")}
        if receipt.file_digest(path) != digest or before != sealed_stamp(path):
            raise ValueError(f"resident compact content changed during preparation: {name}")
        stamps[name] = before
    return {"manifest": receipt.file_digest(directory / "manifest.json"), "stamps": stamps}


def prepare(fit_dir: Path, out: Path) -> dict:
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    spectra = SpectrumStore(fit.data / "corpus/spectra_store")
    store = MolStore(fit.data / "molstore/corpus")
    train, validation = fit.rows(spectra)
    scans = np.union1d(train, validation)
    owners = np.unique(spectra.mol_id[scans])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        staged = Path(tmp)
        np.save(staged / "scan_rows.npy", scans, allow_pickle=False)
        np.save(staged / "owner_rows.npy", owners, allow_pickle=False)
        pack_store([(store, int(row)) for row in owners], staged / "molecules", chunk=2048, sort_formulas=False)
        pack_spectra(spectra, scans, staged / "spectra", fit.manifest["recipe"]["max_peaks"],
                     fit.manifest["recipe"]["intensity_power"])
        files = sorted(p for p in staged.rglob("*") if p.is_file())
        return_result = {"format": 1, "fit": receipt.file_digest(fit_dir / "manifest.json"),
                         "scans": len(scans), "owners": len(owners),
                         "files": {str(p.relative_to(staged)): {"stamp": file_stamp(p), **receipt.file_digest(p)}
                                   for p in files}}
        receipt.write(staged / "manifest.json", return_result)
        staged.rename(out)
        return return_result


@dataclass
class ResidentInputs:
    owners: np.ndarray
    scans: np.ndarray
    store: PackedStore
    spectra: PackedSpectra

    @classmethod
    def open(cls, directory: Path, fit_dir: Path) -> ResidentInputs:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["format"] != 1 or manifest["fit"] != receipt.file_digest(fit_dir / "manifest.json"):
            raise ValueError("resident inputs were prepared for a different guarded fit")
        verified = json.loads((directory / "content-seal.json").read_text())
        if (verified["manifest"] != receipt.file_digest(directory / "manifest.json") or
                set(manifest["files"]) != expected_files() or set(verified["stamps"]) != expected_files()):
            raise ValueError("the resident record layout lacks a matching content verification")
        for name, allowed in verified["stamps"].items():
            if sealed_stamp(directory / name) != allowed:
                raise ValueError(f"resident input changed after preparation: {name}")
        owners, scans = (np.load(directory / f"{name}_rows.npy", mmap_mode="r") for name in ("owner", "scan"))
        return cls(owners, scans, PackedStore(directory / "molecules", sort_formulas=False),
                   PackedSpectra.load(directory / "spectra"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seal-only", action="store_true")
    args = parser.parse_args()
    with usage.Scope(whole=True) as scope:
        result = (json.loads((args.out / "manifest.json").read_text()) if args.seal_only
                  else prepare(args.fit.resolve(), args.out.resolve()))
        if result["fit"] != receipt.file_digest(args.fit / "manifest.json"):
            raise ValueError("resident content belongs to a different fit")
        verified = seal(args.out, result)
    receipt.write(args.out / "content-seal.json", verified | {"scope": scope.report()})
    if not args.seal_only:
        receipt.write(args.out / "usage.json", {"scope": scope.report(), "bytes": sum(v["bytes"] for v in result["files"].values())})


if __name__ == "__main__":
    main()
