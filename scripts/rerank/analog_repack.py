"""Vary peak caps while preserving the exact donor order and metadata."""

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.analog_evidence import PEAK_FIELDS, peak_evidence
from casmi.analogs import _clean, _published
from casmi.data.library import reference_store
from casmi.receipt import file_digest

ROOT = Path(__file__).resolve().parents[2] / "data"
CAPS = (64, 128)


def pack(source: Path, stage: Path) -> dict:
    donors = pl.read_parquet(source / "donors.parquet")
    base = json.loads((source / "build.json").read_text())
    index, _ = _published(ROOT / "eval/analog_index")
    lib = reference_store()
    if index["generation"] != base["index_generation"] or file_digest(lib.path / "meta.parquet") != index["definition"]["inputs"]["meta.parquet"]:
        raise ValueError("the donor rows and the physical store have different bindings")
    donor_input = file_digest(source / "donors.parquet")

    @cache
    def peaks(row: int) -> tuple[np.ndarray, ...]:
        full = _clean(*lib.peaks(row), float(lib.precursor_mz[row]))
        at = np.argsort(-full[:, 1], kind="stable")[:max(CAPS)]
        return tuple(full[np.sort(at[:cap])] for cap in CAPS)

    values = [np.empty((len(donors) * cap, len(PEAK_FIELDS)), np.float32) for cap in CAPS]
    offsets = np.zeros((len(CAPS), len(donors) + 1), dtype=np.int64)
    shifted_hits = [0] * len(CAPS)
    changed = 0
    for j, (qr, dr, shifted) in enumerate(donors.select("query_row", "lib_row", "shift_usable").iter_rows()):
        precursor = float(lib.precursor_mz[qr])
        delta = precursor - float(lib.precursor_mz[dr])
        evidence = []
        for k, (q, d, cap) in enumerate(zip(peaks(qr), peaks(dr), CAPS, strict=True)):
            e = peak_evidence(q, d, precursor, delta, shifted, cap)
            offsets[k, j + 1] = offsets[k, j] + len(e)
            values[k][offsets[k, j]:offsets[k, j + 1]] = e
            shifted_hits[k] += bool(np.any(e[:, 5]))
            evidence.append(e)
        changed += not np.array_equal(*evidence)

    for k, cap in enumerate(CAPS):
        out = stage / f"eval{cap}"
        out.mkdir()
        for name in ("donors.parquet", "conditions.npy", "conditions.json"):
            (out / name).symlink_to((source / name).resolve())
        np.save(out / "peaks.npy", values[k][:offsets[k, -1]])
        np.save(out / "peak_off.npy", offsets[k])
        (out / "build.json").write_text(json.dumps(base | {
            "peaks_per_donor": cap, "query_peak_cap": cap, "donor_peak_cap": cap,
            "peak_rows": int(offsets[k, -1]), "donors_with_shift_match": shifted_hits[k],
            "donor_input": donor_input,
            "base_build": file_digest(source / "build.json"),
        }, indent=2) + "\n")
    return dict(scans=peaks.cache_info().currsize, donor_pairs=len(donors), changed=changed,
                peak_rows=offsets[:, -1].tolist())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    parent = args.base.parent
    if any((parent / f"eval{cap}").exists() for cap in CAPS):
        p.error("a target cap bank already exists")
    with TemporaryDirectory(dir=parent, prefix=".peaks-") as tmp:
        with usage.Scope() as scope:
            result = pack(args.base, Path(tmp))
        receipt = result | {"scope": scope.report()}
        for cap in CAPS:
            (Path(tmp) / f"eval{cap}").rename(parent / f"eval{cap}")
        (parent / "peak_caps.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
