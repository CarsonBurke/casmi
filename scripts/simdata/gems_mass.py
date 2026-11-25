"""Index the local unlabelled GeMS shard by its original precursor values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from casmi import receipt, usage
from casmi.forward.resident_data import sealed_stamp


def extract(path: Path, scratch: Path, name: str, dtype: str) -> np.ndarray:
    target = scratch / f"{name}.bin"
    subprocess.run(["h5dump", "-d", f"/{name}", "-b", "LE", "-o", str(target), str(path)],
                   stdout=subprocess.DEVNULL, check=True)
    if target.stat().st_size % np.dtype(dtype).itemsize:
        raise ValueError(f"the raw {name} projection has a partial entry")
    return np.memmap(target, mode="r", dtype=dtype)


def build(source: Path, out: Path) -> dict:
    original = sealed_stamp(source)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".gems-columns-") as tmp:
        scratch = Path(tmp)
        mz = extract(source, scratch, "precursor_mz", "<f4")
        charges = extract(source, scratch, "charge", "i1")
        if (len(mz) != len(charges) or not len(mz) or len(mz) > np.iinfo(np.uint32).max or
                original != sealed_stamp(source)):
            raise ValueError("GeMS mass and charge projections do not address the same frozen scan rows")
        kept = np.flatnonzero(np.isfinite(mz) & (mz > 0)).astype(np.uint32)
        if not len(kept):
            raise ValueError("the GeMS shard has no usable precursor measurements")
        rows = kept[np.argsort(mz[kept], kind="stable")]
        np.save(out / "precursor-mz.npy", mz[rows], allow_pickle=False)
        np.save(out / "scan-row.npy", rows, allow_pickle=False)
        charge = charges[rows]
        np.save(out / "charge.npy", charge, allow_pickle=False)
        codes, counts = np.unique(charge, return_counts=True)
        return {"source": str(source.resolve()), "source_stamp": original, "original_rows": len(mz),
                "indexed_rows": len(rows), "charge_values": dict(zip(codes.astype(str), counts.tolist(), strict=True)),
                "minimum_precursor": float(mz[rows[0]]), "maximum_precursor": float(mz[rows[-1]]),
                "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.npy"))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        result = build(args.source, staged)
        result.update(format=1, scope=scope.report(), code=receipt.source_digests())
        receipt.write(staged / "manifest.json", result)
        staged.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in {"code", "outputs"}}, indent=2))


if __name__ == "__main__":
    main()
