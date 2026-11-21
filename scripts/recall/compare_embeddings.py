"""Row-by-row equality of two `casmi.inverse.embed` outputs of the same prepared inputs and checkpoint (CPU): the
before/after check of an embedder change that should not change a number (the device-built pair codes).

Per output file (catalogue, other, spectra): rows bitwise equal, rows differing, the largest absolute difference and
the largest in units of the fp16 spacing at the value, and the smallest cosine between paired rows. Reads in blocks,
so memory is two blocks whatever the file size.

    compare_embeddings.py BEFORE_DIR AFTER_DIR OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BLOCK = 1 << 18  # rows per read: 256 MB a side at d = 512, fp16


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"shapes differ: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    out = {"rows": len(a), "rows_equal": 0, "max_abs": 0.0, "max_ulps": 0.0, "min_cosine": 1.0}
    for s in range(0, len(a), BLOCK):
        x, y = np.asarray(a[s : s + BLOCK]), np.asarray(b[s : s + BLOCK])
        out["rows_equal"] += int((x == y).all(1).sum())
        xf, yf = x.astype(np.float32), y.astype(np.float32)
        diff = np.abs(xf - yf)
        out["max_abs"] = max(out["max_abs"], float(diff.max(initial=0)))
        spacing = np.spacing(np.maximum(np.abs(x), np.abs(y))).astype(np.float32)
        out["max_ulps"] = max(out["max_ulps"], float((diff / spacing).max(initial=0)))
        cos = (xf * yf).sum(1) / (np.linalg.norm(xf, axis=1) * np.linalg.norm(yf, axis=1)).clip(1e-12)
        out["min_cosine"] = min(out["min_cosine"], float(cos.min(initial=1)))
    out["rows_differing"] = out["rows"] - out["rows_equal"]
    return out


def main(before: Path, after: Path, out: Path) -> None:
    res = {"before": str(before), "after": str(after)}
    for name in ("catalogue", "other", "spectra"):
        res[name] = compare(np.load(before / f"{name}.npy", mmap_mode="r"), np.load(after / f"{name}.npy", mmap_mode="r"))
        print(name, res[name], flush=True)
    for d in (before, after):
        res[f"timings_{d.name}"] = json.loads((d / "manifest.json").read_text())["timings"]
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
