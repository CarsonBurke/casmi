"""Offline check that monotone source reads can reconstruct every compact row."""

from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import mount_catalogue_io as io


def geometry():
    cat = Path("data/kaggle/casmi-inverse-catalogue-v1")
    src = Path("data/kaggle/casmi-isomers-morgan2")
    idx = Path("data/e2s/isomers")
    shards, manifest = io.shards(cat)
    sizes = [manifest[p.name + "/fp_idx.npy"]["bytes"] for p in shards]
    inverse = io.invert(io.inverse(src), io.PHYSICAL)
    logical = io.compact(idx)
    for batch in (8192, 65536, 262144):
        limits = []
        for i in range(0, len(logical), batch):
            rows = inverse[logical[i : i + batch]]
            limits.append((int(rows.min()) // io.SHARD, int(rows.max()) // io.SHARD))
        lower, upper = np.asarray(limits).T
        print(
            dict(
                batch=batch,
                first=int(lower.min()),
                last=int(upper.max()),
                across=int((lower != upper).sum()),
                width=int((upper - lower).max()),
                rollbacks=int((np.diff(lower) < 0).sum()),
                max_idx=max(sizes),
                max_pair=int(np.convolve(sizes, [1, 1], mode="valid").max()),
            ),
            flush=True,
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        geometry()
    print(usage.process(), scope.report())
