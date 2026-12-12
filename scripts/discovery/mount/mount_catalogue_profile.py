"""Measure the real portable encoder and authenticate its largest signed ranges."""

from pathlib import Path
from time import perf_counter

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import mount_catalogue_io as io
from scripts.discovery import mount_catalogue_presence as presence

ROOT = Path("data/tmp/discovery_observed_physical_20261212/environment/bundle")
FP = Path("data/kaggle/casmi-isomers-morgan2")
IDX = Path("data/e2s/isomers")


def profile():
    start = perf_counter()
    shards, proof = io.shards(Path("data/kaggle/casmi-inverse-catalogue-v1"))
    # Twelve full consecutive mass windows per region plus the final
    # short tile. Every returned wire payload must have its original SHA.
    intervals = (0, io.COMPACT // 2 // presence.WINDOW, io.COMPACT // presence.WINDOW - 12)
    sample = [(i + j) * presence.WINDOW for i in intervals for j in range(12)]
    sample.append(io.COMPACT // presence.WINDOW * presence.WINDOW)
    counts = size = 0
    for payload in presence.frames(ROOT / "presence", IDX, FP, shards, proof, grant() - 1, sample=sample):
        counts += 1
        size += len(payload)
        if counts % 96 == 0:
            print("Sealed", counts, size, perf_counter() - start, flush=True)
    print("Verified", counts, size, perf_counter() - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
