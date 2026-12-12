"""Exercise the authenticated menu receiver's exact physical gather on bounded intervals."""

from __future__ import annotations

import numpy as np

from casmi import usage
from scripts.discovery import rel_bank as bank
from scripts.discovery.refit_catalogue import _check as require


def main():
    b, layout = bank.open_bank()
    print("bank", b.sha256, b.bits.shape, layout.scores[-1], usage.process(), flush=True)
    sample = (0, len(b.bits) // 2, len(b.bits) - 8 * bank.stream.TILE)
    dest = np.empty((bank.stream.TILE, bank.WIDTH), np.uint8)
    fp = np.load("data/e2s/isomers/fp.npy", mmap_mode="r", allow_pickle=False)
    with bank.stream.PackedReader(b.bits) as reader:
        for start in sample:
            for a, z, span in layout.tiles(start, start + 8 * bank.stream.TILE):
                row = dest[: z - a]
                reader.read(a, row)
                slots = np.arange(a, z)
                physical = bank.sids(b, slots)
                require(np.array_equal(row[:, :256], fp[physical].view(np.uint8)), "wrong physical rows")
                require(np.array_equal(row[::-1], b.bits[slots[::-1]]), "inconsistent strided gather")
                require(len(layout.order[span]) > 0, "empty owner range")
    ids = bank.answers(b)
    require(np.array_equal(ids < 0, bank.sids(b, ids) == -1), "missing target translation")
    print("witness", bank.ANSWER_SHA, int((ids >= 0).sum()))


if __name__ == "__main__":
    with usage.Scope() as scope:
        main()
    print(usage.process(), scope.report())
