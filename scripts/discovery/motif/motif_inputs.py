"""Read the authenticated FIT distribution independently of answer and receiver access."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import fit_projection, motif_bank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "6a819f25880fee8b2c6322027cf252f79c6cd1eb66cb2eab91da7b5d867bc08a"


@dataclass(frozen=True)
class Inputs:
    counts: np.ndarray
    sizes: np.ndarray
    group: np.ndarray
    groups: str


def load(owners):
    root = motif_bank.BANK
    require(
        data.sha(owners) == fit_projection.OWNERS_SHA
        and not root.is_symlink()
        and root.resolve() == root.absolute(),
        "unknown FIT owner axis",
    )
    doc = json.loads(fit_projection._read(root / "receipt.json", PIN))
    require(
        doc["binding"] == motif_bank.binding()
        and doc["stats"]["rows"] == 31_835_794
        and doc["active"] == 127_895_432,
        "changed conditional prior",
    )

    def column(k, dtype, n):
        raw = fit_projection._read(root / k, doc["files"][k], np.dtype(dtype).itemsize * n)
        return np.frombuffer(raw, dtype)

    n, d = motif_bank.N, motif_bank.BITS
    counts = column("bits", "<u2", n * d).reshape(n, d)
    sizes = column("sizes", "<i8", n)
    group = column("group", "<i8", len(owners))
    require(np.array_equal(np.unique(group), np.arange(n)) and sizes.sum() == 31_835_792, "incomplete bank")
    return Inputs(counts, sizes, group, doc["groups"])


def audit():
    dest = motif_bank.ROOT / "audit.json"
    require(not dest.exists() and not dest.is_symlink(), "audit exists")
    with usage.Scope() as scope:
        inputs = fit_projection.load()
        bank = load(inputs.spectra.owners)
        require(
            data.sha(inputs.groups) == bank.groups
            and motif_bank.check(bank.counts, bank.sizes) == 127_895_432,
            "FIT group mismatch",
        )
        total = np.zeros(5, np.int64)
        for lo in range(0, len(bank.group), 512):
            idx = slice(lo, lo + 512)
            group = bank.group[idx]
            y = np.unpackbits(inputs.bits[idx], axis=1).astype(bool)
            k = bank.counts[group]
            fixed = (k == 0) | (k == bank.sizes[group, None])
            conflict = (y ^ (k != 0)) & fixed
            total += np.array(
                [fixed.sum(), conflict.sum(), conflict.any(1).sum(), (y & ~fixed).sum(), y.sum()], np.int64
            )
        stats = dict(
            singleton=int((bank.sizes[bank.group] == 1).sum()),
            constant=int(total[0]),
            disagreement=int(total[1]),
            affected=int(total[2]),
            variable_positive=int(total[3]),
            positive=int(total[4]),
        )
        print(stats)
        doc = dict(
            pin=PIN,
            reader=data.digest(__file__),
            measurement=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        with dest.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    audit()
