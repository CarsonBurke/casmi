"""Exact branch inventories and donor counts by authorized producer route."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import valence_assembly as va
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ARCHIVE = "e9c82b7bbf44563ffe64f7ed8834088c1345973287865e8002793b7a82d32b30"
ROOT = va.ROOT / "bank"


def binding():
    return dict(
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
        archive=ARCHIVE,
        source=va.binding(),
        issuer=va.io.digest(__file__),
    )


def load(pin):
    d = read_receipt(ROOT / "receipt.json", pin)
    require(d["binding"] == binding(), "foreign donor market")
    with np.load(checked(ROOT / "bank.npz", d["sha"]), allow_pickle=False) as f:
        return dict(f)


def frequency(a):
    """Frequency counts distinct donor owners, excluding the recipient's half before any ordering."""
    counts = np.zeros((2, len(a["off"]) - 1), np.int32)
    for source, which in (("terminal", [0, 1]), ("block", [0])):
        row = np.repeat(np.arange(len(a["route"])), np.diff(a[source + "_off"]) * len(which))
        ids = a[source][:, which].ravel()
        both = np.unique(row * counts.shape[1] + ids)
        j = both % counts.shape[1]
        # A one-port block is already a one-edge terminal. Count it exactly once.
        _, k = np.unique(j, return_index=True)
        if source == "block":
            j0 = j[k]
            keep = counts[:, j0].sum(0) == 0
            live = np.isin(j, j0[keep])
            both = both[live]
            j = j[live]
        np.add.at(counts, (1 - a["route"][both // counts.shape[1]], j), 1)
    return counts


@njit(cache=True)
def describe(off, data, ids):
    inventory = np.zeros((len(ids), 17), np.int16)
    arity = np.zeros(len(ids), np.int16)
    for k, i in enumerate(ids):
        c = data[off[i] : off[i + 1]]
        for atom in c[1 : 1 + c[0]]:
            e = ELEMENT_OF[atom & 255]
            if e < 0 or e == 1:
                raise ValueError("invalid terminal label")
            inventory[k, e] += 1
            inventory[k, 1] += (atom >> 13) & 31
            inventory[k, -1] += ((atom >> 8) & 31) - 16
            arity[k] += atom >> 20
    return inventory, arity


def project(a):
    counts = frequency(a)
    ids = np.flatnonzero(counts.sum(0)).astype(np.int32)
    # Identifiers are for provenance only. Sort by the actual native graph.
    ids = np.array(sorted(ids, key=lambda j: va.key(a, j).tobytes()), np.int32)
    counts = counts[:, ids]
    vectors, arity = describe(a["off"], a["data"], ids)
    return dict(keys=ids, inventory=vectors, arity=arity, counts=counts)


def summarize(projected):
    rows = {}
    for role, counts in enumerate(projected["counts"]):
        for arity in np.unique(projected["arity"]):
            live = (counts > 0) & (projected["arity"] == arity)
            vec = projected["inventory"][live]
            rows[f"{role}_{arity}"] = [int(live.sum()), len(np.unique(vec, axis=0))]
    return rows


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        out = Path(folder) / "release"
        out.mkdir()
        with usage.Scope() as scope:
            book = project(va.load(ARCHIVE))
            with (out / "bank.npz").open("xb") as f:
                np.savez(f, **book)
            doc = dict(binding=binding(), sha=va.io.digest(out / "bank.npz"), menus=summarize(book))
        doc.update(scope=scope.report(), usage=usage.process())
        print(doc["menus"], doc["usage"], doc["scope"])
        va.io.stamp(out / "receipt.json", doc)
        out.rename(ROOT)
