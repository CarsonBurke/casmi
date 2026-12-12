"""An acquisition-independent control over the exact cached graph drawings.

No peak or score data, labels, similarity, identity columns or acquisition
metadata are features. Materialize once per distinct cached drawing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi.cache import random_access, read_ahead, release_random
from casmi.chem import ELEMENTS
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as base

ROOT = Path("data/tmp/v34_balance_graph_20261211")
ADAPTER = Path("data/tmp/v34_transfer_20261211")
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
STORE = "molstore_k3_f8192_b370d7adc364"


def gather(offsets, values, rows):
    start = offsets[rows].astype(np.int64)
    count = offsets[rows + 1].astype(np.int64) - start
    require((count >= 0).all(), "Broken graph offsets")
    owner = np.repeat(np.arange(len(rows)), count)
    index = np.arange(len(owner)) + (start + count - np.cumsum(count))[owner]
    return owner, values[index]


def counts(store, rows):
    """One graph per input row, regardless of the measurements used later."""
    n = len(rows)
    require(rows.ndim == 1 and n and rows.min() >= 0 and rows.max() < len(store.status), "Invalid graph rows")
    require((store.status[rows] <= 1).all(), "Missing graph")
    a, atom = gather(store.atom_off, store.atom_feat, rows)
    b, bond = gather(store.bond_off, store.bond_feat, rows)
    elem, degree, h, charge, aromatic, rings, ring_min, hybrid, valence = atom.T
    order, conj, ring = bond.T
    n_frag = store.frag_off[rows + 1] - store.frag_off[rows]
    n_form = store.formula_off[rows + 1] - store.formula_off[rows]
    require((n_form > 0).all() and (n_frag >= n_form).all(), "Empty or invalid fragment coverage")
    out = dict(
        atoms=np.bincount(a, minlength=n),
        bonds=np.bincount(b, minlength=n),
        fragments=n_frag,
        formulas=n_form,
        log_fragments=np.log1p(n_frag),
        log_formulas=np.log1p(n_form),
        fragments_per_formula=n_frag / n_form,
    )

    def count(name, source, mask):
        out[name] = np.bincount(source[mask], minlength=n)

    for i, label in enumerate(ELEMENTS):
        count("element_" + label, a, elem == i)
    for name, data, limit in (
        ("degree", degree, 6),
        ("h", h, 4),
        ("charge_code", charge, 4),
        ("ring_count", rings, 3),
        ("ring_size", ring_min, 9),
        ("hybrid", hybrid, 6),
        ("valence", valence, 6),
    ):
        for i in range(limit + 1):
            count(f"{name}_{i}", a, data == i)
    for i in (0, 2, 3, 4, 5):
        group = elem == i
        for key, mask in (
            ("terminal", degree == 1),
            ("branch", degree >= 3),
            ("has_h", h > 0),
            ("aromatic", aromatic == 1),
            ("charged", charge != 2),
            ("ring", rings > 0),
            ("fused", rings > 1),
        ):
            count(ELEMENTS[i] + "_" + key, a, group & mask)
    for i in (1, 2, 3, 4):
        count(f"order_{i}", b, order == i)
    for key, mask in (
        ("conjugated", conj == 1),
        ("ring_bond", ring == 1),
        ("nonring_single", (order == 1) & (ring == 0)),
        ("free_single", (order == 1) & (ring == 0) & (conj == 0)),
    ):
        count(key, b, mask)
    return list(out), np.column_stack(tuple(out.values())).astype(np.float32)


def build():
    physics = json.loads(checked(base.PHYSICS / "receipt.json", base.RECEIPT).read_bytes())
    meta = json.loads(checked(ADAPTER / "receipt.json", TRANSFER).read_bytes())
    paired = pl.read_parquet(checked(base.PAIRS, base.PAIR_SHA), columns=["row_x", "row_y"])
    train = np.ascontiguousarray(paired.to_numpy(), np.int64)
    votes = np.load(checked(ADAPTER / "rows.npy", meta["files"]["rows.npy"]), allow_pickle=False)
    require(
        train.shape == (16850, 2) and votes.shape == (9212, 2) and votes.dtype.kind in "iu",
        "Bad pair or transfer shape",
    )
    require(
        hashlib.sha256(train.tobytes()).hexdigest() == physics["inputs"]["rows"],
        "Training graph order changed",
    )
    rows, inv = np.unique(np.vstack((train, votes)).astype(np.int64).ravel(), return_inverse=True)
    ms = MolStore(mol_cache())
    require(ms.root.name == STORE == physics["inputs"]["store"] == meta["store"], "Unexpected graph cache")
    require(rows[0] >= 0 and rows[-1] < len(ms), "Missing structure")
    try:
        for key in ("atom_off", "bond_off", "formula_off", "frag_off", "status"):
            column = ms._mapped[key]
            random_access(column)
            read_ahead(column, rows, rows + (1 if key == "status" else 2))
        for key, off in (("atom_feat", ms.atom_off), ("bond_feat", ms.bond_off)):
            random_access(ms._mapped[key])
            read_ahead(ms._mapped[key], off[rows], off[rows + 1])
        names, x = counts(ms, rows)
    finally:
        release_random()
    require(np.isfinite(x).all() and len(names) == len(set(names)), "Invalid graph counts")
    indexed = x[inv.reshape(-1, 2)]
    data = {"observations.npy": indexed[: len(train)], "transfer.npy": indexed[len(train) :]}
    return data, dict(
        names=names,
        pairs=base.PAIR_SHA,
        transfer=TRANSFER,
        store=STORE,
        physics=base.RECEIPT,
        unique=len(rows),
        builder=base.digest(Path(__file__)),
        dtype="float32",
    )


def publish(data, report):
    require(not ROOT.exists(), "Counts already issued")
    with TemporaryDirectory(dir=ROOT.parent, prefix=ROOT.name + "_") as tmp:
        folder = Path(tmp)
        for name, values in data.items():
            np.save(folder / name, values, allow_pickle=False)
        report.update(
            files={name: base.digest(folder / name) for name in data},
            shapes={name: list(values.shape) for name, values in data.items()},
        )
        (folder / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        folder.rename(ROOT)
    print(
        base.digest(ROOT / "receipt.json"),
        report["shapes"],
        report["unique"],
        report["usage"],
        report["scope"],
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "Counts already issued")
    with Scope() as scope:
        data, report = build()
    report.update(usage=process(), scope=scope.report())
    publish(data, report)
