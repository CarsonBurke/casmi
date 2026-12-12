"""Issue ordered single-observation edit features for one fixed V34 projection under cpujob."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi.cache import release_random
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_direction, ion_teacher_parity, response_edit, response_edit_graph, response_inputs
from scripts.v33.blind_split import _sha
from scripts.v33.ion_teacher_features import observations

TRAIN = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
OUT = Path("data/tmp/v34_edit_20261211")
OUT_TRANSFER = Path("data/tmp/v34_edit_transfer_20261211")


def _digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _aligned(q, off, peaks):
    require(
        np.array_equal(off, peaks.off) and np.array_equal(q, peaks.context),
        "changed observed peak selection or order",
    )


def _training():
    root = response_inputs.ROOT
    path = root / "receipt.json"
    require(_sha(path) == TRAIN, "wrong response projection")
    meta = json.loads(path.read_bytes())
    require(
        _sha(Path(ion_direction.__file__)) == response_inputs.ISSUER
        and meta["pairs"] == ion_direction.primary.PAIR_SHA,
        "different input loader or pair set",
    )
    pairs, ids, rows, sp, peaks, y, store = ion_direction.checked_inputs()
    require(ion_teacher_parity._digest(peaks, y) == ion_teacher_parity.OBSERVED, "different peak stream")
    del y
    rows = rows.reshape(-1, 2)
    require(
        np.array_equal(pairs.select("s", "t").to_numpy(), ids.reshape(-1, 2))
        and np.array_equal(pairs.select("row_x", "row_y").to_numpy(), rows),
        "wrong pair orientation",
    )
    for key in ("off.npy", "q.npy"):
        require(_sha(root / key) == meta["files"][key], "changed input projection")
    _aligned(np.load(root / "q.npy", mmap_mode="r"), np.load(root / "off.npy", mmap_mode="r"), peaks)
    return store, rows, sp, ids, peaks, 2


def _transfer():
    from scripts.v33.response_transfer_inputs import load

    data, sp = load(TRANSFER)
    ids = data["scan_ids"]
    peaks = observations(sp, ids)
    _aligned(data["q"], data["off"], peaks)
    return MolStore(mol_cache()), data["rows"], sp, ids, peaks, 1


def _verify(store, rows, sp, ids, peaks, repeats, out):
    """Rebuild isolated votes of both acquisition positions in reversed candidate order."""
    subset = np.linspace(0, len(rows) - 1, 32, dtype=int)
    sizes = np.diff(peaks.off)
    for position in range(repeats):
        votes = subset * repeats + position
        scans = ids[votes]
        isolated = observations(sp, scans)
        idx = np.concatenate([np.arange(peaks.off[i], peaks.off[i + 1]) for i in votes])
        require(
            np.array_equal(np.diff(isolated.off), sizes[votes])
            and np.array_equal(isolated.mz, peaks.mz[idx])
            and np.array_equal(isolated.weight, peaks.weight[idx]),
            "selected peaks changed in isolation",
        )
        reverse = response_edit.descriptors(store, rows[subset, ::-1], sp, scans, isolated)
        require(np.array_equal(reverse, out[idx, ::-1]), "cross-scan dependence or broken candidate order")


def _contrasts(x):
    counts = np.zeros(3, dtype=np.int64)
    for start in range(0, len(x), 8192):
        chunk = x[start : start + 8192]
        require(np.isfinite(chunk).all() and chunk.min() >= 0, "invalid evidence")
        delta = np.abs(chunk[:, 0] - chunk[:, 1]) > 1e-6
        for j, values in enumerate((delta, delta[:, :20], delta[:, 20:])):
            counts[j] += values.any(axis=1).sum()
    return dict(zip(("all", "site", "loss_series"), counts.tolist(), strict=True))


def run(transfer):
    target = OUT_TRANSFER if transfer else OUT
    require(
        not (target / "receipt.json").exists() and not (target / "obs.npy").exists(), "existing edit data"
    )
    start = perf_counter()
    store, rows, sp, ids, peaks, repeats = _transfer() if transfer else _training()
    scans, n = (9212, 355_434) if transfer else (33_700, 1_475_125)
    require(len(ids) == scans and len(peaks.mz) == n, "unexpected V34 panel size")
    print("checked inputs", len(ids), round(perf_counter() - start, 3), process(), flush=True)
    out = response_edit.descriptors(store, rows, sp, ids, peaks, scans_per_pair=repeats)
    release_random()
    print("features", out.shape, round(perf_counter() - start, 3), process(), flush=True)
    require(out.shape == (n, 2, 32) and out.dtype == np.float32 and out.flags.c_contiguous, "output layout")
    names = response_edit.NAMES
    require(len(set(names)) == len(names) == out.shape[2], "invalid column names")
    _verify(store, rows, sp, ids, peaks, repeats, out)
    release_random()
    metadata = dict(
        schema="casmi.v34.edit.v1",
        parent=TRANSFER if transfer else TRAIN,
        pairs=None if transfer else ion_direction.primary.PAIR_SHA,
        scans=scans,
        peaks=n,
        scans_per_pair=repeats,
        candidates=["left", "right"] if transfer else ["x", "y"],
        order={k: _digest(a) for k, a in dict(rows=rows, scan_ids=ids, off=peaks.off, mz=peaks.mz).items()},
        verified_reversed_votes=32 * repeats,
        names=list(names),
        contrasts=_contrasts(out),
        sources={
            p.name: _sha(p)
            for p in map(Path, (__file__, response_edit.__file__, response_edit_graph.__file__))
        },
    )
    sha = response_inputs.publish(target, {"obs": out}, metadata)
    print("receipt", sha, metadata["contrasts"], round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    with Scope() as usage:
        run(args.transfer)
    print(process(), usage.report())
