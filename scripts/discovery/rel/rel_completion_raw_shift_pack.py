"""Certify supported exchanges, project the Structure channels, and score FIT splice plausibility."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion, completion_rewire
from casmi.structure import certify, pickled
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery import rel_completion_raw_issue as prior
from scripts.discovery import rel_completion_raw_shift_density as screen
from scripts.discovery.frontier_real import require

PIN = "ffa3f79397d1f5ad4707165d19c8de01f56fbf50e85f7a474726ec036f2acb4f"
ROOT = screen.ROOT / "products"
COLS = ("atom_off", "atom", "bond_off", "bond", "bond_feat")
WIDTH = edits.pack.bits.WIDTH


def binding():
    return dict(
        selected=PIN,
        source=screen.PIN,
        operator=grammar.digest(__file__),
        projection=grammar.digest(edits.pack.__file__),
        cert=grammar.digest(certify.__file__),
        fit=prior.calibration.REWIRE,
        correction=grammar.digest(completion_rewire.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


@njit(cache=True, nogil=True)
def pack(aoff, atoms, boff, edges, state, parents, actions, tables):
    n = len(parents)
    length = np.empty(n, np.int32)
    for i, row in enumerate(parents):
        length[i] = int(aoff[row + 1] - aoff[row]) + int(boff[row + 1] - boff[row]) + 1
    raw = np.empty(length.sum(), np.int32)
    packed = np.zeros((n, WIDTH), np.uint8)
    prior = np.zeros((n, len(completion_rewire.COLUMNS)), np.float32)
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros(pickled.FP_DIM, np.int64)
    p = 0
    for i, row in enumerate(parents):
        a, b = aoff[row], aoff[row + 1]
        x, y = boff[row], boff[row + 1]
        labels = np.empty(b - a, np.int64)
        for k in range(b - a):
            z = atoms[k + a]
            labels[k] = (
                pickled.ATOMIC_NUMBERS[z[0]]
                | ((int(z[3]) + 16) << 8)
                | (int(z[2]) << 13)
                | (int(z[5] > 0) << 18)
                | (int(z[4]) << 19)
            )
        ends = edges[x:y].astype(np.int64)
        orders = state[x:y, 0].astype(np.int64)
        op = actions[i]
        j, side, dest = op & 511, (op >> 9) & 1, (op >> 10) & 127
        if (
            j >= len(ends)
            or dest >= len(labels)
            or orders[j] != 1
            or state[j + x, 2]
            or not atoms[dest + a, 2]
        ):
            raise ValueError("invalid exchange")
        old = ends[j, side]
        if old == dest or atoms[old + a, 2] >= 31:
            raise ValueError("ungrounded site")
        labels[old] += completion.H
        labels[dest] -= completion.H
        ends[j, side] = dest
        pure = labels & (completion.RING - 1)
        cert = certify.certificate(pure, *certify.csr_of(len(labels), ends, orders))
        if not len(cert):
            # Canonical search explicitly refuses very symmetric proposals.
            length[i] = 0
            continue
        if len(cert) != length[i]:
            raise ValueError("uncertified proposal")
        raw[p : p + length[i]] = cert
        p += length[i]
        edits.pack.projection(labels, ends, orders, packed[i], counts, touched)
        completion_rewire.summarize(pure, ends, orders, tables, prior[i])
    return raw[:p], length, packed, prior


def build(root, profile):
    t = perf_counter()
    chosen = screen.load(PIN)
    ix = screen.index.load(screen.PIN)
    if profile:
        rows = np.linspace(0, len(chosen["owner"]) - 1, 52, dtype=int)
        take = np.concatenate([np.arange(*chosen["ptr"][k : k + 2]) for k in rows])
    else:
        take = slice(None)
    action = chosen["action"][take]
    require(np.array_equal(ix["keys"][action], chosen["tags"][take]), "changed witness")
    # Distinct actions can be repeated across receivers but never exchange
    # representatives between receivers merely because a screen hash matches.
    unique, back = np.unique(action, return_inverse=True)
    j = np.searchsorted(ix["offset"], unique, side="right") - 1
    sid = ix["physical"][j]
    moves = ix["info"][unique]
    require((unique > ix["offset"][j]).all(), "root admitted")
    del chosen, ix, action
    weights = prior.rw.load(prior.calibration.REWIRE)
    tables = tuple(weights[k] for k in ("base", "rich", "broad", "detail"))
    columns = grammar.model.store_columns()
    source_arrays = tuple(columns[k] for k in COLS)
    n = len(unique)
    sizes = np.empty(n, np.int32)
    chemistry = np.empty((n, len(completion_rewire.COLUMNS)), np.float32)
    ready = perf_counter()

    def block(a, b):
        return a, b, pack(*source_arrays, sid[a:b], moves[a:b], tables)

    with (root / "exact.i32").open("xb") as fout, (root / "bits.u8").open("xb") as bout:

        def emit(result):
            a, b, (raw, length, packed, geo) = result
            sizes[a:b] = length
            chemistry[a:b] = geo
            fout.write(raw)
            bout.write(packed)

        emit(block(0, 1))
        warm = perf_counter()
        workers = grant()
        tasks = ((a, min(n, a + 1024)) for a in range(1, n, 1024))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, result in enumerate(prior.graphs.bounded(pool, tasks, block, 3 * workers)):
                emit(result)
                if i % 100 == 99:
                    cache.release_random()
    complete = perf_counter()
    ptr = np.r_[0, sizes.cumsum()]
    require(
        np.isfinite(chemistry).all()
        and (root / "bits.u8").stat().st_size == n * WIDTH
        and (root / "exact.i32").stat().st_size == 4 * ptr[-1],
        "incomplete materialization",
    )
    if profile:
        codes = np.memmap(root / "exact.i32", mode="r", dtype="<i4")
        packed = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(n, WIDTH))
        for i in np.linspace(0, n - 1, 48, dtype=int):
            j, s, dest = screen.index.shift.decode(moves[i])
            labels, ends, orders = edits.inputs(grammar.graph_arrays(columns, sid[i]))
            old = ends[j, s]
            if not sizes[i]:
                continue
            expected = edits.encode(labels, ends, orders, np.array([[j, s, old, dest]], np.int32))
            require(np.array_equal(expected[0], packed[i]), "fingerprint mismatch")
            labels[old] += completion.H
            labels[dest] -= completion.H
            ends[j, s] = dest
            cert = certify.certificate(
                labels & (completion.RING - 1), *certify.csr_of(len(labels), ends, orders)
            )
            require(np.array_equal(cert, codes[ptr[i] : ptr[i + 1]]), "certificate changed")
    path = root / "menu.npz"
    with path.open("xb") as f:
        np.savez(
            f, action=unique, parent=sid, info=moves, back=back.astype(np.int32), ptr=ptr, chemistry=chemistry
        )
    files = {k: grammar.digest(root / k) for k in ("bits.u8", "exact.i32", "menu.npz")}
    return dict(
        binding=binding(),
        files=files,
        unique=n,
        refused=int((sizes == 0).sum()),
        used=len(back),
        load_s=ready - t,
        warm_s=warm - ready,
        project_s=complete - warm,
        save_s=perf_counter() - complete,
    )


def load(pin):
    d = source.read_receipt(ROOT / "receipt.json", pin)
    require(d["binding"] == binding(), "foreign actuator")
    with np.load(checked(ROOT / "menu.npz", d["files"]["menu.npz"]), allow_pickle=False) as f:
        return dict(f), d


def drawings(pin):
    out, d = load(pin)
    raw = np.memmap(checked(ROOT / "exact.i32", d["files"]["exact.i32"]), dtype="<i4", mode="r")
    require(len(raw) == out["ptr"][-1], "truncated certificates")
    return out, raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("profile", "issue"))
    profile = p.parse_args().stage == "profile"
    with TemporaryDirectory(dir=screen.ROOT) as temp:
        root = Path(temp) / "products"
        root.mkdir()
        with usage.Scope() as scope:
            doc = build(root, profile)
        doc.update(scope=scope.report(), usage=usage.process())
        print(doc)
        if not profile:
            grammar.stamp(root / "receipt.json", doc)
            root.rename(ROOT)
