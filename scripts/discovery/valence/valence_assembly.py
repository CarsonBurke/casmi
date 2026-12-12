"""Factor FIT graphs into signed open terminals, multiport blocks and bare cyclic topology.

The append-only posting table is a training object. Forward readers must first filter the
indices to authorized donor families. Never use whole-table identifiers as priorities.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.eval.transfer import checked
from casmi.structure import certify, pickled
from scripts.discovery import fit_structure_issue, inverse_writer_bound, novel_fit_contacts
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_repair import _component
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_assembly_20261212")
N = 70_902
PROFILE = np.arange(0, N, 64)
H = 1 << 13


@njit(cache=True)
def _groups(n, edges):
    """Components retaining exactly the indicated bonds, indexed by first atom."""
    off, nbr, edge = certify.csr_of(n, edges, np.arange(len(edges)))
    queue = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    groups = np.empty(n, np.int32)
    parts = []
    for i in range(n):
        if not seen[i]:
            k = _component(i, off, nbr, edge, -1, -1, seen, queue)
            nodes = queue[:k].copy()
            for a in nodes:
                groups[a] = len(parts)
            parts.append(nodes)
    return parts, groups


@njit(cache=True)
def _write(labels, ends, feat, nodes, root):
    return inverse_writer_bound.marked_piece(labels, ends, feat, nodes, root)


@njit(cache=True, nogil=True)
def decompose(atoms, ends, feat):
    """Connected heavy-atom drawings only. Preserve oriented endpoints for every bridge."""
    n = len(atoms)
    labels = np.empty(n, np.int64)
    for a in range(n):
        h, charge, z = atoms[a, 2], atoms[a, 3], atoms[a, 0]
        if not (-16 <= charge < 16 and 0 <= h < 32 and 0 <= z < 16 and z != 1):
            raise ValueError("unsupported labelled atom")
        labels[a] = (
            pickled.ATOMIC_NUMBERS[z]
            + ((16 + int(charge)) << 8)
            + H * int(h)
            + io.RING * (atoms[a, 5] > 0)
            + io.AROMATIC * int(atoms[a, 4])
        )
    off, nbr, edge = certify.csr_of(n, ends, np.arange(len(ends)))
    queue = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    if not n or _component(0, off, nbr, edge, -1, -1, seen, queue) != n:
        raise ValueError("disconnected drawing")
    ring = feat[:, 2] != 0
    cut = (~ring) & (feat[:, 0] == 1)
    blocks, index = _groups(n, ends[~cut])
    cuts = ends[cut]
    if len(cuts) + 1 != len(blocks):
        raise ValueError("unexpected cycle after blocking")
    ports = np.zeros(n, np.int64)
    terminals = []
    nodes = np.empty((len(cuts), 2), np.int16)
    j = 0
    for e in range(len(ends)):
        if not cut[e]:
            continue
        a, b = ends[e, 0], ends[e, 1]
        seen[:] = False
        k = _component(a, off, nbr, edge, e, e, seen, queue)
        if seen[b] or _component(b, off, nbr, edge, e, e, seen, queue[k:]) != n - k:
            raise ValueError("nonbridge in split")
        terminals.append(_write(labels, ends, feat, queue[:k], a))
        terminals.append(_write(labels, ends, feat, queue[k:], b))
        ports[a] += 1
        ports[b] += 1
        nodes[j, 0], nodes[j, 1] = index[a], index[b]
        j += 1
    if np.any(atoms[:, 2] + ports >= 32):
        raise ValueError("closed-valence overflow")
    rooted = labels + io.PORT * ports
    capped = labels + H * ports
    cells = []
    for part in blocks:
        key = _write(rooted, ends, feat, part, -1)
        closed = _write(capped, ends, feat, part, -1)
        cells.append((key, closed))
    # Maximal ring-edge components exclude exocyclic multiple bonds.
    cyclic = ends[ring]
    orders = np.ones((len(cyclic), 1), np.int8)
    abstract = np.zeros(n, np.int64)
    rings = []
    if len(cyclic):
        systems, _ = _groups(n, cyclic)
        for part in systems:
            if len(part) > 1:
                rings.append(_write(abstract, cyclic, orders, part, -1))
    return terminals, nodes, cells, rings


def binding():
    return dict(
        schema="casmi.discovery.valence.v1",
        role="fit",
        allow_promotion=False,
        allow_evaluation=False,
        training_labels_only=True,
        source=novel_fit_contacts.fit.source.binding(),
        folds=novel_fit_contacts.fit.ranks.TARGET,
        route=fit_structure_issue.ROUTES,
        code=io.digest(__file__),
        kernels={m.__name__: io.digest(m.__file__) for m in (io, certify, pickled, inverse_writer_bound)},
    )


def load(pin, kind="all"):
    root = ROOT / kind
    doc = read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == binding() and doc["stage"] == kind, "foreign incidence table")
    with np.load(checked(root / "data.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


def key(table, j):
    return table["data"][slice(*table["off"][j : j + 2])]


def projection(index, rows, columns, previous):
    vocab = {}
    lengths = np.empty((len(index), 3), np.int32)
    pairs, cells, rings = [], [], []

    def add(code):
        return vocab.setdefault(code.tobytes(), len(vocab))

    for j, i in enumerate(index):
        if j % 256 == 255:
            cache.release_random()
        if previous and i % 64 == 0:
            p = i // 64

            def prior(which, p=p):
                return previous[which][slice(*previous[which + "_off"][p : p + 2])]

            def restore(k):
                return add(key(previous, k))

            t, b, s = prior("terminal"), prior("block"), prior("ring")
            pairs.extend((restore(a), restore(b1), left, r) for a, b1, left, r in t)
            cells.extend((restore(a), restore(b1)) for a, b1 in b)
            rings.extend(restore(a) for a in s)
        else:
            t2, v, b, s = decompose(*io.graph_arrays(columns, rows[i]))
            t = v
            pairs.extend(
                (add(t2[2 * k]), add(t2[2 * k + 1]), int(left), int(r)) for k, (left, r) in enumerate(v)
            )
            cells.extend((add(a), add(b1)) for a, b1 in b)
            rings.extend(add(a) for a in s)
        lengths[j] = len(t), len(b), len(s)
    cache.release_random()
    result = dict(index=index)
    for j, (field, data) in enumerate(zip(("terminal", "block", "ring"), (pairs, cells, rings), strict=True)):
        result[field] = np.asarray(data, dtype=np.int32)
        result[field + "_off"] = np.r_[0, lengths[:, j].cumsum()]
    result["off"] = np.r_[0, np.fromiter((len(k) // 4 for k in vocab), np.int32, len(vocab)).cumsum()]
    result["data"] = np.frombuffer(b"".join(vocab), np.int32)
    return result


def issue(root, profile):
    start = perf_counter()
    bank, rows, _, target, _ = novel_fit_contacts.labels()
    routes = (target.folds >= 3).astype(np.uint8)
    require(io.sha(routes) == fit_structure_issue.ROUTES and len(rows) == N, "changed route plan")
    cols = io.model.store_columns()
    require(np.all(cols["status"][rows] == 0), "unavailable drawing")
    previous = load(profile, "sample") if profile else None
    require(not previous or np.array_equal(previous["index"], PROFILE), "changed profile population")
    available = perf_counter()
    index = np.arange(N) if profile else PROFILE
    table = projection(index, rows, cols, previous)
    formed = perf_counter()
    table.update(owners=bank.owners[index], route=routes[index], formula=bank.formula[bank.group[index]])
    path = root / "data.npz"
    with path.open("xb") as f:
        np.savez(f, **table)
    return dict(
        binding=binding(),
        stage="all" if profile else "sample",
        profile=profile,
        sha=io.digest(path),
        bytes=path.stat().st_size,
        sizes={k: len(v) for k, v in table.items()},
        setup_s=available - start,
        projection_s=formed - available,
        save_s=perf_counter() - formed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-pin")
    pin = parser.parse_args().profile_pin
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temporary:
        root = Path(temporary) / "out"
        root.mkdir()
        with usage.Scope() as scope:
            result = issue(root, pin)
        result.update(scope=scope.report(), process=usage.process())
        print({k: v for k, v in result.items() if k != "binding"})
        io.stamp(root / "receipt.json", result)
        root.rename(ROOT / result["stage"])
