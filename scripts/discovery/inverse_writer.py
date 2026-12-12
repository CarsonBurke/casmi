"""One open bond per piece. Build the TRAIN-only inverse writer grammar."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.structure.certify import certificate, csr_of
from scripts.discovery import frontier_real as protocol
from scripts.discovery import frontier_real_model as model
from scripts.discovery import panel_nested, panel_targets
from scripts.discovery.frontier_real import require
from scripts.discovery.frontier_repair import _component

ROOT = Path("data/tmp/discovery_inverse_writer_20261211")
DRAFT = "d88fcaf89cf73defc2c0112f5ea46fe8a6a33317664413fb65f7b07a1c377074"
RING = 1 << 18
AROMATIC = 1 << 19
PORT = 1 << 20
MAX_PIECE = 13


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(path, data):
    with path.open("xb") as f:
        f.write((json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
    print("Receipt", path.name, digest(path), flush=True)


def roster():
    plan, labels = panel_nested.Plan(), panel_targets.load()
    fit, receivers = protocol.split(plan, labels, train_hi=22, query_hi=14)
    require(
        len(fit.idx) == 10171 and len(receivers.idx) == 79 and sha(labels.owners[receivers.idx]) == DRAFT,
        "changed TRAIN roster",
    )
    return labels, fit, receivers


@njit(cache=True)
def fragment(atoms, ends, feat, nodes, root):
    local = np.full(len(atoms), -1, np.int64)
    labels = np.empty(len(nodes), np.int64)
    formula = np.zeros(4, np.int64)
    for pos, node in enumerate(nodes):
        local[node] = pos
        element = int(atoms[node, 0])
        hydrogen = int(atoms[node, 2])
        formula[element] += 1
        formula[1] += hydrogen
        z = 6 if element == 0 else element + 5
        labels[pos] = (
            z
            + (16 << 8)
            + (hydrogen << 13)
            + RING * (atoms[node, 5] > 0)
            + AROMATIC * int(atoms[node, 4])
            + PORT * (node == root)
        )
    pairs = np.empty((len(ends), 2), np.int64)
    order = np.empty(len(ends), np.int64)
    size = 0
    for e in range(len(ends)):
        u, v = local[ends[e, 0]], local[ends[e, 1]]
        if u >= 0 and v >= 0:
            pairs[size, 0], pairs[size, 1] = u, v
            order[size] = feat[e, 0]
            size += 1
    code = certificate(labels, *csr_of(len(nodes), pairs[:size], order[:size]))
    if not len(code):
        raise ValueError("failed rooted canonicalization")
    return code.astype(np.int32), formula


@njit(cache=True)
def pieces(atoms, ends, feat):
    n = len(atoms)
    off, nbr, edge = csr_of(n, ends, np.arange(len(ends)))
    seen = np.zeros(n, np.bool_)
    nodes = np.empty(n, np.int64)
    if _component(0, off, nbr, edge, -1, -1, seen, nodes) != n:
        raise ValueError("disconnected teacher")
    out = []
    for k in range(len(ends)):
        if feat[k, 0] != 1 or feat[k, 2]:
            continue
        u, v = ends[k]
        seen[:] = False
        s = _component(u, off, nbr, edge, k, k, seen, nodes)
        if seen[v] or _component(v, off, nbr, edge, k, k, seen, nodes[s:]) != n - s:
            raise ValueError("claimed bridge in ring")
        if s <= MAX_PIECE:
            out.append(fragment(atoms, ends, feat, nodes[:s], u))
        if n - s <= MAX_PIECE:
            out.append(fragment(atoms, ends, feat, nodes[s:], v))
    return out


def graph_arrays(columns, row):
    start, end = columns["atom_off"][row : row + 2]
    bonds = slice(*columns["bond_off"][row : row + 2])
    return columns["atom"][start:end], columns["bond"][bonds], columns["bond_feat"][bonds]


def grammar(rows, formulas):
    columns = model.store_columns()
    vocab = {}
    facts = []
    stats = dict(used=0, draws=0)
    for seq, i in enumerate(np.argsort(rows)):
        row = rows[i]
        require(0 <= row < len(columns["status"]) and not columns["status"][row], "bad teacher row")
        if seq % 512 == 511:
            cache.release_random()
        item = model.read(columns, row)
        if item is None:
            continue
        z, h, charge, raw = item
        f = formulas[i]
        if (
            not np.array_equal(np.bincount(z, minlength=3), f[[0, 2, 3]])
            or h.sum() != f[1]
            or next(model.forms(*item), None) is None
        ):
            continue
        atoms, ends, feat = graph_arrays(columns, row)
        unique = set()
        for code, inventory in pieces(atoms, ends, feat):
            key = code.tobytes()
            if key in unique:
                continue
            unique.add(key)
            stats["draws"] += 1
            if key in vocab:
                facts[vocab[key]][2] += 1
            else:
                vocab[key] = len(vocab)
                facts.append([inventory, int(i), 1])
        stats["used"] += 1
    cache.release_random()
    width = max(map(len, vocab)) // 4
    body = np.zeros((len(facts), width), np.int32)
    lengths = np.empty(len(facts), np.int32)
    for key, idx in vocab.items():
        lengths[idx] = len(key) // 4
        body[idx, : lengths[idx]] = np.frombuffer(key, np.int32)
    result = dict(
        key=body,
        length=lengths,
        inventory=np.stack([v[0] for v in facts]),
        source=np.array([v[1] for v in facts]),
        freq=np.array([v[2] for v in facts]),
    )
    return result, stats


def postings(inventory):
    index = defaultdict(list)
    for i, f in enumerate(inventory):
        index[tuple(f)].append(i)
    return {k: np.array(v, dtype=np.int32) for k, v in index.items()}


def joins(index, formula, source, freq):
    """Each unordered decomposition is visited once. Repeated halves need two donors."""
    for x, first in index.items():
        y = tuple(formula - x)
        if x > y or y not in index:
            continue
        last = index[y]
        if x == y:
            a, b = np.triu_indices(len(first))
            a, b = first[a], last[b]
        else:
            a, b = np.repeat(first, len(last)), np.tile(last, len(first))
        allow = (source[a] != source[b]) | (freq[a] > 1) | (freq[b] > 1)
        if allow.any():
            yield a[allow], b[allow]


def main():
    with usage.Scope() as scope:
        root = ROOT
        require(not root.exists() and not root.is_symlink(), "occupied path")
        start = perf_counter()
        labels, fit, q = roster()
        before = perf_counter()
        lex, stats = grammar(labels.rows[fit.idx], fit.formulas)
        require(stats["used"] == 10143, "teacher projection changed")
        after = perf_counter()
        index = postings(lex["inventory"])
        formulas, group = np.unique(q.formulas, axis=0, return_inverse=True)
        count = np.array(
            [sum(len(a) for a, _ in joins(index, f, lex["source"], lex["freq"])) for f in formulas]
        )
        stats.update(
            distinct=len(lex["key"]),
            inventories=len(index),
            opportunities=int(count.sum()),
            largest=int(count.max()),
            owners=len(q.idx),
            smallest=int(count.min()),
            comparisons=int(count[group].sum()),
            auth_s=before - start,
            projection_s=after - before,
            census_s=perf_counter() - after,
        )
        root.mkdir()
        path = root / "pieces.npz"
        with path.open("xb") as f:
            np.savez(f, **lex, formulas=formulas, group=group.ravel(), counts=count)
    doc = dict(
        plan=protocol.PLAN,
        targets=protocol.TARGETS,
        formula=protocol.FORMULAS,
        teacher=[0],
        fit=sha(labels.owners[fit.idx]),
        receiver=DRAFT,
        pieces=digest(path),
        stats=stats,
        code=digest(__file__),
        allow_promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(doc))
    stamp(root / "pieces.json", doc)


if __name__ == "__main__":
    main()
