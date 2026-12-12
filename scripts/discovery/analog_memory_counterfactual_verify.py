"""Does the inherited score equal a fresh direct enumeration of the actual product?"""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.inverse import local_drawings as draw
from casmi.inverse import local_transduction as edit
from casmi.inverse.analog_memory_anchors import _calibrated, ref
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import analog_memory_counterfactual as trial
from scripts.discovery import ion_bridge_graph as physical
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@njit(cache=True)
def decode(ids, stream, ptr):
    n = len(ids)
    atom_off = np.zeros(n + 1, np.int64)
    bond_off = np.zeros(n + 1, np.int64)
    for i, j in enumerate(ids):
        atom_off[i + 1] = atom_off[i] + stream[ptr[j]]
        bond_off[i + 1] = bond_off[i] + ptr[j + 1] - ptr[j] - 1 - stream[ptr[j]]
    atom = np.zeros((atom_off[-1], 9), np.int8)
    bond = np.empty((bond_off[-1], 2), np.uint8)
    features = np.zeros((bond_off[-1], 3), np.int8)
    for i, j in enumerate(ids):
        labels, edges, order = draw.graph(stream[ptr[j] : ptr[j + 1]])
        cycles, connected = edit._cycles(
            len(labels), edges, *edit.csr_of(len(labels), edges, np.arange(len(edges)))
        )
        if not connected:
            raise ValueError("invalid product connectivity")
        for k, v in enumerate(labels):
            a = atom[atom_off[i] + k]
            a[0] = ELEMENT_OF[v & 255]
            a[1] = 0
            a[2] = (v >> 13) & 31
            a[3] = ((v >> 8) & 31) - 16
            a[4] = (v & edit.AROMATIC) > 0
            a[5] = (v & edit.RING) > 0
        for k in range(len(edges)):
            p = bond_off[i] + k
            u, v = edges[k]
            bond[p, 0] = u
            bond[p, 1] = v
            atom[atom_off[i] + u, 1] += 1
            atom[atom_off[i] + v, 1] += 1
            features[p, 0] = order[k]
            features[p, 2] = cycles[k]
    return atom_off, atom, bond_off, bond, features


@njit(cache=True)
def coverage(values, channel, width, off, hits):
    out = np.zeros(len(off) - 1, np.float64)
    obs = values.shape[1]
    for r in range(len(values)):
        w = np.zeros(obs, np.float64)
        for p in range(obs):
            v = values[r, p]
            if v[0] and v[1] > ref.FRAG_MARGIN and v[3] > 0:
                w[p] = np.sqrt(np.float64(v[3]))
        total = w.sum()
        if not total:
            continue
        for i in range(width):
            j = r * width + i
            if off[j] == off[j + 1]:
                continue
            z = np.zeros(obs, np.float64)
            for hit in hits[off[j] : off[j + 1]]:
                p = hit[0]
                if channel[r, p] & 15:
                    v = values[r, p]
                    z[p] = max(z[p], _calibrated(hit, v[0], v[2]))
            out[j] = (w * z).sum() / total
    return out.reshape(len(values), width)


def sample(z, scores):
    op = edit.RULES[z["move"][:, 0], 0]
    unusual = np.flatnonzero(scores[:, 1] - scores[:, 0] > 1e-6)
    chosen = [unusual]
    for j in range(len(edit.NAMES)):
        k = np.flatnonzero(op == j)
        chosen.append(k[np.linspace(0, len(k) - 1, min(512, len(k))).round().astype(np.int64)])
    ids = np.unique(np.concatenate(chosen))
    orbit = edit.RULES[z["orbit_move"][:, 0], 0]
    exception = np.logical_or.reduceat(np.isin(orbit, [edit.OPEN, edit.ADD]), z["orbit_off"][:-1])
    return ids, op[ids], exception[ids], np.isin(ids, unusual)


def direct(ids, stream, ptr, values, owner):
    unique, inverse = np.unique(ids, return_inverse=True)
    fields = decode(unique, stream, ptr)
    status = np.zeros(len(unique), np.uint8)
    for x in (status, *fields):
        x.setflags(write=False)
    whole, atoms, off, cuts, mask = physical._prepare(
        np.arange(len(unique)), np.zeros(len(unique), bool), status, *fields
    )
    physical._finish(whole, atoms, off, cuts, mask)
    owners, row, width = np.unique(owner, return_inverse=True, return_counts=True)
    col = np.arange(len(ids)) - np.repeat(width.cumsum() - width, width)
    require((np.diff(row) >= 0).all(), "interleaved query order")
    index = np.zeros((len(owners), width.max()), np.int32)
    index[row, col] = inverse + 1
    from types import SimpleNamespace

    raw = SimpleNamespace(
        index=index,
        values=values[owners],
        cuts=cuts,
        cut_off=np.r_[np.int32(0), off],
        whole=np.vstack((np.zeros((1, 24), np.uint8), whole)),
    )
    v = trial.channel.condition(raw)
    scores = coverage(v.values, v.channel, v.index.shape[1], v.hit_off, v.hits)
    return v.restore(scores)[row, col]


def verify():
    a = trial.load()
    _, rows = trial.novel_parent_select.load(trial.novel_parent_graphs.PIN)
    _, z, stream, ptr = trial.novel_parent_graphs.load(a.drawings)
    require(
        np.array_equal(a.graph, z["graph"]) and np.array_equal(a.request, z["request"]), "different draws"
    )
    sample_rows, op, exception, unusual = sample(z, a.values)
    values = np.concatenate(
        [
            trial.observed_search.load(r, trial.observed_issue_release.PINS[r][0]).ions.values
            for r in trial.ROLES
        ]
    )
    exact = direct(a.graph[sample_rows], stream, ptr, values, rows["owner"][a.request[sample_rows]])
    maximum = a.values[sample_rows, 1]
    gap = exact - maximum
    report = dict(
        pin=a.sha256,
        producer=data.digest(__file__),
        n=len(gap),
        exception=int(exception.sum()),
        symmetry=int(unusual.sum()),
        max_abs=float(np.max(np.abs(gap[~exception]))),
        under=int((gap > 1e-6).sum()),
        over=int((gap < -1e-6).sum()),
        details={
            name: dict(
                n=int((op == j).sum()),
                novel=int((exception & (op == j)).sum()),
                missing=int(((op == j) & (gap > 1e-6)).sum()),
                extra=int(((op == j) & (gap < -1e-6)).sum()),
            )
            for j, name in enumerate(edit.NAMES)
        },
    )
    print(report, flush=True)
    require(not report["over"] and report["max_abs"] <= 1e-6, "unexplained child discrepancy")
    return report


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = verify()
        report.update(process=usage.process(), scope=scope.report())
        with (trial.inventory.ROOT / "child.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(usage.process(), scope.report())
