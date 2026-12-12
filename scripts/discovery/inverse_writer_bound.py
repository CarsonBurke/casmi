"""Post-grade separation of catalogue status, teacher overlap and constructive reach.

This reverse lookup can certify availability under the specified bridge grammar.
Its argument is the exact target drawing. It is prohibited as a proposer input.
"""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.structure.certify import certificate, csr_of
from casmi.structure.pickled import ATOMIC_NUMBERS
from scripts.discovery import catalogue_replay, isomer_support, refit_structure
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import inverse_writer_grade as grade
from scripts.discovery.frontier_real import require
from scripts.discovery.frontier_repair import _component

GRADE = "dfcb03d17f5611edbc882e968e49a937a3a16dbe9603d32d9d0f854a04a85ae1"


@njit(cache=True)
def marked_piece(labels, ends, feat, nodes, root):
    index = np.full(len(labels), -1, np.int64)
    marked = np.empty(len(nodes), np.int64)
    for i, v in enumerate(nodes):
        index[v] = i
        marked[i] = labels[v] + grammar.PORT * (v == root)
    edges = np.empty((len(ends), 2), np.int64)
    bonds = np.empty(len(ends), np.int64)
    k = 0
    for e in range(len(ends)):
        a, b = index[ends[e, 0]], index[ends[e, 1]]
        if a >= 0 and b >= 0:
            edges[k, 0], edges[k, 1] = a, b
            bonds[k] = feat[e, 0]
            k += 1
    code = certificate(marked, *csr_of(len(nodes), edges[:k], bonds[:k]))
    if not len(code):
        raise ValueError("unsupported rooted symmetry class")
    return code.astype(np.int32)


@njit(cache=True)
def lookup(atoms, ends, feat, required):
    """A matching exact piece necessarily has the same additive signature and port."""
    n = len(atoms)
    labels = np.empty(n, np.int64)
    mix = np.empty(n, np.int64)
    out = []
    if not n:
        return out, False
    for v in range(n):
        if atoms[v, 0] == 1 or not -16 <= atoms[v, 3] < 16 or not 0 <= atoms[v, 2] < 32:
            return out, False
        z = ATOMIC_NUMBERS[atoms[v, 0]]
        x = (
            z
            + ((16 + int(atoms[v, 3])) << 8)
            + (int(atoms[v, 2]) << 13)
            + (atoms[v, 5] > 0) * grammar.RING
            + int(atoms[v, 4]) * grammar.AROMATIC
        )
        labels[v] = x
        mix[v] = (x + 13) * (x + 53) * (x + 91)
    off, nbr, edge = csr_of(n, ends, np.arange(len(ends)))
    queue = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    if _component(0, off, nbr, edge, -1, -1, seen, queue) != n:
        return out, False
    for cut in range(len(ends)):
        if feat[cut, 0] != 1 or feat[cut, 2]:
            continue
        u, v = ends[cut, 0], ends[cut, 1]
        seen[:] = False
        k = _component(u, off, nbr, edge, cut, cut, seen, queue)
        if seen[v] or _component(v, off, nbr, edge, cut, cut, seen, queue[k:]) != n - k:
            raise ValueError("invalid bridge")
        for side in range(2):
            root = u if side == 0 else v
            nodes = queue[:k] if side == 0 else queue[k:]
            # Overflow can only cause harmless extra exact comparisons.
            key = labels[root] * 100003
            for node in nodes:
                key += mix[node]
            if len(required):
                pos = np.searchsorted(required, key)
                if pos == len(required) or required[pos] != key:
                    continue
            code = marked_piece(labels, ends, feat, nodes, root)
            out.append((key, code))
    return out, True


def target_pieces(graph):
    result, ok = lookup(*graph, np.empty(0, np.int64))
    require(len(result) % 2 == 0, "missing target bridge")
    return (
        [
            (result[j][1].tobytes(), result[j + 1][1].tobytes(), min(result[j][1][0], result[j + 1][1][0]))
            for j in range(0, len(result), 2)
        ],
        {key for key, _ in result},
        ok,
    )


def donor_pass(columns, rows, required, wanted):
    witnesses = {}
    selected = np.asarray(sorted(required), np.int64)
    count = 0
    for i, r in enumerate(np.sort(rows)):
        if i % 256 == 255:
            cache.release_random()
        items, ok = lookup(*grammar.graph_arrays(columns, r), selected)
        count += int(ok)
        for _, code in items:
            key = code.tobytes()
            if key in wanted:
                found = witnesses.setdefault(key, set())
                if len(found) < 2:
                    found.add(i)
    cache.release_random()
    return witnesses, count


def active(cuts, witnesses):
    """Return the largest guaranteed smaller piece for any two distinct sources."""
    return max(
        (
            int(k)
            for a, b, k in cuts
            if a in witnesses and b in witnesses and len(witnesses[a] | witnesses[b]) > 1
        ),
        default=0,
    )


def baseline_witnesses():
    lex = bits.load()
    # For distinct-donor feasibility, one real witness and knowledge of any
    # second one suffice. -1 is a marker, never a physical teacher address.
    return {
        row[:n].tobytes(): {int(f)} if freq == 1 else {int(f), -1}
        for row, n, f, freq in zip(lex["key"], lex["length"], lex["source"], lex["freq"], strict=True)
    }


def metrics(cuts, counts, sizes):
    return dict(
        owners=len(counts),
        cuttable=sum(bool(v) for v in cuts),
        available=int((counts > 0).sum()),
        both_ge_three=int((counts >= 3).sum()),
        balanced=int(((counts >= 3) & (3 * counts >= sizes)).sum()),
        best_half_size=np.bincount(counts).tolist(),
    )


def grade_small(labels, fit, small, local):
    """Reproduce exact availability and the locked rankings for contact strata."""
    data, scores = grade.projection()
    orders = grade.lock(data, scores)
    columns = grammar.model.store_columns()
    summaries = []
    for i, rows in enumerate(orders):
        z, h, q, g = grammar.model.read(columns, labels.rows[small.idx[i]])
        target = grammar.model.key(z, g, h, q)
        a, b = data["off"][data["group"][i] : data["group"][i] + 2]
        mask = grade.locate(data["exact"][a:b], target)
        require(bool(mask.any()) == (local[i] > 0), "inverse reach does not match forward release")
        summaries.append([mask[row[:25] - a].any() for row in rows])
    return np.array(summaries)


def exposure(labels, fit, small, bank, truth):
    train = labels.fold != 0
    require(not np.intersect1d(labels.family[train], labels.family[~train]).size, "family exposure")
    shared = np.intersect1d(labels.keys[train], labels.keys[~train])
    require(not len(shared), "direct positive exposure")
    ix = np.searchsorted(bank.owners, labels.owners[small.idx])
    require(np.array_equal(bank.owners[ix], labels.owners[small.idx]), "owner join")
    target = truth[ix]
    group = bank.group[ix]
    address = np.where(target < 0, -1, bank.rep_start[group] + target - bank.off[group])
    sample = isomer_support.load()
    require(np.array_equal(sample.owners, labels.owners[train]), "wrong support role")
    exposed = np.isin(address, sample.address)
    pack = refit_structure.load(grammar.protocol.FORMULAS)
    require(np.array_equal(pack.owners, labels.owners), "foreign packed owners")
    donors = pack.morgan[fit.idx]
    cnt = np.bitwise_count(donors).sum(1)
    nearest = []
    for row in pack.morgan[small.idx]:
        common = np.bitwise_count(donors & row).sum(1)
        nearest.append(np.max(common / (cnt + np.bitwise_count(row).sum() - common)))
    return target >= 0, exposed, np.array(nearest)


def run():
    require(grammar.digest(grammar.ROOT / "grade.json") == GRADE, "unsigned baseline grade")
    labels, fit, small = grammar.roster()
    bank = catalogue_replay.load()
    truth, keys, family = catalogue_replay.receiver(bank)
    absent = labels.indices(bank.owners[truth < 0])
    require(len(absent) == 446 and len(truth) == 18038, "wrong absent roster")
    present, exposure_mask, near = exposure(labels, fit, small, bank, truth)
    target = np.unique(np.r_[absent, small.idx])
    ix = np.searchsorted(target, small.idx)
    miss = np.searchsorted(target, absent)
    columns = grammar.model.store_columns()
    required = set()
    wanted = set()
    cuts = []
    sizes = []
    supported = []
    for r in labels.rows[target]:
        graph = grammar.graph_arrays(columns, r)
        split, hint, ok = target_pieces(graph)
        required.update(hint)
        for a, b, _ in split:
            wanted.update((a, b))
        cuts.append(split)
        sizes.append(len(graph[0]))
        supported.append(ok)
    sizes = np.array(sizes)
    original = baseline_witnesses()
    train_rows = labels.rows[labels.fold != 0]
    broad, count = donor_pass(columns, train_rows, required, wanted)
    narrow = np.array([active(row, original) for row in cuts])
    wide = np.array([active(row, broad) for row in cuts])
    require((wide >= narrow).all(), "missing original decomposition")
    placement = grade_small(labels, fit, small, narrow[ix])
    records = {}
    for key, axis in (("small", ix), ("absent", miss)):
        valid = np.array(supported)[axis]
        records[key] = dict(
            sizes=np.quantile(sizes[axis], [0, 0.25, 0.5, 0.75, 1]).tolist(),
            families=len(np.unique(labels.family[target[axis]])),
            supported=int(valid.sum()),
            narrow=metrics([cuts[i] for i in axis], narrow[axis], sizes[axis]),
            wide=metrics([cuts[i] for i in axis], wide[axis], sizes[axis]),
        )
    found = narrow[ix] > 0
    balanced = (narrow[ix] >= 3) & (3 * narrow[ix] >= sizes[ix])
    sections = {}
    for key, select in dict(
        catalogue=present,
        absent=~present,
        sampled_negative=exposure_mask,
        no_sampled_negative=~exposure_mask,
        balanced=balanced,
        smaller_half_below_3=(narrow[ix] > 0) & (narrow[ix] < 3),
        nearest_at_least_65=near >= 0.65,
        nearest_below_50=near < 0.5,
    ).items():
        sections[key] = dict(
            n=int(select.sum()), reached=int(found[select].sum()), at25=placement[select].sum(0).tolist()
        )
    return dict(
        grade=GRADE,
        bank=bank.sha256,
        negative_support=isomer_support.RECEIPT_SHA,
        positive_contact=0,
        family_contact=0,
        arms=list(grade.ARMS),
        eligible_donors=count,
        targets=records,
        sections=sections,
        nearest=np.quantile(near, [0, 0.5, 0.9, 1]).tolist(),
        post_grade=True,
        allow_promotion=False,
        code=grammar.digest(__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(grammar.ROOT / "bound.json", doc)
    print(json.dumps(doc))
