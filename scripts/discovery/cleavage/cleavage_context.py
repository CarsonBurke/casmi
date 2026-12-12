"""Which local graph context could break exact aliases of a directed bridge reader?"""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import relational
from scripts.discovery import cleavage_alias as alias
from scripts.discovery import cleavage_grade as grade
from scripts.discovery.refit_model_data import require

CLASS = {
    "receiver": "92b6b535f2af38625586966934bf9eca2dc692e26b848bf718391aa668007d30",
    "historical": "1ba277e6a47bb92dd88343e9de5fb5197034cf93dcd0746d0df11e6444e4f308",
}


def compact(bridge, sites, left, right):
    """Keep physical slot addresses. Restrict ragged cuts to the implicated drawings."""
    positions = np.unique(np.r_[left, right])
    unique, inverse = np.unique(bridge.index.reshape(-1)[positions], return_inverse=True)
    require(len(unique) and unique.min() > 0, "missing physical witnesses")
    ids = np.r_[0, unique]
    index = np.zeros_like(bridge.index)
    index.reshape(-1)[positions] = inverse + 1
    start, stop = bridge.cut_off[ids], bridge.cut_off[ids + 1]
    off = np.r_[0, (stop - start).cumsum()].astype(np.int32)
    cut = np.arange(off[-1]) + np.repeat(start - off[:-1], stop - start)
    return SimpleNamespace(
        index=index,
        whole=bridge.whole[ids],
        cuts=bridge.cuts[cut],
        cut_off=off,
        hits=bridge.hits,
        hit_off=bridge.hit_off,
    ), sites[ids]


def ordinal(*items):
    """Exact ordered tuple lookup. Equal integers iff all columns agree."""
    moves = np.lexsort(items)
    different = np.zeros(len(moves), bool)
    for x in items:
        sorted_x = x[moves]
        different[1:] |= sorted_x[:-1] != sorted_x[1:]
    out = np.empty(len(moves), np.uint32)
    out[moves] = np.cumsum(different, dtype=np.uint32)
    return out


def table(shape, drawing, atom, label):
    """Embed joint descriptors injectively into the side comparator's root coordinates.

    Byte 0 stays constant. Shape uses seven bits so the comparator cannot
    collapse two high-bit patterns into a single contraction indicator.
    """
    require(
        label.ndim == 1 and label.dtype.kind == "u" and np.all(label < (1 << 23)), "root vocabulary too large"
    )
    out = np.zeros(shape, np.uint8)
    out[drawing, atom, 0] = 1
    out[drawing, atom, 1] = label & 255
    out[drawing, atom, 2] = (label >> 8) & 127
    out[drawing, atom, 3] = label >> 15
    return out


def roots(bridge, sites):
    """Generate only endpoint labels, in exact correspondence with site and cut indices."""
    used = np.zeros(sites.shape[:2], bool)
    idx = np.repeat(np.arange(len(bridge.whole)), np.diff(bridge.cut_off))
    used[idx[:, None], bridge.cuts[:, :2]] = True
    drawing, atom = np.nonzero(used)
    raw = sites[drawing, atom, :4].copy()
    require((raw[:, 0] > 0).all(), "root not live")
    exact = raw.view("<u4").ravel().copy()
    # Match the root fields of cleavage_features.sides_reference.
    element = raw[:, 0]
    element[(element >= 7) & (element <= 10)] = 7
    element[element > 10] = 2
    raw[:, 2] = (raw[:, 2] & 63) + (raw[:, 2] >= 64).astype(np.uint8) * 64
    old = raw.view("<u4").ravel()

    def bind(*tags):
        return table(sites.shape, drawing, atom, ordinal(old, *tags))

    yield "baseline", bind()
    yield "raw_endpoint", bind(exact)
    edge = sites[drawing, atom, 4:]
    dst = (edge.astype(int) & 63) - 1
    require(((edge == 0) | ((dst >= 0) & (dst < sites.shape[1]))).all(), "bad endpoint adjacency")
    neighbor = sites[drawing[:, None], dst, :4].copy()
    neighbor[edge == 0] = 0
    bond = ((edge.astype(np.uint64) >> 6) + 1) * (edge != 0)
    symbols = np.sort((bond << 8) + neighbor[..., 0], axis=1)
    yield "typed_bond", bind(*symbols.T)
    full = np.sort((bond << 32) + neighbor.view("<u4")[..., 0], axis=1)
    yield "direct", bind(exact, *full.T)

    codes = np.empty((*sites.shape[:2], 4), np.int16)
    for start in range(0, len(sites), 4096):
        s = slice(start, start + 4096)
        codes[s] = relational.rooted(torch.from_numpy(sites[s])).numpy()
    radii = codes[drawing, atom].T
    yield "r1", bind(radii[1])
    yield "r12", bind(radii[1], radii[2])
    yield "r123", bind(*radii[1:])
    yield "all_sites", codes


def compare(bridge, sites, left, right, kinds):
    """A richer signature cannot create a witness absent from its parent."""
    b, g = compact(bridge, sites, left, right)
    a, z = b.index.reshape(-1)[left], b.index.reshape(-1)[right]
    contracted = ((g[..., 2] & 192) != 0).any(1)
    uncertain = contracted[a] | contracted[z]
    yield "original", kinds, uncertain
    prior = {"original": kinds}
    for name, tag in roots(b, g):
        if name == "all_sites":
            # Test equality of the radius-1/2 tuple multiset at every atom,
            # in addition to the exact r12 bridge assignments.
            code = (tag[..., 1].astype(np.int32) << 16) + tag[..., 2]
            code.sort(axis=1)
            same = (code[a] == code[z]).all(axis=1)
            match = prior["r12"] * same
        else:
            match = alias.compare(b, tag, left, right)
        earlier = {"direct": "typed_bond", "r12": "r1", "r123": "r12", "all_sites": "r12"}.get(
            name, "original"
        )
        require((match <= prior[earlier]).all(), "nonmonotone evidence")
        if name == "baseline":
            require(np.array_equal(match, kinds), "descriptor coding changed original witnesses")
        prior[name] = match
        yield name, match, uncertain


def summarize(result, uncertain, left, right, base, reached, weights, c3):
    out = {}
    for name, mask in (("observed", result >= alias.OBSERVED), ("full", result == alias.FULL)):
        a, b = left[mask], right[mask]
        row = a // base.joint.shape[1]
        out[name] = dict(
            pairs=len(a),
            owners=len(np.unique(row)),
            c3=int(c3[row].sum()),
            incomplete=int(uncertain[mask].sum()),
            transfer=alias.remaining(base.transfer, a, b, reached, weights)["lost"],
            joint=alias.remaining(base.joint, a, b, reached, weights)["lost"],
        )
    return out


def run(role):
    ref = json.loads(grade.rel_issue._read(grade.ROOT / role / "grade.json", alias.PINS[role], 4 << 20))
    bridge, sites = alias.physical(role)
    base = grade.cleavage_base.load(role)
    require(
        ref["role"] == role
        and bridge.sha256 == ref["physical"]["bridge"]
        and ref["menu"] == bridge.menu == base.menu
        and ref["offsets"] == base.sha256,
        "changed decision",
    )
    if role == "receiver":
        menu = grade.rel_issue.load_receiver()
        require(menu.sha256 == bridge.menu, "changed receiver")
        target = grade.rel_issue_grade.attach(menu).target
        weights = np.full(len(target), 1 / len(target))
        c3 = np.zeros_like(target, bool)
    else:
        history = grade.live.inputs.load(bridge.menu)
        _, target, _, masks, _ = grade.previous.historical_labels(history, history.selected())
        c3 = masks["c3"]
        weights = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    require(ref["target"] == grade.data.sha(target), "different answer axis")
    left, right, kinds, _, report = alias.witnesses(bridge, sites, target)
    require(report["classification_sha"] == CLASS[role], "changed witness class")
    keep = kinds >= alias.OBSERVED
    left, right, kinds = left[keep], right[keep], kinds[keep]
    reached = target < bridge.index.shape[1]
    start = perf_counter()
    fields = {}
    for name, result, incomplete in compare(bridge, sites, left, right, kinds):
        fields[name] = summarize(result, incomplete, left, right, base, reached, weights, c3)
        fields[name]["elapsed"] = perf_counter() - start
        start = perf_counter()
    return dict(role=role, fields=fields, grade=alias.PINS[role], script=grade.data.digest(__file__))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=alias.PINS)
    args = p.parse_args()
    torch.set_num_threads(1)
    with usage.Scope() as scope:
        output = run(args.role)
    print(json.dumps(output, allow_nan=False))
    print(usage.process(), scope.report())
