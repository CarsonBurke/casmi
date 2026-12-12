"""Conservative witnesses of identical physical input under the directed bridge reader."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import cleavage_grade as grade
from scripts.discovery import rel_site_inputs
from scripts.discovery.refit_model_data import require

# Each subsequent filter preserves an explicit bijection on the preceding observations.
DIFFERENT, OBSERVED, FULL = 0, 1, 2


@njit(cache=True)
def _side(whole, cut, root, direction, dest):
    """Lossless integer coordinates for cleavage_features.sides_reference.

    Each coordinate decodes to columns of the reader's side features. Both
    directions carry n, so the denominator of atom_fraction is also equal.
    """
    elem, hc, shape, ring = root[0], root[1], root[2], root[3]
    dest[0] = 7 if 7 <= elem <= 10 else (2 if elem > 10 else elem)
    dest[1] = hc
    dest[2] = (shape & 63) + 64 * (shape >= 64)
    dest[3] = ring
    dest[4] = cut[4]
    for i in range(5, 24):
        # Signed arithmetic is essential for the complementary charge.
        bias = 128 if i == 6 else 0
        part = np.int32(cut[i]) - bias
        dest[i] = np.int32(whole[i]) - bias - part if direction else part
    q, c, h, n, p, f = dest[6], dest[8], dest[9], dest[10], dest[12], dest[14]
    cl, br, iodine, si = dest[15], dest[16], dest[17], dest[18]
    boron, se, na, k, arsenic = dest[19], dest[20], dest[21], dest[22], dest[23]
    het, mono = n + p + boron + arsenic, h + f + cl + br + iodine + na + k
    dest[15] = cl + 2 * br + 3 * iodine
    dest[16] = na + 2 * k
    dest[17] = si + boron + se + arsenic
    dest[18] = 2 + 2 * (c + si) + het - mono + q
    dest[19] = (mono + het - q) & 1


@njit(cache=True)
def _events(hits, lo, hi, right, flip, used):
    """Within one matched cut retain each physical peak, carrier and error."""
    count = hi - lo
    used[:count] = False
    for i in range(lo, hi):
        for j in range(count):
            b = right + j
            if used[j] or hits[i, 0] != hits[b, 0] or (hits[i, 2] ^ flip) != hits[b, 2]:
                continue
            if all_equal(hits[i], hits[b], 3, 8):
                used[j] = True
                break
        else:
            return False
    return True


@njit(cache=True)
def all_equal(x, y, start, stop):
    for i in range(start, stop):  # noqa: SIM110 - nopython loops
        if x[i] != y[i]:
            return False
    return True


@njit(cache=True)
def _compare(index, sites, whole, off, cuts, at, hits, left, right):
    """Test exact equality modulo cut, direction and assignment permutations.

    Bijections between equal multisets need no backtracking since compatibility
    here is an equivalence relation. Matched events force hit-bearing cuts
    to map to hit-bearing cuts, so empty cuts can be checked separately.
    """
    answer = np.zeros(len(left), np.uint8)
    capacity = 0
    for a in range(len(whole)):
        capacity = max(capacity, off[a + 1] - off[a])
    max_hits = 0
    for i in range(len(left)):
        max_hits = max(max_hits, at[left[i] + 1] - at[left[i]])
    used = np.empty(max_hits, np.bool_)
    taken = np.empty(capacity, np.bool_)
    edges = np.empty((2, capacity + 1), np.int32)
    side = np.empty((2, capacity, 2, 24), np.int32)
    for i in range(len(left)):
        x, y = left[i], right[i]
        if at[x + 1] - at[x] != at[y + 1] - at[y]:
            continue
        a, b = index[x], index[y]
        na, nb = off[a + 1] - off[a], off[b + 1] - off[b]
        empty = at[x + 1] == at[x]
        if empty and na != nb:
            answer[i] = OBSERVED
            continue
        for which in range(2):
            slot, draw = (x, a) if which == 0 else (y, b)
            j = at[slot]
            for c in range(off[draw], off[draw + 1]):
                local = c - off[draw]
                edges[which, local] = j
                while j < at[slot + 1] and hits[j, 1] == local:
                    j += 1
                for direction in range(2):
                    root = cuts[c, direction]
                    if root >= sites.shape[1]:
                        raise ValueError("cut root outside sites")
                    _side(whole[draw], cuts[c], sites[draw, root], direction, side[which, local, direction])
            if j != at[slot + 1]:
                raise ValueError("unsorted event or cut outside drawing")
            edges[which, off[draw + 1] - off[draw]] = j
        taken[:nb] = False
        for stage in (OBSERVED, FULL):
            if stage == FULL and na != nb:
                break
            valid = True
            for u in range(na):
                lo, hi = edges[0, u], edges[0, u + 1]
                if (hi == lo) != (stage == FULL):
                    continue
                found = False
                for v in range(nb):
                    start = edges[1, v]
                    if taken[v] or hi - lo != edges[1, v + 1] - start:
                        continue
                    for flip in range(2):
                        if (
                            all_equal(side[0, u, 0], side[1, v, flip], 0, 20)
                            and all_equal(side[0, u, 1], side[1, v, flip ^ 1], 0, 20)
                            and _events(hits, lo, hi, start, flip, used)
                        ):
                            found = True
                            taken[v] = True
                            break
                    if found:
                        break
                if not found:
                    valid = False
                    break
            if not valid:
                break
            # At OBSERVED, equality of event totals rules out unmatched
            # nonempty cuts on the right. FULL also requires equal lengths.
            answer[i] = stage
    return answer


def compare(bridge, sites, left, right):
    n, k = bridge.index.shape
    index = bridge.index.reshape(-1)
    require(
        left.shape == right.shape
        and left.ndim == 1
        and left.dtype.kind == right.dtype.kind == "i"
        and np.all((left >= 0) & (right >= 0) & (left < n * k) & (right < n * k))
        and np.all(left // k == right // k)
        and np.all(left != right)
        and np.all(index[left] > 0)
        and np.all(index[right] > 0)
        and sites.shape == (len(bridge.whole), 48, 8),
        "nonphysical or misaligned pairs",
    )
    return _compare(
        index, sites, bridge.whole, bridge.cut_off, bridge.cuts, bridge.hit_off, bridge.hits, left, right
    )


def physical(role):
    if role == "receiver":
        bridge = grade.ion_bridge.load(role)
        source = rel_site_inputs.load(role)
        require(
            source.menu == bridge.menu and np.array_equal(source.index, bridge.index),
            "different physical sites",
        )
        return bridge, source.unique
    require(role == "historical", "invalid role")
    return grade.ion_bridge_live.load(), grade.ion_bridge_live.unique_sites()


def witnesses(bridge, sites, target):
    valid = bridge.index > 0
    words, flags = grade.signatures(bridge, valid)
    same, _ = grade.support(words, flags, valid, target)
    row, col = np.nonzero(same)
    width = valid.shape[1]
    left, right = row * width + target[row], row * width + col
    start = perf_counter()
    result = compare(bridge, sites, left, right)
    digest = dict(
        pair_count=len(result),
        classification=np.bincount(result, minlength=3).tolist(),
        classification_sha=grade.data.sha(result),
        elapsed=perf_counter() - start,
    )
    return left, right, result, flags.reshape(-1)[left], digest


def profile():
    bridge, sites = physical("receiver")
    # Slot zero or first live slot throughout, without labels or score tapes.
    target = (bridge.index > 0).argmax(1)
    return witnesses(bridge, sites, target)[-1]


PINS = {
    "receiver": "ca6ec72c2a79a7ea92e2a54918feb0e2b5da7c9d39d543d8133950da69d013ad",
    "historical": "c671b4c81b5eb86b0ab798b26091c809701c1ac03292116da0d0df5d0db2e9d6",
}


def remaining(scores, left, right, reached, weights):
    """Optimistic exact-arithmetic ranking after removing every non-equivalent rival.

    This is an oracle about fixed strict order, with ties awarded to the
    answer. The production receiver uses a separate floating-point tie band.
    """
    n, width = scores.shape
    require(
        reached.shape == weights.shape == (n,)
        and np.isclose(weights.sum(), 1)
        and (weights >= 0).all()
        and reached[left // width].all(),
        "bad credit axis",
    )
    z = scores.reshape(-1)
    blockers = z[right] > z[left]
    count = np.bincount(left[blockers] // width, minlength=n)
    credit = np.where(reached & (count < 25), 1 / (1 + count), 0)
    return dict(
        blockers=int(blockers.sum()),
        owners=int((count > 0).sum()),
        unpaid=int((count >= 25).sum()),
        tied=int(np.sum(z[left] == z[right])),
        lost=float(weights @ (reached - credit)),
        maximum=float(weights @ credit),
    )


def drift(original, issued, left, right):
    a, b = (x.reshape(-1) for x in (original, issued))
    delta_left = b[left].astype(float) - a[left]
    delta_right = b[right].astype(float) - a[right]
    drift = np.abs(delta_left - delta_right)
    return dict(
        maximum=float(drift.max(initial=0)),
        over_1e_minus_4=int(np.sum(drift > 1e-4)),
        reversed=int(
            np.count_nonzero(
                ((a[left] > a[right]) & (b[left] < b[right])) | ((a[left] < a[right]) & (b[left] > b[right]))
            )
        ),
    )


def inspect(role):
    from scripts.discovery import cleavage_issue

    ref = json.loads(grade.rel_issue._read(grade.ROOT / role / "grade.json", PINS[role], 4 << 20))
    tape = cleavage_issue.load(ref["issue"], ref["fit"], role)
    base = grade.cleavage_base.load(role)
    bridge, sites = physical(role)
    width = bridge.index.shape[1]
    require(
        ref["role"] == role
        and ref["physical"]["bridge"] == bridge.sha256
        and ref["evaluator"] == grade.data.digest(grade.__file__)
        and tape.menu == bridge.menu == ref["menu"] == base.menu
        and base.sha256 == ref["offsets"],
        "different decision or bridge",
    )
    if role == "receiver":
        menu = grade.rel_issue.load_receiver()
        require(menu.sha256 == tape.menu, "different receiver menu")
        target = grade.rel_issue_grade.attach(menu).target
        weights = np.full(len(target), 1 / len(target))
        c3 = np.zeros_like(target, bool)
    else:
        history = grade.live.inputs.load(tape.menu)
        _, target, _, masks, _ = grade.previous.historical_labels(history, history.selected())
        c3 = masks["c3"]
        weights = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    require(grade.data.sha(target) == ref["target"], "different answers")
    left, right, kinds, flags, report = witnesses(bridge, sites, target)
    require(len(left) == ref["rivals"]["same"]["pairs"], "changed rival positions")
    nonempty = (flags & grade.NONEMPTY) != 0
    row = left // width
    ids = bridge.index.reshape(-1)
    cuts = np.diff(bridge.cut_off)[ids]
    report.update(
        grade=PINS[role],
        corpus=role,
        fixed=int(np.sum((ids != 0) & ((cuts <= 1) | (np.diff(bridge.hit_off) == 0)))),
        ceiling=float(weights @ (target < width)),
    )
    for name, selected in (
        ("support", kinds >= DIFFERENT),
        ("observed", kinds >= OBSERVED),
        ("full", kinds == FULL),
    ):
        a, b = left[selected], right[selected]
        report[name] = dict(
            pairs=len(a),
            owners=len(np.unique(row[selected])),
            nonempty=int(np.sum(nonempty[selected])),
            active_owners=len(np.unique(row[selected & nonempty])),
            c3=int(c3[row[selected]].sum()),
            no_cut=int(np.sum(cuts[a] == 0)),
            same_id=int(np.sum(ids[a] == ids[b])),
            transfer=remaining(base.transfer, a, b, target < width, weights),
            joint=remaining(base.joint, a, b, target < width, weights),
        )
    full = kinds == FULL
    report["correction_drift"] = {
        name: drift(
            base.joint if name.endswith("_joint") else base.transfer,
            tape.logits[tape.arms.index(name)],
            left[full],
            right[full],
        )
        for name in ("single", "paired", "paired_joint")
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=PINS)
    args = parser.parse_args()
    with usage.Scope() as scope:
        output = inspect(args.role)
    print(json.dumps(output, allow_nan=False))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
