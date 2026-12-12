"""Trace raw ancestry responses on equal measured primary, chain and ring membership."""

from __future__ import annotations

import argparse
import json

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fragment_lineage as tree
from scripts.discovery import fragment_lineage_table as table
from scripts.discovery import observed_anchor_grade as protocol
from scripts.discovery import observed_conditional_cleavage_grade as factor
from scripts.discovery import observed_cooperative_cleavage_grade as parent
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_internal_loss_grade as support
from scripts.discovery import observed_matched_grade as grade
from scripts.discovery import observed_product_event as products
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "fragment_lineage_issue"
FIT = "4c4b4c5bfc7f0955edd986012778908be9949a252795e30c3e452515f1ce62bb"
REFERENCE = {
    "history": "1fdea6d0ca595aabd7ea19fbf2902b15d403c3a39efab7db7888081f659ef9fc",
    "prospective": "04dcfb01dcd282ac51d7ac726a15d1e595db525d4e7cbe73f43c392cab60be92",
}
ANCHORS = (
    grade.Anchor(parent.TRIAL, parent.FIT, parent.PIN, ("geometry", "like", "factor")),
    grade.Anchor(factor.TRIAL, factor.FIT, factor.PIN, ("factor",)),
)
ARMS = ("lineage", "geometry", "like", "factor", "one_step", "exchangeable", "erased")
PAIRS = tuple(("lineage", k) for k in ARMS[1:])


@njit(cache=True)
def separated(off, hits):
    """Two disjoint pathways may reach one measured peak. Preserve both bits."""
    if off[0] != 0 or off[-1] != len(hits):
        raise ValueError("changed secondary count")
    words = np.zeros((2, 3, len(off) - 1), np.uint32)
    for slot in range(len(off) - 1):
        if off[slot] > off[slot + 1] or off[slot + 1] > len(hits):
            raise ValueError("changed secondary offset")
        for j in range(off[slot], off[slot + 1]):
            peak = hits[j, 0]
            if peak >= 96 or peak < 0:
                raise ValueError("invalid secondary peak")
            ring = (hits[j, 1] >> 6) & 1
            words[ring, peak // 32, slot] |= np.uint32(1) << (peak % 32)
    return words


@njit(cache=True)
def signatures(selected, step, starts, pairs, off, first, extra, second_hits):
    """Translate the two local hit streams independently and check each shared address."""
    if step <= 0 or len(selected) % step or len(starts) != len(selected) // step + 1:
        raise ValueError("invalid segment sizes")
    if starts[0] != 0 or starts[-1] != len(pairs) or len(off) != len(selected) + 1 or len(extra) != len(off):
        raise ValueError("invalid edge axes")
    width = int(selected.max()) + 1
    signature = np.zeros((width, 4, tree.WORDS), np.uint64)
    # Edges are grouped by assignment tile. Check both endpoints' physical
    # owner and candidate before treating either peak as a witness.
    for block in range(len(starts) - 1):
        start = block * step
        end = start + step
        if selected[start:end].max() < 0:
            continue
        primary = off[end] - off[start]
        total = primary + extra[end] - extra[start]
        if total > 65536 or starts[block] > starts[block + 1] or starts[block + 1] > len(pairs):
            raise ValueError("invalid ancestry offsets")
        slot = start
        for j in range(starts[block], starts[block + 1]):
            a = int(pairs[j, 0])
            b = int(pairs[j, 1])
            if a >= total or b >= total:
                raise ValueError("ancestry address outside tile")
            # The issuer emits the pairs of each offer contiguously. As a
            # result only one monotonic scan of offer boundaries is needed.
            if a < primary:
                pa = off[start] + a
                while slot < end and off[slot + 1] <= pa:
                    slot += 1
            else:
                pa = extra[start] + a - primary
                while slot < end and extra[slot + 1] <= pa:
                    slot += 1
            if slot >= end:
                raise ValueError("no parent assignment")
            cell = selected[slot]
            if cell < 0:
                continue
            peak = 0
            kind = 0
            for z in (a, b):
                peak *= tree.PEAKS
                kind *= 2
                if z < primary:
                    t = off[start] + z
                    if t < off[slot] or t >= off[slot + 1]:
                        raise ValueError("different primary candidate")
                    peak += first[t, 0]
                else:
                    t = extra[start] + z - primary
                    if t < extra[slot] or t >= extra[slot + 1] or second_hits[t, 1] & 64:
                        raise ValueError("different chain candidate")
                    peak += second_hits[t, 0]
                    kind += 1
            if peak >= tree.PEAKS**2:
                raise ValueError("bad peak pair")
            signature[cell, kind, peak >> 6] |= np.uint64(1) << np.uint64(peak & 63)
    return signature


def directed(v, k2, truth, other):
    """Use the signed ancestry projection. No local rematching or structural derivation."""
    root, pin, doc = table.receipt(v.role, "products")
    step = doc["step"]
    source = doc["binding"]["source"]
    require(
        v.menu == source["menu"]
        and v.sha256 == source["bridges"]
        and list(v.index.shape) == doc["shape"]
        and 0 < step <= v.index.shape[1]
        and v.index.shape[1] % step == 0
        and len(v.hits) == doc["primary"]
        and len(k2.hits) == doc["secondary"],
        "different lineage geometry",
    )
    spec = dict(offset=("<i4", (v.index.size // step + 1,)), pairs=("<u2", (doc["edges"], 2)))
    offset, pairs = table.path_archive._columns("lineage", root, spec, doc["files"])
    ids, back = np.unique(np.r_[truth, other], return_inverse=True)
    selected = np.full(v.index.size, -1, np.int32)
    inverse = products.resolve.inverse(v, 0).ravel()[ids]
    require(
        (inverse >= 0).all() and np.array_equal(v.position.ravel()[inverse], ids), "wrong virtual positions"
    )
    selected[inverse] = np.arange(len(ids))
    words = signatures(selected, step, offset.read()[0], pairs.read()[0], v.hit_off, v.hits, k2.off, k2.hits)
    require(len(words) == len(ids), "missing selected ancestry")
    a, b = back.reshape(2, -1)
    differences = (words[a] != words[b]).any(2)
    return pin, differences, words[a].any((1, 2)), words[b].any((1, 2))


def subsets(menu, target, first, split):
    n, k = menu.sid.shape
    require(
        first.shape == (3, n, k) and split.shape == (2, 3, n, k), "different primary or secondary support"
    )
    row, slot = np.arange(n), np.minimum(target, k - 1)
    rival = (
        (target < k)[:, None]
        & (menu.sid >= 0)
        & (menu.groups == menu.groups[row, slot, None])
        & (np.arange(k) != slot[:, None])
    )

    def equal(words):
        return (words == words[:, row, slot, None]).all(0)

    k1 = rival & equal(first)
    both = k1 & equal(split[0] | split[1])
    same = both & equal(split[0]) & equal(split[1])
    nonempty = (first | split[0] | split[1]).any(0)
    return dict(
        different_k1=rival & ~k1,
        same_k1_different_k2=k1 & ~both,
        both=both,
        chain_ring_different=both & ~same,
        empty=same & ~nonempty,
        matched=same & nonempty,
    )


def compare(mask, menu, scores, slot, rows):
    r, c = np.nonzero(mask)
    owner, count = np.unique(r, return_counts=True)
    if not len(owner):
        return dict(owners=0, pairs=0)

    def gap(x):
        return x[r, slot[r]] - x[r, c]

    base = gap(menu.scores)
    result = dict(owners=len(owner), pairs=len(r))
    for name, offset in (("posterior", 0), ("physical", base)):
        price = {k: grade.rivals.preference(gap(scores[k]) - offset) for k in ARMS}
        stats = {}
        for k, v in price.items():
            scores_by_owner = np.bincount(r, v, minlength=len(slot))[owner] / count
            stats[k] = dict(
                preference=float(scores_by_owner.mean()),
                ties=int((v == 0.5).sum()),
                lineage_wins=int(((v == 0) & (price["lineage"] == 1)).sum()),
                lineage_losses=int(((v == 1) & (price["lineage"] == 0)).sum()),
            )
        result[name] = stats
    result["first"] = {
        k: dict(
            rescues=int(np.sum((rows[k]["top"][r] == c) & (rows["lineage"]["top"][r] == slot[r]))),
            losses=int(np.sum((rows[k]["top"][r] == slot[r]) & (rows["lineage"]["top"][r] == c))),
        )
        for k in ARMS[1:]
    }
    return result


def extra(role, menus, values, slot, rows, losses, owner):
    policy = "products"
    m = menus[policy]
    target = slot[policy]
    q = products.resolve
    order, src = products.event.products.menus()
    require(
        src["reports"][role]["owners"] == owner and products.axes(order[role][policy]) == products.axes(m),
        "different restored positions",
    )
    v = products.project(
        role, order[role], owner, q.ext.load(q.products.EXTENDED)[0][role], q.products.load(q.PIN)[0][role]
    )
    k2 = second.load(role, policy, v)
    primary = support.restore_words(v, v.hit_off, v.hits)
    secondary = v.restore(separated(k2.off, k2.hits).reshape(2, 3, *v.index.shape))
    masks = subsets(m, target, primary, secondary)
    r, c = np.nonzero(masks["matched"])
    pin, different, yes, no = directed(v, k2, r * m.sid.shape[1] + target[r], r * m.sid.shape[1] + c)
    for key, keep in (
        ("edge_difference", different.any(1)),
        ("same_supported_edges", ~different.any(1) & yes & no),
        ("neither_edges", ~yes & ~no),
        ("answer_edges_only", yes & ~no),
        ("rival_edges_only", no & ~yes),
        *((k, different[:, j]) for j, k in enumerate(tree.CLASSES)),
    ):
        mask = np.zeros_like(masks["both"])
        mask[r[keep], c[keep]] = True
        masks[key] = mask
    require(
        np.array_equal(
            masks["matched"],
            masks["edge_difference"] | masks["same_supported_edges"] | masks["neither_edges"],
        ),
        "incomplete adjacency partition",
    )
    result = {k: compare(mask, m, values[policy], target, rows[policy]) for k, mask in masks.items()}
    ref = json.loads((event.ROOT / parent.TRIAL / f"{role}_grade.json").read_bytes())["extra"]
    for k, control in ref.items():
        require(
            all(result[k][x] == control[x] for x in ("owners", "pairs"))
            and all(
                abs(result[k][term][arm]["preference"] - control["preference"][term][arm]) < 1e-12
                for term in ("physical", "posterior")
                for arm in ANCHORS[0].arms
            ),
            "changed support controls",
        )
    return dict(pin=pin, groups=result)


def assess(run, role, pin):
    require(run.name == TRIAL, "different trial")
    doc = protocol.assess(
        run,
        role,
        FIT,
        pin,
        ARMS,
        PAIRS,
        ANCHORS,
        REFERENCE,
        extra=extra,
        dependencies=(parent, factor, products, support, second, table, tree),
    )
    require(len(doc["contrasts"]) == 14, "missing comparisons")
    doc["grader"] = data.digest(__file__)
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=event.ROLES)
    cli.add_argument("pin")
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.role, args.pin)
    output.report(run, FIT, args.pin, args.role, result, scope)
    for policy in ("products", "full"):
        print(result["contrasts"][f"{policy}.lineage - {policy}.geometry"])
