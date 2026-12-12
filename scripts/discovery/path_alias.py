"""Secondary products that distinguish previously ambiguous measured ions."""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import context_grade as context
from scripts.discovery import event_grade as grade
from scripts.discovery import ion_two_cut
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@njit(cache=True)
def signatures(indices, k1_off, k1_hits, k2_off, k2_hits):
    """Three exact sets for each distinct physical (owner, drawing) comparison."""
    out = np.zeros((len(indices), 3, 3), np.uint32)
    for i in range(len(indices)):
        slot = indices[i]
        for j in range(k1_off[slot], k1_off[slot + 1]):
            peak = k1_hits[j, 0]
            if peak >= 96:
                raise ValueError("invalid first peak")
            out[i, 0, peak // 32] |= np.uint32(1) << (peak % 32)
        for j in range(k2_off[slot], k2_off[slot + 1]):
            peak = k2_hits[j, 0]
            group = 1 + (k2_hits[j, 1] >> 6)
            if peak >= 96 or group > 2:
                raise ValueError("invalid second peak or mode")
            out[i, group, peak // 32] |= np.uint32(1) << (peak % 32)
    return out


def separate(x, y):
    """Distinguish identity of supported peaks from the type of the supporting product."""
    require(
        x.shape == y.shape
        and x.shape[1:] == (3, 3)
        and x.dtype == y.dtype == np.uint32
        and np.array_equal(x[:, 0], y[:, 0]),
        "different first support",
    )
    k1 = x[:, 0]
    a = x[:, 1:] & ~k1[:, None, :]
    b = y[:, 1:] & ~k1[:, None, :]
    chain, ring = (a != b).any(2).T
    left = a[:, 0] | a[:, 1]
    right = b[:, 0] | b[:, 1]
    plus = (left & ~right).any(1)
    minus = (right & ~left).any(1)
    split = plus | minus
    old_channel = (((x[:, 1:] ^ y[:, 1:]) & k1[:, None]) != 0).any((1, 2))
    require(not np.any(split & ~(chain | ring)), "union split without typed difference")
    return dict(
        split=split,
        equal=~split,
        truth_only=plus & ~minus,
        rival_only=minus & ~plus,
        both=plus & minus,
        typed_only=~split & (chain | ring),
        chain=chain,
        ring=ring,
        ring_only=split & ring & ~chain,
        chain_only=split & chain & ~ring,
        old_channel=old_channel,
        any_typed=(x[:, 1:] != y[:, 1:]).any((1, 2)),
    )


def split(pool, first, second):
    positions, where = np.unique(np.stack((pool.left, pool.right)), return_inverse=True)
    ids = where.reshape(2, -1)
    k = len(positions)
    fields = np.zeros((k, 3, 3), np.uint32)
    begin = perf_counter()
    initial = min(k, 4096)
    for sl in (slice(0, initial), slice(initial, k)):
        fields[sl] = signatures(positions[sl], first.hit_off, first.hits, second.off, second.hits)
        if sl.start == 0:
            elapsed = perf_counter() - begin
    masks = separate(fields[ids[0]], fields[ids[1]])
    drawn = first.index.reshape(-1)[positions]
    exposure = second.exposure[drawn].sum(1)
    a, b = exposure[ids]
    masks.update(more=a > b, equal_count=a == b, fewer=a < b)
    return masks, dict(
        positions=k,
        first_block=initial,
        first_s=elapsed,
        total_s=perf_counter() - begin,
        positions_sha=data.sha(positions),
        words_sha=data.sha(fields),
    )


def load(role):
    ref = context.reference(role)
    first, sites = grade.alias.physical(role)
    require(first.sha256 == ref["physical"]["bridge"], "wrong one-cut release")
    if role == "receiver":
        menu = grade.old.rel_issue.load_receiver()
        labels = grade.old.rel_issue_grade.attach(menu)
        require(labels.sha256 == ref["labels"], "wrong supplied owners")
        target = labels.target
        masks = {}
    else:
        history = grade.live.inputs.load(ref["menu"])
        _, target, _, masks, _ = grade.old.previous.historical_labels(history, history.selected())
    require(data.sha(target) == ref["target"], "different labels")
    w = context.witnesses(role, first, sites, target, ref)
    del sites
    second = ion_two_cut.load(role, first)
    require(
        second.bridge == first.sha256 and second.menu == first.menu and second.role == role,
        "wrong two-cut release",
    )
    criteria, performance = split(w, first, second)
    width = first.index.shape[1]
    rows = w.left // width
    whole = first.whole[first.index.reshape(-1)[w.left]]
    oxygen = whole[:, 11] > whole[:, 10]
    nitrogen = whole[:, 10] > whole[:, 11]
    exact = w.masks["exact"]
    groups = dict(
        same=w.masks["same"],
        exact=exact,
        distinct=~exact,
        exact_oxygen=exact & oxygen,
        exact_nitrogen=exact & nitrogen,
        exact_neutral=exact & ~(oxygen | nitrogen),
        exact_more=exact & criteria["more"],
        exact_equal=exact & criteria["equal_count"],
        exact_fewer=exact & criteria["fewer"],
    )
    if role == "historical":
        for key in ("c3", "np250", "v13_C2_np", "v13_C2_nonnp"):
            groups["same_" + key] = masks[key][rows]
            groups["exact_" + key] = exact & masks[key][rows]
    audit = dict(
        role=role,
        bridge=first.sha256,
        second=second.sha256,
        signature=data.sha(np.stack(list(criteria.values()))),
        profile=performance,
        groups={
            k: dict(
                pairs=int(mask.sum()),
                owners=len(np.unique(rows[mask])),
                **{tag: int(hit[mask].sum()) for tag, hit in criteria.items()},
            )
            for k, mask in groups.items()
        },
    )
    return SimpleNamespace(
        left=w.left,
        right=w.right,
        groups=groups,
        criteria=criteria,
        target=target,
        width=width,
        audit=audit,
        menu=first.menu,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope:
        out = load(args.role)
    print(json.dumps(out.audit, allow_nan=False))
    print(usage.process(), scope.report())
