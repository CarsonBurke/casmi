"""Aggregate post-issue grade with metric identity confirmation."""

import json

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from scripts.discovery import atom_menu_inputs
from scripts.discovery import rel_completion_raw_ceiling as prior
from scripts.discovery import rel_completion_raw_shift_grade as labels
from scripts.discovery import series_products as products
from scripts.discovery import v13_scalar_audit as w1

io = products.io
ROOT = products.ROOT
PIN = "27b4a41837ca7c43f15d5fa901e5835e96ebc4402a7bf2c9f4a365c8f95e0554"


def load():
    receipt = json.loads(checked(ROOT / "products.json", PIN).read_bytes())
    io.require(
        receipt["offers"] == products.PIN
        and receipt["program"] == io.digest(products.__file__)
        and receipt["arms"] == list(products.ARMS),
        "foreign bank",
    )
    offers, doc = products.offers()
    x = io.load(ROOT / "products.npz", receipt["payload"])
    prices = np.stack([getattr(offers, k + "_score") for k in products.ARMS])
    io.require(
        np.array_equal(x.idx >= 0, prices > 0)
        and receipt["axes"] == doc["axes"]
        and np.isfinite(prices).all(),
        "mixed exposures",
    )
    return x, prices, receipt["axes"]


def reduce(idx, price):
    valid = idx >= 0
    arm, q, j = np.nonzero(valid)
    slots = idx[valid]
    axis = arm * idx.shape[1] + q
    sort = np.lexsort((slots, axis))
    cuts = np.flatnonzero(np.r_[True, (np.diff(axis[sort]) != 0) | (np.diff(slots[sort]) != 0)])
    pos = sort[cuts]
    prob = price[valid][sort]
    return (
        axis[pos],
        slots[pos],
        np.maximum.reduceat(prob, cuts),
        np.add.reduceat(prob, cuts),
        np.diff(np.r_[cuts, len(axis)]),
    )


def ranks(axis, slot, hit, value, n):
    order = np.lexsort((slot, -value, axis))
    off = np.r_[0, np.bincount(axis, minlength=n).cumsum()]
    rank = np.full(n, np.inf)
    selected = hit[order]
    np.minimum.at(rank, axis[order][selected], np.flatnonzero(selected) - off[axis[order][selected]] + 1)
    return rank


def controls(truth):
    owners, rows, _, loc, _ = atom_menu_inputs.literal(("mk",))
    panel = w1.align(owners)
    io.require(np.array_equal(truth, panel["truth_key"].to_numpy().astype("S14")), "W1 mismatch")
    hit = rows["mk"].to_numpy().astype("S14") == truth[loc[0]]
    covered = np.bincount(loc[0][hit], minlength=len(owners))
    io.require(covered.sum() == 792 and covered.max() == 1, "different incumbent")
    c = w1.cells(panel)
    return dict(
        np=c["C3_np"],
        enveda=c["C3_e180"],
        residual=c["c3"] & (covered == 0),
        residual_all=covered == 0,
        listed=~c["c3"],
    )


def run(scope):
    x, prices, axes = load()
    axis, slot, peak, total, count = reduce(x.idx, prices)
    sk = export.skeletons(x.raw, x.off)
    historical = prior.read()
    words = []
    target = []
    masks = {}
    groups = []
    for role in io.ROLES:
        raw = products.issue.inputs.raw(role)
        io.require(axes[role] == raw.sha256, "axes mismatch")
        family, keys, known, _, skeleton = labels.receivers(role)
        words.append(keys)
        target.append(skeleton)
        groups.append(family)
        if role == "history":
            masks[role] = controls(keys)
        else:
            u = historical["prospective_subset_unindexed"]
            masks[role] = dict(unindexed=u, unknown=u & (known < 0), listed=~u)
        masks[role]["all"] = np.ones(len(keys), bool)
        masks[role]["beyond39020"] = ~historical[role + "_any_offer"] & (
            masks[role]["np"] | masks[role]["enveda"] if role == "history" else u
        )
    truth = np.concatenate(words)
    skeleton = np.concatenate(target)
    owner = axis % len(truth)
    screen = (sk[slot] == 0) | (sk[slot] == skeleton[owner])
    ids, back = np.unique(slot[screen], return_inverse=True)
    print("axis,slots,screened", len(truth), len(axis), len(ids), flush=True)
    spell = export.literals(x.raw, x.off, ids, grant())
    keys = chem.metric_keys([s or None for s in spell], workers=grant())
    hit = np.zeros(len(axis), bool)
    hit[screen] = keys[back.ravel()] == truth[owner[screen]]
    result = {}
    for rule, value in (("max", peak), ("sum", total), ("count", count + peak / (1 + peak))):
        rank = ranks(axis, slot, hit, value, 2 * len(truth)).reshape(2, -1)
        pos = 0
        for role, g in zip(io.ROLES, groups, strict=True):
            for name, mask in masks[role].items():
                v = rank[:, pos : pos + len(g)][:, mask]
                credit = np.where(v <= 25, 1 / v, 0.0)
                diff = credit[1] - credit[0]
                _, fam = np.unique(g[mask], return_inverse=True)
                se = (
                    float(np.linalg.norm(np.bincount(fam.ravel(), weights=diff - diff.mean())) / len(diff))
                    if len(diff)
                    else 0.0
                )
                result[role + "_" + name + "_" + rule] = dict(
                    n=int(mask.sum()),
                    rr=credit.mean(1).tolist(),
                    delta=float(diff.mean()),
                    family_se=se,
                    more=int((diff > 0).sum()),
                    less=int((diff < 0).sum()),
                    first=(v == 1).sum(1).tolist(),
                    paid=(v <= 25).sum(1).tolist(),
                    k128=(v <= 128).sum(1).tolist(),
                    any=np.isfinite(v).sum(1).tolist(),
                    new=int((~np.isfinite(v[0]) & np.isfinite(v[1])).sum()),
                )
            pos += len(g)
    io.publish(
        ROOT / "grade.json",
        scope,
        bank=PIN,
        program=io.digest(__file__),
        controls=prior.GRADE,
        metrics=result,
        arms=list(products.ARMS),
        slots=len(axis),
        screened=len(ids),
        matches=int(hit.sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
