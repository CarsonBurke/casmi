"""Per-owner upper envelope over the whole source simplex under fixed isomer schedules."""

import sys

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inventory_grade as grade
from scripts.discovery.refit_model_data import digest, require

issue = grade.issue
model = issue.model
ROOT = issue.ROOT
PIN = "573fcddd3ec174df0c69bed4ed71a96558872d44275d868a1075372251bf11bf"
PRICES = ("base", "conditional", "double", "absolute", "unbounded")


def earliest(z, vertices, index):
    """Indices in the original schedule; return optimistic ranks within this group."""
    gap = z - z[index]
    # A tie in adjusted prices preserves the original position.
    ahead = (gap > 0) | ((gap == 0) & (np.arange(len(z)) < index))
    relative = vertices - vertices[index]
    return (ahead & np.all(relative >= 0, axis=1)).sum(), relative.min(1)


def bound(z, conditional, absolute, index):
    unavoidable, diff = earliest(z, conditional, index)
    _, direct = earliest(z, absolute, index)
    base = z - z[index]
    return np.array(
        [
            index,
            ((base + 0.5 * diff) > 1e-12).sum(),
            ((base + diff) > 1e-12).sum(),
            ((base + 0.5 * direct) > 1e-12).sum(),
            unavoidable,
        ],
        dtype=np.int64,
    )


def fixture():
    v = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.5]])
    z = np.array([2.0, 1.0, 0.0])
    b = bound(z, v, v, 1)
    require(b.tolist() == [1, 1, 0, 1, 0], "vertex relaxation")
    for p in np.linspace(0, 1, 11):
        adjustment = np.log(np.exp(v) @ np.array([p, 1 - p]))
        for j, slope in enumerate((0, 0.5, 1, 0.5, 100)):
            val = z + slope * adjustment
            require(np.count_nonzero(val > val[1]) >= b[j], "invalid envelope")


def roster(name, slots):
    replay = grade.replay
    if name == "w1":
        ids, *_ = issue.raw.archive.axes()
        owners = replay.v13_scalar_audit.align(ids)
        keys = slots["mk"].to_numpy()
    else:
        _, owners, _ = replay.v13_ko_rank_inputs.acquire(name, corrected=True)
        owners = owners.sort("qid")
        keys = np.char.decode(replay.MetricKeys().keys(slots["smiles"], require_cached=True), "ascii")
    labels = owners.select("qid", "truth_key").with_row_index("owner")
    lookup = slots.select("qid").join(labels, on="qid", how="left", validate="m:1", maintain_order="left")
    y = lookup["owner"].to_numpy()
    match = keys == lookup["truth_key"].to_numpy()
    n = len(owners)
    duplicate = np.zeros(n, np.int64)
    if name != "w1":
        unique = pl.DataFrame(dict(owner=y, key=keys)).unique()
        duplicate = np.bincount(y, minlength=n) - np.bincount(unique["owner"].to_numpy(), minlength=n)
    return y, match, duplicate


def main(name, scope):
    fixture()
    doc = model.read_receipt(ROOT / "issue.json", PIN)
    x = issue.io.load(ROOT / (name + ".npz"), doc["issues"][name]["payload"])
    replay = grade.replay
    prices = replay.issue.read(name, grade.old.GENERATION, grade.old.REPLAY)
    slots, z, outcome, _, masks, member = replay.panel(name, prices)
    require(
        issue.raw.binding(slots) == doc["issues"][name]["axis"] and not (x.active & ~member).any(),
        "wrong menu",
    )
    base = outcome(z)
    who, match, extra = roster(name, slots)
    pos = replay.source_positions(slots, z, x.active)
    n = len(base)
    offset = np.full(n, len(z), np.int64)
    np.minimum.at(offset, who, pos.rank)
    groups = np.r_[0, np.bincount(pos.group).cumsum()]
    frame, live, _ = model.inventory()
    words = frame["ik14"].to_numpy().astype("S14")
    keep = (
        ~np.isin(words, grade.old.issue.mask(issue.raw.index()))
        if name == "w1"
        else np.ones(len(words), bool)
    )
    d = model.frequencies(live[keep], frame["synonyms"].to_numpy()[keep] >= 20)
    weights = np.full(d.shape[1], 0.5 / (0.5 * d.shape[1] + 2.25))
    keys = words[keep]
    order = keys.argsort()
    ix = order[np.searchsorted(keys[order], pos.key).clip(max=len(keys) - 1)]
    ix[(pos.key != keys[ix]) | ~x.active] = -1
    active = d.shape[0]
    d = np.vstack((d, np.zeros(d.shape[1])))
    rank = np.full((n, len(PRICES)), len(z) + 1, np.int64)
    for anchor in np.flatnonzero(match):
        i = who[anchor]
        gid = pos.group[anchor]
        rows = pos.original[groups[gid] : groups[gid + 1]]
        index = np.flatnonzero(rows == anchor).item()
        vertex = d[ix[rows]] * active
        absolute = np.log1p(np.column_stack([vertex, np.zeros(len(rows))]))
        conditional = absolute - np.log1p(vertex @ weights)[:, None]
        bound_pos = bound(z[rows], conditional, absolute, index)
        ranks = pos.rank[rows[bound_pos]] - offset[i] + 1
        rank[i] = np.minimum(rank[i], ranks)

    def credit(rank):
        return np.where(rank <= 25, 1.0 / rank, 0.0)

    raw = credit(rank)
    upper = credit(np.maximum(1, rank - extra[:, None]))
    require((upper >= base[:, None]).all() and (raw[:, 0] <= base).all(), "upper bound missed true baseline")
    for j, arm in enumerate(PRICES[1:4], start=1):
        measured = outcome(pos.adjust(getattr(x, arm), 1.0))
        require((upper[:, j] >= measured).all(), "upper bound misses measured arm")
    w = np.full(n, 1.0 / n)
    if name == "w1":
        w = np.where(masks["c3"], 0.15 / 238, 0.85 / 607)
        require(np.array_equal(raw[:, 0], base), "different W1")
    report = dict(
        reference=float(w @ base),
        duplicates=int(extra.sum()),
        owners=int((extra > 0).sum()),
        raw=(w @ raw).tolist(),
        upper=(w @ upper).tolist(),
        gain=(w @ (upper - base[:, None])).tolist(),
    )
    print(name, report, flush=True)
    issue.io.publish(
        ROOT / (name + "_bound.json"),
        scope,
        program=digest(__file__),
        parent=PIN,
        prices=PRICES,
        report=report,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(sys.argv[1], scope)
