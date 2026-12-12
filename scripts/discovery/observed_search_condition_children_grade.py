"""FIT-only outcome join for fixed raw parent, precursor and graph orders."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import novel_full_supervision as supervision
from scripts.discovery import observed_search_condition_children as trial
from scripts.discovery import rel_bank_issue, round_grade
from scripts.discovery.refit_model_data import digest, require, sha

PINS = {
    "sample": "4ca6cc3ab9780f9c0444b1c94ab835b1656b24e219800159b04e7aa489a30af0",
    "remaining": "fc446b22de75b529c562cab0d2bef2f381832cb31ae3417e6f94550b34baabb4",
}
EDGES = "d43b553a17ee4c6d32dcc921f5ab9efaf9a5e2a61471c600c25eaca9a6a1ebe5"
LEVELS = (1, 8, 25, 128)
CONTRASTS = ((3, 0), (9, 3), (11, 9), (10, 9))
ORDERS = tuple("formula_" + s for s in trial.GEOMETRY) + tuple(
    f"{layer}_{prior}" for layer in trial.vote.OBJECTS for prior in trial.vote.PRIOR
)


def first(slots, correct, truth=None):
    """First contact in signed order, with -1 as padding and zero denoting missed."""
    require((slots >= -1).all() and (slots < len(correct)).all(), "invalid choice address")
    values = correct[slots.clip(min=0)]
    if truth is not None:
        require(len(truth) == len(slots), "unpaired answer array")
        values = values == truth.reshape(len(slots), *([1] * (slots.ndim - 1)))
    hits = (slots >= 0) & values
    return np.where(hits.any(-1), hits.argmax(-1) + 1, 0).astype(np.int16)


def physical(t, truth, n, block=65536):
    """The same legal list can be shared by several receivers or questions."""
    reached = np.zeros(n, bool)
    for a in range(0, len(t.row), block):
        segment = slice(a, a + block)
        size = t.length[segment]
        spans = np.r_[0, size.cumsum()]
        rows = np.repeat(np.arange(a, a + len(size)), size)
        offset = np.repeat(t.start[segment] - spans[:-1], size) + np.arange(spans[-1])
        wins = rows[t.digest[offset] == truth[t.owner[rows]]]
        reached[t.row[wins]] = True
    return reached


def observed(x, h):
    """Verify exhaustive disjoint issuance before touching FIT contacts."""
    stages = []
    active = np.zeros(len(h["owner"]), bool)
    for stage, pin in PINS.items():
        doc, y = trial.read(pin, stage)
        rows = trial.select(x["who"], stage)
        require(
            np.array_equal(y["source"], rows)
            and np.array_equal(y["who"], x["who"][rows])
            and doc["owners"] == sha(x["who"]),
            "wrong owner release",
        )
        for field, owners in (("positions", x["owner"]), ("sponsors", h["owner"])):
            counts = np.diff(trial.offsets(x["who"], owners))
            ids = y[field]
            require(
                np.array_equal(owners[ids], np.repeat(y["who"], counts[rows])) and (np.diff(ids) > 0).all(),
                "shifted physical sequence",
            )
        active[y["sponsors"]] = y["active"]
        stages.append(y)
    for axis, size in (("source", len(x["who"])), ("positions", len(x["owner"])), ("sponsors", len(active))):
        require(sum(len(y[axis]) for y in stages) == size, "incomplete issue")
    return stages, active


def graph_data(h, truth, active):
    schedules = trial.schedule
    t = schedules.identity.release.load(schedules.PRODUCTS)
    _, mapping = schedules.identity.load(schedules.IDENTITY)
    require(
        np.array_equal(t.digest, mapping["digest"][mapping["index"]])
        and np.array_equal(t.owner, h["owner"][t.row])
        and np.array_equal(t.shift, h["shift"][t.row])
        and np.array_equal(t.sid, h["sid"][t.row])
        and np.array_equal(np.flatnonzero(active), np.unique(t.row[t.length > 0])),
        "changed donor or child observations",
    )
    child = mapping["digest"]
    del mapping
    return child, physical(t, truth, len(active))


def ranks(x, stages, truth, formulas, donors, child):
    n = len(x["who"])
    orders = np.zeros((n, len(ORDERS), len(trial.vote.LAWS)), np.int16)
    within = np.zeros((len(x["owner"]), len(trial.vote.OBJECTS)), np.int16)
    for y in stages:
        rows, slots = y["source"], y["positions"]
        orders[rows, :3] = first(y["targets"], formulas)
        for j, key in enumerate(trial.vote.OBJECTS):
            args = (donors, None) if key == "parent" else (child, truth[y["who"]])
            orders[rows, 3 + 2 * j : 5 + 2 * j] = first(y["selected"][:, j], *args)
            args = (donors, None) if key == "parent" else (child, truth[x["owner"][slots]])
            within[slots, j] = first(y["within"][:, j], *args)
    require(not (within[~formulas] > 0).any(), "graph vote crossed elemental composition")
    ceiling = np.zeros((len(truth), within.shape[1]), np.int16)
    ceiling[x["owner"][formulas]] = within[formulas]
    return orders, ceiling[x["who"]]


def outcomes(ranks):
    hit = (ranks[..., None] > 0) & (ranks[..., None] <= np.array(LEVELS))
    rr = np.where(hit[..., 2], 1.0 / ranks.clip(min=1), 0.0)
    return np.concatenate((hit, rr[..., None]), axis=-1)


def report(family, orders, oracle, support, masks):
    values = outcomes(orders)
    output = {}
    for name, mixed in masks.items():
        s = values[mixed]
        old = oracle[mixed]
        record = dict(
            n=len(s),
            families=len(np.unique(family[mixed])),
            hits=s[..., :4].sum(0, dtype=np.int64).tolist(),
            rr=s[..., 4].mean(0).tolist(),
            ceilings=[np.sum((old > 0) & (old <= k), axis=0).tolist() for k in (1, 8)],
            support={k: int(a[mixed].sum()) for k, a in support.items()},
        )
        changes = np.stack([s[:, :, a] - s[:, :, b] for a, b in CONTRASTS], axis=1)
        record.update(
            delta=changes.mean(0).tolist(),
            won=(changes > 0).sum(0).tolist(),
            lost=(changes < 0).sum(0).tolist(),
        )
        if name in ("unindexed", "synthetic"):
            _, ci = round_grade.intervals(
                family[mixed], changes.reshape(len(s), len(CONTRASTS), -1), draws=8192
            )
            record["sim95"] = ci.reshape(*changes.shape[1:], 2).tolist()
        output[name] = record
    return output


def audit():
    inputs = trial.pricing.inputs
    x = trial.pricing.load(trial.TARGET)
    _, h = inputs.offers.load(inputs.SOURCE)
    inputs.validate(h, x)
    stages, active = observed(x, h)
    print("locked", len(x["who"]), len(h["sid"]), int(active.sum()), usage.process(), flush=True)
    _, rows, _, y, _ = trial.schedule.prior.base.novel.labels()
    owners, vectors = rel_bank_issue._fit_formula()
    who = x["who"]
    require(
        np.array_equal(inputs.stream.fit_routes.owners(), owners) and np.array_equal(y.folds[who], h["fold"]),
        "other FIT universe",
    )
    store = trial.schedule.identity.digests.DigestStore()
    store.check()
    truth = store.identity[rows]
    target = (vectors[x["owner"]] == x["formula"]).all(1)
    require(np.unique(x["owner"][target]).size == target.sum(), "nonunique target")
    _, contact = supervision.load(EDGES)
    _, s = supervision.source.load(supervision.EDGES)
    where = np.searchsorted(s["source"], who)
    require(np.array_equal(s["source"][where], who), "unrecognized exposure")
    labels = contact["labels"]
    child, legal = graph_data(h, truth, active)
    agreement = dict(
        physical=int(legal.sum()),
        certificates=int(labels.sum()),
        overlap=int((legal & labels).sum()),
        active_certificates=int((active & labels).sum()),
        off_chemistry=int((~target[h["target"]] & legal).sum()),
    )
    print("support", agreement, usage.process(), flush=True)
    require(not agreement["off_chemistry"] and not (legal & ~active).any(), "wrong chemical answer")
    orders, ceiling = ranks(x, stages, truth, target, legal, child)
    unlisted = ~y.indexed[who]
    controls = ((s["public"][:, 0] > 0) | s["h"])[where]
    possible = s["full"][where, 0] > 0
    exact = np.isin(who, h["owner"][legal])
    support = dict(
        prior=controls,
        possible=possible,
        target=np.isin(who, x["owner"][target]),
        active_target=np.isin(who, h["owner"][active & target[h["target"]]]),
        certified=np.isin(who, h["owner"][labels]),
        emitted=exact,
    )
    masks = dict(
        unindexed=unlisted,
        synthetic=~unlisted,
        matched=np.isin(who, s["matched"][:, 0]),
        unindexed_possible=unlisted & possible,
        synthetic_possible=~unlisted & possible,
        unindexed_issued=unlisted & exact,
        synthetic_issued=~unlisted & exact,
        unindexed_extra=unlisted & ~controls,
        synthetic_extra=~unlisted & ~controls,
    )
    require(
        (unlisted.sum(), (~unlisted).sum(), (unlisted & possible).sum()) == (1790, 1539, 672)
        and not ((orders[:, 3:] > 0) & ~exact[:, None, None]).any(),
        "changed outcome frame",
    )
    results = report(y.family[who], orders, ceiling, support, masks)
    return dict(
        pins=PINS,
        contacts=EDGES,
        offers=inputs.SOURCE,
        weights=trial.TARGET,
        levels=list(LEVELS),
        schemes=ORDERS,
        within=trial.vote.OBJECTS,
        laws=trial.vote.LAWS,
        contrasts=CONTRASTS,
        agreement=agreement,
        results=results,
        code=digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = audit()
        doc.update(usage=usage.process(), scope=scope.report())
    path = trial.ROOT / "child_grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["usage"], doc["scope"])
