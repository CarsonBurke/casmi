"""Close candidate-only measurements, then assign exact FIT answers in separate side files."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_placement_price as issue
from scripts.discovery.refit_model_data import require

prep = issue.prep
ROOT = prep.base.ROOT / "target"
PINS = {
    "profile": "a8e093113de247c496d54b76faf3ad3c35568990140dc229e3b4b713111d39f5",
    "remaining": "710a80189591e70655c52572bbfe5230290afd3e75814ba2cf103224c0a898e5",
}
REMAINING = "63483985d41c205f4e120825b2e1be91e6d5540a5150b15b718d3eebd1a3b521"
WIDTH = 6 + prep.law.CHEMISTRY + prep.base.ions.WIDTH
BLOCKS = tuple((fold, side) for fold in range(1, 5) for side in range(2))


def binding():
    return dict(
        producer=grammar.digest(__file__),
        price=issue.binding(),
        prices=PINS,
        descriptors=REMAINING,
        kind="fit-only",
        allow_promotion=False,
        allow_evaluation=False,
        shape=["native", "channels5", "chemistry24", "cut2", "ions12", "paired12"],
        held_ids=[list(k) for k in BLOCKS],
    )


def prices(plan):
    total = len(plan["rows"])
    out = np.full((total, 6), np.nan, dtype="<f4")
    query = None
    for k, pin in PINS.items():
        meta = issue.read(k, pin)
        previous = None if k == "profile" else PINS["profile"]
        require(
            meta["previous"] == previous
            and meta["observations"] == (issue.PROFILE if previous is None else REMAINING)
            and (query is None or meta["queries"] == query)
            and meta["owners"] == grammar.sha(np.unique(plan["owners"])),
            "changed price ancestry",
        )
        query = meta["queries"]
        with np.load(checked(issue.ROOT / k / "costs.npz", meta["sha"]), allow_pickle=False) as f:
            ix = f["position"]
            require(
                len(ix) == meta["output"]
                and (ix >= 0).all()
                and (ix < total).all()
                and np.isnan(out[ix, 0]).all()
                and ((plan["rows"][ix] < prep.PROFILE) == (previous is None)).all(),
                "misrouted price",
            )
            out[ix] = f["scores"]
    require(np.isfinite(out).all(), "unpriced placement")
    return out


def mapping(piece):
    jobs = np.repeat(np.arange(len(piece["jobs"])), np.diff(piece["ptr"]))
    counts = piece["counts"][:, 3]
    a = np.r_[0, counts.cumsum()]
    b = np.r_[0, counts[jobs].cumsum()]
    ix = (np.repeat(a[jobs] - b[:-1], counts[jobs]) + np.arange(b[-1])).astype(np.int32)
    require(
        len(ix) == len(piece["spectrum"]) and len(jobs) == len(piece["owners"]),
        "placement seat drift",
    )
    return jobs, counts[jobs], ix


def addresses(ptr, select):
    """Concatenate whole selected lists. Keep every member in its original order."""
    rows = np.flatnonzero(select)
    counts = np.diff(ptr)[rows]
    return np.repeat(ptr[rows] - np.r_[0, counts.cumsum()[:-1]], counts) + np.arange(counts.sum())


def targets(sids, keys, owners, ptr, graph, plan):
    require((np.diff(ptr) > 0).all(), "empty issued list")
    context = np.repeat(np.arange(len(owners)), np.diff(ptr))
    hit = np.flatnonzero(keys == sids[owners[context]])
    question = context[hit]
    require((np.diff(question) > 0).all(), "duplicate contact within legal risk set")
    ok = prep.validate(graph, plan["recipe"], plan["rows"][hit], plan["truth"][owners[question]], True)
    require(ok.all(), "a digest match did not verify as a physical answer")
    out = np.full(len(owners), -1, np.int32)
    out[question] = hit - ptr[question]
    return out


def context(plan, items):
    jobs, counts, slots = zip(*(mapping(x) for x in items), strict=True)
    owners = np.concatenate([x["owners"] for x in items])
    parts = np.repeat(np.arange(len(items)), [len(j) for j in jobs])
    parents, rule = np.concatenate([x["jobs"][j] for x, j in zip(items, jobs, strict=True)]).T
    require(
        np.array_equal(owners, plan["owners"])
        and np.array_equal(np.concatenate(counts), np.diff(plan["ptr"])),
        "different context ordering",
    )
    keys, single = (
        np.concatenate([x[k][j] for x, j in zip(items, slots, strict=True)]) for k in ("digest", "single")
    )
    return owners, parents, rule, parts == 2, keys, single, slots


def features(items, slots, raw, seat):
    y = np.empty((len(seat), WIDTH), np.float32)
    y[:, :6] = raw[seat]
    start = 0
    for x, j in zip(items, slots, strict=True):
        end = start + len(j)
        a, b = np.searchsorted(seat, [start, end])
        ix = seat[a:b] - start
        y[a:b, 6:30] = x["chemistry"][j[ix]]
        obs = x["spectrum"][ix]
        y[a:b, 30:32] = np.log1p(obs[:, -2:])
        y[a:b, 32:] = obs[:, :-2]
        start = end
    require(np.isfinite(y).all() and len(raw) == start, "illegal measurement")
    return y


def create(root):
    plan = prep.read(issue.PROFILE)
    del plan["known"]
    raw = prices(plan)
    items = prep.collect(("digest", "single", "chemistry", "spectrum"))
    owners, parent, rule, extra, keys, single, slots = context(plan, items)
    # No labels or physical owner targets enter the construction above.
    bank, rows, _, y, side = prep.base.novel.labels()
    _, support = prep.extra.expansion.load(prep.extra.NOVEL)
    broad = np.isin(np.arange(len(rows)), support["source"])
    require(
        np.all(broad[owners[extra]]) and (broad | y.indexed).all() and broad.sum() == 3329,
        "incorrect broad support",
    )
    cols = grammar.model.store_columns()
    graph = tuple(cols[k] for k in prep.base.COLS)
    store = prep.digests.DigestStore()
    store.check()
    plan["truth"] = rows
    ptr = plan["ptr"]
    truth = targets(store.identity[rows], keys, owners, ptr, graph, plan)
    del plan, keys
    unseen = np.empty(len(rows), bool)
    # Independent of whether a contact can be drawn, upstream exposure uses
    # every authorized FIT composition on the opposite side of Structure.
    for route in (False, True):
        keep = (y.folds > 2) == route
        unseen[keep] = ~np.isin(bank.group[keep], bank.group[~keep])
    counts = np.diff(ptr)
    design = dict(
        owner=owners,
        parent=parent,
        rule=rule,
        extra=extra,
        counts=counts.astype(np.int32),
        family=y.family[owners],
        group=bank.group[owners],
    )
    report = []
    for i, (fold, half) in enumerate(BLOCKS):
        sel = (y.folds[owners] == fold) & (side[owners] == half)
        p = addresses(ptr, sel)
        require((np.diff(p) > 0).all(), "changed placement order")
        x = features(items, slots, raw, p)
        paths = {kind: root / f"{kind}-{i}.npz" for kind in ("x", "y")}
        np.savez(paths["x"], features=x, **{k: v[sel] for k, v in design.items()})
        np.savez(
            paths["y"],
            target=truth[sel],
            indexed=y.indexed[owners[sel]],
            unseen=unseen[owners[sel]],
            broad=broad[owners[sel]],
            single=single[p],
        )
        del x
        report.append(
            dict(
                fold=fold,
                side=half,
                questions=int(sel.sum()),
                size=len(p),
                **{k: grammar.digest(f) for k, f in paths.items()},
            )
        )
    require(sum(d["size"] for d in report) == len(raw), "incomplete placement partition")
    rows = {}
    for name, mask in (
        ("exchange", rule < 0),
        ("curated", (rule >= 0) & ~extra),
        ("broad", (rule >= 0) & broad[owners]),
        ("extra", extra),
    ):
        rows[name] = {}
        for key, condition in (("omitted", y.indexed), ("natural", ~y.indexed)):
            m = mask & condition[owners]
            rows[name][key] = dict(
                contexts=int(m.sum()),
                owners=len(np.unique(owners[m])),
                missing=int((truth[m] < 0).sum()),
                single=int((counts[m] == 1).sum()),
                nontrivial=len(np.unique(owners[m & (counts > 1)])),
                upstream_unseen=len(np.unique(owners[m & unseen[owners]])),
                slots=int(counts[m].sum()),
            )
    return report, rows


def load(pin, index, kind):
    require(0 <= index < len(BLOCKS) and kind in ("x", "y"), "unknown split")
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    shard = doc["shards"][index]
    require(
        doc["binding"] == binding() and (shard["fold"], shard["side"]) == BLOCKS[index],
        "wrong held placement release",
    )
    with np.load(checked(ROOT / f"{kind}-{index}.npz", shard[kind]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    require(not ROOT.exists(), "existing placement targets")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            shards, summary = create(dst)
        doc = dict(
            binding=binding(), shards=shards, summary=summary, usage=usage.process(), scope=scope.report()
        )
        grammar.stamp(dst / "receipt.json", doc)
        dst.rename(ROOT)
    print(summary, doc["usage"], doc["scope"])
