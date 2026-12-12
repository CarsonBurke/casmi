"""Evaluate frozen owner-specific lists in full. No exposure to protected queries."""

import json

import numpy as np

from casmi import cache, usage
from casmi.structure import pickled
from casmi.structure.certify import atom_label, certificate, csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_score as issue
from scripts.discovery import inverse_writer_grade as grade
from scripts.discovery import panel_targets
from scripts.discovery.frontier_real import require

ROOT = issue.ROOT
SCORE = "d08c981acd7f2510c7422a7edf0218d9911e124c031bf011928236c763c332a2"
ARMS = ("inverse", "mean", "popularity", "all7")


def load():
    data, release = issue.support()
    raw = (ROOT / "scores.json").read_bytes()
    require(grammar.sha(raw) == SCORE, "untrusted score tape")
    meta = json.loads(raw)
    path = ROOT / "scores.f32"
    require(
        meta["support"] == issue.SUPPORT
        and meta["code"] == grammar.digest(issue.__file__)
        and meta["reader"] == grammar.digest(issue.ensemble.__file__)
        and meta["control"] == issue.base.FIT
        and meta["fit"] == issue.FIT
        and meta["allow_promotion"] is False
        and meta["prices"] == grammar.digest(path)
        and meta["slots"] == release["slots"]
        and meta["arms"] == ["catalogue", *issue.round_models.ARMS, "mean"],
        "unverified scores",
    )
    values = np.fromfile(path, dtype="<f4").reshape(8, meta["slots"])
    require(np.isfinite(values).all(), "nonfinite prices")
    file = ROOT / "exact.i32"
    require(grammar.digest(file) == release["exact"], "bad exact indices")
    data["exact"] = np.memmap(file, mode="r", dtype="<i4", shape=(int(data["off"][-1]), release["width"]))
    return data, values


def lock(data, scores):
    issue.addresses(data)
    for a, b in zip(data["off"][:-1], data["off"][1:], strict=True):
        x = data["exact"][a:b]
        view = x.view(f"V{x.shape[1] * x.itemsize}").ravel()
        require(np.array_equal(np.unique(view), view), "duplicate product")
    values = (scores[0], scores[-1], data["popularity"], scores[:-1].mean(0, dtype=np.float64))
    orders = []
    for a, b in zip(data["ptr"][:-1], data["ptr"][1:], strict=True):
        orders.append(np.stack([np.argsort(-v[a:b], kind="stable") for v in values]))
    return orders


def key(graph):
    atoms, edges, feat = graph
    z = np.array(pickled.ATOMIC_NUMBERS)[atoms[:, 0]]
    unused = np.zeros(len(z), np.int64)
    labels = atom_label(z, atoms[:, 3], atoms[:, 2], unused, unused)
    code = certificate(labels, *csr_of(len(labels), edges, feat[:, 0].astype(np.int64)))
    if not len(code):
        return None
    return code.astype("<i4").tobytes() + b"!"


def judge(data, orders):
    labels = panel_targets.load()
    ix = labels.indices(data["owners"])
    require((labels.fold[ix] == 0).all() and len(ix) == 446, "TRAIN receivers only")
    columns = grammar.model.store_columns()
    ranks = []
    source = []
    for i, (pos, order) in enumerate(zip(ix, orders, strict=True)):
        a, b = data["ptr"][i : i + 2]
        graph = grammar.graph_arrays(columns, labels.rows[pos])
        target = key(graph)
        mask = grade.locate(data["exact"][data["slots"][a:b]], target)
        require(mask.sum() <= 1, "ambiguous score")
        source.append(int(data["sources"][a:b][mask].sum()))
        ranks.append(np.stack([grade.placement(mask[ids]) for ids in order]))
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    return labels.family[ix], np.stack(ranks), np.array(source)


def report(values, family, source):
    _, ix = np.unique(family, return_inverse=True)
    n = int(ix.max() + 1)
    weight = np.random.default_rng(38269).multinomial(n, np.full(n, 1.0 / n), size=10000)[:, ix]
    weight = weight / weight.sum(1, keepdims=True)
    out = {}
    for i, arm in enumerate(ARMS):
        v = values[:, i]
        out[arm] = dict(hits=v[:, :4].sum(0).astype(int).tolist(), rr25=float(v[:, 4].mean()))
        if not i:
            continue
        delta = values[:, 0] - v
        out[arm].update(
            delta=delta.mean(0).tolist(),
            wins=(delta > 0).sum(0).tolist(),
            losses=(delta < 0).sum(0).tolist(),
            ci95=np.quantile(weight @ delta, [0.025, 0.975], axis=0).T.tolist(),
        )
    return dict(
        n=len(ix),
        families=n,
        axes=["top1", "top25", "top512", "reached", "rr25"],
        summary=out,
        menu_hits=[int(((source & bit) > 0).sum()) for bit in (1, 2, 4)],
        intersections=np.bincount(source, minlength=8).tolist(),
        paid_intersections=np.bincount(source[values[:, 0, 1] > 0], minlength=8).tolist(),
    )


def run():
    data, prices = load()
    order = lock(data, prices)
    pin = grammar.sha(np.concatenate(order, axis=1).astype("<i4"))
    family, values, source = judge(data, order)
    path = ROOT / "placements.npz"
    with path.open("xb") as f:
        np.savez(f, owners=data["owners"], values=values, source=source, family=family)
    return dict(
        **report(values, family, source),
        prices=SCORE,
        orders=pin,
        judgment=grammar.digest(path),
        code=grammar.digest(__file__),
        oracle_inventory=True,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "grade.json", doc)
    print(doc)
