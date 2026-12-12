"""Judge signed generated lists in full. Empty cohorts and missing structures score zero."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import frontier_real_grade as old
from scripts.discovery import frontier_real_model as source
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_score as issue
from scripts.discovery.frontier_real import require

SCORE = "520a6fdb42e3a0ee192827de3d017ba3f211340f35181aae64cc20b5373651e2"
ROOT = grammar.ROOT
ARMS = ("inverse", "mean", "prior")
ALL = (*ARMS, "walk")


def projection():
    raw = (ROOT / "scores.json").read_bytes()
    require(grammar.sha(raw) == SCORE, "unknown score tape")
    meta = json.loads(raw)
    data, release = issue.support(judge=True)
    file = ROOT / "scores.f32"
    require(
        meta["fit"] == issue.FIT
        and meta["support"] == issue.RELEASE
        and meta["measurements"] == grammar.protocol.SPECTRA
        and meta["code"] == grammar.digest(issue.__file__)
        and meta["trainer"] == grammar.digest(issue.issuer.__file__)
        and meta["allow_promotion"] is False
        and meta["count"] == release["comparisons"]
        and meta["sha256"] == grammar.digest(file),
        "unknown scoring inputs",
    )
    values = np.fromfile(file, dtype="<f4").reshape(2, release["comparisons"])
    require(np.isfinite(values).all(), "nonfinite scores")
    return data, values


def lock(data, scores):
    """Resolve all exact ties using the release's ascending certificate bytes."""
    rows = []
    pos = 0
    for g in data["group"]:
        a, b = data["off"][g : g + 2]
        keys = data["exact"][a:b]
        view = keys.view(f"V{keys.shape[1] * keys.itemsize}").ravel()
        require(np.array_equal(np.unique(view), view), "unsorted or duplicated exact certificates")
        values = [*scores[:, pos : pos + b - a], data["popularity"][a:b]]
        rows.append(tuple(a + np.argsort(-v, kind="stable") for v in values))
        pos += b - a
    require(pos == scores.shape[1], "coverage mismatch")
    return rows


def locate(keys, reference):
    if reference is None:
        return np.zeros(len(keys), bool)
    values = np.frombuffer(reference[:-1], "<i4")
    require(reference[-1:] == b"!", "malformed target")
    if len(values) >= keys.shape[1]:
        return np.zeros(len(keys), bool)
    return (keys[:, -1] == len(values)) & (keys[:, : len(values)] == values).all(1)


def placement(mask):
    got = np.flatnonzero(mask)
    rank = int(got[0] + 1) if len(got) else 0
    return np.array(
        [rank == 1, 0 < rank <= 25, 0 < rank <= 512, rank > 0, 1 / rank if 0 < rank <= 25 else 0], float
    )


def evaluate(item, d, i, orders, walk):
    if item is None:
        keys = (None, None)
    else:
        z, h, q, g = item
        keys = (source.key(z, g, h, q), source.key(z, g, skeleton=True))
    a, b = d["off"][d["group"][i] : d["group"][i] + 2]
    original = old.unpad(walk["prior"][i])
    result = []
    for field, key in zip(("exact", "skeleton"), keys, strict=True):
        mask = locate(d[field][a:b], key)
        if field == "exact":
            require(mask.sum() <= 1, "ambiguous exact placement")
        scores = [placement(mask[ids - a]) for ids in orders]
        prev = np.zeros(len(original), bool) if key is None else walk[field][original] == key
        result.append(np.stack([*scores, placement(prev)]))
    return np.stack(result)


def summarize(values, families):
    require(values.shape == (len(families), 2, 4, 5), "bad score tensor")
    _, ix = np.unique(families, return_inverse=True)
    n = int(ix.max() + 1)
    rng = np.random.default_rng(38196)
    weight = rng.multinomial(n, np.full(n, 1.0 / n), size=10000)[:, ix]
    weight = weight / weight.sum(1, keepdims=True)
    out = {}
    for j, key in enumerate(("exact", "skeleton")):
        for k, arm in enumerate(ALL):
            out[key + "/" + arm] = dict(
                hits=values[:, j, k, :4].sum(0).astype(int).tolist(), rr25=float(values[:, j, k, 4].mean())
            )
            if k == 0:
                continue
            diff = values[:, j, 0] - values[:, j, k]
            out[key + "/delta_" + arm] = dict(
                mean=diff.mean(0).tolist(),
                wins=(diff > 0).sum(0).tolist(),
                losses=(diff < 0).sum(0).tolist(),
                ci95=np.quantile(weight @ diff, [0.025, 0.975], axis=0).T.tolist(),
            )
    return dict(n=len(ix), families=n, axes=["top1", "top25", "top512", "reached", "rr25"], summary=out)


def run():
    data, values = projection()
    rows = lock(data, values)
    orders = grammar.sha(np.concatenate([ids for row in rows for ids in row]).astype("<i4"))
    labels, _, q = grammar.roster()
    walk, _ = old.load(q, labels.owners)
    require(
        np.array_equal(labels.owners[q.idx], data["owners"])
        and np.array_equal(q.formulas, data["formula"][data["group"]]),
        "cohort mismatch",
    )
    # Every list has been frozen and every owner cross-checked before target reads.
    columns = source.store_columns()
    measured = np.stack(
        [evaluate(source.read(columns, r), data, i, rows[i], walk) for i, r in enumerate(labels.rows[q.idx])]
    )
    result = summarize(measured, labels.family[q.idx])
    require(
        result["families"] == 53 and result["summary"]["exact/walk"]["hits"] == [0, 1, 2, 2], "control drift"
    )
    result.update(
        code=grammar.digest(__file__),
        source=issue.RELEASE,
        scores=SCORE,
        order_sha256=orders,
        walk=old.RECEIPT,
        teacher=[0],
        population=grammar.DRAFT,
        oracle_inventory=True,
        allow_promotion=False,
    )
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "grade.json", report)
    for key, item in report["summary"].items():
        print(key, item if "delta" not in key else (item["mean"], item["ci95"][1], item["ci95"][4]))
    print(report["process"], report["scope"]["anon_peak_gb"])
