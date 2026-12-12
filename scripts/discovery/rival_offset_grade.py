"""Measure and independently rejoin FIT view labels after sealing all offsets."""

import json

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import rival_mask_store as store
from scripts.discovery import rival_offset_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rival_mask_frontier import interval

io = fit.io
PIN = "4247cfd5f0a608d999c9a49ffedd1e488a6cb5494f460b315272993084838218"


def audit(x, b):
    doc = json.loads(checked(io.ROOT / "release.json", PIN).read_bytes())
    require(
        doc["program"] == digest(fit.__file__) and doc["features"] == digest(fit.features.__file__),
        "changed policy",
    )
    reports = json.loads(checked(io.ROOT / "models.json", doc["models"]).read_bytes())
    for (fold, k, train, take), report in zip(fit.partitions(x), reports, strict=True):
        active = train[x.valid[train, 15:].any(1)]
        require(
            report["fold"] == fold
            and report["partition"] == k
            and report["train"] == sha(active)
            and report["take"] == sha(take)
            and not x.held[active].any()
            and not np.isin(x.family[take], x.family[active]).any(),
            "fold conflict",
        )
    role, i, y, order = fit.features.selection(b)
    require(np.array_equal(x.target, y) and np.array_equal(x.owners, i), "unmatched example map")
    for k in range(3):
        take = role == k
        full = np.zeros(len(b.owners), int)
        full[i[take]] = order[take]
        actual = b.view(full)
        v = actual.valid[i[take]]
        require(
            np.array_equal(y[take], b.target(full)[i[take]])
            and np.array_equal(x.position[take], np.where(v, actual.position[i[take]], -1)),
            "selection mismatch",
        )


def metrics(x, score):
    i = np.arange(len(score))
    value = np.where(x.valid, score.astype(np.float64), -np.inf)
    truth = value[i, x.target]
    outrank = (value > truth[:, None]) | ((value == truth[:, None]) & (np.arange(23) < x.target[:, None]))
    rank = 1 + outrank.sum(1)
    norm = logsumexp(value, 1)
    z = np.where(x.target >= 15, logsumexp(value[:, 15:], 1), logsumexp(value[:, :15], 1))
    win = rank == 1
    generated = value.argmax(1) >= 15
    return dict(
        rr=1 / rank,
        nll=norm - truth,
        source=norm - z,
        within=z - truth,
        first=win,
        select_h=generated,
        true_h=x.target >= 15,
        win_h=win & generated,
    )


def run(scope):
    b = store.load(io.BANK)
    x = fit.features.axis(b)
    audit(x, b)
    prices = {a: io.load(PIN, x.role, x.owners, x.target, x.position, x.price, a) for a in fit.ARMS}
    base = prices["constant"]
    for arm in prices.values():
        require(
            np.abs((arm[:, :15] - arm[:, :1]) - (base[:, :15] - base[:, :1])).max() < 2e-5, "changed DB terms"
        )
    metrics_all = {k: metrics(x, s) for k, s in dict(raw=x.price, **prices).items()}
    held = x.held
    stats = {}
    for name, mask in dict(
        held=held,
        intact=held & (x.role == 0),
        withdrawn=held & (x.role == 1),
        control=held & (x.role == 2),
        train=~held,
        all_h=held & (x.target >= 15),
        all_db=held & (x.target < 15),
    ).items():
        stats[name] = dict(n=int(mask.sum()))
        for arm, m in metrics_all.items():
            stats[name][arm] = {
                k: float(r[mask].mean()) if r.dtype.kind == "f" else int(r[mask].sum()) for k, r in m.items()
            }
        for key in ("nll", "rr"):
            d = metrics_all["conditional"][key] - metrics_all["constant"][key]
            stats[name][key + "_interval"] = interval(d[mask], x.family[mask])
        print(
            name,
            stats[name]["n"],
            *(
                tuple(round(stats[name][a][k], 5) for k in ("rr", "nll", "first", "select_h", "win_h"))
                for a in metrics_all
            ),
            flush=True,
        )
    store.blind.io.publish(io.ROOT / "grade.json", scope, release=PIN, program=digest(__file__), stats=stats)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
