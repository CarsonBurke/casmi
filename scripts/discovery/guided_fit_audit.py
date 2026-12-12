"""Reconstruct the public training interface and check cross-fitting and paired outcomes."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_prior as prior
from scripts.discovery import rival_offset_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = prior.ROOT
store = prior.store


def check_axis(x, b):
    role, owner, target, order = prior.fit.features.selection(b)
    require(
        np.array_equal(x.role, role) and np.array_equal(x.owners, owner) and np.array_equal(x.target, target),
        "changed selection",
    )
    for k in range(3):
        take = role == k
        ix = owner[take]
        full = np.zeros(len(b.owners), np.int64)
        full[ix] = order[take]
        v = b.view(full)
        origin = b.provenance(full)
        live = v.valid[ix]
        price = v.native[ix].astype(np.float32)
        price -= np.where(live, price, -np.inf).max(1, keepdims=True)
        require(
            np.array_equal(x.target[take], b.target(full)[ix])
            and np.array_equal(x.position[take], np.where(live, v.position[ix], -1))
            and np.array_equal(x.price[take], np.where(live, price, 0.0))
            and np.array_equal(origin.valid[ix], live[:, 15:])
            and np.array_equal(origin.parent, 2 * origin.shift + origin.neighbor + 2 * (~origin.valid)),
            "view replay failure",
        )
        require(
            (origin.consensus[origin.valid] > 0).all()
            and (origin.similarity[origin.valid] >= 0).all()
            and (origin.similarity[origin.valid] <= 1).all(),
            "unsupported source",
        )


def run(scope, pin):
    doc = prior.offset.read(pin)
    require(
        doc["program"] == digest(prior.__file__) and doc["fit"] == digest(prior.fit.__file__), "fit drift"
    )
    b = store.load(doc["bank"])
    x = prior.axis(b)
    check_axis(x, b)
    reports = json.loads(checked(ROOT / "models.json", doc["models"]).read_bytes())
    for (fold, k, train, take), report in zip(prior.fit.partitions(x), reports, strict=True):
        selected = train[x.valid[train, 15:].any(1)]
        require(
            fold == report["fold"]
            and k == report["partition"]
            and report["train"] == sha(selected)
            and report["take"] == sha(take)
            and not x.held[selected].any()
            and not np.isin(x.family[take], x.family[selected]).any(),
            "in-sample training",
        )
    prices = {
        a: prior.offset.load(pin, x.role, x.owners, x.target, x.position, x.price, a) for a in prior.fit.ARMS
    }
    for value in prices.values():
        anchor = b._price[x.owners[:, None], x.position[:, :15] % 144]
        require(
            np.abs((value[:, :15] - value[:, :1]) - (anchor - anchor[:, :1])).max() < 3e-5, "changed DB joint"
        )
    terms = {k: grade.metrics(x, v) for k, v in dict(raw=x.price, **prices).items()}
    stats = {}
    for key, part in dict(
        held=x.held,
        intact=x.held & (x.role == 0),
        withdrawn=x.held & (x.role == 1),
        control=x.held & (x.role == 2),
        guided=x.held & (x.target >= 15),
    ).items():
        d = dict(n=int(part.sum()))
        for name, values in terms.items():
            d[name] = {
                k: float(a[part].mean()) if a.dtype.kind == "f" else int(a[part].sum())
                for k, a in values.items()
            }
        for metric in ("nll", "rr"):
            diff = terms["conditional"][metric] - terms["constant"][metric]
            d[metric + "_interval"] = grade.interval(diff[part], x.family[part])
        print(key, d["n"], [(arm, d[arm]["rr"], d[arm]["nll"], d[arm]["win_h"]) for arm in terms], flush=True)
        stats[key] = d
    store.io.publish(ROOT / "audit.json", scope, program=digest(__file__), prior=pin, stats=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().pin)
