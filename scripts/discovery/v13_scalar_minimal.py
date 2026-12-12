"""Conditional value of individual W1 signals when recomputing context on current positions."""

import argparse
import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import v13_scalar_residual as refit
from scripts.discovery import v13_scalar_s2 as base
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require


def current(f, raw):
    expressions = []
    for k in raw:
        x = pl.col(k).cast(pl.Float64).fill_nan(None)
        expressions.extend(
            [
                x.alias(k),
                (x - x.max().over("owner")).alias(k + "_delta"),
                (x.rank("average").over("owner") / pl.len().over("owner")).alias(k + "_rank"),
            ]
        )
    return f.select(expressions).to_numpy(order="c").astype(np.float32).reshape(len(f), len(raw), 3)


def issue():
    keys, f, prior = base.shared()
    panel = base.swap.audit.align(prior.owners)
    db, _ = base.inputs.catalogue("history")
    a, b = f["owner"].to_numpy(), f["slot"].to_numpy()
    pos = np.argsort(-np.where(db.sid >= 0, db.prices, -np.inf), axis=1, kind="stable")[a, b]
    require(np.array_equal(db.prices[a, pos], f["scalar"].to_numpy()), "different order")
    public = refit.public.project(db.sid[a, pos], masked=True)
    names = json.loads(checked(base.held.MODEL / "contract.json", base.held.CONTRACT).read_text())["features"]
    parts, _, _ = base.blocks(names)
    raw = sorted(parts["raw"])
    fields = [names[j] for j in raw]
    signals = current(f, fields)
    models = {k: signals[:, i, :] for i, k in enumerate(fields)}
    for k in (*base.FAMILIES, "omni_forward", "physical"):
        select = [i for i, j in enumerate(raw) if j in parts[k]]
        x = signals[:, select, :].reshape(len(f), -1)
        models[k] = x
        models[k + "_public"] = np.column_stack((x, public))
        models[k + "_raw"] = x[:, ::3]
    price = f["scalar"].to_numpy().astype(np.float64)
    prediction, report = refit.crossfit(models, panel, keys, a, b, price)
    order = np.stack([base.orders(keys, a, b, v) for v in prediction.values()])
    payload = io.save(
        base.ROOT / "minimal.npz",
        order=order,
        owner=a,
        slot=b,
        keys=keys,
        score=np.stack(list(prediction.values())),
    )
    return dict(
        arms=list(prediction),
        program=digest(__file__),
        refit=digest(refit.__file__),
        release=base.PIN,
        public=refit.public.provenance(True),
        fields=fields,
        report=report,
        payload=payload,
    )


def grade(pin):
    d = json.loads(checked(base.ROOT / "minimal.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["release"] == base.PIN
        and d["refit"] == digest(refit.__file__),
        "changed model",
    )
    prior = io.load(
        base.ROOT / "swaps.npz",
        json.loads(checked(base.ROOT / "swaps.json", base.PIN).read_bytes())["payload"],
    )
    panel = base.swap.audit.align(prior.owners)
    z = io.load(base.ROOT / "minimal.npz", d["payload"])
    target = panel["truth_key"].to_numpy().astype("U14")
    hit = np.concatenate((prior.order[:2], z.order)) == target[None, :, None]
    rr = np.where(hit.any(2), 1 / (1 + hit.argmax(2)), 0)
    values = dict(zip(["scalar", "v13", *d["arms"]], rr, strict=True))
    pairs = [("v13", "scalar")] + [(a, "scalar") for a in d["arms"]]
    return dict(lock=pin, **base.swap.audit.summarize(panel, values, pairs, {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            io.publish(base.ROOT / "minimal_grade.json", scope, **grade(args.pin))
        else:
            io.publish(base.ROOT / "minimal.json", scope, **issue())
