"""Price-aware alias audit and paired FIT-only read of sealed assembly posterior."""

import argparse
from types import SimpleNamespace

import numpy as np
from scipy.special import logit, logsumexp
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.transfer import checked
from scripts.discovery import valence_assembly_grade as base
from scripts.discovery import valence_junction_fit as fit
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

HELD = "c7c69c5e64d725cf1735c2371b4e51b265c69cfea78420c5671c0719792254ef"
PRIOR = "7220403854aef468e0ee8796080fa025e419fe34d17dc50d3d97b6a595eb76c8"
io = fit.io
ROOT = fit.ROOT
res = fit.resolver
ident = res.ident
ARMS = ("catalogue", "raw", *fit.ARMS, "all025", "all30")
CONTRASTS = (
    ("raw", "catalogue"),
    *((arm, "catalogue") for arm in ARMS[2:]),
    *(("all", arm) for arm in ARMS[1:5]),
)


def roster(rows, held, fixed):
    require(np.array_equal(rows["who"], held["who"]), "owner mismatch")
    db = rows["prices"][:, 1:fixed]
    mass = logsumexp(db.astype(float), axis=1)
    for i, p in [*((j, 0.15) for j in range(len(fit.ARMS))), (3, 0.025), (3, 0.30)]:
        yield held["odds"][i] + (logit(p) + mass)[:, None]


def may_change(same, prices):
    possible = np.where(same & np.isfinite(prices), prices, np.inf)
    floor = possible.min(1)
    above, tie = metric.place(prices, floor[:, None])
    return np.isfinite(prices) & (above | tie)


def prepare():
    y, doc = res.load(fit.RESOLVED)
    held = fit.load(HELD)
    tape, rows, _, _, original, _, _ = ident.prepare(res.ISSUE, res.PROOF)
    w = rows.fixed
    end = w + fit.K
    require(w == doc["fixed"] and np.array_equal(y["prices"], rows.prices), "changed menus")
    same = rows.skeleton == rows.skeleton[:, :1]
    live = may_change(same, rows.prices)
    for z in roster(y, held, w):
        fresh = rows.prices[:, :end].astype(float)
        fresh[:, w:] = z
        live[:, :end] |= may_change(same[:, :end], fresh)
        live[:, w:end] |= may_change(same[:, w:end], z)
    # Every possible target skeleton was active at the raw floor. The union
    # threshold of one therefore selects exactly the newly relevant classes.
    masked = SimpleNamespace(**vars(rows))
    masked.prices = np.where(np.isfinite(rows.prices), live.astype(float), -np.inf)
    _, _, extra = ident.groups(masked)
    require(not np.setdiff1d(original, extra).size, "prior alias among excluded cells")
    where = np.setdiff1d(extra, original)
    requests = ident.requests(rows, y["ids"], where)
    require(not requests.target.any(), "previously missed answer class")
    return y, held, tape, rows, where, requests


def credits(y, held, w):
    classes = y["ids"]
    n, width = classes.shape
    truth = classes[:, 0] % width
    catalogue = np.full_like(y["prices"], -np.inf, dtype=float)
    np.maximum.at(catalogue.ravel(), classes[:, 1:w], y["prices"][:, 1:w])
    valid = np.isfinite(catalogue)
    db = base.credit(catalogue, truth)
    standalone = [np.zeros_like(db)]
    merged = [db]
    raw = y["prices"][:, w : w + fit.K]
    for z in (raw, *roster(y, held, w)):
        scored = np.full_like(catalogue, -np.inf)
        np.maximum.at(scored.ravel(), classes[:, w : w + fit.K], z)
        standalone.append(base.credit(scored, truth))
        merged.append(base.credit(np.where(valid, catalogue, scored), truth))
    return np.stack(merged, axis=1), np.stack(standalone, axis=1)


def report(credit, alone, y):
    a, b = np.array([(ARMS.index(k), ARMS.index(v)) for k, v in CONTRASTS]).T
    masks = dict(
        genuine=~y["indexed"],
        neither=y["neither"],
        outside=y["outside"],
        matched=y["pairs"][:, 0],
        indexed=y["indexed"],
    )
    summary = {}
    for name, mask in masks.items():
        x = credit[mask]
        z = alone[mask]
        differences = np.column_stack((x[:, a, 3] - x[:, b, 3], z[:, 5:6, 3] - z[:, 1:5, 3]))
        summary[name] = dict(
            total=x.sum(0).tolist(),
            alone=z.sum(0).tolist(),
            intervals=base.bands(y["family"][mask], differences),
            won=(x[:, :, 1] > x[:, :1, 1]).sum(0).tolist(),
            lost=(x[:, :, 1] < x[:, :1, 1]).sum(0).tolist(),
        )
        print(name, len(x), np.round(x.mean(0)[:, 3], 5), "alone", np.round(z.mean(0)[:, 3], 5))
    return summary


def audit(volume):
    rows, held, tape, data, where, request = prepare()
    counts = dict(cells=len(where), generated=len(request.generated), catalogue=len(request.public))
    print(counts, flush=True)
    binding = dict(
        source=io.digest(__file__),
        held=HELD,
        prior=PRIOR,
        fit=fit.binding(),
        counts=counts,
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )
    if not volume:
        return binding
    prev = read_receipt(ROOT / "volume.json", volume)
    require(all(binding[k] == prev[k] for k in binding), "alias work changed")
    keys = res.native_keys(tape, request.generated)
    public = ident.catalogue_keys(request.public)
    merges = ident.settle(data, rows["ids"], where, request, keys, public)
    credit, alone = credits(rows, held, data.fixed)
    old = read_receipt(res.ROOT / "grade.json", PRIOR)
    with np.load(checked(res.ROOT / "grade.npz", old["sha"]), allow_pickle=False) as f:
        require(
            np.array_equal(credit[:, 0], f["baseline"])
            and np.array_equal(credit[:, 1], f["credits"][:, 0, 1])
            and np.array_equal(alone[:, 1], f["credits"][:, 0, 0]),
            "changed original prices",
        )
    scores = report(credit, alone, rows)
    path = ROOT / "scores.npz"
    with path.open("xb") as f:
        np.savez(f, credit=credit, alone=alone, where=where, aliases=rows["ids"].ravel()[where])
    return dict(
        **binding,
        merges=merges,
        invalid=int((keys == b"").sum()),
        scores=scores,
        sha=io.digest(path),
        arms=list(ARMS),
        contrasts=[list(c) for c in CONTRASTS],
        standalone="all minus raw,native,chemistry,product",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--volume")
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = audit(args.volume)
    result.update(scope=scope.report(), process=usage.process())
    print(result["process"])
    io.stamp(ROOT / ("grade.json" if args.volume else "volume.json"), result)
