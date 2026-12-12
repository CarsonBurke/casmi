"""Incremental sample-selection odds at fixed family-excluded retrieval prices."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import source_selection_data as data
from scripts.discovery import transfer_prior_history as join
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "a3f177efc7b966828d9eeb81340a8286aa62e978a5686c586c939b84f34d2584"
ROOT, fit, pub, io = data.ROOT, data.fit, data.pub, data.io
FIELDS = ("counts", "registration", "expanded")
RIDGE = 16.0


def project(archive, words):
    # 91M physical IK14s, no masked answer list and no target labels.
    source = pub.index()
    idx, rows = join.matches(words, source.keys)
    require(len(idx) == len(np.unique(idx)), "duplicate physical key")
    ids = np.full(len(words), -1, np.int32)
    ids[idx] = rows
    x = pub.decode(source.packed(ids))
    fields = {k: v for k, v in zip(pub.NAMES, x.T, strict=True)}
    for k in pub.COUNTS:
        fields[k + "_present"] = fields[k] > 0
        fields[k + "_cap"] = np.minimum(fields[k], 2.0)
    boundaries = dict(counts=len(fields))
    for k in ("cas_count", "ordinary", "two_words", "registry", "systematic", "standard", "regulatory_n"):
        v = archive[k].to_numpy()
        fields[k + "_present"] = v > 0
        if k != "standard":
            fields[k + "_log"] = np.log1p(v)
    first = archive["oldest"].to_numpy()
    for stop in (1000, 10000, 100000, 1000000):
        fields[f"below_{stop}"] = (first > 0) & (first < stop)
    boundaries["registration"] = len(fields)
    for k in ("natural_n", "reagent_n", "standards_n"):
        v = archive[k].to_numpy()
        fields[k + "_present"] = v > 0
        fields[k + "_more"] = v > 1
    boundaries["expanded"] = len(fields)
    values = np.column_stack(tuple(fields.values())).astype(np.float32)
    values[ids < 0] = 0
    require(np.isfinite(values).all(), "malformed public evidence")
    return values, ids >= 0, list(fields), boundaries


def locate(keys, words):
    idx = np.searchsorted(keys, words).clip(max=len(keys) - 1)
    require(np.array_equal(keys[idx], words), "unbound key")
    return idx


def objective(w, design, z, sizes, starts, target):
    logit = z + design @ w
    maxima = np.maximum.reduceat(logit, starts)
    exp = np.exp(logit - np.repeat(maxima, sizes))
    total = np.add.reduceat(exp, starts)
    prob = exp / np.repeat(total, sizes)
    prob[target] -= 1
    loss = (maxima + np.log(total) - logit[target]).sum()
    return loss + 0.5 * RIDGE * (w @ w), design.T @ prob + RIDGE * w


def learn(values, widths, idx, z, sizes, target):
    starts = sizes.cumsum() - sizes
    coeff = np.zeros(values.shape[1])
    result = {}
    design = csr_matrix(values[idx].astype(np.float64))
    for arm in FIELDS:
        t = perf_counter()
        p = widths[arm]
        a = design[:, :p] if p != design.shape[1] else design
        params = (a, z, sizes, starts, target)
        ans = minimize(
            objective,
            coeff[:p],
            args=params,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-10, "gtol": 1e-5, "maxiter": 250, "maxcor": 20},
        )
        require(ans.success and np.isfinite(ans.x).all(), str(ans.message))
        coeff[:p] = ans.x
        nll = (ans.fun - 0.5 * RIDGE * (ans.x @ ans.x)) / len(sizes)
        result[arm] = dict(
            w=coeff.tolist(),
            steps=int(ans.nit),
            time=perf_counter() - t,
            nll=float(nll),
            max_gradient=float(abs(ans.jac).max()),
        )
        print(arm, nll, ans.nit, result[arm]["time"], flush=True)
    return result


def sample(menu, labels, keys, valid, step):
    live = np.arange(0, len(labels.target), step)
    live = live[labels.target[live] < data.K]
    target = labels.target[live]
    groups = menu.groups[live, : data.K]
    choice = groups == groups[np.arange(len(live)), target, None]
    owner, slot = np.nonzero(choice)
    sid = menu.sid[live[owner], slot]
    words = data.index()[sid]
    idx = locate(keys, words)
    require(valid[idx].all() and (sid >= 0).all(), "unaddressable FIT nomination")
    z = menu.scores[live[owner], slot]
    sizes = choice.sum(1)
    hit = np.flatnonzero(slot == target[owner])
    require(np.array_equal(owner[hit], np.arange(len(live))), "misaligned targets")
    return idx, z, sizes, hit


def fit_models(profile):
    t = perf_counter()
    doc = json.loads(checked(ROOT / "evidence.json", PIN).read_bytes())
    require(doc["source"] == digest(data.__file__) and not doc["promotion"], "different release")
    f = pl.read_parquet(checked(ROOT / "evidence.parquet", doc["payload"]))
    keys = f["ik14"].to_numpy().astype("S14")
    require((keys[1:] > keys[:-1]).all() and len(keys) == doc["n"], "broken key index")
    x, valid, fields, widths = project(f, keys)
    del f
    print("projection", perf_counter() - t, int(valid.sum()), usage.process(), flush=True)
    menu = fit.fit_routes_menu.load(fit.MENU)
    targets = fit.fit_routes_target.load(fit.TARGET)
    prior, folds, _ = fit.fit_prior_honest_fit.verify(fit.PRIOR)
    fit.validate_roles(targets, folds, prior["contract"]["roles"])
    require(sha(menu.sid[:, : data.K].copy()) == doc["axes"]["fit"], "menu change")
    args = sample(menu, targets, keys, valid, 16 if profile else 1)
    print("sample", len(args[0]), len(args[2]), perf_counter() - t, usage.process(), flush=True)
    models = learn(x, widths, *args)
    if profile:
        return
    scores = {k: x @ np.array(m["w"]) for k, m in models.items()}
    z = {k: (scores[k] - scores["counts"]).clip(-2, 2) for k in FIELDS[1:]}
    has_number = x[:, fields.index("cas_count_present")].astype(float)
    payload = io.save(ROOT / "prior.npz", keys=keys, valid=valid, cas=has_number, **z)
    return dict(
        evidence=PIN,
        axes=doc["axes"],
        model=digest(__file__),
        public=pub.provenance(False),
        menu=fit.MENU,
        target=fit.TARGET,
        prior=fit.PRIOR,
        sample=len(args[2]),
        rows=len(args[0]),
        rivals=int((args[2] > 1).sum()),
        valid=int(valid.sum()),
        weights=models,
        fields=fields,
        elapsed=perf_counter() - t,
        payload=payload,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = fit_models(args.profile)
        if result:
            io.publish(ROOT / "fit.json", scope, **result)
        else:
            print(scope.report(), usage.process())
