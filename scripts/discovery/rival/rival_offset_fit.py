"""Conditional source odds plus within-H choice, cross-fitted per receiver ancestry."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import lightgbm as lgb
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import rival_mask_store as store
from scripts.discovery import rival_offset as io
from scripts.discovery import rival_offset_features as features
from scripts.discovery.refit_model_data import digest, require, sha

ARMS = ("constant", "source", "conditional")
PENALTY = 8.0
ROUNDS = 100
PARAMS = dict(
    objective="binary",
    learning_rate=0.065,
    num_leaves=9,
    max_depth=4,
    min_data_in_leaf=70,
    lambda_l2=4.0,
    max_bin=63,
    num_threads=1,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)


def fit_choice(x, mask, y):
    """Ridge conditional logit, unweighted by product count and with no position targets."""
    data = x.astype(np.float64)
    owner = np.arange(len(y))
    data -= data[owner, y][:, None]
    flat = data.reshape(-1, data.shape[-1])

    def objective(coef):
        q = np.where(mask, (flat @ coef).reshape(mask.shape), -1e6)
        norm = logsumexp(q, axis=1)
        prob = np.exp(q - norm[:, None])
        return norm.sum() + 0.5 * PENALTY * (coef @ coef), prob.ravel() @ flat + PENALTY * coef

    result = minimize(
        objective, np.zeros(flat.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-9, maxiter=240)
    )
    require(result.success and np.isfinite(result.x).all(), "unconverged conditional fit")
    return result.x


def partitions(x):
    # The held selection uses the top four hash bits. Partition the independent low-order block here.
    group = (((x.family.astype(np.uint64) * np.uint64(0xD2B74407B1CE6E93)) >> 32) & 3).astype(np.int8)
    for fold in range(1, 5):
        route = x.fold == fold
        for k in range(5):
            take = route & (x.held if k == 4 else (~x.held & (group == k)))
            train = route & ~x.held & ~take
            require(
                not np.intersect1d(x.family[train], x.family[take]).size and train.any() and take.any(),
                "family exposure",
            )
            yield fold, k, np.flatnonzero(train), np.flatnonzero(take)


def source(logit, db, h):
    """Shift H as one set. Leave the entire DB law unchanged."""
    return h + (logit + logsumexp(db, axis=1) - logsumexp(h, axis=1))[:, None]


def fit(x, u, assignment):
    fold, k, train, take = assignment
    included = u.valid.any(1)
    train = train[included[train]]
    positive = x.target >= 15
    db = u.db[take]
    h = u.anchor[take]
    y = positive[train]
    mass = logsumexp(u.anchor[train], 1) - logsumexp(u.db[train], 1)
    cost = brentq(lambda c: expit(mass - c).sum() - y.sum(), -100.0, 100.0)
    model = lgb.train(
        PARAMS, lgb.Dataset(u.source[train], label=y.astype(np.float32)), num_boost_round=ROUNDS
    )
    odds = model.predict(u.source[take], raw_score=True, num_threads=1)
    pick = train[y]
    coef = fit_choice(u.choice[pick], u.valid[pick], x.target[pick] - 15)
    corrected = np.where(u.valid[take], u.choice[take] @ coef, -1e6)
    outputs = {}
    for name, value in zip(ARMS, (h - cost, source(odds, db, h), source(odds, db, corrected)), strict=True):
        valid = x.valid[take]
        a = np.where(valid, np.column_stack((db, value)), -1e6)
        outputs[name] = np.where(valid, a - a.max(1, keepdims=True), 0).astype(np.float32)
    report = dict(
        fold=fold,
        partition=k,
        train=sha(train),
        take=sha(take),
        count=len(train),
        charged=int(y.sum()),
        issued=len(take),
        cost=cost,
        coef=coef.tolist(),
        trees=model.model_to_string(),
    )
    return take, outputs, report


def issue(scope):
    start = perf_counter()
    b = store.load(io.BANK)
    x = features.axis(b)
    print("axis", x.identity, flush=True)
    u = features.observe(b, x)
    t = perf_counter()
    print("basis", u.source.shape, u.choice.shape, t - start, usage.process(), flush=True)
    result = {name: np.full(x.price.shape, np.nan, np.float32) for name in ARMS}
    reports = []
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for take, out, report in pool.map(lambda assignment: fit(x, u, assignment), partitions(x)):
            for name in ARMS:
                require(np.isnan(result[name][take]).all(), "repeated receiver")
                result[name][take] = out[name]
            reports.append(report)
            print(
                report["fold"],
                report["partition"],
                report["charged"],
                report["cost"],
                perf_counter() - t,
                flush=True,
            )
    require(all(np.isfinite(a).all() for a in result.values()), "missing predictions")
    root = io.ROOT
    root.mkdir(exist_ok=True)
    payload = store.blind.io.save(root / "offsets.npz", **result)
    import json

    with (root / "models.json").open("x") as f:
        json.dump(reports, f, allow_nan=False)
    (root / "models.json").chmod(0o444)
    store.blind.io.publish(
        root / "release.json",
        scope,
        program=digest(__file__),
        loader=digest(io.__file__),
        features=digest(features.__file__),
        axis=x.identity,
        bank=io.BANK,
        payload=payload,
        models=digest(root / "models.json"),
        setup_s=t - start,
        fit_s=perf_counter() - t,
        algorithms=PARAMS,
        held=sha(x.held),
        families=sha(x.family),
        roles=sha(x.fold),
        training_only=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
