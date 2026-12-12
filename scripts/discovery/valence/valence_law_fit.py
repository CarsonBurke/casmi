"""Estimate a conditional molecular distribution on FIT only. Seal all transfer positions."""

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import valence_junction_fit as prior
from scripts.discovery import valence_law as law
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "bacb13b35c486c3de6ea4ad291f62044cab8cd5bd623fbf1c36ba74d9c9a2182"
ARMS = ("native", "environments", "products", "both")
ROOT = law.ROOT


def load(role):
    root = ROOT / "evidence"
    doc = read_receipt(root / "receipt.json", PIN)
    require(doc["binding"] == law.binding(), "different evidence")
    d = doc["reports"][role]
    m = law.io.load(root / (role + ".npz"), d["payload"])
    require(
        sha(m.rows) == d["rows"] and m.x.shape == (d["offers"], law.WIDTH) and m.ptr[-1] == len(m.x),
        "wrong axes",
    )
    return m


def objective(beta, x, ptr, counts, y):
    z = x @ beta
    z -= np.repeat(np.maximum.reduceat(z, ptr), counts)
    p = np.exp(z)
    total = np.add.reduceat(p, ptr)
    cost = np.log(total).sum() - y @ z + beta @ beta
    gradient = (p / np.repeat(total, counts) - y) @ x + 2 * beta
    return cost, gradient


def train(x, ptr, target):
    counts = np.diff(ptr)
    idx = ptr[:-1]
    require((counts > 0).all() and np.allclose(np.add.reduceat(target, idx), 1), "missing positive")
    x = x.astype(np.float64)
    x -= np.repeat(np.add.reduceat(x, idx, axis=0) / counts[:, None], counts, axis=0)
    sd = np.sqrt(np.einsum("ij,ij->j", x, x) / len(x))
    sd[sd < 1e-9] = 1
    x /= sd
    split = 1 + law.DEPTH * law.TERMS
    coef = np.zeros((4, x.shape[1]))
    coef[0, 0] = 1.0
    trace = {}
    for k, active in enumerate((np.arange(split), np.r_[0, split : x.shape[1]], np.arange(x.shape[1])), 1):
        X = x if len(active) == x.shape[1] else np.ascontiguousarray(x[:, active])
        ans = minimize(
            objective,
            np.zeros(len(active)),
            args=(X, idx, counts, target),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=240, ftol=1e-10, maxcor=24),
        )
        require(ans.success and np.isfinite(ans.x).all(), str(ans.message))
        coef[k, active] = ans.x / sd[active]
        trace[ARMS[k]] = dict(
            n=len(counts),
            steps=ans.nit,
            loss=float(ans.fun / len(counts)),
            gradient=float(np.abs(ans.jac).max()),
        )
        print(ARMS[k], trace[ARMS[k]], flush=True)
    return coef, trace


def run():
    m = load("fit")
    y, doc = prior.resolver.load(prior.RESOLVED)
    fixed = doc["fixed"]
    live = np.isfinite(y["prices"][:, fixed:])
    require(
        np.array_equal(m.rows, y["who"])
        and np.array_equal(np.diff(m.ptr), live.sum(1))
        and np.array_equal(y["prices"][:, fixed:][live], m.x[:, 0]),
        "different training geometry",
    )
    positive = (y["ids"][:, fixed:] == y["ids"][:, :1]) & live
    used = positive.any(1)
    select = np.repeat(used, np.diff(m.ptr))
    target = (positive / np.maximum(positive.sum(1, keepdims=True), 1))[live][select]
    ptr = np.r_[0, np.diff(m.ptr)[used].cumsum()]
    coef, trace = train(m.x[select], ptr, target)
    del m
    t = load("prospective")
    z = t.x @ coef.T
    require(np.array_equal(z[:, 0], t.x[:, 0]) and np.isfinite(z).all(), "broken release")
    return dict(
        arms=ARMS,
        features=PIN,
        training=prior.RESOLVED,
        code=digest(__file__),
        trace=trace,
        coef=coef.tolist(),
        supported=int(used.sum()),
        indexed=int(y["indexed"][used].sum()),
        payload=law.io.save(ROOT / "prices.npz", z=z, rows=t.rows, ptr=t.ptr),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=2):
        law.io.publish(ROOT / "prices.json", scope, **run())
