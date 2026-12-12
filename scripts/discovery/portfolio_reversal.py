"""Minimum owner mass required to erase fixed treatment contrasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import optimize as opt
from scipy import sparse as sp
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import portfolio_treatment as tr

PRIOR = "6342920b98b1398dfa06d933bc74bc98a9cdb7efe0dbe9699a5894cea943e835"


def reversal(a, x, v, cap):
    """Min TV from a with E[v] zero. Crossing to the opposite sign meets this face."""
    if a @ v == 0:
        return 0.0
    n = len(a)
    eq = sp.hstack([sp.csr_matrix(np.vstack((np.ones(n), x.T, v))), sp.csr_matrix((x.shape[1] + 2, n))])
    b = np.r_[1.0, a @ x, 0.0]
    ub = sp.hstack([sp.eye(n), -sp.eye(n)])
    h = np.r_[cap * a if cap else np.ones(n), np.ones(n)]
    fit = opt.linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=ub,
        b_ub=a,
        A_eq=eq,
        b_eq=b,
        bounds=np.column_stack([np.zeros(2 * n), h]),
    )
    if fit.status == 2:
        return None
    require(fit.success, "LP failed")
    w = fit.x[:n]
    require(
        abs(np.abs(w - a).sum() / 2 - fit.fun) < 1e-6
        and np.max(abs(eq @ fit.x - b)) < 1e-6
        and np.max(fit.x - h) < 1e-6,
        "invalid reversal",
    )
    return float(fit.fun)


def main(scope):
    a = np.array([0.7, 0.3])
    x = np.empty((2, 0))
    v = np.array([1.0, -1.0])
    require(
        abs(reversal(a, x, v, None) - 0.2) < 1e-10
        and reversal(a, x, v, 1.5) is None
        and reversal(a, v[:, None], v, None) is None,
        "wrong extremum",
    )
    root = tr.shelf.ROOT
    prior = json.loads(checked(root / "treatment.json", PRIOR).read_bytes())
    require(hashlib.sha256(Path(tr.__file__).read_bytes()).hexdigest() == prior["code"], "changed instrument")
    d = tr.alignment()
    p, rr, _, _ = tr.resp.inputs()
    delta = {}
    for shift in tr.STEPS:
        tag = f"{shift:g}"
        weak = tr.replay(d, p.s[:, 0], shift, True)
        delta["weak_" + tag] = weak
        if shift:
            ordinary = tr.replay(d, p.s[:, 0], shift, False)
            delta["listed_" + tag] = ordinary
            delta["increment_" + tag] = weak - ordinary
    reports = {}
    for regime in ("base", "raw", "raw_probe"):
        if regime == "base":
            x = np.empty((len(p.w), 0))
            a = p.w
        else:
            if regime == "raw_probe":
                rr.update(first=(rr["v7-fix"] == 1).astype(float), reach=(rr["v7-fix"] > 0).astype(float))
            x = np.column_stack(list(rr.values()))
            a, _ = tr.resp.projection(p.w, x, np.array([tr.resp.TARGET[k] for k in rr]))
        result = {}
        for k, v in delta.items():
            ref = (
                prior["reports"][k]["weighted"]
                if regime == "base"
                else prior["stress"][regime]["estimate"][k]
            )
            require(abs(ref - a @ v) < 1e-10, "changed treatment")
            result[k] = dict(delta=ref, free=reversal(a, x, v, None), double=reversal(a, x, v, 2.0))
        reports[regime] = result
        print(regime, result["weak_0.5"], usage.process(), flush=True)
    path = root / "reversal.json"
    with path.open("x") as f:
        json.dump(
            dict(
                prior=PRIOR,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope=scope.report(),
                process=usage.process(),
                reports=reports,
                allow_evaluation=False,
                promotion=False,
            ),
            f,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    path.chmod(0o444)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
