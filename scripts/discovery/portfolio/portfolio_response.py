"""Retrospective owner-response compatibility, without producing candidate scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import optimize as opt
from scipy import sparse as sp
from scipy.special import logsumexp, softmax, xlogy
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import FAMILIES, checked
from scripts.discovery import portfolio_ceiling as shelf
from scripts.v33.masked_policy import opaque

DATA = Path("data/tmp")
RECEIPT = "d5a4b3f61f29c67326418548db924df06d4fa685c5ea6be8a4830d70bb02d047"
SCALAR = "f5a382b143d3a4a437633703fe3c8615733cf703de8ff33a98a378c59a52bb89"
F = "redteam_20261208/panel/w1_frame.parquet"
PAIR = shelf.EXTRAS["v159"] + "/paired_vs_v8_526.parquet"
V7 = "serve_errors_20261128/w1_v7fix_oof_rr.parquet"
PINS = {
    F: "0a2ae10a035399ef032a7028478f875654092c21165be8f008b8f57e7503dca2",
    V7: "69fb812d9964fe8661a1833f21b67b92c320fa939522ca0eb83c6664dafd48c7",
    PAIR: "e2ffef65b45cc4d6c52141548c4c8dc5c9369a209ff51f9a8ee32776e80ec8e0",
}
FAMILY = {k: f for f, block in FAMILIES.items() if f != "modern" for k in block} | {"scalar": "scalar"}
TARGET = {k: v for f, b in FAMILIES.items() if f != "modern" for k, v in b.items()} | {
    "scalar": 0.335,
    "first": 0.44,
    "reach": 0.78944,
}
HEADER = "v13_shipped"


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def inputs():
    receipt = json.loads(checked(shelf.ROOT / "report.json", RECEIPT).read_bytes())
    require(
        receipt["code"] == hashlib.sha256(Path(shelf.__file__).read_bytes()).hexdigest(), "changed ceiling"
    )
    p = shelf.read("w1")
    frame = pl.read_parquet(checked(shelf.LABELS["w1"], shelf.PINS["w1"]["label"]))
    d = frame.with_columns(pl.Series("id", [opaque(s) for s in frame["uid"]])).sort("id")
    root = DATA / "discovery_writer_balanced_grade_20261212/history"
    scalar = json.loads(checked(root / "grade.json", SCALAR).read_bytes())
    require(
        scalar["owners"] == sha(np.array(d["id"].to_list()))
        and scalar["truth"] == sha(p.truth.astype("S14")),
        "changed scalar keys",
    )
    with np.load(checked(root / "grades.npz", scalar["payload"]), allow_pickle=False) as f:
        s = f["credits"][0, :, 0]
    require(abs(p.w @ s - 0.5738337556896466) < 1e-12, "scalar reference")
    ids = d.select("qid")

    def read(name, cols):
        table = (
            pl.scan_parquet(checked(DATA / name, PINS[name]))
            .filter(pl.col("qid").is_in(ids["qid"].to_list()))
            .select(pl.col("qid").cast(pl.Int64), *cols)
            .collect()
        )
        require(table.height == 845, "wrong roster")
        return ids.join(table, on="qid", how="left", validate="1:1", maintain_order="left")

    f = read(F, [k for k, v in FAMILY.items() if v not in ("writer", "scalar")])
    old = read(PAIR, ["control_rr", "candidate_rr"])
    require(np.array_equal(old["candidate_rr"], p.s[:, -1]), "wrong pair")
    rr = {k: f[k].to_numpy().astype(float) for k in f.columns[1:]}
    rr.update(
        {
            "v7-fix": read(V7, ["rr_score_oof"])["rr_score_oof"].to_numpy(),
            "v8": old["control_rr"].to_numpy(),
            HEADER: p.s[:, 0],
            "v15.9": p.s[:, -1],
            "scalar": s,
        }
    )
    missing = {k: int((~np.isfinite(v)).sum()) for k, v in rr.items() if not np.isfinite(v).all()}
    scores = {k: v for k, v in rr.items() if k not in missing}
    require(all(k in scores for k, v in FAMILY.items() if v in ("w1", "writer", "scalar")), "missing anchor")
    return p, scores, d["v13_oracle"].to_numpy(), missing


def projection(w, x, y):
    """Find the information projection onto exactly matching expectations."""
    z = x - y

    def fg(beta):
        v = np.log(w) + z @ beta
        return logsumexp(v), z.T @ softmax(v)

    fit = opt.minimize(fg, np.zeros(len(y)), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 300})
    a = softmax(np.log(w) + z @ fit.x)
    err = np.max(abs(a @ z))
    if err < 1e-7:
        return a, float(err)
    n = len(w)
    result = opt.linprog(
        np.r_[np.zeros(n), 1],
        A_ub=np.c_[np.vstack([z.T, -z.T]), -np.ones(2 * len(y))],
        b_ub=np.zeros(2 * len(y)),
        A_eq=[np.r_[np.ones(n), 0]],
        b_eq=[1.0],
    )
    require(result.success and result.fun > 1e-7, "unresolved projection")
    return None, float(result.fun)


def bounds(a, x, y, h, radius=0.05):
    """Move at most radius probability, preserving each release moment."""
    n = len(a)
    eq = sp.hstack([sp.csr_matrix(np.vstack((np.ones(n), x.T))), sp.csr_matrix((len(y) + 1, n))])
    # b - a <= d with d nonnegative; sum of the positive differences is TV.
    ub = sp.vstack([sp.hstack([sp.eye(n), -sp.eye(n)]), sp.csr_matrix(np.r_[np.zeros(n), np.ones(n)])])

    def extreme(v):
        fit = opt.linprog(np.r_[v, np.zeros(n)], A_ub=ub, b_ub=np.r_[a, radius], A_eq=eq, b_eq=np.r_[1, y])
        require(fit.success, "invalid TV program")
        b = fit.x[:n]
        require(
            abs(b.sum() - 1) < 1e-6
            and np.abs(b - a).sum() <= 2 * radius + 1e-6
            and np.max(abs(b @ x - y)) < 1e-6,
            "bad witness",
        )
        return float(v @ b)

    return [extreme(h), float(a @ h), -extreme(-h)]


def run(p, rr, profile=False, probe=False):
    rr = dict(rr)
    if probe:
        rr.update(first=(rr["v7-fix"] == 1).astype(float), reach=(rr["v7-fix"] > 0).astype(float))
    x = np.column_stack(list(rr.values()))
    y = np.array([TARGET[k] for k in rr])
    a, err = projection(p.w, x, y)
    if a is None:
        return dict(feasible=False, min_error=err)
    result = dict(
        feasible=True,
        max_error=err,
        ess=float(1 / (a @ a)),
        largest=float(a.max()),
        relative=float((a / p.w).max()),
        base_ess=float(1 / (p.w @ p.w)),
        tv=float(np.abs(a - p.w).sum() / 2),
        kl=float(xlogy(a, a / p.w).sum()),
        cells={k: float(a[m].sum()) for k, m in p.groups.items()},
    )
    alt = p.s[:, 1 : len(shelf.NAMES)]
    choices = alt - rr[HEADER][:, None]
    deltas = dict(zip(shelf.NAMES[1:], choices.T, strict=True))
    deltas["oracle"] = choices.max(1).clip(min=0)
    result["gain"] = {k: bounds(a, x, y, v) for k, v in deltas.items() if not profile or k == "oracle"}
    if not probe:
        held = {}
        errors = []
        for group in [*dict.fromkeys(FAMILY[k] for k in rr), "v15.9"]:
            use = np.array([k != group if group == "v15.9" else FAMILY[k] != group for k in rr])
            b, _ = projection(p.w, x[:, use], y[use])
            require(b is not None, "subset should be feasible")
            pred = b @ x[:, ~use]
            held[group] = dict(zip(np.array(list(rr))[~use], pred.tolist(), strict=True))
            if group != "v15.9":
                errors.extend(pred - y[~use])
        result.update(held=held, rmse=float(np.sqrt(np.mean(np.square(errors)))))
    return result


def main(scope, profile):
    w = np.array([0.4, 0.4, 0.2])
    x = np.array([[0.0], [0.0], [1.0]])
    y = np.array([0.5])
    a, _ = projection(w, x, y)
    require(
        np.allclose(a, [0.25, 0.25, 0.5])
        and np.allclose(bounds(a, x, y, np.array([1.0, 0.0, 0.0])), [0.20, 0.25, 0.30]),
        "bad fixture",
    )
    p, rr, oracle, missing = inputs()
    reports = {}
    for label, anchor in (("raw", rr[HEADER]), ("oracle", oracle)):
        current = rr | {HEADER: anchor}
        reports[label] = run(p, current, profile)
        if not reports[label]["feasible"]:
            current = {k: v for k, v in current.items() if FAMILY[k] in ("writer", "w1", "scalar")}
            reports[label + "_common"] = run(p, current, profile)
        if not profile:
            reports[label + "_probe"] = run(p, current, probe=True)
        print(label, reports[label].get("gain"), reports[label].get("rmse"), flush=True)
        if profile:
            break
    path = shelf.ROOT / ("response_profile.json" if profile else "response.json")
    with path.open("x") as out:
        json.dump(
            dict(
                scope=scope.report(),
                process=usage.process(),
                reports=reports,
                missing=missing,
                target=TARGET,
                pins=PINS,
                scalar=SCALAR,
                prior=RECEIPT,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                allow_evaluation=False,
                promotion=False,
            ),
            out,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    path.chmod(0o444)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest(), usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope, parser.parse_args().profile)
