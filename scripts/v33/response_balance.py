"""Frozen raw v10 plus odd single-acquisition residuals trained on paired observations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as base
from scripts.v33 import response_balance_graph as graph

ROOT = Path("data/tmp/v34_balance_20261211")
PHYSICAL = Path("data/tmp/v34_physics_transfer_20261211")
PHYSICAL_SHA = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
GRAPH_SHA = "b2b90ff968fae9e6be004d4ca9928da127cf39d736ef3ea29f1110f228f05955"
CONTROL_SHA = "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb"
PHYS = ("balance", "assignment", "joint", "retain")
STARTS = ("raw", "conditional")
ARMS = STARTS + PHYS + ("raw_graph", "conditional_graph")


def coordinates(values):
    """Response and common preference from X-minus-Y predictions on s and t."""
    return (values[::2] - values[1::2]) * 0.5, (values[::2] + values[1::2]) * 0.5


def objective(beta, a, b, r0, v0, w, arm):
    """Convex objective. Counterpart evidence enters only while constructing the loss."""
    r = r0 if a is None else r0 + a @ beta
    v = v0 + b @ beta
    loss = np.zeros_like(r)
    dr = np.zeros_like(r)
    dv = np.zeros_like(v)
    if arm in ("single", "assignment", "balance", "joint"):
        loss += np.logaddexp(0, -r - v) + np.logaddexp(0, -r + v)
        left, right = expit(-r - v), expit(-r + v)
        dr -= left + right
        dv += right - left
    if arm in ("assignment", "joint"):
        loss += np.logaddexp(0, -2 * r)
        dr -= 2 * expit(-2 * r)
    if arm in ("balance", "joint", "retain", "graph"):
        # Freeze the response at the reference value in this term so a wrong
        # response cannot evade the penalty by increasing its own magnitude.
        q = -np.abs(r0)
        loss += np.logaddexp(0, q + v) + np.logaddexp(0, q - v) - 2 * np.logaddexp(0, q)
        dv += expit(q + v) - expit(q - v)
    if arm == "retain":
        scale = 1 + np.abs(r0)
        d = (r - r0) / scale
        loss += 0.5 * d * d
        dr += d / scale
    grad = b.T @ (w * dv) + pc.RIDGE * beta
    if a is not None:
        grad += a.T @ (w * dr)
    return float(w @ loss + 0.5 * pc.RIDGE * (beta @ beta)), grad


def fit_arm(arm, offset, z, weight):
    require(
        arm in (*PHYS, "graph", "single")
        and len(offset) == 2 * len(weight)
        and len(z) == (len(weight) if arm == "graph" else len(offset))
        and (weight > 0).all()
        and all(np.isfinite(x).all() for x in (offset, z, weight)),
        "Invalid paired fit data",
    )
    a, b = (None, z) if arm == "graph" else coordinates(z)
    opt = minimize(
        objective,
        np.zeros(z.shape[1]),
        args=(a, b, *coordinates(offset), weight, arm),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5, "maxcor": 30},
    )
    require(opt.success and np.isfinite(opt.x).all(), f"Failed {arm}: {opt.message}")
    return {"beta": opt.x.tolist(), "loss": float(opt.fun), "steps": int(opt.nit)}


def design(control, names, x):
    ref = pc.predict(control, names, x)
    keep = pc.arm_indices(names, "conditional")
    z = np.ascontiguousarray((x[:, keep] / np.asarray(control["scale"])[keep]).clip(-8, 8))
    return {k: ref[k] for k in STARTS}, z


def fit(control, names, x, graph_diff, weight):
    reference, z = design(control, names, x)
    rms = np.sqrt((graph_diff**2).mean(0))
    scale = np.where(rms > 1e-8, rms, 1.0)
    models = {name: fit_arm(name, reference["raw"], z, weight) for name in PHYS}
    for name in STARTS:
        models[name + "_graph"] = fit_arm("graph", reference[name], graph_diff / scale, weight)
    return {"graph_scale": scale.tolist(), "ridge": pc.RIDGE, "arms": models}


def score(model, control, names, x, graph_diff):
    """Each row stands alone. The same drawing potential applies under every spectrum."""
    require(len(x) == len(graph_diff) and np.isfinite(graph_diff).all(), "Misaligned graph control")
    out, z = design(control, names, x)
    for arm in PHYS:
        out[arm] = out["raw"] + z @ np.asarray(model["arms"][arm]["beta"])
    for initial in STARTS:
        arm = initial + "_graph"
        potential = np.asarray(model["arms"][arm]["beta"]) / np.asarray(model["graph_scale"])
        out[arm] = out[initial] + graph_diff @ potential
    require(all(np.isfinite(v).all() for v in out.values()), "Nonfinite predictions")
    return out


def graph_differences(receipt, filename, n):
    a = np.load(checked(graph.ROOT / filename, receipt["files"][filename]), mmap_mode="r", allow_pickle=False)
    require(a.shape == (n, 2, len(receipt["names"])) and a.dtype == np.float32, "Graph axes changed")
    return a[:, 0].astype(float) - a[:, 1].astype(float)


def transfer():
    adapter = json.loads(checked(graph.ADAPTER / "receipt.json", graph.TRANSFER).read_bytes())
    physical = json.loads(checked(PHYSICAL / "receipt.json", PHYSICAL_SHA).read_bytes())
    require(
        physical["training"] == base.RECEIPT
        and physical["transfer"] == graph.TRANSFER
        and tuple(physical["global_channels"]) == pc.GLOBAL
        and tuple(physical["obs_channels"]) == pc.OBS,
        "Mismatched physics transfer",
    )
    off = np.load(checked(graph.ADAPTER / "off.npy", adapter["files"]["off.npy"]), allow_pickle=False)
    obs, g = [
        np.load(checked(PHYSICAL / k, physical["files"][k]), mmap_mode="r", allow_pickle=False)
        for k in ("obs.npy", "global.npy")
    ]
    require(
        len(g) == 9212 and len(obs) == 355434 == off[-1] and len(off) == 9213,
        "Unexpected transfer dimensions",
    )
    return obs, g, off


def issue(folder, model, control, descriptor, obs, g, off, idx, kind):
    names, x, _, swaps = base.extract(obs, g, off, idx)
    predictions = score(model, control, names, x, descriptor)
    reversed_scores = score(model, control, names, -x, -descriptor)
    for k, v in predictions.items():
        require(np.array_equal(v, -reversed_scores[k]), "Graph swap changed magnitude")
        if kind == "transfer":
            v[np.diff(off)[idx] == 0] = 0
        else:
            predictions[k] = v.reshape(-1, 2)
    if kind == "diagnostic":
        for name in STARTS:
            delta = predictions[name + "_graph"] - predictions[name]
            require(
                np.allclose(delta[:, 0], delta[:, 1], rtol=0, atol=1e-12), "Graph control changed response"
            )
    path = folder / (kind + ".npz")
    with path.open("xb") as f:
        np.savez(f, **predictions)
    return {"sha256": base.digest(path), "shape": list(predictions["raw"].shape), "swap_checks": swaps}


def run():
    control = json.loads(checked(base.MODEL, CONTROL_SHA).read_bytes())
    counts = json.loads(checked(graph.ROOT / "receipt.json", GRAPH_SHA).read_bytes())
    require(
        control["bindings"] == base.bindings()
        and control["fit_pairs"] == 13646
        and counts["pairs"] == base.PAIR_SHA
        and counts["transfer"] == graph.TRANSFER,
        "Changed inputs",
    )
    pairs, obs, g, off = base.read()
    diff = graph_differences(counts, "observations.npy", len(pairs))
    p, idx = base.split(pairs, False)
    require(
        len(p) == 13646 and not (p["fold"] == 0).any() and np.all(idx[1::2] == idx[::2] + 1),
        "Training roles changed",
    )
    names, x, _, swaps = base.extract(obs, g, off, idx)
    require(
        np.array_equal(np.where((scale := np.sqrt((x * x).mean(0))) > 1e-8, scale, 1.0), control["scale"]),
        "Fit scale differs from control",
    )
    model = fit(control, names, x, diff[idx[::2] // 2], np.where(p["similarity"].to_numpy() >= 0.5, 4.0, 1.0))
    model.update(
        control=CONTROL_SHA,
        graphs=GRAPH_SHA,
        bindings=base.bindings(),
        code=base.digest(Path(__file__)),
        train_pairs=len(p),
        swaps=swaps,
    )
    ROOT.mkdir(exist_ok=False)
    artifact = ROOT / "frozen.json"
    artifact.write_text(json.dumps(model, allow_nan=False, indent=2) + "\n")
    frozen = base.digest(artifact)
    model = json.loads(checked(artifact, frozen).read_bytes())
    # All coefficients and scales are fixed before either cohort is projected.
    _, idx = base.split(pairs, True)
    diagnostic = issue(ROOT, model, control, diff[idx // 2], obs, g, off, idx, "diagnostic")
    other = graph_differences(counts, "transfer.npy", 9212)
    votes = issue(ROOT, model, control, other, *transfer(), np.arange(9212), "transfer")
    return dict(
        frozen=frozen,
        diagnostic=diagnostic,
        transfer=votes,
        transfer_physics=PHYSICAL_SHA,
        adapter=graph.TRANSFER,
        order="X minus Y on s,t then canonical column 0 minus 1 on Direct votes",
        allow_promotion=False,
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(usage=process(), scope=scope.report())
    with (ROOT / "receipt.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps(report))
