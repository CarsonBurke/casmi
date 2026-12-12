"""Calibrate a graph energy on complete internal FIT formula rows, then seal prices."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize

from casmi import usage
from scripts.discovery import biosynthesis_fit as fit
from scripts.discovery.biosynthesis_inputs import ROLES, ROOT, checked
from scripts.discovery.refit_model_data import digest, require, sha

CALIBRATION = "ea6132b4d9540c0e30b173ae56864a6913940f07289a202d382e227c403b65b5"
RAW = ("position", "retrieved")
ARMS = ("scalar", "both", "placement", "menus", "permuted", *RAW)


def normalize(groups, start, candidate):
    """Restore every inventory's original marginal by segmented log summation."""
    out = np.zeros_like(start, dtype=np.float64)
    row, col = np.nonzero(groups >= 0)
    order = np.lexsort((groups[row, col], row))
    row, col = row[order], col[order]
    if not len(row):
        return out
    g = groups[row, col]
    boundary = np.r_[True, (g[1:] != g[:-1]) | (row[1:] != row[:-1])]
    ix = np.flatnonzero(boundary)
    old = np.logaddexp.reduceat(start[row, col].astype(np.float64), ix)
    z = candidate[row, col].astype(np.float64)
    new = np.logaddexp.reduceat(z, ix)
    out[row, col] = z + (old - new)[np.cumsum(boundary) - 1]
    require(
        np.allclose(old, np.logaddexp.reduceat(out[row, col], ix), rtol=0, atol=1e-10),
        "changed inventory mass",
    )
    return out


def negative(groups, delta):
    """Shuffle energies only among occupied positions with identical owner and group."""
    rng = np.random.default_rng(70902)
    out = np.zeros_like(delta)
    i, j = np.nonzero(groups >= 0)
    ordered = np.lexsort((groups[i, j], i))
    shuffled = np.lexsort((rng.random(len(i)), groups[i, j], i))
    out[i[ordered], j[ordered]] = delta[i[shuffled], j[shuffled]]
    return out


def calibrate(z, observed, features):
    """Fit one or two slopes by exact conditional score equations on the GPU."""
    rows = torch.arange(len(z), device=z.device)
    x = features.double()
    x = x - x[rows, observed][:, None, :]
    z = z.double() - z[rows, observed].double()[:, None]

    def objective(weights):
        adjusted = z + (x * fit.upload(weights)).sum(-1)
        lognorm = adjusted.logsumexp(1)
        p = (adjusted - lognorm[:, None]).exp()
        grad = (p[:, :, None] * x).sum(1).mean(0)
        values = torch.cat([lognorm.mean()[None], grad]).cpu().numpy()
        return values[0], values[1:]

    initial = np.zeros(x.shape[2])
    old = objective(initial)[0]
    sol = minimize(objective, initial, jac=True, method="BFGS", options=dict(gtol=1e-8))
    require(np.max(np.abs(sol.jac)) < 1e-6 and np.isfinite(sol.x).all(), "unresolved calibration")
    return dict(slopes=sol.x.tolist(), start=old, nll=float(sol.fun), gradient=sol.jac.tolist())


def prices(groups, scalar, energy, weights):
    a, b = weights["both"]["slopes"]
    combined = a * energy[..., 0] + b * energy[..., 1]
    values = dict(
        both=scalar + combined,
        placement=scalar + weights["placement"]["slopes"][0] * energy[..., 0],
        menus=scalar + weights["menus"]["slopes"][0] * energy[..., 1],
        permuted=scalar + negative(groups, combined),
        position=energy[..., 0],
        retrieved=energy[..., 1],
    )
    return dict(scalar=scalar, **{k: normalize(groups, scalar, v) for k, v in values.items()})


@torch.no_grad()
def project(pin):
    fit.refit_model.configure()
    record = json.loads(checked(ROOT / "training.json", pin).read_bytes())
    require(
        record["source"] == fit.PINS["fit"]
        and record["model"] == digest(fit.model.__file__)
        and record["program"] == digest(fit.__file__),
        "unbound networks",
    )
    networks = []
    for name in RAW:
        net = fit.model.Energy()
        net.load_state_dict(
            torch.load(
                checked(ROOT / f"{name}.pt", record[name]["weights"]), map_location="cpu", weights_only=True
            )
        )
        networks.append(net.eval().cuda())
    t = perf_counter()
    with np.load(
        checked(
            ROOT / "fit.npz", json.loads(checked(ROOT / "fit.json", fit.PINS["fit"]).read_bytes())["payload"]
        ),
        allow_pickle=False,
    ) as f:
        held = f["held"]
        fit_rows = sha(f["rows"][held])
        fit_sid = f["sid"]
        fit_sites = f["sites"]
    witness = json.loads(checked(ROOT / "calibration.json", CALIBRATION).read_bytes())
    require(
        witness["parent"] == fit.PINS["fit"] and witness["owners"] == fit_rows, "changed calibration roster"
    )
    with np.load(checked(ROOT / "calibration.npz", witness["payload"]), allow_pickle=False) as f:
        ix = f["index"]
        ids = np.r_[fit_sid, f["sid"]]
        all_sites = np.concatenate([fit_sites, f["sites"]])
        y = fit.upload(f["target"].astype(np.int64))
        z = fit.upload(f["score"])
    del fit_sites
    used, back = np.unique(ix, return_inverse=True)
    fit_order = np.argsort(ids[used])
    deploy, proof = fit.read("held")
    sid = deploy["sid"]
    take = np.searchsorted(ids[used][fit_order], sid).clip(max=len(used) - 1)
    aligned = ids[used][fit_order[take]] == sid
    require(
        np.array_equal(all_sites[used[fit_order[take[aligned]]]], deploy["sites"][aligned]),
        "crossed site representation",
    )
    position = fit_order[take]
    position[~aligned] = len(used) + np.arange((~aligned).sum())
    sites = np.concatenate([all_sites[used], deploy["sites"][~aligned]])
    del all_sites
    stats = dict(shared=int(aligned.sum()), drawings=len(sites), setup=perf_counter() - t)
    # Both heads read the same encoded drawing once, including duplicates across FIT and deployment.
    score = torch.empty((len(sites), 2), device="cuda")
    batch = 2048
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for i in range(0, len(sites), batch):
        span = slice(i, i + batch)
        x, adj = fit.model.drawing(fit.upload(sites[span]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j, net in enumerate(networks):
                score[span, j] = net(x, adj)
    b.record()
    require(torch.isfinite(score).all().item(), "nonfinite graph energy")
    stats["inference_s"] = a.elapsed_time(b) / 1000
    raw = score[fit.upload(back)]
    weights = {
        k: calibrate(z, y, raw[:, :, span])
        for k, span in (("placement", slice(0, 1)), ("menus", slice(1, 2)), ("both", slice(0, 2)))
    }
    outputs = {}
    energy = score[fit.upload(position)].cpu().numpy().astype(np.float64)
    for role in ROLES:
        loc = np.searchsorted(sid, deploy[f"{role}_sid"])
        require(np.array_equal(sid[loc], deploy[f"{role}_sid"]), "missing graph")
        values = prices(deploy[f"{role}_groups"], deploy[f"{role}_score"], energy[loc], weights)
        require(
            tuple(values) == ARMS and np.isfinite(np.stack(list(values.values()))).all(), "invalid scores"
        )
        outputs.update({f"{role}_{k}": v for k, v in values.items()})
    doc = dict(
        fit=pin,
        calibration=CALIBRATION,
        held=fit.PINS["held"],
        owners=proof["owners"],
        weights=weights,
        run=stats,
        time=perf_counter() - t,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        program=digest(__file__),
        model=record["model"],
    )
    return doc, outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        doc, values = project(parser.parse_args().pin)
        path = ROOT / "prices.npz"
        with path.open("xb") as f:
            np.savez(f, **values)
        path.chmod(0o444)
        doc.update(scores=digest(path), scope=scope.report(), process=usage.process())
        with path.with_suffix(".json").open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
        print(digest(path.with_suffix(".json")), doc)
