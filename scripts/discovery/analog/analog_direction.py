"""Resolve assignment-sensitive and exchangeable measured-neighbor evidence."""

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import analog_geometry_fit as fit
from scripts.discovery import analog_geometry_grade as previous
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_analog_direction_20261212")
K = fit.kernel.K
N = fit.N
THRESHOLD = 0.60
ARMS = ("base", "conditional", "symmetric", "centered", "screened", "density", "vote")
PAIRS = tuple((k, "base") for k in ARMS[1:]) + (("conditional", "symmetric"), ("screened", "centered"))


def project(geometry, gram, signals, active):
    """Return symmetric, centered and joint weighted-vote tensors from the same donor geometry."""
    d, s, c, _, coarse = (signals * active[:, :, None]).unbind(2)
    weight = (d + s) * coarse
    w = weight / weight.sum(1, keepdim=True).clamp_min(1.0e-20)
    y = torch.stack((w, d, s, c, weight.sqrt()), dim=2)
    average = y.sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)[..., None]
    average = average * active[:, :, None]
    k = geometry.permute(0, 3, 1, 2) * active[:, None, None]
    g = gram.permute(0, 3, 1, 2) * (active[:, :, None] & active[:, None, :])[:, None]
    covariance = g + fit.JITTER * torch.eye(k.size(-1), device=k.device, dtype=k.dtype)
    a = k @ torch.linalg.inv_ex(covariance)[0]
    confidence = (a * k).sum(-1, keepdim=True)
    symmetric = torch.cat((a @ average[:, None], confidence), dim=-1)
    centered = a @ (y - average)[:, None]
    vote = k[:, -1] @ w[:, :, None]
    return symmetric.transpose(1, 2).flatten(2), centered.transpose(1, 2).flatten(2), vote


def mask(scores, valid):
    return np.where(valid, scores, 0.0)


def issue():
    ROOT.mkdir(exist_ok=True)
    data, train, target, base = fit.read()
    old = previous.restore()
    baseline = np.vstack([v[1]["base"] for v in old.values()])
    require(np.array_equal(base, baseline), "changed baseline")
    original = np.vstack([v[1]["conditional"] for v in old.values()])
    path = fit.ROOT / "fit.json"
    require(digest(path) == previous.PIN, "unrecognized model")
    params = json.loads(path.read_bytes())["optimization"]["conditional"]["coefficients"]
    ok = data["sid"] >= 0
    keep = np.flatnonzero(target < K)
    require(len(keep) == 65960 and ok[keep, target[keep]].all(), "wrong training support")

    def upload(x):
        return torch.as_tensor(x, device="cuda")

    z = upload(np.where(ok[keep], train[keep], -np.inf))
    y = upload(target[keep].astype(np.int64))
    rows = upload(keep)
    with np.load(fit.ROOT / "geometry.npz", allow_pickle=False) as f:
        geometry = upload(f["geometry"])
    gram = upload(data["gram"]).float() / fit.kernel.SCALE
    signals = upload(data["features"])
    active = upload(data["rows"] >= 0)
    n = len(ok)
    full = torch.empty((n, K, 30), device="cuda")
    contrast = torch.empty((n, K, 25), device="cuda")
    votes = torch.empty((n, K, 1), device="cuda")
    highest = torch.empty_like(active, dtype=torch.float)
    scores = dict(base=base, conditional=original)
    stats = {}

    def apply(x, coefficients):
        return (x[N:].double() @ upload(np.asarray(coefficients, np.float64))).cpu().numpy()

    for screened in (False, True):
        for i in range(0, n, fit.TILE):
            s = slice(i, i + fit.TILE)
            x = geometry[s].float() / fit.kernel.SCALE
            if not screened:
                highest[s] = x[:, :, :, -1].amax(1)
            live = active[s] if not screened else active[s] & (highest[s] < THRESHOLD)
            sym, delta, vote = project(x, gram[s], signals[s], live)
            full[s], contrast[s], votes[s] = sym, delta, vote
        if not screened:
            symmetric = base + apply(full, params)
            scores["symmetric"] = mask(symmetric, ok[N:])
            verify = mask(
                symmetric + apply(contrast, np.asarray(params).reshape(5, 6)[:, :5].ravel()), ok[N:]
            )
            error = float(np.abs(verify - original).max())
            require(error < 0.0002, "conditional decomposition failed")
        fits = {"screened": contrast, "density": full, "vote": votes} if screened else {"centered": contrast}
        for name, design in fits.items():
            coefficients, meta = fit.fit(design[rows], z, y)
            scores[name] = mask(base + apply(design, coefficients), ok[N:])
            stats[name] = meta
            print(name, {k: v for k, v in meta.items() if k not in ("coefficients", "scales")}, flush=True)
    require(tuple(scores) == ARMS and all(np.isfinite(v).all() for v in scores.values()), "bad issuance")
    contact = highest.max(1).values.cpu().numpy()
    with (ROOT / "orders.npz").open("xb") as f:
        np.savez(f, **scores, contact=contact[N:])
    return dict(
        issuer=digest(__file__),
        previous=previous.PIN,
        previous_grade=digest(previous.__file__),
        contrasts=PAIRS,
        detection=THRESHOLD,
        error=error,
        fit_contact={str(k): int((contact[keep] >= k).sum()) for k in (THRESHOLD, 1.0)},
        sha=digest(ROOT / "orders.npz"),
        optim=stats,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    path = ROOT / "orders.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["reserved"], doc["error"], doc["fit_contact"], doc["scope"], doc["process"])
