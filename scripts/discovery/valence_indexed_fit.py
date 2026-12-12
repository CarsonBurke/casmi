"""Newton fit conditional on the measured 40783 best competition in each composition."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import valence_indexed as data
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "6608c6984dae71829aabb93808ee83d9c50353ccf90cb786afabba16d8d5670e"
PENALTY = 20.0
FITS = ("residual", "unseen", "short", "long", "projected", "standalone")
ROOT = data.ROOT


def load():
    root = ROOT / "data"
    doc = read_receipt(root / "receipt.json", PIN)
    require(doc["binding"] == data.binding(), "changed projection")
    return data.io.load(root / "rows.npz", doc["payload"]), doc


def geometry(z, base, beta):
    score = base + (z @ beta.float()).reshape_as(base)
    norm = score.logsumexp(1)
    loss = norm.double().sum() + 0.5 * PENALTY * (beta @ beta)
    probability = score.softmax(1)
    p = probability.flatten()
    row = (probability.unsqueeze(1) @ z.view(len(base), base.shape[1], -1)).squeeze(1)
    h = (z.T @ (z * p[:, None])).double() - (row.T @ row).double()
    g = (z.T @ p).double() + PENALTY * beta
    h.diagonal().add_(PENALTY)
    return loss, g, h


def fit(z, base):
    beta = torch.zeros(z.shape[1], device=z.device, dtype=torch.float64)
    n = len(base)
    for step in range(22):
        cost, g, h = geometry(z, base, beta)
        if step == 0:
            original = cost.item() / n
        h = (h + h.T) * 0.5
        delta = torch.linalg.solve(h, g)
        decrement = (delta @ g).item()
        require(decrement >= -1e-7, "negative curvature")
        if decrement / n < 5e-8:
            break
        current = base + (z @ beta.float()).view_as(base)
        direction = (z @ delta.float()).view_as(base)
        for k in range(13):
            fraction = 2.0**-k
            b = beta - fraction * delta
            trial = (current - direction * fraction).logsumexp(1).double().sum() + 0.5 * PENALTY * (b @ b)
            if trial.item() <= cost.item() - 0.05 * fraction * decrement:
                beta = b
                break
        else:
            raise ValueError("line search failed")
    require(decrement / n < 5e-8, "unconverged model")
    return beta, dict(steps=step, n=n, decrement=decrement / n, loss=cost.item() / n, initial=original)


def prepare(x, score, groups, targets, ids, device):
    used = np.flatnonzero(targets < score.shape[1])
    slots = targets[used].astype(np.int64)
    loc = ids[used]
    same = (loc >= 0) & (groups[used] == groups[used, slots, None])
    require((loc[np.arange(len(loc)), slots] >= 0).all(), "missing targets")
    base = np.where(same, score[used] - score[used, slots, None], -np.inf)
    a = torch.as_tensor(loc, dtype=torch.long, device=device)
    X = torch.as_tensor(x, device=device)[a]
    z = torch.as_tensor(base, device=device)
    X -= X[torch.arange(len(used), device=device), torch.as_tensor(slots, device=device), None]
    X.masked_fill_(~z.isfinite().unsqueeze(-1), 0)
    return X.flatten(0, 1), z


@torch.no_grad()
def run():
    torch.set_float32_matmul_precision("highest")
    bundle, doc = load()
    menu, scores, labels = data.table()
    require(sha(menu.sid) == doc["fit"] and sha(scores) == doc["prices"], "different competition")
    weight = read_receipt(data.prior.fit.ROOT / "prices.json", data.prior.LAW)
    original = np.array(weight["coef"])[1, 1 : 1 + data.D]
    x, z = prepare(bundle.features, scores, menu.groups, labels.target, bundle.fit, "cuda")
    del bundle, menu, scores
    raw = z.logsumexp(1).double().mean().item()
    require(abs(raw - 0.61839) < 0.00002, "conditional reference mismatch")
    matrix = torch.eye(data.D, device="cuda")
    report = {}
    for mode in FITS:
        if mode == "unseen":
            scale = matrix[:, 2::6]
        elif mode == "short":
            scale = matrix[:, :12]
        elif mode == "long":
            scale = matrix[:, 12:]
        elif mode == "projected":
            scale = torch.as_tensor(original[:, None], device="cuda", dtype=torch.float32)
        else:
            scale = matrix
        a = x @ scale
        sd = torch.linalg.vector_norm(a, dim=0) / (len(a) ** 0.5)
        sd.clamp_min_(1e-6)
        a /= sd
        base = torch.where(z.isfinite(), 0.0, z) if mode == "standalone" else z
        coef, info = fit(a, base)
        beta = scale.double() @ (coef / sd.double())
        report[mode] = dict(beta=beta.tolist(), **info)
        print(mode, info, flush=True)
        del a
    return dict(
        controls=PIN,
        report=report,
        program=digest(__file__),
        penalty=PENALTY,
        reader=data.reader.FIT_PIN,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        data.io.publish(ROOT / "fit.json", scope, **run())
