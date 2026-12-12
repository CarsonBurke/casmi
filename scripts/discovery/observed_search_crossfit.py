"""Four disjoint-family product likelihoods and aligned held predictions."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_data as issued
from scripts.discovery import observed_search_fit as fit
from scripts.discovery import panel_nested, transfer_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_products_crossfit_20261212")
FOLDS = (1, 2, 3, 4)
FOLD_PIN = "fbde688d14e669cdd2d4e39bb751aeeda971d6b133bc162d693d077aa1f4d8de"


def assignments():
    plan = panel_nested.Plan()
    fold = transfer_fit.folds(plan)
    axis = plan._a
    active = axis.assignment[axis.family] != 0
    family = axis.family[active]
    require(
        not transfer_fit.FOLD.is_symlink()
        and data.digest(transfer_fit.FOLD) == FOLD_PIN == data.sha(fold)
        and tuple(np.unique(fold)) == FOLDS
        and len(fold) == len(family) == 70_902
        and data.sha(axis.owners[active]) == transfer_fit.fit_projection.OWNERS_SHA,
        "unexpected family assignment",
    )
    for i in FOLDS:
        require(
            not np.intersect1d(family[fold == i], family[fold != i]).size,
            "training family crosses held group",
        )
    return fold


def proof():
    return dict(
        schema="casmi.discovery.crossfit.products.v1",
        learner=fit.source(),
        input=issued.PINS["fit"],
        plan=data.PLAN,
        folds=FOLD_PIN,
        columns=list(model.PHYSICS),
        issuer=data.digest(__file__),
        modules={m.__name__: data.digest(m.__file__) for m in (fit, transfer_fit, panel_nested)},
        allow_promotion=False,
    )


def reorder(folds, counts):
    """Group owners and variable-length rows into contiguous held-out intervals."""
    require(
        folds.ndim == 1
        and counts.shape == folds.shape
        and np.all(counts > 0)
        and tuple(np.unique(folds)) == FOLDS,
        "bad fit rows",
    )
    order = np.argsort(folds, kind="stable")
    positions = np.r_[0, np.bincount(folds)[1:].cumsum()]
    size = counts[order]
    old = np.r_[0, counts.cumsum()]
    new = np.r_[0, size.cumsum()]
    rows = np.arange(old[-1]) + np.repeat(old[order] - new[:-1], size)
    return order, rows, positions, new[positions]


def without(x, a, b):
    return torch.cat((x[:a], x[b:]), dim=0)


def likelihood(offset, counts, target):
    owner = torch.repeat_interleave(
        torch.arange(len(counts), device=counts.device), counts, output_size=len(offset)
    )
    return model.Fit.from_arrays(offset, owner, counts, target)


def design(x, grid):
    """Identical product descriptors to the full fit, omitting unused priors."""
    counts = fit.upload(x.counts, torch.int64)
    owner = torch.repeat_interleave(
        torch.arange(len(counts), device="cuda"), counts, output_size=len(x.visible)
    )
    context = fit.upload(x.features.context, torch.float32)
    visible = fit.upload(x.visible, torch.float32)
    rows = torch.empty((len(owner), len(model.PHYSICS)), device="cuda")
    for i in range(0, len(owner), 262144):
        sl = slice(i, i + 262144)
        rows[sl] = model.arm_view(
            model.build(
                fit.upload(grid.formula[x.group[sl]], torch.float32),
                visible[sl],
                context[owner[sl]],
                fit.upload(x.features.values[sl], torch.float32),
            ),
            "products",
        )
    offset = visible.log() + fit.upload(x.evidence, torch.float32)
    return rows, offset


def crossfit(x, folds, matrix, offset):
    order, slots, boundaries, cell = reorder(folds, x.counts)
    perm = torch.as_tensor(slots, device=matrix.device)
    u = matrix.index_select(0, perm)
    prior = offset.index_select(0, perm)
    targets = x.target[order]
    counts = torch.as_tensor(x.counts[order], device=u.device, dtype=torch.int64)
    out = torch.empty_like(prior)
    results = {}
    for j, name in enumerate(FOLDS):
        a, b = map(int, boundaries[j : j + 2])
        i, k = map(int, cell[j : j + 2])
        train = np.r_[order[:a], order[b:]]
        held = order[a:b]
        require((folds[train] != name).all() and (folds[held] == name).all(), "invalid fold")
        y = torch.as_tensor(np.r_[targets[:a], targets[b:]], device=u.device, dtype=torch.int64)
        f = likelihood(without(prior, i, k), without(counts, a, b), y)
        coeff, trace = model.solve(without(u, i, k), f)
        out[i:k] = u[i:k].mv(coeff.to(u.dtype))
        results[str(name)] = dict(
            train=len(train),
            held=len(held),
            trained=int(f.active.sum()),
            rows=k - i,
            held_owner_hash=data.sha(held),
            train_owner_hash=data.sha(train),
            coefficients=coeff.tolist(),
            trace=trace,
        )
    result = torch.empty_like(out)
    result[perm] = out
    return result, results


@torch.inference_mode()
def issue(scope):
    root = ROOT / "fit"
    require(not root.exists() and not root.is_symlink(), "existing fit")
    binding = proof()
    fold = assignments()
    x = issued.fit()
    grid = obs.catalogue()
    start = fit.timing()
    matrix, offset = design(x, grid)
    t = fit.timing()
    increments, table = crossfit(x, fold, matrix, offset)
    u = fit.timing()
    f = likelihood(offset, fit.upload(x.counts, torch.int64), fit.upload(x.target, torch.int64))
    n = int(f.active.sum())
    require(n == 70901 and torch.isfinite(increments).all().item(), "invalid physical predictions")
    before = float(model.moments(offset, f)[0]) / n
    after = float(model.moments(offset + increments, f)[0]) / n
    report = dict(
        n=len(x.counts),
        exposed=len(increments),
        active=n,
        original=before,
        held=after,
        build=t - start,
        solve=u - t,
        gpu=fit.gpu(),
    )
    print(report, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        out = stage / "increment.npy"
        np.save(out, increments.cpu().numpy(), allow_pickle=False)
        require(binding == proof(), "changed issuer")
        doc = dict(
            proof=binding,
            folds=table,
            report=report,
            sha256=data.digest(out),
            bytes=out.stat().st_size,
            groups=data.sha(x.group),
            counts=data.sha(x.counts),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print(data.digest(root / "receipt.json"), doc["usage"], doc["scope"], flush=True)


def receipt(pin):
    path = ROOT / "fit" / "receipt.json"
    require(not path.is_symlink() and data.digest(path) == pin, "changed products fit")
    doc = json.loads(path.read_bytes())
    require(
        doc["proof"] == proof()
        and tuple(map(int, doc["folds"])) == FOLDS
        and doc["report"]["active"] == 70901
        and sum(x["held"] for x in doc["folds"].values()) == 70902,
        "wrong excluded family model",
    )
    return doc


def load(pin):
    """One length-30 coefficient vector per excluded nested family fold."""
    rows = receipt(pin)["folds"]
    weights = {int(k): np.asarray(v["coefficients"], np.float64) for k, v in rows.items()}
    for w in weights.values():
        require(w.shape == (len(model.PHYSICS),) and np.isfinite(w).all(), "invalid coefficients")
        w.flags.writeable = False
    return weights


def declared(pin, x):
    """Read the signed held increments only on their exact declared FIT axis."""
    doc = receipt(pin)
    path = ROOT / "fit" / "increment.npy"
    require(
        doc["counts"] == data.sha(x.counts)
        and doc["groups"] == data.sha(x.group)
        and not path.is_symlink()
        and data.digest(path) == doc["sha256"],
        "changed cell inventory",
    )
    values = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        values.shape == x.group.shape and values.dtype == np.float32 and np.isfinite(values).all(),
        "invalid increments",
    )
    return values


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
