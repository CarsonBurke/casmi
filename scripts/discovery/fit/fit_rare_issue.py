"""Immutable TRAIN-only intervention tape for six source-membership effects."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from scripts.discovery import fit_prior_honest_fit as roots
from scripts.discovery import fit_prior_honest_train as train
from scripts.discovery import fit_rare as rare
from scripts.discovery import panel_nested, refit_model, rel_reader_data, transfer_fit, transfer_prior_lookup
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_fit_rare_20261212")
ISSUE = ROOT / "issue"
FIT = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
INPUTS = "c9dd7d161b7f6cc8146f7f0db10e6eaddf55219b1a596b1125ecb6ddfa9c6388"


def proof():
    return dict(
        schema="casmi.fit.rare.v1",
        prior=FIT,
        inputs=INPUTS,
        arms=list(rare.ARMS),
        fields=list(transfer_prior_lookup.MEMBERS),
        issuer=data.digest(__file__),
        code={m.__name__: data.digest(m.__file__) for m in (rare, roots, train, model, transfer_fit)},
        diagnostic=True,
        allow_promotion=False,
        allow_evaluation=False,
    )


def check_objective(design, live, target, w, logits, expected):
    """Check reported penalized inner-donor loss, including the leader anchor."""
    hit = target < live.size(1)
    centered = design[hit]
    centered.sub_(centered[:, :1].clone()).masked_fill_(~live[hit, ..., None], 0.0)
    scale = centered.square_().flatten(0, 1).mean(0)
    penalty = 0.5 * (w.double().square() * torch.where(scale > 0, scale, 1.0)).sum()
    z = logits[hit].masked_fill(~live[hit], -torch.inf)
    measured = (penalty - z.log_softmax(1).gather(1, target[hit, None]).double().sum()) / len(z)
    error = abs(float(measured) - expected)
    require(error < 1.0e-4, "direct calibration objective mismatch")
    return error


def calibrate(src, record, family):
    spec = record["binding"]
    table, y, parts = train.direct(src, roots.ROOT / f"fold{spec['receiver']}" / "fit.u32", family, spec)
    memory, active, features, inner = train.policy.crossfit(table, y, parts)
    state = torch.load(record["parent"]["artifact"], map_location="cpu", mmap=True, weights_only=True)
    require(
        inner == record["inner"]
        and torch.equal(active.cpu(), state["memory"]["active"])
        and torch.equal(memory.graph.cpu(), state["memory"]["graph"])
        and torch.equal(memory.interaction.cpu(), state["memory"]["interaction"]),
        "did not reproduce signed donor statistics",
    )
    w = state["joint"]["coeff"]
    require(
        record["models"]["joint"]["coeff"] == w.tolist() and w.shape == (45,),
        "different graph or public effect",
    )
    design = model.design("joint", table.scores, features, table.public)
    logits = model._linear(design, w.cuda())
    err = check_objective(design, table.live, y, w.cuda(), logits, record["models"]["joint"]["order"][-1])
    idx = table.index.cpu().numpy()
    step, report = rare.calibrate(
        logits.cpu().numpy(), table.live.cpu().numpy(), src.packed[idx, 6], y.cpu().numpy(), w[-6:].numpy()
    )
    require(
        report["support"]["original"]["truth"] == record["membership"]["reached"],
        "wrong source support among donors",
    )
    report.update(receiver=spec["receiver"], donor=spec["donor"], objective_error=err)
    return memory, active, step, report


def held(src, ids, memory, active, step, params):
    """No receiving witness, label, slot or other outcome is in the arguments."""
    upload = rel_reader_data.upload
    index = src.index[ids]
    aux = src.packed[index]
    table = SimpleNamespace(scores=upload(src.scores[ids]), index=upload(index), codes=src.codes)
    ions = upload(src.ions[ids])
    cells = model.ion_cells(ions, ions[..., 0] > 0).index_select(1, active)
    features = table.scores.new_empty((*table.scores.shape, 32))
    transfer_fit.apply(table, torch.arange(len(ids), device=active.device), cells, memory, features)
    coeff = torch.tensor(params["coeff"], device=active.device)
    outside = torch.tensor(params["outside"], device=active.device)
    design = model.design("joint", table.scores, features, upload(transfer_prior_lookup.decode(aux)))
    logits = model._linear(design, coeff)
    mask = table.index > 0
    bits = upload(aux[..., 6].astype(np.int32))
    misses = []
    for change in upload(step.astype(np.float32)):
        z = logits + change[bits]
        misses.append(model.null_features(z, mask, table.scores, ions) @ outside)
    z = logits.masked_fill(~mask, 0).cpu().numpy()
    odds = torch.stack(misses).cpu().numpy()
    require(np.isfinite(z).all() and np.isfinite(odds).all(), "invalid diagnostic odds")
    return z, odds, aux[..., 6]


@torch.inference_mode()
def issue(scope):
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "existing rare intervention")
    refit_model.configure()
    start = perf_counter()
    binding = proof()
    doc, folds, _ = roots.verify(FIT)
    require(doc["contract"]["inputs"] == INPUTS and data.digest(roots.ROOT / "fit.json") == FIT, "wrong fit")
    src = train.observations(INPUTS)
    axis = panel_nested.Plan()._a
    family = axis.family[axis.assignment[axis.family] != 0]
    prices = np.empty_like(src.scores)
    flags = np.empty(prices.shape, np.uint8)
    misses = np.empty((len(rare.ARMS), len(prices)), np.float32)
    shifts = np.empty((4, len(rare.ARMS), 64), np.float64)
    reports = []
    print("authenticated", perf_counter() - start, flush=True)
    for k, record in zip(roots.FOLDS, doc["fits"], strict=True):
        begin = perf_counter()
        spec = record["binding"]
        recipient = np.flatnonzero(folds == k)
        donor = folds == spec["donor"]
        require(
            spec["receiver"] == k
            and spec["donor"] == roots.roles.DONOR[k]
            and not np.intersect1d(family[recipient], family[donor]).size,
            "leaking direct assignment",
        )
        memory, active, step, report = calibrate(src, record, family[donor])
        report["calibration_s"] = perf_counter() - begin
        shifts[k - 1] = step
        prices[recipient], misses[:, recipient], flags[recipient] = held(
            src, recipient, memory, active, step, record["models"]["joint"]
        )
        report["total_s"] = perf_counter() - begin
        reports.append(report)
        print("role", k, report["objective_error"], report["total_s"], flush=True)
        del memory, active
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        path = stage / "interventions.npz"
        np.savez(path, prices=prices, flags=flags, misses=misses, shifts=shifts, folds=folds)
        require(proof() == binding, "changed source during issuance")
        outcome = dict(
            binding=binding,
            menu=src.doc["binding"]["menu"],
            owners=data.sha(src.owners),
            targets=src.doc["labels"],
            file=data.digest(path),
            reports=reports,
            elapsed=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(outcome, indent=2, allow_nan=False))
        stage.rename(ISSUE)
    print(
        "pin",
        data.digest(ISSUE / "receipt.json"),
        outcome["elapsed"],
        outcome["usage"],
        outcome["scope"],
        outcome["allocated"],
        outcome["reserved"],
    )


def load(pin):
    require(ISSUE.resolve() == ISSUE.absolute(), "wrong tape root")
    doc = read_receipt(ISSUE / "receipt.json", pin)
    path = ISSUE / "interventions.npz"
    require(
        doc["binding"] == proof() and not path.is_symlink() and data.digest(path) == doc["file"],
        "different intervention tape",
    )
    with np.load(path, allow_pickle=False) as f:
        arrays = SimpleNamespace(**{k: f[k] for k in f.files})
    require(
        arrays.prices.shape == arrays.flags.shape == (70902, 128)
        and arrays.misses.shape == (len(rare.ARMS), 70902)
        and arrays.shifts.shape == (4, len(rare.ARMS), 64)
        and (arrays.flags < 64).all()
        and np.array_equal(np.unique(arrays.folds), roots.FOLDS),
        "wrong diagnostic assignment",
    )
    return arrays, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
