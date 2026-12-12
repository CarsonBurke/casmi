"""Signed weight spectra of the inverse, without spectra, catalogues or model inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import tower
from scripts.discovery import challenge_issue, fit_projection, panel_ancestry, panel_spectra
from scripts.discovery import refit_model_data as data
from scripts.discovery import rotation_grade_issue as rotation
from scripts.discovery.refit_model_data import require


def energy(gram, *, keep=256):
    """Squared singular value participation and best rank-keep approximation error."""
    values = torch.linalg.eigvalsh(gram.double()).flip(0)
    require(torch.isfinite(values).all() and values[0] > 0 and values[-1] >= -1e-5 * values[0], "bad Gram")
    # A roundoff-scale negative eigenvalue of a squared map carries no energy.
    values = values[values > 0]
    p = values / values.sum()
    return dict(
        rank=float(1 / p.square().sum()),
        top4=float(p[:4].sum()),
        tail=float(p[keep:].sum()),
    )


def product(left, right, *, keep=256):
    """Given AᵀA and BBᵀ, summarize AB in the common inner dimension."""
    # AᵀA = C Cᵀ. Then Bᵀ Aᵀ A B and Cᵀ B Bᵀ C have equal nonzero spectra.
    root = torch.linalg.cholesky(left.double())
    return energy(root.T @ right.double() @ root, keep=keep)


def residual(m, initial):
    """Remove the scalar remnant of the initialized table, including isotropic shrinkage."""
    initial_flat = initial.view(-1)
    scale = m.view(-1).dot(initial_flat) / initial_flat.dot(initial_flat)
    direction = m - scale * initial
    return direction, float(scale), float((direction.norm() / m.norm()).square())


def report(state, initial):
    m, odds = state["mass"], state["log_odds.weight"]
    w, q = state["structure.0.weight"], state["query.weight"]
    require(
        initial.shape == m.shape
        and m.shape[1] == odds.shape[1] == q.shape[1]
        and w.shape == (q.shape[0], odds.shape[0]),
        "unexpected geometry",
    )
    change, scale, fraction = residual(m, initial)
    a, b = (m.T @ m).double(), (odds.T @ odds).double()
    c = (change.T @ change).double()
    del change
    d = (w @ w.T).double()
    q = q.double()
    return dict(
        width=m.shape[1],
        initial_scale=scale,
        residual_fraction=fraction,
        mass=energy(a),
        odds=energy(b),
        query=energy(q @ q.T),
        structure=energy(d),
        mass_residual=energy(c),
        explicit=product(a, b),
        residual_explicit=product(c, b),
        learned=product(q @ a @ q.T, d),
    )


def inspect(trainer, pin, names, make):
    root = trainer.ROOT / "fit"
    doc = rotation.read_receipt(root / "fit.json", pin)
    rotation.fixed.check_recipe(doc, fit_projection._binding(), trainer.ARMS)
    path = root / "weights.pt"
    ref = panel_ancestry.Parent(**doc["parent"])
    require(
        doc["contract"] == trainer.contract()
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["allow_promotion"] is False
        and Path(ref.artifact) == path
        and Path(ref.receipt) == root / "producer.json",
        "wrong fit or ancestry",
    )
    before = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": ref}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == before[2], "different weights")
    bank = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(bank) == tuple(trainer.ARMS), "wrong checkpoint registry")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37883)
        initial = make(names[0])
    output = {name: report(bank[name], initial.mass.detach()) for name in names}
    require(before == panel_ancestry._identity(path), "changed archive")
    return output


def main():
    from scripts.discovery import challenge_fit, rotation_fit

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    pin = parser.parse_args().fit
    require(
        data.digest(tower.__file__) == "b136133552abef69e8ee0ddf4ca2e43526d607d8dcbed4c83ec2272b4e378849",
        "changed spectral model",
    )
    torch.set_num_threads(grant())
    with usage.Scope() as scope:
        results = inspect(rotation_fit, challenge_issue.ROTATION_FIT, ("pair",), rotation.round_models.make)
        results.update(inspect(challenge_fit, pin, ("tower", "joint"), challenge_fit.make))
    print(
        json.dumps(
            dict(
                code=data.digest(__file__),
                fit=pin,
                baseline=challenge_issue.ROTATION_FIT,
                results=results,
                scope=scope.report(),
                usage=usage.process(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
