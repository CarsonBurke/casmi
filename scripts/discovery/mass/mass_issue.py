"""Separate m/z resolution from direct fingerprint supervision at fixed model size."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from casmi.inverse import refit
from scripts.discovery import adaptive_issue, catalogue_trial, isomer_fit, join_issue, refit_spectra
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_mass_grade_20261212")
ISSUE = ROOT / "issue"
ADAPTIVE_FIT = join_issue.ADAPTIVE_FIT
ADAPTIVE_ISSUE = join_issue.ADAPTIVE_ISSUE
NAMES = ("mass", "anchor", "joint")
PROJECTIONS = {"mass": "mass", "anchor": "original", "joint": "mass"}
LATENT = dict.fromkeys(NAMES, 1024)
ANCHOR_WEIGHT = 64 * (1 - 2048 / refit.BITS)
open_bank = kernel.open_bank


def arms():
    from scripts.discovery import mass_fit

    require(tuple(mass_fit.ARMS) == NAMES, "changed mass treatment order")
    return NAMES


def recipe():
    from scripts.discovery import mass_fit, mass_grid, mass_spectra

    cfg = mass_fit.contract()
    releases = (mass_spectra.FIT, mass_spectra.RECEIVER, mass_grid.PIN)
    require(
        cfg["base"] == isomer_fit.contract()
        and cfg["arms"] == list(arms())
        and cfg["trainer"] == data.digest(mass_fit.DRIVER)
        and cfg["projections"] == PROJECTIONS
        and cfg["anchor_weight"] == ANCHOR_WEIGHT
        and (cfg["mass_fit"], cfg["mass_receiver"], cfg["grid"]) == releases
        and len(set(releases)) == 3
        and all(len(pin) == 64 and all(c in "0123456789abcdef" for c in pin) for pin in releases),
        "changed projection, objective or unsigned grid",
    )
    return cfg


def binding(fit, bank, layout):
    from scripts.discovery import mass_grid, mass_spectra

    prior = join_issue.control(bank, layout)
    cfg = recipe()
    require(cfg["rotation"] == prior["rotation"], "changed training candidates")
    return dict(
        prior,
        fit=fit,
        adaptive_fit=ADAPTIVE_FIT,
        adaptive_issue=ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), prior["shape"][1]],
        model=cfg["trainer"],
        issuer=data.digest(__file__),
        trial=data.digest(catalogue_trial.__file__),
        control_reader=data.digest(join_issue.__file__),
        mass_reader=data.digest(mass_spectra.__file__),
        grid_reader=data.digest(mass_grid.__file__),
        contract=isomer_fit.contract_digest(cfg),
        mass_fit=cfg["mass_fit"],
        mass_receiver=cfg["mass_receiver"],
        grid=cfg["grid"],
        anchor_weight=cfg["anchor_weight"],
        observations="original+mass",
        projections=PROJECTIONS,
        latent=LATENT,
    )


def validate_models(models):
    require(tuple(models) == NAMES, "wrong model registry")
    for name, model in models.items():
        require(
            kernel.can_share(model)
            and model.mass.shape == (refit.WIDTH, 1024)
            and model.log_odds.weight.shape == (refit.BITS, 1024)
            and model.query.weight.shape == (1024, 1024)
            and model.structure[0].weight.shape == (1024, refit.BITS),
            f"changed Structure projection for {name}",
        )


def load(plan, pin):
    from scripts.discovery import mass_fit

    recipe()
    models = TRIAL.load(mass_fit, plan, pin)
    validate_models(models)
    return models


def tape(pin, fit):
    proof = binding(fit, *open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


def _channel_power(x, suffix):
    counts = np.add.reduceat(~suffix, x.indptr[:-1], dtype=np.int32)
    require(np.all((counts > 0) & (counts <= 128)), "changed m/z token budget")
    square = np.square(x.values[~suffix], dtype=np.float64)
    power = np.add.reduceat(square, np.r_[0, counts[:-1].cumsum()])
    return np.diff(x.indptr) - counts, power


def receiver(plain):
    from scripts.discovery import mass_spectra

    x = mass_spectra.load_receiver()
    observed = kernel._observations(plain, x)
    require(
        x.sha256 == mass_spectra.RECEIVER
        and plain.sha256 == refit_spectra.RECEIPT_SHA
        and x.width == plain.width == refit.WIDTH == 65536
        and np.diff(x.indptr).max() <= refit_spectra.MAX_TOKENS == 640
        and not np.array_equal(x.indices, plain.indices),
        "wrong mass receiver or unchanged mass grid",
    )
    # Only the first 32,768 indices encode the fine m/z channel. A global
    # re-normalization or a shift across an owner boundary changes the treatment.
    a = plain.indices >= 32768
    b = x.indices >= 32768
    old_count, old_power = _channel_power(plain, a)
    new_count, new_power = _channel_power(x, b)
    require(
        np.array_equal(old_count, new_count)
        and np.array_equal(plain.indices[a], x.indices[b])
        and np.array_equal(plain.values.view(np.uint32)[a], x.values.view(np.uint32)[b]),
        "changed coordinates outside fine fragment mass",
    )
    require(np.max(np.abs(old_power - new_power)) <= 2e-6, "changed m/z channel power")
    return observed


def encode(models, physical, order, *, device="cuda"):
    """Upload each signed projection once. The two mass treatments share observations only."""
    grid = receiver(physical)

    def adapter(name, plain):
        return grid if PROJECTIONS[name] == "mass" else plain

    return kernel.queries(
        models, physical, order, adapter=adapter, device=device, width=refit.BITS + LATENT["mass"]
    )


class MassTrial(catalogue_trial.Trial):
    __slots__ = ()

    @torch.inference_mode()
    def score(self, models, pairs, bank, layout, *, profile):
        validate_models(models)
        x = refit_spectra.load().for_fit(pairs)
        stream = kernel.stream
        require(
            np.array_equal(x.owners, bank.owners)
            and len(x.scan) == 106004
            and layout.scores[-1] == stream.COMPARISONS,
            "changed measurement or candidate population",
        )
        q = encode(models, x, layout.order)
        del x
        end = len(bank.bits)
        windows = (
            [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
            if profile
            else [(0, end)]
        )
        z, stats = adaptive_issue.sweep(tuple(q), models, stream.Stream(bank, layout), layout, windows)
        return None if profile else z, stats


TRIAL = MassTrial(ISSUE, NAMES, 1024)

if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
