"""Score all catalogue positions using only frozen query encoders and their public bases."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse import refit
from casmi.inverse import trajectory_tied as tied
from scripts.discovery import (
    adaptive_issue,
    catalogue_trial,
    isomer_fit,
    join_issue,
    refit_spectra,
    rel_ions,
    trajectory_tied_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require

NAMES = tied.ARMS
ROOT = trajectory_tied_fit.ROOT
ISSUE = ROOT / "issue"


def binding(fit, bank, layout):
    previous = join_issue.control(bank, layout)
    spec = trajectory_tied_fit.contract()
    require(
        spec["base"] == isomer_fit.contract()
        and spec["rotation"] == previous["rotation"]
        and spec["architecture"] == "structure"
        and spec["arms"] == list(NAMES)
        and spec["transfer"]["receiver"] == rel_ions.RECEIVER,
        "changed transfer arms or measurements",
    )
    return dict(
        previous,
        fit=fit,
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=previous["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), previous["shape"][1]],
        model=spec["trainer"],
        issuer=data.digest(__file__),
        trial=data.digest(catalogue_trial.__file__),
        parent=data.digest(join_issue.__file__),
        contract=isomer_fit.contract_digest(spec),
        observations=spec["transfer"],
        latent=dict.fromkeys(NAMES, 1024),
    )


def load(plan, pin):
    models = TRIAL.load(trajectory_tied_fit, plan, pin)
    require(tuple(models) == NAMES, "wrong optimizer treatments")
    for name, model in models.items():
        require(
            kernel.can_share(model)
            and model.mass.shape == (tied.WIDTH, 1024)
            and model.query.weight.shape == (1024, 1024)
            and model.structure[0].weight.shape == (1024, refit.BITS)
            and torch.equal(model.transfer, models["both"].transfer),
            "wrong or different composite projections",
        )
        rows = model.mass[refit.WIDTH :].reshape(2, -1)
        require(tuple(rows.any(dim=1).tolist()) == tied.active(name), "changed treatment mask")
    return models


def extended(spectra, ions, basis):
    """Shared deterministic observation transform, independent of any candidate.

    An inactive branch is identically zero in that model's mass matrix. This
    permits a single input transform with exactly the same value for every arm.
    """
    physical = data.Inputs(spectra, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {})
    table = data.Device(physical, device=basis.device)
    require(len(ions) == len(spectra.owners), "mismatched ion axis")
    src = tied.Source(table.indices, table.weights, torch.tensor(ions, device=basis.device))
    return tied.extend_input(src.index, src.weights, src.predict(basis), "both")


def queries(models, physical, order):
    ions = rel_ions.load_receiver()
    require(
        ions.sha256 == rel_ions.RECEIVER
        and np.array_equal(physical.owners, ions.owners)
        and np.array_equal(np.sort(order), np.arange(len(ions)))
        and np.array_equal(np.diff(physical.owner_offsets), ions.values[:, 0, 9]),
        "unverified ion owner or scan support",
    )
    index, value = extended(physical, ions.values, models["both"].transfer)
    ids = torch.tensor(order, device=index.device)
    q = torch.empty((len(models), len(ids), refit.BITS + 1024), device=index.device)
    for start in range(0, len(ids), data.BATCH):
        part = slice(start, start + data.BATCH)
        ix, weight = index[ids[part]].long(), value[ids[part]].float()
        for j, m in enumerate(models.values()):
            q[j, part] = m.spectrum(ix, weight, kernel=kernel.base.KERNEL)[0]
    require(q.isfinite().all().item(), "missing or invalid query")
    return q


class Trial(catalogue_trial.Trial):
    @torch.inference_mode()
    def score(self, models, pairs, bank, layout, *, profile):
        physical = refit_spectra.load().for_fit(pairs)
        require(
            np.array_equal(physical.owners, bank.owners)
            and len(physical.scan) == 106004
            and layout.scores[-1] == kernel.stream.COMPARISONS,
            "changed receiver role",
        )
        q = queries(models, physical, layout.order)
        del physical
        end = len(bank.bits)
        stream = kernel.stream
        windows = (
            [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
            if profile
            else [(0, end)]
        )
        z, stats = adaptive_issue.sweep(tuple(q), models, stream.Stream(bank, layout), layout, windows)
        return None if profile else z, stats


TRIAL = Trial(ISSUE, NAMES, 1024)


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
