"""Seal all receiver prices on the 40887 catalogue with paired scan projections."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import adaptive_issue, catalogue_trial, isomer_fit, join_issue, refit_spectra
from scripts.discovery import ion_depth as trainer
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_occupancy_grade as judge
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import digest, require

NAMES = trainer.ARMS


class Trial(catalogue_trial.Trial):
    @torch.inference_mode()
    def score(self, models, pairs, bank, layout, *, profile):
        physical = refit_spectra.load().for_fit(pairs)
        require(
            tuple(models) == NAMES
            and all(kernel.can_share(m) for m in models.values())
            and np.array_equal(physical.owners, bank.owners)
            and np.array_equal(np.sort(layout.order), np.arange(len(physical.owners)))
            and len(physical.scan) == 106004
            and layout.scores[-1] == kernel.stream.COMPARISONS,
            "changed receiver inventory",
        )
        scans = trainer.upload(physical, "cuda")
        table = data.Device(kernel._observations(physical, physical))
        ids = torch.as_tensor(layout.order, device="cuda")
        queries = torch.empty((len(models), len(ids), refit.BITS + self.learned), device="cuda")
        for lo in range(0, len(ids), data.BATCH):
            sl = slice(lo, lo + data.BATCH)
            index, w = table.observations(ids[sl])
            weights = torch.cat((w.float(), scans[ids[sl]]), dim=1)
            for i, model in enumerate(models.values()):
                queries[i, sl] = model.spectrum(index, weights, kernel=kernel.base.KERNEL)[0]
        require(torch.isfinite(queries).all().item(), "invalid query")
        del table, scans, physical
        end = len(bank.bits)
        stream = kernel.stream
        windows = (
            [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
            if profile
            else [(0, end)]
        )
        z, stats = adaptive_issue.sweep(tuple(queries), models, stream.Stream(bank, layout), layout, windows)
        return None if profile else z, stats


TRIAL = Trial(trainer.ROOT / "issue", NAMES, 1024)


def binding(fit, bank, layout):
    prior = join_issue.control(bank, layout)
    cfg = trainer.contract()
    require(
        cfg["rotation"] == prior["rotation"]
        and cfg["base"] == isomer_fit.contract()
        and cfg["spectral"] == 2048
        and cfg["structure"] == 1024,
        "different training support",
    )
    return dict(
        prior,
        fit=fit,
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), prior["shape"][1]],
        model=cfg["trainer"],
        issuer=digest(__file__),
        trial=digest(catalogue_trial.__file__),
        control_reader=digest(join_issue.__file__),
        contract=isomer_fit.contract_digest(cfg),
        observations=cfg["scans"],
        projections=dict(zip(NAMES, ["mean", "mean+depth"], strict=True)),
        latent=dict.fromkeys(NAMES, 1024),
    )


def load(plan, pin):
    return TRIAL.load(trainer, plan, pin)


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(TRIAL.issue, pin, proof), proof


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["grade"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--issue", required=True)
        parser.add_argument("--fit", required=True)
        args = parser.parse_args(sys.argv[2:])
        with usage.Scope() as scope:
            report = judge.run(sys.modules[__name__], args.issue, args.fit)
        report.update(process=usage.process(), scope=scope.report())
        path = trainer.ROOT / "grade.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print(path, digest(path), report["cells"]["all"]["scores"], report["scope"])
    else:
        TRIAL.run(description=__doc__, binding=binding, load=load)
