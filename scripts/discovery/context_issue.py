"""Evaluate the same fitted physical responses with and without the learned displacements."""

from __future__ import annotations

import sys

import torch

from scripts.discovery import (
    analog_memory_historical,
    cleavage_fit,
    event_issue,
    ion_bridge_live,
    rel_reader_data,
    transfer_prior,
)
from scripts.discovery import context_fit as TRAIN
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = TRAIN.ROOT / "issue"
ARMS = (
    "root",
    "donor",
    "context",
    "conditional",
    "erased_root",
    "erased_donor",
    "root_joint",
    "context_joint",
    "conditional_joint",
)
TRIAL = sys.modules[__name__]


def upstream(role):
    if role == "receiver":
        return TRAIN.binding(role)
    from scripts.discovery import analog_memory_historical_release

    require(role == "historical", "unknown decision role")
    return dict(**cleavage_fit.binding(role), archive=analog_memory_historical_release.PIN)


def binding(fit, role):
    require(role in event_issue.ROLES, "unknown decision role")
    return dict(
        schema="casmi.discovery.context.issue.v1",
        upstream=upstream(role),
        fit=fit,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        history=data.digest(analog_memory_historical.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


class Table(TRAIN.Table):
    def __init__(self, role):
        if role == "receiver":
            super().__init__(role)
            return
        require(role == "historical", "invalid role")
        cleavage_fit.Table.__init__(self, role)
        self.cost = self.store.cost
        x = analog_memory_historical.load()
        spec = upstream(role)
        require(
            x.role == role and x.menu == spec["menu"] and x.sha256 == spec["archive"],
            "changed historical references",
        )
        self.proof.update(spec)
        self.support = rel_reader_data.upload(x.values)
        TRAIN.check(self.support, self.prior.shape)
        self.colors = TRAIN.topology(ion_bridge_live.unique_sites())


def corrections(nets, table, ids, cap):
    args = table.context(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        root = nets["root"](*args)
        donor = nets["donor"](*args)
        physical, library = nets["context"].components(*args)
        combined = physical + library
        conditional = nets["conditional"](*args)
        erased_root = sum(nets["context"].components(*args, retain=False))
    scores = torch.stack(
        (root, donor, combined, conditional, erased_root, physical, root, combined, conditional)
    )
    return scores, args[0][0].overflow


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
