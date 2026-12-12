"""Train the physical likelihood and list correction on the same authenticated FIT rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi.eval.transfer import checked
from casmi.inverse import list_calibration as model
from scripts.discovery import conditional_innovation_fit as base
from scripts.discovery import list_calibration_data as inputs
from scripts.discovery.refit_model_data import require, sha

ROOT = inputs.ROOT
MODULE = "scripts.discovery.list_calibration_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = base.BATCH, base.EPOCHS
METRICS = base.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
DATA = "aec76cf3ea40c3e624a8c8827d85ee4f7cc1596515c35dcbee73e7bf250fefb6"


def declaration(root):
    return base.event_fit.declaration(TRIAL, root)


def contract():
    previous = base.contract()
    upstream = dict(**previous["upstream"], list_data=DATA)
    cfg = base.event_fit.contract(TRIAL, upstream, model, inputs, base)
    require(
        upstream["menu"] == inputs.MENU
        and upstream["target"] == inputs.TARGET
        and base.PRIOR == inputs.PRIOR,
        "wrong priors",
    )
    return dict(cfg, ancestor=previous)


def training_table(stats):
    d = json.loads(checked(ROOT / "training.json", DATA).read_bytes())
    require(d["binding"] == inputs.binding() and not d["promotion"], "changed inputs")
    table = base.training_table(stats)
    require(
        d["prior"] == sha(table.offsets.joint) and d["groups"] == sha(table.groups.cpu().numpy()),
        "wrong signed competition",
    )
    with np.load(checked(ROOT / "training.npz", d["payload"]), allow_pickle=False) as f:
        for k in ("packed", "environment", "public"):
            setattr(table, "list_" + k, base.path_device._upload(f[k]))
    labels = base.fit_routes_target.load(inputs.TARGET)
    y = base.route_training.linked_targets(table, labels, inputs.TARGET)
    table.list_weight = model.weight(table.list_packed, base.path_device._upload(y))
    table.proof = dict(table.proof, list_data=DATA)
    return table


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = base.parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        parts = net(*args)
    score = net.rank(
        table.prior[ids],
        table.native[ids],
        rows.restore(parts),
        table.groups[ids],
        table.list_packed[ids],
        table.list_environment[ids],
        table.list_public[ids],
    )
    invalid = base.parent.invalid(args)
    if arm != "enriched":
        return base.cleavage_fit.objective(score, target, active), invalid
    keep = active & (target < score.size(1))
    chosen = torch.where(keep, target, 0)
    nll = F.cross_entropy(score, chosen, reduction="none") * table.list_weight[ids]
    return torch.stack(
        (torch.where(keep, nll, 0).sum(), ((score.argmax(1) == chosen) & keep).sum(), keep.sum())
    ), invalid


if __name__ == "__main__":
    base.main(TRIAL)
