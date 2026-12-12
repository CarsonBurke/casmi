"""Joint contact-free FIT training with a differentiable charge population."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import charge_flux, charge_reader, charge_tree
from scripts.discovery import charge_tree_archive as archive
from scripts.discovery import conditional_innovation_fit as previous
from scripts.discovery import event_fit, path_archive
from scripts.discovery.refit_model_data import require

ROOT = archive.ROOT / "learned"
MODULE = "scripts.discovery.charge_flux_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = charge_reader.ARMS
BATCH, EPOCHS = previous.BATCH, previous.EPOCHS
METRICS = previous.METRICS
TRIAL = sys.modules[__name__]
make = charge_reader.Reader
PIN = "1a8dc9722fe058a6bb8b85147186251a1411514e6413f05a524a3b44348d7907"


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = previous.contract()
    policy = event_fit.contract(
        TRIAL,
        dict(**ancestor["upstream"], tree=PIN),
        charge_flux,
        charge_tree,
        charge_reader,
        archive,
        path_archive,
        previous,
    )
    return dict(policy, scalar=ancestor)


def attach(table, role):
    def stage(col):
        return previous.path_device._Bytes(col.size, table.context.words.device)

    col = archive.release(PIN, role)
    _, loaded, _ = col.read(stage)
    require(loaded.cursor == col.size == table.context.words.numel() * 2, "wrong native geometry")
    table.trees = loaded.data.view(torch.int32)
    return table


def training_table(stats):
    table = attach(previous.training_table(stats), "fit")
    table.proof = dict(table.proof, tree=PIN)
    return table


def features(table, rows, physical):
    args = previous.parent.features(table, rows, physical)
    route = previous.parent.geometry.fit_routes_table.Rows
    ids = rows.ids if isinstance(rows, route) else rows
    tree = charge_flux.tape(
        table.context,
        table.trees,
        table.store.index[ids],
        args[3].batch.whole,
        args[-1],
        table.cap[0],
        table.cap[2],
    )
    return (*args, tree)


def invalid(args):
    return previous.parent.invalid(args[:-1]) | (args[-1].bad != 0)


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    score = net.price(table.prior[ids], table.native[ids], rows.restore(delta), table.groups[ids])
    return previous.cleavage_fit.objective(score, target, active), invalid(args)


if __name__ == "__main__":
    previous.main(TRIAL)
