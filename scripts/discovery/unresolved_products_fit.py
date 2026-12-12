"""End-to-end unresolved product inference on the signed 40469 training competitions."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import torch

from casmi.inverse import unresolved_products as model
from scripts.discovery import cleavage_fit, event_fit
from scripts.discovery import conditional_innovation_fit as parent
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_unresolved_products_20261212")
MODULE = "scripts.discovery.unresolved_products_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
METRICS = parent.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    physical = parent.contract()
    cfg = event_fit.contract(TRIAL, physical["upstream"], model, parent, parent.model, model.ion_hazard)
    return dict(cfg, physical=physical, calibration="scalar", support="uniform-admitted")


@torch.no_grad()
def verify(table):
    """Validate every carrier's acquisition axes and one measured packed forward."""
    router = table.router
    rows = router.length.sum().item()
    require(rows + 1 == len(table.peaks), "wrong number of virtual carriers")
    actual = table.peaks[:-1]
    # Compare each pair of consecutive real profiles. Within a single
    # owner's run the adduct coordinate may change, the product order may not.
    adjacent = torch.ones(len(actual), device=actual.device, dtype=torch.bool)
    adjacent[router.start.long()] = False
    first, second = actual[1:], actual[:-1]
    mismatch = (first[:, :, :6] != second[:, :, :6]).any(2) | (first[:, :, 7:] != second[:, :, 7:]).any(2)
    require(not torch.any(mismatch & adjacent[1:, None]).item(), "different peak correspondence")
    order, _, cap = cleavage_fit.schedule(table.cost, EPOCHS, BATCH)
    ids = torch.as_tensor(order[0, 0], device=actual.device)
    physical, mapping = table.batch(ids, cap)
    args = parent.parent.features(table, mapping, physical)
    groups = table.groups[ids]
    require(
        torch.equal(mapping.valid, groups >= 0)
        and cap == table.sentinel
        and not parent.parent.invalid(args).item(),
        "invalid packed support",
    )
    torch.manual_seed(37883)
    net = make("formula").cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = parent.model.Reader.forward(net, *args)
        virtual = net(*args)
    require(torch.allclose(virtual.nominal, expected, atol=3.1e-5, rtol=1e-6), "different physical logits")
    restored = virtual.restore(mapping.address, mapping.valid)
    require(torch.equal(restored.nominal, mapping.restore(virtual.nominal)), "invalid restored nominal")
    without = model.marginalize(restored, groups, torch.zeros_like(restored.increments[:, 0]), net.policy)
    require(torch.equal(without, restored.nominal), "broken no-error limit")
    return rows


def training_table(stats):
    table = parent.training_table(stats)
    start = perf_counter()
    stats["carrier_count"] = verify(table)
    stats["parity_s"] = perf_counter() - start
    print("verified carriers", stats["carrier_count"], stats["parity_s"], flush=True)
    return table


def measure(net, arm, table, ids, cap, target, active):
    physical, mapping = table.batch(ids, cap)
    args = parent.parent.features(table, mapping, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        virtual = net(*args)
    events = virtual.restore(mapping.address, mapping.valid)
    groups = table.groups[ids]
    peaks = table.peaks.index_select(0, table.router.start.index_select(0, ids))
    emission = net.integrate(events, groups, peaks)
    score = net.price(table.prior[ids], table.native[ids], emission, groups)
    return cleavage_fit.objective(score, target, active), parent.parent.invalid(args)


if __name__ == "__main__":
    parent.main(TRIAL)
