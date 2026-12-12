"""Fit shifted chemical response on the scalar-corrected four-pass raw FIT schedule."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import torch

from casmi.inverse import trajectory_shift as model
from scripts.discovery import cleavage_fit, event_fit
from scripts.discovery import conditional_innovation_fit as parent
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_shift_20261212")
MODULE = "scripts.discovery.trajectory_shift_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
METRICS = parent.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
measure = parent.measure


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = parent.contract()
    cfg = event_fit.contract(TRIAL, ancestor["upstream"], model, parent, parent.model)
    return dict(cfg, calibration="scalar", horizon=model.HORIZON, physical=ancestor)


@torch.no_grad()
def parity(table):
    """Verify both extents and both output channels before any signed updates."""
    order, _, cap = cleavage_fit.schedule(table.cost, EPOCHS, BATCH)
    ids = torch.as_tensor(order[0, 0], device=table.peaks.device)
    raw, rows = table.batch(ids, cap)
    args = parent.parent.features(table, rows, raw)
    graph = args[-1]
    require(cap == table.sentinel and not parent.parent.invalid(args).item(), "invalid parity inputs")
    twelve = model.transport(graph, 12)
    template = model.reference(graph.chemistry, graph.incoming, 12)
    require(torch.equal(twelve, template), "changed displacement field")
    six = model.transport(graph, 6)
    require(torch.equal(six, twelve[:, : 6 * model.CHANNELS]), "different short prefix")
    count = template.numel()
    del twelve, template, six
    torch.manual_seed(37883)
    net = make("twelve").cuda()
    reference = parent.make("scalar").cuda()
    baseline = {k: v for k, v in net.state_dict().items() if k in reference.state_dict()}
    reference.load_state_dict(baseline, strict=True)
    # Nonzero readouts ensure this is sensitive to an accidental changed directed state.
    for a, b in (
        (net.directed, reference.directed),
        (net.arc, reference.arc),
        (net.segment, reference.segment),
    ):
        torch.nn.init.normal_(a.weight, std=0.03)
        b.weight.copy_(a.weight)
    primary, _, _, second, *_ = args
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p, x = net.transform(primary, second, graph, "aligned")
        q, y = reference.transform(primary, second, graph, "aligned")
    require(
        torch.equal(p[1], q[1]) and torch.equal(x.roots, y.roots) and torch.equal(x.marks, y.marks),
        "failing scalar parity",
    )
    return count


def training_table(stats):
    result = parent.training_table(stats)
    started = perf_counter()
    stats["verified_displacements"] = parity(result)
    stats["check_s"] = perf_counter() - started
    print("shift parity", stats["verified_displacements"], stats["check_s"], flush=True)
    return result


if __name__ == "__main__":
    parent.main(TRIAL)
