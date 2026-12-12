"""Seal acquisition-specific charge evidence before reading held labels."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import carrier_fraction, carrier_projection, peak_reprice
from scripts.discovery import carrier_contrast_fit as fit
from scripts.discovery import (
    observed_physical_resolve,
    peak_graph_issue,
    peak_multiplicity_issue,
    trajectory_site_issue,
)
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = fit.ROOT
ARMS = ("contrast", "ordinary", "no_charge", "no_environment", "displaced", "integer")
OUTPUTS = (*ARMS, "projected", "ordinary_projected")
CONTROL = peak_multiplicity_issue.CONTROL


def readers(pin):
    doc = json.loads(checked(ROOT / "train.json", pin).read_bytes())
    require(
        doc["program"] == digest(fit.__file__)
        and doc["reader"] == digest(fit.model.__file__)
        and doc["proof"]["price"] == fit.peak_graph_marks.FIT_TAPE
        and doc["proof"]["tree"] == fit.charge_flux_fit.PIN,
        "training drift",
    )
    models = {}
    for arm in fit.ARMS:
        path = checked(ROOT / (arm + ".pt"), doc["reports"][arm]["weights"])
        net = fit.model.Reader()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[arm] = net.eval().cuda()
    return models


def rival(price, group):
    """Strongest other candidate in the same formula or -1. Resolve ties by original order."""
    other = np.full(group.shape, -1, np.int32)
    for i in range(0, len(group), 128):
        r = slice(i, i + 128)
        g = group[r]
        same = (g[:, :, None] == g[:, None, :]) & (g[:, :, None] >= 0) & ~np.eye(g.shape[1], dtype=bool)
        chosen = np.where(same, price[r, None, :], -np.inf).argmax(2)
        other[r] = np.where(same.any(2), chosen, -1)
    return other


def panel(role, models, menu, prior, doc):
    v = observed_physical_resolve.load(role)["products"]
    src = v.source
    require(
        sha(src.sid[src.index]) == doc["rows"] == sha(menu.sid)
        and sha(src.owners) == doc["owners"]
        and sha(src.values) == doc["peaks"],
        "support drift",
    )
    t = trajectory_site_issue.EventTable(v, role=role, policy="products")
    fit.charge_flux_fit.attach(t, role)
    order, live, cap = fit.cleavage_fit.schedule(t.cost, 1, fit.BATCH)
    require(
        cap == t.sentinel and np.array_equal(np.sort(v.position[v.position >= 0]), np.flatnonzero(src.index)),
        "incorrect carrier schedule",
    )
    signal = torch.zeros((len(ARMS), src.index.size, 96), device="cuda")
    counts = torch.zeros((src.index.size, 96, 2), device="cuda", dtype=torch.int32)
    bad = torch.zeros((), device="cuda", dtype=torch.bool)
    for ids, valid in zip(order[0], live[0], strict=True):
        args = fit.features(t, fit.upload(ids))
        pos = v.position[ids]
        take = (pos >= 0) & valid[:, None]
        dest = fit.upload(pos[take].astype(np.int64))
        use = fit.upload(take)
        for j, name in enumerate(ARMS):
            mode = "full" if name in models else name
            net = models["ordinary" if name == "ordinary" else "contrast"]
            inputs = args
            if name == "integer":
                one, two = args[2:4]
                ratio1 = carrier_fraction.reconstruct(args[-2], one.whole[one.edge, 5])
                ratio2 = carrier_fraction.reconstruct(args[-1], two.whole[two.candidate, 5])
                inputs = (*args[:-2], ratio1, ratio2)
                mode = "full"
            with torch.autocast("cuda", dtype=torch.bfloat16):
                val, n = net(*inputs, mode=mode)
            signal[j].index_copy_(0, dest, val[use])
            if j == 0:
                counts.index_copy_(0, dest, n[use].int())
        bad.logical_or_(fit.invalid(args))
    require(not bad.item() and torch.isfinite(signal).all().item(), "invalid evidence")
    support = (counts > 0).any(-1)
    evidence = signal.sum(-1) * support.sum(-1).clamp_min(1).float().rsqrt()
    delta = evidence.view(len(ARMS), *prior.shape).cpu().numpy()
    projected = []
    sig = signal[:2].view(2, *prior.shape, 96)
    codes = counts.view(*prior.shape, 96, 2)
    prices = fit.upload(prior.astype(float))
    groups = fit.upload(menu.groups)
    for i in range(0, len(prior), 16):
        r = slice(i, i + 16)
        projected.append(carrier_projection.corrections(sig[:, r], codes[r], prices[r], groups[r]))
    delta = np.concatenate((delta, torch.cat(projected, 1).cpu().numpy()))
    require(not delta[:, ~menu.valid].any(), "nonzero padding")
    z = np.where(menu.valid, prior, -np.inf)
    prices = np.stack([np.where(menu.valid, peak_reprice.reprice(z, menu.groups, x), 0) for x in delta])
    other = rival(prior, menu.groups)
    at = fit.upload((np.arange(len(prior), dtype=np.int32)[:, None] * 128 + other.clip(min=0)).flatten())
    same = (counts == counts.index_select(0, at)).all(-1) & support & fit.upload(other.ravel() >= 0)[:, None]
    size = same.sum(1)
    strength = size.clamp_min(1).float().rsqrt()
    margin = torch.stack([((x - x.index_select(0, at)) * same).sum(1) * strength for x in signal])
    body = fit.io.save(
        ROOT / (role + ".npz"),
        scores=prices,
        margin=margin.view(len(ARMS), *prior.shape).cpu().numpy(),
        other=other,
        size=size.view(*prior.shape).cpu().numpy(),
    )
    return dict(rows=sha(menu.sid), groups=sha(menu.groups), owners=doc["owners"], digest=body)


@torch.no_grad()
def run(pin):
    fit.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = readers(pin)
    reports = {}
    for role, menus, prices, doc in peak_graph_issue.prior():
        reports[role] = panel(role, nets, menus["products"], prices, doc)
        print(role, reports[role], flush=True)
    return dict(
        control=CONTROL,
        fit=pin,
        program=digest(__file__),
        arms=OUTPUTS,
        projection=digest(carrier_projection.__file__),
        integer=digest(carrier_fraction.__file__),
        roles=reports,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        record = run(parser.parse_args().pin)
    fit.io.publish(ROOT / "issue.json", scope, **record)
