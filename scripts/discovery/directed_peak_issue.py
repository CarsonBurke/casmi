"""Replay a frozen peak reader on the two exposed raw products axes without labels."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from scripts.discovery import directed_peak_fit as fit
from scripts.discovery import directed_peak_table as inputs
from scripts.discovery import observed_physical_resolve
from scripts.discovery.peak_graph_issue import BASE, prior
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = inputs.ROOT
ARMS = ("scalar", "reader", "no_power", "no_sites", "matched")
ROLES = ("history", "prospective")


def reader(pin):
    p = ROOT / "train.json"
    require(digest(p) == pin, "wrong fit receipt")
    doc = json.loads(p.read_bytes())
    cfg = doc["policy"]
    path = ROOT / "reader.pt"
    require(
        cfg["trainer"] == digest(fit.__file__)
        and cfg["inputs"] == digest(inputs.__file__)
        and cfg["model"] == digest(fit.model.__file__)
        and cfg["marks"] == inputs.PINS["fit"]
        and digest(path) == doc["weights"],
        "changed training assets",
    )
    net = fit.model.Reader(cfg["width"], cfg["depth"]).cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return net


def data(role, menu, prices, doc):
    source = observed_physical_resolve.load(role)["products"].source
    require(
        sha(source.owners) == doc["owners"]
        and sha(source.values) == doc["peaks"]
        and sha(source.sites) == doc["sites"]
        and sha(source.index) == doc["index"]
        and np.array_equal(source.sid[source.index], menu.sid),
        "changed graph or scan assignments",
    )
    return inputs.load(role, doc, source.values, menu.groups, prices.astype(np.float64))


def matched(sites, count, group):
    """Replace directed messages only inside a composition × peak × route-count cell."""
    a, b = (16 * count).long().unbind(-1)
    keys = (group.long()[:, :, None] * 16384 + a * 128 + b).transpose(1, 2)
    keys, order = keys.sort(-1)
    x = sites.flatten(3).transpose(1, 2)

    def gather(z, index):
        return z.gather(2, index[..., None].expand(*index.shape, z.shape[-1]))

    x = gather(x, order).float()
    edge = keys[:, :, 1:] != keys[:, :, :-1]
    pos = torch.arange(keys.shape[2], device=x.device).expand_as(keys)
    start = torch.nn.functional.pad(edge, (1, 0), value=True)
    stop = torch.nn.functional.pad(edge, (0, 1), value=True)
    first = pos.masked_fill(~start, 0).cummax(2).values
    last = pos.masked_fill(~stop, keys.shape[2]).flip(2).cummin(2).values.flip(2)
    prefix = torch.nn.functional.pad(x.cumsum(2), (0, 0, 1, 0))
    mean = (gather(prefix, last + 1) - gather(prefix, first)) / (last - first + 1)[..., None]
    mean = torch.where((first == last)[..., None], x, mean)
    return gather(mean.to(sites.dtype), order.argsort(2)).transpose(1, 2).reshape_as(sites)


@torch.no_grad()
def corrections(net, table):
    live = (table.ions[..., 0] > 0).any(1) & (table.groups >= 0).any(1)
    rows = live.nonzero().flatten()
    arms = [table.price.clone() for _ in range(4)]
    for block in rows.split(fit.BATCH):
        if not len(block):
            continue
        batch = table.batch(block)
        for output, mode in zip(arms, ("full", "no_power", "no_sites", "matched"), strict=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if mode == "matched":
                    ions, sites, n, marks = batch
                    delta, _ = net(ions, matched(sites, n, table.groups[block]), n, marks)
                else:
                    delta, _ = net(*batch, mode=mode)
            output[block] = fit.model.normalized(table.price[block], table.groups[block], delta)
    return [a.cpu().numpy() for a in arms], len(table.price) - len(rows)


def run(pin):
    fit.refit_model.configure()
    net = reader(pin)
    proofs = {}
    for role, menus, prices, doc in prior():
        m = menus["products"]
        table = data(role, m, prices, doc)
        arms, skipped = corrections(net, table)
        del table
        scores = np.stack((prices, *arms))
        require(np.isfinite(scores).all() and not scores[:, ~m.valid].any(), "invalid scores")
        path = ROOT / f"{role}.npz"
        with path.open("xb") as f:
            np.savez(f, scores=scores, sid=m.sid, groups=m.groups)
        proofs[role] = dict(
            scores=sha(scores),
            rows=sha(m.sid),
            groups=sha(m.groups),
            owners=doc["owners"],
            archive=digest(path),
            no_support=skipped,
        )
    return dict(roles=proofs, base=BASE, fit=pin, arms=ARMS, program=digest(__file__), marks=inputs.PINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        report = run(parser.parse_args().pin)
    report.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    path = ROOT / "issue.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report)
