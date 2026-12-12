"""Score all signed menus with one spectrum encoding per owner and quadrature view."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import atom_ion as model
from casmi.inverse import atom_quadrature as quadrature
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import atom_ion_train as train
from scripts.discovery import atom_measurement_release as scans
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def encode(net, physical):
    available = np.diff(physical.owner_offsets) > 0
    require(available.any(), "empty measurements")
    # Empty rows retain their index but never contribute to scores.
    ids = torch.as_tensor(np.where(available, np.arange(len(physical)), available.argmax()), device="cuda")
    q = quadrature.Quadrature(physical, "cuda")
    return [net.measurements(q.get(ids, view)) for view in range(quadrature.VIEWS)]


def score(net, table, menu, views, profile):
    live = torch.as_tensor(np.flatnonzero(menu.valid.ravel()), device="cuda")
    widths = torch.bucketize(table.lengths(live), torch.tensor(train.BUCKETS, device="cuda"))
    counts = widths.bincount(minlength=len(train.BUCKETS)).tolist()
    require(len(counts) == len(train.BUCKETS), "oversize molecule")
    batches = live[widths.argsort()].split(counts)
    out = torch.zeros((len(issue.ARMS), menu.valid.size), device="cuda")
    timings = {}
    for length, positions in zip(train.BUCKETS, batches, strict=True):
        if not len(positions):
            continue
        size = min(2048, 65536 // length)
        if profile:
            positions = positions[: 4 * size]
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for chunk in positions.split(size):
            z = net.molecules(table.gather(chunk, length))
            owner = chunk // menu.valid.shape[1]
            total = 0
            for s in views:
                local = model.Spectra(*(a.index_select(0, owner) for a in s))
                total = total + torch.stack(net.scores(z, local)).squeeze(-1)
            out[:, chunk] = total / len(views)
        stop.record()
        stop.synchronize()
        timings[length] = [len(positions), counts[train.BUCKETS.index(length)], start.elapsed_time(stop)]
    print(menu.role, timings, flush=True)
    if not profile:
        return dict(zip(issue.ARMS, out.cpu().numpy().reshape(-1, *menu.valid.shape), strict=True))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    profile = args.action == "profile"
    fit = read_receipt(train.ROOT / "fit.json", args.fit)
    path = train.ROOT / "model.pt"
    require(fit["binding"] == train.binding() and digest(path) == fit["model"], "wrong fit")
    proof = dict(fit=args.fit, model=fit["model"], code=digest(__file__), views=quadrature.VIEWS)
    train.refit_model.configure()
    with usage.Scope() as scope:
        start = perf_counter()
        net = model.AtomIon()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        net.eval().requires_grad_(False).cuda()
        axes = dict(menus.products(), w1=menus.w1())
        predictions = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
                physical = scans.load(source)
                views = encode(net, physical)
                for role in roles:
                    menu = axes[role]
                    require(np.array_equal(menu.owners, physical.owners), "wrong acquisition axis")
                    require((np.diff(physical.owner_offsets)[menu.valid.any(1)] > 0).all(), "missing scans")
                    table = graphs.load(role, graphs.PINS[role], menu)
                    predictions[role] = score(net, table, menu, views, profile)
                    del table
                del views
        if not profile:
            require(proof["code"] == digest(__file__) and fit["binding"] == train.binding(), "source drift")
            print("sealed", issue.publish("context", axes, predictions, proof))
    print(
        json.dumps(
            dict(
                seconds=perf_counter() - start,
                process=usage.process(),
                scope=scope.report(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )


if __name__ == "__main__":
    main()
