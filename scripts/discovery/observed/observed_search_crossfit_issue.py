"""Fill newly acquired product evidence with the same family-excluded readout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_search_model as model
from scripts.discovery import fit_routes
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_crossfit as cf
from scripts.discovery import observed_search_crossfit_project as acquisition
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def issue_values(out, ix, table, grid, context, physical, fold, coefficients):
    r = table.routes
    device = "cuda"
    weights = {
        k: torch.as_tensor(x.copy(), device=device, dtype=torch.float32) for k, x in coefficients.items()
    }
    sums = np.zeros(4, np.int64)
    for i in range(0, len(ix), 262144):
        sl = slice(i, i + 262144)
        at = ix[sl]
        root = table.rows[r.owner[at]]
        x = model.arm_view(
            model.build(
                torch.as_tensor(grid.formula[r.group[at]], device=device, dtype=torch.float32),
                torch.as_tensor(r.visible[at], device=device, dtype=torch.float32),
                torch.as_tensor(context[root], device=device, dtype=torch.float32),
                torch.as_tensor(physical[sl], device=device, dtype=torch.float32),
            ),
            "products",
        ).contiguous()
        result = torch.empty(len(at), device=device)
        held = fold[root]
        for j, w in weights.items():
            local = np.flatnonzero(held == j)
            if len(local):
                chosen = torch.as_tensor(local, device=device)
                result.index_copy_(0, chosen, x.index_select(0, chosen).mv(w))
                sums[j - 1] += len(local)
        out[at] = result.cpu().numpy()
    require(int(sums.sum()) == len(ix), "incomplete held projection")
    return sums.tolist()


@torch.inference_mode()
def issue(scope, pin):
    started = perf_counter()
    code = data.digest(__file__)
    proof = control.binding()
    physical, doc = acquisition.load(pin)
    grid = obs.catalogue()
    table = fit_routes.load(doc["input"], grid)
    old = control.columns()
    covered, prior = control.previous(table, doc["previous"], grid)
    dest, slots, ix = control.known(table, covered, old)
    require(
        data.sha(ix) == doc["included"]
        and control.coordinates(table) == doc["axes"]
        and len(ix) == len(physical),
        "different fresh projection",
    )
    fold = cf.assignments()
    coeff = cf.load(control.FIT)
    declared = cf.declared(control.FIT, old)
    control.ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=control.ROOT) as tmp:
        stage = Path(tmp) / "order"
        stage.mkdir()
        file = stage / "products.npy"
        out = np.lib.format.open_memmap(file, mode="w+", dtype=np.float32, shape=table.routes.owner.shape)
        if prior is not None:
            out[covered[table.routes.owner]] = prior
        out[dest] = declared[slots]
        require(
            len(ix) + len(dest) + (0 if prior is None else len(prior)) == len(out),
            "missing physical ownership",
        )
        t = cf.fit.timing()
        counts = issue_values(out, ix, table, grid, old.context, physical, fold, coeff)
        stop = cf.fit.timing()
        require(np.isfinite(out).all(), "nonfinite product increment")
        stats = dict(
            n=len(table.rows),
            total=len(out),
            previous=0 if prior is None else len(prior),
            declared=len(dest),
            projected=len(ix),
            held=counts,
            setup=t - started,
            issue=stop - t,
            gpu=cf.fit.gpu(),
        )
        print(stats, flush=True)
        out.flush()
        del out
        require(code == data.digest(__file__) and proof == control.binding(), "changed issuer")
        report = dict(
            binding=proof,
            issuer=code,
            projection=pin,
            input=doc["input"],
            previous=doc["previous"],
            axes=doc["axes"],
            stats=stats,
            bytes=file.stat().st_size,
            sha256=data.digest(file),
            usage=usage.process(),
            scope=scope.report(),
        )
        header = stage / "receipt.json"
        header.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        price = data.digest(header)
        stage.rename(control.ROOT / price)
    require(
        np.array_equal(control.load(table, price)[dest], declared[slots]),
        "changed prior values",
    )
    print(price, report["usage"], report["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("projection")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.projection)
