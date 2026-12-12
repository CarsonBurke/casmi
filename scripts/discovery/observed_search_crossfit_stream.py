"""Stream authenticated alternate responses through the matching held readout."""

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
from scripts.discovery import observed_search_crossfit_extend as extension
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_crossfit_values as compact
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def axes(doc):
    root = fit_routes.ROOT / doc["input"]
    header = root / "receipt.json"
    require(
        root.absolute() == root.resolve()
        and not header.is_symlink()
        and data.digest(header) == extension.SOURCE,
        "wrong input release",
    )
    info = json.loads(header.read_bytes())
    require(
        info["binding"] == fit_routes.binding()
        and info["edges"] == doc["total"]
        and info["size"] == fit_routes.N,
        "different input policy",
    )

    def get(k):
        path = root / k
        require(not path.is_symlink() and data.digest(path) == info["files"][k], "wrong route field")
        return np.memmap(path, dtype=fit_routes.FIELDS[k], mode="r")

    groups = get("group")
    require(data.sha(groups) == doc["axes"]["group"], "different group order")
    return get("counts"), groups, get("channels")


def partition(out, counts, channels, covered, prior, public_counts, declared):
    seen = np.repeat(covered, counts)
    physical = (channels & 1) != 0
    reusable = physical & ~seen
    signed = np.repeat(~covered, public_counts)
    require(
        len(seen) == len(out) == len(physical)
        and seen.sum() == len(prior)
        and len(signed) == len(declared)
        and signed.sum() == reusable.sum(),
        "incomplete route split",
    )
    out[seen] = prior
    out[reusable] = declared[signed]
    return np.flatnonzero(~(seen | physical)).astype(np.int32)


def evaluate(
    out, at, owner, groups, grid, context, physical, fold, coefficients, *, device="cuda", chunk=262144
):
    def upload(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    # Upload a single descriptor table. Repeated host gathers would dominate
    # the two narrow frequency and chemistry matrix operations.
    atom = upload(grid.formula.copy())
    banned = obs.exclusions("fit")
    require(
        len(grid.off) == len(grid.reps) + 1 and np.all(np.diff(grid.off) >= grid.reps),
        "invalid catalogue bounds",
    )
    start = grid.off[:-1]
    last = start + grid.reps
    visible = grid.reps - (np.searchsorted(banned, last) - np.searchsorted(banned, start))
    inventory = upload(visible)
    inputs = upload(context.copy())
    weights = {k: upload(w.copy()) for k, w in coefficients.items()}
    sums = np.zeros(4, np.int64)
    for i in range(0, len(at), chunk):
        sl = slice(i, i + chunk)
        dest = at[sl]
        source = groups[dest]
        root = owner[dest]
        idx = upload(source, torch.int32)
        design = model.arm_view(
            model.build(
                atom.index_select(0, idx),
                inventory.index_select(0, idx),
                inputs.index_select(0, upload(root, torch.int32)),
                upload(physical[sl]),
            ),
            "products",
        ).contiguous()
        result = torch.empty(len(source), device=device)
        held = fold[root]
        for j, w in weights.items():
            local = np.flatnonzero(held == j)
            if not len(local):
                continue
            selected = upload(local, torch.int64)
            result.index_copy_(0, selected, design.index_select(0, selected).mv(w))
            sums[j - 1] += len(local)
        out[dest] = result.cpu().numpy()
    require(sums.sum() == len(at), "incomplete held projection")
    return sums.tolist()


@torch.inference_mode()
def issue(scope, pin):
    started = perf_counter()
    code = data.digest(__file__)
    binding = control.binding()
    physical, doc = extension.load(pin)
    counts, groups, channels = axes(doc)
    owner = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    require(data.sha(owner) == doc["axes"]["owner"], "wrong owner order")
    old, _ = control.receipt(doc["previous"])
    prior = compact.load_values(doc["previous"], old["input"], doc["prior"])
    public = control.columns()
    declared = cf.declared(control.FIT, public)
    covered = np.zeros(len(counts), bool)
    covered[doc["covered"]] = True
    grid = obs.catalogue()
    fold = cf.assignments()
    coefficients = cf.load(control.FIT)
    with TemporaryDirectory(dir=control.ROOT) as tmp:
        stage = Path(tmp) / "prices"
        stage.mkdir()
        path = stage / "products.npy"
        out = np.lib.format.open_memmap(path, mode="w+", shape=groups.shape, dtype=np.float32)
        at = partition(out, counts, channels, covered, prior, public.counts, declared)
        require(
            data.sha(at) == doc["included"]
            and len(at) == len(physical)
            and len(at) + len(prior) + doc["declared"] == len(groups),
            "wrong opportunity order",
        )
        t = cf.fit.timing()
        held = evaluate(out, at, owner, groups, grid, public.context, physical, fold, coefficients)
        stop = cf.fit.timing()
        require(np.isfinite(out).all(), "nonfinite increments")
        require(np.array_equal(out[covered[owner]], prior), "changed prior issue")
        require(np.array_equal(out[(channels & 1) != 0], declared), "changed declared increments")
        stats = dict(
            n=len(counts),
            total=len(out),
            previous=len(prior),
            declared=doc["declared"],
            projected=len(at),
            held=held,
            setup=t - started,
            issue=stop - t,
            gpu=cf.fit.gpu(),
        )
        print(stats, flush=True)
        out.flush()
        del out
        require(code == data.digest(__file__) and binding == control.binding(), "changed issuer")
        report = dict(
            binding=binding,
            issuer=code,
            projection=pin,
            input=doc["input"],
            previous=doc["previous"],
            axes=doc["axes"],
            stats=stats,
            bytes=path.stat().st_size,
            sha256=data.digest(path),
            usage=usage.process(),
            scope=scope.report(),
        )
        header = stage / "receipt.json"
        header.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        price = data.digest(header)
        stage.rename(control.ROOT / price)
    compact.load_values(price, doc["input"], len(groups))
    print(price, report["usage"], report["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("projection")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.projection)
