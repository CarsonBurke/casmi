"""Cold CPU profile and independent comparison for a privately staged candidate release."""

import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path("data/tmp/discovery_observed_physical_20261212").resolve()
RAW = Path("data/raw/competition").resolve()
PROFILE = "5492b1bc8f6599b80faad23e1023bb6b8ded177739bf50f7f873709e39bde8d0"
AUTHORITY = "166f2425e02ca47b7c96e555664ce6fcb446eb59076b728ca4e353509cdf161f"


def check(root, pin, work):
    t = perf_counter()
    os.chdir(work)
    pins = runpy.run_path(str(root / "run.py"))["install"](root, pin, work)
    import numpy as np
    import torch

    from casmi.inverse import cleavage_pack
    from scripts.discovery import observed_early_apply as plan
    from scripts.discovery import observed_early_rank as ranking
    from scripts.discovery import observed_early_stream as stream
    from scripts.discovery import observed_physical_runtime as program
    from scripts.discovery import runtime
    from scripts.discovery.observed_bundle import require, verified

    print("cold", perf_counter() - t, torch.__version__, np.__version__, flush=True)
    grid, bank = program.measurements(root, pins, RAW / "test.parquet")
    layout = runtime.Layout(bank)
    require(ranking.rank is runtime, "uncertified prefix")
    print("observations", perf_counter() - t, len(bank.ids), layout.rows, flush=True)
    t0 = perf_counter()
    ctx, response = program.observed_search_deploy.prepare(bank.search, grid)
    coefficients = program.observed_search_deploy.weights(root / "products.npy")
    print("product", perf_counter() - t0, ctx.shape, response.shape, coefficients.shape, flush=True)
    # Profile only occupied physical intervals with a compact caller-owned term buffer.
    coeff = program.weight(root, pins, "transfer")["joint"]["coeff"].numpy()
    tile = stream.TILE
    subset = np.unique(bank.sid[np.linspace(0, len(bank.sid) - 1, 64, dtype=int)] // tile).tolist()
    axis = plan.Axis(bank.sid, layout, np.zeros((len(bank.ids), plan.early.VOCAB), np.float32))
    tiles = plan.Tiles(axis)

    def prepare(a, b):
        lo, hi = np.searchsorted(bank.sid, [a, b])
        return bank.sid[lo:hi] - a, tiles.spans(a)

    def count(left, rows, codes, lengths, prices, span):
        return (span[3] - span[2]).sum()

    t0 = perf_counter()
    stats = stream.stream(
        root, pins, plan.early.public_table(coeff[-12:]), prepare, count, workers=2, selected=set(subset)
    )
    print("graph sample", perf_counter() - t0, len(subset), stats, flush=True)
    ref = ROOT / "reference"
    doc = json.loads(verified(ref / "receipt.json", PROFILE))

    def columns(name, digest):
        with np.load(io.BytesIO(verified(ref / (name + ".npz"), digest)), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    values = columns("profile", doc["profile"])
    draws = columns("drawing", doc["inputs"]["sha256"])
    sid = draws["sid"][values["raw"]]
    require(
        np.array_equal(bank.ids, values["ids"]) and np.array_equal(bank.search.ions.values, values["ions"]),
        "measured raw owner and ions",
    )
    t0 = perf_counter()
    v = program.physical(root, pins, sid, bank.search.ions.values)
    for k, x in draws.items():
        require(np.array_equal(getattr(v, k), x), "different graph " + k)
    for k in ("owner", "position", "index", "values", "hit_off", "hits", "channel", "heavy", "isotope"):
        require(np.array_equal(getattr(v, k), values[k]), "different physical " + k)
    print("physical", perf_counter() - t0, v.index.shape, len(v.hits), flush=True)
    expanded, cost = cleavage_pack._layout(v, v.sites)
    from scripts.discovery import cleavage_fit

    order, live, cap = cleavage_fit.schedule(cost, 1, cleavage_fit.BATCH)
    ids = np.asarray([cost.sum(1).argmax()], np.int32)
    cuts, hits = cost[ids[0]]
    batch = cleavage_pack.reference(v, v.sites, ids, int(cuts), int(hits))
    x = torch.as_tensor(v.values[ids])
    a, b = program.features(batch, x, v.index.shape[1], False)
    net = program.cleavage.Reader(paired=True)
    net.load_state_dict(program.weight(root, pins, "paired"))
    with torch.no_grad():
        y = net.eval()(batch, a, b, x[:, 0, 9], v.index.shape[1], x.size(1)).numpy()
    require(np.isfinite(y).all() and np.array_equal(v.restore(v.index), values["raw"]), "bad score")
    print("fallback CPU", y.shape, order.shape, cap, perf_counter() - t, flush=True)


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        check(ROOT / "bundle", sys.argv[1], Path(tmp))
    print(usage["process"](), scope.report())
