"""Isolated C-only check of the DB-entropy rounding hypothesis on the signed visible sweep."""

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

audit = runpy.run_path("scripts/discovery/observed/observed_writer_verify.py")
ROOT, require, digest, usage = [audit[k] for k in ("ROOT", "require", "digest", "usage")]
OUTPUT = ROOT.parent / "discovery_portable_c_20261212/test"
SOURCE = Path(__file__).resolve()
EARLY = "a1ec503074bec64050ff6c9ebbab8e164ceff96123ce410286f418446728912c"
NATIVE = "e90ace4ee23de8af3e2ab4c442289348566f95903ef85609d219e3faf8b56878"


def run(work):
    source, seal = audit["sources"]()["c"]
    require(digest(source) == seal, "changed visible C")
    service, root, pins, _ = audit["mount"]["install"](work, audit["RELEASE"])
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from scripts.discovery import observed_early_rank, runtime
    from scripts.discovery.observed_writer_score import Structure

    def tape(folder, name, pin, key):
        receipt = json.loads(audit["checked"](folder / "receipt.json", pin))
        require(digest(folder / name) == receipt["files"][key]["sha256"], "wrong native tape")
        return np.load(folder / name, allow_pickle=False, mmap_mode="r")

    early = ROOT.parent / "discovery_observed_early_20261212/sweep"
    z = tape(ROOT.parent / "discovery_observed_product_20261212/visible", "native.npy", NATIVE, "native.npy")
    catalog = service.scalar.catalog
    grid, bank = catalog.measurements(root, pins, audit["RAW"] / "test.parquet")
    layout = runtime.Layout(bank)
    cert = service.Certificates(root / "identity", pins["identity"])
    with torch.inference_mode():
        coeff = float(catalog.terms(root, pins, bank)[1][0])
        orders, _ = observed_early_rank.order(
            bank,
            layout,
            z,
            tape(early, "test.npy", EARLY, "test"),
            tape(early, "public.npy", EARLY, "public"),
            coeff,
            cert,
            cert.resolve,
            arms=("late",),
        )
        search = SimpleNamespace(
            ids=bank.ids,
            routes=bank.search.routes,
            layout=layout,
            z=z[0],
            menu=catalog.submission.menu(orders, 0),
        )
        model = runtime.restore(root / "inverse.pt", pins["inverse"])
        scorer = Structure.encode(
            runtime, model, bank.search, admitted=runtime.encode(model, bank.search.sparse, layout)
        )
    table = service.inventory.Table.read(
        root / "drawn", pins["drawn"], grid, bank.search.banned, root / "graph", pins["graph"]
    )
    c = service.completion
    with threadpool_limits(limits=2, user_api="blas"):
        dual = c.prepare(search)
    old = c.rank
    results = {}

    def capture(g, req, ledger, raw, models):
        for key, val in vars(req).items():
            if key != "db":
                require(np.array_equal(val, getattr(dual, key)), "changed request " + key)
        diff = np.abs(req.db - dual.db)
        results["db_changed"] = (diff > 0).sum(0).tolist()
        results["db_maximum"] = diff.max(0).tolist()
        print("DB discrepancy", results, flush=True)
        single = old(g, req, ledger, raw, models)
        alternate = old(g, dual, ledger, raw, models)
        with np.load(source, allow_pickle=False) as f:
            for k in ("index", "native", "formula", "off", "raw", "gain"):
                require(
                    np.array_equal(getattr(single, k), f[k]) and np.array_equal(getattr(alternate, k), f[k]),
                    "different " + k,
                )
            baseline = f["before"]
        with (OUTPUT / "rounding.npz").open("xb") as out:
            np.savez(out, one=single.before, two=alternate.before, original=baseline)
        results["arrays"] = digest(OUTPUT / "rounding.npz")
        for name, values in (("one", single.before), ("two", alternate.before)):
            d = np.abs(values - baseline)
            results[name] = dict(
                changed=int(np.count_nonzero(d)),
                owners=int(np.any(d > 0, axis=1).sum()),
                maximum=float(d.max()),
                rms=float(np.sqrt(np.mean(d * d))),
            )
        return single

    c.rank = capture
    c.propose(root, pins, grid, search, scorer, table, service.grant())
    return dict(
        source=seal,
        program=digest(SOURCE),
        release=audit["RELEASE"],
        native=NATIVE,
        early=EARLY,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        **results,
    )


if __name__ == "__main__":
    start = perf_counter()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = run(Path(tmp))
    result.update(scope=scope.report(), usage=usage["process"](), elapsed=perf_counter() - start)
    receipt = OUTPUT / "rounding.json"
    with receipt.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(receipt), result)
