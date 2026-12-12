"""Project newly admitted offers under identity and transported measurements."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import inverse_edit_expand as e
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import digest, require

PIN = "f2267b1d5e06065a9a0b735faead3fe315a76f5667fa3199151ee3f0952006e1"
FOLDER = e.ROOT / "stage"
issue = e.wide.issue


def recipe():
    return dict(
        input=PIN,
        staging=e.recipe(),
        prior=issue.binding(),
        issuer=digest(__file__),
        device=digest(data.__file__),
    )


def queries(models, route, base, begin, end, chunks):
    code = torch.empty(
        (base[end] - base[begin], issue.refit.BITS + models[0].query.out_features), device="cuda"
    )
    offset = begin
    for item in chunks:
        a, b = item["begin"], item["end"]
        if not begin <= a < end:
            continue
        path = FOLDER / f"{a}.npz"
        require(a == offset and b <= end and digest(path) == item["pin"], "bad feature order")
        with np.load(path) as shard:
            ptr, words = shard["offsets"], shard["packed"]
        require(ptr[-1] == len(words) and len(ptr) == base[b] - base[a] + 1, "different measurement")
        sparse = SimpleNamespace(
            owners=range(len(ptr) - 1),
            indptr=ptr,
            indices=(words & 65535).astype(np.int32),
            values=(words & 0xFFFF0000).view(np.float32),
            width=issue.refit.WIDTH,
        )
        table = data.Device(data.Inputs(sparse, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {}))
        local = np.repeat(route[a:b], np.diff(base[a : b + 1]))
        for r, model in enumerate(models):
            ids = torch.as_tensor(np.flatnonzero(local == r), device="cuda")
            for ix in ids.split(data.BATCH):
                if len(ix):
                    indices, values = table.observations(ix)
                    code[ix + int(base[a] - base[begin])] = model.spectrum(indices, values.float())[0]
        offset = b
    require(offset == end, "incomplete input")
    return code


@torch.inference_mode()
def run():
    start = perf_counter()
    doc = issue.read(e.ROOT / "expand.json", PIN)
    require(doc["binding"] == e.recipe() and digest(FOLDER / "plan.npz") == doc["plan"], "changed plan")
    with np.load(FOLDER / "plan.npz") as z:
        x = dict(z)
    original, pin = e.source.axis()
    _, routing, models = e.s.fit_structure.load(e.s.FIT)
    x["route"] = original["route"]
    require(np.array_equal(routing[original["first"]], x["route"]), "routing mismatch")
    n = len(x["route"])
    base = np.arange(n + 1) + np.searchsorted(x["keys"], np.arange(n + 1) * e.s.D)
    rows = np.column_stack((base[x["owner"]], x["query"] + x["owner"] + 1)).astype(np.int32)
    extent = len(original["logical"]) + doc["drawings"]["drawings"]
    packed = torch.empty((extent, e.s.stream.WIDTH), dtype=torch.uint8, device="cuda")
    offset = 0
    for path, signature in ((FOLDER / "new.npy", doc["new"]), (e.s.STAGE / "rows.npy", pin)):
        require(digest(path) == signature, "foreign physical drawings")
        matrix = np.load(path, mmap_mode="c")
        for i in range(0, len(matrix), 65536):
            block = torch.from_numpy(matrix[i : i + 65536])
            packed[offset : offset + len(block)].copy_(block)
            offset += len(block)
        del matrix, block
    require(offset == extent, "truncated pack")
    x["logical"] = range(extent)
    plan, count = issue.cache_plan(x)
    seen = np.zeros(plan.shape, bool)
    cache = torch.empty((count, models[0].query.out_features), device="cuda")
    route = x["route"][x["owner"]]
    values = np.empty(len(rows), np.float32)
    done = 0
    worst = 0.0
    ready = perf_counter()
    print("ready", ready - start, count, flush=True)
    for begin in range(0, n, issue.STEP):
        end = min(n, begin + issue.STEP)
        query = queries(models, x["route"], base, begin, end, doc["chunks"])
        use = (x["owner"] >= begin) & (x["owner"] < end)
        for r, m in enumerate(models):
            take = np.flatnonzero(use & (route == r))
            if not len(take):
                continue
            price, number = issue.score(
                m, query, packed, x["draw"][take], rows[take] - int(base[begin]), plan[r], seen[r], cache
            )
            expected = x["native"][take]
            worst = max(worst, float(np.max(np.abs(price[:, 0] - expected))))
            require(
                np.allclose(price[:, 0], expected, atol=3.1e-5, rtol=1e-6) and np.isfinite(price).all(),
                f"disagreement {worst}",
            )
            values[take] = price[:, 1]
            done += number
        del query
        if begin == 0:
            print("profile", done, worst, perf_counter() - ready, flush=True)
    require(done == int(seen.sum()) and np.isfinite(values).all(), "incomplete scores")
    path = e.ROOT / "prices.npy"
    with path.open("xb") as out:
        np.save(out, values)
    path.chmod(0o444)
    return dict(
        binding=recipe(),
        file=digest(path),
        drawings=done,
        worst=worst,
        ready=ready - start,
        seconds=perf_counter() - start,
        cuda=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in result.items() if k != "binding"})
    print(e.s.shared.save(result, e.ROOT / "prices.json"))
