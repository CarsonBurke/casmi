"""Check every bit against the signed real 40135 profile, including physical descriptor reuse."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, process_time

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_branch_features as features
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch as protocol
from scripts.discovery import rel_completion_placement_price as old
from scripts.discovery.refit_model_data import require

prior = old.prep


@njit(cache=True, nogil=True)
def project(graph, recipe):
    counts = np.zeros(features.p.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    result = np.zeros((len(recipe), prior.WIDTH), np.uint8)
    for i in range(len(recipe)):
        a, e, b = prior._product(graph, recipe[i])
        features.encode(a, e, b, result[i], counts, touched)
    return result


def measure():
    folder = prior.ROOT / "profile"
    receipt = json.loads(checked(folder / "receipt.json", old.PROFILE).read_bytes())
    recipe = prior.read(old.PROFILE)["recipe"][: prior.PROFILE]
    baseline = np.memmap(
        checked(folder / "packed.u8", receipt["fingerprints"]), dtype=np.uint8, mode="r"
    ).reshape(-1, prior.WIDTH)
    require(len(recipe) == len(baseline), "other projection roster")
    tables = grammar.model.store_columns()
    graph = tuple(tables[k] for k in prior.base.COLS)

    def tile(start):
        region = slice(start, start + 1024)
        x = project(graph, recipe[region])
        delta = np.abs(x.astype(np.int16) - baseline[region])
        return (delta != 0).any(1).sum(), len(x)

    begin = perf_counter()
    mismatch, n = tile(0)
    ready = perf_counter()
    cpu = process_time()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for diff, k in pool.map(tile, range(n, len(recipe), 1024)):
            mismatch += diff
            n += k
            cache.release_random()
    elapsed = process_time() - cpu
    report = dict(
        rows=n,
        different=int(mismatch),
        bytes=baseline.nbytes,
        warm_s=ready - begin,
        stream_s=perf_counter() - ready,
        stream_cpu_s=elapsed,
        per_graph_us=elapsed * 1e6 / (n - 1024),
    )
    print(report, flush=True)
    require(not mismatch and n == len(recipe), "changed projected graph")
    return report


if __name__ == "__main__":
    protocol.ROOT.mkdir(exist_ok=True)
    path = protocol.ROOT / "projection.json"
    require(not path.exists(), "previous verification")
    with usage.Scope() as scope:
        metrics = measure()
    grammar.stamp(
        path,
        dict(
            prior=old.PROFILE,
            code=grammar.digest(__file__),
            features=grammar.digest(features.__file__),
            source=prior.binding(),
            metrics=metrics,
            scope=scope.report(),
            usage=usage.process(),
        ),
    )
    print(usage.process(), scope.report())
