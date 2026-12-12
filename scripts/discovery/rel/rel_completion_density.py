"""Issue a single-model splice correction from FIT chemistry for two immutable generated sets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion
from casmi.inverse import completion_density as density
from scripts.discovery import counterjoin_pairs, join_graphs
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_prices as publication
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_completion_density_20261212")
ISSUE = "ed019867c3959bc5ae6259dc11038fd7df9d25b6c5d7c027987bc6fe6ae7ae67"


def binding():
    return dict(
        allow_promotion=False,
        oracle_inventory=True,
        issue=ISSUE,
        training=counterjoin_pairs.PIN,
        reader=grammar.digest(publication.__file__),
        source=grammar.digest(__file__),
        density=grammar.digest(density.__file__),
        product=grammar.digest(completion.__file__),
        orientation=["original", "conditioned"],
        treatment=["harmonic", "arithmetic"],
    )


def reference():
    data = counterjoin_pairs.load()
    cuts = data["cuts"]
    require(
        len(data["owners"]) == 70902 and len(cuts) == 196004 and len(np.unique(cuts[:, 0])) == 69094,
        "invalid cut training support",
    )
    return density.fit(density.classes(data["key"], data["length"]), cuts)


def correction(scores, adjustment, fresh):
    """Conserve the exponentiated energy of the fresh lists under every correction."""
    logits = np.asarray(scores, np.float64)
    lift = np.asarray(adjustment, np.float64)
    require(lift.shape[0] == len(logits) == len(fresh) and fresh.dtype == bool, "invalid fresh list")
    require(np.isfinite(lift).all() and np.isfinite(logits).all(), "invalid prior")
    out = np.broadcast_to(logits[:, None], lift.shape).copy()
    if fresh.any():
        corrected = lift[fresh] + logits[fresh, None]
        out[fresh] = corrected + (np.logaddexp.reduce(logits[fresh]) - np.logaddexp.reduce(corrected, axis=0))
    return out


def positions(menu, prior):
    """Use each prior drawing's ratio once whether a new owner chose that drawing or not."""
    current = np.unique(menu["novel_slots"][-1 - menu["choices"][0][menu["choices"][0] < 0]])
    reuse = np.full(len(menu["exact"]), -1, np.int64)
    for k, (a, b) in enumerate(zip(menu["off"][:-1], menu["off"][1:], strict=True)):
        reuse[a:b] = join_graphs.aligned_rows(prior, k, menu["exact"][a:b])
    selected = current[reuse[current] < 0]
    reuse[selected] = len(prior["exact"]) + np.arange(len(selected))
    return selected, reuse, len(current) - len(selected)


def run(profile):
    before = perf_counter()
    coarse, rich = reference()
    menu, _, prior, _ = publication.load(ISSUE)
    rows, mapping, shared = positions(menu, prior)
    n0, n1 = len(prior["exact"]), len(rows)
    source = [(prior["exact"], None), (menu["exact"], rows)]
    sizes = (n0, n1) if not profile else (32768, 32768)
    parts = []
    for (physical, indices), n in zip(source, sizes, strict=True):
        if profile:
            span = np.linspace(0, len(physical if indices is None else indices) - 1, n, dtype=np.int64)
            indices = span if indices is None else indices[span]
        for lo in range(0, n, 8192):
            sl = slice(lo, min(n, lo + 8192))
            parts.append((physical, sl if indices is None else indices[sl]))
    ready = perf_counter()

    def project(part):
        physical, take = part
        return density.log_density(physical[take], coarse, rich)

    head = project(parts[0])
    warm = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        values = np.concatenate([head, *pool.map(project, parts[1:])])
    require(np.isfinite(values).all() and (values[:, 0] <= values[:, 1] + 1e-6).all(), "invalid density")
    report = dict(
        binding=binding(),
        count=len(values),
        sizes=list(sizes),
        same=shared,
        coarse=len(coarse[0]),
        rich=len(rich[0]),
        pairs=[len(coarse[2]), len(rich[2])],
        load_s=ready - before,
        first_s=warm - ready,
        rest_s=perf_counter() - warm,
        quantiles=np.quantile(values, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1], axis=0).tolist(),
    )
    if not profile:
        ROOT.mkdir()
        with (ROOT / "adjustment.npz").open("xb") as f:
            np.savez(f, values=values, mapping=mapping, coarse=coarse[0], rich=rich[0])
        report.update(physical=grammar.digest(ROOT / "adjustment.npz"))
    return report


def load(pin):
    doc = publication.source.read_receipt(ROOT / "density.json", pin)
    require(doc["binding"] == binding(), "different chemical prior")
    path = checked(ROOT / "adjustment.npz", doc["physical"])
    with np.load(path, allow_pickle=False) as f:
        values, mapping = f["values"], f["mapping"]
    menu, prices, prior, incumbent = publication.load(ISSUE)
    rows, correct, shared = positions(menu, prior)
    require(
        doc["same"] == shared
        and doc["sizes"] == [len(prior["exact"]), len(rows)]
        and np.array_equal(mapping, correct)
        and len(values) == sum(doc["sizes"]),
        "misaligned graph rows",
    )
    original = prior["slots"]
    added = mapping[menu["novel_slots"]]
    conditional = publication.materialize(menu["choices"][0], original, added)
    require((conditional >= 0).all(), "missing generated correction")
    return (menu, prices[0], prior, incumbent), (values[original], values[conditional])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    profile = parser.parse_args().mode == "profile"
    with usage.Scope() as scope:
        doc = run(profile)
    doc.update(process=usage.process(), scope=scope.report())
    print(doc)
    if not profile:
        grammar.stamp(ROOT / "density.json", doc)
