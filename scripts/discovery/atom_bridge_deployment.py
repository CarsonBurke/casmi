"""Production-only graph suffix. Reuse original 128-slot coordinate records without reading labels."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_deployment_graphs as graphs
from scripts.discovery import atom_deployment_release as extra
from scripts.discovery import deployment_coordinates as inventory
from scripts.discovery import rel_site_inputs
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "a45598adbd320d9789877ead6b1652f79c71cfe46cf433ec631f3b239fd4ade0"


def mapping(doc, prior):
    """The new graph index adds exactly one supplemental slot. Ignore that final column."""
    ordered = inventory.ROOT.parent / "ordered"
    recipe = build.read_receipt(ordered / "receipt.json", graphs.inputs.ORDER)
    with np.load(checked(ordered / "menu.npz", recipe["sha256"]), allow_pickle=False) as raw:
        sid, index = rel_site_inputs._partition(raw["sid"])
    require(
        sha(sid) == prior["sid"]
        and sha(index) == prior["index"]
        and prior["binding"]["menu"] == graphs.inputs.ORDER,
        "wrong initial support",
    )
    new = build.read(graphs.inputs.ROOT, doc, "index", "<i4", (graphs.inputs.N, 129))[:, :128]
    fit = graphs.base()["counts"]["atom_off"] - 1
    require(new.shape == index.shape and np.array_equal(new > 0, index > 0), "changed B4 support")
    where = new >= fit
    tail = new[where] - fit
    source = index[where]
    lookup = np.full(doc["counts"]["atom_off"], -1, np.int32)
    lookup[tail] = source
    require(np.array_equal(lookup[tail], source), "conflicting deployment coordinate row")
    return lookup


def stage():
    t = perf_counter()
    doc = build.read_receipt(graphs.inputs.ROOT / "receipt.json", extra.PIN)
    prior = build.read_receipt(inventory.ROOT / "receipt.json", PIN)
    require(
        doc["binding"] == graphs.binding() and prior["binding"]["deployment_only"], "deployment-only source"
    )
    lookup = mapping(doc, prior)
    s = prior["stats"]["graph"]
    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        graph = build.native(pool, graphs.inputs.ROOT, doc, tail=True)
        cached = build.inventory(pool, inventory.ROOT, prior, s["distinct"] + 1, s["cuts"])
        output = build.generate(pool, graph, cached, lookup)
        build.publish(
            "deployment",
            extra.PIN,
            output,
            dict(pin=PIN, program=digest(__file__), deployment_only=True),
            lookup,
            t,
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        stage()
    print(usage.process(), scope.report())
