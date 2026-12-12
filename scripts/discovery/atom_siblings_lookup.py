"""Map immutable edited product IDs to their original heap strings and cache locations."""

import numpy as np
import polars as pl

from casmi import graph_records, usage
from casmi.structure import graph
from casmi.structure.featurise import _rows
from scripts.discovery import atom_siblings_routes as routes
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = routes.ROOT
OFFERS = "f32edfd88b492a6fa0100272eac6af3f420ca93640069a35759c6d53fc88c751"


def offers():
    doc = read_receipt(ROOT / "offers.json", OFFERS)
    require(
        doc["code"] == digest(routes.__file__)
        and doc["roster"] == routes.PIN
        and doc["menu"] == routes.menu.MENU,
        "foreign proposals",
    )
    return routes.archive.load(ROOT / "offers.npz", doc["sha256"]), doc


def names(product):
    off = routes.array("product_smiles_end")
    heap = np.memmap(routes.path("product_smiles.u8"), np.uint8, "r")
    require(len(heap) == off[-1], "short heap")
    start = np.where(product > 0, off[(product - 1).clip(min=0)], 0)
    end = off[product]
    return pl.Series("smiles", [bytes(heap[s:e]).decode() for s, e in zip(start, end, strict=True)])


def run(scope):
    x, doc = offers()
    product = np.unique(x.product[x.product >= 0])
    text = names(product)
    require(len(text) == text.n_unique() == doc["stats"]["unique"], "duplicate product text")
    cache = graph.graph_cache()
    rows = _rows(text, cache.found(text))
    missing = np.flatnonzero(rows < 0)
    recovered = np.full(len(text), -1, np.int64)
    inv = graph_records.graph_cache()
    if len(missing):
        wanted = text.gather(missing)
        recovered[missing] = _rows(wanted, inv.found(wanted))
    stats = dict(
        drawn=int((rows >= 0).sum()),
        inverse=int((recovered >= 0).sum()),
        absent=int(((rows < 0) & (recovered < 0)).sum()),
    )
    print(stats, flush=True)
    path = ROOT / "addresses.parquet"
    require(not path.exists(), "occupied")
    pl.DataFrame(dict(product=product, smiles=text, drawn=rows, inverse=recovered)).write_parquet(path)
    path.chmod(0o444)
    routes.archive.publish(
        ROOT / "addresses.json",
        scope,
        sha256=digest(path),
        offers=OFFERS,
        code=digest(__file__),
        drawn=cache.generation(),
        inverse=inv.generation(),
        stats=stats,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
