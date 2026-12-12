"""Verify all physical addresses and Graph-to-Structure inputs against 40803."""

import hashlib

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import analog_parent as writer
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_proof as proof
from scripts.discovery import observed_search, observed_writer_control, observed_writer_inventory
from scripts.discovery import observed_writer_w_issue as issue
from scripts.discovery.observed_bundle import require

PIN = "bf769e4eb0a3ee53d7b612b78f9fa99f42781cd2b72244b3f41b0030f090dd54"
ROOT = issue.ROOT / "visible"


def verify():
    earlier = issue.prior(ROOT / "geometry.json", PIN)
    price = issue.prior(ROOT / "price.json", earlier["upstream"])
    rows = issue.load(ROOT / "rows.npz", price["rows"])
    asset = proof.reader(earlier["source"])
    grid = observed_search.catalogue(proof.BUNDLE)
    table = observed_writer_inventory.Table.read(
        observed_writer_control.ASSET,
        earlier["inventory"],
        grid,
        observed_search.exclusions("test"),
        asset.graph,
        asset.graph_pin,
    )
    products, graph = writer.expand(rows, grid, writer._native_blocks(asset, rows), grant())
    data, ledger = writer.private(rows, products, [table], earlier["counts"])
    expected = issue.load(ROOT / "data.npz", earlier["data"])
    require(data.keys() == expected.keys(), "changed fields")
    for key, values in data.items():
        require(np.array_equal(values, expected[key]), "different placement or value for " + key)
    checksum = hashlib.sha256()
    for block in writer.features(data, grant()):
        checksum.update(block)
    require(checksum.hexdigest() == earlier["bits"], "changed private fingerprints")
    return dict(
        original=PIN, writer=audit.sha(writer.__file__), bits=earlier["bits"], graph=graph, ledger=ledger
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = verify()
    doc.update(scope=scope.report(), process=usage.process(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(ROOT / "stream.json", doc)
