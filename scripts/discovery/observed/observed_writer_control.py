"""Instantiate only the matching exposed inventory. Apply role exclusions before any contacts."""

from pathlib import Path

from scripts.discovery import observed_product_mount as mount
from scripts.discovery import observed_search
from scripts.discovery import observed_writer_inventory as reader
from scripts.discovery.observed_bundle import require

ASSET = Path("data/tmp/discovery_observed_writer_20261212/inventory/asset")
PIN = "4364d416b8da2adcaef4f4f071b7a245ba52600c3fe978918513e89c7fe53190"
GRAPH = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"


def inventory(role):
    require(role in ("history", "prospective"), "unsupported diagnostic authority")
    banned = observed_search.exclusions(role)
    grid = observed_search.catalogue()
    source = reader.Table.read(ASSET, PIN, grid, reader.exclusions([]), mount.CATALOGUE / "graph", GRAPH)
    return reader.Table(source.tags, grid, banned, source.path, source.pin)
