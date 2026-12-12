"""Prove all addressed parent bits against the 39190 projection before pricing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_bank as bank
from scripts.discovery.observed_bundle import require

BUNDLE = Path("data/tmp/discovery_observed_physical_20261212/path/bundle")
PINS = dict(graph="4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b",
            presence="bd7521d132c6f8124974e1b617af800df694b38718058d8af3111198549db25a")
ISSUE = "03014ac902e5a2f330d029dee24ae891038a184a42d4b8aaa684d16ae7dc8a65"
PROJECTION = "60a517ecebe9256abb4fcaeb973eba890796bac1b795ffa2df2704aec944e881"


def reader(pin, inventory=None):
    return bank.open_assets(BUNDLE, dict(PINS, parent=pin), inventory, parent=audit.ROOT / "parent")


def record(name, pin):
    path = audit.SOURCE / (name + ".json")
    require(audit.sha(path) == pin, "changed source " + name)
    return json.loads(path.read_bytes())


def original():
    projection = record("bits", PROJECTION)
    issue = record("issue", ISSUE)
    require(projection["binding"] == ISSUE, "foreign route source")
    groups = []
    for role in audit.ROLES:
        path = audit.SOURCE / (role + ".npz")
        require(audit.sha(path) == issue["roles"][role]["lookup"], "untrusted source addresses")
        with np.load(path, allow_pickle=False) as data:
            present = np.zeros(len(data["groups"]), bool)
            present[data["parent"]] = True
            groups.append(data["sid"][np.repeat(present, np.diff(data["off"]))])
    rows = np.union1d(*groups)
    require(len(rows) == projection["rows"] and hashlib.sha256(rows).hexdigest() == projection["sids"],
            "changed requested physical roster")
    return rows, projection


def run(pin):
    start = perf_counter()
    asset = reader(pin)
    sid, ref = original()
    ready = perf_counter()
    matches = hashlib.sha256()
    count = 0
    for tile in asset.bits(sid, grant()):
        matches.update(tile)
        count += len(tile)
    require(count == ref["rows"] and matches.hexdigest() == ref["bits"], "non-identical public fingerprints")
    return dict(parent=pin, source=PROJECTION, rows=count, bits=matches.hexdigest(),
                prepare_s=ready - start, stream_s=perf_counter() - ready, reader=audit.sha(bank.__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        doc = run(parser.parse_args().pin)
    doc.update(process=usage.process(), scope=scope.report(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(audit.ROOT / "proof.json", doc)
