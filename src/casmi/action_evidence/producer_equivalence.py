"""Chemistry producer revisions proven to write the same chemistry as the revision a packet recorded.

`preparation.producer_binding` pins the sha256 of the producer's modules and of `preparation.py` itself, so
any edit to them, even one that writes identical records, stops older packets from verifying. A pair listed
here was checked by re-running the producer path (`preparation._pack` over `molstore.process_smiles`) with the
newer source over a completed packet's population: every packed array equal, dtype included. Pairs are
accepted independently of each other, so each must be safe on its own (a diff that leaves the records'
computation unchanged), not only in the combination its evidence ran. This module is verification policy,
not producer code, so it is not part of the binding itself.
"""
from __future__ import annotations

# Binding entry -> recorded sha256 -> {current sha256: evidence}. Entries: "preparation", or a module name.
EQUIVALENT = {
    # The W1 merge (7dcb1cf): `process_smiles` takes `unique_formulas` (the same rows and inverse as
    # `np.unique(axis=0)`, by construction) and the module gains a shared CSR mol cache; preparation.py gains
    # only the call into this module. action_evidence_20261016_v1/mechanism-1024-v1, 12,691 molecules: all 15
    # arrays equal.
    "molstore": {
        "e264c2d44512950cdf3cdc8c7759513fa78f4a7c6b375fefe92da9508e765cc9": {
            "03fd70f618475e7eab0aa2e52bf59771ea7afe6b22c8b769e52b8083b16cf7dd":
                "data/tmp/p0_parity_20261022/molstore_producer_equivalence.json"}},
    "preparation": {
        "341bdb0ea5e5fda2d8ff067b8abf87f45de689b58732791a6c630c1950d72d23": {
            "6f109b3b2e0ec8455301ae1cc16aad28a75fa88ec24643f2ad4fb7131b059849":
                "data/tmp/p0_parity_20261022/molstore_producer_equivalence.json"}},
}


def _equivalent(entry: str, recorded: str, current: str) -> bool:
    return recorded == current or current in EQUIVALENT.get(entry, {}).get(recorded, {})


def same_producer(recorded: dict, current: dict) -> bool:
    """`recorded == current`, except that a module or `preparation.py` may differ by a pair in `EQUIVALENT`."""
    was, now = recorded["modules"], current["modules"]
    rest = {**recorded, "modules": None, "preparation_sha256": None}
    if rest != {**current, "modules": None, "preparation_sha256": None} or was.keys() != now.keys():
        return False
    return (_equivalent("preparation", recorded["preparation_sha256"], current["preparation_sha256"])
            and all(_equivalent(name, was[name], now[name]) for name in was))
