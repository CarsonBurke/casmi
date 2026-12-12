"""Finish 40064 after JSON serialization failed on an otherwise verified integer row count."""

import hashlib

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_visible_pack as pack
from scripts.discovery.frontier_real import require

PRODUCER = "ad152fcb0a90492bf2b90c192abb711fc9b1ac6a4ae6702ba6bd7d421de89197"
LAYOUT = "2e8a4c9520f71a7bc3927ed1f9eef65fcfe8e8d414117430b7dc965e1689689e"
BITS = "6e04b7b3952b7c908b5b7136ae0ce6167df4688517da0541ce8af96348ff8359"


def attest():
    old = pack.io.Path(pack.__file__).read_bytes().replace(b"rows=int(count),", b"rows=count,")
    require(hashlib.sha256(old).hexdigest() == PRODUCER, "producer changed beyond integer serialization")
    doc, _, ids = pack.source.load(pack.PIN)
    with np.load(checked(pack.ROOT / pack.TEMP[0], LAYOUT), allow_pickle=False) as f:
        require(len(f["dest"]) == doc["cost"] == f["ptr"][-1], "bad addresses")
    path = checked(pack.ROOT / pack.TEMP[1], BITS)
    require(path.stat().st_size == len(ids) * pack.bank.WIDTH, "misaligned physical stream")
    return dict(
        binding=pack.binding(),
        rows=len(ids),
        blocks=8006,
        owners=doc["owners"],
        layout=LAYOUT,
        bits=BITS,
        recovered_from=40064,
        original_producer=PRODUCER,
        resumer=pack.io.digest(__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = attest()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"], doc["scope"])
    dest = pack.ROOT / "packed.json"
    require(dest.stat().st_size == 0, "unknown previous receipt")
    dest.unlink()
    pack.io.stamp(dest, doc)
