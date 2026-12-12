"""Re-expand exactly one retired, signed catalogue payload. Never read answer rows."""

from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import refit_catalogue as original
from scripts.discovery import refit_catalogue_build as builder

ROOT = Path("data/tmp/discovery_catalogue_replay_20261211")
PUBLISHER = "c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd"
CONSUMER = "f96816eac965443b37078b539a6173e562078739d560380d90e7ae9102eced90"
METADATA = frozenset(("dev", "ino", "ctime", "mtime"))


def check_proof(actual, target):
    builder.require(set(actual) == set(target) and METADATA <= set(target), "invalid bit proof")
    for field in target.keys() - METADATA:
        builder.require(actual[field] == target[field], f"different projection {field}")


def check_sources():
    builder.require(
        builder.sha(Path(builder.__file__)) == PUBLISHER and builder.sha(Path(original.__file__)) == CONSUMER,
        "unexpected builder or consumer",
    )


def publish():
    builder.require(not ROOT.exists() and not ROOT.is_symlink(), "prior release")
    check_sources()
    producer = builder.sha(Path(__file__))
    doc = original._header(original.ROOT, original.RECEIPT_SHA)
    layout = original._layout(original.ROOT, doc)
    builder.require(doc["header"]["producer"] == PUBLISHER, "wrong source generation")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".catalogue-replay-") as tmp:
        root = Path(tmp)
        bits = builder._stream(root / "bits.u8", layout)
        check_proof(bits, doc["bits"])
        receipt = dict(
            schema="casmi.discovery.catalogue-replay.v1",
            producer=producer,
            catalogue=original.RECEIPT_SHA,
            assignments=doc["header"]["assignments"],
            bits=bits,
            allow_evaluation=False,
            allow_promotion=False,
        )
        pin = builder._record(root / "receipt.json", receipt)
        check_sources()
        builder.require(producer == builder.sha(Path(__file__)), "changed producer")
        root.rename(ROOT)
        print("receipt", pin, "producer", producer, "bits", bits["sha256"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
