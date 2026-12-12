"""Independently replaceable mounted completion fragments, reusing every complete source page."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_product_stage as stage
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_writer_20261212/completion")
COMPLETION = Path("data/tmp/discovery_analog_portable_20261212/completion")
PIN = "a5b92d04c7edc38a910f7e21e265df4e1e240b51201f282f33c1c803880c83fd"


def issue(scope):
    require(not ROOT.exists(), "existing archive")
    doc = json.loads(verified(COMPLETION / "identity.json", PIN))
    require(
        doc["schema"] == "casmi.completion.root.v1" and doc["rows"] == 423178 and doc["width"] == 1152,
        "incompatible C support",
    )
    checks = {"identity.json": PIN, "fragments.npz": doc["fragments"], "bits.zst": doc["blocks"]}
    cfg = json.loads(verified(stage.mounts.TEMPLATE / "reader/dataset-metadata.json", stage.mounts.DATASET))
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        build = Path(tmp) / "stage"
        folder = build / "delivery"
        folder.mkdir(parents=True)
        identity = stage.version(folder, "fragments", cfg)
        payload = folder / "completion.tar"
        shared = delivery.archive(COMPLETION, payload, checks)
        members = delivery.verify_archive(payload, checks)
        result = dict(
            completion=PIN,
            id=identity,
            members=members,
            sha256=digest(payload),
            code=digest(__file__),
            bytes=payload.stat().st_size,
            shared=shared,
            usage=usage.process(),
            scope=scope.report(),
        )
        delivery.write(build / "receipt.json", result)
        build.rename(ROOT)
    print(digest(ROOT / "receipt.json"), result)


if __name__ == "__main__":
    with usage.Scope() as account:
        issue(account)
