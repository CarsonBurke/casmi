"""Independently replaceable mounted W precursor projection, reusing every complete source page."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_product_stage as stage
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_writer_20261212/ancestors")
PARENT = Path("data/tmp/discovery_analog_parent_20261212/parent")
PIN = "f7d53e11e6b0f052060686c60d5fa183de8e889a9bcec9bc40bec61281190791"


def issue(scope):
    require(not ROOT.exists(), "existing archive")
    doc = json.loads(verified(PARENT / "identity.json", PIN))
    require(
        doc["schema"] == "casmi.parent.public.v1"
        and doc["rows"] == 3961865
        and doc["source"] == "bd7521d132c6f8124974e1b617af800df694b38718058d8af3111198549db25a",
        "incompatible W parent support",
    )
    checks = {"identity.json": PIN, "admitted.npz": doc["eligible"], "bits.zst": doc["blocks"]}
    cfg = json.loads(verified(stage.mounts.TEMPLATE / "reader/dataset-metadata.json", stage.mounts.DATASET))
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        build = Path(tmp) / "stage"
        folder = build / "delivery"
        folder.mkdir(parents=True)
        identity = stage.version(folder, "ancestors", cfg)
        payload = folder / "parent.tar"
        shared = delivery.archive(PARENT, payload, checks)
        members = delivery.verify_archive(payload, checks)
        result = dict(
            parent=PIN,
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
