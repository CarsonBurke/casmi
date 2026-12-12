"""Read the immutable 40125 fit with its actual signed receipt byte count.

The original producer passes 65,536 as the exact byte count when reading
the 17,223 byte receipt. Preserve that producer and its full contract.
"""

from __future__ import annotations

import json

import torch

from scripts.discovery import deployment_inverse_fit as producer
from scripts.discovery import fit_projection, panel_ancestry, round_grade_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "c7fa1208dfa66f52dfb67a74c11f923ff99e4741c08f58ac521eb79b88a8a677"
RECEIPT_BYTES = 17223
ROOT = producer.ROOT
ARMS = producer.ARMS


def verify(pin):
    require(
        pin == PIN
        and not ROOT.is_symlink()
        and ROOT.resolve() == ROOT.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", *(f"{arm}.pt" for arm in ARMS)},
        "wrong production fit or roster",
    )
    doc = json.loads(fit_projection._read(ROOT / "receipt.json", pin, RECEIPT_BYTES))
    producer.validate(doc, producer.contract(), producer.bank.receipt(producer.stream.BANK))
    for arm, entry in doc["models"].items():
        path = ROOT / f"{arm}.pt"
        before = panel_ancestry._identity(path)
        require(
            before[2] == entry["bytes"]
            and not path.stat().st_mode & 0o222
            and data.digest(path) == entry["weights"]
            and before == panel_ancestry._identity(path),
            "changed production parameters",
        )
    return doc


def load(pin):
    before = {arm: panel_ancestry._identity(ROOT / f"{arm}.pt") for arm in ARMS}
    verify(pin)
    states = {
        arm: torch.load(ROOT / f"{arm}.pt", map_location="cpu", weights_only=True, mmap=True) for arm in ARMS
    }
    models = round_grade_issue.restore(
        states, ARMS, lambda _: producer.adaptive_fit.make("structure"), "cuda"
    )
    require(
        all(panel_ancestry._identity(ROOT / f"{arm}.pt") == before[arm] for arm in ARMS),
        "changed load",
    )
    return models


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        doc = verify(PIN)
        print(PIN, doc["sources"], {name: e["bytes"] for name, e in doc["models"].items()})
    print(usage.process(), scope.report())
