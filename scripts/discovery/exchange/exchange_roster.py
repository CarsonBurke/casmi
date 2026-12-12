"""Separate, independently sorted physical spectrum and drawing axes for the diagnostic."""

from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay
from scripts.discovery import inverse_writer as receipts
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_exchange_read_20261212")


def axes(c, pairs):
    indices = np.unique(pairs)
    addresses = np.unique(c.answers[indices])
    require(
        0 < len(indices) == len(addresses)
        and (addresses >= 0).all()
        and (addresses < len(c.bank.bits)).all(),
        "unavailable or duplicate drawings",
    )
    return c.bank.owners[indices], addresses


def publish():
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    _, _, pairs, _, _ = lab.reciprocal_indices(c)
    owners, drawings = axes(c, pairs)
    ROOT.mkdir()
    path = ROOT / "axes.npz"
    with path.open("xb") as f:
        np.savez(f, owners=owners, drawings=drawings)
    return dict(
        rows=len(owners),
        code=receipts.digest(__file__),
        bank=c.bank.sha256,
        reader=receipts.digest(lab.__file__),
        grade=lab.EXCHANGE,
        axes=receipts.digest(path),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = publish()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    receipts.stamp(ROOT / "axes.json", doc)
