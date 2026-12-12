"""Administrative sample for the writer displacement experiment. No labels go to the scorer."""

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as previous
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_unified_writer_20261212")
PRESENT = 1024
MISSING = 446


def sample(owners, represented, count=PRESENT):
    """Stable under changes to the physical order. Output indices follow increasing owner ID."""
    require(
        owners.ndim == 1
        and owners.dtype.kind in "iu"
        and len(np.unique(owners)) == len(owners)
        and (owners >= 0).all()
        and represented.shape == owners.shape
        and represented.dtype == bool
        and 0 < count <= represented.sum(),
        "invalid sampling frame",
    )

    def key(i):
        value = int(owners[i])
        digest = hashlib.blake2b(value.to_bytes(8, "little"), digest_size=16, person=b"casmi-unified-v1")
        return digest.digest(), value

    selected = np.r_[np.flatnonzero(~represented), sorted(np.flatnonzero(represented), key=key)[:count]]
    return selected[np.argsort(owners[selected])]


def prepare():
    bank = catalogue_replay.load()
    represented = catalogue_replay.answers(bank) >= 0
    earlier = previous.load()
    require(
        len(represented) == 18038
        and (~represented).sum() == MISSING
        and np.array_equal(earlier["owners"], bank.owners[~represented])
        and np.array_equal(earlier["formula"], bank.formula[bank.group[~represented]]),
        "changed eligibility",
    )
    subset = sample(bank.owners, represented)
    owners = bank.owners[subset]
    formula = bank.formula[bank.group[subset]].astype(np.int32)
    ROOT.mkdir()
    path = ROOT / "queries.npz"
    with path.open("xb") as f:
        np.savez(f, owners=owners, formula=formula)
    return dict(
        queries=grammar.digest(path),
        owners=grammar.sha(owners),
        formula=grammar.sha(formula),
        catalogue=catalogue_replay.RECEIPT_SHA,
        witness=catalogue_replay.ANSWER_SHA,
        code=grammar.digest(__file__),
        allow_promotion=False,
    )


def load(pin):
    raw = (ROOT / "queries.json").read_bytes()
    require(grammar.sha(raw) == pin, "changed population")
    doc = json.loads(raw)
    path = ROOT / "queries.npz"
    require(
        doc["queries"] == grammar.digest(path)
        and doc["catalogue"] == catalogue_replay.RECEIPT_SHA
        and doc["witness"] == catalogue_replay.ANSWER_SHA
        and doc["code"] == grammar.digest(__file__)
        and doc["allow_promotion"] is False,
        "invalid population",
    )
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive) == {"owners", "formula"}, "unexpected fields")
        owners, formula = archive["owners"], archive["formula"]
    require(
        len(owners) == len(formula) == MISSING + PRESENT
        and (owners[1:] > owners[:-1]).all()
        and doc["owners"] == grammar.sha(owners)
        and doc["formula"] == grammar.sha(formula),
        "invalid inventory axis",
    )
    return owners, formula


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = prepare()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(ROOT / "queries.json", doc)
