"""Same 37973 content, fresh physical receipt. Labels stay separate until grade."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.discovery import refit_catalogue as original
from scripts.discovery.refit_catalogue import ANSWER_SHA, ROWS, Catalogue
from scripts.discovery.refit_catalogue import _check as require

__all__ = ("ANSWER_SHA", "ROWS", "Catalogue", "load", "open_bank", "answers", "receiver", "prepare")

ROOT = Path("data/tmp/discovery_catalogue_replay_20261211")
RECEIPT_SHA = "33268276a66df33b98e283f19b29999506d3af3554f9ca21d461ed12c0fdf1b4"
PRODUCER = "bd49254fe34a76bd80595f68179b421662cd569a6f9b9c9925e3a0866077e316"
CONSUMER = "f96816eac965443b37078b539a6173e562078739d560380d90e7ae9102eced90"
STREAM = "930f34bbbbb9f9eff4dac55659096a9e4e7833838e434b1172481abe51b89b4f"
CONTROL = "7bfbe387fa3e9ddbecec24baf5aced6ffded44faa4043138974da9f5acd15651"


def _proof():
    require(ROOT.resolve() == Path.cwd() / ROOT and not ROOT.is_symlink(), "aliased replay")
    require(hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() == CONSUMER, "consumer drift")
    source = original._header(original.ROOT, original.RECEIPT_SHA)
    doc = json.loads(original._small(ROOT, "receipt.json", RECEIPT_SHA))
    require(
        doc["schema"] == "casmi.discovery.catalogue-replay.v1"
        and doc["producer"] == PRODUCER
        and doc["catalogue"] == original.RECEIPT_SHA
        and doc["assignments"] == source["header"]["assignments"]
        and doc["allow_evaluation"] is doc["allow_promotion"] is False,
        "different catalogue generation",
    )
    expected = source["bits"]
    actual = doc["bits"]
    fields = set(expected) - {"dev", "ino", "ctime", "mtime"}
    require(
        set(actual) == set(expected) and all(actual[k] == expected[k] for k in fields),
        "different feature projection",
    )
    return source, doc


def load(*, verify_bits=False) -> Catalogue:
    """Validate both receipts, original layout bytes and exclusively the new inode."""
    source, doc = _proof()
    return Catalogue(
        **original._layout(original.ROOT, source),
        bits=original._bits(ROOT, doc, verify_bits),
        sha256=RECEIPT_SHA,
    )


def open_bank(pin):
    """Same sparse query order as 38008, with new physical binding."""
    from scripts.discovery import refit_model_catalogue as stream

    require(
        pin == RECEIPT_SHA and hashlib.sha256(Path(stream.__file__).read_bytes()).hexdigest() == STREAM,
        "unknown catalogue or scoring layout",
    )
    bank = load()
    layout = stream.Layout(bank.group, bank.off)
    require(
        len(bank.owners) == len(bank.group) == 18038
        and len(bank.formula) == len(bank.off) - 1 == 8352
        and bank.bits.shape == (ROWS, stream.WIDTH)
        and bank.bits.dtype == np.uint8
        and bank.off[-1] == ROWS
        and layout.scores[-1] == stream.COMPARISONS,
        "changed support",
    )
    return bank, layout


def answers(bank: Catalogue):
    """Attach the old per-formula witness only after checking both physical and semantic identity."""
    require(type(bank) is Catalogue and bank.sha256 == RECEIPT_SHA, "wrong replay bank")
    certified = load()
    for k in original.SHAPES:
        axis, current = getattr(certified, k), getattr(bank, k)
        require(axis.dtype == current.dtype and np.array_equal(axis, current), "different answer axis")
    # The original witness signs the slot coordinates independently of the feature payload.
    doc = json.loads(original._small(original.ROOT, "answers.json", ANSWER_SHA))
    stats = doc["stats"]
    require(
        doc["schema"] == "casmi.discovery.refit-catalogue-answers.v1"
        and doc["catalogue"] == original.RECEIPT_SHA
        and doc["targets"] == original.panel_targets.RECEIPT_SHA
        and doc["allow_promotion"] is doc["allow_evaluation"] is False
        and stats["cold"] == stats["empty"] == stats["unresolved"] == stats["direct_mismatch"] == 0,
        "unresolved answer set",
    )
    ids = original._answer_axis(
        original._small(original.ROOT, "answers.i64le", doc["addresses"]), bank.group, bank.off
    )
    require(np.count_nonzero(ids >= 0) == stats["found"], "changed witness count")
    return ids


def receiver(bank):
    """Judge only. Retain the original family exclusion and key alignment."""
    labels = original.panel_targets.load()
    index = labels.indices(bank.owners)
    family = labels.family[index]
    require(
        np.array_equal(index, np.flatnonzero(labels.fold == 0))
        and len(np.unique(family)) == 10668
        and not np.isin(family, labels.family[labels.fold != 0]).any(),
        "wrong TRAIN split",
    )
    return answers(bank), labels.keys[index], family


def prepare(pin):
    """Judge only. Authenticate the archived compact controls on the identical axes."""
    from scripts.discovery import isomer_grade_control as prior

    require(pin == CONTROL, "unknown historical controls")
    root = prior.ROOT / "control"
    proof = prior.entry(root / "receipt.json", pin)
    require(
        proof["binding"] == prior.markers() and proof["binding"]["catalogue"] == original.RECEIPT_SHA,
        "control drift",
    )
    path = root / "prior.npz"
    require(path.is_file() and not path.is_symlink(), "missing prior")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == proof["sha"], "corrupt prior")
    bank, layout = open_bank(RECEIPT_SHA)
    ids, keys, family = receiver(bank)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        edges = prior.Edges(f["best"], f["owner"], f["slot"], f["value"])
        return prior.Control(
            bank, layout, ids, keys, family, f["counts"], f["uniform"], edges, f["pair"], f["restricted"]
        )
