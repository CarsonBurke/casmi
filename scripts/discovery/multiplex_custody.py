"""Protect alias and heavy skeleton components for a separate external diagnostic."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_family as family
from scripts.discovery import prospective_families as closing
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_multiplex_transfer_20261212")
HARD = ROOT / "aliases"


def schema():
    return dict(
        schema="casmi.multiplex.chemistry.v1",
        role="transfer_custody_only",
        producer=sha(__file__),
        inputs=family.sources(),
        allow_training=False,
        allow_promotion=False,
        allow_evaluation=False,
    )


def hard(table, canonical, cert, denied):
    # Empty Murcko fields intentionally leave analogues on distinct skeletons
    # separate. The control custodian can apply a stricter opaque veto.
    atom = family.static(table, canonical, cert, pl.Series([""] * len(table)))
    return atom, closing.touches(atom, denied)


def publish(scope):
    require(not HARD.exists(), "hard veto already released")
    family.verify()
    proof = schema()
    table = base.owners()
    names = table["smiles"]
    cert, missing = family.skeleton.certificates(names)
    require(not len(missing), "unresolved certificate")
    deny = base.blocked()
    deny[: base.PREFIX] = True
    group, ban = hard(table, chem._held_keys(names), cert, deny)
    require(ban[deny].all(), "non-closed chemistry")
    suffix = ban[base.PREFIX :]
    rows = base.roster()
    selected = rows.filter(pl.Series(~ban[rows["mol_id"].to_numpy()]))
    require(schema() == proof, "input changed")
    HARD.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as d:
        p = Path(d) / "output"
        p.mkdir()
        np.save(p / "veto.npy", suffix, allow_pickle=False)
        # Group coordinates are compact within this suffix. Never issue prefix labels.
        local = np.full(len(suffix), -1, np.int32)
        local[~suffix] = np.unique(group[~ban], return_inverse=True)[1].ravel()
        np.save(p / "group.npy", local, allow_pickle=False)
        doc = dict(
            scope=proof,
            veto=sha(p / "veto.npy"),
            group=sha(p / "group.npy"),
            suffix_ban=int(suffix.sum()),
            unblocked=selected["mol_id"].n_unique(),
            scans=len(selected),
            cost=scope.report(),
            process=usage.process(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(HARD)
    print(
        sha(HARD / "receipt.json"),
        doc["veto"],
        doc["suffix_ban"],
        doc["unblocked"],
        doc["scans"],
        usage.process(),
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
