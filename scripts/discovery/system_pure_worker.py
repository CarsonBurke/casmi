"""Isolated 25-slot adapter for the original generated chemistry scorer."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.discovery import cross_source_search as search
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.cross_source_grammar import TABLES
from scripts.discovery.far_proposer_grammar import require, sha

SCHEMA = {"molecule_id": pl.String, "smiles": pl.List(pl.String)}


def ballots(raw, policy):
    """Return the funded prefix, keeping equal spellings and all unpaid positions explicit."""
    require(tuple(raw.columns) == search.FIELDS, "unapproved physical field")
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(len(roster) and not roster.null_count(), "missing owner")
    codes = np.full((len(roster), LIMIT), -1, dtype=np.int32)
    score = np.zeros(codes.shape, dtype=np.float64)
    count = np.empty(len(roster), dtype=np.int64)
    legal = hashlib.sha256()
    lists = []
    for i, scans in enumerate(raw.partition_by("molecule_id", maintain_order=True)):
        ids, values, supported = policy.propose(scans.drop("molecule_id"))
        count[i] = len(supported)
        legal.update(len(supported).to_bytes(8, "little"))
        legal.update(supported.tobytes())
        n = min(len(supported), LIMIT)
        require(
            len(ids) == len(values) == min(search.DEPTH, len(supported))
            and np.isfinite(values).all()
            and np.all(values[:-1] >= values[1:]),
            "incomplete or unordered proposal scores",
        )
        codes[i, :n] = ids[:n]
        score[i, :n] = values[:n]
        lists.append(pad([policy.write(c) for c in ids[:n]]))
    offers = pl.DataFrame({"molecule_id": roster, "smiles": lists}, schema=SCHEMA)
    return offers, dict(ids=codes, score=score, count=count), legal.hexdigest()


def issue(root):
    inputs = {"test.parquet", "index.json", *TABLES, "sites.npz", "sites.json"}
    require(
        set(p.name for p in root.iterdir()) == inputs
        and all((root / name).is_file() and not (root / name).is_symlink() for name in inputs),
        "foreign input",
    )
    policy = search.Policy(*search.checked_tables(root))
    offers, routes, legal = ballots(pl.read_parquet(root / "test.parquet"), policy)
    offers.write_parquet(root / "pure.parquet")
    np.savez_compressed(root / "routes.npz", **routes)
    receipt.write(
        root / "worker.json",
        dict(
            policy=sha(Path(search.__file__)),
            worker=sha(Path(__file__)),
            primitives=search.LOCK,
            sites=search.SITE_PROOF,
            physical=sha(root / "test.parquet"),
            legal=legal,
            legal_count=int(routes["count"].sum()),
            reached=int((routes["count"] > 0).sum()),
            slots=int((routes["ids"] >= 0).sum()),
            owners=len(offers),
            outputs={p: receipt.file_digest(root / p) for p in ("pure.parquet", "routes.npz")},
            usage=usage.process(),
        ),
    )


if __name__ == "__main__":
    issue(Path.cwd())
