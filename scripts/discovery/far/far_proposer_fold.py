"""Single-arm worker. One physically projected dictionary and scan array per input batch."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.discovery.far_proposer import Search, decode, donor_cosines, owner_index, require, spelling


def run(folder):
    files = {"test.arrow", "parts.arrow", "measured.npz"}
    require(
        {p.name for p in folder.iterdir()} == files
        and all((folder / f).is_file() and not (folder / f).is_symlink() for f in files),
        "unexpected role input",
    )
    raw = pl.read_ipc(folder / "test.arrow")
    names, _ = owner_index(raw)
    bank = donor_cosines(raw, folder / "measured.npz")
    table = pl.read_ipc(folder / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "foreign field")
    policy = Search(table)
    require(policy.idx.min() >= 0 and policy.idx.max() < bank.shape[1], "invalid projected owner")
    results = [
        policy.propose(scans, sim)
        for scans, sim in zip(raw.partition_by("molecule_id", maintain_order=True), bank, strict=True)
    ]
    answers = pl.DataFrame(
        {"molecule_id": names, "smiles": [r[0] for r in results], "routes": [r[1] for r in results]},
        schema={"molecule_id": pl.String, "smiles": pl.List(pl.String), "routes": pl.Int64},
    )
    answers.write_ipc(folder / "response.arrow")


if __name__ == "__main__":
    for line in sys.stdin:
        if line.strip() != "issue":
            raise ValueError("unrecognized request")
        run(Path.cwd())
        decode.cache_clear()
        spelling.cache_clear()
        print("done", flush=True)
