"""One blind stream of anonymous projections. There is no source or grade input."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from casmi import usage
from scripts.discovery.far_proposer import decode, donor_cosines, owner_index, spelling
from scripts.discovery.far_proposer_grammar import require
from scripts.discovery.parent_rank import N_FEATURES, OUTPUTS, Parts, predict
from scripts.discovery.ring_assembly import sites
from scripts.discovery.ring_assembly_search import _positions

FILES = {"test.arrow", "parts.arrow", "measured.npz", "weights.npy"}


def issue(folder):
    require(
        {p.name for p in folder.iterdir()} == FILES
        and all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
        "unexpected input",
    )
    weights = np.load(folder / "weights.npy", allow_pickle=False)
    require(weights.shape == (N_FEATURES,) and np.isfinite(weights).all(), "invalid model")
    raw = pl.read_ipc(folder / "test.arrow")
    names, _ = owner_index(raw)
    scores = donor_cosines(raw, folder / "measured.npz")
    table = pl.read_ipc(folder / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "unexpected part fields")
    bank = Parts(table)
    require(bank.owner.min() >= 0 and bank.owner.max() < scores.shape[1], "ineligible contributor")
    outputs = {k: [] for k in OUTPUTS}
    for scans, sim in zip(raw.partition_by("molecule_id", maintain_order=True), scores, strict=True):
        offers = predict(bank, bank.query(scans, sim), weights)
        for key in OUTPUTS:
            outputs[key].append(offers[key])
    frame = pl.DataFrame(
        {"molecule_id": names, **outputs},
        schema={"molecule_id": pl.String, **{k: pl.List(pl.String) for k in OUTPUTS}},
    )
    frame.write_ipc(folder / "response.arrow")


if __name__ == "__main__":
    for line in sys.stdin:
        require(line.strip() == "issue", "unexpected request")
        issue(Path.cwd())
        for f in (decode, spelling, sites, _positions):
            f.cache_clear()
        print("done", usage.process()["cpu_s"], usage.process()["peak_rss_gb"], flush=True)
