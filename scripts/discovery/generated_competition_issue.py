"""One isolated view of held physical evidence and funded proposals only."""

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi import usage
from scripts.discovery import generated_competition as model
from scripts.discovery.assembly_rank_evidence import measurements
from scripts.discovery.far_proposer_grammar import require

FILES = {"test.arrow", "offers.arrow", "graphs.arrow", "weights.npy"}
PHYSICAL = ("precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities")


def predict(scans, offers, bank, beta):
    require(
        tuple(scans.columns) == ("group", *PHYSICAL) and tuple(offers.columns) == model.ROLES,
        "nonphysical input",
    )
    require(tuple(bank.columns) == ("smiles", "code", "paths"), "unapproved chemistry input")
    require(
        np.array_equal(scans["group"].unique(maintain_order=True).to_numpy(), np.arange(len(offers))),
        "invalid physical groups",
    )
    require(
        beta.shape == (len(model.MODELS), model.N_FEATURES) and np.isfinite(beta).all(),
        "invalid coefficients",
    )
    graphs = {s: (c, p) for s, c, p in bank.iter_rows()}
    require(
        set(graphs) == {s for rows in offers.iter_rows() for row in rows for s in row if s}
        and len(graphs) == len(bank),
        "unapproved graph",
    )
    model.validate_graphs(graphs)
    prepared = scans.partition_by("group", maintain_order=True)
    score = []
    for spectra, streams in zip(prepared, offers.iter_rows(), strict=True):
        names, prior = model.menu(streams, graphs)
        x = model.design(names, graphs, measurements(spectra))
        logits = x @ beta.T
        score.append((names, prior.tolist(), logits.tolist()))
    return pl.DataFrame(
        score,
        schema={
            "names": pl.List(pl.String),
            "prior": pl.List(pl.Float64),
            "logits": pl.List(pl.List(pl.Float64)),
        },
        orient="row",
    )


def issue(root):
    require(
        {p.name for p in root.iterdir()} == FILES and not any(p.is_symlink() for p in root.iterdir()),
        "unexpected worker input",
    )
    result = predict(
        pl.read_ipc(root / "test.arrow"),
        pl.read_ipc(root / "offers.arrow"),
        pl.read_ipc(root / "graphs.arrow"),
        np.load(root / "weights.npy", allow_pickle=False),
    )
    result.write_ipc(root / "scores.arrow")
    print(usage.process())


if __name__ == "__main__":
    issue(Path.cwd())
