"""Isolated four-ballot worker. Raw terms accompany the original stable order for downstream audits."""

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from casmi import usage
from scripts.discovery import assembly_rank as original
from scripts.discovery.assembly_rank_evidence import WIDTH
from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, ROLES
from scripts.discovery.far_proposer_grammar import require

FIELDS = (
    "spectrum_id",
    "molecule_id",
    "precursor_mz",
    "adduct",
    "collision_energy_ev",
    "instrument_type",
    "ms2_mzs",
    "ms2_normalized_intensities",
)
MATCHES = ("direct_1cut", "loss_1cut", "direct_2cut", "loss_2cut")
EVIDENCE = {
    "raw_logit": pl.Float64,
    "vote_numerator": pl.Int64,
    "path_count": pl.UInt32,
    **{k: pl.UInt32 for k in MATCHES},
}
SCHEMA = {k: pl.List(pl.String) for k in (*original.METHODS, "proposals")}
SCHEMA.update(rank_prior=pl.List(pl.Float64), physical_score=pl.List(pl.Float64))
SCHEMA.update({k: pl.List(v) for k, v in EVIDENCE.items()})


def predict(rows, spectrum, weights, graphs):
    """Retain the frozen winning spelling for both vote aggregation and physical evidence."""
    names, mass = original.graph_votes(rows, graphs)
    prior = np.log(mass / DENOMINATOR)
    raw = np.zeros(len(names))
    paths = np.zeros(len(names), dtype=np.uint32)
    counts = np.zeros((len(names), len(MATCHES)), dtype=np.uint32)
    for i, name in enumerate(names):
        payload = graphs[name][1]
        if payload:
            words = np.frombuffer(payload, np.int64)
            x = original.features(words, spectrum)
            raw[i] = x @ weights
            paths[i] = len(words)
            counts[i] = np.rint(np.sinh(x[: 4 * WIDTH : WIDTH]))
    score = raw.copy()
    valid = paths > 0
    if valid.any():
        score[valid] -= np.median(score[valid])
    response = original.choices(names, prior, score)
    response.update(
        proposals=names,
        rank_prior=prior.tolist(),
        physical_score=score.tolist(),
        raw_logit=[float(x) if ok else None for x, ok in zip(raw, valid, strict=True)],
        vote_numerator=mass.tolist(),
        path_count=paths.tolist(),
    )
    response.update({name: column.tolist() for name, column in zip(MATCHES, counts.T, strict=True)})
    return response


def issue(folder):
    require(
        {p.name for p in folder.iterdir()} == original.INPUTS
        and all(not p.is_symlink() and p.is_file() for p in folder.iterdir()),
        "unexpected issuer workspace",
    )
    offers = pl.read_ipc(folder / "offers.arrow")
    scans = pl.read_ipc(folder / "test.arrow")
    bank = pl.read_ipc(folder / "graphs.arrow")
    weights = np.load(folder / "weights.npy", allow_pickle=False)
    require(
        weights.shape == (original.N_FEATURES,)
        and weights.dtype == np.float64
        and np.isfinite(weights).all(),
        "invalid weights",
    )
    require(
        tuple(offers.columns) == ("molecule_id", *ROLES) and tuple(scans.columns) == FIELDS, "wrong fields"
    )
    require(offers["molecule_id"].equals(scans["molecule_id"].unique(maintain_order=True)), "wrong roster")
    require(tuple(bank.columns) == ("smiles", "code", "paths"), "unapproved graph fields")
    graphs = {name: (code, paths) for name, code, paths in bank.iter_rows()}
    streams = offers.select(*ROLES)
    require(
        all(row is not None and len(row) == LIMIT for lists in streams.iter_rows() for row in lists),
        "slot count",
    )
    requested = {s for lists in streams.iter_rows() for row in lists for s in row if s}
    require(set(graphs) == requested and len(graphs) == len(bank), "unrequested graphs")
    groups = scans.partition_by("molecule_id", maintain_order=True)
    records = [
        predict(lists, original.measurements(group), weights, graphs)
        for lists, group in zip(streams.iter_rows(), groups, strict=True)
    ]
    offers.select("molecule_id").hstack(pl.DataFrame(records, schema=SCHEMA)).write_ipc(
        folder / "reply.arrow"
    )


if __name__ == "__main__":
    for line in sys.stdin:
        require(line.strip() == "next", "unexpected request")
        issue(Path.cwd())
        usage_now = usage.process()
        print("done", usage_now["cpu_s"], usage_now["peak_rss_gb"], flush=True)
