"""Blind molecular scores for extended logs. Reuse the exact deployed likelihood."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from casmi import usage
from scripts.discovery.assembly_rank import INPUTS, N_FEATURES, choices, features, measurements
from scripts.discovery.assembly_union import DENOMINATOR, pad, votes
from scripts.discovery.far_proposer_grammar import require


def raw_scores(names, graphs, beta, spectrum):
    distinct, logits = {}, {}
    for name in names:
        cert, pieces = graphs[name]
        require(bool(cert) and bool(pieces), "unusable graph")
        if cert not in distinct:
            distinct[cert] = features(np.frombuffer(pieces, np.int64), spectrum) @ beta
        logits[name] = distinct[cert]
    return logits


def weighted(rows, weights, graphs, logits):
    """Fuse any number of complete registered ballots, pooling aliases once per voter."""
    amounts, spelling = {}, {}
    for row, weight in zip(rows, weights, strict=True):
        require(isinstance(weight, int) and weight > 0, "invalid score prior")
        seen = set()
        for name, point in votes(pad(row)).items():
            code = graphs[name][0]
            spelling[name] = spelling.get(name, 0) + point * weight
            if code not in seen:
                amounts[code] = amounts.get(code, 0) + point * weight
                seen.add(code)
    ties = {v: (hashlib.blake2b(v.encode(), digest_size=8).digest(), v) for v in spelling}
    best = {}
    for name in sorted(spelling, key=lambda v: (-spelling[v], ties[v])):
        best.setdefault(graphs[name][0], name)
    names = sorted(best.values(), key=ties.get)
    prior = np.log(np.array([amounts[graphs[v][0]] for v in names], np.int64) / DENOMINATOR)
    physical = np.array([logits[v] for v in names], dtype=np.float64)
    if len(names):
        physical -= np.median(physical)
    return choices(names, prior, physical), (names, prior, physical)


def issue(folder):
    require(
        {p.name for p in folder.iterdir()} == INPUTS and not any(p.is_symlink() for p in folder.iterdir()),
        "unexpected worker file",
    )
    raw = pl.read_ipc(folder / "test.arrow")
    frame = pl.read_ipc(folder / "offers.arrow")
    bank = pl.read_ipc(folder / "graphs.arrow")
    weights = np.load(folder / "weights.npy", allow_pickle=False)
    require(weights.shape == (N_FEATURES,) and np.isfinite(weights).all(), "bad coefficients")
    require(frame["molecule_id"].equals(raw["molecule_id"].unique(maintain_order=True)), "roster mismatch")
    require(
        frame.columns == ["molecule_id", "names"] and bank.columns == ["smiles", "code", "paths"],
        "disallowed columns",
    )
    graphs = {name: (code, payload) for name, code, payload in bank.iter_rows()}
    require(
        len(graphs) == len(bank) and set(graphs) == {v for names in frame["names"] for v in names},
        "graph exposure",
    )
    result = []
    for names, spec in zip(
        frame["names"].to_list(), raw.partition_by("molecule_id", maintain_order=True), strict=True
    ):
        require(sorted(set(names)) == names, "invalid offers")
        logits = raw_scores(names, graphs, weights, measurements(spec))
        result.append([logits[name] for name in names])
    frame.with_columns(pl.Series("raw", result, dtype=pl.List(pl.Float64))).write_ipc(folder / "reply.arrow")


if __name__ == "__main__":
    for line in sys.stdin:
        require(line.strip() == "next", "invalid call")
        issue(Path.cwd())
        stats = usage.process()
        print("done", stats["cpu_s"], stats["peak_rss_gb"], flush=True)
