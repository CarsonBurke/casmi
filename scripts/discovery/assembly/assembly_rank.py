"""Blind choice over frozen spellings. One isolated worker per intensity arm."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from casmi import usage
from scripts.discovery.assembly_rank_evidence import N_FEATURES, features, measurements
from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, MIXTURES, ROLES, pad, votes
from scripts.discovery.far_proposer_grammar import require

METHODS = ("graph", "physical", "joint")
TERMS = ("proposals", "rank_prior", "physical_score")
INPUTS = {"test.arrow", "offers.arrow", "graphs.arrow", "weights.npy"}


def graph_votes(lists, graphs):
    """Group by certified drawing. One contribution per component, at its first occupied slot."""
    total, spelling, ties, canonical = {}, {}, {}, {}
    for weight, row in zip(MIXTURES["union"], lists, strict=True):
        seen = set()
        for name, value in votes(pad(row)).items():
            code = graphs[name][0] or name
            canonical[name] = code
            ties[name] = hashlib.blake2b(name.encode(), digest_size=8).digest()
            spelling[name] = spelling.get(name, 0) + weight * value
            if code not in seen:
                total[code] = total.get(code, 0) + weight * value
                seen.add(code)
    best = {}
    for name in sorted(spelling, key=lambda v: (-spelling[v], ties[v], v)):
        best.setdefault(canonical[name], name)
    names = sorted(best.values(), key=lambda v: (ties[v], v))
    return names, np.array([total[canonical[v]] for v in names], np.int64)


def choices(names, prior, score):
    require(len(names) == len(score) == len(prior) and np.isfinite([prior, score]).all(), "invalid vote")
    terms = {"graph": prior, "physical": score, "joint": prior + 0.5 * score}
    return {k: pad([names[j] for j in np.argsort(-v, kind="stable")[:LIMIT]]) for k, v in terms.items()}


def predict(rows, spectrum, weights, graphs):
    names, mass = graph_votes(rows, graphs)
    rank = np.log(mass / DENOMINATOR)
    score = np.zeros(len(names))
    valid = np.zeros(len(names), bool)
    for i, name in enumerate(names):
        payload = graphs[name][1]
        if payload:
            score[i] = features(np.frombuffer(payload, np.int64), spectrum) @ weights
            valid[i] = True
    if valid.any():
        score[valid] -= np.median(score[valid])
    result = choices(names, rank, score)
    result.update(proposals=names, rank_prior=rank.tolist(), physical_score=score.tolist())
    return result


def issue(directory):
    require(
        {p.name for p in directory.iterdir()} == INPUTS
        and not any(p.is_symlink() for p in directory.iterdir()),
        "invalid workspace",
    )
    frame = pl.read_ipc(directory / "offers.arrow")
    raw = pl.read_ipc(directory / "test.arrow")
    bank = pl.read_ipc(directory / "graphs.arrow")
    beta = np.load(directory / "weights.npy", allow_pickle=False)
    require(beta.shape == (N_FEATURES,) and np.isfinite(beta).all(), "invalid weights")
    require(tuple(frame.columns) == ("molecule_id", *ROLES), "invalid offer schema")
    require(frame["molecule_id"].equals(raw["molecule_id"].unique(maintain_order=True)), "wrong group")
    require(tuple(bank.columns) == ("smiles", "code", "paths"), "graph inventory")
    graphs = {s: (c, p) for s, c, p in bank.iter_rows()}
    requests = {s for streams in frame.select(*ROLES).iter_rows() for row in streams for s in row if s}
    require(set(graphs) == requests and len(graphs) == len(bank), "nonlocal graphs")
    grouped = raw.partition_by("molecule_id", maintain_order=True)
    result = [
        predict(stream, measurements(scans), beta, graphs)
        for stream, scans in zip(frame.select(*ROLES).iter_rows(), grouped, strict=True)
    ]
    schema = {k: pl.List(pl.String) for k in (*METHODS, "proposals")}
    schema.update(rank_prior=pl.List(pl.Float64), physical_score=pl.List(pl.Float64))
    frame.select("molecule_id").hstack(pl.DataFrame(result, schema=schema)).write_ipc(
        directory / "reply.arrow"
    )


if __name__ == "__main__":
    for line in sys.stdin:
        require(line.strip() == "next", "unexpected request")
        issue(Path.cwd())
        cost = usage.process()
        print("done", cost["cpu_s"], cost["peak_rss_gb"], flush=True)
