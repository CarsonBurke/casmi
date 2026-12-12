"""Independent challenge of the signed response using the original spelling and tie-order contract."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank as original
from scripts.discovery import system_assembly_graph as graph
from scripts.discovery import system_assembly_keys as post
from scripts.discovery.far_proposer_grammar import require


def ballots(rows, names, logits, votes, codes):
    canonical, mass = original.graph_votes(rows, codes)
    lookup = {name: i for i, name in enumerate(names)}
    require(
        len(names) == len(lookup) == len(canonical) and lookup.keys() == set(canonical), "changed spelling"
    )
    permutation = [lookup[name] for name in canonical]
    require(np.array_equal(mass, votes[permutation]), "changed reciprocal ranks")
    expected = np.argsort(-logits[permutation], kind="stable")
    require([canonical[i] for i in expected] == names, "changed tie order")


def verify():
    proof = json.loads(checked(graph.ROOT / "scores.json", post.SCORES).read_bytes())
    for key, script in (("controller", "system_assembly_run.py"), ("worker", "system_assembly.py")):
        checked(Path(__file__).with_name(script), proof[key])
    _, offers, _, bank, groups, weights = graph.inputs(proof["graph"])
    for i, (beta, log) in enumerate(zip(weights, proof["logs"], strict=True)):
        blob = io.BytesIO()
        np.save(blob, beta, allow_pickle=False)
        require(
            log["group"] == i
            and log["owners"] == int((groups == i).sum())
            and hashlib.sha256(blob.getvalue()).hexdigest() == log["weights.npy"],
            "changed weight row",
        )
        blob = io.BytesIO()
        offers.filter(pl.Series(groups == i)).write_ipc(blob)
        require(
            hashlib.sha256(blob.getvalue()).hexdigest() == log["offers.arrow"], "changed ballot projection"
        )
    codes = {s: (c, None) for s, c in bank.select("smiles", "code").iter_rows()}
    ranked = pl.read_parquet(
        checked(graph.ROOT / "ranked.parquet", proof["outputs"]["ranked.parquet"]["sha256"])
    )
    rows = ranked.group_by("molecule_id", maintain_order=True).agg("smiles", "joint", "vote_numerator")
    outputs = {
        s: (names, np.asarray(logits), np.asarray(mass, dtype=np.int64))
        for s, names, logits, mass in rows.iter_rows()
    }
    for owner, *role in offers.iter_rows():
        values = outputs.pop(owner, ([], np.empty(0), np.empty(0, dtype=np.int64)))
        ballots(role, *values, codes)
    require(not outputs, "extra owners")
    return len(offers), len(ranked), len(weights)


if __name__ == "__main__":
    with usage.Scope() as scope:
        verified = verify()
    print(verified, usage.process(), scope.report())
