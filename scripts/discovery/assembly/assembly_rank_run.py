"""Verify role-specific training, project each signed group and seal both arm responses."""

import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank as issuer
from scripts.discovery import assembly_rank_fit as trained
from scripts.discovery import assembly_union_judge as upstream
from scripts.discovery.assembly_rank_cohort import ROOT, cohort, list_names
from scripts.discovery.assembly_union import LIMIT, ROLES
from scripts.discovery.assembly_union_run import ARMS
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import eligible

TRAIN = "d20e61f86c286187054d47ad1a2717da4a5c50c7f4180c5db0f8b1ff55ce901e"
GRAPH = "327b563c732f9854746c5f8f2f036d0dedddceda3c3f2afd7649dd9731aef291"
ISSUER = Path(issuer.__file__).resolve()
DEST = ROOT / "issued"


def assignment(mask, projections):
    """The predictions require exact training exclusions, including multi-source combinations."""
    index = []
    for row in mask:
        valid = np.flatnonzero((projections == row).all(axis=1))
        require(len(valid) == 1, "missing or ambiguous mask")
        index.append(valid[0])
    return np.asarray(index)


def inputs():
    original, lists, release = upstream.lock(upstream.DEST)
    proof = json.loads(checked(trained.PROOF, TRAIN).read_bytes())
    require(proof["scripts"] == trained.sources(), "training code drift")
    require((proof["domains"], proof["split"]) == (trained.DOMAINS, trained.cohort.sites.ROLES), "role drift")
    owners, _, _, _, exposure, masks = cohort()
    with np.load(checked(trained.PARAMS, proof["parameters"])) as f:
        require(
            np.array_equal(f["eligible"], exposure) and np.array_equal(f["deployment"], masks), "exposure"
        )
        weights = f["weights"]
    inventory = json.loads(checked(trained.graphs.PROOF, GRAPH).read_bytes())
    require(
        inventory["union"] == upstream.ISSUED and inventory["builder"] == sha(Path(trained.graphs.__file__)),
        "bank source",
    )
    bank = checked(trained.graphs.BANK, inventory["bank"])
    roster = original["query"]["molecule_id"]
    rules, _ = eligible(roster, owners["molecule_id"])
    groups = assignment(rules["matched"], masks)
    require(len(roster) == 739 and len(np.unique(groups)) == len(weights), "missing group")
    return original, lists, release, groups, weights, proof["stats"], bank


@contextmanager
def worker(folder):
    folder.mkdir()
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS")
        if k in os.environ
    }
    env.update(
        {"CUDA_VISIBLE_DEVICES": "", "CASMI_CACHE_ROOT": str(folder.parent / ("empty-" + folder.name))}
    )
    with subprocess.Popen(
        [sys.executable, "-I", str(ISSUER)],
        cwd=folder,
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        try:
            yield child
        finally:
            child.stdin.close()
            require(child.wait() == 0, "issuer failed")


def verify_response(offers, reply):
    require(tuple(reply.columns) == ("molecule_id", *issuer.METHODS, *issuer.TERMS), "unexpected scores")
    require(reply["molecule_id"].equals(offers["molecule_id"]), "swapped roster")
    for streams, record in zip(offers.select(*ROLES).iter_rows(), reply.iter_rows(named=True), strict=True):
        allowed = {s for row in streams for s in row if s}
        names = record["proposals"]
        require(len(set(names)) == len(names) and set(names) <= allowed, "unlogged candidate")
        expected = issuer.choices(
            names, np.asarray(record["rank_prior"]), np.asarray(record["physical_score"])
        )
        for name in issuer.METHODS:
            require(record[name] == expected[name] and len(record[name]) == LIMIT, "unexpected ranking")


def run():
    scope = usage.Scope()
    require(not DEST.exists(), "already issued")
    original, _, release, groups, weights, stats, bank_path = inputs()
    bank = pl.read_parquet(bank_path)
    raw = {k: load(k + "/test.parquet") for k in ARMS}
    replies = {k: [] for k in ARMS}
    log = []
    with tempfile.TemporaryDirectory(dir=ROOT.resolve()) as temp:
        paths = {k: Path(temp) / str(i) for i, k in enumerate(ARMS)}
        stage = Path(temp) / "ready"
        stage.mkdir()
        with ExitStack() as stack:
            workers = {k: stack.enter_context(worker(d)) for k, d in paths.items()}
            for i, beta in enumerate(weights):
                entry = {"index": i, "queries": int((groups == i).sum()), "owners": stats[i]["owners"]}
                for k, child in workers.items():
                    out = paths[k]
                    frame = original[k].filter(pl.Series(groups == i))
                    ids = frame["molecule_id"]
                    names = list_names(frame)
                    bank.filter(pl.col("smiles").is_in(names.implode())).write_ipc(out / "graphs.arrow")
                    frame.write_ipc(out / "offers.arrow")
                    raw[k].filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(out / "test.arrow")
                    np.save(out / "weights.npy", beta)
                    entry[k] = {name: sha(out / name) for name in issuer.INPUTS}
                    child.stdin.write("next\n")
                    child.stdin.flush()
                for k, child in workers.items():
                    msg = child.stdout.readline().strip().split()
                    require(len(msg) == 3 and msg[0] == "done", "missing response")
                    out = paths[k]
                    reply = pl.read_ipc(out / "reply.arrow", memory_map=False)
                    verify_response(original[k].filter(pl.Series(groups == i)), reply)
                    replies[k].append(reply)
                    entry[k].update(answer=sha(out / "reply.arrow"), cpu=float(msg[1]), rss=float(msg[2]))
                    for p in out.iterdir():
                        p.unlink()
                log.append(entry)
        proofs = {}
        for k in ARMS:
            frame = pl.concat(replies[k]).sort("molecule_id")
            verify_response(original[k], frame)
            path = stage / (k + ".parquet")
            frame.write_parquet(
                path,
                metadata={
                    "casmi.raw": release["outputs"][k + "/test.parquet"]["sha256"],
                    "trained": TRAIN,
                    "baseline": upstream.ISSUED,
                    "arm": k,
                    "bank": GRAPH,
                },
            )
            proofs[k] = {"sha": sha(path), "proposals": int(frame["proposals"].list.len().sum())}
        doc = {
            "train": TRAIN,
            "bank": GRAPH,
            "union": upstream.ISSUED,
            "release": RELEASE,
            "worker": sha(ISSUER),
            "controller": sha(Path(__file__)),
            "logs": log,
            "arms": proofs,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(stage / "issue.json", doc)
        stage.rename(DEST)
    print(sha(DEST / "issue.json"), proofs, doc["process"], doc["usage"])


if __name__ == "__main__":
    run()
