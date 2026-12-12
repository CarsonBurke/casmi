"""Replay the frozen 739-owner primitive ballot, then issue the same policy on Direct."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.disk import clone
from casmi.eval.transfer import checked
from scripts.discovery import system_queries
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as CHEMISTRY
from scripts.discovery.cross_source_search import FIELDS, LOCK, SITE_PROOF
from scripts.discovery.far_proposer_grammar import FIT, require, sha
from scripts.discovery.system_pure_worker import SCHEMA

ROOT = Path("data/tmp/discovery_system_pure_20261211")
WORKER = Path(__file__).with_name("system_pure_worker.py").resolve()
ISSUE = "fcffbb78b688a449a66c96535e3ca2cd7e0eb931c09245c955545b868b385cd7"
PREVIOUS = CHEMISTRY / "issued"
OUTPUTS = ("pure.parquet", "routes.npz")
QUERY = system_queries.QUERY


def physical(root, digest):
    doc = json.loads(checked(root / "release.json", digest).read_bytes())
    path = checked(root / QUERY, doc["outputs"][QUERY]["sha256"])
    return pl.read_parquet(path).select(FIELDS), doc


def validate(offers, routes, expected):
    require(offers.schema == SCHEMA and offers["molecule_id"].equals(expected), "changed owner or schema")
    ids, score, count = (routes[k] for k in ("ids", "score", "count"))
    require(
        ids.shape == score.shape == (len(expected), LIMIT)
        and count.shape == (len(expected),)
        and (count >= 0).all()
        and score.dtype == np.float64
        and ids.dtype == np.int32,
        "bad route axes",
    )
    ok = np.arange(LIMIT) < count[:, None]
    present = offers["smiles"].explode(empty_as_null=False).is_not_null().to_numpy()
    require(
        (offers["smiles"].list.len() == LIMIT).all()
        and np.array_equal(present, ok.ravel())
        and np.array_equal(ids >= 0, ok)
        and (ids[~ok] == -1).all()
        and (score[~ok] == 0).all()
        and np.isfinite(score).all()
        and (np.diff(score, axis=1)[ok[:, 1:]] <= 0).all(),
        "shifted or unordered slots",
    )


def project(raw, work, policy):
    for path in [
        *(INDEX / f for f in (*TABLES, "index.json")),
        CHEMISTRY / "sites.npz",
        CHEMISTRY / "sites.json",
    ]:
        clone(path, work / path.name)
    raw.write_parquet(work / "test.parquet")
    env = dict(
        PATH=os.environ["PATH"],
        CASMI_CACHE_ROOT=str(work / "empty-cache"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        POLARS_MAX_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    subprocess.run([sys.executable, "-I", str(WORKER)], cwd=work, env=env, check=True)
    proof = json.loads((work / "worker.json").read_bytes())
    require(
        proof["outputs"] == {k: receipt.file_digest(work / k) for k in OUTPUTS}
        and proof["worker"] == sha(WORKER)
        and proof["policy"] == policy
        and proof["primitives"] == LOCK
        and proof["sites"] == SITE_PROOF
        and proof["physical"] == sha(work / "test.parquet"),
        "changed worker inputs or response",
    )
    offers = pl.read_parquet(work / "pure.parquet")
    with np.load(work / "routes.npz", allow_pickle=False) as routes:
        validate(offers, routes, raw["molecule_id"].unique(maintain_order=True))
    return proof, offers


def replay():
    old = json.loads(checked(PREVIOUS / "issue.json", ISSUE).read_bytes())
    require(
        old["admitted_fit"] == 0 and old["primitives"] == LOCK and old["sites"] == SITE_PROOF, "role drift"
    )
    raw, _ = physical(FIT.parent, old["release"])
    arm = old["arms"]["query"]
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as scratch:
        work = Path(scratch).resolve()
        doc, offers = project(raw, work, arm["policy"])
        expected = pl.read_parquet(checked(PREVIOUS / "query.parquet", arm["offers"]))
        require(
            len(expected) == len(offers) == 739
            and offers["molecule_id"].equals(expected["molecule_id"])
            and offers["smiles"].to_list() == [pad(row) for row in expected["smiles"].to_list()]
            and doc["legal"] == arm["legal"]
            and doc["legal_count"] == arm["counts"],
            "739 listing or complete support differs",
        )
        with (
            np.load(checked(PREVIOUS / "query.npz", arm["actions"]), allow_pickle=False) as ref,
            np.load(work / "routes.npz", allow_pickle=False) as found,
        ):
            require(
                np.array_equal(ref["count"], found["count"])
                and np.array_equal(ref["ids"][:, :LIMIT], found["ids"])
                and np.array_equal(
                    ref["score"][:, :LIMIT].view(np.uint32), found["score"].astype("f4").view(np.uint32)
                ),
                "739 route or score drift",
            )
    return doc


def generate(query, stage):
    raw, meta = physical(system_queries.ROOT, query)
    ids = raw["molecule_id"].unique(maintain_order=True)
    require(
        len(raw) == meta["scans"] == 2053
        and len(ids) == meta["owners"] == 845
        and system_queries.order_digest(ids) == meta["order_sha256"]
        and meta["allow_promotion"] is False,
        "changed system acquisitions",
    )
    proof = replay()
    with tempfile.TemporaryDirectory(dir=stage.parent) as scratch:
        work = Path(scratch).resolve()
        doc, _ = project(raw, work, proof["policy"])
        for filename in OUTPUTS:
            (work / filename).rename(stage / filename)
    return dict(
        query=query,
        order_sha256=meta["order_sha256"],
        admitted_fit=0,
        original=ISSUE,
        replay=proof,
        runner=sha(Path(__file__)),
        allow_promotion=False,
        **doc,
    )


def seal(ballot, masks):
    """Record common deployment custody after a donor-independent ballot is immutable."""
    from scripts.discovery import system_donors

    proof = json.loads(checked(ROOT / "ballot.json", ballot).read_bytes())
    require(
        proof["runner"] == sha(Path(__file__))
        and proof["worker"] == sha(WORKER)
        and proof["outputs"] == {k: receipt.file_digest(ROOT / k) for k in OUTPUTS}
        and proof["admitted_fit"] == 0,
        "ballot changed before binding",
    )
    checked(system_queries.ROOT / "release.json", proof["query"])
    checked(system_donors.ROOT / "release.json", masks)
    veto = system_donors.load()
    require(
        veto["matched"].shape == (845, 4492)
        and veto["matched"].dtype == bool
        and np.array_equal(veto["matched"], veto["deployment"][veto["group"]])
        and system_queries.order_digest(veto["queries"]) == proof["order_sha256"],
        "bad donor projection",
    )
    return dict(**proof, ballot=ballot, masks=masks, deployments=len(veto["deployment"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="mode")
    draw = commands.add_parser("generate")
    draw.add_argument("--query", required=True)
    lock = commands.add_parser("seal")
    lock.add_argument("--masks", required=True)
    lock.add_argument("--ballot", required=True)
    args = parser.parse_args()
    if args.mode == "generate":
        require(not ROOT.exists(), "ballots already published")
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
            stage = Path(directory) / "sealed"
            stage.mkdir()
            with usage.Scope() as scope:
                doc = generate(args.query, stage)
            doc.update(scope=scope.report(), controller=usage.process())
            receipt.write(stage / "ballot.json", doc)
            stage.rename(ROOT)
        print(sha(ROOT / "ballot.json"), doc)
    else:
        path = ROOT / "release.json"
        require(not path.exists(), "release already published")
        with usage.Scope() as scope:
            doc = seal(args.ballot, args.masks)
        doc.update(seal_scope=scope.report(), seal_process=usage.process())
        receipt.write(path, doc)
        print(sha(path), doc["masks"], doc["outputs"], doc["seal_process"])


if __name__ == "__main__":
    main()
