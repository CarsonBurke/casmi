"""Independent compact-control issuer. Only measured fit partitions and frozen class weights."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from casmi import receipt, usage
from casmi.disk import clone
from scripts.discovery.complement_grammar import GRAMMAR, RECEIPT
from scripts.discovery.complement_learn_fit import WITNESSES, labels
from scripts.discovery.complement_learn_run import FIT, models
from scripts.discovery.complement_learn_run import ROOT as LEARN
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as CHEM
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_run import physical
from scripts.discovery.far_proposer import N_BIN, SIGNAL
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import project_signal
from scripts.discovery.parent_rank_witness import cohorts
from scripts.discovery.ring_assembly_search import SIGNAL_SHA

ROOT = Path("data/tmp/discovery_complement_allocation_20261211")
ISSUER = Path(__file__).with_name("complement_allocation.py").resolve()


def partition():
    owners, scans, idx, disjoint, train, _ = cohorts()
    with np.load(LEARN / "weights.npz") as data:
        roles = data["roles"]
    fit = models({"frozen": roles})
    order = sorted(range(len(roles)), key=lambda i: -int((train & roles[i]).sum()))
    held = np.unique(labels()[:, 0])
    held = held[~train[held]]
    require(len(held) == 263, "changed reserved cohort")
    groups = defaultdict(list)
    for q in held:
        for i in order:
            if not (train & roles[i] & ~disjoint[idx[q]]).any():
                groups[i].append(q)
                break
    require(sum(map(len, groups.values())) == len(held), "unsupported reserved controls")
    projection = {}
    for i, qs in groups.items():
        keep = train & roles[i]
        require(
            not keep[held].any() and all(not (keep & ~disjoint[idx[q]]).any() for q in qs), "control leakage"
        )
        projection[i] = (qs, keep, fit[roles[i].tobytes()])
    return owners, scans, held, projection


def signal():
    path, proof = (DEST / name for name in SIGNAL)
    require(
        sha(proof) == SIGNAL_SHA and sha(path) == json.loads(proof.read_bytes())["signal"],
        "measurement drift",
    )
    with np.load(path) as z:
        owner = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owner), 4 * N_BIN))
    return matrix, owner


def issue(root, scans, projection):
    matrix, owner = signal()
    fit = expanded()
    chem = root / "chemistry"
    chem.mkdir()
    for source in [
        *(INDEX / f for f in (*TABLES, "index.json")),
        SITES,
        CHEM / "sites.json",
        GRAMMAR,
        RECEIPT,
    ]:
        clone(source, chem / source.name)
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(root / "empty-cache")
    views = {}
    rows = []
    grouped = physical(scans, "query").partition_by("molecule_id", maintain_order=True)
    with subprocess.Popen(
        [sys.executable, "-I", str(ISSUER)],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        try:
            for i, (qs, keep, weights) in projection.items():
                batch = root / "batch"
                batch.mkdir()
                subset(*fit, keep).drop("skeleton").write_ipc(batch / "parts.arrow")
                project_signal(matrix, owner, keep, batch / "measured.npz")
                np.save(batch / "weights.npy", weights)
                raw = pl.concat([grouped[q] for q in qs])
                raw.write_ipc(batch / "test.arrow")
                views[str(i)] = {f.name: sha(f) for f in batch.iterdir()}
                worker.stdin.write("issue\n")
                worker.stdin.flush()
                require(worker.stdout.readline().strip() == "done", "failed to return")
                offers = pl.read_ipc(batch / "offers.arrow", memory_map=False)
                require(
                    offers["molecule_id"].equals(raw["molecule_id"].unique(maintain_order=True)),
                    "control order",
                )
                rows.append(offers)
                for f in batch.iterdir():
                    f.unlink()
                batch.rmdir()
        finally:
            worker.stdin.close()
            require(worker.wait() == 0, "worker failure")
    return pl.concat(rows), views


def main():
    scope = usage.Scope()
    require(not ROOT.exists(), "immutable release")
    owners, scans, held, projection = partition()
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as scratch:
        root = Path(scratch)
        rows, views = issue(root, scans, projection)
        order = owners[held].select("molecule_id")
        rows = order.join(rows, on="molecule_id", how="inner", validate="1:1", maintain_order="left")
        require(rows["molecule_id"].equals(order["molecule_id"]), "lost control")
        release = root / "release"
        release.mkdir()
        path = release / "offers.parquet"
        rows.write_parquet(path)
        doc = {
            "issuer": sha(ISSUER),
            "runner": sha(Path(__file__)),
            "models": FIT,
            "labels": WITNESSES,
            "views": views,
            "offers": sha(path),
            "classes": int(rows["families"].sum()),
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(release / "issue.json", doc)
        release.rename(ROOT)
    print(sha(ROOT / "issue.json"), doc["classes"], len(views), doc["usage"], doc["process"])


if __name__ == "__main__":
    main()
