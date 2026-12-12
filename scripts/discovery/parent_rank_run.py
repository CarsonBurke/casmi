"""Enforce physical contributor deletion and bind all paired outputs before grading."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from casmi import receipt, usage
from casmi.disk import clone
from scripts.discovery.far_panel_replay import RELEASE, bound, load
from scripts.discovery.far_proposer import INDEX_SHA, N_BIN, SIGNAL
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import BASE, OWNER_SHA, SCAN_SHA, load_index, require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, PARTNER, eligible, partner, project_signal
from scripts.discovery.parent_rank import OUTPUTS
from scripts.discovery.parent_rank_fit import MODEL, ROOT, WITNESS
from scripts.discovery.ring_assembly_search import SIGNAL_SHA

FITTED = "c11f69ba22f8e73c3ee3101af95a7d389ae12ceac28e1e1e083cbcf7dc3c2ca4"
ISSUER = Path(__file__).with_name("parent_rank_issue.py").resolve()
DEST = ROOT / "issued"
ARMS = ("query", "placebo")


def models():
    proof = MODEL.with_suffix(".json")
    require(sha(proof) == FITTED, "unsigned models")
    doc = json.loads(proof.read_bytes())
    require(
        doc["witness"] == WITNESS and doc["contacts"] == PARTNER and doc["domains"] == DOMAINS, "fit drift"
    )
    require(doc["script"] == sha(Path(__file__).with_name("parent_rank_fit.py")), "trainer drift")
    require(doc["features"] == sha(Path(__file__).with_name("parent_rank.py")), "features drift")
    require(doc["models"] == sha(MODEL), "changed weights")
    with np.load(MODEL, allow_pickle=False) as z:
        return z["weights"], z["eligible"]


def signal():
    archive, proof = (BASE / "issued" / name for name in SIGNAL)
    require(
        sha(proof) == SIGNAL_SHA and json.loads(proof.read_bytes())["signal"] == sha(archive), "signal drift"
    )
    with np.load(archive) as z:
        owners = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owners), 4 * N_BIN))
    return matrix, owners


@contextmanager
def worker(folder):
    folder.mkdir()
    env = {
        key: os.environ[key]
        for key in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if key in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(folder.parent / ("empty-" + folder.name))
    with subprocess.Popen(
        [sys.executable, "-I", str(ISSUER)],
        cwd=folder,
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            require(proc.wait() == 0, "issuer failure")


def model_index(masks, keep):
    """No fallback to control weights. The eligibility set must match exactly."""
    hits = np.flatnonzero((masks[:-1] == keep).all(axis=1))
    require(len(hits) > 0, "no model for eligibility")
    return int(hits[0])


def run_groups(folder, raw, roster, roles, weights, masks):
    table = load_index(BASE, INDEX_SHA)
    contacts = partner()
    matrix, owners = signal()
    distinct, assignment = np.unique(roles, axis=0, return_inverse=True)
    outputs = {arm: [] for arm in ARMS}
    logs = []
    with ExitStack() as stack:
        folders = {arm: folder / str(k) for k, arm in enumerate(ARMS)}
        procs = {k: stack.enter_context(worker(v)) for k, v in folders.items()}
        for k, keep in enumerate(distinct):
            ix = model_index(masks, keep)
            ids = roster.filter(pl.Series(assignment == k))
            projected = subset(table, contacts, keep).drop("skeleton")
            log = {"index": ix, "owners": int(keep.sum()), "queries": len(ids), "parts": len(projected)}
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                staged = Path(temp)
                projected.write_ipc(staged / "parts.arrow")
                project_signal(matrix, owners, keep, staged / "measured.npz")
                np.save(staged / "weights.npy", weights[ix])
                log["fit"] = {f.name: sha(f) for f in staged.iterdir()}
                for arm, proc in procs.items():
                    target = folders[arm]
                    for f in staged.iterdir():
                        clone(f, target / f.name)
                    raw[arm].filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(
                        target / "test.arrow"
                    )
                    log[arm] = {"input": sha(target / "test.arrow")}
                    proc.stdin.write("issue\n")
                    proc.stdin.flush()
                for arm, proc in procs.items():
                    response = proc.stdout.readline().strip().split()
                    require(len(response) == 3 and response[0] == "done", "no response")
                    target = folders[arm]
                    log[arm].update(
                        cpu=float(response[1]), rss=float(response[2]), output=sha(target / "response.arrow")
                    )
                    result = pl.read_ipc(target / "response.arrow", memory_map=False)
                    require(result["molecule_id"].equals(ids), "partial roster")
                    outputs[arm].append(result)
                    for file in target.iterdir():
                        file.unlink()
            logs.append(log)
    return {k: pl.concat(v).sort("molecule_id") for k, v in outputs.items()}, logs


def run():
    scope = usage.Scope()
    require(not DEST.exists(), "unused destination required")
    weights, masks = models()
    release = bound(RELEASE)
    raw = {arm: load(arm + "/test.parquet") for arm in ARMS}
    roster = raw["query"]["molecule_id"].unique(maintain_order=True)
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        folder = Path(scratch).resolve()
        results, logs = run_groups(folder, raw, roster, roles["matched"], weights, masks)
        frozen = folder / "output"
        frozen.mkdir()
        proofs = {}
        for arm, frame in results.items():
            require(frame["molecule_id"].equals(roster) and len(frame) == 739, "roster drift")
            for key in OUTPUTS:
                name = arm + "-" + key
                path = frozen / f"{name}.parquet"
                output = frame.select("molecule_id", pl.col(key).alias("smiles"))
                require(output["smiles"].list.len().max() <= 25, "budget violation")
                output.write_parquet(
                    path,
                    metadata={
                        "casmi.raw": release["outputs"][arm + "/test.parquet"]["sha256"],
                        "casmi.fit_scans": SCAN_SHA,
                        "casmi.fit_owners": OWNER_SHA,
                        "name": name,
                        "projected_fit": DOMAINS,
                        "fitted": FITTED,
                        "issuer": sha(ISSUER),
                    },
                )
                proofs[name] = sha(path)
        report = {
            "release": RELEASE,
            "models": FITTED,
            "masks": DOMAINS,
            "issuer": sha(ISSUER),
            "runner": sha(Path(__file__)),
            "proofs": proofs,
            "groups": logs,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(frozen / "issue.json", report)
        frozen.rename(DEST)
    print(sha(DEST / "issue.json"), len(logs), logs[-1], report["usage"], report["process"])


if __name__ == "__main__":
    run()
