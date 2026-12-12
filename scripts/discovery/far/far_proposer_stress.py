"""Physical source ablation. Construct each allowed donor set before the frozen ranker can read it."""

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
from scripts.discovery.far_proposer_contacts import MASK, PROOF, subset
from scripts.discovery.far_proposer_grammar import BASE, OWNER_SHA, SCAN_SHA, load_index, require, sha
from scripts.discovery.far_proposer_judge import ISSUED, lock
from scripts.discovery.far_proposer_run import ARMS, DEST, ISSUER
from scripts.discovery.far_proposer_source import SOURCE

DOMAINS = "2c523d9e081b34ada2e6035f8efcbc01a642ab5b2153d0d65992f664b18f03ed"
PARTNER = "2fc36741b7b2c86af71c28a90a09f8278ac6a2931a0c3f4ebb765e8a04fd8933"
WORKER = Path(__file__).with_name("far_proposer_fold.py").resolve()
OUT = SOURCE / "issued"


def eligible(query, refs):
    """Produce a nested ablation for each source combination, preserving multi-source exclusions."""
    path = SOURCE / "roles.json"
    require(sha(path) == DOMAINS, "unknown source plan")
    plan = json.loads(path.read_bytes())
    require(plan["issued"] == ISSUED and plan["release"] == RELEASE, "changed acquisition release")
    require(
        sha(SOURCE / "roles.npz") == plan["masks"] and sha(SOURCE / "domains.parquet") == plan["labels"],
        "source drift",
    )
    profile = pl.read_parquet(SOURCE / "domains.parquet")
    require(profile["molecule_id"].equals(pl.concat([query, refs])), "unknown population")
    libraries = profile["source"].to_list()
    excluded = {"gnps", "enveda"}
    n = len(query)
    with np.load(SOURCE / "roles.npz") as z:
        targets, roles = z["targets"], z["roles"]
    require([plan["levels"][i] for i in targets] == libraries[:n], "source profile mismatch")
    expected = np.array([[set(level).isdisjoint(v) for v in libraries[n:]] for level in plan["levels"]])
    require(np.array_equal(roles, expected), "unremoved contributor")
    strict = roles & np.array([excluded.isdisjoint(v) for v in libraries[n:]])
    require(strict.any(axis=1).all(), "no eligible donor")
    return {name: values[targets] for name, values in (("matched", roles), ("strict", strict))}, profile


def partner():
    require(sha(PROOF) == PARTNER, "unbound partner table")
    doc = json.loads(PROOF.read_bytes())
    require(doc["index"] == INDEX_SHA and sha(MASK) == doc["contacts"], "incompatible incidence mask")
    return np.load(MASK)


@contextmanager
def worker(folder):
    folder.mkdir()
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(folder.parent / "empty-cache")
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER)],
        cwd=folder,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            require(proc.wait() == 0, "isolated issuer failed")


def project_signal(matrix, owners, keep, path):
    """Remove all recordings of an excluded owner, including its other acquisitions."""
    rows = keep[owners]
    who = (np.cumsum(keep, dtype=np.int32) - 1)[owners[rows]]
    require(np.array_equal(np.unique(who), np.arange(keep.sum())), "projected recordings lost")
    x = matrix[rows]
    np.savez(path, data=x.data, indices=x.indices, indptr=x.indptr, owner=who)


def two_arms(root, roster, raw, masks, table, contacts, signal):
    """Send exactly one projected fit to each fresh process at a time. Clear state at each group."""
    unique, assignment = np.unique(masks, axis=0, return_inverse=True)
    subsets = {arm: [] for arm in ARMS}
    codes = []
    with ExitStack() as stack:
        work = {arm: root / str(i) for i, arm in enumerate(ARMS)}
        procs = {arm: stack.enter_context(worker(work[arm])) for arm in ARMS}
        for g, keep in enumerate(unique):
            ids = roster.filter(pl.Series(assignment == g))
            projected = subset(table, contacts, keep).drop("skeleton")
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                path = Path(scratch)
                projected.write_ipc(path / "parts.arrow")
                project_signal(*signal, keep, path / "measured.npz")
                codes.append(
                    {
                        "n": len(ids),
                        "kept": int(keep.sum()),
                        "parts": len(projected),
                        "fit": sha(path / "parts.arrow"),
                        "signal": sha(path / "measured.npz"),
                    }
                )
                for arm in ARMS:
                    for f in ("measured.npz", "parts.arrow"):
                        clone(path / f, work[arm] / f)
                    raw[arm].filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(
                        work[arm] / "test.arrow"
                    )
                    procs[arm].stdin.write("issue\n")
                    procs[arm].stdin.flush()
                for arm in ARMS:
                    require(procs[arm].stdout.readline().strip() == "done", "issuer exited without a result")
                    subset_response = pl.read_ipc(work[arm] / "response.arrow", memory_map=False)
                    require(subset_response["molecule_id"].equals(ids), "partial response")
                    subsets[arm].append(subset_response)
                    for f in work[arm].iterdir():
                        f.unlink()
    answers = {arm: pl.concat(rows).sort("molecule_id") for arm, rows in subsets.items()}
    require(answers["query"]["routes"].equals(answers["placebo"]["routes"]), "changed search")
    return answers, codes


def run():
    scope = usage.Scope()
    require(not OUT.exists(), "fresh release required")
    lock()
    parent = bound(RELEASE)
    raw = {arm: load(f"{arm}/test.parquet") for arm in ARMS}
    roster = raw["query"]["molecule_id"].unique(maintain_order=True)
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    table = load_index(BASE, INDEX_SHA)
    contacts = partner()
    with np.load(DEST / SIGNAL[0]) as z:
        owners = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owners), 4 * N_BIN))
    variants = {}
    with tempfile.TemporaryDirectory(dir=SOURCE) as scratch:
        output = Path(scratch) / "results"
        output.mkdir()
        for name, masks in roles.items():
            with tempfile.TemporaryDirectory(dir=scratch) as staging:
                answers, profiles = two_arms(
                    Path(staging).resolve(), roster, raw, masks, table, contacts, (matrix, owners)
                )
            proofs = {}
            for arm, v in answers.items():
                require(v["molecule_id"].equals(roster) and v.height == 739, "incorrect assembled order")
                path = output / f"{name}-{arm}.parquet"
                v.drop("routes").write_parquet(
                    path,
                    metadata={
                        "casmi.raw": parent["outputs"][f"{arm}/test.parquet"]["sha256"],
                        "casmi.fit_scans": SCAN_SHA,
                        "casmi.fit_owners": OWNER_SHA,
                        "projected_fit": DOMAINS,
                        "policy": name,
                        "issuer": sha(ISSUER),
                    },
                )
                proofs[arm] = sha(path)
            routes = answers["query"]["routes"].to_list()
            variants[name] = {"proofs": proofs, "profiles": profiles, "routes": routes}
            print(name, len(profiles), sum(routes), proofs, flush=True)
        report = {
            "original": ISSUED,
            "profiles": DOMAINS,
            "partner": PARTNER,
            "issuer": sha(ISSUER),
            "worker": sha(WORKER),
            "runner": sha(Path(__file__)),
            "variants": variants,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(output / "issue.json", report)
        output.rename(OUT)
        print(sha(OUT / "issue.json"), report["usage"], report["process"])


if __name__ == "__main__":
    run()
