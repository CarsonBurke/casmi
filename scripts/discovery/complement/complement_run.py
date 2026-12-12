"""Project the same donor vetoes and freeze extended-chemistry proposals. No grading or answer queries."""

from __future__ import annotations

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
from scripts.discovery.complement_grammar import GRAMMAR, RECEIPT
from scripts.discovery.complement_grammar import ROOT as OUTPUT
from scripts.discovery.complement_search import LINKS
from scripts.discovery.cross_source_grammar import INDEX, ROOT, TABLES
from scripts.discovery.cross_source_index import LOCK, SITES
from scripts.discovery.cross_source_mixed_run import ARMS, SIDES, expanded
from scripts.discovery.cross_source_run import physical
from scripts.discovery.cross_source_search import SITE_PROOF
from scripts.discovery.far_panel_replay import RELEASE, bound, load
from scripts.discovery.far_proposer import INDEX_SHA, N_BIN, SIGNAL
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_judge import lock
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import DOMAINS, eligible, project_signal

WORKER = Path(__file__).with_name("complement_search.py").resolve()
RESULT = OUTPUT / "issued"


@contextmanager
def isolate(folder):
    chemistry = folder / "chemistry"
    chemistry.mkdir(parents=True)
    for src in [*(INDEX / f for f in (*TABLES, "index.json")), SITES, ROOT / "sites.json", GRAMMAR, RECEIPT]:
        clone(src, chemistry / src.name)
    (folder / "batch").mkdir()
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(folder / "empty-cache")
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
            require(proc.wait() == 0, "issuer failure")


def project(root, allowed, roster, arms, signature, fit, matrix):
    """Layout matches the signed 36849 views. Extra inputs are the two connector assets only."""
    unique, group = np.unique(allowed, axis=0, return_inverse=True)
    responses = {k: [] for k in arms}
    views = []
    with ExitStack() as stack:
        folders = {arm: root / str(i) for i, arm in enumerate(arms)}
        procs = {arm: stack.enter_context(isolate(folders[arm])) for arm in arms}
        for i, keep in enumerate(unique):
            selected = roster.filter(pl.Series(group == i))
            table = subset(*fit, keep).drop("skeleton")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                f = Path(tmp)
                table.write_ipc(f / "parts.arrow")
                project_signal(*matrix, keep, f / "measured.npz")
                views.append(
                    {
                        "n": len(selected),
                        "parts": len(table),
                        "dictionary": sha(f / "parts.arrow"),
                        "signal": sha(f / "measured.npz"),
                        "fit": int(keep.sum()),
                    }
                )
                for arm, raw in arms.items():
                    batch = folders[arm] / "batch"
                    for name in ("parts.arrow", "measured.npz"):
                        clone(f / name, batch / name)
                    raw.filter(pl.col("molecule_id").is_in(selected.implode())).write_ipc(
                        batch / "test.arrow"
                    )
                    procs[arm].stdin.write("issue\n")
                    procs[arm].stdin.flush()
                for arm, proc in procs.items():
                    require(proc.stdout.readline().strip() == "done", "incomplete response")
                    batch = folders[arm] / "batch"
                    result = pl.read_ipc(batch / "offers.arrow", memory_map=False)
                    require(result["molecule_id"].equals(selected), "wrong order")
                    responses[arm].append(result)
                    for item in batch.iterdir():
                        item.unlink()
                if i == 0 or i % 8 == 7:
                    print(
                        i + 1,
                        len(unique),
                        sum(t["n"] for t in views),
                        int(responses["query"][-1]["families"].sum()),
                        "groups on latest mask",
                        flush=True,
                    )
    full = {arm: pl.concat(v).sort("molecule_id") for arm, v in responses.items()}
    require(full["query"]["routes"].equals(full["visible"]["routes"]), "arm-specific route drift")
    signature["views"] = views
    return full


def run():
    scope = usage.Scope()
    require(not RESULT.exists(), "new destination required")
    lock()
    parent = bound(RELEASE)
    raw = load("query/test.parquet")
    views = {k: physical(raw, k) for k in ARMS}
    roster = raw["molecule_id"].unique(maintain_order=True)
    allowed, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    fit = expanded()
    with np.load(DEST / SIGNAL[0]) as z:
        owners = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owners), 4 * N_BIN))
    signature = {
        "base": INDEX_SHA,
        "expanded": SIDES,
        "grammar": LOCK,
        "links": LINKS,
        "sites": SITE_PROOF,
        "cohort": RELEASE,
        "domains": DOMAINS,
        "worker": sha(WORKER),
        "runner": sha(Path(__file__)),
        "outputs": {},
    }
    with tempfile.TemporaryDirectory(dir=OUTPUT) as scratch:
        path = Path(scratch)
        archive = path / "out"
        archive.mkdir()
        for name, masks in allowed.items():
            proof = {}
            with tempfile.TemporaryDirectory(dir=path) as run_dir:
                responses = project(Path(run_dir), masks, roster, views, proof, fit, (matrix, owners))
            for arm, response in responses.items():
                require(
                    response["molecule_id"].equals(roster) and response.height == 739,
                    "changed full population",
                )
                output = archive / f"{name}-{arm}.parquet"
                response.write_parquet(
                    output,
                    metadata={
                        "policy": name,
                        "arm": arm,
                        "worker": signature["worker"],
                        "source": DOMAINS,
                        "raw": parent["outputs"]["query/test.parquet"]["sha256"],
                    },
                )
                proof[arm] = sha(output)
            proof["routes"] = int(responses["query"]["routes"].sum())
            proof["families"] = int(responses["query"]["families"].sum())
            signature["outputs"][name] = proof
            print(name, proof["routes"], len(proof["views"]), proof["query"], flush=True)
        signature.update(usage=scope.report(), process=usage.process())
        receipt.write(archive / "issue.json", signature)
        archive.rename(RESULT)
        print(sha(RESULT / "issue.json"), signature["process"], signature["usage"])


if __name__ == "__main__":
    run()
