"""Physical source isolation and paired contrasts, without access to grading tables."""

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
from scripts.discovery.complement_grammar import GRAMMAR, RECEIPT
from scripts.discovery.complement_learn_witness import ROOT
from scripts.discovery.complement_run import ARMS
from scripts.discovery.complement_run import RESULT as PRIOR
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as CHEM
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_run import physical
from scripts.discovery.far_panel_replay import RELEASE, bound, load
from scripts.discovery.far_proposer import N_BIN, SIGNAL
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_judge import lock
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import eligible, project_signal

FIT = "8f14b61fceb391ad29b951e94885fbdf6f8d12919fb3fb1f3b39e5161e2533f7"
FIXED = "915727cdc3e2f9066a39d99ed03a6d8da8462761600c4f64630c98082b0a7a0c"
ISSUER = Path(__file__).with_name("complement_learn_issue.py").resolve()
RESULT = ROOT / "issued"


def models(roles):
    proof = ROOT / "fit.json"
    require(sha(proof) == FIT, "unverified learners")
    meta = json.loads(proof.read_bytes())
    require(
        meta["fit"] == sha(Path(__file__).with_name("complement_learn_fit.py"))
        and meta["features"] == sha(Path(__file__).with_name("complement_learn.py"))
        and meta["weights"] == sha(ROOT / "weights.npz"),
        "fit drift",
    )
    with np.load(ROOT / "weights.npz") as data:
        masks, weights = data["roles"], data["weights"]
        require(
            np.array_equal(data["train"], np.arange(4492) % 5 != 2)
            and np.array_equal(masks, np.unique(np.vstack(list(roles.values())), axis=0)),
            "unknown role axis",
        )
    return {m.tobytes(): x for m, x in zip(masks, weights, strict=True)}


@contextmanager
def isolate(root):
    chem = root / "chemistry"
    chem.mkdir(parents=True)
    for source in [
        *(INDEX / f for f in (*TABLES, "index.json")),
        SITES,
        CHEM / "sites.json",
        GRAMMAR,
        RECEIPT,
    ]:
        clone(source, chem / source.name)
    batch = root / "batch"
    batch.mkdir()
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(root / "empty-cache")
    with subprocess.Popen(
        [sys.executable, "-I", str(ISSUER)],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        try:
            yield batch, p
        finally:
            p.stdin.close()
            require(p.wait() == 0, "projection failed")


def project(allowed, expected, models, table, signal, raw, workers, scratch):
    roster = raw["query"]["molecule_id"].unique(maintain_order=True)
    masks, ids = np.unique(allowed, axis=0, return_inverse=True)
    rows = {name: [] for name in ARMS}
    bindings = []
    for i, keep in enumerate(masks):
        visible = roster.filter(pl.Series(ids == i))
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            out = Path(tmp)
            parts = subset(*table, keep).drop("skeleton")
            parts.write_ipc(out / "parts.arrow")
            project_signal(*signal, keep, out / "measured.npz")
            np.save(out / "weights.npy", models[keep.tobytes()])
            prior = expected["views"][i]
            require(
                sha(out / "parts.arrow") == prior["dictionary"]
                and sha(out / "measured.npz") == prior["signal"]
                and len(visible) == prior["n"],
                "changed contributor projection",
            )
            bindings.append(sha(out / "weights.npy"))
            for name, (batch, proc) in workers.items():
                for f in out.iterdir():
                    clone(f, batch / f.name)
                raw[name].filter(pl.col("molecule_id").is_in(visible.implode())).write_ipc(
                    batch / "test.arrow"
                )
                proc.stdin.write("issue\n")
                proc.stdin.flush()
            for name, (batch, proc) in workers.items():
                require(proc.stdout.readline().strip() == "done", "no response")
                answers = pl.read_ipc(batch / "offers.arrow", memory_map=False)
                require(answers["molecule_id"].equals(visible), "incomplete response")
                rows[name].append(answers)
                for f in batch.iterdir():
                    f.unlink()
        if i % 8 == 7 or i == len(masks) - 1:
            print("roles", i + 1, len(masks), "queries", sum(map(len, rows["query"])), flush=True)
    return {key: pl.concat(data).sort("molecule_id") for key, data in rows.items()}, bindings


def confirm(name, arm, output, expected):
    prior = PRIOR / f"{name}-{arm}.parquet"
    require(sha(prior) == expected[arm], "unknown reference listing")
    previous = pl.read_parquet(prior)
    for a, b in (
        ("molecule_id", "molecule_id"),
        ("families", "families"),
        ("direct", "direct"),
        ("fixed", "extended"),
        ("fixed_scores", "extended_scores"),
        ("fixed_union", "smiles"),
    ):
        require(output[a].equals(previous[b]), "fixed replay drift " + a)


def run():
    scope = usage.Scope()
    require(not RESULT.exists() and sha(PRIOR / "issue.json") == FIXED, "frozen path required")
    reference = json.loads((PRIOR / "issue.json").read_bytes())
    lock()
    bound(RELEASE)
    scans = load("query/test.parquet")
    roles, _ = eligible(
        scans["molecule_id"].unique(maintain_order=True), load("fit/owners.parquet")["molecule_id"]
    )
    model = models(roles)
    raw = {name: physical(scans, name) for name in ARMS}
    table = expanded()
    with np.load(DEST / SIGNAL[0]) as a:
        owner = a["owner"]
        matrix = sparse.csr_matrix((a["data"], a["indices"], a["indptr"]), shape=(len(owner), 4 * N_BIN))
    proof = {"fit": FIT, "fixed": FIXED, "issuer": sha(ISSUER), "runner": sha(Path(__file__)), "outputs": {}}
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        root = Path(temp)
        out = root / "offers"
        out.mkdir()
        with ExitStack() as stack:
            workers = {arm: stack.enter_context(isolate(root / str(i))) for i, arm in enumerate(ARMS)}
            for name, allowed in roles.items():
                expected = reference["outputs"][name]
                results, bindings = project(
                    allowed, expected, model, table, (matrix, owner), raw, workers, root
                )
                doc = {"models": bindings}
                for arm, response in results.items():
                    confirm(name, arm, response, expected)
                    path = out / f"{name}-{arm}.parquet"
                    response.write_parquet(
                        path, metadata={"policy": name, "arm": arm, "issuer": proof["issuer"], "fit": FIT}
                    )
                    doc[arm] = sha(path)
                proof["outputs"][name] = doc
                print(name, doc["query"], flush=True)
        proof.update(usage=scope.report(), process=usage.process())
        receipt.write(out / "issue.json", proof)
        out.rename(RESULT)
    print(sha(RESULT / "issue.json"), proof["usage"], proof["process"])


if __name__ == "__main__":
    run()
