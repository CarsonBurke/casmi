"""Bind source-projected arrays to historical signatures and freeze the two search arms."""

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

from casmi import receipt, usage
from casmi.disk import clone
from scripts.discovery.assembly_search import COUNTS, DEPTH, TEXT
from scripts.discovery.assembly_search_index import POSTINGS, ROOT, restrict
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.assembly_union_run import ARMS, LOCKS, PURE, signed_inputs
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as PRIMITIVES
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_mixed_run import RESULT, expanded
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_contacts import incidences, subset
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_stress import eligible, partner, project_signal
from scripts.discovery.parent_rank_run import DEST as MODELS
from scripts.discovery.parent_rank_run import model_index, models, signal

PROFILE = "bfe889e41af84a99ea41fec304c3b1d4fd560822b02d331970ff77d3275d9065"
ISSUER = Path(__file__).with_name("assembly_search_issue.py").resolve()
DEST = ROOT / "issued"


def source_hashes():
    return {
        name: sha(Path(__file__).with_name(name + ".py"))
        for name in (
            "assembly_search",
            "assembly_search_index",
            "assembly_search_issue",
            "assembly_search_run",
        )
    }


def postings():
    proof = POSTINGS.with_suffix(".json")
    require(sha(proof) == PROFILE, "unbound fragment profile")
    doc = json.loads(proof.read_bytes())
    require(
        doc["builder"] == source_hashes()["assembly_search_index"] and doc["postings"] == sha(POSTINGS),
        "fragment drift",
    )
    with np.load(POSTINGS) as z:
        return tuple(z[name] for name in ("grid", "off", "rows", "polar"))


@contextmanager
def worker(root):
    chemistry = root / "chemistry"
    chemistry.mkdir(parents=True)
    (root / "batch").mkdir()
    for path in [*(INDEX / k for k in (*TABLES, "index.json")), SITES, PRIMITIVES / "sites.json"]:
        clone(path, chemistry / path.name)
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(root / "empty")
    with subprocess.Popen(
        [sys.executable, "-I", str(ISSUER)],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            require(proc.wait() == 0, "worker failed")


def prepare(path, idx, keep, sources):
    table, contacts, extra, observed, bank, owner, offsets, weights, masks, transform, measured, mixed = (
        sources
    )
    number = model_index(masks, keep)
    reference = measured[idx]["fit"]
    require(measured[idx]["index"] == number, "model drift")
    current = subset(table, contacts, keep).drop("skeleton")
    extended = subset(extra, observed, keep).drop("skeleton")
    current.write_ipc(path / "base.arrow")
    extended.write_ipc(path / "mixed.arrow")
    project_signal(*transform, keep, path / "signal.npz")
    np.save(path / "weights.npy", weights[number])
    require(sha(path / "base.arrow") == reference["parts.arrow"], "part projection changed")
    require(sha(path / "weights.npy") == reference["weights.npy"], "weights changed")
    require(sha(path / "mixed.arrow") == mixed[idx]["dictionary"], "expanded dictionary drift")
    require(
        sha(path / "signal.npz") == reference["measured.npz"] == mixed[idx]["signal"], "spectral source drift"
    )
    selected = np.logical_or.reduceat(keep[owner], offsets)
    require(extra["drawing"].filter(pl.Series(selected)).equals(extended["drawing"]), "projection order")
    grid, off, rows, polar = restrict(bank, selected)
    np.savez(path / "distal.npz", grid=grid, off=off, rows=rows, polar=polar)
    return {f.name: sha(f) for f in path.iterdir()}


def stream(root, roster, raw, roles):
    extra, observed = expanded()
    owner, _ = incidences(extra)
    sizes = extra["owners"].list.len().to_numpy().astype(np.int64)
    measured = json.loads((MODELS / "issue.json").read_bytes())["groups"]
    mixed = json.loads((RESULT / "issue.json").read_bytes())["outputs"]["matched"]["views"]
    sources = (
        load_index(BASE, INDEX_SHA),
        partner(),
        extra,
        observed,
        postings(),
        owner,
        np.cumsum(sizes) - sizes,
        *models(),
        signal(),
        measured,
        mixed,
    )
    actions = {}
    for arm in ARMS:
        with np.load(PURE / f"{arm}.npz") as z:
            actions[arm] = z["ids"][:, :DEPTH]
    distinct, group = np.unique(roles, axis=0, return_inverse=True)
    require(len(distinct) == len(measured) == len(mixed) == 32, "veto drift")
    results, logs = {arm: [] for arm in ARMS}, []
    with ExitStack() as stack:
        work = {arm: root / str(i) for i, arm in enumerate(ARMS)}
        children = {arm: stack.enter_context(worker(folder)) for arm, folder in work.items()}
        for idx, keep in enumerate(distinct):
            selected = group == idx
            ids = roster.filter(pl.Series(selected))
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                path = Path(scratch)
                info = {"fit": prepare(path, idx, keep, sources)}
                for arm, proc in children.items():
                    folder = work[arm] / "batch"
                    for src in path.iterdir():
                        clone(src, folder / src.name)
                    np.save(folder / "actions.npy", actions[arm][selected])
                    raw[arm].filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(
                        folder / "test.arrow"
                    )
                    info[arm] = {"actions": sha(folder / "actions.npy"), "input": sha(folder / "test.arrow")}
                    proc.stdin.write("issue\n")
                    proc.stdin.flush()
                for arm, proc in children.items():
                    reply = proc.stdout.readline().split()
                    require(len(reply) == 3 and reply[0] == "done", "missing response")
                    folder = work[arm] / "batch"
                    output = folder / "output.arrow"
                    rows = pl.read_ipc(output, memory_map=False)
                    require(rows["molecule_id"].equals(ids), "partial response")
                    info[arm].update(cpu=float(reply[1]), rss=float(reply[2]), output=sha(output))
                    results[arm].append(rows)
                    for item in folder.iterdir():
                        item.unlink()
            logs.append(info)
            if idx % 8 == 0:
                print("completed source group", idx, info["query"]["cpu"], usage.process(), flush=True)
    return {arm: pl.concat(values).sort("molecule_id") for arm, values in results.items()}, logs


def main():
    scope = usage.Scope()
    require(not DEST.exists(), "new search release required")
    prior, _ = signed_inputs()
    roster = prior["query"]["molecule_id"]
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    raw = {arm: load(arm + "/test.parquet") for arm in ARMS}
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        root = Path(scratch).resolve()
        results, logs = stream(root, roster, raw, roles["matched"])
        stage = root / "sealed"
        stage.mkdir()
        proofs = {}
        for arm, rows in results.items():
            require(roster.equals(rows["molecule_id"]), "changed order")
            for name in TEXT:
                require(
                    (rows[name].list.len() == LIMIT).all() and not rows[name].null_count(), "incorrect slots"
                )
            for name in ("parent", "mixed", "pure"):
                require(
                    rows[name].to_list() == [pad(v) for v in prior[arm][name].to_list()],
                    f"{name} replay drift",
                )
            output = stage / f"{arm}.parquet"
            rows.write_parquet(output, metadata={"arm": arm, "issuer": sha(ISSUER), "profile": PROFILE})
            proofs[arm] = {"file": sha(output), "totals": rows.select(COUNTS).sum().row(0, named=True)}
        for key in ("n_bridge", "n_ring", "n_mixed", "n_pure"):
            require(results["query"][key].equals(results["placebo"][key]), "changed legal support")
        doc = {
            "components": LOCKS,
            "code": source_hashes(),
            "release": RELEASE,
            "arms": proofs,
            "profile": PROFILE,
            "groups": logs,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(stage / "issue.json", doc)
        stage.rename(DEST)
    print(sha(DEST / "issue.json"), proofs, logs[-1], doc["process"], doc["usage"])


if __name__ == "__main__":
    main()
