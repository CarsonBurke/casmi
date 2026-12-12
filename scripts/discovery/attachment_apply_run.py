"""Reconstruct the same matched-source inputs and isolate the two measured streams."""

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
from casmi.eval.transfer import checked
from scripts.discovery import attachment_apply_fit as trained
from scripts.discovery import attachment_apply_issue as issuer
from scripts.discovery import attachment_rank_score as reader
from scripts.discovery import parent_rank_run as parent
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer_grammar import BASE, OWNER_SHA, SCAN_SHA, load_index, require, sha
from scripts.discovery.parent_rank_judge import ISSUED, lock

FIT_SHA = "76877396f9154d7bc921bc225f80d859cdd78faae97c52b0721df016aa007715"
DEST = trained.ROOT / "issued"
WORKER = Path(issuer.__file__).resolve()


def coefficients():
    fit = json.loads(checked(trained.FIT, FIT_SHA).read_bytes())
    checked(Path(trained.__file__), fit["trainer"])
    require(fit["recipe"] == trained.verify.FIT and fit["parent"] == parent.FITTED, "training drift")
    require(
        sha(Path(reader.graph.__file__)) == reader.GRAPH and sha(Path(reader.ions.__file__)) == reader.ION,
        "attachment features drift",
    )
    base, masks = parent.models()
    with np.load(checked(trained.PARAMETERS, fit["parameters"])) as f:
        require(np.array_equal(f["projection"], masks[:-1]), "different masks")
        _, _, _, _, train, deploy = trained.cohorts()
        tape = json.loads(checked(trained.learned.build.REPORT, fit["features"]).read_bytes())
        with np.load(checked(trained.learned.build.OUT, tape["tape"])) as data:
            exact = trained.roles(data["fold"], train, deploy)
        require(np.array_equal(exact, f["eligible"]), "wrong supervised exposure")
        return masks, base, f["prior"], f["full"]


@contextmanager
def worker(folder):
    folder.mkdir()
    env = {
        k: os.environ[k]
        for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
        if k in os.environ
    }
    env["CASMI_CACHE_ROOT"] = str(folder.parent / ("empty-" + folder.name))
    env["CUDA_VISIBLE_DEVICES"] = ""
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER)],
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
            require(proc.wait() == 0, "worker failed")


def stream(tmp, roster, raw, roles):
    masks, base, prior, full = coefficients()
    table = load_index(BASE, parent.INDEX_SHA)
    contacts = parent.partner()
    matrix, owners = parent.signal()
    distinct, assignment = np.unique(roles, axis=0, return_inverse=True)
    control = json.loads(checked(parent.DEST / "issue.json", ISSUED).read_bytes())
    output = {arm: [] for arm in parent.ARMS}
    logs = []
    with ExitStack() as stack:
        folders = {arm: tmp / str(i) for i, arm in enumerate(parent.ARMS)}
        workers = {arm: stack.enter_context(worker(folder)) for arm, folder in folders.items()}
        for g, (keep, old) in enumerate(zip(distinct, control["groups"], strict=True)):
            ix = parent.model_index(masks, keep)
            ids = roster.filter(pl.Series(assignment == g))
            table_g = parent.subset(table, contacts, keep).drop("skeleton")
            require(
                old["index"] == ix and old["queries"] == len(ids) and old["parts"] == len(table_g),
                "changed donor cell",
            )
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                src = Path(folder)
                table_g.write_ipc(src / "parts.arrow")
                parent.project_signal(matrix, owners, keep, src / "measured.npz")
                np.save(src / "weights.npy", base[ix])
                np.savez(src / "site.npz", prior=prior[ix], full=full[ix])
                for name, expected in old["fit"].items():
                    checked(src / name, expected)
                log = {"index": ix, "site": sha(src / "site.npz"), "fit": old["fit"]}
                for arm, proc in workers.items():
                    dest = folders[arm]
                    for item in src.iterdir():
                        clone(item, dest / item.name)
                    path = dest / "test.arrow"
                    raw[arm].filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(path)
                    checked(path, old[arm]["input"])
                    proc.stdin.write("issue\n")
                    proc.stdin.flush()
                for arm, proc in workers.items():
                    dest = folders[arm]
                    reply = proc.stdout.readline().strip().split()
                    require(len(reply) == 3 and reply[0] == "done", "no worker receipt")
                    path = dest / "response.arrow"
                    log[arm] = {
                        "input": old[arm]["input"],
                        "response": sha(path),
                        "cpu": float(reply[1]),
                        "rss": float(reply[2]),
                    }
                    frame = pl.read_ipc(path, memory_map=False)
                    require(frame["molecule_id"].equals(ids), "wrong query set")
                    output[arm].append(frame)
                    for item in dest.iterdir():
                        item.unlink()
                logs.append(log)
                if g % 8 == 0:
                    print("issued", g, log["query"], usage.process(), flush=True)
    return {arm: pl.concat(entries).sort("molecule_id") for arm, entries in output.items()}, logs


def run():
    scope = usage.Scope()
    require(not DEST.exists(), "already frozen")
    paths, release, query, roles = lock(parent.DEST)
    raw = {"query": query, "placebo": load("placebo/test.parquet")}
    roster = query["molecule_id"].unique(maintain_order=True)
    with tempfile.TemporaryDirectory(dir=trained.ROOT) as scratch:
        folder = Path(scratch).resolve()
        outputs, logs = stream(folder, roster, raw, roles["matched"])
        stage = folder / "stage"
        stage.mkdir()
        proofs, totals = {}, {}
        for arm, frame in outputs.items():
            require(frame["molecule_id"].equals(roster) and len(frame) == 739, "changed axis")
            for key in issuer.LISTS:
                slot = arm + "-" + key
                rows = frame.select("molecule_id", pl.col(key).alias("smiles"))
                require(rows["smiles"].list.len().max() <= 25, "budget")
                if key.startswith("fit_"):
                    require(rows.equals(pl.read_parquet(paths[slot])), "old lists changed")
                    continue
                path = stage / (slot + ".parquet")
                rows.write_parquet(
                    path,
                    metadata={
                        "casmi.raw": release["outputs"][arm + "/test.parquet"]["sha256"],
                        "casmi.fit_owners": OWNER_SHA,
                        "casmi.fit_scans": SCAN_SHA,
                        "slot": slot,
                        "site": FIT_SHA,
                        "parent": ISSUED,
                        "issuer": sha(WORKER),
                    },
                )
                proofs[slot] = sha(path)
            data = frame.select(issuer.COUNTS)
            totals[arm] = {
                "totals": data.sum().row(0, named=True),
                "owners": {k: int((data[k] > 0).sum()) for k in issuer.COUNTS},
            }
        info = {
            "parent": ISSUED,
            "release": RELEASE,
            "site": FIT_SHA,
            "controller": sha(Path(__file__)),
            "worker": sha(WORKER),
            "reader": sha(Path(reader.__file__)),
            "groups": logs,
            "proofs": proofs,
            "summary": totals,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(stage / "issue.json", info)
        stage.rename(DEST)
    print(sha(DEST / "issue.json"), totals, logs[-1], info["usage"])


if __name__ == "__main__":
    run()
