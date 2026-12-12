"""Score the fifth, connector-only proposal source with the unchanged molecular calibration."""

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
from scripts.discovery import assembly_rank_extra as extra
from scripts.discovery import assembly_rank_graph as bank
from scripts.discovery import assembly_rank_judge as prior
from scripts.discovery import assembly_rank_reader as reader
from scripts.discovery import assembly_rank_run as run
from scripts.discovery.assembly_union import ROLES
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer_grammar import require, sha

EXTRA = "6fbc159469a323059f93d83266afc42a0ad5bc35a187ac5714f73617b386a9d7"
WORKER = Path(reader.__file__).resolve()
ROOT = extra.ROOT
DEST = ROOT / "issued"
STREAMS = (*ROLES, "extended")
WEIGHTS = {"replay": (1, 1, 2, 2), "plus": (1, 1, 2, 2, 2), "split": (1, 1, 2, 1, 1)}
OUTPUTS = tuple(policy + "_" + key for policy in WEIGHTS for key in run.issuer.METHODS)


def streams():
    _, _, original = prior.lock(run.DEST)
    arms, lists, release, groups, weights, _, existing = run.inputs()
    receipt = json.loads(checked(extra.PROOF, EXTRA).read_bytes())
    require(
        receipt["script"] == sha(Path(extra.__file__)) and receipt["worker"] == sha(extra.WORKER),
        "altered extension",
    )
    require(
        receipt["issuance"] == extra.connectors.PROOF
        and receipt["graph"] == run.upstream.ISSUED
        and receipt["domains"] == extra.DOMAINS
        and receipt["release"] == RELEASE
        and receipt["arm"] == release["outputs"]["placebo/test.parquet"]["sha256"],
        "incompatible extension",
    )
    direct = extra.connectors.verify()["matched"]["query_extended"].rename({"smiles": "extended"})
    placebo = pl.read_parquet(checked(extra.OUT, receipt["output"]))
    reference = json.loads((extra.RESULT / "issue.json").read_bytes())["outputs"]["matched"]["views"]
    for view, bound in zip(receipt["views"], reference, strict=True):
        require(all(view[k] == v for k, v in bound.items()), "donor eligibility")
    for name, extension in zip(run.ARMS, (direct, placebo), strict=True):
        require(
            extension["molecule_id"].equals(arms[name]["molecule_id"])
            and extension["extended"].list.len().max() <= 25,
            "different query inventory",
        )
        arms[name] = arms[name].with_columns(extension["extended"])
    return arms, lists, release, groups, weights, existing, original


def requests(offers):
    names = [sorted({v for row in rows for v in row if v}) for rows in offers.drop("molecule_id").iter_rows()]
    return offers.select("molecule_id").with_columns(pl.Series("names", names, dtype=pl.List(pl.String)))


def project(queries, existing, path):
    graphs = pl.read_parquet(existing)
    names = (
        pl.concat([f["names"].explode(empty_as_null=True) for f in queries.values()])
        .drop_nulls()
        .unique()
        .sort()
    )
    missing = names.filter(~names.is_in(graphs["smiles"].implode())).alias("smiles")
    if len(missing):
        projected, _ = bank.project(missing)
        projected.write_parquet(path)
        graphs = pl.concat([graphs, projected])
    else:
        graphs.head(0).write_parquet(path)
    return graphs, len(missing)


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
        [sys.executable, "-I", str(WORKER)],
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
            require(child.wait() == 0, "scoring failed")


def score(tmp, queries, groups, weights, graphs):
    original = json.loads(checked(run.DEST / "issue.json", prior.ISSUED).read_bytes())
    outputs = {k: [] for k in run.ARMS}
    directories = {k: tmp / str(i) for i, k in enumerate(run.ARMS)}
    raw = {k: load(k + "/test.parquet") for k in run.ARMS}
    logs = []
    with ExitStack() as stack:
        children = {k: stack.enter_context(worker(folder)) for k, folder in directories.items()}
        for i, (beta, old) in enumerate(zip(weights, original["logs"], strict=True)):
            log = {"index": i}
            for k, child in children.items():
                out = directories[k]
                send = queries[k].filter(pl.Series(groups == i))
                names = send["names"].explode(empty_as_null=True).drop_nulls().unique()
                send.write_ipc(out / "offers.arrow")
                graphs.filter(pl.col("smiles").is_in(names.implode())).write_ipc(out / "graphs.arrow")
                raw[k].filter(pl.col("molecule_id").is_in(send["molecule_id"].implode())).write_ipc(
                    out / "test.arrow"
                )
                np.save(out / "weights.npy", beta)
                log[k] = {p: sha(out / p) for p in reader.INPUTS}
                require(
                    all(old[k][p] == log[k][p] for p in ("test.arrow", "weights.npy")),
                    "different model or spectrum",
                )
                child.stdin.write("next\n")
                child.stdin.flush()
            for k, child in children.items():
                reply = child.stdout.readline().strip().split()
                require(len(reply) == 3 and reply[0] == "done", "missing scores")
                out = directories[k]
                frame = pl.read_ipc(out / "reply.arrow", memory_map=False)
                require(
                    frame.drop("raw").equals(queries[k].filter(pl.Series(groups == i))),
                    "changed candidate set",
                )
                outputs[k].append(frame)
                log[k].update(response=sha(out / "reply.arrow"), cpu=float(reply[1]), rss=float(reply[2]))
                for item in out.iterdir():
                    item.unlink()
            logs.append(log)
    return {k: pl.concat(rows).sort("molecule_id") for k, rows in outputs.items()}, logs


def choose(offers, scored, graphs, original):
    require(scored.drop("raw").equals(requests(offers)), "changed offers")
    result = []
    for streams, (names, raw), old in zip(
        offers.select(*STREAMS).iter_rows(),
        scored.select("names", "raw").iter_rows(),
        original.iter_rows(named=True),
        strict=True,
    ):
        logits = dict(zip(names, raw, strict=True))
        item = {}
        for policy, weights in WEIGHTS.items():
            rank, terms = reader.weighted(streams[: len(weights)], weights, graphs, logits)
            if policy == "replay":
                require(all(rank[k] == old[k] for k in rank), "primary list drift")
                require(
                    all(np.array_equal(v, old[k]) for k, v in zip(run.issuer.TERMS, terms, strict=True)),
                    "primary evidence drift",
                )
            item.update({policy + "_" + k: v for k, v in rank.items()})
        result.append(item)
    return scored.hstack(pl.DataFrame(result, schema={k: pl.List(pl.String) for k in OUTPUTS}))


def main():
    scope = usage.Scope()
    require(not DEST.exists(), "existing issuance")
    arms, _, release, groups, weights, existing, original = streams()
    queries = {k: requests(f) for k, f in arms.items()}
    with tempfile.TemporaryDirectory(dir=ROOT.resolve()) as scratch:
        temp = Path(scratch)
        out = temp / "stage"
        out.mkdir()
        increment = out / "extra.parquet"
        graphs, n = project(queries, existing, increment)
        scores, logs = score(temp, queries, groups, weights, graphs)
        cache = {s: (c, None) for s, c in graphs.select("smiles", "code").iter_rows()}
        proofs = {}
        for arm, scored in scores.items():
            results = choose(arms[arm], scored, cache, original[arm])
            path = out / (arm + ".parquet")
            results.write_parquet(
                path,
                metadata={
                    "input": release["outputs"][arm + "/test.parquet"]["sha256"],
                    "extension": EXTRA,
                    "prior": prior.ISSUED,
                    "arm": arm,
                },
            )
            proofs[arm] = sha(path)
        doc = {
            "prior": prior.ISSUED,
            "worker": sha(WORKER),
            "script": sha(Path(__file__)),
            "extension": EXTRA,
            "increment": sha(increment),
            "novel": n,
            "logs": logs,
            "results": proofs,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(out / "issue.json", doc)
        out.rename(DEST)
    print(sha(DEST / "issue.json"), n, proofs, doc["process"], doc["usage"])


if __name__ == "__main__":
    main()
