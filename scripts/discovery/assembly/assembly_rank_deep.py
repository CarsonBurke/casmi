"""One frozen expansion. Old molecules keep their exact scores. Distal ballots start at rank 26."""

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_deep_graph as source
from scripts.discovery import assembly_rank_expand as expansion
from scripts.discovery import assembly_rank_judge as prior
from scripts.discovery import assembly_rank_run as run
from scripts.discovery.assembly_union import LIMIT, ROLES, pad
from scripts.discovery.far_proposer_grammar import require, sha

GRAPH = "09f932abd9a46c455133f776c4297fa7dd7e63cd71abe8ee48012ce19bfce267"
DEPTH = 128
DENOMINATOR = math.lcm(*range(1, DEPTH + 1))  # arbitrary precision Python integer
DEST = source.ROOT / "issued"


def paths():
    manifest = json.loads(checked(source.BANK / "graph.json", GRAPH).read_bytes())
    require(
        manifest["list"] == source.ORIGIN and manifest["builder"] == sha(Path(source.__file__)),
        "graph source drift",
    )
    require(
        manifest["original"] == run.GRAPH and manifest["existing"] == source.control.ISSUED, "inventory drift"
    )
    blocks = [checked(source.BANK / f, v["sha"]) for f, v in manifest["parts"].items()]
    return [*source.sources(), *blocks]


def sources():
    deep = source.upstream.lock()
    release, _, controls = prior.lock(run.DEST)
    arms, _, _, groups, weights, _, _ = run.inputs()
    for k in run.ARMS:
        require(deep[k]["molecule_id"].equals(arms[k]["molecule_id"]), "changed roster")
    previous = json.loads(checked(expansion.DEST / "issue.json", source.control.ISSUED).read_bytes())
    require(
        previous["script"] == sha(Path(expansion.__file__)) and previous["worker"] == sha(expansion.WORKER),
        "changed reader",
    )
    return deep, arms, controls, release, groups, weights


def codebook(table):
    codes = dict(table.select("smiles", "code").iter_rows())
    require(len(codes) == len(table), "duplicate graphs")
    largest = max(int.from_bytes(code[:4], "little") for code in codes.values())
    require(largest <= 128 and all(codes.values()), "unsupported atom count")
    return codes, largest


def tiebreak(name):
    return hashlib.blake2b(name.encode(), digest_size=8).digest(), name


def suffix(existing, streams, codes):
    """Reserve all prior positions even when empty. Coalesce after per-family rank assignment."""
    require(len(streams) == 3, "incorrect family axis")
    blocked = {codes[name] for name in existing}
    by_code, by_name = {}, {}
    for row in streams:
        require(len(row) == DEPTH, "changed proposal depth")
        seen = set()
        for name in row:
            if not name:
                continue
            code = codes[name]
            if code in blocked or code in seen:
                continue
            seen.add(code)
            rank = LIMIT + len(seen)
            vote = 2 * (DENOMINATOR // rank)
            by_name[name] = by_name.get(name, 0) + vote
            by_code[code] = by_code.get(code, 0) + vote
            if rank == DEPTH:
                break
    representative = {}
    for name in sorted(by_name, key=lambda n: (-by_name[n], tiebreak(n))):
        representative.setdefault(codes[name], name)
    return {s: by_code[c] / DENOMINATOR for c, s in representative.items()}


def allocate(old, added, logits):
    """Assert exact old physical calibration and the complete incumbent ordering."""
    head = old["proposals"]
    require(not set(head).intersection(added), "double counted proposal")
    if head:
        values = np.array([logits[s] for s in head])
        centre = np.median(values)
        require(np.array_equal(values - centre, old["physical_score"]), "different head evidence")
    else:
        centre = 0.0
    base = np.array(old["rank_prior"]) + 0.5 * np.array(old["physical_score"])
    previous = [head[j] for j in np.argsort(-base, kind="stable")]
    require(pad(previous[:LIMIT]) == old["joint"], "incorrect incumbent")
    score = dict(zip(head, base, strict=True))
    for name, weight in added.items():
        score[name] = math.log(weight) + 0.5 * (logits[name] - centre)
    require(all(map(math.isfinite, score.values())), "invalid molecular score")
    ordered = sorted(score, key=lambda name: (-score[name], tiebreak(name)))
    require([v for v in ordered if v not in added] == previous, "reordered incumbents")
    return pad(ordered[:LIMIT])


def treatment(frame, control, deep, codes):
    require(
        frame["molecule_id"].equals(control["molecule_id"])
        and frame["molecule_id"].equals(deep["molecule_id"]),
        "changed placement",
    )
    result = []
    for (names, raw), old, streams in zip(
        frame.select("names", "raw").iter_rows(),
        control.iter_rows(named=True),
        deep.select(*source.STREAMS).iter_rows(),
        strict=True,
    ):
        added = suffix(old["proposals"], streams, codes)
        offers = allocate(old, added, dict(zip(names, raw, strict=True)))
        result.append({"added": sorted(added), "joint": offers})
    return frame.select("molecule_id").hstack(
        pl.DataFrame(result, schema={"added": pl.List(pl.String), "joint": pl.List(pl.String)})
    )


def queries(arms, deep):
    return {
        k: expansion.requests(
            arms[k]
            .select("molecule_id", *ROLES)
            .hstack(deep[k].select([pl.col(key).alias("suffix_" + key) for key in source.STREAMS]))
        )
        for k in run.ARMS
    }


def issue():
    scope = usage.Scope()
    require(not DEST.exists(), "existing issuance")
    deep, arms, models, release, groups, weights = sources()
    jobs = queries(arms, deep)
    needed = pl.concat([f["names"].explode(empty_as_null=True) for f in jobs.values()]).drop_nulls().unique()
    bank = pl.concat([pl.read_parquet(p) for p in paths()])
    bank = bank.filter(pl.col("smiles").is_in(needed.implode()))
    require(len(bank) == len(needed), "incomplete bank")
    codes, largest = codebook(bank)
    print("projection", len(codes), largest, usage.process(), flush=True)
    with tempfile.TemporaryDirectory(dir=source.ROOT.resolve()) as work:
        tmp = Path(work)
        stage = tmp / "outputs"
        stage.mkdir()
        results, logs = expansion.score(tmp, jobs, groups, weights, bank)
        del bank
        proof = {}
        for arm, frame in results.items():
            output = treatment(frame, models[arm], deep[arm], codes)
            path = stage / (arm + ".parquet")
            output.write_parquet(
                path,
                metadata={
                    "baseline": prior.ISSUED,
                    "deep": source.ORIGIN,
                    "raw": release["outputs"][arm + "/test.parquet"]["sha256"],
                    "arm": arm,
                },
            )
            proof[arm] = {
                "file": sha(path),
                "scores": int(frame["names"].list.len().sum()),
                "additional": int(output["added"].list.len().sum()),
            }
        doc = {
            "code": sha(Path(__file__)),
            "baseline": prior.ISSUED,
            "reader": sha(expansion.WORKER),
            "source": source.ORIGIN,
            "graphs": GRAPH,
            "logs": logs,
            "max_atoms": largest,
            "proof": proof,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(stage / "issue.json", doc)
        stage.rename(DEST)
    print(sha(DEST / "issue.json"), proof, doc["process"], doc["usage"])


if __name__ == "__main__":
    issue()
