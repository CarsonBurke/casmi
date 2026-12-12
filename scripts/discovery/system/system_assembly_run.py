"""Project one compact mask at a time and sign the unkeyed ranking before any MetricKeys lookup."""

import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery import assembly_rank_run as original
from scripts.discovery import system_assembly as scorer
from scripts.discovery import system_assembly_graph as graph
from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, MIXTURES, ROLES, pad
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.parent_rank import joint
from scripts.discovery.system_pure import validate

GRAPH = "49fd2b7ca46a5c988cc072d5895007356bcd00bd87f75baa6e13c1e6ec5d3813"
WORKER = Path(scorer.__file__).resolve()
ROOT = graph.ROOT
SCORES = ROOT / "scores.json"
RANKED = ROOT / "ranked.parquet"
COMPONENTS = ("fit_bridge", "fit_ring", "site_bridge")
COLUMNS = {
    "molecule_id": pl.String,
    "rank": pl.Int32,
    "smiles": pl.String,
    "certificate_sha256": pl.String,
    "graph_vote": pl.Float64,
    "rank_prior": pl.Float64,
    "physical_score": pl.Float64,
    "joint": pl.Float64,
    "support_count": pl.UInt8,
    **scorer.EVIDENCE,
    **{k + "_rank": pl.UInt8 for k in (*ROLES, *COMPONENTS)},
    "pure_score": pl.Float64,
    "pure_route_id": pl.Int32,
    "pure_legal_count": pl.Int64,
}


@contextmanager
def worker(folder):
    folder.mkdir()
    env = dict(
        PATH=os.environ["PATH"],
        CASMI_CACHE_ROOT=str(folder.parent / "empty"),
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        POLARS_MAX_THREADS="1",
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
            require(child.wait() == 0, "issuer failed")


def project(child, folder, frame, raw, bank, beta):
    names = graph.list_names(frame)
    bank.filter(pl.col("smiles").is_in(names.implode())).write_ipc(folder / "graphs.arrow")
    frame.write_ipc(folder / "offers.arrow")
    raw.filter(pl.col("molecule_id").is_in(frame["molecule_id"].implode())).write_ipc(folder / "test.arrow")
    np.save(folder / "weights.npy", beta, allow_pickle=False)
    log = {name: sha(folder / name) for name in sorted(scorer.original.INPUTS)}
    child.stdin.write("next\n")
    child.stdin.flush()
    msg = child.stdout.readline().strip().split()
    require(len(msg) == 3 and msg[0] == "done", "missing response")
    answer = folder / "reply.arrow"
    output = pl.read_ipc(answer, memory_map=False)
    require(output.schema == {"molecule_id": pl.String, **scorer.SCHEMA}, "invalid response fields")
    original.verify_response(
        frame, output.select("molecule_id", *scorer.original.METHODS, *scorer.original.TERMS)
    )
    log.update(answer=sha(answer), owners=len(frame), cumulative_cpu=float(msg[1]), rss=float(msg[2]))
    for p in folder.iterdir():
        p.unlink()
    return output, log


def first_ranks(rows, codes):
    result = []
    for row in rows:
        first = {}
        for rank, name in enumerate(row, 1):
            if name:
                first.setdefault(codes[name] or name, rank)
        result.append(first)
    return result


def resolve(owner, rows, components, reply, codes, pure):
    """Preserve each graph's earliest source vote irrespective of its winning spelling."""
    require(
        joint(components[0], components[1]) == [s for s in rows[0] if s]
        and joint(components[2], components[1]) == [s for s in rows[1] if s],
        "measured routes",
    )
    names = reply["proposals"]
    require(all(len(reply[k]) == len(names) for k in scorer.EVIDENCE), "shifted evidence")
    ballots = first_ranks(rows, codes)
    # The joint policy funds only the first twenty bridge and five ring proposals.
    routes = first_ranks((components[0][:20], components[1][:5], components[2][:20]), codes)
    keys = [codes[s] or s for s in names]
    require(len(set(keys)) == len(names) and set(keys) == set().union(*ballots), "dropped or repeated graph")
    score = np.asarray(reply["physical_score"])
    prior = np.asarray(reply["rank_prior"])
    raw = np.asarray(reply["raw_logit"], dtype=np.float64)
    valid = np.asarray(reply["path_count"]) > 0
    median = np.median(raw[valid]) if valid.any() else 0.0
    require(
        np.array_equal(np.isfinite(raw), valid)
        and np.array_equal(score, np.where(valid, raw - median, 0.0))
        and np.array_equal(prior, np.log(np.asarray(reply["vote_numerator"]) / DENOMINATOR)),
        "changed terms",
    )
    combined = prior + 0.5 * score
    order = np.argsort(-combined, kind="stable").tolist()
    require(pad([names[i] for i in order[:LIMIT]]) == reply["joint"], "changed order")
    ids, values, count = pure
    for rank, i in enumerate(order, 1):
        key = keys[i]
        slots = [first.get(key) for first in ballots]
        mass = sum(w * (DENOMINATOR // r) for w, r in zip(MIXTURES["union"], slots, strict=True) if r)
        require(mass == reply["vote_numerator"][i] and mass > 0, "vote mismatch")
        pos = slots[2] - 1 if slots[2] else None
        certificate = codes[names[i]]
        yield (
            owner,
            rank,
            names[i],
            hashlib.sha256(certificate).hexdigest() if certificate else None,
            mass / DENOMINATOR,
            prior[i],
            score[i],
            combined[i],
            sum(bool(v) for v in slots),
            *(reply[k][i] for k in scorer.EVIDENCE),
            *slots,
            *(r.get(key) for r in routes),
            float(values[pos]) if pos is not None else None,
            int(ids[pos]) if pos is not None else None,
            int(count),
        )


def flatten(offers, replies, bank, paths):
    ids = offers["molecule_id"]
    measured = pl.read_parquet(paths["measured"])
    require(
        measured["molecule_id"].equals(ids) and replies["molecule_id"].equals(ids), "unbound route roster"
    )
    with np.load(paths["pure"], allow_pickle=False) as pure:
        validate(offers.select("molecule_id", pl.col("pure").alias("smiles")), pure, ids)
        routes = tuple(pure[k] for k in ("ids", "score", "count"))
    codes = dict(bank.select("smiles", "code").iter_rows())
    rows = []
    for offer, components, reply, pure in zip(
        offers.iter_rows(),
        measured.select(*COMPONENTS).iter_rows(),
        replies.iter_rows(named=True),
        zip(*routes, strict=True),
        strict=True,
    ):
        rows.extend(resolve(offer[0], offer[1:], components, reply, codes, pure))
    return pl.DataFrame(rows, schema=COLUMNS, orient="row")


def inventory(frame):
    from casmi.chem import MetricKeys

    all_names = frame["smiles"].unique()
    first = frame.filter(pl.col("rank") <= LIMIT)["smiles"].unique()
    held = MetricKeys().held(all_names)["smiles"]
    print(
        "spellings, missing",
        len(all_names),
        len(all_names) - len(held),
        "top25",
        len(first),
        len(first.filter(~first.is_in(held.implode()))),
    )


def main():
    require(not SCORES.exists() and not RANKED.exists(), "existing score release")
    with usage.Scope() as scope:
        raw, offers, routes, bank, groups, weights = graph.inputs(GRAPH)
        outputs, logs = [], []
        with tempfile.TemporaryDirectory(dir=ROOT.resolve()) as temp:
            folder = Path(temp) / "measurement"
            with worker(folder) as child:
                for i, beta in enumerate(weights):
                    response, log = project(
                        child, folder, offers.filter(pl.Series(groups == i)), raw, bank, beta
                    )
                    outputs.append(response)
                    logs.append(dict(group=i, **log))
        reply = pl.concat(outputs).sort("molecule_id")
        frame = flatten(offers, reply, bank, routes)
        frame.write_parquet(RANKED)
        require(pl.read_parquet(RANKED).equals(frame), "score serialization")
    doc = dict(
        query=graph.fit.QUERY,
        masks=graph.fit.MASKS,
        order_sha256=graph.ORDER,
        fit=graph.FIT,
        graph=GRAPH,
        worker=sha(WORKER),
        controller=sha(Path(__file__)),
        role_weights=MIXTURES["union"],
        denominator=DENOMINATOR,
        roles=ROLES,
        coefficient=0.5,
        logs=logs,
        owners=len(offers),
        offered=frame["molecule_id"].n_unique(),
        candidates=len(frame),
        prefix=int((frame["rank"] <= LIMIT).sum()),
        missing_paths=int((frame["path_count"] == 0).sum()),
        outputs={RANKED.name: receipt.file_digest(RANKED)},
        allow_promotion=False,
        process=usage.process(),
        usage=scope.report(),
    )
    receipt.write(SCORES, doc)
    print(
        sha(SCORES),
        doc["offered"],
        doc["candidates"],
        doc["prefix"],
        doc["missing_paths"],
        doc["usage"],
        flush=True,
    )
    inventory(frame)


if __name__ == "__main__":
    main()
