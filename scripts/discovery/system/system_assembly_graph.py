"""Authenticate four streams, reuse signed structure evidence and extend only the missing rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_deep as deep
from scripts.discovery import assembly_rank_graph as chemistry
from scripts.discovery import system_assembly_fit as fit
from scripts.discovery import system_queries as queries
from scripts.discovery.assembly_rank_cohort import list_names
from scripts.discovery.assembly_union import LIMIT, ROLES
from scripts.discovery.far_proposer_grammar import require, sha

FIT = "97abafa2c4f6d92555ffa37b9c3b5a9f33afe86d6178e7a1eebf2d08fdc51c6c"
PURE = "9d1230ee529c6b486378c8125619207e3f4869829004b9ea19fe9e7a7fd73856"
MIXED = "55b869fe421ab55d8a84b9e5960945a224fc4bc12ab32ff51ec48916cec77703"
GRAPH = "09f932abd9a46c455133f776c4297fa7dd7e63cd71abe8ee48012ce19bfce267"
ORDER = "a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051"
ROOT = fit.ROOT
BANK = ROOT / "increment.parquet"
PROOF = ROOT / "graph.json"


def data(root, file, digest):
    path = root / file
    require(receipt.file_digest(path) == digest, f"unbound {file}")
    return path


def roster():
    doc = json.loads(checked(queries.ROOT / "release.json", fit.QUERY).read_bytes())
    measurements = pl.read_parquet(data(queries.ROOT, queries.QUERY, doc["outputs"][queries.QUERY]))
    owners = measurements["molecule_id"].unique(maintain_order=True)
    require(
        len(measurements) == 2053
        and len(owners) == 845
        and owners.is_sorted()
        and not owners.null_count()
        and queries.order_digest(owners) == ORDER == doc["order_sha256"],
        "wrong measurement population",
    )
    return measurements, owners


def listing(frame, owners):
    require(
        frame.schema == {"molecule_id": pl.String, "smiles": pl.List(pl.String)}
        and frame["molecule_id"].equals(owners)
        and not frame["smiles"].null_count()
        and (frame["smiles"].list.len() == LIMIT).all()
        and not (frame["smiles"].explode(empty_as_null=False) == "").any(),
        "wrong listing axis, schema or slot count",
    )
    return frame["smiles"]


def ballots(measured, owners):
    result = owners.to_frame()
    routes = {}
    for label, release, roles in (
        ("measured", measured, ROLES[:2]),
        ("pure", PURE, ROLES[2:3]),
        ("mixed", MIXED, ROLES[3:]),
    ):
        root = ROOT.parent / f"discovery_system_{label}_20261211"
        doc = json.loads(checked(root / "release.json", release).read_bytes())
        q, mask = ("queries", "donors") if label == "mixed" else ("query", "masks")
        require(
            doc[q] == fit.QUERY
            and doc[mask] == fit.MASKS
            and doc["order_sha256"] == ORDER
            and doc["allow_promotion"] is False,
            "wrong listing provenance",
        )
        for role in roles:
            name = role + ".parquet"
            frame = pl.read_parquet(data(root, name, doc["outputs"][name]))
            result = result.with_columns(listing(frame, owners).alias(role))
        if label == "pure":
            routes[label] = data(root, "routes.npz", doc["outputs"]["routes.npz"])
        elif label == "measured":
            routes[label] = data(root, "routes.parquet", doc["routes"])
    require(tuple(result.columns) == ("molecule_id", *ROLES), "role order")
    return result, routes


def existing(names):
    require(deep.GRAPH == GRAPH, "wrong graph ancestry")
    rows = pl.concat(
        [
            pl.scan_parquet(path).filter(pl.col("smiles").is_in(names.implode())).collect()
            for path in deep.paths()
        ]
    )
    require(rows["smiles"].is_unique().all(), "ambiguous graph projections")
    return rows


def extend(measured):
    require(not BANK.exists() and not PROOF.exists(), "existing increment")
    with usage.Scope() as scope, threadpool_limits(1):
        checked(fit.PROOF, FIT)
        fit.contract.load()
        _, owners = roster()
        offers, _ = ballots(measured, owners)
        names = list_names(offers)
        prior = existing(names)
        missing = names.filter(~names.is_in(prior["smiles"].implode()))
        print("distinct, reused, missing", len(names), len(prior), len(missing), flush=True)
        extra, stored = chemistry.project(missing) if len(missing) else (prior.clear(), 0)
        require(extra["smiles"].equals(missing), "projection order")
        extra.write_parquet(BANK)
    doc = dict(
        query=fit.QUERY,
        masks=fit.MASKS,
        order_sha256=ORDER,
        fit=FIT,
        measured=measured,
        pure=PURE,
        mixed=MIXED,
        source=GRAPH,
        builder=sha(Path(__file__)),
        projection=sha(Path(chemistry.__file__)),
        increment=receipt.file_digest(BANK),
        stored=stored,
        requests=len(names),
        reused=len(prior),
        missing=len(missing),
        unresolved=sum(not c for c in extra["code"]),
        no_paths=sum(not c for c in extra["paths"]),
        usage=scope.report(),
        process=usage.process(),
        allow_promotion=False,
    )
    receipt.write(PROOF, doc)
    print(sha(PROOF), doc)


def inputs(digest):
    doc = json.loads(checked(PROOF, digest).read_bytes())
    checked(Path(__file__), doc["builder"])
    require(
        doc["source"] == GRAPH and doc["fit"] == FIT and doc["pure"] == PURE and doc["mixed"] == MIXED,
        "drift",
    )
    proof = json.loads(checked(fit.PROOF, FIT).read_bytes())
    checked(Path(fit.__file__), proof["builder"])
    frozen, masks = fit.frozen_inputs()
    with np.load(data(ROOT, fit.PARAMS.name, proof["parameters"]), allow_pickle=False) as f:
        novel = frozen.verify_projection(**f, matched=masks["matched"])
        require(novel.tolist() == sorted(map(int, proof["unseen"])), "unauthenticated weights")
        groups, weights = f["group"], f["weights"]
    scans, owners = roster()
    require(np.array_equal(masks["queries"], owners.to_numpy()), "wrong role assignment")
    offers, routes = ballots(doc["measured"], owners)
    names = list_names(offers)
    bank = pl.concat([existing(names), pl.read_parquet(data(ROOT, BANK.name, doc["increment"]))])
    require(bank["smiles"].sort().equals(names), "graph evidence inventory")
    return scans, offers, routes, bank, groups, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measured")
    extend(parser.parse_args().measured)
