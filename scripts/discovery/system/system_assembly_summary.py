"""Authenticate charged slots and quantify agreement and proposer support without outcome data."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import system_assembly_keys as post


def verify(digest):
    doc = json.loads(checked(post.ROOT / "release.json", digest).read_bytes())
    checked(Path(post.__file__), doc["builder"]["sha256"])
    proof, owners, ranked = post.scores()
    post.require(
        doc["scores"] == post.SCORES
        and not doc["allow_promotion"]
        and all(
            doc[key] == proof[key] for key in ("query", "masks", "order_sha256", "owners", "fit", "graph")
        ),
        "unbound axis",
    )
    path = post.ROOT / "top25.parquet"
    post.require(doc["outputs"][path.name] == receipt.file_digest(path), "changed output")
    top = pl.read_parquet(path)
    post.require(
        top.drop("mk").equals(post.pad_prefix(owners, ranked.filter(pl.col("rank") <= post.LIMIT)))
        and len(top) == doc["rows"] == doc["owners"] * post.LIMIT
        and not top.filter(pl.col("smiles").is_null())["mk"].count()
        and top["mk"].drop_nulls().str.contains("^[A-Z]{14}$").all(),
        "prefix changed",
    )
    names = top["smiles"].drop_nulls().unique()
    stored = dict(post.MetricKeys().held(names).iter_rows())
    post.require(len(stored) == len(names), "missing signed spelling in key inventory")
    expected = [stored[s].decode("ascii") if s and stored[s] else None for s in top["smiles"]]
    post.require(top["mk"].to_list() == expected, "wrong metric key at charged position")
    return ranked, top


def aggregate(ranked, top):
    prior = ranked["vote_numerator"].to_numpy()
    physical = ranked["physical_score"].to_numpy()
    joint = ranked["joint"].to_numpy()
    post.require(np.array_equal(joint, ranked["rank_prior"].to_numpy() + 0.5 * physical), "wrong joint")
    first = np.flatnonzero(ranked["rank"].to_numpy() == 1)
    post.require(np.array_equal(np.maximum.reduceat(joint, first), joint[first]), "not joint winners")
    is_vote = np.maximum.reduceat(prior, first) == prior[first]
    is_phys = np.maximum.reduceat(physical, first) == physical[first]
    parent, site, pure, mixed = (
        ranked[k + "_rank"].is_not_null().to_numpy() for k in ("parent", "site", "pure", "mixed")
    )
    post.require(
        np.array_equal(sum(map(np.int64, (parent, site, pure, mixed))), ranked["support_count"].to_numpy()),
        "invalid first-vote count",
    )
    both = parent & site
    doubled = both & ~pure & ~mixed
    cross = ((parent | site) & (pure | mixed)) | (pure & mixed)
    multi = ranked["support_count"].to_numpy() > 1
    valid = top.drop_nulls("mk")
    return {
        "owners_winners": int(len(first)),
        "vote_best": int(is_vote.sum()),
        "physical_best": int(is_phys.sum()),
        "vote_and_physical": int((is_phys & is_vote).sum()),
        "neither": int((~is_phys & ~is_vote).sum()),
        "all_graphs": len(ranked),
        "multi_role": int(multi.sum()),
        "same_measured_pair_only": int(doubled.sum()),
        "cross_proposer": int(cross.sum()),
        "top_multi_role": int(multi[first].sum()),
        "top_same_measured_pair_only": int(doubled[first].sum()),
        "top_cross_proposer": int(cross[first].sum()),
        "charged": len(top),
        "unfilled": top["smiles"].null_count(),
        "unkeyed": top["smiles"].count() - len(valid),
        "alias_slots": len(valid) - valid.select("molecule_id", "mk").n_unique(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    with usage.Scope() as scope:
        result = aggregate(*verify(parser.parse_args().digest))
    print(result, usage.process(), scope.report())
