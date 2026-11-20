"""Freeze action-pair support on the prepared native training drawings."""

import argparse
import json
from itertools import takewhile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest


def first_branch(truth, rival):
    shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(truth, rival, strict=False)))
    if shared == min(len(truth), len(rival)):
        return None
    return shared, int(truth[shared]), int(rival[shared])


def build(bags, other, path_of):
    archive = (
        other.filter((pl.col("source") == "own_write") & pl.col("producer").str.starts_with("c2:"))
        .join(bags.select("bag_id", "truth_key", "truth_smiles", "formula", "fold"), on="bag_id", validate="m:1")
        .filter((pl.col("candidate_formula") == pl.col("formula"))
                & (pl.col("native_hypothesis_formula") == pl.col("formula"))
                & (pl.col("metric_key") != pl.col("truth_key")))
        .sort("bag_id", "rank", "metric_key", "smiles")
        .unique(["bag_id", "metric_key"], keep="first", maintain_order=True)
    )
    records = []
    for (bag,), rows in archive.group_by("bag_id", maintain_order=True):
        ref = path_of(rows["truth_smiles"][0])
        if ref is None or len(ref) > 162:
            continue
        added = 0
        for row in rows.iter_rows(named=True):
            rival = path_of(row["smiles"])
            if rival is None or len(rival) > 162:
                continue
            branch = first_branch(ref, rival)
            if branch is None:
                continue
            depth, truth_action, rival_action = branch
            records.append((bag, row["fold"], row["truth_key"], row["metric_key"], row["producer"], row["rank"],
                            depth, truth_action, rival_action, ref[:depth].astype(np.uint8).tobytes(),
                            len(ref) - 1, len(rival) - 1))
            added += 1
            if added == 4:
                break
    schema = {"bag_id": pl.String, "fold": pl.Int64, "truth_key": pl.String, "rival_key": pl.String,
              "producer": pl.String, "rank": pl.UInt32, "prefix_length": pl.UInt16,
              "truth_action": pl.UInt8, "rival_action": pl.UInt8, "prefix": pl.Binary,
              "truth_positions": pl.UInt16, "rival_positions": pl.UInt16}
    return pl.DataFrame(records, schema=schema, orient="row")


def signed_side(side, bags, vocabulary, producer):
    if (side / "RETIRED.json").exists():
        raise ValueError("Use the guarded, current signed training side")
    manifest = json.loads((side / "side.json").read_text())
    needed = ("bags.parquet", "pairs.parquet",
              *(f"cands/{name}" for name in ("vocab.json", "cands.parquet", "sp_off.npy", "sp_tok.npy")))
    for name in needed:
        if file_digest(side / name) != manifest["files"][name]:
            raise ValueError(f"The sealed training side changed at {name}")
    cands = side / "cands"
    if tuple(json.loads((cands / "vocab.json").read_text())["tokens"]) != vocabulary.tokens:
        raise ValueError("The signed spellings use a different writer alphabet")
    signed = pl.read_parquet(side / "bags.parquet").filter(
        (pl.col("external_split") == "TRAIN") & (pl.col("role") == "fit")
    )
    same = signed.join(bags, on="bag_id", validate="1:1").filter(
        (pl.col("truth_key") == pl.col("truth_key_right"))
        & (pl.col("spectra") == pl.col("spectra_right"))
        & (pl.col("formula") == pl.col("formula_right"))
        & (pl.col("fold") == pl.col("fold_right")),
    )
    if len(same) != len(bags):
        raise ValueError("The signed side does not bind to the prepared 128 bags")
    pairs = pl.read_parquet(side / "pairs.parquet").filter(
        pl.col("is_true") | ((pl.col("producer") == producer) & pl.col("graph_available"))
    )
    spellings = pl.read_parquet(cands / "cands.parquet").with_row_index("c")
    keys = pairs.select("c", "smiles", "metric_key").unique()
    if len(keys.join(spellings.filter("canonical").select("c", "smiles", "metric_key"),
                     on=["c", "smiles", "metric_key"], validate="1:1")) != len(keys):
        raise ValueError("Signed candidate does not have its exact canonical token witness")
    if pairs.filter(pl.col("c") != pl.col("spelling")).height:
        raise ValueError("Signed primary spelling does not match candidate row")
    token_rows = dict(keys.select("smiles", "c").unique().iter_rows())
    if len(token_rows) != keys["smiles"].n_unique():
        raise ValueError("Drawing spelling lookup is ambiguous")
    offsets = np.load(cands / "sp_off.npy", mmap_mode="r")
    tokens = np.load(cands / "sp_tok.npy", mmap_mode="r")

    def path_of(smiles):
        j = token_rows[smiles]
        return tokens[offsets[j]:offsets[j + 1]]

    truth_strings = pairs.filter("is_true").select("bag_id", "smiles").rename({"smiles": "truth_smiles"})
    return bags.drop("truth_smiles").join(truth_strings, on="bag_id", validate="1:1"), pairs, path_of


def run(data, out, side=None, producer=None):
    base = data / "tmp/hardneg_20261120"
    bag_path = base / "c2/draw_split/c2rank/first128.parquet"
    prepared = base / "physics/first128"
    other_path = prepared / "other.parquet"
    receipt = json.loads((prepared / "prepared.json").read_text())
    hashes = {"bags": digest(bag_path), "rivals": digest(other_path)}
    if hashes["bags"] != receipt["inputs"]["selection"]["sha256"] or hashes["rivals"] != receipt["outputs"]["other"]["sha256"]:
        raise ValueError("Training side differs from the prepared physics roster")
    bags = pl.read_parquet(bag_path)
    if len(bags) != 128 or bags["formula"].n_unique() != 128:
        raise ValueError("Unexpected prepared pilot roster")
    vocab = Vocab(tuple(json.loads((data / "aligned/wpack2/vocab.json").read_text())["tokens"]))
    if side is None:
        other = pl.read_parquet(other_path)
        path_of = vocab.encode
    else:
        hashes["signed_side"] = digest(side / "side.json")
        bags, other, path_of = signed_side(side, bags, vocab, producer)
    observed = other.filter(pl.col("source") == "own_write")["producer"].value_counts().sort("producer").to_dicts()
    rows = build(bags, other, path_of)
    if not len(rows):
        return {"inputs": hashes, "bags": len(bags), "eligible_bags": 0, "pairs": 0, "observed_producers": observed}
    held_formulas = pl.read_parquet(
        data / "tmp/denovo_crossed_20261120/pairs.parquet", columns=["formula"],
    )["formula"].unique()
    protection = bags.select("bag_id", "formula").with_columns(
        fit_eligible=~pl.col("formula").is_in(held_formulas.implode()),
    )
    rows = rows.join(protection, on="bag_id", validate="m:1")
    eligible = rows.filter("fit_eligible")
    rows.sort("bag_id", "rank", "rival_key").write_parquet(out / "branches.parquet")
    per_bag = rows.group_by("bag_id").len()
    return {"inputs": hashes, "bags": len(bags), "eligible_bags": len(per_bag), "pairs": len(rows),
            "at_least_two": per_bag.filter(pl.col("len") >= 2).height,
            "d10_disjoint_fit_bags": eligible["bag_id"].n_unique(), "d10_disjoint_fit_pairs": len(eligible),
            "distinct_path_actions": rows.select("bag_id", "prefix", "truth_action", "rival_action").n_unique(),
            "median_non_bos_prefix": rows["prefix_length"].median() - 1,
            "p90_non_bos_prefix": rows["prefix_length"].quantile(.90) - 1,
            "producers": sorted(rows["producer"].unique().to_list())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--side", type=Path)
    parser.add_argument("--producer")
    args = parser.parse_args()
    if args.side is not None and (not args.producer or not args.producer.startswith("c2:")):
        parser.error("A signed side read requires an exact c2 producer")
    with Scope(.05, whole=True) as scope:
        result = run(args.data, args.out, args.side, args.producer)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "preflight.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
