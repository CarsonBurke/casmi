"""Read exact metric-key reach from T-D's raw draws before doing any new F calls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, Workers, process
from scripts.denovo.td_decode import ARMS, DRAWS, digest

CAP = 32
SCHEMA = {"raw": pl.String, "canonical": pl.String, "elements": pl.String, "skeleton": pl.UInt64}


def element_counts(formula):
    from casmi.chem import parse_formula

    return json.dumps(sorted(parse_formula(formula).items()))


def normalize(chunk):
    """A raw textual trajectory is parsed once across all queries and arms."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.structure.skeleton import skeleton_of

    RDLogger.DisableLog("rdApp.*")
    rows = []
    for spelling in chunk:
        mol = Chem.MolFromSmiles(spelling)
        if mol is None or mol.GetNumAtoms() == 0:
            rows.append((spelling, None, None, None))
            continue
        Chem.RemoveStereochemistry(mol)
        rows.append((spelling, Chem.MolToSmiles(mol), element_counts(CalcMolFormula(mol)), skeleton_of(mol)))
    return rows, process()


def raw_paths(tokens, scores, plan, vocab):
    if tokens.shape[:3] != (len(plan), len(ARMS), DRAWS) or scores.shape != tokens.shape[:-1]:
        raise ValueError("Raw data are outside the frozen decode schedule")
    known = {}
    rows, counts = [], []
    for i, qid in enumerate(plan["qid"]):
        for j, arm in enumerate(ARMS):
            paths = tokens[i, j]
            finite = np.isfinite(scores[i, j])
            eos = paths == vocab.eos
            ended = eos.any(1) & finite
            stops = eos.argmax(1) + 1
            for k in np.flatnonzero(ended):
                path = paths[k, :stops[k]].tobytes()
                if path not in known:
                    known[path] = vocab.decode(paths[k, :stops[k]])
                rows.append((qid, arm, known[path], float(scores[i, j, k])))
            counts.append((qid, arm, int(ended.sum())))
    paths = pl.DataFrame(rows, schema={"qid": pl.Int64, "arm": pl.String, "raw": pl.String, "path_score": pl.Float64},
                         orient="row")
    return paths, pl.DataFrame(counts, schema={"qid": pl.Int64, "arm": pl.String, "ended": pl.Int64}, orient="row")


def lookup_chemistry(paths, artifact, workers):
    usage = Workers()
    if artifact.exists():
        cached = pl.read_parquet(artifact)
    else:
        cached = pl.DataFrame(schema=SCHEMA)
    need = (
        paths.select("raw").unique().join(cached.select("raw"), on="raw", how="anti")["raw"].sort().to_list()
    )
    if need:
        chunks = (need[i:i + 512] for i in range(0, len(need), 512))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver")) as pool:
            parts = []
            for rows, cost in pool.map(normalize, chunks):
                parts.append(pl.DataFrame(rows, schema=SCHEMA, orient="row"))
                usage.add(cost)
        cached = pl.concat([cached, *parts])
        cached.write_parquet(artifact.with_suffix(".partial.parquet"))
        artifact.with_suffix(".partial.parquet").replace(artifact)
    return cached, usage.report()


def truth_rows(plan, data, workers):
    from casmi.structure.digests import skeletons

    truths = (
        pl.scan_parquet(data / "corpus/structures.parquet")
        .select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "key", "smiles", "formula")
        .filter(pl.col("qid").is_in(plan["qid"].implode())).collect()
        .join(plan.select("qid", "formula"), on="qid", validate="1:1", suffix="_plan")
    )
    if len(truths) != len(plan) or truths.filter(pl.col("formula") != pl.col("formula_plan")).height:
        raise ValueError("The hidden keys do not bind to the planned query formula")
    skel = skeletons(truths["smiles"].to_list(), workers, extend=False)
    return truths.select("qid", truth="key").with_columns(
        pl.Series("target_skeleton", skel, pl.UInt64),
        pl.Series("expected_elements", [element_counts(f) for f in truths["formula"]]),
    )


def outcomes(data, plan, paths, counts, chemistry, workers):
    from casmi.eval.candidates import metric_keys

    labels = truth_rows(plan, data, workers)
    valid = (
        paths.join(chemistry, on="raw", validate="m:1")
        .join(labels, on="qid", validate="m:1")
        .filter(pl.col("elements") == pl.col("expected_elements"))
    )
    candidates = valid.filter(
        (pl.col("skeleton") == pl.col("target_skeleton")) | (pl.col("target_skeleton") == 0)
    )
    keys = metric_keys(candidates["canonical"].unique().to_list(), workers).rename({"smiles": "canonical"})
    hits = (
        candidates.join(keys, on="canonical", validate="m:1").filter(pl.col("key") == pl.col("truth"))
        .select("qid", "arm").unique().with_columns(raw_hit=pl.lit(True))
    )
    hit_qids = hits["qid"].unique()
    # All-zero queries have exact RR=0 because this panel includes only archived misses.
    review = valid.filter(pl.col("qid").is_in(hit_qids.implode()))
    if review.height:
        keys = metric_keys(review["canonical"].unique().to_list(), workers).rename({"smiles": "canonical"})
    identity_arm = ["qid", "arm", "key"]
    paths_by_key = (
        review.join(keys, on="canonical", validate="m:1")
        .drop_nulls("key").sort("path_score", descending=True)
        .unique(subset=[*identity_arm, "raw"], keep="first")
        .with_columns(maximum=pl.col("path_score").max().over(identity_arm))
    )
    ranked = (
        paths_by_key.group_by(*identity_arm).agg(
            score=pl.col("maximum").first() + (pl.col("path_score") - pl.col("maximum")).exp().sum().log(),
            canonical=pl.col("canonical").sort_by("path_score", "canonical", descending=[True, False]).first(),
            truth=pl.col("truth").first(),
        )
    )
    archive = (
        pl.scan_parquet(data / "tmp/basin_20261119/l2/written.parquet").select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").alias("key")
        ).filter(pl.col("qid").is_in(hit_qids.implode())).unique().collect()
    )
    proposals = (
        ranked.join(archive, on=["qid", "key"], how="anti")
        .sort(["qid", "arm", "score", "key"], descending=[False, False, True, False])
        .group_by("qid", "arm", maintain_order=True).head(CAP)
        .with_columns(is_true=pl.col("key") == pl.col("truth")).drop("truth")
    )
    kept = proposals.filter("is_true").select("qid", "arm").with_columns(retained_hit=pl.lit(True))
    valid_counts = valid.group_by("qid", "arm").agg(pl.len().alias("valid"), pl.col("canonical").n_unique().alias("drawings"))
    results = (
        counts.join(plan.select("qid", "pool", "prefix_length"), on="qid", validate="m:1")
        .join(valid_counts, on=["qid", "arm"], how="left", validate="1:1")
        .join(hits, on=["qid", "arm"], how="left", validate="1:1")
        .join(kept, on=["qid", "arm"], how="left", validate="1:1")
        .with_columns(pl.col("valid", "drawings").fill_null(0), pl.col("raw_hit", "retained_hit").fill_null(False))
    )
    return results, proposals



def paired_reach(outcomes):
    result = []
    for pool, group in outcomes.partition_by("pool", as_dict=True).items():
        for metric in ("raw_hit", "retained_hit"):
            t = group.select("qid", "arm", metric).pivot(on="arm", index="qid", values=metric)
            for control in ("restart", "a"):
                f, c = t["f"], t[control]
                result.append({"pool": pool[0], "endpoint": metric, "control": control,
                               "f_only": int((f & ~c).sum()), "control_only": int((c & ~f).sum()),
                               "both": int((f & c).sum()), "neither": int((~f & ~c).sum())})
    return result

def main():
    from casmi.denovo.tokens import Vocab

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    out = args.out
    with Scope(0.1, whole=True) as scope:
        plan = pl.read_parquet(out / "plan.parquet").sort("qid")
        provenance = json.loads((out / "decode.json").read_text())
        if provenance["plan_sha256"] != digest(out / "plan.parquet") or tuple(provenance["arms"]) != ARMS:
            raise ValueError("Decode manifest and plan disagree")
        vocabulary = Vocab(tuple(json.loads((out / "plan.json").read_text())["vocab"]))
        tokens, scores = [np.load(out / f"{name}.npy", mmap_mode="r") for name in ("tokens", "logp")]
        paths, counts = raw_paths(tokens, scores, plan, vocabulary)
        chemistry, workers = lookup_chemistry(paths, out / "lexical_chemistry.parquet", args.workers)
        q, proposals = outcomes(args.data, plan, paths, counts, chemistry, args.workers)
        q.write_parquet(out / "reach.parquet")
        proposals.write_parquet(out / "proposals.parquet")
        groups = q.group_by("pool", "arm").agg(
            pl.len().alias("n"), pl.col("raw_hit", "retained_hit", "ended", "valid", "drawings").sum()
        ).sort("pool", "arm").to_dicts()
    result = {"groups": groups, "paired": paired_reach(q), "scope": scope.report(), "process": process(), "normalization_workers": workers,
              "lexical_paths": chemistry.height, "hit_queries": q.filter("raw_hit")["qid"].n_unique(),
              "capped_proposals": proposals.height, "gpu_s": 0}
    (out / "reach.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
