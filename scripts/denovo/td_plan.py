"""Freeze T-D queries and equally sized lexical prefixes for both selectors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.usage import Scope, process
from scripts.denovo.probability_wall import KEY, score_rows

STEMS = 8
PER_CELL = 100
CHUNK = 8


def panel(d1):
    rows = (
        pl.scan_parquet(d1 / "draw_budget.parquet")
        .filter(~pl.col("found")).select(pl.col("qid").cast(pl.UInt32), "pool", "formula").collect()
    )
    ordered = rows.with_columns(
        order=pl.Series(
            [hashlib.blake2b(f"td-v1:{qid}".encode(), digest_size=16).hexdigest() for qid in rows["qid"]]
        )
    ).sort("order", "qid")
    out = ordered.group_by("pool").head(PER_CELL).drop("order").sort("qid")
    if out.height != 2 * PER_CELL:
        raise ValueError("Incomplete T-D panel")
    return out


def common_length(first_a, first_f):
    if not first_a or not first_f:
        return 0
    shortest = min(map(len, [*first_a[:STEMS], *first_f[:STEMS]]))
    # Sequences include BOS and EOS, neither of which is part of a forced stem.
    return min(3 * CHUNK, max(CHUNK, (shortest - 2) // (2 * CHUNK) * CHUNK)) if shortest - 2 >= CHUNK else 0


def pick(order, length):
    chosen = {}
    for key, ids in order:
        if len(ids) < length + 2:
            continue
        partial = tuple(ids[1:length + 1])
        chosen.setdefault(partial, key)
        if len(chosen) >= STEMS:
            break
    items = list(chosen.items())
    if not items:
        return [], []
    expanded = [items[i % len(items)] for i in range(STEMS)]
    return [p for p, _ in expanded], [key for _, key in expanded]


def plan(data, runs, d1):
    selected = panel(d1)
    l2 = data / "tmp/basin_20261119/l2"
    vocab = Vocab(tuple(json.loads((l2 / "cands/vocab.json").read_text())["tokens"]))
    qids = selected["qid"]
    writes = (
        pl.scan_parquet(l2 / "written.parquet").filter(
            ~pl.col("is_true") & pl.col("qid").is_in(qids.implode())
        ).select(*KEY, "smiles", "w_rank")
    )
    f = score_rows(
        [runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet", l2 / "fread/scores/f_ll.parquet"],
        writes.select(KEY), qids, "f",
    )
    groups = (
        writes.join(f, on=KEY, validate="1:1").filter(pl.col("f").is_finite())
        .select("qid", "ik14", "smiles", "w_rank", "f").collect(engine="streaming")
    ).partition_by("qid", as_dict=True)
    empty = pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String,
                                "smiles": pl.String, "w_rank": pl.Int64, "f": pl.Float64})
    result = []
    for q in selected.iter_rows(named=True):
        rows = groups.get((q["qid"],), empty)
        toks = {}
        for key, smiles in rows.select("ik14", "smiles").iter_rows():
            encoded = vocab.encode(smiles)
            if encoded is not None and len(encoded) <= 162:
                toks[key] = encoded.tolist()
        ranks_a = [key for key in rows.sort("w_rank", "ik14")["ik14"] if key in toks]
        ranks_f = [key for key in rows.sort(["f", "ik14"], descending=[True, False])["ik14"] if key in toks]
        length = common_length([toks[k] for k in ranks_a[:STEMS]], [toks[k] for k in ranks_f[:STEMS]])
        row = {**q, "prefix_length": length}
        for arm, keys in (("a", ranks_a), ("f", ranks_f)):
            stems, owners = pick(((k, toks[k]) for k in keys), length) if length else ([], [])
            row[f"{arm}_prefixes"], row[f"{arm}_starts"] = [list(s) for s in stems], owners
            row[f"{arm}_distinct"] = len(set(stems))
        result.append(row)
    from casmi.aligned.holdout import queries
    from casmi.aligned.pack import WriterPack

    bags = queries(WriterPack(data / "aligned/wpack2"), data / "aligned/holdouts/novel_z.parquet")
    rows = pl.DataFrame(result, infer_schema_length=None).with_columns(pl.col("qid").cast(pl.Int64))
    rows = rows.join(bags.select("qid", "mol", "spectra"), on="qid", validate="1:1")
    if rows.height != selected.height:
        raise ValueError("Missing archived writer acquisition bags")
    return rows.sort("qid"), vocab.tokens


def support(paths, d1, pack):
    tags = (
        pl.scan_parquet(d1 / "spelling_scores.parquet").select("qid", "spelling_row")
        .filter(pl.col("qid").is_in(paths["qid"].cast(pl.Int64).implode()))
        .collect().partition_by("qid", as_dict=True)
    )
    offsets = np.load(pack / "sp_off.npy", mmap_mode="r")
    tokens = np.load(pack / "sp_tok.npy", mmap_mode="r")
    counts = {"supported": 0, "different_prefixes": 0, "a_truth_path": 0, "f_truth_path": 0}
    for row in paths.iter_rows(named=True):
        length = row["prefix_length"]
        if not length:
            continue
        a = {tuple(s) for s in row["a_prefixes"]}
        f = {tuple(s) for s in row["f_prefixes"]}
        known = {tuple(tokens[offsets[j] + 1:offsets[j] + 1 + length])
                 for j in tags[(row["qid"],)]["spelling_row"]}
        counts["supported"] += 1
        counts["different_prefixes"] += bool(a ^ f)
        counts["a_truth_path"] += bool(a & known)
        counts["f_truth_path"] += bool(f & known)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "d1", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.05, whole=True) as scope:
        rows, vocab = plan(args.data, args.runs, args.d1)
        result = support(rows, args.d1, args.data / "aligned/wpack2")
        result["lengths"] = dict(rows.group_by("prefix_length").len().sort("prefix_length").iter_rows())
        rows.write_parquet(args.out / "plan.parquet")
    result.update(scope=scope.report(), process=process(), vocab=list(vocab), gpu_s=0)
    (args.out / "plan.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
