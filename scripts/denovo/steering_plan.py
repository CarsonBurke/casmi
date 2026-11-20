"""Freeze archived continuation guides for each clean-z miss."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.usage import Scope, process
from scripts.denovo.steering_preflight import archive, build_trie
from scripts.denovo.td_decode import digest

TRANSITIONS = {"src": pl.UInt16, "token": pl.UInt8, "dst": pl.UInt16, "bias": pl.Float32}


def compact(tree):
    children, counts, values = tree
    # Zero is the sink. Breadth-first traversal keeps only multiply supported prefixes.
    lookup = {0: 1}
    queue = [0]
    fields = {name: [] for name in TRANSITIONS}
    for node in queue:
        for token, child in children[node].items():
            if counts[child] < 2:
                continue
            queue.append(child)
            lookup[child] = len(queue)
            fields["src"].append(lookup[node])
            fields["token"].append(token)
            fields["dst"].append(lookup[child])
            fields["bias"].append(float(values[child] - values[node]))
    return len(queue) + 1, fields


def guide(rows, vocab):
    if rows is None:
        return 2, {name: [] for name in TRANSITIONS}, 0
    paths, scores = [], []
    for smiles, f in rows.sort("ik14").select("smiles", "f").iter_rows():
        ids = vocab.encode(smiles)
        if ids is not None and len(ids) <= 162:
            paths.append(ids[1:].tolist())
            scores.append(f)
    if not paths:
        return 2, {name: [] for name in TRANSITIONS}, 0
    rank = pl.Series(scores).rank("average").to_numpy()
    weights = np.exp(2 * (rank - .5) / len(rank) - 1)
    count, fields = compact(build_trie(zip(paths, weights, strict=True)))
    return count, fields, len(paths)


def plan(data, runs):
    from casmi.aligned.holdout import queries
    from casmi.aligned.pack import WriterPack

    source = data / "aligned/wpack2"
    pack = WriterPack(source)
    vocab = Vocab(pack.vocab.tokens)
    roster, archive_rows = archive(data, runs)
    universe = queries(pack, data / "aligned/holdouts/novel_z.parquet").select("qid", "mol", "spectra")
    reused = pl.read_parquet(data / "tmp/td_20261119/plan.parquet").sort("qid").with_row_index("restart_tape")
    q = roster.with_columns(pl.col("qid").cast(pl.Int64)).join(universe, on="qid", validate="1:1")
    q = q.join(reused.select("qid", "restart_tape", mol_td="mol", spectra_td="spectra", formula_td="formula"),
               on="qid", how="left", validate="1:1").sort("qid")
    if (len(q) != 564 or q["restart_tape"].count() != 200 or q.filter(
            pl.col("restart_tape").is_not_null()
            & ((pl.col("mol") != pl.col("mol_td")) | (pl.col("spectra") != pl.col("spectra_td"))
               | (pl.col("formula") != pl.col("formula_td")))
    ).height):
        raise ValueError("Acquisition mismatch between archived and new restart lanes")

    q = q.drop("mol_td", "spectra_td", "formula_td")
    packed = [guide(archive_rows.get((qid,)), vocab) for qid in q["qid"]]
    q = q.with_columns(
        pl.Series("states", [n for n, _, _ in packed], pl.UInt16),
        pl.Series("archive_paths", [m for _, _, m in packed], pl.UInt16),
        *(pl.Series(name, [fields[name] for _, fields, _ in packed], pl.List(dtype))
          for name, dtype in TRANSITIONS.items()),
    )
    return q, vocab.tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        q, vocab = plan(args.data, args.runs)
        target = args.out / "guide.parquet"
        q.write_parquet(target)
        result = q.select(
            queries=pl.len(), reused_restart=pl.col("restart_tape").count(),
            median_states=pl.col("states").median(), max_states=pl.col("states").max(),
            edges=pl.col("src").list.len().sum(), archive_paths=pl.col("archive_paths").sum(),
        ).row(0, named=True)
    result.update(vocab=vocab, plan_sha256=digest(target), scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "guide.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
