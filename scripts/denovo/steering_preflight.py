"""Test whether an empirical soft continuation guide transfers across archived keys."""

import argparse
import json
from hashlib import blake2b
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.usage import Scope, process
from scripts.denovo.probability_wall import KEY, score_rows


def build_trie(weighted_paths):
    # Each node holds a terminal-weight sum over its supporting descendants.
    children, counts, totals, parent = [{}], [0], [0.0], [-1]
    for path, weight in weighted_paths:
        node = 0
        counts[node] += 1
        totals[node] += weight
        for token in path:
            if token not in children[node]:
                children[node][token] = len(children)
                parent.append(node)
                children.append({})
                counts.append(0)
                totals.append(0.0)
            node = children[node][token]
            counts[node] += 1
            totals[node] += weight
    value = [totals[0] / counts[0]]
    shrink = 2
    for i in range(1, len(children)):
        inherited = value[parent[i]]
        value.append((totals[i] + shrink * inherited) / (counts[i] + shrink) if counts[i] >= 2 else inherited)
    return children, counts, np.log(value)


def trajectory(path, tree):
    children, _, values = tree
    node = 0
    first = after_four = None
    for pos, token in enumerate(path, 1):
        child = children[node].get(token)
        if child is None:
            break
        if abs(values[child] - values[node]) > .01:
            if first is None:
                first = pos
            if pos > 4 and after_four is None:
                after_four = pos
        node = child
    return float(values[node] - values[0]), first, after_four


def fold(qid, key):
    return blake2b(f"guide-holdout:{qid}:{key}".encode(), digest_size=1).digest()[0] % 4


def assess(qid, rows, vocab, truths):
    fit, test = [], []
    all_ranks = rows["w_rank"].to_numpy()
    cuts = np.quantile(all_ranks, [.25, .50, .75])
    for key, f, rank, smiles in rows.select("ik14", "f", "w_rank", "smiles").iter_rows():
        path = vocab.encode(smiles)
        if path is None or len(path) > 162:
            continue
        # Each archive path is complete in the same vocabulary used by A, omitting BOS at the root.
        row = (path[1:].tolist(), f, int(np.searchsorted(cuts, rank)))
        (test if fold(qid, key) == 0 else fit).append(row)
    if len(fit) < 16 or len(test) < 8:
        return None, len(fit), len(test), None, False
    ranked = pl.Series([score for _, score, _ in fit]).rank("average").to_numpy()
    terminal = np.exp(2 * (ranked - .5) / len(fit) - 1)
    tree = build_trie((row[0], weight) for row, weight in zip(fit, terminal, strict=True))
    tests = [(group, f, trajectory(path, tree)[0]) for path, f, group in test]
    wins = 0.0
    pairs = 0
    for group in range(4):
        in_group = [(f, v) for k, f, v in tests if k == group]
        if len(in_group) < 2:
            continue
        f, v = np.asarray(sorted(in_group)).T
        mid = len(f) // 2
        decisive = f[mid:, None] > f[None, :mid]
        diff = v[mid:, None] - v[None, :mid]
        wins += float(((diff > 1e-6) & decisive).sum() + .5 * ((np.abs(diff) <= 1e-6) & decisive).sum())
        pairs += int(decisive.sum())
    events = [trajectory(path, tree) for path in truths]
    first = min((pos for _, pos, _ in events if pos is not None), default=None)
    after_four = any(pos is not None for _, _, pos in events)
    return wins / pairs if pairs else None, len(fit), len(test), first, after_four



def archive(data, runs):
    base = data / "tmp/denovo_20261119"
    basin = data / "tmp/basin_20261119/l2"
    roster = pl.read_parquet(base / "probability_wall.parquet").select("qid", "pool", "formula", readable=pl.col("f_writer_rr") > 0)
    ids = roster["qid"]
    writes = pl.scan_parquet(basin / "written.parquet").filter(
        ~pl.col("is_true") & pl.col("qid").is_in(ids.implode())
    ).select(*KEY, "smiles", "w_rank")
    scores = score_rows(
        [runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet", basin / "fread/scores/f_ll.parquet"],
        writes.select(KEY), ids, "f",
    )
    tables = writes.join(scores, on=KEY, validate="1:1").filter(
        pl.col("f").is_finite(),
    ).collect(engine="streaming").partition_by("qid", as_dict=True)
    return roster, tables


def run(data, runs):
    roster, tables = archive(data, runs)
    ids = roster["qid"]
    base = data / "tmp/denovo_20261119"
    pack = data / "aligned/wpack2"
    vocab = Vocab(tuple(json.loads((pack / "vocab.json").read_text())["tokens"]))
    offsets = np.load(pack / "sp_off.npy", mmap_mode="r")
    tokens = np.load(pack / "sp_tok.npy", mmap_mode="r")
    truth = (
        pl.scan_parquet(base / "spelling_scores.parquet").select("qid", "spelling_row")
        .filter(pl.col("qid").cast(pl.UInt32).is_in(ids.implode()))
        .collect().group_by("qid").agg("spelling_row")
    )
    truth = dict(truth.iter_rows())
    records = []
    for qid in ids:
        rows = tables.get((qid,))
        if rows is None:
            records.append((qid, None, 0, 0, None, False))
            continue
        paths = [tokens[offsets[j] + 1: offsets[j + 1]].tolist() for j in truth[qid]]
        records.append((qid, *assess(qid, rows, vocab, paths)))
    out = pl.DataFrame(records, orient="row", schema={"qid": pl.UInt32, "auc": pl.Float64, "fit": pl.UInt32,
                                                       "held": pl.UInt32, "first": pl.UInt32, "after_four": pl.Boolean}).join(
        roster, on="qid", validate="1:1",
    )
    summary = {}
    for label, rows in (("all", out), ("readable", out.filter("readable")),
                        ("np", out.filter(pl.col("pool") == "z_np")),
                        ("other", out.filter(pl.col("pool") == "z_other"))):
        summary[label] = rows.select(
            queries=pl.len(), supported=pl.col("auc").count(), mean_auc=pl.col("auc").mean(),
            fit=pl.col("fit").sum(), held=pl.col("held").sum(),
            oracle_branch_coverage=pl.col("first").is_not_null().mean(),
            median_first=pl.col("first").median(),
            oracle_after_four=pl.col("after_four").mean(),
        ).row(0, named=True)
    return out, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.1, whole=True) as scope:
        rows, summary = run(args.data, args.runs)
        rows.write_parquet(args.out / "preflight.parquet")
    receipt = {"summary": summary, "scope": scope.report(), "process": process(), "gpu_s": 0}
    (args.out / "preflight.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
