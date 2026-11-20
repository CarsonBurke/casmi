"""Compare successful incremental draws to D1 on identical cached token paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.eval.candidates import metric_keys
from casmi.usage import Scope, process
from scripts.denovo.td_decode import ARMS
from scripts.denovo.td_keys import raw_paths, truth_rows


def compare(data, out):
    d1 = data / "tmp/denovo_20261119/spelling_scores.parquet"
    plan = pl.read_parquet(out / "plan.parquet").sort("qid").with_row_index("tape_row")
    hit_arms = pl.read_parquet(out / "reach.parquet").filter("raw_hit").select("qid", "arm")
    selected = plan.join(hit_arms.select("qid").unique(), on="qid", how="semi")
    tape = selected["tape_row"].to_numpy()
    vocab = Vocab(tuple(json.loads((out / "plan.json").read_text())["vocab"]))
    tokens, logp = [np.load(out / f"{name}.npy", mmap_mode="r")[tape] for name in ("tokens", "logp")]
    paths, _ = raw_paths(tokens, logp, selected, vocab)
    possible = (
        paths.join(hit_arms, on=["qid", "arm"], how="semi").select("qid", "arm", "raw").unique()
        .join(pl.read_parquet(out / "lexical_chemistry.parquet"), on="raw", validate="m:1")
        .join(truth_rows(selected, data, 1), on="qid", validate="m:1")
        .filter((pl.col("elements") == pl.col("expected_elements"))
                & ((pl.col("skeleton") == pl.col("target_skeleton")) | (pl.col("target_skeleton") == 0)))
    )
    keys = metric_keys(possible["canonical"].unique().to_list(), 1).rename({"smiles": "canonical"})
    confirmed = possible.join(keys, on="canonical", validate="m:1").filter(pl.col("key") == pl.col("truth"))
    raw = set(confirmed.select("qid", "arm", "raw").iter_rows())
    pack = data / "aligned/wpack2"
    known_tokens = np.load(pack / "sp_tok.npy", mmap_mode="r")
    known_off = np.load(pack / "sp_off.npy", mmap_mode="r")
    known = {
        (q, known_tokens[known_off[row]:known_off[row + 1]].tobytes()): (row, -score)
        for q, row, score in pl.scan_parquet(d1).filter(pl.col("qid").is_in(selected["qid"].implode()))
        .select("qid", "spelling_row", "sample").collect().iter_rows()
    }
    good_arms = set(hit_arms.iter_rows())
    records = []
    for i, qid in enumerate(selected["qid"]):
        for j, arm in enumerate(ARMS):
            if (qid, arm) not in good_arms:
                continue
            for k, path in enumerate(tokens[i, j]):
                eos = np.flatnonzero(path == vocab.eos)
                if not len(eos) or not np.isfinite(logp[i, j, k]):
                    continue
                completed = path[:eos[0] + 1]
                if (qid, arm, vocab.decode(completed)) not in raw:
                    continue
                row, teacher = known.get((qid, completed.tobytes()), (None, None))
                records.append((qid, arm, k, row, float(logp[i, j, k]), teacher))
    return pl.DataFrame(records, schema={"qid": pl.Int64, "arm": pl.String, "draw": pl.UInt32, "d1_spelling_row": pl.Int64,
                                "incremental_logp": pl.Float64, "d1_logp": pl.Float64}, orient="row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.1, whole=True) as scope:
        t = compare(args.data, args.out)
        t.write_parquet(args.out / "hit_paths.parquet")
    result = {"draws": t.height, "same_tokens_as_d1": t["d1_spelling_row"].count(),
              "max_abs_parity_gap": (t["incremental_logp"] - t["d1_logp"]).abs().max(),
              "scope": scope.report(), "process": process(), "gpu_s": 0}
    (args.out / "hit_paths.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
