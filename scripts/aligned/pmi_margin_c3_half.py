"""Matched C3 sample read over the archived global slices 0–3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import WriterPack
from scripts.aligned.stage1_guided_eval import _boot_ci, _decode_one, _init_worker, _splits


def evaluate(path: Path, meta: pl.DataFrame, tokens: tuple[str, ...]) -> pl.DataFrame:
    with np.load(path, allow_pickle=False) as data:
        slots = np.flatnonzero(data["slice_id"] < 4)
        if not np.array_equal(data["slice_id"][slots], np.repeat(np.arange(4), 64)):
            raise ValueError("the selected tape does not address all four registered global slices")
        qids, ids, cond, prior, done = (data[k] for k in ("qids", "ids", "score_cond", "score_prior", "done"))
    indexed = {int(row["qid"]): row for row in meta.iter_rows(named=True)}
    if set(qids.tolist()) != set(indexed):
        raise ValueError("the draw tape has a different physical query set")
    tasks = ((int(q), ids[n, slots], cond[n, slots], prior[n, slots], done[n, slots],
              indexed[int(q)]["formula"], indexed[int(q)]["smiles"], indexed[int(q)]["key"], 0)
             for n, q in enumerate(qids))
    with ProcessPoolExecutor(4, mp.get_context("forkserver"), _init_worker, (tokens,)) as pool:
        records = list(pool.map(_decode_one, tasks, chunksize=8))
    return pl.DataFrame(records).select("qid", "rank_cond").join(meta.select("qid", "pool"), on="qid", validate="1:1")


def compare(left: pl.DataFrame, right: pl.DataFrame) -> dict:
    both = left.join(right.select("qid", "rank_cond"), on="qid", validate="1:1")
    output = {}
    for name, frame in _splits(both):
        n = len(frame)
        a, b = [frame[k].fill_null(np.iinfo(np.int32).max).to_numpy()
                for k in ("rank_cond", "rank_cond_right")]
        def measured(x, y):
            return {"parent": float(x.mean()), "treatment": float(y.mean()), "delta": _boot_ci(y - x)}
        reach = {str(k): measured((a <= k).astype(float), (b <= k).astype(float)) for k in (25, 100, 256)}
        output[name] = {
            "queries": n, "reach": reach,
            "conditional_sample_mrr25": measured(np.where(a <= 25, 1 / a, 0), np.where(b <= 25, 1 / b, 0)),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tmp/codex_writer_pmi_20261126"))
    parser.add_argument("--panel", choices=("np500", "clean_z"))
    args = parser.parse_args()
    root = args.root
    writer = Path("data/tmp/writer_analog_20261124")
    parent = writer / "c3_portfolio_v4_24k/portfolio"
    inputs, output = {}, {}
    with usage.Scope() as scope:
        tokens = WriterPack(writer / "wpack2_p128_guarded").vocab.tokens
        for panel in (args.panel,) if args.panel else ("np500", "clean_z"):
            shard = root / "c3-parts" / f"{panel}-0"
            meta = parent / f"{panel}_meta.parquet"
            a, b = (p / f"{panel}_w0p00.npz" for p in (parent, shard))
            parent_seeds = parent / f"{panel}_seeds.parquet"
            shard_seeds = shard / parent_seeds.name
            if not pl.read_parquet(parent_seeds).equals(pl.read_parquet(shard_seeds)):
                raise ValueError("the 256-draw comparison requires the original exact seeds")
            summary = shard / f"{panel}_summary.json"
            if json.loads(summary.read_text())["draw_archive"] != receipt.file_digest(b):
                raise ValueError("the treatment draw archive changed")
            q = pl.read_parquet(meta)
            lhs, rhs = evaluate(a, q, tokens), evaluate(b, q, tokens)
            output[panel] = compare(lhs, rhs)
            inputs[panel] = [a, b, meta, parent_seeds, shard_seeds, summary]
        result = receipt.receipt(inputs, {"draws": 256, "results": output})
    suffix = f"-{args.panel}" if args.panel else ""
    receipt.write(root / f"regenerated-256{suffix}.json", result | {"usage": scope.report()})
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
