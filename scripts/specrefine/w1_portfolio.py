"""Replay the archived W1 three-engine serving caps and raw 16-draw union."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.specrefine.admission import PACK, WRITER
from casmi.aligned.specrefine.eval import paired_difference, round_robin
from casmi.chem import KEY
from casmi.compile_cache import pool_size
from casmi.denovo.tokens import Vocab
from kaggle.writer.c3_v7_infer import POOL_BUDGETS
from scripts.specrefine.eval_blind import fixed_portfolio_hits, w1
from scripts.specrefine.read_recall import exact_hits, verify_blind_pair

V4 = WRITER / "w1_c3_rescue_v4_24k"
V5 = WRITER / "w1_c3_rescue_v5_24k"
CD2 = WRITER / "eval/core_decorator_v2_2tier"
FULL_SHELF = Path("data/tmp/ranker_20261121/rows_full.parquet")


@lru_cache(maxsize=8192)
def parse_tokens(raw, length):
    return w1._parse_token_chunk(np.frombuffer(raw, np.uint8).reshape(1, length))[0]


@lru_cache(maxsize=8192)
def canonical_key(canonical):
    return w1._metric_key_chunk([canonical])[0]


def novel_writer_keys(job):
    qid, ids, scores, known, cap = job
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite W1 score in treatment tape")

    def key(index):
        parsed = parse_tokens(ids[index].tobytes(), ids.shape[1])
        return canonical_key(parsed[0]) if parsed is not None else None

    # Resolve higher scores first. Stop as soon as no lower score can change issuance.
    order = np.argsort(-scores, kind="stable")
    seen, novel = set(), []
    for _, indices in groupby(order, key=lambda i: scores[i]):
        group = {key(i) for i in indices}
        group.discard(None)
        group -= seen
        if len(seen) + len(group) > 48:
            # The production top-48 resolves its boundary ties by first occurrence
            # over the full tape, even if that occurrence carried a lower score.
            positions = {}
            for i in range(len(ids)):
                if (candidate := key(i)) in group:
                    positions.setdefault(candidate, i)
                    if len(positions) == len(group):
                        break
            group = set(sorted(group, key=positions.__getitem__)[:48 - len(seen)])
        seen.update(group)
        novel.extend(sorted(group - known))
        if len(novel) >= cap or len(seen) == 48:
            break
    return qid, novel[:cap]


def archived_issuance(path, shelf, cap, channel):
    return (
        pl.scan_parquet(path)
        .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").alias("key"), pl.col(channel).alias("score"))
        .join(shelf.lazy(), on=["qid", "key"], how="anti")
        .sort("qid", "score", "key", descending=[False, True, False])
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True).agg(pl.col("key").head(cap))
        .collect()
    )


def primary_report(hits, issued):
    rng = np.random.default_rng(0)
    return {
        name: {
            "n": len(part),
            "fixed_hits": int(part["fixed"].sum()),
            "sft_marginal_hits": int((part["sft"] & ~part["fixed"]).sum()),
            "v2_marginal_hits": int((part["v2"] & ~part["fixed"]).sum()),
            "union": paired_difference(part["sft"] | part["fixed"], part["v2"] | part["fixed"], rng),
            **({"unique_issued": paired_difference(part["sft_n"], part["v2_n"], rng)} if issued else {}),
        }
        for name, part in (("strict", hits), ("disjoint", hits.filter("disjoint")))
    }


def score(args):
    root, holdout = args.control / "w1", args.v2 / "w1"
    prefix_path = root / "sft/blind_top3_prefix.parquet"
    label_path = root / "sft/w1_rescue_meta.parquet"
    labels = pl.read_parquet(label_path).join(
        pl.read_parquet(prefix_path).select("qid", "disjoint", "recall_16"), on="qid", validate="1:1",
    ).filter(cohort="parent_absent").sort("qid").select(
        "qid", "truth_smiles", pl.col("truth_key").str.slice(0, 14).alias("truth"),
        "disjoint", "recall_16",
    )
    if (len(labels), labels["disjoint"].sum()) != (531, 439):
        raise ValueError("W1 parent-absent roster changed")
    shelf = (
        pl.scan_parquet(FULL_SHELF).select(pl.col("qid").cast(pl.Int64), pl.col("mkey").cast(pl.String).alias("key"))
        .join(labels.lazy().select("qid"), on="qid", how="semi").unique().collect()
    )
    if shelf.join(labels.select("qid", key="truth"), on=["qid", "key"], how="semi").height:
        raise ValueError("parent-absent truth is present in the novelty shelf")
    known = {q: set(keys) for q, keys in shelf.group_by("qid").agg("key").iter_rows()}
    vocab = Vocab(tuple(json.loads((PACK / "vocab.json").read_text())["tokens"]))
    cap4, cap5, cap_cd, _ = POOL_BUDGETS["k16_3eng"]
    tape_path = args.out / "w1_rescue_draws.npz"
    archive_path = V5 / tape_path.name
    decode_summaries = [path.with_name("decode_summary.json") for path in (archive_path, tape_path)]
    old_summary, new_summary = [json.loads(path.read_bytes()) for path in decode_summaries]
    old_slices = old_summary["main"]["slices"]
    new_slices = new_summary["main"]["slices"]
    expected_slices = {f"s{i}_{w1.SLICE_SPEC[i][2]}" for i in w1.TOP3_SLICES}
    if (old_summary["q_batch"] != new_summary["q_batch"] or new_summary["oracle_extra_queries"]
            or set(new_slices) != expected_slices or not expected_slices <= old_slices.keys()):
        raise ValueError("W1 production-cap batch geometry or slice identities changed")
    with np.load(tape_path, allow_pickle=True) as tape, np.load(archive_path, allow_pickle=True) as archive:
        if (not np.array_equal(tape["qids"], archive["qids"])
                or not np.array_equal(tape["slice_formula_strs"], archive["slice_formula_strs"])
                or int(tape["draws_per_slice"]) != 64 or int(archive["draws_per_slice"]) != 64):
            raise ValueError("archived SFT and V2 W1 production prompts differ")
        qids = labels["qid"].to_numpy()
        indices = np.searchsorted(tape["qids"], qids)
        ids, scores = tape["ids"][indices], tape["score_cond"][indices]
        if not np.array_equal(tape["qids"][indices], qids) or scores.shape != (len(qids), 8 * 64):
            raise ValueError("invalid W1 top-three tape")
    jobs = [(q, ids_i, sc, known.get(q, set()), cap5) for q, ids_i, sc in zip(qids, ids, scores, strict=True)]
    with ProcessPoolExecutor(pool_size(args.workers), mp.get_context("forkserver"), w1._init_prep,
                             (vocab.tokens,)) as pool:
        v2 = dict(pool.map(novel_writer_keys, jobs))
    selections = {
        "v4": (V4 / "blind_top3_top48.parquet", cap4, "gen_score"),
        "sft": (V5 / "blind_top3_top48.parquet", cap5, "gen_score"),
        "cd2": (CD2 / "w1_pa_cands.parquet", cap_cd, "draws"),
    }
    v4, sft, cd2 = [dict(archived_issuance(path, shelf, cap, col).iter_rows())
                   for path, cap, col in selections.values()]
    hit_rows = []
    for qid, truth, disjoint in labels.select("qid", "truth", "disjoint").iter_rows():
        fixed = set(v4.get(qid, ())) | set(cd2.get(qid, ()))
        old, new = set(sft.get(qid, ())), set(v2[qid])
        hit_rows.append((qid, disjoint, truth in fixed, truth in old, truth in new, len(fixed | old), len(fixed | new)))
    hit_table = pl.DataFrame(hit_rows, schema=["qid", "disjoint", "fixed", "sft", "v2", "sft_n", "v2_n"], orient="row")
    issued = primary_report(hit_table, issued=True)
    if (sum(hit_table["sft"] | hit_table["fixed"]), sum(hit_table["fixed"])) != (390, 368):
        raise ValueError("the W1 production-cap archive control did not reproduce")
    raw_sft, raw_v2 = [p / "w1_rescue_draws.npz" for p in (root / "sft", holdout / "grpo")]
    manifests = verify_blind_pair(raw_sft, raw_v2, is_w1=True)
    with np.load(raw_sft, allow_pickle=True) as old, np.load(raw_v2, allow_pickle=True) as new:
        if any(not np.array_equal(old[k], new[k]) for k in ("qids", "slice_formula_strs", "draws_per_slice")):
            raise ValueError("W1 raw-prefix arm prompts differ")
        j = np.searchsorted(new["qids"], qids)
        order = round_robin(w1.TOP3_SLICES, int(new["draws_per_slice"]), 16)
        ids, done = new["ids"][np.ix_(j, order)], new["done"][np.ix_(j, order)]
    raw_hit = exact_hits(vocab, ids, done, qids, labels["truth_smiles"].to_list(),
                         np.asarray(labels["truth"], dtype=KEY), pool_size(args.workers)).any(1)
    fixed = fixed_portfolio_hits(argparse.Namespace(out=args.control, workers=args.workers))
    raw = labels.select("qid", "disjoint", sft="recall_16").with_columns(v2=pl.Series(raw_hit)).join(
        fixed.rename({"fixed_hit": "fixed"}), on="qid", validate="1:1",
    )
    inputs = {
        "v2": tape_path, "v5_archive": archive_path, "decode_summaries": decode_summaries,
        "labels": label_path, "shelf": FULL_SHELF,
        "prefix": prefix_path, "raw_v2": raw_v2, "raw_bindings": manifests,
        "raw_v4": V4 / "w1_rescue_draws.npz",
        "raw_core": [CD2 / "w1_pa_cores.npz", CD2 / "w1_pa_draws.npz"],
        **{name: selected[0] for name, selected in selections.items()},
    }
    return {"production_caps": issued, "raw_16_per_engine": primary_report(raw, issued=False)}, inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result, inputs = score(args)
    receipt.write(args.out / "portfolio.json", receipt.receipt(inputs, {"caps": [6, 6, 4]})
                  | {"metrics": result, "scope": scope.report()})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
