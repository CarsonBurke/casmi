"""Trace clean Writer V5 on the frozen W1 C3 queries from formula to rank."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_formula
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.isoformer.c3_router import acquisition_guard
from casmi.metric import grouped_rr
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import (
    ROUTE_DRAWS,
    ROUTE_NAMES,
    DrawResolver,
    _open_json,
    _read_frame,
)
from scripts.specworld.formula_picker_panels import archived_roles

RUN = Path("data/tmp/writer_v5_v4_20261128")
RANKER = Path("data/tmp/ranker_union_20261128/clean-writer-reach-and-order/oof")
ROUTER = Path("data/tmp/writer_analog_20261124/s2_router_replay_20261127/s2_router_q549.parquet")
DECODE_SHA = "29ee723031b894276eb9835b7322217c56ea5be0a44d1099950d255a6b3172fb"
ISSUE_SHA = "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255"
READ_SHA = "ef245a03d51a16c46288f5d1c863c459b3b29ca8ffa21cbf26967538e7b538be"
OOF_SHA = "52afd29680991ffa37bc6117d8d12d1a49394bf702dc925aa02ae44ba0a9c6db"
ROUTER_SHA = "3e1b8683edbd67df592e0708bb5402f4aa571ab6ab878fd9899558ede98666de"
PANEL = "w1"


def raw_hits(inputs, meta, labels, offered, resolve):
    """Find a formula-compatible exact key anywhere in a query's completed draw stream."""
    root = RUN / "outer-decode"
    prompts = _read_frame(inputs, root, meta, "w1/prompts.parquet")
    target = {qid: (key, parse_formula(form)) for qid, key, form in
              labels.select("qid", "truth_key", "truth_formula").iter_rows()}
    hits = set(offered)
    compatible = set()
    checked = 0
    parsed = {}
    for route, (name, draws) in enumerate(zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True)):
        branch = f"w1/{name}_w0p00.npz"
        plans = prompts.filter(pl.col("route") == route)
        with np.load(inputs.bind(root / branch, meta["outputs"][branch]), allow_pickle=False) as tape:
            qids = tape["qids"]
            if not np.array_equal(qids, plans["qid"].to_numpy()):
                raise ValueError("the signed token tape and prompt order disagree")
            active = []
            for row, (qid, formula) in enumerate(plans.select("qid", "formula").iter_rows()):
                if qid not in target:
                    continue
                if formula not in parsed:
                    parsed[formula] = parse_formula(formula)
                if parsed[formula] == target[qid][1]:
                    compatible.add(qid)
                    if qid not in hits:
                        active.append(row)
            if not active:
                continue
            done = tape["done"][active]
            scores = tape["score_cond"][active]
            tokens = tape["ids"][active]
        if done.shape != (len(active), draws) or scores.shape != done.shape or tokens.shape[:2] != done.shape:
            raise ValueError("the signed attempt width changed")
        eligible = done & np.isfinite(scores)
        # Bound each resolution batch and stop searching a query after its first exact hit.
        for start in range(0, draws, 32):
            live = np.array([qids[row] not in hits for row in active])
            local, slot = np.nonzero(eligible[:, start:start + 32] & live[:, None])
            if not len(local):
                continue
            checked += len(local)
            for i, (key, _, formula) in zip(local, resolve(tokens[local, slot + start]), strict=True):
                qid = qids[active[i]]
                if key == target[qid][0] and parse_formula(formula) == target[qid][1]:
                    hits.add(qid)
    if hits - compatible:
        raise ValueError("a certified offer lacks its compatible formula prompt")
    return compatible, hits, checked


def summarize(rows: pl.DataFrame) -> dict:
    def tally(frame):
        counts = frame.select(
            pl.len().alias("queries"),
            pl.col("formula_match", "decoded", "writer_hit_48", "writer_hit_16").sum(),
            (pl.col("writer_hit_16") & pl.col("historic_prefix")).sum().alias("historical_prefix_k16"),
            (pl.col("writer_hit_16") & pl.col("acquisition_admit")).sum().alias("acquisition_only_k16"),
            (pl.col("writer_hit_16") & pl.col("historic_prefix") & pl.col("acquisition_admit"))
            .sum().alias("historical_guarded_k16"),
            (pl.col("writer_hit_48") & pl.col("historic_prefix") & pl.col("acquisition_admit"))
            .sum().alias("historical_guarded_k48"),
            pl.col("ranked_rr").mean().alias("ranked_mrr25"),
            (pl.col("ranked_rr") == 1).sum().alias("ranked_first"),
            (pl.col("ranked_rr") > 0).sum().alias("ranked_top25"),
        )
        return counts.to_dicts()[0]

    return {scope: tally(frame) for scope, frame in (
        ("all_c3", rows), ("masked_parent_misses", rows.filter(~pl.col("baseline"))),
        ("masked_parent_hits", rows.filter("baseline")),
    )}


def run(out: Path, scope: usage.Scope) -> None:
    inputs = Inputs()
    labels, raw, acquisition_files = archived_roles(Path("data").resolve(), PANEL, inputs)
    for name in ("ce.npy", "meta.parquet"):
        inputs.bind(raw / name, acquisition_files[name])
    c3 = labels.filter(pl.col("cls") == "C3").select(pl.col("qid", "bag_id").cast(pl.Int64),
                                                   "truth_key", "truth_formula", "spectra")
    decode = _open_json(inputs, RUN / "outer-decode/decode.json", DECODE_SHA)
    issued = _open_json(inputs, RUN / "outer-issue/issue.json", ISSUE_SHA)
    read = _open_json(inputs, RUN / "outer-read/report.json", READ_SHA)
    if not decode["checkpoint"] == issued["checkpoint"] == read["checkpoint"]:
        raise ValueError("decode, issue and late read bind different checkpoints")
    paired = _read_frame(inputs, RUN / "outer-read", read, "w1-paired.parquet").filter(pl.col("cls") == "C3")
    owners = c3.join(paired.drop("cls"), on=["qid", "bag_id"], validate="1:1")
    if owners.height != 739 or paired.height != 739:
        raise ValueError("expected all 739 paired C3 owners")
    router = pl.read_parquet(inputs.bind(ROUTER, ROUTER_SHA), columns=["qid", "spectra", "admit"])
    guard = acquisition_guard(c3, raw).rename({"admit": "acquisition_admit"})
    routed = c3.join(router, on="qid", validate="1:1").join(guard, on="qid", validate="1:1")
    if router.height != 549 or routed.filter(
        (pl.col("spectra") != pl.col("spectra_right")) | (pl.col("admit") != pl.col("acquisition_admit"))
    ).height:
        raise ValueError("historical route overlap differs in physical spectra or admission")
    vocab_path = Path(decode["vocab"])
    vocab = Vocab(tuple(_open_json(inputs, vocab_path, decode["inputs"][str(vocab_path)])["tokens"]))
    offered = owners.filter("writer_hit_48")["qid"].to_list()
    with ProcessPoolExecutor(grant(), mp_context=mp.get_context("forkserver")) as pool:
        resolve = DrawResolver(vocab, pool)
        compatible, hits, checked = raw_hits(inputs, decode, c3, offered, resolve)
    if compatible != set(owners.filter("formula_match")["qid"]):
        raise ValueError("decoded prompt formulas differ from the signed late read")

    oof = _open_json(inputs, RANKER / "manifest.json", OOF_SHA)
    scores = _read_frame(inputs, RANKER, oof, "oof-keys.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    scores = scores.join(c3.select("qid", "truth_key"), on="qid", validate="m:1").sort("qid")
    ids = scores["qid"].to_numpy()
    starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
    rr = grouped_rr(starts, (scores["metric_key"] == scores["truth_key"]).to_numpy(), scores["score"].to_numpy())
    ranks = pl.DataFrame({"qid": ids[starts], "ranked_rr": np.nan_to_num(rr)})
    rows = (
        owners.drop("truth_key", "truth_formula", "spectra")
        .with_columns(pl.col("qid").is_in(sorted(hits)).alias("decoded"),
                      pl.col("qid").is_in(routed["qid"].implode()).alias("historic_prefix"))
        .join(guard, on="qid", validate="1:1").join(ranks, on="qid", how="left", validate="1:1")
        .sort("qid")
    )
    if rows["ranked_rr"].null_count():
        raise ValueError("clean C3 replay is missing ranked owners")
    out.mkdir(parents=True, exist_ok=False)
    rows.write_parquet(out / "owners.parquet")
    report = {
        "format": "casmi-clean-writer-c3-routing-v1", "checkpoint": decode["checkpoint"],
        "inputs": inputs.digests, "source": receipt.file_digest(Path(__file__)),
        "output": receipt.file_digest(out / "owners.parquet"),
        "frontier_extra_draws_checked": checked, "counts": summarize(rows), "usage": scope.report(),
    }
    receipt.write(out / "report.json", report)
    print(json.dumps(report["counts"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    with usage.Scope(whole=True) as scope:
        run(cli.parse_args().out, scope)
