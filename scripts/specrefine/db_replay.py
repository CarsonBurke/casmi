"""Score v2 on frozen DB rows and replay the production surprisal router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.c3_s2_router import s2_router_scores
from casmi.aligned.specrefine.admission import ANALOG, CHECKPOINT, PACK, WRITER
from casmi.aligned.specrefine.eval import paired_difference
from casmi.isoformer.c3_router import acquisition_guard, request_table
from casmi.metric import grouped_rr

TMP = Path("data/tmp")
FRONTIER = TMP / "lead_ideas_20261126"
SFT = WRITER / "eval/analog_v5_24k/panels/analog_mixed"
E2E = TMP / "e2e_v10_2_20261127/eval"
NP_STORE = Path("data/bench/np-series/input-v1/input/spectra_store")
W1_STORE = Path("data/corpus/spectra_store")
NP_CANDIDATES = TMP / "writer_lossless_20261123/cands/np500_db"
PANELS = ("w1", "np500-k128")
RUN = TMP / "specrefine_rl_20261127/v2/grpo"
KEY = ["qid", "ik14"]


def frozen_panel(panel):
    bag = FRONTIER / f"frontier_{panel}_bags.parquet"
    rows = FRONTIER / f"frontier_{panel}_rows.parquet"
    e2e = E2E / f"{panel}.parquet"
    sft = SFT / ("w1_all_q.parquet" if panel == "w1" else "np500_db.parquet")
    scope = pl.read_parquet(bag)
    if panel == "w1":
        scope = scope.filter("guarded")
        scope = scope.with_columns(disjoint=~pl.col("any_candidate_identity_donor"))
        archived = pl.scan_parquet(sft).select(*KEY, writer_v5="q")
    else:
        scope = scope.with_columns(disjoint=pl.lit(True))
        archived = pl.scan_parquet(sft).select(*KEY, writer_v5="writer_canon", pmi_sft="writer_pmi")
    keep = scope.select("bag_id")
    locked = (
        pl.scan_parquet(rows).select("bag_id", *KEY, "key", "is_true", writer="writer_analog_mixed")
        .join(keep.lazy(), on="bag_id", how="semi")
        .join(archived, on=KEY, how="left", validate="m:1")
        .join(pl.scan_parquet(e2e).group_by("bag_id").agg(e2e_p_absent=pl.col("p_absent").first()),
              on="bag_id", how="left", validate="m:1")
        .sort("qid", "ik14").collect()
    )
    if (
        locked.select(KEY).is_duplicated().any()
        or locked["writer_v5"].is_finite().sum() < 0.99 * len(locked)
        or locked["e2e_p_absent"].is_finite().sum() < 0.99 * len(locked)
    ):
        raise ValueError(f"{panel} frozen candidates or score channels are not aligned")
    return scope, locked, {"bags": bag, "frontier": rows, "e2e": e2e, "sft": sft}


def scoring_inputs(inputs, run, panel):
    analog = "eval" if panel == "w1" else "np500"
    return inputs | {"checkpoint": run / "best.pt", "sft_checkpoint": CHECKPOINT,
                     "analog_rows": ANALOG / "eval_analogs" / f"{analog}.parquet"}


def score(out, run, panels):
    import torch

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import CANDS, Candidates, ListReader, _cuda, plan
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from scripts.aligned.score_analog_panels import _bounds, _external_acquired, _make_analogs_arg

    pack, bank = WriterPack(PACK), AnalogStore(ANALOG)
    model, state, device = _cuda(run)
    if state.get("spec_refine_settings", {}).get("reward") != "v2":
        raise ValueError("the DB replay is for the frozen v2 checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, torch.inference_mode():
        for panel in panels:
            bags, rows, inputs = frozen_panel(panel)
            bounds = _bounds(rows["qid"].to_numpy())
            qids = rows["qid"].to_numpy()[bounds[:-1]]
            if panel == "w1":
                source, where, analog = pack, CANDS["w1_all"], "eval"
                w1 = read_queries(SPLIT_QUERIES).select("qid", "mol_id")
                physical = (pack.queries.filter(set="eval").select("mol_id", pack_qid="qid", scans="spectra")
                            .join(w1, on="mol_id", validate="1:1"))
                by_q = {q: (p, s) for q, p, s in physical.select("qid", "pack_qid", "scans").iter_rows()}
                spectra = [np.asarray(by_q[q][1], dtype=np.int64) for q in qids]
                pack_qids = [by_q[q][0] for q in qids]
            else:
                where, analog = NP_CANDIDATES, "np500"
                by_q = dict(bags.select("qid", "spectra").iter_rows())
                raw = [np.asarray(by_q[q], np.int64) for q in qids]
                source, spectra = _external_acquired(SpectrumStore(NP_STORE), raw, pack.vocab, peaks=model.config.peaks)
                pack_qids = qids.tolist()
            store = Candidates(where)
            cand = store.rows(rows["ik14"])
            analogs = _make_analogs_arg("analog_mixed", bank, pack, analog, pack_qids, ANALOG)
            pool = torch.cuda.graph_pool_handle()
            reader = ListReader(model, device, lambda pool=pool: pool, prior=(panel != "w1"))
            result = reader.read(
                plan(source, model.config, store, cand, bounds, spectra, store.formula[cand], random=False,
                     analogs=analogs),
                log=lambda x, panel=panel: print(f"{panel}: {x}", flush=True),
            )
            values = rows.with_columns(writer_v2=pl.Series(result["writer_canon"]).fill_nan(None))
            if panel != "w1":
                values = values.with_columns(pmi_v2=pl.Series(result["writer_pmi"]).fill_nan(None))
            file = out / f"{panel}.parquet"
            values.write_parquet(file)
            inputs = scoring_inputs(inputs, run, panel)
            receipt.write(out / f"{panel}.json", receipt.receipt(inputs, {"panel": panel}) | {
                "output": receipt.file_digest(file),
            })
        print(json.dumps({"scope": scope.report(), "vram_gib": torch.cuda.max_memory_reserved() / 2**30}), flush=True)


def rank_pairs(rows, left, right, ids, *, nll=True):
    ids = ids.sort()
    rows = rows.filter(pl.col("qid").is_in(ids.implode()))
    # Retain partial bags, using the same jointly scored candidate support for paired NLL and ranking.
    common = rows.filter(pl.col(left).is_finite() & pl.col(right).is_finite()).sort("qid", "ik14")
    qid = common["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    keys, truth = common["key"].to_list(), common["is_true"].to_numpy()
    rr = np.zeros((2, len(ids)))
    positions = np.searchsorted(ids.to_numpy(), qid[starts])
    for i, col in enumerate((left, right)):
        rr[i, positions] = np.nan_to_num(grouped_rr(starts, truth, common[col].to_numpy(), keys=keys))
    rng = np.random.default_rng(0)
    summary = {"queries": len(ids), "joint_scored_rows": len(common), "candidate_mrr": paired_difference(*rr, rng)}
    if not nll:
        return summary
    per_q = common.group_by("qid").agg(
        (-pl.col(left).mean()).alias("sft"),
        (-pl.col(right).mean()).alias("v2"),
        (-pl.col(left).filter("is_true").max()).alias("truth_sft"),
        (-pl.col(right).filter("is_true").max()).alias("truth_v2"),
    )
    truths = per_q.drop_nulls(["truth_sft", "truth_v2"])
    return {
        **summary,
        "mean_candidate_nll": paired_difference(per_q["sft"], per_q["v2"], rng),
        "truth_nll": paired_difference(truths["truth_sft"], truths["truth_v2"], rng),
        "truth_nll_queries": len(truths),
    }


def read(out, run):
    report = {}
    for panel in PANELS:
        bags, expected, inputs = frozen_panel(panel)
        path = out / f"{panel}.parquet"
        manifest = json.loads(path.with_suffix(".json").read_text())
        inputs = scoring_inputs(inputs, run, panel)
        if (receipt.file_digest(path) != manifest["output"]
                or {k: receipt.file_digest(p) for k, p in inputs.items()} != manifest["inputs"]):
            raise ValueError(f"{panel} scored rows or their inputs changed")
        rows = pl.read_parquet(path)
        if not rows.select(KEY).equals(expected.select(KEY)):
            raise ValueError(f"{panel} scored candidate identity changed")
        queries = bags.select("qid", "spectra")
        scans = W1_STORE if panel == "w1" else NP_STORE
        guard = acquisition_guard(queries, scans)
        absent = set(bags.filter(~pl.col("bag_has_truth"))["qid"].to_list())
        disjoint_absent = set(bags.filter(~pl.col("bag_has_truth") & pl.col("disjoint"))["qid"].to_list())
        parent_absent = set()
        if panel == "w1":
            parent_absent = set(pl.read_parquet(FRONTIER / "error_budget_w1.parquet",
                                                columns=["qid", "full_loss_parent_absent"])
                                .filter(pl.col("full_loss_parent_absent") > 0)["qid"].to_list())
        report[panel] = {
            "writer": {"all": rank_pairs(rows, "writer_v5", "writer_v2", bags["qid"])},
            "scope": "W1 guarded K128" if panel == "w1" else "fixed same-formula NP500 shortlist diagnostic",
        }
        if panel == "w1":
            report[panel]["writer"]["disjoint"] = rank_pairs(rows, "writer_v5", "writer_v2",
                                                            bags.filter("disjoint")["qid"])
        for label, spectra in (("physical_mass", scans), ("constant_mass", None)):
            options = [s2_router_scores(rows, queries, spectra, v5_col=c) for c in ("writer_v5", "writer_v2")]
            requested = [request_table(route, queries, guard) for route in options]
            sft, v2 = options
            scored = sft.select(
                "qid", "mass", sft=pl.col("p_absent"), sft_surprisal=-pl.col("v5_top1") / pl.col("mass"),
            ).join(
                v2.select("qid", v2=pl.col("p_absent"), v2_surprisal=-pl.col("v5_top1") / pl.col("mass")),
                on="qid", validate="1:1",
            )
            a, b = [set(df["qid"].to_list()) for df in requested]
            paired = scored.filter(pl.col("sft_surprisal").is_finite() & pl.col("v2_surprisal").is_finite())
            report[panel][label] = {
                "queries": len(queries), "requests_sft": len(a), "requests_v2": len(b), "common": len(a & b),
                "mass_min": scored["mass"].min(), "mass_max": scored["mass"].max(),
                "mass_not_default": int((scored["mass"] != 300).sum()),
                "shortlist_absent_queries": len(absent), "disjoint_shortlist_absent_queries": len(disjoint_absent),
                "shortlist_absent_requests_sft": len(a & absent), "shortlist_absent_requests_v2": len(b & absent),
                "disjoint_absent_requests_sft": len(a & disjoint_absent),
                "disjoint_absent_requests_v2": len(b & disjoint_absent),
                "spearman": scored.select(pl.corr("sft", "v2", method="spearman")).item(),
                "mean_per_Da_surprisal": paired_difference(paired["sft_surprisal"], paired["v2_surprisal"],
                                                          np.random.default_rng(0)),
            }
            if panel == "w1":
                report[panel][label] |= {"parent_absent_requests_sft": len(a & parent_absent),
                                         "parent_absent_requests_v2": len(b & parent_absent)}
            if label == "physical_mass":
                scored.with_columns(request_sft=pl.col("qid").is_in(list(a)),
                                    request_v2=pl.col("qid").is_in(list(b))).write_parquet(out / f"{panel}_queries.parquet")
        if panel != "w1":
            report[panel]["writer"]["pmi"] = rank_pairs(rows, "pmi_sft", "pmi_v2", bags["qid"], nll=False)
    receipt.write(out / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("score", "read"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    ap.add_argument("--run", type=Path, default=RUN)
    args = ap.parse_args()
    if args.stage == "score":
        score(args.out, args.run, args.panels)
    else:
        read(args.out, args.run)


if __name__ == "__main__":
    main()
