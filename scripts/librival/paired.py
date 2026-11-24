"""Read the matched LIB, masked and conditional LR rankers on identical shortlist rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from refit import ARMS, ro, shortlist_keys

from casmi import usage
from casmi.bench.__main__ import paired_intervals
from casmi.eval.report import COVERAGE_EDGES, coverage_bin
from casmi.metric import grouped_rr
from casmi.receipt import file_digest

PAIRS = (("lr", "lib"), ("masked", "lib"), ("lr", "masked"))
KNOWN = ("in_pubchem", "in_coconut", "in_lotus", "in_library")
# Omni-full changed only its own fit entry point and its docstring while these fits ran.
# The helpers called by librival are identical in these two inputs.
EQUIVALENT_READOUTS = {
    "0b352db394f85a55f714fee34ae657eb9f9344af6d271503066cd48d7e3de094",
    "dc099dbf5802c124f4cdd21851a30cacef32d6f4b3742b822776dbe7e8af84fe",
}


def paired_cells(per: pl.DataFrame) -> dict:
    result = {}
    for cell, block in per.group_by("pool", "cls"):
        label = "/".join(cell)
        result[label] = summarize(block)
        splits = ["top_library", "lr_truth_supported"] if cell[1] == "C1" else ["top_library"]
        if cell == ("pub", "C2"):
            splits.extend(("literature_bin", "literature_tercile"))
        if cell == ("pub", "C3"):
            splits.extend(("coverage", "truth_present"))
        for split in splits:
            for (value,), sub in block.group_by(split):
                result[f"{label}/{split}={value}"] = summarize(sub)
    return dict(sorted(result.items()))


def summarize(block: pl.DataFrame) -> dict:
    d = np.column_stack([(block[a] - block[b]).to_numpy() for a, b in PAIRS])
    ci = paired_intervals(d, np.zeros(len(block), np.int8), draws=2000)
    return {
        "n": len(block),
        "rr": {arm: block[arm].mean() for arm in ARMS},
        "truth_present": int(block["truth_present"].sum()),
        "lr_truth_supported": int(block["lr_truth_supported"].sum()),
        "lr_any_supported": int(block["lr_any_supported"].sum()),
        "deltas": {
            f"{a}-{b}": {
                "mean_ci95": [float(d[:, i].mean()), *map(float, ci[i])],
                "gains": int((d[:, i] > 1e-12).sum()),
                "losses": int((d[:, i] < -1e-12).sum()),
            } for i, (a, b) in enumerate(PAIRS)
        },
    }


def shortlist(bench, evidence: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    cands = pl.read_parquet(ro.S2 / "cands.parquet", columns=["qid", "pc_literature", *KNOWN])
    keys = shortlist_keys(bench, cands)
    qs = bench.queries.with_row_index("qi").select(
        "qid", "query_id", "pool", "cls", "truth_key", pl.col("qi").cast(pl.Int64),
    )
    cands = (cands.with_columns(keys).join(qs.select("qid", "truth_key", "qi"), on="qid",
                                        validate="m:1", maintain_order="left")
             .with_columns(
                 truth=(pl.col("key") == pl.col("truth_key")).fill_null(False),
                 in_library=pl.col("in_library").fill_null(False).any().over("qid", "key"),
                 known=pl.any_horizontal(pl.col(c).fill_null(False) for c in KNOWN).any().over("qid", "key"),
             )
             .join(evidence, on=["qid", "key"], how="left", validate="m:1", maintain_order="left"))
    counts = cands.filter("truth").group_by("qid").agg(truth_lit=pl.col("pc_literature").fill_null(0).max())
    context = ro.read_queries(ro.DATA / "splits/queries.parquet").select("qid", "nn_lib").with_columns(
        coverage=coverage_bin(pl.col("nn_lib")),
    )
    qs = (qs.join(counts, on="qid", how="left", validate="1:1", maintain_order="left")
          .join(context, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
              literature_bin=pl.when(pl.col("truth_lit").is_null()).then(pl.lit("no shortlist truth"))
              .when(pl.col("truth_lit") == 0).then(pl.lit("zero or missing"))
              .when(pl.col("truth_lit") <= 5).then(pl.lit("1–5")).otherwise(pl.lit(">5"))
          ))
    tertiles = qs.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C2") & pl.col("truth_lit").is_not_null()).select(
        "qid", literature_tercile=pl.col("truth_lit").qcut(3, allow_duplicates=True).cast(pl.String)
    )
    return cands, qs.join(tertiles, on="qid", how="left", validate="1:1", maintain_order="left")


def validate_controls(paths: dict[str, Path], lr: Path, lr_fit: Path) -> None:
    """Reject reads that mix fold assignments, fit rows or experimental recipes."""
    common = {}
    for arm, path in paths.items():
        receipt = json.loads((path.parent / "model/contract.json").read_text())["receipt"]
        inputs, config = receipt.pop("inputs"), receipt.pop("config")
        if config.pop("arm") != arm:
            raise ValueError(f"{arm} path contains a different arm")
        config.pop("keep")
        if inputs.pop("continuous_lr", None) != (file_digest(lr) if arm == "lr" else None):
            raise ValueError(f"{arm} fit evidence differs from the reader input")
        if inputs.pop("continuous_lr_fit", None) != (file_digest(lr_fit) if arm == "lr" else None):
            raise ValueError(f"{arm} fit was not bound to the selected guard-filtered evidence")
        if inputs["readout"]["sha256"] in EQUIVALENT_READOUTS:
            inputs["readout"] = "verified equivalent librival helper code"
        # LR arm adds the fit-only scan guard after both controls started.
        for name in ("refit.py", "__mp_main__"):
            receipt["source"].pop(name, None)
        binding = (inputs, config, receipt)
        if common and binding != next(iter(common.values())):
            raise ValueError(f"{arm} differs from the other controls in shared inputs or fit configuration")
        common[arm] = binding


def align_scores(bench, cands: pl.DataFrame, paths: dict[str, Path]) -> pl.DataFrame:
    listed, idx = ro.shortlist_index(bench)
    order = np.argsort(idx)
    columns = []
    for arm, path in paths.items():
        rec = json.loads(path.with_name("scores.json").read_text())
        if rec["arm"] != arm or rec["oof"] != file_digest(path):
            raise ValueError(f"{arm}: raw shortlist score digest differs")
        raw = np.load(path)
        if raw.shape != (len(cands),) or not np.isfinite(raw).all():
            raise ValueError(f"{arm}: raw scores do not cover the full shortlist")
        fused = ro.fuse_q(bench, ro.to_bench(bench, raw, listed, idx))[listed[order]]
        if not np.isfinite(fused).all():
            raise ValueError(f"{arm}: fused scores do not cover the full shortlist")
        columns.extend((pl.Series(f"{arm}_raw", raw), pl.Series(f"{arm}_fused", fused)))
    return cands.with_columns(columns).filter(pl.col("key") != "")


def query_scores(cands: pl.DataFrame, qs: pl.DataFrame, mode: str) -> pl.DataFrame:
    qi = cands["qi"].to_numpy()
    if not cands["qi"].is_sorted():
        raise ValueError("candidate rows are not in query order")
    offsets = np.searchsorted(qi, np.arange(len(qs) + 1))
    nonempty = np.diff(offsets) > 0
    truth = cands["truth"].to_numpy()
    keys = cands["key"].to_numpy()
    reference = f"lib_{mode}"
    support = cands.group_by("qi").agg(
        truth_present=pl.col("truth").any(),
        lr_truth_supported=pl.col("lib_lr").filter("truth").is_not_null().any(),
        lr_any_supported=pl.col("lib_lr").is_not_null().any(),
    )
    rivals = cands.filter(~pl.col("truth")).group_by("qi").agg(
        top_library=pl.col("in_library").filter(pl.col(reference) == pl.col(reference).max()).any()
    )
    result = qs.join(support, on="qi", how="left", maintain_order="left").join(
        rivals, on="qi", how="left", maintain_order="left"
    ).with_columns(pl.col("truth_present", "lr_truth_supported", "lr_any_supported", "top_library").fill_null(False))
    for arm in ARMS:
        rr = np.zeros(len(qs))
        rr[nonempty] = np.nan_to_num(grouped_rr(offsets[:-1][nonempty], truth, cands[f"{arm}_{mode}"].to_numpy(), keys=keys))
        result = result.with_columns(pl.Series(arm, rr))
    return result


def head_evidence(cands: pl.DataFrame, queries: pl.DataFrame) -> dict:
    """Read LR on a fixed library rival, selected using only the incumbent score."""
    rival = (
        cands.filter(~pl.col("truth"))
        .select("qid", "key", "in_library", "lib_lr", "lib_fused")
        .sort(["qid", "lib_fused", "key"], descending=[False, True, False])
        .group_by("qid").first().filter("in_library").select("qid", "lib_lr")
        .join(queries.select("qid", "pool", "cls"), on="qid", validate="1:1")
    )
    truth = (
        cands.filter("truth").group_by("qid").agg(pl.col("lib_lr").max())
        .join(queries.select("qid", "pool", "cls"), on="qid", validate="1:1")
    )
    result = {}
    for name, table in (("incumbent_best_library_rival", rival), ("c1_truth", truth.filter(pl.col("cls") == "C1"))):
        stats = {}
        for (pool, cls), cell in table.group_by("pool", "cls"):
            llr = cell["lib_lr"].drop_nulls()
            stats[f"{pool}/{cls}"] = {
                "total": len(cell), "supported": len(llr), "median_log_lr": llr.median(),
                "above_one": int((llr > 0).sum()), "above_ten": int((llr > np.log(10)).sum()),
            }
        result[name] = stats
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="parent of arm outputs")
    parser.add_argument("--lr", type=Path, required=True)
    parser.add_argument("--lr-fit", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope(whole=True) as usage_scope:
        bench = ro.bench()
        cands, qs = shortlist(bench, pl.read_parquet(args.lr))
        paths = {arm: args.run / arm / "oof.npy" for arm in ARMS}
        validate_controls(paths, args.lr, args.lr_fit)
        cands = align_scores(bench, cands, paths)
        reports = {}
        reads = []
        for scope, rows in (("all", cands), ("known", cands.filter("known"))):
            reports[scope] = {}
            for mode in ("fused", "raw"):
                per = query_scores(rows, qs, mode)
                reports[scope][mode] = paired_cells(per)
                reads.append(per.with_columns(scope=pl.lit(scope), mode=pl.lit(mode)))
        c1 = {pool: reports["all"]["fused"][f"{pool}/C1"]["deltas"]["lr-lib"]["mean_ci95"] for pool in ("np", "pub")}
        decision = all(mean >= -1e-12 and low >= -0.015 for mean, low, _ in c1.values())
        pl.concat(reads).write_parquet(args.run / "paired_queries.parquet")
        result = {"results": reports, "coverage_cutoffs": COVERAGE_EDGES, "c1_gate_passed": decision,
                  "head_evidence": head_evidence(cands, qs),
                  "inputs": {str(p): file_digest(p) for p in
                             (*paths.values(), *(p.parent / "model/contract.json" for p in paths.values()),
                              args.lr, args.lr_fit, Path(__file__))}}
    result["usage"] = usage_scope.report()
    result["process"] = usage.process()
    (args.run / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"c1_gate_passed": decision, "c1_deltas": c1, "usage": result["usage"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
