"""Score the full frozen four-reader W1 no-RAG route under the local FP16 proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.isoformer.c3_router import BACKBONE_SHA, MODEL_SHA, acquisition_guard, request_table
from scripts.editsearch.c3_w1_gate_replay import _baseline

DATA = Path("data")
TMP = DATA / "tmp"
C3 = TMP / "c3_open_20261126"
SPECTRA = DATA / "corpus/spectra_store"
HEAD = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BACKBONE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")
TABLE = TMP / "iso_unified_20261124/w1-packed"
KEY = ("qid", "ik14")
CUT = 550


def _require(path: Path, binding: dict) -> Path:
    if receipt.file_digest(path) != binding:
        raise ValueError(f"changed full-router input: {path.name}")
    return path


def prepare(out: Path) -> dict:
    """Seal the same parent rows, acquisitions and head as the archived gate."""
    out.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        bags, control, old, p, paths = _baseline(DATA)
        q = bags.select("qid", "spectra").sort("qid")
        offered = control.filter("ok").sort("qid", "rank").select(*KEY)
        offered_order = old.select(*KEY).sort(*KEY)
        if len(q) != 2750 or len(offered) != 351632 or not offered.sort(*KEY).equals(offered_order):
            raise ValueError("registered four-reader roster or ordered physical acquisitions changed")
        if not q.equals(pl.read_parquet(TABLE / "queries.parquet").select("qid", "spectra").sort("qid")):
            raise ValueError("the counted pack uses a different acquisition roster")
        if receipt.file_digest(TABLE / "build.json") != receipt.file_digest(paths["baseline_build"]):
            raise ValueError("the full profile did not use the original counted pack")
        guard = acquisition_guard(q, SPECTRA)
        for name, frame in (("queries", q), ("slate", offered), ("guard", guard), ("old-probabilities", p)):
            frame.write_parquet(out / f"{name}.parquet")
    cfg = {"n_bags": len(q), "n_drawings": len(offered), "digest_model": MODEL_SHA,
           "digest_backbone": BACKBONE_SHA, "scope": scope.report()}
    proof = receipt.receipt(paths | {"count": TABLE / "count.json", "code": Path(__file__)}, cfg)
    proof["outputs"] = {f.name: receipt.file_digest(f) for f in sorted(out.glob("*.parquet"))}
    receipt.write(out / "prepare.json", proof)
    print(cfg, flush=True)
    return cfg


def score(out: Path) -> dict:
    """Run the optional C3 head on frozen, label-blind, exact W1 coordinates."""
    import torch

    from casmi.isoformer import model as architecture
    from casmi.isoformer.c3_router import probabilities
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.serve import score_packed

    admission = out / "prepare.json"
    before = json.loads(admission.read_text())
    required = before["inputs"]
    for path, name in ((HEAD, "checkpoint"), (BACKBONE, "backbone"), (TABLE / "count.json", "count"),
                       (TABLE / "build.json", "baseline_build"), (TABLE / "queries.parquet", "physical_queries")):
        _require(path, required[name])
    if required["checkpoint"]["sha256"] != MODEL_SHA or required["backbone"]["sha256"] != BACKBONE_SHA:
        raise ValueError("no-RAG C3 model pair changed")
    plan = _require(out / "slate.parquet", before["outputs"]["slate.parquet"])
    q = pl.read_parquet(_require(out / "queries.parquet", before["outputs"]["queries.parquet"]))
    guard = pl.read_parquet(_require(out / "guard.parquet", before["outputs"]["guard.parquet"]))
    configure_fp16()
    architecture._can_flex = lambda _: False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    architecture.IsoFormer.compile_hot_blocks = lambda _: None
    device_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 13.5 * 2**30 / device_bytes))
    scored = out / "full-scores-fp16.parquet"
    with usage.Scope() as scope:
        report = score_packed(HEAD, TABLE, scored, slate=plan, backbone=BACKBONE, workers=2,
                              backbone_sha=BACKBONE_SHA, max_units=1, compile_iso=False)
        p = probabilities(pl.read_parquet(scored, columns=["qid", "score", "z_absent"]))
        expected = q.filter(pl.col("spectra").list.len() > 0).select("qid")
        if len(p) != 2749 or not p.select("qid").sort("qid").equals(expected.sort("qid")):
            raise ValueError("served probability coverage differs from the exact readable W1 roster")
        route = request_table(p, q, guard)
    p.write_parquet(out / "probabilities-fp16.parquet")
    route.write_parquet(out / "guarded-requests-fp16.parquet")
    summary = report | {"scoped": scope.report(), "guarded_requests": len(route)}
    proof = receipt.receipt({"prepare": admission, "head": HEAD, "backbone": BACKBONE,
                             "table": TABLE / "build.json", "count": TABLE / "count.json",
                             "code": Path(__file__)}, summary)
    proof["outputs"] = {f: receipt.file_digest(out / f) for f in (
        scored.name, "probabilities-fp16.parquet", "guarded-requests-fp16.parquet",
    )}
    receipt.write(out / "score.json", proof)
    print(summary, flush=True)
    return summary


def _top(prob: pl.DataFrame) -> pl.DataFrame:
    return prob.filter(pl.col("p_absent").is_finite()).sort(
        ["p_absent", "qid"], descending=[True, False],
    ).head(CUT)


def _overlap(previous: pl.DataFrame, current: pl.DataFrame) -> dict:
    left = previous.select("qid")
    right = current.select("qid")
    keep = left.join(right, on="qid", how="semi").height
    return {"old": len(left), "new": len(right), "overlap": keep,
            "dropped": len(left)-keep, "added": len(right)-keep}


def _pack_support(old: pl.DataFrame, new: pl.DataFrame, out: Path) -> dict:
    """Read outcome evidence only after the route is frozen. Never use labels in the producer."""
    cb = C3 / "issuance/full-read/blind-per-query.parquet"
    s = C3 / "oof_verify/writer-multi-guarded.parquet"
    table = (
        pl.read_parquet(cb, columns=["qid", "parent_hit", "reached", "legacy_2q", "pool", "cls",
                                    "any_candidate_identity_donor"])
        .join(pl.read_parquet(s).rename({"score": "issued_rr"}), on="qid", validate="1:1")
        .join(old.select("qid", old=pl.lit(True)), on="qid", how="left", validate="1:1")
        .join(new.select("qid", new=pl.lit(True)), on="qid", how="left", validate="1:1")
        .with_columns(pl.col("old", "new").fill_null(False))
        .with_columns(
            delta=pl.col("issued_rr") - pl.col("legacy_2q"),
            kept=pl.col("old") & pl.col("new"),
            added=~pl.col("old") & pl.col("new"),
        )
    )
    if len(table) != 2736 or abs(float(table["issued_rr"].mean()) - .6903527) >= 1e-7:
        raise ValueError("frozen issued policy no longer verifies the registered strict comparator")
    table.write_parquet(out / "support-per-query.parquet")
    scopes = {"strict": table, "disjoint": table.filter(~pl.col("any_candidate_identity_donor"))}
    for label in ("C1", "C2", "C3"):
        scopes[label] = table.filter(pl.col("cls") == label)
    results = {}
    for name, f in scopes.items():
        parent_miss = f.filter(~pl.col("parent_hit"))
        shared = f.filter("kept")
        new_only = f.filter("added")
        late_candidates = new_only.filter(~pl.col("parent_hit"))
        old_rr = float(f["issued_rr"].mean())
        base_rr = float(f["legacy_2q"].mean())
        rw_rr = base_rr + float(shared["delta"].sum()) / len(f)
        results[name] = {"bags": len(f), "legacy_rr": base_rr, "frozen_issued_rr": old_rr,
                         "keep_old_actions_new_guard_only_rr": rw_rr,
                         "oracle_upper_if_added_lack_parent_hit": rw_rr + len(late_candidates) / len(f),
                         "old_guarded_parent_misses": parent_miss["old"].sum(),
                         "new_guarded_parent_misses": parent_miss["new"].sum(),
                         "added_guarded_parent_misses": len(late_candidates),
                         "dropped_known_proposal_truth_support": f.filter(pl.col("old") & ~pl.col("new"))["reached"].sum(),
                         "known_truth_issues_kept": shared.select((pl.col("delta") > 0).sum()).item(),
                         "known_truth_issues_dropped": f.filter(~pl.col("new")).select((pl.col("delta") > 0).sum()).item()}
    return results, {"late_base": cb, "late_issued": s}


def analyze(out: Path) -> dict:
    preparation, scored = (json.loads((out / f).read_text()) for f in ("prepare.json", "score.json"))
    old = pl.read_parquet(_require(out / "old-probabilities.parquet", preparation["outputs"]["old-probabilities.parquet"]))
    old = old.filter(pl.col("p_absent").is_finite())
    new = pl.read_parquet(_require(out / "probabilities-fp16.parquet", scored["outputs"]["probabilities-fp16.parquet"]))
    q = pl.read_parquet(_require(out / "queries.parquet", preparation["outputs"]["queries.parquet"]))
    guard = pl.read_parquet(_require(out / "guard.parquet", preparation["outputs"]["guard.parquet"]))
    new_guarded = pl.read_parquet(_require(out / "guarded-requests-fp16.parquet",
                                          scored["outputs"]["guarded-requests-fp16.parquet"]))
    old_guarded = request_table(old, q, guard)
    joined = old.join(new, on="qid", validate="1:1", suffix="_fp16")
    if len(joined) != len(old) or len(joined) != len(new):
        raise ValueError("unequal probability coverage before route analysis")
    actual = joined.select(
        spearman=pl.corr("p_absent", "p_absent_fp16", method="spearman"),
        max_abs=(pl.col("p_absent") - pl.col("p_absent_fp16")).abs().max(),
        mean_abs=(pl.col("p_absent") - pl.col("p_absent_fp16")).abs().mean(),
    ).row(0, named=True)
    old_top, new_top = map(_top, (old, new))
    support, late_paths = _pack_support(old_guarded, new_guarded, out)
    results = {"probability": actual, "raw": _overlap(old_top, new_top),
               "safe": _overlap(old_guarded, new_guarded),
               "cutoffs": {"old": old_top["p_absent"][-1], "fp16": new_top["p_absent"][-1]},
               "support": support}
    proof = receipt.receipt({"prepare": out / "prepare.json", "score": out / "score.json",
                             "code": Path(__file__)} | late_paths, results)
    proof["outputs"] = {"support-per-query.parquet": receipt.file_digest(out / "support-per-query.parquet")}
    receipt.write(out / "full-route-shift.json", proof)
    print(results, flush=True)
    return results


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "score", "analyze"))
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    {"prepare": prepare, "score": score, "analyze": analyze}[args.phase](args.out)


if __name__ == "__main__":
    main()
