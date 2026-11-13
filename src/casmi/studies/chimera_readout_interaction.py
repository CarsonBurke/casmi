"""Joint paired interaction of readout restoration and conditional pool/refitting.

This is a signed contrast of four saved OOF reciprocal ranks, not a ranker's
reciprocal rank and not an intrinsic or causal readout effect. No models run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies import chimera_evaluate as core
from casmi.studies import chimera_iteration2_report as sidecar
from casmi.studies.poe import FOLDS, QUERIES, readout
from casmi.studies.refactor_eval import query_table

NBOOT = 2000
SCOPE = ("conditional four-fit readout-by-pool/refit interaction on the original OOF queries; "
         "signed reciprocal-rank contrast, not a new ranker's MRR or a pure causal readout effect")


def interaction(restored_t, restored_c, no_t, no_c) -> np.ndarray:
    arrays = [np.asarray(x, dtype=np.float64) for x in (restored_t, restored_c, no_t, no_c)]
    if (any(x.ndim != 1 or x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays)
            or any(((x < 0) | (x > 1)).any() for x in arrays)):
        raise ValueError("four aligned finite OOF reciprocal-rank vectors in [0,1] are required")
    return (arrays[0] - arrays[1]) - (arrays[2] - arrays[3])


def contrast_summary(result: dict) -> dict:
    """Do not expose the signed contrast as the readout function's MRR fields."""
    return {"delta": result["delta"], "delta_ci90": result["delta_ci90"],
            "p_gt0": result["p_gt0"]}


def joint_readout(q: pl.DataFrame, delta: np.ndarray) -> dict:
    if delta.shape != (q.height,) or not np.isfinite(delta).all():
        raise ValueError("interaction vector does not match the original query order")
    # Resampling the per-query four-way contrast uses the SAME sampled query for
    # every operand. Independent boots or subtraction of CI endpoints lose this covariance.
    result = readout(q, delta, np.zeros_like(delta), nboot=NBOOT)
    cells = {}
    for cell in sorted((q["pool"] + "/" + q["cls"]).unique()):
        mask = ((q["pool"] + "/" + q["cls"]) == cell).to_numpy()
        qc = q.filter(mask)
        mass = float(qc["wh"].sum())
        statistic = "within-cell headline-weighted signed RR contrast"
        if mass > 0:
            qc = qc.with_columns(wh=pl.col("wh") / mass)
        else:
            qc = qc.with_columns(wh=pl.lit(1.0 / qc.height))
            statistic = "unweighted signed RR contrast; zero headline/LB weight"
        cr = readout(qc, delta[mask], np.zeros(mask.sum()), nboot=NBOOT, lb=False)
        cells[cell] = {"n": int(mask.sum()), "headline_mass": mass, "statistic": statistic,
                       "headline_contribution": float(q.filter(mask)["wh"].to_numpy() @ delta[mask]),
                       **contrast_summary(cr)}
    return {"statistic": "signed four-fit interaction in reciprocal-rank units", "nboot": NBOOT,
            "bootstrap": "joint query resampling within (pool, class), same sampled index in all four operands",
            "headline": contrast_summary(result), "lb_mix": contrast_summary(result["lb_mix"]),
            "cells": cells, "changed_queries": result["changed_queries"],
            "delta_vector_sha256": hashlib.sha256(delta.tobytes()).hexdigest()}


def load_ranks(report_path: Path, report: dict, restored: bool, protocol: str, q: pl.DataFrame) -> dict:
    ranks = {}
    for arm in ("control", "treatment"):
        tag = core.fit_tag(arm, protocol, restored)
        receipt_path = report_path.parent / f"{tag}_paired.json"
        oof = report_path.parent / f"{tag}_oof_0.03.npy"
        if report["bindings"].get(str(receipt_path.resolve())) != sidecar.digest(receipt_path):
            raise ValueError("core report must bind each exact four-way fit receipt")
        receipt = json.loads(receipt_path.read_text())
        if (receipt["arm"], receipt["protocol"], receipt["restored_readout"]) != (arm, protocol, restored):
            raise ValueError("fit arm/protocol/readout identity mismatch")
        if receipt["outputs"].get(str(oof.resolve())) != sidecar.digest(oof):
            raise ValueError("fit does not bind its expected saved OOF array")
        if any(receipt["bindings"].get(str(p.resolve())) != sidecar.digest(p) for p in (QUERIES, FOLDS)):
            raise ValueError("fit query weights/folds differ from the original query order")
        ranks[arm] = np.load(oof, allow_pickle=False)
        if ranks[arm].shape != (q.height,):
            raise ValueError("saved ranks do not match the global query population")
    return ranks


def build(restored_path: Path, no_path: Path) -> dict:
    reports = {True: sidecar.core_report(restored_path), False: sidecar.core_report(no_path)}
    if any(record.get("restored_readout") is not mode for mode, record in reports.items()):
        raise ValueError("both original restored and no-readout reports are required")
    q = query_table()
    if not q["qid"].is_sorted() or q["qid"].n_unique() != q.height:
        raise ValueError("original sorted query order must be unique")
    output = {"scope": SCOPE, "formula": "(RR_restored_t - RR_restored_c) - (RR_no_readout_t - RR_no_readout_c)",
              "queries": q.height, "qid_sha256": hashlib.sha256(q["qid"].to_numpy().tobytes()).hexdigest(),
              "interpretation": ("Change in the conditional expanded-pool/refit increment when restoring readout. "
                                 "Four-way pairing retains all cross-fit covariance; existing new-only neural-producer "
                                 "shift and non-nested policy selection prevent pure generator/readout causal attribution."),
              "limitations": ["Intervals condition on these selected eight fitted OOF arms; they do not resample training.",
                              "Positive interaction does not establish either total endpoint beats its frozen reference.",
                              "Zero-weight cells are reported separately as unweighted contrasts, not leaderboard gains."],
              "protocols": {}, "bindings": sidecar.bind((restored_path, no_path, QUERIES, FOLDS, Path(__file__),
                  Path(core.__file__), Path(sidecar.__file__), Path(readout.__code__.co_filename),
                  Path(query_table.__code__.co_filename)))}
    for protocol in ("full", "route_free"):
        restored = load_ranks(restored_path, reports[True], True, protocol, q)
        no = load_ranks(no_path, reports[False], False, protocol, q)
        delta = interaction(restored["treatment"], restored["control"], no["treatment"], no["control"])
        item = joint_readout(q, delta)
        item["component_matched_increments"] = {
            "restored": reports[True]["protocols"][protocol]["generator_increment"],
            "no_readout": reports[False]["protocols"][protocol]["generator_increment"]}
        expected = (item["component_matched_increments"]["restored"]["delta"]
                    - item["component_matched_increments"]["no_readout"]["delta"])
        if not np.isclose(item["headline"]["delta"], expected, rtol=0, atol=1e-12):
            raise ValueError("saved-array contrast differs from the bound core report increments")
        expected_lb = (item["component_matched_increments"]["restored"]["lb_mix"]["delta"]
                       - item["component_matched_increments"]["no_readout"]["lb_mix"]["delta"])
        if not np.isclose(item["lb_mix"]["delta"], expected_lb, rtol=0, atol=1e-12):
            raise ValueError("saved-array LB contrast differs from the bound core report increments")
        output["protocols"][protocol] = item
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--restored", type=Path, default=sidecar.STAGE2 / "stage2_readout_report.json")
    ap.add_argument("--no-readout", type=Path, default=sidecar.STAGE2 / "stage2_report.json")
    ap.add_argument("--out", type=Path, default=sidecar.STAGE2 / "readout_pool_interaction.json")
    args = ap.parse_args()
    sidecar.protect_sources(args.out, (args.restored, args.no_readout, Path(__file__)))
    result = build(args.restored, args.no_readout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps({p: {k: v[k] for k in ("headline", "lb_mix")} for p, v in result["protocols"].items()}))


if __name__ == "__main__":
    main()
