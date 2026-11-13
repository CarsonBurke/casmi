"""Expanded MAIN chimera pool scored with literal fitted control statistics/theta.

This removes refitting from a conditional pool/context contrast; new-only
evidence-producer shift and historical selection dependencies remain. Queue
each of the four configurations through mlq; no optimizer is called.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.rank import as_non_np
from casmi.studies import poe
from casmi.studies.chimera_evaluate import OUT, artifacts, bindings, fit_tag, ranking_cohorts, verify_bindings
from casmi.studies.poe_score_replay import assert_rr_exact, candidate_rr, train_stats
from casmi.studies.refactor_eval import BASE, paired, query_table

KEYS = ["qid", "ik14"]


def prove_non_c3_rows(control: pl.DataFrame, treatment: pl.DataFrame, q: pl.DataFrame) -> None:
    """Reject changed old rows or added non-C3 rows, even if their ranks would agree."""
    for table in (control, treatment):
        if table.select(KEYS).is_duplicated().any() or any(table[c].null_count() for c in KEYS):
            raise ValueError("candidate keys must be complete and unique")
        if not table["qid"].unique().sort().equals(q["qid"]):
            raise ValueError("candidate and query coverage differ")
    if control.select(KEYS).join(treatment.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("expanded pool removed an original candidate")
    non_c3 = q.filter(pl.col("cls") != "C3")["qid"]
    left = control.filter(pl.col("qid").is_in(non_c3.implode())).sort(KEYS)
    right = treatment.filter(pl.col("qid").is_in(non_c3.implode())).sort(KEYS)
    if not left.equals(right):
        raise ValueError("expanded pool changed non-C3 rows/context")


def fold_scores(asis: pl.DataFrame, cleared: pl.DataFrame, rows: np.ndarray,
                cont: list[str], flags: list[str], stats: dict, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = poe.Design(asis.filter(rows), cont, flags, stats)
    c = poe.Design(cleared.filter(rows), cont, flags, stats)
    if theta.shape != (a.n_params,) or not np.isfinite(theta).all():
        raise ValueError("invalid control theta")
    local = np.arange(int(rows.sum()))
    truth_rows = np.flatnonzero(asis["is_true"].to_numpy()[rows])
    s = poe.score_rows(theta, a.idx, a.frac, a.flags, local, a.flag_off)
    sc = s.copy()
    sc[truth_rows] = poe.score_rows(theta, c.idx, c.frac, c.flags, truth_rows, c.flag_off)
    return s, sc


def frozen_replay(control: pl.DataFrame, control_clear: pl.DataFrame,
                  treatment: pl.DataFrame, treatment_clear: pl.DataFrame, q: pl.DataFrame,
                  cont: list[str], flags: list[str], theta_for_fold,
                  expected_control_rr: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Training statistics are computed only from control rows, never expanded rows."""
    qids, folds, weights = q["qid"].to_numpy(), q["fold"].to_numpy(), q["wh"].to_numpy()
    cid, tid = control["qid"].to_numpy(), treatment["qid"].to_numpy()
    cs, csc = np.empty(control.height), np.empty(control.height)
    cached = []
    for k in range(5):
        stats = train_stats(control, cont, np.isin(cid, qids[(folds != k) & (weights > 0)]))
        theta = theta_for_fold(k)
        held = np.isin(cid, qids[folds == k])
        cs[held], csc[held] = fold_scores(control, control_clear, held, cont, flags, stats, theta)
        cached.append((stats, theta))
    control_rr = candidate_rr(cid, control["is_true"].to_numpy(), qids, cs, csc)
    assert_rr_exact(control_rr, expected_control_rr)  # Gate before any treatment score.
    ts, tsc = np.empty(treatment.height), np.empty(treatment.height)
    for k, (stats, theta) in enumerate(cached):
        held = np.isin(tid, qids[folds == k])
        ts[held], tsc[held] = fold_scores(treatment, treatment_clear, held, cont, flags, stats, theta)
        print(f"frozen-control scored treatment fold {k}", flush=True)
    if not all(np.isfinite(x).all() for x in (cs, csc, ts, tsc)):
        raise ValueError("incomplete or nonfinite scores")
    treatment_rr = candidate_rr(tid, treatment["is_true"].to_numpy(), qids, ts, tsc)
    non_c3 = (q["cls"] != "C3").to_numpy()
    assert_rr_exact(treatment_rr[non_c3], control_rr[non_c3])
    return control_rr, treatment_rr, [{"fold": k, "stats": stats} for k, (stats, _) in enumerate(cached)]


def feature_views(table: pl.DataFrame, meta: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    if meta.get("extra"):
        raise ValueError("MAIN control replay expects no extra feature tables")
    evidence = [name for name in poe.EVIDENCE if not meta.get("only") or name in meta["only"]]
    names = ["qid", "is_true", *meta["continuous"], *meta["flags"]]
    return (poe.features(table, evidence).select(names),
            poe.features(as_non_np(table), evidence).select(names))


def run(directory: Path, out: Path, protocol: str, restored: bool) -> dict:
    started = time.perf_counter()
    names = artifacts(restored)
    preparation_path = directory / names["preparation"]
    prep = json.loads(preparation_path.read_text())
    if prep["restored_readout"] != restored:
        raise ValueError("prepared readout mode differs")
    verify_bindings(prep["bindings"])
    verify_bindings(prep["outputs"])
    paths, metas = {}, {}
    for arm in ("control", "treatment"):
        tag = fit_tag(arm, protocol, restored)
        paths[arm] = {"receipt": directory / f"{tag}_paired.json", "metadata": directory / f"{tag}.json",
                      "rr": directory / f"{tag}_oof_0.03.npy"}
        receipt = json.loads(paths[arm]["receipt"].read_text())
        if (receipt["arm"], receipt["protocol"], receipt["restored_readout"]) != (arm, protocol, restored):
            raise ValueError("fit receipt identity mismatch")
        verify_bindings(receipt["bindings"])
        verify_bindings(receipt["outputs"])
        if receipt["shortlist"] != prep["model_shortlists"][arm]:
            raise ValueError("fit/preparation shortlist differs")
        metas[arm] = json.loads(paths[arm]["metadata"].read_text())
    meta = metas["control"]
    for key in ("continuous", "flags", "drop", "only", "ridge", "extra"):
        if meta.get(key) != metas["treatment"].get(key):
            raise ValueError(f"control/treatment recipe differs: {key}")
    tables = {arm: pl.read_parquet(prep["model_shortlists"][arm]).sort(KEYS) for arm in paths}
    q = query_table()
    prove_non_c3_rows(tables["control"], tables["treatment"], q)
    views = {arm: feature_views(tables[arm], meta) for arm in tables}
    non_c3 = q.filter(pl.col("cls") != "C3")["qid"]
    for i in (0, 1):
        if not views["control"][i].filter(pl.col("qid").is_in(non_c3.implode())).equals(
                views["treatment"][i].filter(pl.col("qid").is_in(non_c3.implode()))):
            raise ValueError("non-C3 derived features changed")
    control_tag = fit_tag("control", protocol, restored)
    theta_paths = [directory / f"{control_tag}_theta_0.03_f{k}.npy" for k in range(5)]
    control_rr, frozen_rr, stats = frozen_replay(*views["control"], *views["treatment"], q,
                                               meta["continuous"], meta["flags"], lambda k: np.load(theta_paths[k]),
                                               np.load(paths["control"]["rr"]))
    refit_rr = np.load(paths["treatment"]["rr"])
    refpath = BASE / ("poe_v2_oof_0.03.npy" if protocol == "full" else "abl_gen_oof_0.03.npy")
    ref = np.load(refpath)
    info = pl.read_parquet(directory / names["support"]).sort("qid")
    labels = pl.read_parquet(directory / names["labels"])
    if not info.select(q.columns).equals(q):
        raise ValueError("support registry/query IDs, folds, weights or metadata differ")
    actual_new = tables["treatment"].join(tables["control"].select(KEYS), on=KEYS, how="anti")
    registered = labels.select(*KEYS, "is_true")
    if not registered.sort(KEYS).equals(actual_new.select(*KEYS, "is_true").sort(KEYS)):
        raise ValueError("new truth registry differs from expanded labels")
    prefix = f"frozen_{'readout_' if restored else ''}{protocol}"
    result = {"protocol": protocol, "restored_readout": restored, "control_oof_rr_exact": True,
              "non_C3_raw_rows_features_rr_exact": True, "scope": "MAIN conditional C3 expanded pool/context scored with literal already-fitted control fold statistics/theta; removes additional pool refit; new-only producer shift persists",
              "frozen_increment": paired(q, frozen_rr, control_rr),
              "refit_minus_frozen": paired(q, refit_rr, frozen_rr),
              "control_vs_mandatory": paired(q, control_rr, ref),
              "frozen_vs_mandatory": paired(q, frozen_rr, ref),
              "refit_vs_mandatory": paired(q, refit_rr, ref),
              "cohorts": ranking_cohorts(info, frozen_rr, control_rr),
              "refit_cohorts": ranking_cohorts(info, refit_rr, frozen_rr), "fold_control_stats": stats,
              "new_truth_rows": labels.filter(pl.col("is_true")).height,
              "bindings": bindings([preparation_path, directory / names["support"], directory / names["labels"],
                                    poe.QUERIES, poe.FOLDS, refpath, Path(__file__),
                                    Path(__file__).with_name("poe.py"), Path(__file__).with_name("poe_score_replay.py"),
                                    *theta_paths, *[path for group in paths.values() for path in group.values()]])}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{prefix}_oof.npy", frozen_rr)
    info.with_columns(control_rr=control_rr, frozen_rr=frozen_rr, refit_rr=refit_rr).write_parquet(out / f"{prefix}_queries.parquet")
    labels.filter(pl.col("is_true")).write_parquet(out / f"{prefix}_new_truths.parquet")
    result["elapsed_seconds"] = time.perf_counter() - started
    (out / f"{prefix}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT / "frozen_control")
    ap.add_argument("--protocol", choices=["full", "route_free"])
    ap.add_argument("--restored-readout", action="store_true")
    ap.add_argument("--commands", action="store_true", help="print the four argv arrays without reading data or running work")
    args = ap.parse_args()
    if args.commands:
        commands = [([sys.executable, "-m", "casmi.studies.chimera_frozen_control", "--directory", str(args.directory),
                      "--out", str(args.out), "--protocol", protocol] + (["--restored-readout"] if restored else []))
                    for restored in (False, True) for protocol in ("full", "route_free")]
        print(json.dumps({"commands": commands,
                          "required_lease": {"gpus": 0, "cpus": 2, "memory_max": "28G", "max_minutes": 15,
                                             "priority": 0, "max_parallel_runs": 1},
                          "forecast": "two feature tables and ten held-out scoring passes; expected 2-8 minutes/configuration, unmeasured at 2 CPUs"}, indent=2))
        return
    if args.protocol is None:
        ap.error("--protocol is required unless --commands is selected")
    result = run(args.directory, args.out, args.protocol, args.restored_readout)
    print(json.dumps({key: result[key] for key in ("protocol", "restored_readout", "frozen_increment", "refit_minus_frozen")}))


if __name__ == "__main__":
    main()
