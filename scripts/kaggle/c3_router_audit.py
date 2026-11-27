"""Replay C3 router acquisition, slate, and compact formula bindings without labels at scoring time."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.isoformer.c3_router import acquisition_guard, request_table
from casmi.isoformer.c3_router_formula import predict

DATA = Path("data")
TMP = DATA / "tmp"
PAIR = TMP / "iso_unified_20261124/w1-pair"
C3 = TMP / "c3_open_20261126"
GATE = TMP / "c3_w1_absent_replay_20261125/gate/queries.parquet"
FORMULA = TMP / "c3_formula_fit_20261125"


def bound_queries() -> pl.DataFrame:
    return pl.read_parquet(PAIR / "shared/queries.parquet", columns=["qid", "spectra"])


def _compact(queries: pl.DataFrame, original: Path, compact: Path) -> pl.DataFrame:
    """Change only the spectrum ordinals and pack observed scan slices."""
    compact.mkdir()
    scan = np.unique(queries.explode("spectra")["spectra"].drop_nulls().to_numpy()).astype(np.int64)
    meta = (
        pl.scan_parquet(original / "meta.parquet").with_row_index("_idx")
        .filter(pl.col("_idx").is_in(pl.Series(scan).implode())).sort("_idx").drop("_idx").collect()
    )
    if len(meta) != len(scan):
        raise ValueError("some selected physical scans were not found")
    meta.write_parquet(compact / "meta.parquet")
    offset = np.load(original / "peak_off.npy", mmap_mode="r")
    np.save(compact / "peak_off.npy", np.r_[0, np.cumsum(offset[scan + 1] - offset[scan])])
    for k in ("mz", "intensity"):
        values = np.load(original / f"{k}.npy", mmap_mode="r")
        np.save(compact / f"{k}.npy", np.concatenate([values[offset[i]:offset[i+1]] for i in scan]))
    np.save(compact / "ce.npy", np.load(original / "ce.npy", mmap_mode="r")[scan])
    return queries.with_columns(spectra=pl.Series([
        np.searchsorted(scan, bag.to_numpy()).tolist() for bag in queries["spectra"]
    ], dtype=pl.List(pl.Int64)))


def replay_formula(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    original = DATA / "corpus/spectra_store"
    qpath = C3 / "w1/route/queries.parquet"
    q = pl.read_parquet(qpath, columns=["qid", "spectra"])
    compact = out / "live-spectra"
    q_new = _compact(q, original, compact)
    guard = acquisition_guard(q, original)
    if not guard.equals(acquisition_guard(q_new, compact)):
        raise ValueError("compact CE and domain guard changed answers")
    q_new.write_parquet(out / "compact-queries.parquet")
    with usage.Scope() as scope:
        p = predict(q_new, compact, FORMULA / "fit", FORMULA / "features", DATA / "e2s/isomers")
    saved = C3 / "w1/formula/ranks.parquet"
    expected = pl.read_parquet(saved).sort("qid", "rank")
    actual = p.sort("qid", "rank")
    identities = ["qid", "rank", "formula"]
    if not actual.select(identities).equals(expected.select(identities)):
        raise ValueError("compact formula served ranks differ")
    delta_score = np.abs(expected["score"].to_numpy() - actual["score"].to_numpy())
    delta_p = np.abs(expected["posterior"].to_numpy() - actual["posterior"].to_numpy())
    if len(expected) != 50607 or np.max(delta_score) > 1e-14 or np.max(delta_p) > 1e-14:
        raise ValueError(f"compact formula scores changed: {delta_score.max()}, {delta_p.max()}")
    actual.write_parquet(out / "live-ranks.parquet")
    measurement = {"rows": len(actual), "queries": q.height,
                   "max_score_abs": float(delta_score.max()), "max_posterior_abs": float(delta_p.max()),
                   "exact_score_bits": bool(actual.equals(expected)), "runtime": scope.report()}
    cfg = receipt.receipt({"queries": qpath, "expected": saved}, measurement)
    cfg["outputs"] = {name: receipt.file_digest(out / name) for name in ("live-ranks.parquet", "compact-queries.parquet")}
    receipt.write(out / "formula-parity.json", cfg)
    print(measurement, flush=True)
    return measurement


def _stable_slate(four: pl.DataFrame, five: pl.DataFrame) -> pl.DataFrame:
    def signature(rows: pl.DataFrame):
        return rows.sort("qid", "rank").group_by("qid").agg(
            roster=pl.struct("ik14", "formula", "row", "ok"), keys=pl.col("ik14").sort(),
        )

    return signature(four).join(signature(five), on="qid", validate="1:1").select(
        "qid", exact_order=pl.col("roster") == pl.col("roster_right"), exact_set=pl.col("keys") == pl.col("keys_right"),
    )


def _stability_report(q, old, stable, admitted) -> dict:
    known = old.join(stable.select("qid"), on="qid", how="semi").sort(["p_absent", "qid"], descending=[True, False])
    unknown = old.join(stable.select("qid"), on="qid", how="anti")
    original = old.sort(["p_absent", "qid"], descending=[True, False]).head(len(q) // 5)
    original_known = original.join(known.select("qid"), on="qid", how="semi")
    mandatory = known.head(max(0, len(original) - len(unknown)))
    safe = original_known.join(admitted.filter("admit").select("qid"), on="qid", how="semi")
    safe_mandatory = mandatory.join(admitted.filter("admit").select("qid"), on="qid", how="semi")
    # Holding the unaffected p values fixed, each changed bag can take any
    # position. This deliberately does not substitute scores from the old slate.
    return {"same_roster_queries": len(stable), "finites_on_changed_roster": len(unknown),
            "old_requests_on_same_roster": len(original_known), "old_safe_requests_on_same_roster": len(safe),
            "guaranteed_old_requests_if_other_scores_arbitrary": len(mandatory),
            "guaranteed_old_safe_requests_if_other_scores_arbitrary": len(safe_mandatory),
            "max_old_requests_if_other_scores_arbitrary": len(original)}


def replay_route(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    q = bound_queries()
    scores = pl.read_parquet(GATE).filter(pl.col("p_absent").is_finite())
    guard = acquisition_guard(q, DATA / "corpus/spectra_store")
    original = request_table(scores, q, guard)
    expected = pl.read_parquet(C3 / "oof_h1/w1-acquisition.parquet").filter("admit").select("qid").sort("qid")
    if not original.select("qid").sort("qid").equals(expected.cast({"qid": q.schema["qid"]})):
        raise ValueError("live acquisition gate disagrees with the W1 archived action guard")
    four_path, five_path = (PAIR / f"evidence/{which}/lists_s3.parquet" for which in ("four", "five"))
    four, five = (pl.read_parquet(path) for path in (four_path, five_path))
    stable = _stable_slate(four, five)
    read = _stability_report(q, scores, stable.filter("exact_order"), guard)
    read["all_rows"] = len(q)
    read["original_unsafe_removed"] = len(q) // 5 - len(original)
    read["same_candidate_set_queries"] = stable["exact_set"].sum()
    changed = four.select("qid", "ik14").join(five.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
    read["four_roster_only_rows"] = len(changed)
    original.write_parquet(out / "archived-safe-route.parquet")
    stable.write_parquet(out / "slate-stability.parquet")
    proof = receipt.receipt({"four": four_path, "five": five_path, "score": GATE}, read)
    proof["outputs"] = {name: receipt.file_digest(out / name)
                        for name in ("archived-safe-route.parquet", "slate-stability.parquet")}
    receipt.write(out / "route-gap.json", proof)
    print(read, flush=True)
    return read


def replay_nomination(out: Path) -> dict:
    """Run the live rule over exactly the archived upstream reader channels."""
    import json

    from casmi.isoformer.c3_router import four_reader_slate
    from scripts.setrank.current_w1 import ID, ROWS, current_rows
    from scripts.setrank.union_w1 import ARCHIVES

    control = PAIR / "slates/four.parquet"
    stamp = json.loads(control.with_suffix(".json").read_text())
    if receipt.file_digest(control) != stamp["slate"]:
        raise ValueError("four-reader control changed")
    with usage.Scope() as scope:
        _, native, inputs, _ = current_rows(DATA)
        native = native.select(
            *ID, "mkey", pl.col("score").alias("omni_total"),
        )
        physical = pl.read_parquet(DATA / ROWS, columns=ID)
        for name, (relative, channels) in ARCHIVES.items():
            path = DATA / relative
            inputs[name] = path
            scores = pl.read_parquet(path, columns=[*ID, *channels])
            if not scores.select(ID).equals(physical):
                raise ValueError(f"upstream {name} channel does not preserve its physical candidate rows")
            native = native.join(scores.select(*ID, *[c for c in channels if c != "fwd_ll"]),
                                 on=ID, how="left", validate="1:1")
        for name, path in inputs.items():
            if receipt.file_digest(path) != stamp["source_bindings"][name]:
                raise ValueError(f"upstream {name} channel changed")
        counted = native.select(*ID, pl.lit(True).alias("ok"))
        actual = four_reader_slate(native, counted, workers=4).sort("qid", "nomination_rank")
        expected = pl.read_parquet(control, columns=actual.columns).sort("qid", "nomination_rank")
        if not actual.equals(expected):
            raise ValueError("four-reader nomination changed exact archived order")
    out.mkdir(parents=True, exist_ok=True)
    stats = {"candidate_drawings": len(native), "nominated_drawings": len(actual), "exact_order": True,
             "scope": scope.report()}
    receipt.write(out / "nomination-parity.json", receipt.receipt(inputs | {"expected": control}, stats))
    print(stats, flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only-nomination", action="store_true")
    args = parser.parse_args()
    if args.only_nomination:
        replay_nomination(args.out)
    else:
        replay_route(args.out)
        replay_formula(args.out)


if __name__ == "__main__":
    main()
