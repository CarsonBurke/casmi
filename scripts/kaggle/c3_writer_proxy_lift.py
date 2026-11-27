"""Cross-fit the compiled serving policy on the archived W1 writer, then read fresh writer features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.c3_placement import ACTIONS, CAP, SLOTS, Placement, feature_arrays
from scripts.editsearch.c3_w1_oof_placement import exact_geometry, placements, summarize, value
from scripts.editsearch.c3_w1_writer_issue import baseline, read, signed, sources
from scripts.kaggle.c3_live_placement import fit

KEY = ["qid", "key"]


def run(data: Path, fresh: Path, out: Path, live_route: Path | None = None) -> None:
    root = data / "tmp/c3_open_20261126"
    official = root / "oof_features"
    original = signed(official / "candidates.parquet", read(official / "features.json")["outputs"]["candidates.parquet"])
    req = signed(official / "requests.parquet", read(official / "features.json")["outputs"]["requests.parquet"])
    wq = root / "oof_q/read/scores.parquet"
    wq = signed(wq, read(wq.with_name("scores.json"))["outputs"][wq.name])
    labels = root.parent / "lead_ideas_20261126/frontier_w1_bags.parquet"
    historical = root / "issuance/full-read/blind-per-query.parquet"
    guard = root / "oof_h1/w1-acquisition.parquet"
    fresh_manifest = fresh.with_name("writer-inference.json")
    fresh_binding = read(fresh_manifest)
    signed(fresh, fresh_binding["outputs"][fresh.name])
    paths, _ = sources(data)
    with usage.Scope() as scope:
        candidates = pl.read_parquet(original).join(
            pl.read_parquet(wq, columns=["qid", "smiles", "writer_pmi", "writer_canon_gap"]),
            on=["qid", "smiles"], validate="1:1").sort(KEY)
        q = (pl.read_parquet(labels).filter("guarded")
             .join(pl.read_parquet(historical, columns=["qid", "legacy_2q", "slot_5", "requested", "parent_hit"]),
                   on="qid", validate="1:1").sort("qid"))
        requests = (pl.read_parquet(req).join(q.select("qid", "fold_family", "family"), on="qid", validate="1:1")
                    .join(pl.read_parquet(guard).select("qid", "admit"), on="qid", validate="1:1").sort("qid"))
        requested = requests
        if live_route is not None:
            from casmi.aligned.c3_issuance import acquire

            physical = data / "tmp/iso_unified_20261124/w1-pair/shared/queries.parquet"
            acquired = data / "corpus/spectra_store"
            domains = pl.read_parquet(acquired / "meta.parquet", columns=["domain"]).to_series().to_numpy()
            ce = np.load(acquired / "ce.npy", allow_pickle=False, mmap_mode="r")
            supplied = pl.read_parquet(signed(live_route, fresh_binding["inputs"]["route"]))
            requested = acquire(supplied, pl.read_parquet(physical), domains, ce)
            if not requested["admit"].all():
                raise ValueError("changed route includes an unsafe physical bag")
            requested = requested.join(q.select("qid", "fold_family"), on="qid", validate="1:1").sort("qid")
        union = pl.concat([requests.select("qid"), requested.select("qid")]).unique().sort("qid")
        geometry = exact_geometry(baseline(paths, q).join(union, on="qid", how="semi"), union)
        geom = [f"gap_{s}" for s in SLOTS]
        base = q["legacy_2q"].to_numpy()

        def view(cohort: pl.DataFrame):
            keys = cohort.join(geometry, on="qid", validate="1:1", maintain_order="left")
            ix = np.searchsorted(q["qid"].to_numpy(), keys["qid"].to_numpy())
            ranks, damage = placements(keys.select(geom).to_numpy(), keys["truth_level"].fill_null(0).to_numpy(),
                                       keys["truth_width"].to_numpy(), base[ix])
            return keys, ix, ranks, damage

        train_q, train_ix, _, train_damage = view(requests)
        test_q, test_ix, ranks, damages = view(requested)
        learned = candidates.join(train_q.select("qid"), on="qid", how="semi").sort(KEY)
        predicted = pl.read_parquet(fresh)
        if live_route is not None and predicted.join(requested.select("qid"), on="qid", how="anti").height:
            # The one quarantined W1 evaluation can still be routed by production.
            outside = predicted.join(requested.select("qid"), on="qid", how="anti").select("qid").unique()
            if outside.join(supplied.select("qid"), on="qid", how="anti").height:
                raise ValueError("novel key outside its signed fresh route")
        predicted = predicted.join(test_q.select("qid"), on="qid", how="semi").sort(KEY)
        owner = np.searchsorted(train_q["qid"].to_numpy(), learned["qid"].to_numpy())
        truth = q["truth_key"].to_numpy()
        cx, qx = feature_arrays(learned, train_q)
        hits = learned["key"].to_numpy() == truth[train_ix][owner]
        fold = train_q["fold_family"].to_numpy()
        decisions = []
        for f in test_q["fold_family"].unique():
            train = fold != f
            params = fit(cx, qx, owner, hits, train_damage, train)
            held = test_q.filter(pl.col("fold_family") == f)
            decisions.append(Placement(params).plan(predicted.join(held.select("qid"), on="qid", how="semi"), held))
        actions = pl.concat(decisions).sort("qid")
        action_indices = np.asarray([ACTIONS.index(tuple(s)) for s in actions["slots"]])
        observed, chosen = base.copy(), np.zeros(len(q), dtype=np.int64)
        issued = [[] for _ in range(len(q))]
        for i, j in enumerate(test_ix):
            issued[j] = actions["keys"][i].to_list()
            chosen[j] = len(issued[j])
        correct = np.asarray([[k == t for k in [*issued[j], *([None] * (CAP - len(issued[j])))]] for j, t in
                              zip(test_ix, truth[test_ix], strict=True)], dtype=float)
        observed[test_ix] += value(correct, ranks[np.arange(len(test_q)), action_indices][:, None])[:, 0] - damages[
            np.arange(len(test_q)), action_indices]
        fixed = q["slot_5"].to_numpy().copy()
        fixed[train_ix[~train_q["admit"].to_numpy()]] = base[train_ix[~train_q["admit"].to_numpy()]]
        current = q.select("qid").join(test_q.select("qid", requested=pl.col("admit")),
                                       on="qid", how="left", maintain_order="left")["requested"].fill_null(False)
        report = summarize(q.with_columns(current), observed, fixed, issued, chosen)
        out.mkdir(parents=True)
        actions.write_parquet(out / "actions.parquet")
        total_hits = predicted.select("qid", "key").join(q.select("qid", pl.col("truth_key").alias("key")),
                                                        on=KEY, how="semi").height
    proof = receipt.receipt({"historical_features": original, "historical_writer": wq, "requests": req,
                              "fresh": fresh, "fresh_manifest": fresh_manifest, "labels": labels,
                              "guard": guard, "actions": out / "actions.parquet"}
                            | ({"fresh_route": live_route} if live_route is not None else {}),
                            {"scope": scope.report(), "fresh_keys": len(predicted), "fresh_truth_coverage": total_hits,
                             "fresh_routed": len(test_q), "fresh_admitted": int(test_q["admit"].sum())})
    proof["measurements"] = report
    receipt.write(out / "lift.json", proof)
    print({k: v["mrr"] for k, v in report.items()} | {"fresh_truth_coverage": total_hits}, flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fresh", "out"):
        args.add_argument(f"--{name}", type=Path, required=True)
    args.add_argument("--live-route", type=Path)
    run(**vars(args.parse_args()))


if __name__ == "__main__":
    main()
