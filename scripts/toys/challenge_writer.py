"""Read emitted keys, full formula buckets and the simulated centroid counts from frozen experiments."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.metric import expected_rr


def candidates(root, qids):
    basin = root / "data/tmp/basin_20261119/l2"
    written = (
        pl.scan_parquet(basin / "written.parquet")
        .filter(pl.col("qid").is_in(qids.implode()))
        .select("qid", "ik14", "w_rank", "is_true").collect()
    )
    bucket = (
        pl.scan_parquet(root / "data/aligned/cands_holdout/table.parquet")
        .filter(pl.col("qid").is_in(qids.implode()) & (pl.col("bucket") | pl.col("is_true")))
        .select("qid", "ik14", "is_true")
        .collect()
    )
    keys = ["qid", "ik14"]
    # The frozen score stores use the DB representative's ID for catalogue rows.
    rows = (
        bucket.with_columns(in_db=~pl.col("is_true"))
        .join(written.rename({"is_true": "writer_true"}), on=keys, how="full", coalesce=True)
        .with_columns(pl.col("is_true", "in_db").fill_null(False))
    )
    assert rows.filter("is_true").height == len(qids)
    assert rows.height == rows.unique(keys).height
    assert rows.filter(pl.col("writer_true") != pl.col("is_true")).is_empty()
    for col, old, extra in [
        (
            "F",
            root / "runs/one/forward/f0/holdout_bucket/scores/f_ll.parquet",
            basin / "fread/scores/f_ll.parquet",
        ),
        (
            "q",
            root / "runs/aligned/ab/novel-z/holdout_bucket/scores/writer_canon.parquet",
            basin / "writerA/scores/writer_canon.parquet",
        ),
    ]:
        scores = pl.concat(
            [
                pl.scan_parquet(p)
                .filter(pl.col("qid").is_in(qids.implode()))
                .select(*keys, pl.col("score").alias(col))
                for p in (old, extra)
            ]
        ).collect()
        # The newly scored store excludes every key already present in the bucket.
        assert scores.select(pl.struct(keys).is_duplicated().sum()).item() == 0
        rows = rows.join(scores, on=keys, how="left")
    return rows


def read_writer(root, out):
    study = root / "data/tmp/aligned_20261116/agents/novel-read"
    meta = (
        pl.read_parquet(study / "read_rows.parquet")
        .filter(
            pl.col("run").str.contains("novel-z")
            & pl.col("clean")
            & pl.col("pool").is_in(["z_np", "z_other"])
        )
        .select(pl.col("qid").cast(pl.UInt32), "pool")
    )
    formula = pl.read_parquet(root / "data/corpus/structures.parquet", columns=["mol_id", "formula"])
    meta = meta.join(formula, left_on="qid", right_on="mol_id")
    rows = candidates(root, meta["qid"])
    keymap = pl.read_parquet(out / "writer_db_keys.parquet")
    assert not keymap["status"].is_null().any()
    assert set(keymap["status"]) <= {"matched", "absent_same_formula"}
    emitted = rows.filter(pl.col("w_rank").is_not_null()).select("qid", "ik14")
    mapped = keymap.rename({"writer_key": "ik14"})
    assert emitted.join(mapped, on=["qid", "ik14"], how="semi").height == emitted.height == mapped.height
    aliases = mapped.filter(pl.col("ik14") != pl.col("db_key")).select("qid", "ik14", "db_key")
    rows = rows.join(aliases, on=["qid", "ik14"], how="left", validate="1:1")
    result = []
    for (qid,), group in rows.group_by("qid"):
        emitted = group["w_rank"].is_not_null().to_numpy()
        truth = group["is_true"].to_numpy()
        assert truth.sum() == 1
        # The same competition identity can have independently scored drawings.
        # Order first, then keep one slot per identity, as in a submitted list.
        alias = np.flatnonzero(group["db_key"].is_not_null().to_numpy())
        rep = np.empty(0, dtype=int)
        if alias.size:
            row_of = {key: i for i, key in enumerate(group["ik14"])}
            rep = np.array([row_of[group["db_key"][int(i)]] for i in alias])
            assert group["in_db"].to_numpy()[rep].all() and not truth[alias].any()
        q, f = group["q"].to_numpy(), group["F"].to_numpy()
        scores = {
            "F": f,
            "q_cond": q,
            "neg_q_cond": -q,
            "F_minus_q": f - 0.1 * q,
            "F_plus_q": f + 0.1 * q,
            "writer_order": -group["w_rank"].cast(pl.Float64).to_numpy(),
        }
        for panel, active in [
            ("writer", emitted | truth),
            ("union", emitted | truth | group["in_db"].to_numpy()),
        ]:
            if panel == "union":
                active[alias] = False
            for name, score in scores.items():
                if name == "writer_order" and panel == "union":
                    continue  # there is no original writer score/order for unproposed DB keys
                found = bool(emitted[truth][0])
                score = np.where(np.isfinite(score), score, -np.inf)
                if panel == "union" and alias.size:
                    np.maximum.at(score, rep, score[alias])
                nulls = int((~np.isfinite(score) & active).sum())
                coverage = bool(np.isfinite(score[active]).any())
                ts = score[truth][0]
                better = np.sum((score > ts) & active)
                tie = np.sum((score == ts) & active) - 1
                rr = expected_rr(better, tie) if np.isfinite(ts) else 0.0
                # A missing proposal has no ranking under its original emission order.
                forced = None if name == "writer_order" and not found else float(rr)
                result.append(
                    (
                        qid,
                        panel,
                        name,
                        found,
                        active.sum(),
                        nulls,
                        coverage,
                        forced,
                        float(rr) if found else 0.0,
                    )
                )
    res = (
        pl.DataFrame(
            result,
            schema=["qid", "panel", "arm", "found", "keys", "nulls", "any_score", "insert_rr", "natural_rr"],
            orient="row",
        )
        .with_columns(pl.col("qid").cast(pl.UInt32))
        .join(meta, on="qid")
    )
    res.write_parquet(out / "per_query.parquet")
    summary = []
    for cell, part in [
        ("all", res),
        ("np", res.filter(pl.col("pool") == "z_np")),
        ("other", res.filter(pl.col("pool") == "z_other")),
    ]:
        for stratum, sample in [
            ("all", part),
            ("emitted", part.filter("found")),
            ("missing", part.filter(~pl.col("found"))),
        ]:
            for row in (
                sample.group_by("panel", "arm")
                .agg(
                    pl.len().alias("n"),
                    pl.col("keys").median().alias("median_keys"),
                    pl.col("any_score").sum(),
                    pl.col("insert_rr", "natural_rr").mean(),
                    pl.col("nulls").sum(),
                )
                .sort("panel", "arm")
                .to_dicts()
            ):
                summary.append(dict(cell=cell, stratum=stratum, **row))
    uncertainty = []
    for panel in ["writer", "union"]:
        for arm, baseline, metric, use in [
            ("F_minus_q", "F", "insert_rr", "missing"),
            ("F_minus_q", "F", "natural_rr", "emitted"),
            ("F_plus_q", "F", "natural_rr", "emitted"),
            ("F", "writer_order", "natural_rr", "all"),
        ]:
            if panel == "union" and baseline == "writer_order":
                continue
            s = res.filter((pl.col("panel") == panel) & pl.col("arm").is_in([arm, baseline]))
            if use != "all":
                s = s.filter(pl.col("found") == (use == "emitted"))
            diff = s.pivot(on="arm", index=["qid", "formula"], values=metric).with_columns(
                d=pl.col(arm) - pl.col(baseline)
            )
            by = diff.group_by("formula").agg(pl.col("d").sum(), pl.len().alias("n")).sort("formula")
            ds, ns = by["d"].to_numpy(), by["n"].to_numpy()
            ids = np.random.default_rng(193).integers(len(ns), size=(2000, len(ns)))
            ci = np.quantile(ds[ids].sum(1) / ns[ids].sum(1), [0.025, 0.975])
            uncertainty.append(
                dict(
                    panel=panel,
                    arm=arm,
                    baseline=baseline,
                    stratum=use,
                    metric=metric,
                    n=len(diff),
                    formula_groups=len(by),
                    difference=ds.sum() / ns.sum(),
                    ci95=ci.tolist(),
                )
            )
    return {"summary": summary, "paired": uncertainty}


def read_world(root):
    synth = root / "data/tmp/toys_20261119/synth"
    world = synth / "w1"
    obs = pl.read_parquet(world / "world.parquet").filter((pl.col("rep") == 0) & (pl.col("ions") == 300))
    w = np.load(world / "spectra/w.npy", mmap_mode="r")
    off = np.load(world / "spectra/off.npy", mmap_mode="r")
    lost, ambiguous, saturated = 0, 0, 0
    min_loss, max_loss = [], []
    for i, n in obs.select("id", "peaks").iter_rows():
        weights = w[off[i] : off[i + 1]].astype(np.float64)
        totals = np.arange(n, 301) if n == 128 else np.array([300])
        counts = np.outer(totals, weights)
        compatible = totals[((np.abs(counts - np.rint(counts)) < 1e-4) & (counts >= 1 - 1e-4)).all(1)]
        assert len(compatible)
        lost += int(300 not in compatible)
        ambiguous += int(n == 128 and 300 in compatible and len(compatible) > 1)
        saturated += int(n == 128)
        min_loss.append(300 - max(compatible))
        max_loss.append(300 - min(compatible))
    search = {}
    for arm in ["r2", "r2x"]:
        s = pl.read_parquet(synth / arm / "verifier_per_query.parquet")
        search[arm] = {
            "found": int(s["found"].sum()),
            "queries": len(s),
            "natural": s["rr"].mean(),
            "given_found": s.filter("found")["rr"].mean(),
            "inserted_all": s["rr_if_found"].mean(),
        }
    return {
        "instances": len(obs),
        "at_peak_limit": saturated,
        "certifiably_censored": lost,
        "ambiguous": ambiguous,
        "mean_lost_ions_bounds": [np.mean(min_loss), np.mean(max_loss)],
        "search": search,
        "counterexample_true_log_odds_B_A": 8 * math.log(0.6 / 0.4) - 2,
        "counterexample_plugin_log_odds_B_A": 8
        * math.log(
            (0.8 * 0.6 * math.exp(-2) / (0.001 * math.sqrt(2 * math.pi)) + 0.2 / 300)
            / (0.8 * 0.4 / (0.001 * math.sqrt(2 * math.pi)) + 0.2 / 300)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("read", choices=["world", "writer"])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(interval=0.05) as scope:
        report = read_world(args.root) if args.read == "world" else read_writer(args.root, args.out)
    report.update(scope=scope.report(), process=usage.process())
    (args.out / (args.read + ".json")).write_text(json.dumps(report, indent=2) + "\n")
