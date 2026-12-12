"""Trace truth support from physical windows through historical issuance.

Only the 845-owner development mixture has a registered v33 raw replay.
The extra historical 167 are a separate, overlapping counterfactual.
Run from the project root under cpujob with python -m scripts.discovery.upstream_loss.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery.upstream_loss_physics import physical_support
from scripts.v33.masked_policy import population

DATA = Path("data")
TMP = DATA / "tmp"
ARCHIVE = TMP / "reach_vs_order_20261211"
BASE = TMP / "v32_full_slates_20261211"
FINAL = TMP / "v32_full_run_20261211/slates"
OUT = TMP / "discovery_upstream_loss_20261211"
P2 = ["move_regio", "beam2step", "brics", "guided", "isorefine"]
SOURCES = {
    ARCHIVE / "per_query.parquet": "83654c2a287592a52a94d6f56e2e25d3a3253b75aa053a31370d7f7fed8508f2",
    ARCHIVE / "v32_rows.parquet": "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee",
    BASE
    / "eval_1012/assembled_candidates.parquet": "d446a6f080458e654e740a929284db7d78e1ec5748a8ca3c3d3b1fb2c55a57bf",
    BASE
    / "eval_1012_v13cond/assembled_candidates.parquet": "e028ec5542883f89026e6304d0186ae9a26405810dda516836dd8ff10b4a7c74",
    FINAL
    / "eval_1012/assembled_candidates.parquet": "b880308688cf4f8b0a9a2abafc5371634ef42988e6324dddc167f89ed9404041",
    FINAL
    / "eval_1012_v13cond/assembled_candidates.parquet": "e7b3948cedc6d8e83eb42174ad2fb3820999bc09c86dcf0113ecc0b7bd8e9c6d",
    DATA / "splits/queries.parquet": "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
}


def panel() -> pl.DataFrame:
    core = population(DATA)
    p = pl.read_parquet(ARCHIVE / "per_query.parquet").sort("uid")
    require(p.height == p["uid"].n_unique() == 1012, "incomplete development population")
    require(p["qid"].n_unique() == p["truth_key"].n_unique() == 954, "wrong owner count")
    q = (
        pl.scan_parquet(DATA / "splits/queries.parquet")
        .with_row_index("qid")
        .select(pl.col("qid").cast(pl.Int64), "mol_id", "formula", "key")
        .filter(pl.col("qid").is_in(p["qid"].implode()))
        .collect()
    )
    p = p.join(q, on=["qid", "key"], validate="m:1", maintain_order="left").with_columns(
        cell=pl.when((pl.col("v13_cls") == "C3") & ~pl.col("masked_c3"))
        .then(pl.lit("extra"))
        .otherwise(pl.col("v13_cls")),
        repeated=pl.col("qid").is_duplicated(),
    )
    require(p.height == 1012 and p["truth_key"].equals(p["key"]), "broken query join")
    require(
        p.filter(pl.col("cell") != "extra")
        .select("uid", "qid", "truth_key")
        .equals(core.sort("uid").select("uid", "qid", "truth_key")),
        "wrong 845",
    )
    require(
        p.filter((pl.col("cell") == "extra") & pl.col("repeated")).height == 58,
        "wrong duplicate partition",
    )
    return p


def stages(rows: pl.DataFrame, queries: pl.DataFrame, name: str) -> pl.DataFrame:
    """Canonical identity defines support. Formula coverage ignores a charge suffix."""
    joined = rows.join(
        queries.select("uid", "truth_key", pl.col("formula").alias("target")),
        on="uid",
        validate="m:1",
        maintain_order="left",
    )
    require(joined.height == rows.height, "off-roster candidate")
    db = (pl.col("route") == "db") & (pl.col("is_alt_precursor_hyp") == 0)
    truth = pl.col("mk") == pl.col("truth_key")
    primary = pl.col("is_alt_precursor_hyp") == 0
    same = pl.col("formula").str.replace(r"[+-]\d*$", "") == pl.col("target").str.replace(r"[+-]\d*$", "")
    agg = joined.group_by("uid").agg(
        truth.any().alias("hit"),
        (truth & primary).any().alias("primary"),
        ((pl.col("metric_key") == pl.col("truth_key")) & primary).any().alias("stored"),
        (truth & db).any().alias("db"),
        (truth & primary & (pl.col("route") == "curated_missing")).any().alias("curated"),
        (truth & ~primary).any().alias("alternate"),
        (same & primary).any().alias("formula"),
        (same & db).any().alias("db_formula"),
        db.sum().alias("db_count"),
        pl.len().alias("count"),
    )
    require(agg.height == queries.height, "missing archived support")
    return agg.rename({k: name + "_" + k for k in agg.columns if k != "uid"})


def constraints(rows: pl.DataFrame) -> pl.DataFrame:
    """Intervene on fixed rows. The native generator order is moves, beam, BRICS, guided.

    The archived v32 slate has 576 shared slots and a separate 32 for IsoRefine.
    v33 defaults to 608 + 32. Holding all earlier acceptances fixed isolates
    available room, not which additional keys the new generators would emit.
    """
    c = pl.col
    db = rows.filter((c("route") == "db") & (c("is_alt_precursor_hyp") == 0))
    require(db["s_ret"].is_finite().all() and not db["s_ret"].null_count(), "invalid DB s_ret")
    positions = (
        db.sort(["uid", "s_ret", "metric_key"], descending=[False, True, False])
        .with_columns(rank=c("uid").cum_count().over("uid"))
        .filter(c("is_truth"))
        .group_by("uid")
        .agg(c("rank").min().alias("retained_db_sret_rank"))
    )
    route = c("route")
    slots = rows.group_by("uid").agg(
        (~route.is_in(P2)).sum().alias("p1"),
        (c("is_truth") & ~route.is_in(P2)).any().alias("p1_hit"),
        (route == "isorefine").sum().alias("iso"),
        (route == "guided").sum().alias("guided"),
        (~route.is_in(["isorefine", "guided"])).sum().cast(pl.Int32).alias("before_guided"),
        (c("is_alt_precursor_hyp") != 0).sum().cast(pl.Int32).alias("alternate_rows"),
    )
    room = 576 - c("before_guided")
    require(
        slots.select(((room >= c("guided")) & (c("iso") <= 32)).all()).item(),
        "recorded route counts violate v32 cap",
    )
    return slots.join(positions, on="uid", how="left", validate="1:1").with_columns(
        c("retained_db_sret_rank").fill_null(0),
        p2_full=room == c("guided"),
        iso_full=c("iso") == 32,
        guided_blocked=room == 0,
        guided_restricted=room < 48,
        guided_at_limit=(room > 0) & (room <= 48) & (c("guided") == room),
        guided_slots=room.clip(0, 48),
        guided_slots_608=(room + 32).clip(0, 48),
        guided_slots_no_alt=(room + c("alternate_rows")).clip(0, 48),
    )


def duplicate_support(rows: pl.DataFrame, panel: pl.DataFrame, name: str) -> pl.DataFrame:
    """Compare the same 58 owners' stored proposals, keeping C3 and extra separate."""
    pairs = panel.filter(pl.col("repeated")).select("uid", "qid", "cell")
    data = rows.join(pairs, on="uid", validate="m:1")
    require(data["uid"].n_unique() == 116, "missing repeated arm")
    per_key = data.group_by(["qid", "metric_key"]).agg(
        pl.col("cell").n_unique().alias("arms"),
    )
    return per_key.group_by("qid").agg((pl.col("arms") != 2).sum().alias(name + "_key_diff"))


def historical(p: pl.DataFrame) -> pl.DataFrame:
    cols = ["uid", "formula", "route", "metric_key", "is_alt_precursor_hyp", "smiles"]
    final = pl.read_parquet(ARCHIVE / "v32_rows.parquet", columns=cols + ["mk"])
    q = p.join(stages(final, p, "final"), on="uid", validate="1:1")
    require(q["v32_pre"].equals(q["final_hit"]) and q["v32_post"].equals(q["final_primary"]), "stage drift")
    scores = pl.read_parquet(
        FINAL / "eval_1012_v13cond/assembled_candidates.parquet", columns=["query_id", "metric_key", "s_ret"]
    ).rename({"query_id": "uid"})
    require(scores.select("uid", "metric_key").equals(final.select("uid", "metric_key")), "row drift")
    scored = final.select("uid", "route", "metric_key", "is_alt_precursor_hyp", "mk").with_columns(
        scores["s_ret"]
    )
    scored = scored.join(p.select("uid", "truth_key"), on="uid", validate="m:1").with_columns(
        is_truth=pl.col("mk") == pl.col("truth_key")
    )
    q = q.join(constraints(scored), on="uid", validate="1:1")
    q = q.join(duplicate_support(scored, p, "final"), on="qid", how="left", validate="m:1")
    q = q.join(
        duplicate_support(scored.filter(~pl.col("route").is_in(P2)), p, "p1"),
        on="qid",
        how="left",
        validate="m:1",
    )
    del scored, scores
    known = final.select("smiles", "mk").unique()
    require(known["smiles"].n_unique() == known.height, "ambiguous canonical keys")
    del final
    for root, split, name in (
        (BASE, "eval_1012_v13cond", "base"),
        (BASE, "eval_1012", "native"),
        (FINAL, "eval_1012", "native_final"),
    ):
        src = root / split / "assembled_candidates.parquet"
        rows = pl.read_parquet(src, columns=["query_id", *cols[1:]]).rename({"query_id": "uid"})
        # Reuse issued canonical keys. Materialise only previously unseen proposal identities.
        new = rows.select("smiles").unique().join(known, on="smiles", how="anti")
        if new.height:
            keys = keys_sharing(new["smiles"], p["smiles"], workers=grant())
            new = new.with_columns(pl.Series("mk", keys, dtype=pl.Binary).cast(pl.String))
            known = pl.concat([known, new])
        rows = rows.join(known, on="smiles", validate="m:1", maintain_order="left")
        q = q.join(stages(rows, p, name), on="uid", validate="1:1")
        if name == "base":
            q = q.join(duplicate_support(rows, p, name), on="qid", how="left", validate="m:1")
    require((q["retained_db_sret_rank"] > 0).equals(q["final_db"]), "wrong DB ranking cohort")
    return q


def losses(df: pl.DataFrame) -> pl.DataFrame:
    """Disjoint loss frontier. A miss with formula support does not imply a specific editor failed."""
    c = pl.col
    hidden = c("v13_cls") == "C3"
    return df.with_columns(
        locus=pl.when(c("v32_iss"))
        .then(pl.lit("issued"))
        .when(c("v32_post"))
        .then(pl.lit("outside_top25"))
        .when(c("v32_pre"))
        .then(pl.lit("drop_alt"))
        .when(c("base_hit"))
        .then(pl.lit("base_only"))
        .when(c("final_formula"))
        .then(pl.lit("same_formula_no_key"))
        .when(c("declared_formula"))
        .then(pl.lit("in_window_no_formula"))
        .when(c("alt_formula"))
        .then(pl.lit("alt_window_no_formula"))
        .otherwise(pl.lit("outside_formula_windows")),
        catalogue_locus=pl.when(~c("catalogue"))
        .then(pl.lit("absent"))
        .when(hidden)
        .then(pl.lit("withheld"))
        .when(c("base_db") | c("base_curated"))
        .then(pl.lit("retained"))
        .when(c("declared_key"))
        .then(pl.lit("declared_eligible_missing"))
        .when(c("alt_key"))
        .then(pl.lit("alternate_only"))
        .otherwise(pl.lit("outside_key_windows")),
        lost_v13_raw=c("post_ship_raw") & ~c("v32_post"),
        lost_v13_oracle=c("post_ship_oracle") & ~c("v32_post"),
        gained_v32=c("v32_post") & ~c("post_ship_raw"),
        mask_removed=c("native_hit") & ~c("base_hit"),
        mask_added=~c("native_hit") & c("base_hit"),
        mask_removed_final=c("native_final_primary") & ~c("v32_post"),
        mask_added_final=~c("native_final_primary") & c("v32_post"),
    )


def summary(df: pl.DataFrame) -> dict:
    counts = {k: int(df[k].sum()) for k, t in df.schema.items() if t == pl.Boolean}
    rr = {k: float(df[k].mean()) for k in ("v32_rr", "rr_ship_raw", "rr_ship_oracle")}
    out = {"n": df.height, "counts": counts, "rr": rr}
    for name in ("locus", "catalogue_locus"):
        out[name] = {
            val: {
                "n": a.height,
                "v13_raw_rr_sum": float(a["rr_ship_raw"].sum()),
                "v13_oracle_rr_sum": float(a["rr_ship_oracle"].sum()),
                "v32_rr_sum": float(a["v32_rr"].sum()),
            }
            for (val,), a in df.partition_by(name, as_dict=True).items()
        }
    out["retained_db_sret_prefix"] = {
        k: df["retained_db_sret_rank"].is_between(1, k).sum() for k in (1, 8, 32, 64, 128, 256, 384)
    }
    out["rows"] = {
        k: int(df[k].sum())
        for k in (
            "rows20",
            "rows50",
            "rows100",
            "rows_alt",
            "guided_slots",
            "guided_slots_608",
            "guided_slots_no_alt",
        )
    }
    return out


def report(df: pl.DataFrame) -> dict:
    c = pl.col
    cells = {k: c("cell") == k for k in ("C1", "C2", "C3", "extra")}
    cells |= {
        "core": c("cell") != "extra",
        "members": c("cell").is_in(["C1", "C2"]),
        "extra_repeated": cells["extra"] & c("repeated"),
        "extra_unique": cells["extra"] & ~c("repeated"),
    }
    return {
        name + suffix: summary(sub)
        for name, mask in cells.items()
        for suffix, cond in [
            ("", pl.lit(True)),
            ("_miss", ~c("v32_post")),
            ("_pub", c("pool") == "pub"),
            ("_measured", c("pool") != "pub"),
            ("_lost", c("lost_v13_raw")),
        ]
        if (sub := df.filter(mask & cond)).height
    }


def main():
    OUT.mkdir(exist_ok=True)
    with Scope() as scope:
        for src, sha in SOURCES.items():
            checked(src, sha)
        q = historical(panel())
        print("Bound canonical historical slates", process(), flush=True)
        physical = physical_support(q, DATA, OUT)
        df = losses(q.join(physical, on="qid", validate="m:1"))
        require(df.height == 1012, "missing physical audit")
        require(
            df.filter(pl.col("masked_c3") & pl.col("visible_catalogue")).is_empty(),
            "catalogue masking leak",
        )
        result = report(df)
        df.drop("smiles").sort("uid").write_parquet(OUT / "owners.parquet")
    result["usage"] = {"process": process(), "scope": scope.report()}
    (OUT / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Done", result["usage"])


if __name__ == "__main__":
    main()
