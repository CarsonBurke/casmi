"""Replay eligible readers on their bound panels and report blocked transfer inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.cache import CACHE, write_durable
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.receipt import file_digest
from scripts.setrank.audit import DRAWING, ID, Panel, attach, evaluate, z_fusion

SIM = ("cut_only", "acquisition", "rearrangement")
TMP = Path("tmp")
ISO = TMP / "gemini_20261124/stage1"
MATCHED = TMP / "simdata_20261124"
WRITER = TMP / "writer_lossless_20261123/eval/lossless_s0"
ANALOG = TMP / "writer_analog_20261124/eval/analog_s0/analog_mixed"
NP500 = TMP / "verifier_20261122/np500"
S1P_NP500 = TMP / "inverse2_20261121/s1b/np500/s1-p/inverse.parquet"


def np500_read(data: Path) -> Panel:
    q = pl.read_parquet(data / NP500 / "query_list.parquet", columns=["qid", "stratum", "spectra", "formula", "heavy"])
    physical = (pl.scan_parquet(data / NP500 / "rows.parquet").filter((pl.col("pool") == "db") | pl.col("is_true"))
                .select(*DRAWING, "isomer_row").collect())
    x = pl.read_parquet(data / MATCHED / "np500-native/panel.parquet", columns=[*DRAWING, "mkey", "is_true"])
    rows = x.height
    x = x.join(physical, on=DRAWING, validate="1:1")
    x = attach(x, data / NP500 / "table/scores/kin2_channels.parquet",
               {"score": "kin2", "ll": "omni_ll", "r_cell": "omni_r_cell"})
    matched = pl.concat([
        pl.read_parquet(p, columns=[*DRAWING, *SIM])
        for p in sorted((data / MATCHED).glob("np500-matched-*/scores.parquet"))
    ])
    x = x.join(matched, on=DRAWING, validate="1:1").join(q.select("qid", "formula"), on="qid", validate="m:1")
    iso = pl.read_parquet(data / ISO / "1b_np500_k64.parquet", columns=[*ID, "score", "r_iso", "scored_by_iso"])
    x = x.join(iso, on=ID, how="inner", validate="1:1")
    if x.height != rows or iso.height != rows or matched.height != rows:
        raise ValueError("a reader does not bind to the frozen np500 DB roster")
    # S1-P has an exact fit/selection check on these identities. Its family
    # scope differs from the series-guarded Omni line.
    x = attach(x, data / S1P_NP500, {"xe_mean": "exact_held_s1p_xe"})
    x = x.rename({"score": "iso1b_policy"}).with_columns(
        iso1b=pl.when("scored_by_iso").then("iso1b_policy"),
        iso1b_residual=pl.when("scored_by_iso").then("r_iso"),
    )
    strict = ("kin2", "omni_ll", "omni_r_cell", "iso1b_policy", *SIM)
    # Nomination must remain independent of the optional comparative reads.
    blends = {"kin2_plus_sim": {"kin2": 1, "rearrangement": .5},
              "kin2_plus_iso": {"kin2": 1, "iso1b_policy": .5}}
    x = x.with_columns(z_fusion(x, weights).alias(name) for name, weights in blends.items())
    return Panel(q, x, strict, {"kin2": 1}, tuple(blends),
                 ("iso1b", "iso1b_residual", "exact_held_s1p_xe"))


def h1_read(data: Path) -> Panel:
    q = pl.read_parquet(data / MATCHED / "h1-compact/queries.parquet")
    x = pl.read_parquet(data / MATCHED / "h1-matched-gate/scores.parquet",
                        columns=[*DRAWING, "mkey", "is_true", *SIM])
    # The qualified read uses the frozen proposal population. Its H1
    # candidate generation is still inherited from the served W1 pipeline.
    return Panel(q, x, SIM, dict.fromkeys(SIM, 1.0))


def w1_inventory(data: Path) -> dict:
    q = pl.read_parquet(data / TMP / "ranker_20261121/queries.parquet",
                        columns=["qid", "truth_key", "cls", "pool", "family", "fold_family"])
    if q.filter(pl.col("truth_key").is_null() | (pl.col("truth_key").str.len_chars() != 14)).height:
        raise ValueError("missing W1 exact query keys")
    violations = {}
    for key in ("truth_key", "family"):
        violations[key] = (q.group_by(key).agg(pl.col("fold_family").n_unique().alias("n"))
                           .filter(pl.col("n") > 1).height)
    if any(violations.values()) or q["family"].null_count() or sorted(q["fold_family"].unique()) != list(range(5)):
        raise ValueError(f"stored W1 group-fold map is not closed: {violations}")
    holdout = pl.read_parquet(data / TMP / "writer_lossless_20261123/holdout_z_np500.parquet",
                              columns=["key", "kind"])
    exact = holdout.filter(pl.col("kind") == "structure").select("key").unique()
    added = (pl.read_parquet(data / "aligned/wpack2/prior_added.parquet", columns=["key", "set"])
             .filter(pl.col("set") == "eval").select("key").unique().join(exact, on="key", how="anti"))
    exposed = q.join(added, left_on="truth_key", right_on="key", how="semi")
    base = pl.scan_parquet(data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet").select(ID)
    sources = {"iso1b_w1": (ISO / "1b_w1_union_k64.parquet", "score"),
               "lossless_w1": (WRITER / "w1_all_q.parquet", "q"),
               "analog_w1": (ANALOG / "w1_all_q.parquet", "q")}
    coverage = {}
    for name, (path, score) in sources.items():
        source = pl.scan_parquet(data / path).select(*ID, score)
        missing = base.join(source.select(ID), on=ID, how="anti").select(pl.len()).collect().item()
        if missing:
            raise ValueError(f"{name} missing {missing} physical roster rows")
        coverage[name] = source.select(pl.col(score).is_finite().sum()).collect().item()
    external = {
        "H1": (TMP / "lead/h1e2e/truth.parquet", "key"),
        "np500": (NP500 / "query_list.parquet", "key"),
        "clean_z": (MATCHED / "clean-z-compact/panel.parquet", "mkey"),
    }
    overlap = {}
    for panel, (path, key) in external.items():
        keys = pl.read_parquet(data / path, columns=[key]).rename({key: "truth_key"}).unique()
        shared = q.join(keys, on="truth_key", how="semi")
        overlap[panel] = {"keys": shared["truth_key"].n_unique(), "families": shared["family"].n_unique()}
    return {
        "qualification": "combined fit blocked",
        "folds": q.group_by("fold_family").len().sort("fold_family").to_dicts(),
        "family_or_key_crossings": violations,
        "writer_exact_prior_exposed": exposed.height,
        "writer_prior_by_cell": exposed.group_by("pool", "cls").len().sort("pool", "cls").to_dicts(),
        "covered_diagnostic_rows": coverage,
        "external_exact_overlaps": overlap,
        "reasons": ["uk64 finite rows use truth-formula-specific attention contexts",
                    "both writer W1 archives export q only with held truths eligible in the structure prior",
                    "lossless and analog use the legacy forward synthetic teacher",
                    "Stage 2 lists_s2 is a training roster without certified score rows"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        parser.error("set CASMI_CACHE_ROOT to the shared --data/cache directory")
    store = IsomerStore.open(args.data / "e2s/isomers", unmasked=True)
    report = {"W1": w1_inventory(args.data),
              "clean_z": {"qualification": "candidate-level read blocked",
                          "reason": "guarded simdata scores cover only query truths"}}
    for name, loader in (("np500", np500_read), ("H1", h1_read)):
        with usage.Scope() as scope:
            panel = loader(args.data)
            report[name] = {"qualification": "guarded readers on frozen proposal support",
                            "read": evaluate(panel, store, grant())}
        report[name]["usage"] = scope.report()
    inputs = (ISO / "1b_np500_k64.parquet", ISO / "1b_w1_union_k64_audit.json",
              MATCHED / "h1-matched-gate/manifest.json", MATCHED / "guard-v2/manifest.json",
              TMP / "ranker_20261121/queries.parquet", WRITER / "summary.json")
    report["inputs"] = {str(path): file_digest(args.data / path) for path in inputs}
    write_durable(json.dumps(report, indent=2) + "\n", args.out)
    print(json.dumps({panel: report[panel]["read"]["top64"]["all"] for panel in ("np500", "H1")}), flush=True)


if __name__ == "__main__":
    main()
