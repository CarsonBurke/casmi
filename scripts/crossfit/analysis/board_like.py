from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, component, fame, panel, roster
from casmi.pipeline.crossfit.catalogue import Catalogue

RUN = panel.RUNS / "board_like"
EXPOSURE = ROOT / "data/tmp/exposure_map_20261212"
QUERIES = ROOT / "data/splits/queries.parquet"
BASE = ("inverse_v3_frag", "forward_v2")
RANKERS = ("ranker_v3_frag_hn_nosid", "ranker_v3_frag_hn_nosid_g", "readout_fwd_v2_g", "stage2_omni_boosters_s2o_nbl_mk_em1_r300",
           "slot_fill_weights", "v13_bundle_arm1_fit", "v13_bundle_arm_selection")
RETRIEVAL = ("analog_reference_served", "catalogue_db_served", "rag_live_library")
LIMIT = 10.0
SAMPLE = 350
SEED = 20261212


def trained(name: str) -> pl.Expr:
    return (pl.col(name).cast(pl.Int64) & component.TRAINED_BITS) > 0


def sample(frame: pl.DataFrame, rng: np.random.Generator) -> pl.Series:
    one = frame.with_columns(u=pl.Series(rng.random(frame.height))).sort("u").unique("cluster", keep="first", maintain_order=True)
    strata = one.group_by("domain", "fold").agg(pl.len().alias("n")).sort("domain", "fold")
    quota = np.floor(strata["n"].to_numpy() * SAMPLE / one.height).astype(np.int64)
    rest = strata["n"].to_numpy() * SAMPLE / one.height - quota
    quota[np.argsort(-rest)[: max(0, min(SAMPLE, one.height) - int(quota.sum()))]] += 1
    take = one.join(strata.with_columns(quota=pl.Series(quota)), on=["domain", "fold"]).filter(pl.col("u").rank("ordinal").over("domain", "fold") <= pl.col("quota"))
    return take["bag"]


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    meta = json.loads((EXPOSURE / "exposure_table_meta.json").read_text())
    served = [c for c in meta["served_v13"]]
    engines = [c for c in served if c not in BASE + RANKERS + RETRIEVAL]
    table = roster.load()
    judged = fame.labelled(roster.judged(table).with_columns(natural=roster.natural(roster.judged(table))))
    membership = fame.load().select(pl.col("mol_id").cast(pl.UInt32), *fame.MEMBERSHIP)
    exposure = pl.read_parquet(EXPOSURE / "exposure_table.parquet", columns=["mol_id", *served]).select(
        "mol_id", base_clean=~pl.any_horizontal([trained(c) for c in BASE]), ranker_clean=~pl.any_horizontal([trained(c) for c in RANKERS]),
        engine_clean=~pl.any_horizontal([trained(c) for c in engines]), in_served_library=pl.any_horizontal([trained(c) for c in RETRIEVAL]),
        exposed_to=pl.concat_list([pl.when(trained(c)).then(pl.lit(c)) for c in served]).list.drop_nulls())
    queries = pl.read_parquet(QUERIES, columns=["mol_id", "pool", "cls"]).cast({"mol_id": pl.UInt32}).rename({"pool": "ranker_query_pool", "cls": "ranker_query_class"})
    staged = panel.bags(table).select("bag", panel_class="class", panel_batch="batch")
    low = (judged.filter(pl.col("natural") & (pl.col("literature") <= LIMIT))
           .select("bag", "mol_id", "key", "cluster", "fold", "buffer", pl.col("domain").alias("instrument"), pl.col("source").alias("library"), "domain", "absent", "literature", "lit_bin",
                   curated_extension=pl.col("truth_row") >= Catalogue().n)
           .join(membership, on="mol_id").join(exposure, on="mol_id").join(queries, on="mol_id", how="left").join(staged, on="bag", how="left")
           .with_columns(catalogue=pl.when("in_pubchem").then(pl.lit("PubChem")).when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("COCONUT or LOTUS only"))
                         .when("curated_extension").then(pl.lit("curated extension only")).otherwise(pl.lit("none")),
                         ranker_fit_query=pl.col("ranker_query_pool").is_not_null()))
    clean = low.filter("base_clean")
    picked = sample(clean, rng)
    low = low.with_columns(sample_350=pl.col("bag").is_in(picked.implode())).drop("domain")
    low.write_parquet(RUN / "low_literature_np_bags.parquet")
    clean = low.filter("base_clean")
    chosen = low.filter("sample_350")

    def counts(frame: pl.DataFrame, by: list[str]) -> list[dict]:
        return frame.group_by(by).agg(bags=pl.len(), molecules=pl.col("mol_id").n_unique(), clusters=pl.col("cluster").n_unique()).sort(by).to_dicts()

    def size(frame: pl.DataFrame) -> dict:
        return {"bags": frame.height, "molecules": frame["mol_id"].n_unique(), "clusters": frame["cluster"].n_unique()}

    report = {"engines": engines, "all low-literature NP bags": size(low), "by fold": counts(low, ["fold"]), "by fold and instrument": counts(low, ["fold", "instrument"]),
              "base clean": size(clean), "base clean by instrument": counts(clean, ["instrument"]), "base clean by library": counts(clean, ["library"]),
              "all by catalogue": counts(low, ["catalogue"]), "base clean by catalogue": counts(clean, ["catalogue"]), "base clean by literature": counts(clean, ["lit_bin"]), "base clean by fold": counts(clean, ["fold"]),
              "base clean, ranker-fit queries": size(clean.filter("ranker_fit_query")), "base and ranker clean": size(clean.filter("ranker_clean")),
              "base, ranker and engine clean": size(clean.filter(pl.col("ranker_clean") & pl.col("engine_clean"))),
              "base clean, engine clean": size(clean.filter("engine_clean")), "base clean in served library": size(clean.filter("in_served_library")),
              "base clean on panel_s2": size(clean.filter(pl.col("panel_class").is_not_null())),
              "base clean exposed to": clean.select(pl.col("exposed_to").explode(empty_as_null=True)).drop_nulls().group_by("exposed_to").len().sort("len", descending=True).to_dicts(),
              "sample": size(chosen), "sample by instrument": counts(chosen, ["instrument"]), "sample by fold": counts(chosen, ["fold"]), "sample by library": counts(chosen, ["library"]),
              "sample by catalogue": counts(chosen, ["catalogue"]), "sample by literature": counts(chosen, ["lit_bin"]),
              "sample engine clean": size(chosen.filter("engine_clean")), "sample on panel_s2": size(chosen.filter(pl.col("panel_class").is_not_null())),
              "sample absent from catalogue": size(chosen.filter("absent"))}
    (RUN / "board_like.json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(k, "|", json.dumps(v)[:1500])


if __name__ == "__main__":
    main()
