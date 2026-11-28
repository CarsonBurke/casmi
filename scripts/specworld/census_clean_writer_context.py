"""Price complete historical E2E contexts after adding exact clean Writer K16 drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.clean_writer_guard_preflight import SCORE_PINS
from scripts.specworld.evaluate_clean_writer import SCORE_SHA
from scripts.specworld.fit_clean_writer_formula import SHELF_SHA
from scripts.specworld.fit_clean_writer_incumbent import CAP, ISSUE, ISSUE_SHA
from scripts.specworld.read_clean_writer_formula_held import SHELVES
from scripts.specworld.read_union_incumbent import ROOT, _artifact, _read
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_spectrum_views import open_np500_archive

E2E = Path("tmp/e2e_v10_2_20261127/eval")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
GUARD = Path("tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8")
GUARD_SHA = "743300cf551f114fcb55f198bf8b5e5591778706ff9a34953a5f97b69d0301e8"
BAG_PINS = {
    "w1": ("aaa8df766f816dc2c38e79127fa2e84b3cb396b0ce3fc7eaf8f91208af3de25a",
           "d809e16ea578e5da941fe1216d087341c1b91c4a5ab170a1b976bcc76d2c0b4a"),
    "h1-k128": ("cdf74198f625b14a5ad62b23a92249a343a44077d9b75bdd21c14a5dff95d646",
                "4e0e8c634099f202a3da45e0b9df13243a7e921ab6419cc3bf079ed509204ed7"),
}
NP_PINS = {
    "table": ("9c1cd026e7d818e63545a81521a5c5be88a28d6abec786e234be4cc70dea18bd",
              "a491eae548d0effe95f2075a65f12555a253cbcaa64b52cb781fc77e45850313"),
    "table_perm": ("4744b1a1d676a27308f2dd0c22966ce9c4a2833a43f8a76ebc32ba3de222df91",
                   "85afbe6a6f8d08cf981fd1d2399c4648279225bbf188419b6b8871b56be4b726"),
}
KEY = ("qid", "metric_key")
LITERAL = ("qid", "ik14")
OWNER = ("qid", "bag_id")


def _keys_match(left: pl.DataFrame, right: pl.DataFrame, columns: tuple[str, ...]) -> bool:
    left = left.select(columns)
    right = right.select(columns).cast(left.schema)
    return not left.is_duplicated().any() and left.sort(columns).equals(right.sort(columns))


def _issued(data: Path, inputs: Inputs, panel: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    root = data / ISSUE
    issue = _read(inputs, root / "issue.json", ISSUE_SHA)
    offers = pl.read_parquet(_artifact(inputs, root, issue, f"{panel}/offers.parquet"))
    score_root = data / ROOT / "formula-picker-panels/score"
    scored = _read(inputs, score_root / "manifest.json", SCORE_SHA)
    owners = pl.read_parquet(
        _artifact(inputs, score_root / panel, scored["panels"][panel], "queries.parquet"),
    )
    issued_owners = pl.read_parquet(_artifact(inputs, root, issue, f"{panel}/queries.parquet"), columns=OWNER)
    if not _keys_match(owners, issued_owners, OWNER):
        raise ValueError(f"{panel} clean issue does not match the signed physical owner roster")
    return offers.filter(pl.col("source_rank") <= CAP), owners


def _historical_bags(
    data: Path, inputs: Inputs, panel: str, owners: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    wide_digest, replay_digest = BAG_PINS[panel]
    wide = data / WIDE / f"{panel}-input"
    evidence = _read(inputs, wide / "input.json", wide_digest)
    replay = _read(inputs, data / E2E / f"{panel}.receipt.json", replay_digest)
    for label in ("bags", "candidates"):
        if evidence["tables"][label]["digest"] != replay["inputs"][label]:
            raise ValueError(f"{panel} E2E replay uses a different {label} archive")
    signed = {}
    for label in ("bags", "candidates", "drawings"):
        artifact = evidence["tables"][label]
        signed[label] = inputs.bind(check_unsealed(wide / artifact["path"]), artifact["digest"])
    q = pl.read_parquet(signed["bags"]).cast({"bag_id": pl.Int64})
    exact = owners.join(q, on="bag_id", how="left", validate="1:1", suffix="_archive")
    if not exact["spectra"].equals(exact["spectra_archive"], check_names=False):
        raise ValueError(f"{panel} E2E comparative bags have different ordered acquisitions")
    old = (
        pl.read_parquet(signed["candidates"]).cast({"qid": pl.Int64, "bag_id": pl.Int64})
        .join(owners.select(OWNER), on=OWNER, how="semi", maintain_order="left")
        .filter("ok").rename({"key": "metric_key"})
        .join(pl.read_parquet(signed["drawings"]), on="row", how="left", validate="m:1", maintain_order="left")
        .sort("bag_id", "rank")
    )
    scores = pl.read_parquet(inputs.bind(data / E2E / f"{panel}.parquet", replay["output"]))
    scope = (*OWNER, "ik14")
    scores = scores.cast({"qid": pl.Int64, "bag_id": pl.Int64}).join(owners.select(OWNER), on=OWNER, how="semi")
    if not _keys_match(old, scores.filter(pl.col("score").is_finite()), scope) or old["smiles"].null_count():
        raise ValueError(f"{panel} ordered native lists differ from the exact historical E2E supports")
    return old, {"law": "signed Stage-3 bag and rank order", "replay": replay["config"],
                 "frozen_donors": evidence["tables"]["donors"]}


def _historical_guard(
    data: Path, inputs: Inputs, panel: str, query: pl.DataFrame, witnesses: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    lane = "table_perm" if panel == "np500-perm" else "table"
    root = data / NP500_ARCHIVE / lane
    table_digest, kin2_digest = NP_PINS[lane]
    cols = [*LITERAL, "formula", "row", "pool", "ok"]
    table = pl.read_parquet(inputs.bind(root / "table.parquet", table_digest), columns=cols)
    kin2 = pl.read_parquet(inputs.bind(root / "scores/kin2.parquet", kin2_digest)).rename({"score": "prop_score"})
    rank = pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9).rank(method="ordinal", descending=True).over("qid")
    native = (
        table.filter(pool="db").join(kin2, on=LITERAL, how="left", maintain_order="left")
        .with_columns(rank=rank).filter((pl.col("rank") <= 64) & pl.col("ok")).sort("qid", "rank")
    )
    score_path = E2E / f"np500-{lane}-k64.parquet"
    scored = pl.read_parquet(inputs.bind(data / score_path, SCORE_PINS[score_path])).filter("scored_by_iso")
    if not _keys_match(native, scored, LITERAL):
        raise ValueError(f"{panel} cannot reconstruct native Kin2 K64 candidate order")
    before = witnesses.filter(~pl.col("from_clean_writer")).select(*LITERAL, metric_key="key")
    if not _keys_match(native, before, LITERAL):
        raise ValueError(f"{panel} fixed guard draw roster differs from historical E2E membership")
    return (
        native.cast({"qid": query.schema["qid"]}).join(
            before.cast({"qid": query.schema["qid"]}), on=LITERAL, how="left", validate="1:1", maintain_order="left",
        ),
        {"law": "same-view Kin2 proposal ordinal per query, before ok, with original table tie order",
         "replay": {"candidates": 64, "ctx_k": 32, "p_max": 256, "library_ablated": True},
         "frozen_donors": None},
    )


def _metrics(base: pl.DataFrame, added: pl.DataFrame, owners: pl.DataFrame) -> dict:
    if added.select(KEY).is_duplicated().any() or added.join(owners.select("qid"), on="qid", how="anti").height:
        raise ValueError("clean appends contain a repeated key or an unknown physical owner")
    add_keys = added.select(KEY)
    if base.join(add_keys, on=KEY, how="semi").height:
        raise ValueError("a purported novel key is present in the scored comparative parent")
    touched = added.select("qid").unique()
    participants = base.join(touched, on="qid", how="semi")
    formula_touched = participants.join(added.select("qid", "formula").unique(), on=["qid", "formula"], how="semi")
    combined = pl.concat([participants.select("qid", "formula"), added.select("qid", "formula")])
    scans = owners.select("qid", pl.col("spectra").list.len().alias("scans"))

    def terms(rows: pl.DataFrame) -> int:
        return int(rows.select("qid").join(scans, on="qid", how="left")["scans"].sum())

    widths = combined.group_by("qid").agg(pl.len().alias("width"), pl.col("formula").n_unique().alias("formulas"))
    return {
        "all_queries": owners.height, "touched_queries": touched.height,
        "old_queries_without_reader_rows": owners.join(base.select("qid"), on="qid", how="anti").height,
        "all_historical_reader_rows": base.height, "fresh_literal_writer_rows": added.height,
        "fresh_unique_smiles": added["smiles"].n_unique(),
        "old_rows_in_touched_query_contexts": participants.height,
        "old_rows_in_touched_query_formula_contexts": formula_touched.height,
        "fresh_query_formula_groups": added.select("qid", "formula").n_unique(),
        "same_formula_old_support_on_new_rows": added.join(
            participants.select("qid", "formula").unique(), on=["qid", "formula"], how="semi").height,
        "all_extended_touched_reader_rows": combined.height,
        "max_extended_touched_query_width": widths["width"].max(),
        "max_extended_touched_query_formulas": widths["formulas"].max(),
        "candidate_scan_terms_fresh": terms(added),
        "candidate_scan_terms_old_query_context": terms(participants),
        "candidate_scan_terms_old_query_formula_context": terms(formula_touched),
    }


def census(data: Path) -> dict:
    inputs = Inputs()
    data = check_unsealed(data)
    report = {}
    for panel, archive_name in (("w1", "w1"), ("h1", "h1-k128")):
        offered, owners = _issued(data, inputs, archive_name)
        old, context = _historical_bags(data, inputs, archive_name, owners)
        if panel == "w1":
            main = data / ROOT / "clean-writer-reach-and-order/shelf"
            shelf = _read(inputs, main / "manifest.json", SHELF_SHA)
            parent = pl.scan_parquet(_artifact(inputs, main, shelf, "features.parquet")).filter(
                ~pl.col("from_clean_writer"))
        else:
            main = data / ROOT / "incumbent-plus/h1-shelf"
            shelf = _read(inputs, main / "manifest.json", SHELVES["h1"])
            parent = pl.scan_parquet(_artifact(inputs, main, shelf, "features.parquet")).filter("from_incumbent")
        parent = parent.select(*LITERAL, "metric_key", "formula", "e2e_rag").with_columns(
            pl.col("qid").cast(pl.Int64)).collect()
        finite = parent.filter(pl.col("e2e_rag").is_finite())
        scope = (*LITERAL, "metric_key", "formula")
        if not _keys_match(finite, old, scope):
            raise ValueError(f"{panel} context has a different historical E2E drawing roster")
        added = offered.join(parent.select(KEY).unique(), on=KEY, how="anti")
        report[panel] = _metrics(old, added, owners) | {"context": context}

    guard = data / GUARD
    signed = _read(inputs, guard / "guard-replay/swapguard.json", GUARD_SHA)
    swapped, raw = open_np500_archive(data / NP500_ARCHIVE)
    official = pl.read_parquet(inputs.bind(data / NP500_ARCHIVE / "table/queries.parquet", raw["inputs"]["right"]))
    from scripts.specworld.clean_writer_guard_replay import _inputs, _offers

    routes, spectra = _inputs(data, guard, inputs)
    for panel, side, q in (("np500", "right", official), ("np500-perm", "perm", swapped)):
        q = q.select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
        witness = pl.read_parquet(_artifact(inputs, guard / "guard-replay", signed, f"{side}-scores.parquet"))
        offers = _offers(data, guard, side, routes, spectra, q, inputs)
        old, context = _historical_guard(data, inputs, panel, q, witness)
        added = offers.join(old.select(KEY).unique(), on=KEY, how="anti")
        if not _keys_match(added, witness.filter("from_clean_writer").rename({"key": "metric_key"}), KEY):
            raise ValueError(f"{panel} clean Writer rows do not reproduce the signed guard append")
        report[panel] = _metrics(old, added, q) | {"context": context}
    return {"format": "casmi-clean-writer-comparative-context-census-v1", "panels": report,
            "inputs": inputs.digests, "source": receipt.file_digest(Path(__file__))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = census(args.data)
    if args.out is not None:
        receipt.write(check_unsealed(args.out), result)
    print(json.dumps(result["panels"], indent=2))


if __name__ == "__main__":
    main()
