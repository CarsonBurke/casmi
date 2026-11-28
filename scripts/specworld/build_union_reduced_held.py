"""Project the signed H1 and W1 K128 legacy/V7 slates with exact Physics-v5 scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.build_union_incumbent_transfer import _literal
from scripts.specworld.read_union_incumbent import KEY, ROOT, _artifact, _read
from scripts.specworld.substructure_nominate import QUERY, first_formula
from scripts.specworld.substructure_nominate_h1 import H1_SHA
from scripts.specworld.substructure_nominate_w1 import (
    ARCHIVE_SHA,
    CHEMISTRY,
    CHEMISTRY_SHA,
    EXPECTED_CLASSES,
    EXPECTED_GENERATED_HITS,
    LEDGER,
    LEDGER_SHA,
    c3_mask,
    validate_v7,
)
from scripts.specworld.union_native_stock import STOCK_RELEASES

FORMAT = "casmi-union-reduced-held-v1"
CAP = 128
DRAW = ("qid", "bag_id", "ik14", "row")
LEGACY = ("qid", "bag_id", "ik14", "metric_key", "formula", "rank")
V7_DRAW = (*KEY, "isomer_row")
PARTS = {
    "h1": ("h1-k128", "h1-nomination", H1_SHA, 154, 19703, 13823, 126, 141),
    "w1-disj": ("w1", "w1-archive-union", ARCHIVE_SHA, 1713, 218896, 192543, 1183, 1227),
}
NOMINATION_SHA = {
    "h1": "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c",
    "w1-disj": "03e451764f756e043a85c433b7479f75ab24712a43a0652a1933767a9b991a60",
}
NOMINATION_INPUT_SHA = {
    "h1": "25ea9131126081e708209bb9d4bcd55eb906e78e4eb709416ae6406c991fc058",
    "w1-disj": "b4fccbbd93b8b9f72ab9168f347c8eb484fb795e250b6826007cd4b7ac609a2d",
}
H1_PHYSICS_SHA = "ef31b395fb63e4d84a311af0ec64a5d11ac445e32b35fdbd9478ff15d5d9a90d"
W1_PHYSICS_SHA = "e193855c2935cac8d8a3250f77a72ba34e7b35ee8feb65e92b7fd3236ff95504"


def project_union(legacy: pl.DataFrame, v7: pl.DataFrame, literal: pl.DataFrame,
                  mask: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Deduplicate by metric key, retaining the best legal legacy drawing on collisions."""
    blocked = mask.select(KEY)
    hit = legacy.join(blocked, on=KEY, how="semi")
    preserved = hit.filter(pl.col("generated_offer") & ~pl.col("catalogue"))
    legal = pl.concat((legacy.join(blocked, on=KEY, how="anti"), preserved))
    clean_v7 = v7.join(blocked, on=KEY, how="anti")
    first = legal.sort("qid", "rank", "ik14").unique(KEY, keep="first", maintain_order=True)
    if (clean_v7.select(KEY).is_duplicated().any() or first.select("qid", "rank").is_duplicated().any()
            or not first["physics_v5"].is_finite().fill_null(False).all()
            or not clean_v7.select(pl.all_horizontal(pl.col("physics_v5", "substructure_ll").is_finite())
                                 .fill_null(False).all()).item()):
        raise ValueError("source slates need unambiguous ranks and finite drawing evidence")

    # Ranks witness offers of the same metric key. Numerical scores witness the chosen drawing.
    witness_columns = (*KEY, "ik14", "isomer_row")
    witnessed = literal.select(witness_columns).unique().with_columns(_literal=pl.lit(True))
    v7_offers = clean_v7.select(*V7_DRAW, substructure_rank="source_rank", v7_ll="substructure_ll",
                                v7_physics="physics_v5", v7_formula="formula")
    combined = (first.join(v7_offers, on=KEY, how="full", coalesce=True, validate="1:1")
                .join(witnessed, on=witness_columns, how="left", validate="m:1"))
    is_legacy = pl.col("ik14").is_not_null()
    from_v7 = pl.col("isomer_row").is_not_null()
    same_draw = ((~is_legacy & from_v7) | pl.col("_literal").fill_null(False))
    rows = combined.select(
        *KEY, pl.coalesce("formula", "v7_formula").alias("formula"),
        legacy_ik14="ik14", legacy_row="row", v7_isomer_row="isomer_row",
        isomer_row=pl.when(same_draw).then("isomer_row"),
        legacy_order_rank=pl.col("rank") + 1,
        legacy_rank=pl.when(is_legacy & pl.col("catalogue").fill_null(True)).then(pl.col("rank") + 1),
        legacy_generated_rank=pl.when(pl.col("generated_offer")).then(pl.col("rank") + 1),
        issued_legacy_generated_rank=pl.col("generated_offer").fill_null(False),
        from_legacy=is_legacy, from_v7=from_v7, legacy_catalogue="catalogue", v7_drawing_witness=same_draw,
        substructure_rank="substructure_rank", substructure_ll=pl.when(same_draw).then("v7_ll"),
        physics_v5=pl.when(is_legacy).then("physics_v5").otherwise("v7_physics"),
    ).sort(KEY)
    return rows, {
        "raw_legacy_rows": len(legacy), "raw_v7_rows": len(v7), "rows": len(rows),
        "legacy_keys": len(first), "v7_keys": len(clean_v7),
        "shared_keys": rows.filter(pl.col("from_legacy") & pl.col("from_v7")).height,
        "shared_literal_drawings": rows.filter(pl.col("from_legacy") & pl.col("v7_drawing_witness")).height,
        "retained_c3_generated_drawings": len(preserved), "legacy_vetoes": len(hit) - len(preserved),
        "v7_vetoes": len(v7) - len(clean_v7),
    }


def _archive(data: Path, panel: str, root: Path, inputs: Inputs):
    name, _, digest, n, n_old, *_ = PARTS[panel]
    source = data / f"tmp/iso_unified_20261124/eval/{name}"
    manifest = _read(inputs, source / "eval.json", digest)
    meta = _read(inputs, root / "inputs.json", NOMINATION_INPUT_SHA[panel])
    owners = pl.read_parquet(_artifact(inputs, source, manifest, "bags.parquet")).filter(variant="primary")
    cols = [*QUERY, "family", "truth_key"]
    if panel == "w1-disj":
        fields = ("qid", "bag_id", "truth_key", "cls", "pool", "family")
        ledger = inputs.bind(data / LEDGER.relative_to("data"), LEDGER_SHA)
        selected = pl.read_parquet(ledger).filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
        owners = owners.join(selected.select(fields), on=fields, validate="1:1")
        cols.extend(("pool", "cls"))
        if dict(owners.group_by("cls").len().iter_rows()) != EXPECTED_CLASSES:
            raise ValueError("W1 chemistry class assignments changed")
    owners = owners.with_columns(pl.lit(name).alias("panel"), pl.col("qid", "bag_id").cast(pl.Int64)).sort("qid")
    q = owners.select(cols)
    archive = (pl.read_parquet(_artifact(inputs, source, manifest, "lists_s3.parquet"),
                               columns=["qid", "bag_id", "ik14", "key", "formula", "rank", "ok"])
               .rename({"key": "metric_key"}).with_columns(pl.col("qid", "bag_id").cast(pl.Int64), panel=pl.lit(name))
               .join(q.select(QUERY), on=QUERY, how="semi"))
    if len(q) != n or q["qid"].n_unique() != n or archive.filter("ok").height != n_old:
        raise ValueError("the archived legacy K128 cohorts changed")
    order = archive.filter("ok").group_by("qid").agg(
        lo=pl.col("rank").min(), hi=pl.col("rank").max(), n=pl.len(), distinct=pl.col("rank").n_unique(),
        missing=pl.col("rank").null_count(),
    )
    if order.filter((pl.col("lo") != 0) | (pl.col("hi") >= CAP) | (pl.col("n") != pl.col("distinct"))
                    | (pl.col("missing") != 0)).height:
        raise ValueError("legacy archive ranks must preserve unique zero-based K128 positions")
    if any(inputs.digests.get(path) != proof for path, proof in meta["archive"].items()):
        raise ValueError("legacy nomination was prepared from a different signed archive")
    if panel == "w1-disj":
        provenance = pl.read_parquet(_artifact(inputs, root, meta, "legacy.parquet"))
        if not provenance.select(*LEGACY, "ok").sort(LEGACY).equals(archive.select(*LEGACY, "ok").sort(LEGACY)):
            raise ValueError("W1 legacy route witnesses do not match the original archived order and drawings")
        archive = provenance
        mask = c3_mask(q)
    else:
        # H1 uses the aggregate archived Stage-1 ordinal, with no independent edit lane asserted.
        archive = archive.with_columns(catalogue=pl.lit(None, pl.Boolean), generated_offer=pl.lit(False))
        mask = q.select(QUERY).head(0).with_columns(metric_key=pl.lit(None, pl.String))
    return q, archive, mask, owners.select("qid", "bag_id", "spectra")


def _v7(data: Path, panel: str, root: Path, queries: pl.DataFrame,
        legacy: pl.DataFrame, mask: pl.DataFrame, inputs: Inputs):
    _, _, _, owners, _, count, *_ = PARTS[panel]
    nomination = _read(inputs, root / "score/nomination.json", NOMINATION_SHA[panel])
    base = nomination["inputs"]
    mask_path = inputs.bind(root / "c3-mask.parquet", base[str(root / "c3-mask.parquet")])
    prep_path = inputs.bind(root / "prep/queries.parquet", base[str(root / "prep/queries.parquet")])
    prepared = pl.read_parquet(prep_path).sort("qid")
    if (nomination["queries"] != owners or nomination["limit"] < CAP
            or not pl.read_parquet(mask_path).cast(mask.schema).sort(KEY).equals(mask.sort(KEY))
            or not prepared.equals(first_formula(queries, legacy).sort("qid"))):
        raise ValueError("V7 offers must bind the exact first readable legacy formula and C3 exclusion")
    offers = (pl.scan_parquet(inputs.bind(root / "score/nominations.parquet", nomination["nominations"]))
              .filter(pl.col("source_rank") <= CAP).collect(engine="streaming"))
    validate_v7(offers, prepared, mask, CAP)
    store = (data / "e2s/isomers/meta.json").resolve()
    inputs.bind(store, base[str(store)])
    if panel == "h1":
        path = data / ROOT / "physics-v5/h1-native/score"
        proof = _read(inputs, path / "manifest.json", H1_PHYSICS_SHA)
        source = inputs.bind(path / "scores.parquet", proof["outputs"]["scores"])
        columns = [*V7_DRAW, pl.col("right_physics_v5").alias("physics_v5")]
    else:
        path = data / ROOT / "matched-formula-stack/held/w1/legacy-append-features"
        proof = _read(inputs, path / "manifest.json", W1_PHYSICS_SHA)
        source = _artifact(inputs, path, proof, "features.parquet")
        columns = [*V7_DRAW, "physics_v5"]
    rows = offers.join(pl.scan_parquet(source).select(columns).collect(), on=V7_DRAW, validate="1:1")
    if len(rows) != count or len(rows) != len(offers):
        raise ValueError("Physics-v5 failed to cover every first-formula V7 K128 drawing")
    return rows


def _legacy_physics(data: Path, panel: str, legacy: pl.DataFrame, owners: pl.DataFrame, inputs: Inputs):
    name = PARTS[panel][0]
    stock, digest = STOCK_RELEASES["physics-v5"]
    release_root = data / stock / "held-scores"
    release = _read(inputs, release_root / "scores.json", digest)
    scores = _read(inputs, release_root / f"{name}.json", release["panels"][name])
    if (scores["binding"]["panel"] != name or scores["binding"]["matching_law"] != "isotope"
            or any(scores["binding"].get(key) != value for key, value in release["binding"].items())):
        raise ValueError("legacy drawing Physics scores are outside the stock release")
    path = inputs.bind(release_root / f"{name}.parquet", scores["output"])
    stage_root = data / "tmp/path_ion_fit_20261126" / ("eval-bounded" if panel == "h1" else "eval") / name
    stage = _read(inputs, stage_root / "manifest.json", scores["binding"]["stage"])
    wide = data / "tmp/iso_rag_20261125/wide-donors" / f"{name}-input"
    manifest = _read(inputs, wide / "input.json", stage["bindings"][str(wide / "input.json")])

    def wide_table(role: str) -> Path:
        spec = manifest["tables"][role]
        return inputs.bind(wide / spec["path"], spec["digest"])

    bags = (pl.read_parquet(wide_table("bags"), columns=["bag_id", "spectra"])
            .with_columns(pl.col("bag_id").cast(pl.Int64))
            .join(owners.select("bag_id", "qid"), on="bag_id", validate="1:1").select(owners.columns).sort("qid"))
    if not bags.equals(owners):
        raise ValueError("stock Physics used a different ordered physical acquisition set")
    candidates = wide_table("candidates")
    inputs.bind(candidates, stage["bindings"][str(candidates)])
    remapped = (pl.scan_parquet(candidates).filter("ok").select(*DRAW, "formula", "rank", metric_key="key")
                .with_columns(pl.col("qid", "bag_id").cast(pl.Int64)).collect(engine="streaming"))
    stock_scores = (pl.scan_parquet(path).filter(pl.col("panel") == name).select(*DRAW, physics_v5="forward_v3_ll")
                    .with_columns(pl.col("qid", "bag_id").cast(pl.Int64)).collect(engine="streaming"))
    old = legacy.filter("ok").select(*LEGACY, "catalogue", "generated_offer")
    old = old.join(remapped, on=LEGACY, validate="1:1").join(stock_scores, on=DRAW, validate="1:1")
    if len(old) != PARTS[panel][4]:
        raise ValueError("legacy proposal and Physics disagree on a chosen physical drawing")
    drawn = pl.read_parquet(wide_table("drawings"), columns=["row", "smiles"])
    old = old.join(drawn, on="row", validate="m:1")
    if len(old) != PARTS[panel][4]:
        raise ValueError("legacy Physics exact drawing is outside its signed SMILES table")
    return old


def _build_panel(data: Path, panel: str, out: Path) -> dict:
    inputs = Inputs()
    _, folder, _, _, _, _, old_expected, union_expected = PARTS[panel]
    root = data / ROOT / folder
    q, legacy, mask, physical = _archive(data, panel, root, inputs)
    v7 = _v7(data, panel, root, q, legacy, mask, inputs)
    old = _legacy_physics(data, panel, legacy, physical, inputs)
    rows, counts = project_union(old, v7, _literal(data, v7, old, inputs), mask)
    truth = q.select("qid", metric_key="truth_key")
    hits = rows.join(truth, on=KEY, how="semi")
    old_hits = hits["from_legacy"].sum()
    if ((old_hits, len(hits)) != (old_expected, union_expected) or counts["v7_vetoes"] or counts["legacy_vetoes"]
            or (panel == "w1-disj" and counts["retained_c3_generated_drawings"] != EXPECTED_GENERATED_HITS)):
        raise ValueError("the exact archived recall or C3 legality proof changed")
    if panel == "w1-disj":
        inputs.bind(data / CHEMISTRY.relative_to("data"), CHEMISTRY_SHA)
    out.mkdir()
    rows.write_parquet(out / "features.parquet")
    q.drop("panel").write_parquet(out / "queries.parquet")
    rows.filter("from_legacy").select(*KEY, rank="legacy_order_rank").write_parquet(out / "legacy-ranks.parquet")
    result = {
        "format": FORMAT, "panel": panel, "owners": len(q), "candidate_cap_per_source": CAP,
        "legacy_scope": "archived H1 Omni-total K128" if panel == "h1" else "historical W1 multi-reader K128",
        "legacy_rank_policy": "validated zero-based archive positions shifted by one, preserving gaps",
        "legacy_route_policy": ("combined legacy lane; catalogue and independent generation roles unqualified"
                                if panel == "h1" else "signed archive catalogue and independent edit route witnesses"),
        "v7_formula_scope": "first readable archived legacy formula", "comparison_scope": "historical proposal",
        "release_output": False, "views": "right_only", "counts": counts,
        "proposal": {"legacy_truths": old_hits, "union_truths": len(hits), "legacy_recall": old_hits / len(q),
                     "union_recall": len(hits) / len(q), "gain": (len(hits) - old_hits) / len(q)},
        "inputs": inputs.digests,
        "outputs": {file.name: receipt.file_digest(file) for file in sorted(out.iterdir())},
    }
    receipt.write(out / "manifest.json", result)
    return result


def build(data: Path, out: Path, panel: str = "both") -> dict:
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        reports = {name: _build_panel(data, name, stage / name) for name in (PARTS if panel == "both" else [panel])}
        result = {"format": FORMAT, "panels": {
            name: {"manifest": receipt.file_digest(stage / name / "manifest.json"), **report["proposal"]}
            for name, report in reports.items()}, "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=("both", *PARTS), default="both")
    print(json.dumps(build(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
