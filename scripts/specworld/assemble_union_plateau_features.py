"""Project the independent stock K128 plateau scores onto right-only ranker features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_native_features import DRAWING, FORMAT, formula_scores
from scripts.specworld.held_formula_top3 import (
    POLICY,
    PREP_FORMAT,
    RESERVE,
    RESERVE_SHA,
    ROOT,
    SLATE_FORMAT,
    STOCK_FORMULA,
    V7,
)
from scripts.specworld.pack_union_ranker import TOP5_K128
from scripts.specworld.score_union_forward_v4 import PAIRED_SCORED, PRODUCERS, SESSION
from scripts.specworld.score_union_physics_v5 import KEY, _signed
from scripts.specworld.union_native_stock import PLATEAU_SCOPE, STOCK_RELEASES
from scripts.specworld.union_selection_roles import SELECTION

FOLD = 4
CAP = 128
FAMILIES = ["group", "family"]


def _read(inputs: Inputs, path: Path, signed: dict | str | None = None) -> dict:
    return json.loads(inputs.bind(check_unsealed(path), signed).read_text())


def _artifact(inputs: Inputs, root: Path, manifest: dict, name: str) -> Path:
    return inputs.bind(check_unsealed(root / name), manifest["outputs"][name])


def _one_input(inputs: Inputs, manifest: dict, name: str) -> Path:
    refs = [(Path(path), digest) for path, digest in manifest["inputs"].items() if Path(path).name == name]
    if len(refs) != 1:
        raise ValueError(f"expected one plateau input {name}")
    path, expected = refs[0]
    return inputs.bind(check_unsealed(path), expected)


def right_only(rows: pl.DataFrame, slate: pl.DataFrame, feature: str) -> pl.DataFrame:
    """Preserve the measured values and the complete exact drawing denominator."""
    name = f"right_{feature}"
    selected = rows.select(*DRAWING, name)
    if (not selected.select(DRAWING).equals(slate.select(DRAWING))
            or not selected[name].is_finite().fill_null(False).all()):
        raise ValueError(f"{feature}: native right scores changed the fixed K128 slate or have missing values")
    return selected.with_columns(pl.lit(None, dtype=selected.schema[name]).alias(f"wrong_{feature}"))


def issuance(owners: pl.DataFrame, checkpoint: str, *, formula: bool = False) -> pl.DataFrame:
    result = owners.select("qid").with_columns(
        swap_qid=pl.lit(None, pl.Int64), checkpoint=pl.lit(checkpoint),
    )
    return result.with_columns(used_peers=pl.lit(0, pl.UInt32)) if formula else result


def _exposure(frame: pl.DataFrame, recipients: pl.DataFrame, checkpoint: str) -> pl.DataFrame:
    result = frame.select(FAMILIES).unique().sort(FAMILIES)
    if (result.is_empty() or any(result.null_count().row(0))
            or any(result[col].is_in(recipients[col].unique().implode()).any() for col in FAMILIES)):
        raise ValueError("a stock producer's fit or selection ancestry intersects the plateau families or groups")
    return result.with_columns(checkpoint=pl.lit(checkpoint))


def _roles(data: Path, inputs: Inputs):
    root = data / ROOT
    reserve = root / "selection-roles"
    plan = _read(inputs, reserve / "manifest.json", RESERVE_SHA)
    route_root = root / "family-routes"
    routes = _read(inputs, route_root / "manifest.json", plan["inputs"]["family_routes"])
    if any(routes["overlap"].values()) or any(routes["inherited_v4_overlap"].values()):
        raise ValueError("stock producer ancestry does not have signed family/copy closure")
    fit = pl.read_parquet(_artifact(inputs, route_root, routes, "keys.parquet"), columns=["qid", *FAMILIES])
    recipients = pl.read_parquet(_artifact(inputs, reserve, plan, "keys.parquet"), columns=["qid", *FAMILIES]).sort("qid")
    owners = pl.read_parquet(_artifact(inputs, reserve, plan, "queries.parquet"), columns=["qid", "spectra"]).sort("qid")
    if (len(fit) != 240_400 or fit["qid"].n_unique() != len(fit) or len(recipients) != 134
            or not owners["qid"].equals(recipients["qid"]) or owners["spectra"].list.len().sum() != 364):
        raise ValueError("stock fit or independent selection roles changed")
    return plan, fit, recipients, owners


def _calibration(data: Path, inputs: Inputs, selection: dict, score: dict) -> pl.DataFrame:
    calibration_root = data / "tmp/specworld_substructure_v5_20261127/direct-calibration"
    calibration_path = check_unsealed(calibration_root / "prep.json")
    calibrated = _read(inputs, calibration_path, score["inputs"][str(calibration_path)])
    archive_root = data / SELECTION
    archive_path = check_unsealed(archive_root / "manifest.json")
    source = _read(inputs, archive_path, selection["inputs"]["selection_manifest"])
    if calibrated["inputs"][str(archive_path)] != receipt.file_digest(archive_path):
        raise ValueError("the V7 source law used a different calibration roster")
    lane = pl.read_parquet(_artifact(inputs, archive_root, source, "roster.parquet"),
                           columns=["mol_id", "component", "metric_key", "lane"]).filter(lane="calibration")
    scaffold = inputs.bind(check_unsealed(data / "tmp/aligned_20261116/agents/novel-eval/corpus_murcko.parquet"),
                           selection["inputs"]["scaffolds"])
    shapes = pl.read_parquet(scaffold, columns=["mol_id", "scaffold"]).cast({"mol_id": lane.schema["mol_id"]})
    bound = lane.join(shapes, on="mol_id", how="left", validate="1:1")
    if len(bound) != 358 or bound["scaffold"].null_count():
        raise ValueError("cannot conservatively account for the entire V7 source calibration lane")
    return bound.select(group=pl.concat_str(pl.lit("reserve:"), "component"), family=pl.when(pl.col("scaffold") != "")
                        .then(pl.concat_str(pl.lit("murcko:"), "scaffold"))
                        .otherwise(pl.concat_str(pl.lit("acyclic:"), "metric_key")))


def _native(inputs, data, prepared, prep, root, producer, slate, owners, fit, recipients):
    manifest = check_unsealed(root / "manifest.json")
    session = _read(inputs, manifest)
    law, feature = PRODUCERS[producer]
    if (session["format"] != SESSION or session["checkpoint_scope"] != PLATEAU_SCOPE
            or session["producer_fold"] not in ([producer, FOLD, True], [producer, FOLD, False])
            or len(session["parts"]) != 1 or len(prep["parts"]) != 1):
        raise ValueError(f"{producer}: expected a single complete stock plateau session")
    expected = prep["parts"][0]["requests"][producer]
    done = session["parts"][0]
    request, count, scored = (_signed(root, done[name]) for name in ("request", "count", "score"))
    plan = _read(inputs, request, {name: expected[name] for name in ("sha256", "bytes")})
    count_record = _read(inputs, count)
    score = _read(inputs, scored)
    result = score["inputs"]
    release_root, release_sha = STOCK_RELEASES[producer]
    published = _read(inputs, data / release_root / "held-scores/scores.json", release_sha)["binding"]
    if (score["format"] != PAIRED_SCORED or score["producer"] != producer or score["fold"] != FOLD
            or score["checkpoint_scope"] != PLATEAU_SCOPE or score["matching_law"] != law
            or result["request"] != receipt.file_digest(request)
            or result["checkpoint"] != published["checkpoint"] or result["proof"] != published["guard"]
            or _signed(scored.parent, score["counts_receipt"]) != count or count_record["inputs"] != result
            or (score["candidates"], score["physical_pairs"]) != (len(slate), prep["physical_terms"])):
        raise ValueError(f"{producer}: native score does not bind the exact stock K128 request, fit, and acquisitions")
    request_file = _signed(prepared, expected)
    if request_file != request or plan["checkpoint"]["sha256"] != published["checkpoint"]["sha256"]:
        raise ValueError(f"{producer}: plateau score request differs from the sealed preparation")
    native_path = _signed(prepared, plan["slate"])
    owner_path = _signed(prepared, plan["query_owners"])
    if (not pl.read_parquet(native_path, columns=DRAWING).equals(slate.select(DRAWING))
            or not pl.read_parquet(owner_path, columns=["qid"]).sort("qid").equals(owners.select("qid"))):
        raise ValueError(f"{producer}: physical pair plan changed candidate geometry or owners")
    digest = published["checkpoint"]["sha256"]
    issued_path = inputs.bind(check_unsealed(scored.parent / "issued.parquet"), score["outputs"]["issued"])
    issued = pl.read_parquet(issued_path,
                            columns=["qid", "checkpoint", "swap_qid"]).sort("qid")
    if not issued["qid"].equals(owners["qid"]) or issued["checkpoint"].unique().to_list() != [digest]:
        raise ValueError(f"{producer}: exact physical query issuance is missing")
    exposure_file = inputs.bind(check_unsealed(scored.parent / "ancestry.parquet"), score["outputs"]["ancestry"])
    ancestry = pl.read_parquet(exposure_file).select(*FAMILIES, "checkpoint").sort(FAMILIES)
    if not ancestry.equals(_exposure(fit, recipients, digest)):
        raise ValueError(f"{producer}: native ancestry differs from the complete stock V4 fit")
    output = inputs.bind(check_unsealed(scored.parent / "scores.parquet"), score["outputs"]["scores"])
    return right_only(pl.read_parquet(output), slate, feature), issuance(owners, digest), exposure_file, manifest


def assemble(data: Path, slate: Path, prepared: Path, physics: Path, forward: Path | None, out: Path) -> dict:
    data, slate, prepared, physics, out = map(check_unsealed, (data, slate, prepared, physics, out))
    native = {"physics-v5": physics}
    if forward is not None:
        native["forward-v4.0"] = check_unsealed(forward)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir()
        selection, fit, recipients, owners = _roles(data, inputs)
        slate_path, prepared_path = (p / "manifest.json" for p in (slate, prepared))
        plan, prep = _read(inputs, slate_path), _read(inputs, prepared_path)
        if (plan["format"] != SLATE_FORMAT or plan["panel"] != RESERVE or plan["policy"] != POLICY
                or plan["queries"] != len(owners) or prep["cap"] != CAP or prep["fold"] != FOLD
                or prep["checkpoint_scope"] != PLATEAU_SCOPE or prep["format"] != "casmi-union-native-prefix-v1"
                or prep["inputs"][str(slate_path)] != receipt.file_digest(slate_path)):
            raise ValueError("expected the independently issued full K128 stock plateau slate")
        queries = _artifact(inputs, slate, plan, "queries.parquet")
        if not pl.read_parquet(queries, columns=["qid", "spectra"]).sort("qid").equals(owners):
            raise ValueError("plateau score routing changed the signed measured acquisitions")
        details = (pl.read_parquet(_artifact(inputs, slate, plan, "slate.parquet"))
                   .filter(pl.col("source_rank") <= CAP).sort(KEY))
        if len(details) != prep["rows"] or details.select(KEY).is_duplicated().any():
            raise ValueError("plateau features require every K128 nominee with its original exact key")
        source_prep = _one_input(inputs, plan, "prep.json")
        stock = _read(inputs, source_prep)
        stock_v7 = _read(inputs, data / V7 / "encoded/encode.json",
                         "dd69efd8e6ad3802f14f8e828b6925c2ae9db597853e041b37b3640c89246939")
        exact = forward is None
        formula_limit = TOP5_K128["formula_limit"] if exact else 3
        if exact and (plan.get("formula_limit") != formula_limit or plan.get("limit") != TOP5_K128["cap"]):
            raise ValueError("Physics-only plateau features need the exact Top5 K128 slate")
        if (stock["format"] != PREP_FORMAT or stock["checkpoint"] != stock_v7["checkpoint"]
                or stock["panel"] != RESERVE or stock["formula_limit"] != formula_limit):
            raise ValueError("plateau V7 checkpoint and formula issuer changed")
        roots = source_prep.parent
        formula_path = _artifact(inputs, roots, stock, "formula/prediction.json")
        formula = _read(inputs, formula_path)
        if formula["inputs"]["query_roster"] != receipt.file_digest(queries) or formula["config"]["queries"] != len(owners):
            raise ValueError("formula-picker receipt did not issue this full plateau")
        predictors = pl.read_parquet(_artifact(inputs, roots, stock, "formula/ranks.parquet"),
                                     columns=["qid", "formula", "posterior", "rank"])
        forms = predictors.select("qid", "formula", right_rank="rank", right_posterior="posterior",
                                  wrong_rank=pl.lit(None, pl.UInt32), wrong_posterior=pl.lit(None, pl.Float64))
        v7_checkpoint, formula_checkpoint = stock_v7["checkpoint"]["sha256"], formula["inputs"]["coef"]["sha256"]
        formula_fit = data / STOCK_FORMULA
        trained = _read(inputs, formula_fit / "fit/manifest.json", formula["inputs"]["fit"])
        recipes = _read(inputs, formula_fit / "features/manifest.json", trained["inputs"]["features"])
        fit_qids = pl.read_parquet(_artifact(inputs, formula_fit / "features", recipes, "fit_truths.parquet"),
                                  columns=["qid"])
        fit_rows = fit_qids.join(fit, on="qid", validate="1:1")
        if len(fit_rows) != len(fit_qids) or len(fit_qids) != 7500:
            raise ValueError("missing actual formula fitting or early-selection ancestry")
        v7_source_path = _one_input(inputs, _read(inputs, _one_input(inputs, plan, "nomination.json")), "report.json")
        v7_source = _read(inputs, v7_source_path)
        v7_ancestry = pl.concat([fit.select(FAMILIES), _calibration(data, inputs, selection, v7_source)])
        sources = {"formula-picker": receipt.file_digest(formula_path), "substructure-v7": receipt.file_digest(v7_source_path)}
        tables = {"formula-picker": formula_scores(details, forms),
                  "substructure-v7": details.select(*DRAWING, right_substructure_rank="source_rank",
                                                     right_substructure_ll="substructure_ll").with_columns(
                      wrong_substructure_rank=pl.lit(None, pl.UInt32), wrong_substructure_ll=pl.lit(None, pl.Float32),
                  )}
        for producer, checkpoint, exposure in (("substructure-v7", v7_checkpoint, v7_ancestry),
                                                ("formula-picker", formula_checkpoint, fit_rows)):
            issued = issuance(owners, checkpoint, formula=producer == "formula-picker")
            issued.write_parquet(stage / f"{producer}-issued.parquet")
            _exposure(exposure, recipients, checkpoint).write_parquet(stage / f"{producer}-ancestry.parquet")
        for producer, root in native.items():
            rows, issued, ancestry, origin = _native(inputs, data, prepared, prep, root, producer,
                                                     details, owners, fit, recipients)
            tables[producer] = rows
            issued.write_parquet(stage / f"{producer}-issued.parquet")
            (stage / f"{producer}-ancestry.parquet").symlink_to(ancestry)
            sources[producer] = receipt.file_digest(origin)
        right_terms = details.join(owners.select("qid", n=pl.col("spectra").list.len()), on="qid", validate="m:1")["n"].sum()
        details.select(*DRAWING, substructure_rank="source_rank").write_parquet(stage / "slate.parquet")
        for producer, rows in tables.items():
            rows.write_parquet(stage / f"{producer}.parquet")
        result = {
            "format": FORMAT, "checkpoint_scope": PLATEAU_SCOPE, "selection_views": "right_only",
            "fold": FOLD, "part": prep["part"], "cap": CAP, "rows": len(details), "owners": len(owners),
            "right_physical_terms": right_terms, "prepared": receipt.file_digest(prepared_path),
            "nomination": inputs.digests, "sources": sources, "usage": scope.report(),
            "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()},
        }
        if exact:
            result["candidate_law"] = TOP5_K128
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    for name in ("slate", "prepared", "physics", "forward", "out"):
        parser.add_argument(f"--{name}", type=Path, required=name != "forward")
    print(json.dumps(assemble(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
