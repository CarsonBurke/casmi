"""Replay the archived raw NP500 permutation on the fixed right Top3 drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_held_features import CAP, _scores
from scripts.specworld.assemble_union_native_features import DRAWING, conditioned_v7_ranks
from scripts.specworld.assemble_union_plateau_features import _artifact, _read
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.held_formula_top3 import PANEL_SPEC, POLICY, REFERENCE, ROOT, SLATE_FORMAT, V7
from scripts.specworld.nominate_union_v7_fold import paired_scores
from scripts.specworld.score_union_forward_v4 import PRODUCERS
from scripts.specworld.score_union_physics_v5 import KEY
from scripts.specworld.substructure_families import BITS, ExtraCatalogue
from scripts.specworld.substructure_nominate import QUERY, V7_ROLES_SHA
from scripts.specworld.substructure_source import FEATURES, SourceFeatures
from scripts.specworld.union_native_stock import NP500_ARCHIVE, NP500_RAW_SCOPE, np500_raw_bags

PANEL = "np500-k128"
ARCHIVED_SPECTRA = "8dae0178bbb6c9a92a2fc574bc87be91e29dcbdb7b273d9ae799274cd84db8c0"
STOCK_V7 = "dd69efd8e6ad3802f14f8e828b6925c2ae9db597853e041b37b3640c89246939"


def _fixed(data: Path, slate: Path, inputs: Inputs):
    manifest = _read(inputs, slate / "manifest.json")
    if (manifest["format"] != SLATE_FORMAT or manifest["panel"] != PANEL or manifest["policy"] != POLICY
            or manifest["queries"] != 500 or manifest["limit"] < CAP or manifest["nomination_origin"] != "native"):
        raise ValueError("expected the complete NP500 Top3 nominee slate")
    owners = pl.read_parquet(_artifact(inputs, slate, manifest, "queries.parquet")).sort("qid")
    details = (pl.read_parquet(_artifact(inputs, slate, manifest, "slate.parquet"))
               .filter(pl.col("source_rank") <= CAP).sort(KEY))
    if details.select(KEY).is_duplicated().any() or details.join(owners, on=QUERY, how="anti").height:
        raise ValueError("invalid fixed NP500 exact-key drawings")
    wrong, swap = np500_raw_bags(data, owners)
    directory = data / NP500_ARCHIVE
    for name, file in (("partners", "perm.parquet"), ("right", "table/queries.parquet"),
                       ("wrong", "table_perm/queries.parquet")):
        inputs.bind(directory / file, swap["inputs"][name])
    scored = [(Path(path), digest) for path, digest in manifest["inputs"].items() if path.endswith("/nomination.json")]
    if len(scored) != 1:
        raise ValueError("fixed NP500 slate must bind one exact V7 calibration")
    issued = _read(inputs, *scored[0])
    source = check_unsealed(data / V7 / "eval/report.json")
    inputs.bind(source, issued["inputs"][str(source)])
    return owners, details, wrong, swap


def prepare(data: Path, slate: Path, out: Path) -> dict:
    from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES

    data, slate, out = map(check_unsealed, (data, slate, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    owners, details, wrong, swap = _fixed(data, slate, inputs)
    base = data / REFERENCE
    old = _read(inputs, base / "prep.json", ARCHIVED_SPECTRA)
    model = _read(inputs, data / V7 / "encoded/encode.json", STOCK_V7)
    checkpoint = inputs.bind(data / V7 / "fit/ema.pt", model["checkpoint"])
    archive = check_unsealed(data / NP500_ARCHIVE / "table_perm/queries.parquet")
    if old["inputs"][str(archive)] != swap["inputs"]["wrong"] or old["queries"] != model["queries"]:
        raise ValueError("V7 wrong contexts do not bind the exact archived raw permutation")
    roles = (pl.read_parquet(inputs.bind(base / "query-roles.parquet", V7_ROLES_SHA), columns=QUERY)
             .with_row_index("input_row").filter(pl.col("panel") == "np500-table_perm")
             .drop("panel").sort("qid"))
    if not roles["qid"].equals(owners["qid"]) or not roles["bag_id"].equals(roles["qid"]):
        raise ValueError("archived wrong V7 rows do not name the same recipient identities")
    requests = (details.select("qid", "formula").unique().sort("qid", "formula")
                .join(roles.select("qid", "input_row"), on="qid", validate="m:1", maintain_order="left"))
    selected = requests["input_row"].unique(maintain_order=True)
    requests = (requests.join(selected.to_frame().with_row_index("query_row"), on="input_row",
                             validate="m:1", maintain_order="left").drop("input_row"))
    source = inputs.bind(base / "spectral-inputs.npz", model["spectra"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        with np.load(source, allow_pickle=False) as array:
            np.savez(stage / "spectral-inputs.npz", **{name: array[name][selected.to_numpy()] for name in DENSE_NAMES[1:]})
        requests.write_parquet(stage / "queries.parquet")
        report = {"format": NP500_RAW_SCOPE, "inputs": inputs.digests, "swap": swap, "owners": len(wrong),
                  "formula_lanes": len(requests), "checkpoint_path": str(checkpoint), "checkpoint": model["checkpoint"],
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}, "usage": scope.report()}
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def _donor_formula(data: Path, inputs: Inputs, details: pl.DataFrame, owners: pl.DataFrame, swap: dict):
    folder, stamp, _, _ = PANEL_SPEC[PANEL]
    model = data / ROOT / "formula-picker" / folder
    proof = _read(inputs, model / "prediction.json", stamp)
    if proof["config"]["queries"] != len(owners):
        raise ValueError("raw formula replay needs the complete served NP500 formula tape")
    partners = pl.read_parquet(inputs.bind(data / NP500_ARCHIVE / "perm.parquet", swap["inputs"]["partners"]),
                               columns=["qid", "partner"]).cast({"qid": pl.Int64, "partner": pl.Int64})
    full = pl.read_parquet(_artifact(inputs, model, proof, "ranks.parquet"),
                           columns=["qid", "formula", "rank", "posterior"])
    donor = partners.join(full.rename({"qid": "partner"}), on="partner", how="inner")
    evidence = details.select("qid", "formula").unique().join(
        donor.select("qid", "formula", wrong_rank="rank", wrong_posterior="posterior"),
        on=["qid", "formula"], how="left", validate="1:1",
    ).sort("qid", "formula")
    return evidence, partners.rename({"partner": "swap_qid"})


def assemble(data: Path, slate: Path, prep: Path, encoded: Path, native: Path, out: Path) -> dict:
    data, slate, prep, encoded, native, out = map(check_unsealed, (data, slate, prep, encoded, native, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    owners, details, _, swap = _fixed(data, slate, inputs)
    plan = _read(inputs, prep / "manifest.json")
    model = _read(inputs, encoded / "encode.json")
    if (plan["format"] != NP500_RAW_SCOPE or plan["swap"] != swap
            or any(plan["inputs"].get(k) != v for k, v in inputs.digests.items() if k not in {
                str(prep / "manifest.json"), str(encoded / "encode.json"),
            })
            or model["formula_lanes"] != plan["formula_lanes"] or model["checkpoint"] != plan["checkpoint"]
            or model["spectra"] != plan["outputs"]["spectral-inputs.npz"]
            or model["formula_requests"] != plan["outputs"]["queries.parquet"]):
        raise ValueError("wrong-spectrum slopes changed the exact raw acquisition or formula menu")
    stock_source = _read(inputs, data / V7 / "eval/report.json")
    if stock_source["features"] != list(FEATURES):
        raise ValueError("stock V7 source calibration changed")
    beta = np.asarray(stock_source["coef"], dtype=np.float64)
    catalogue = FormulaCatalogue(inputs).store
    resolved = pl.read_parquet(_artifact(inputs, prep, plan, "queries.parquet")).with_row_index("lane")
    rows = details.join(resolved.select("qid", "formula", "lane"), on=["qid", "formula"],
                        validate="m:1", maintain_order="left")
    if not rows.select(DRAWING).equals(details.select(DRAWING)):
        raise ValueError("a fixed right drawing has no wrong V7 formula likelihood")
    weights = np.load(inputs.bind(encoded / "query-weights.npy", model["weights"]), mmap_mode="r", allow_pickle=False)
    if weights.shape != (plan["formula_lanes"], BITS) or weights.dtype != np.float32:
        raise ValueError("wrong-spectrum V7 slope geometry changed")
    raw, served = paired_scores(catalogue, ExtraCatalogue(catalogue), rows["isomer_row"].to_numpy(),
                               rows["lane"].to_numpy(), weights, SourceFeatures(inputs), beta)
    formula, partners = _donor_formula(data, inputs, details, owners, swap)
    # A lane outside the donor's measured formula window has no posterior evidence.
    # During rank allocation only, give these lanes zero mass when any lane is supported.
    order = formula.with_columns(
        wrong_rank=pl.coalesce("wrong_rank", pl.col("formula").rank("dense").over("qid")),
        wrong_posterior=pl.when(pl.col("wrong_posterior").is_not_null().any().over("qid"))
        .then(pl.col("wrong_posterior").fill_null(0.)).otherwise(1. / pl.len().over("qid")),
    )
    rows = rows.with_columns(wrong_substructure_score=pl.Series(served)).join(
        partners, on="qid", validate="m:1", maintain_order="left",
    )
    rows = conditioned_v7_ranks(rows, order)
    features = rows.select(*DRAWING, substructure_rank="wrong_source_rank").with_columns(
        substructure_ll=pl.Series(raw),
    )
    forms = rows.select("qid", "formula").join(formula, on=["qid", "formula"], how="left", validate="m:1",
                                               maintain_order="left")
    features = features.hstack(forms.select(formula_rank="wrong_rank", formula_logp=pl.col("wrong_posterior").log()))
    physical = _read(inputs, native / "manifest.json")
    if (physical["checkpoint_scope"] != NP500_RAW_SCOPE or physical["spectra"]["raw_permutation"] != swap
            or physical["inputs"][str(slate / "manifest.json")] != receipt.file_digest(slate / "manifest.json")
            or physical["rows"] != len(features)):
        raise ValueError("wrong-spectrum native preparation changed the fixed drawings or donor bags")
    scores = {}
    for producer in PRODUCERS:
        values, scores[producer] = _scores(inputs, data, native, physical, producer, owners.select("qid"), details)
        features = features.with_columns(values)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "features"
        stage.mkdir()
        features.write_parquet(stage / "features.parquet")
        owners.select("qid").write_parquet(stage / "queries.parquet")
        result = {"format": NP500_RAW_SCOPE, "rows": len(rows), "owners": len(owners), "swap": swap,
                  "formula_observed_rows": features["formula_rank"].is_not_null().sum(), "inputs": inputs.digests,
                  "native": scores, "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, names in (("prepare", ("slate", "out")),
                        ("assemble", ("slate", "prep", "encoded", "native", "out"))):
        command = sub.add_parser(mode)
        command.add_argument("--data", type=Path, default=Path("data"))
        for name in names:
            command.add_argument(f"--{name}", type=Path, required=True)
    params = vars(parser.parse_args())
    build = {"prepare": prepare, "assemble": assemble}[params.pop("mode")]
    print(json.dumps(build(**params)), flush=True)


if __name__ == "__main__":
    main()
