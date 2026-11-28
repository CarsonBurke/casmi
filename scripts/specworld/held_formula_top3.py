"""Stage sealed raw-panel Top3 formula requests and issue the shared V7 global K."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.formula_picker_panels import ARCHIVES, WIDE
from scripts.specworld.substructure_nominate import QUERY, exclusions, unsealed_path

ROOT = Path("tmp/ranker_union_20261128")
REFERENCE = Path("tmp/specworld_substructure_v3_20261127/families/prep")
V7 = Path("tmp/specworld_substructure_v7_20261127")
FORMULA_LIMIT = 3
FORMULA_LIMITS = (3, 5)
POLICY = "posterior_rank"
PREP_FORMAT = "casmi-specworld-held-top3-v7-prep-v1"
SLATE_FORMAT = "casmi-specworld-held-top3-v7-slate-v1"
PANEL_SPEC = {
    "w1": ("w1-stock", "dde474c47ae57dae4d289b8894144f1c567b543e5afcd5c1fe0b60220d04eeca",
           "eval/w1", "e73fc8026f7a09346a11bacb1a5e998af85f33917766e149b07383c8f1b6caa5"),
    "h1-k128": ("h1-stock", "e55e48f823da0f56053386700d917d21ad76cb231351a7e95c5c0001a368d625",
                "eval-bounded/h1-k128", "410656718e8d067245d501e3605ddaed59d3f85e44390c8249c1d0cd678410fa"),
    "np500-k128": ("np500-stock", "e139a35bc91ccde3cee028fab4bf491e01697ed1b5a0806c0e5ebee4d52efc11",
                   "eval-bounded/np500-k128", "9e541d6f555b14e9ce91696844fb3fe301beb97b3523503539df7365cf5678a8"),
}
RESERVE = "plateau-reserve"
RESERVE_SHA = "76ce72fced1fbc54cb354f5b00829e66c1119f15bcf216f3ecd23d07b0f2999f"
STOCK_FORMULA = Path("tmp/c3_formula_fit_20261125")
SELECTOR_READ_FORMAT = "casmi-formula-selector-score-v1"
SELECTOR_FEATURE_FORMAT = "casmi-formula-selector-features-v1"
SELECTOR_MASS = ROOT / "isotope-lattice-selector/held-mass"
SELECTOR_MASS_SHA = "91373c3ffc61945dec7134a316143b87c218c1a18b2bd0643967cfbe53114088"
SELECTOR_LANES = {"h1-k128": "h1-k128", "w1-raw": "w1", "w1-legacy-mass": "w1"}
RANK_FIELDS = ("qid", "formula", "rank", "posterior")


def _bound(inputs: Inputs, path: Path, expected: dict | str | None = None) -> Path:
    return inputs.bind(check_unsealed(path), expected)


def _read(inputs: Inputs, path: Path, expected: dict | str | None = None) -> dict:
    return json.loads(_bound(inputs, path, expected).read_text())


def _selector_ranks(data: Path, read: Path, panel: str, roster: pl.DataFrame, observation: dict, inputs: Inputs):
    """Project the blind formula tape and prove its held geometry independently."""
    score = _read(inputs, read)
    lane = score.get("lane")
    if score.get("format") != SELECTOR_READ_FORMAT or SELECTOR_LANES.get(lane) != panel:
        raise ValueError("selector read does not address the requested held panel and mass regime")
    authority = check_unsealed(data / SELECTOR_MASS / "manifest.json")
    roles = _read(inputs, authority, SELECTOR_MASS_SHA)
    role = roles["panels"][lane]
    if any(role[key] != observation[key] for key in ("raw_store", "physical")):
        raise ValueError("selector mass authority has different raw physical evidence")
    expected_window = "signed_query_mass" if lane == "w1-legacy-mass" else "measured_acquisitions"
    reference = score["feature_lane"]
    feature_path, digest = Path(reference["path"]), reference["manifest"]
    if feature_path.name != "manifest.json" or score["inputs"].get(str(feature_path)) != digest:
        raise ValueError("selector read does not bind one feature geometry witness")
    features = _read(inputs, feature_path, digest)
    raw = {"raw": role["raw_store"], "files": role["physical"]}
    authority_query = check_unsealed(authority.parent / lane / "queries.parquet")
    query_digest = role["outputs"]["queries.parquet"]
    if ((features["format"], features["lane"], features["feature_scope"], features["neutral_window"], features["ppm"])
            != (SELECTOR_FEATURE_FORMAT, lane, "label-free-deterministic", expected_window, 20.)
            or features["queries"] != len(roster) or features["physical_source"] != raw
            or Path(features["role_receipt"]) != authority or Path(features["query_roster"]) != authority_query
            or features["inputs"].get(str(authority)) != receipt.file_digest(authority)
            or features["inputs"].get(str(authority_query)) != query_digest
            or score["inputs"].get(str(authority_query)) != query_digest):
        raise ValueError("selector features do not bind the signed physical roster and neutral window")
    columns = [*roster.columns, "query_mass"]
    signed = pl.read_parquet(_bound(inputs, authority_query, query_digest), columns=columns).sort("qid")
    witness = pl.read_parquet(_bound(inputs, feature_path.parent / "queries.parquet",
                                    features["outputs"]["queries.parquet"]), columns=columns).sort("qid")
    if not witness.equals(signed) or not signed.select(roster.columns).equals(roster):
        raise ValueError("selector feature roster changed the ordered physical scans")
    owners_path = _bound(inputs, read.parent / "queries.parquet", score["outputs"]["queries.parquet"])
    if not pl.read_parquet(owners_path).equals(roster.select("qid")):
        raise ValueError("selector rank issuance must retain every held owner")
    path = _bound(inputs, read.parent / "ranks.parquet", score["outputs"]["ranks.parquet"])
    fields = set(pl.read_parquet_schema(path))
    if not set(RANK_FIELDS).issubset(fields) or fields - {*RANK_FIELDS, "score"}:
        raise ValueError("selector rank tape contains columns outside the blind formula contract")
    ranks = pl.read_parquet(path, columns=RANK_FIELDS)
    if (ranks.join(roster.select("qid"), on="qid", how="anti").height
            or lane == "w1-legacy-mass"
            and ranks.join(signed.filter(pl.col("query_mass").is_null()).select("qid"), on="qid", how="semi").height):
        raise ValueError("selector emitted a formula outside the signed measured window")
    return ranks, {"lane": lane, "read": inputs.digests[str(read.resolve())],
                   "features": digest, "geometry": query_digest, "mass_window": expected_window}


def _panel_roles(data: Path, panel: str, inputs: Inputs, selector_read: Path | None = None):
    formula_dir, formula_sha, stage_dir, stage_sha = PANEL_SPEC[panel]
    expected, wide_sha, raw, _ = ARCHIVES[panel]
    raw = check_unsealed(data / raw)
    observations = data / ROOT / "formula-picker-panels/score"
    observation = _read(inputs, observations / "manifest.json",
                        "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e")["panels"][panel]
    if Path(observation["raw_store"]) != raw:
        raise ValueError("formula prediction differs from the signed physical query roster")
    if selector_read is None:
        reference = data / ROOT / "formula-picker" / formula_dir
        predictor = _read(inputs, reference / "prediction.json", formula_sha)
        if (predictor["inputs"]["query_roster"] != observation["outputs"]["queries.parquet"]
                or predictor["config"]["queries"] != expected):
            raise ValueError("archived formula prediction differs from the signed physical query roster")
        stamps = predictor["config"]["physical"]
        if any(stamps[name] != stamp for name, stamp in observation["physical"].items()):
            raise ValueError("formula and signed observations use differing acquisition input")
    else:
        stamps = observation["physical"]
    for name, stamp in stamps.items():
        if receipt.raw_file_identity(check_unsealed(raw / name)) != stamp:
            raise ValueError(f"the matched raw precursor or scan file changed: {name}")
    roster_file = _bound(inputs, observations / panel / "queries.parquet", observation["outputs"]["queries.parquet"])
    roster = pl.read_parquet(roster_file, columns=["qid", "bag_id", "spectra"]).sort("qid")
    if len(roster) != expected or roster["qid"].n_unique() != expected or roster["bag_id"].n_unique() != expected:
        raise ValueError("invalid frozen physical query roster")
    # The previously scored native stages prove the right-view physics scan coordinates.
    wide_path = data / WIDE / f"{panel}-input/input.json"
    wide = _read(inputs, wide_path, wide_sha)
    if Path(wide["stores"]["query_store"]["path"]) != raw:
        raise ValueError("native stage guard and formula policy do not use the same raw scan store")
    stage_path = data / "tmp/path_ion_fit_20261126" / stage_dir / "manifest.json"
    stage = _read(inputs, stage_path, stage_sha)
    rebind = _bound(inputs, data / ROOT / "physics-v5/device-rebind.json")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind))
    bags = _bound(inputs, stage_path.parent / "bags.parquet")
    if receipt.file_identity(bags) != stage["outputs"]["bags.parquet"]:
        raise ValueError("native staged bag identity changed")
    staged = (pl.read_parquet(bags, columns=roster.columns).cast(roster.schema)
              .join(roster.select("qid", "bag_id"), on=["qid", "bag_id"], how="semi").sort("qid"))
    if not staged.equals(roster):
        raise ValueError("the formula roster and prior native scoring stage use different physical scans")
    spectra = check_unsealed(Path(stage["spectra"]))
    for name, stamp in stage["spectra_stamps"].items():
        if receipt.file_identity(check_unsealed(spectra / name)) != stamp:
            raise ValueError(f"native scorer physical acquisition array changed: {name}")
    stage_binding = {"raw": str(raw), "packed_spectra": str(spectra),
                     "raw_stamps": stamps, "packed_stamps": stage["spectra_stamps"],
                     "stock_stage": receipt.file_digest(stage_path)}
    if selector_read is None:
        ranks = pl.read_parquet(_bound(inputs, reference / "ranks.parquet", predictor["outputs"]["ranks.parquet"]),
                                columns=RANK_FIELDS)
    else:
        ranks, source = _selector_ranks(data, selector_read, panel, roster, observation, inputs)
        stage_binding["formula_selector"] = source
    return roster.with_columns(panel=pl.lit(panel)).select(*QUERY, "spectra"), ranks, stage_binding


def held_requests(physical: pl.DataFrame, ranks: pl.DataFrame,
                  formula_limit: int = FORMULA_LIMIT) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Share the training formula prefix and compact the separate encode rows."""
    from scripts.specworld.encode_union_v7_fold import issue_lanes

    roles = physical.sort("qid")
    prefix = ranks.select(pl.col("qid").cast(pl.Int64), "formula", pl.col("rank").cast(pl.UInt32),
                          pl.col("posterior").cast(pl.Float64)).filter(pl.col("rank") <= 5)
    ranked = issue_lanes(roles, prefix, formula_limit=formula_limit)
    active = roles.join(ranked.select("qid"), on="qid", how="semi", maintain_order="left").with_row_index("query_row")
    lanes = (active.select(*QUERY, "query_row").join(ranked, on="qid", how="inner", validate="1:m")
             .sort("query_row", "formula_rank"))
    return active, lanes


def scored_slate(lanes: pl.DataFrame, offers: pl.DataFrame, mask: pl.DataFrame, limit: int) -> pl.DataFrame:
    """Apply the exact shared global cap after proving every nomination is legal."""
    from scripts.specworld.nominate_union_v7_fold import ordinal
    from scripts.specworld.substructure_multiformula import _allocation_rows

    valid = (pl.col("source_rank").le(limit) & pl.col("substructure_score").is_finite()
             & pl.col("substructure_ll").is_finite() & pl.col("isomer_row").ge(0))
    if (offers.join(mask, on=[*QUERY, "metric_key"], how="semi").height
            or not offers.schema["isomer_row"].is_integer() or offers.filter(~valid.fill_null(False)).height):
        raise ValueError("nomination contains a masked key or violates the fixed lane law")
    return ordinal(_allocation_rows(lanes, offers, limit), limit).sort("qid", "metric_key")


def reserve_primary_roles(reserve: pl.DataFrame, native: pl.DataFrame) -> pl.DataFrame:
    """Return only the literal native right-view acquisition identifiers."""
    primary = native.filter((pl.col("lane") == "selection") & (pl.col("variant") == "primary")).select(
        pl.col("mol_id").cast(pl.Int64).alias("qid"), pl.col("qid").alias("reserve_qid"), "bag_id",
        pl.col("spectra").alias("native_spectra"),
    )
    scored = reserve.select("qid", "reserve_qid", "spectra", "spec_ids").join(
        primary, on=["qid", "reserve_qid"], how="left", validate="1:1", maintain_order="left",
    )
    if (scored["bag_id"].null_count() or scored["bag_id"].is_duplicated().any()
            or scored.filter(pl.col("spectra") != pl.col("native_spectra")).height):
        raise ValueError("plateau reserve owners do not match the archive's primary physical scans")
    return scored.drop("native_spectra").with_columns(
        panel=pl.lit(RESERVE), bag_id=pl.col("bag_id").cast(pl.Int64),
    ).sort("qid")


def _reserve_guard(roles, families, fits, fit_scans, scaffolds):
    owners = fits.select("qid").unique()
    witnessed = owners.join(scaffolds, on="qid", validate="1:1")
    model_families = witnessed.filter(pl.col("scaffold") != "").select(
        pl.concat_str(pl.lit("murcko:"), "scaffold").alias("family"),
    )
    if (len(witnessed) != len(owners) or roles.join(owners, on="qid", how="semi").height
            or families.join(model_families, on="family", how="semi").height
            or roles["spectra"].explode(empty_as_null=False).is_in(fit_scans.implode()).any()):
        raise ValueError("stock formula fit or early selection overlaps the plateau reserve")


def prepare_reserve(data: Path, limit: int, out: Path, formula_limit: int = FORMULA_LIMIT) -> dict:
    from casmi.spectra import SpectrumStore
    from scripts.editsearch.c3_formula_predict import predict
    from scripts.iso_rag.held_donors import attach_donors
    from scripts.neuralms.fitdata import V4_CORPUS
    from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES, FIT_PACK, query_rows
    from scripts.specworld.substructure_data import cached_fingerprints
    from scripts.specworld.substructure_families import expanded_fingerprints
    from scripts.specworld.substructure_source import NATIVE_SHA, REFERENCE_SHA, CalibrationDonors
    from scripts.specworld.union_family_routes import SCAFFOLDS

    data, out = check_unsealed(data), check_unsealed(out)
    if not 1 <= limit <= 512 or formula_limit not in FORMULA_LIMITS or out.exists():
        raise ValueError("choose one new plateau directory and shared K up to 512")
    inputs = Inputs()
    selection = data / ROOT / "selection-roles"
    selected = _read(inputs, selection / "manifest.json", RESERVE_SHA)
    held = data / "tmp/iso_rag_20261124"
    native, reference = held / "held-roster", held / "held-reference"
    stage = _read(inputs, native / "manifest.json", NATIVE_SHA)
    donors_info = _read(inputs, reference / "manifest.json", REFERENCE_SHA)
    parent = selected["inputs"]["selection_manifest"]
    if stage["inputs"]["selection"] != parent or donors_info["inputs"]["selection"] != parent:
        raise ValueError("plateau reserve and measured donors do not use the same selection protocol")
    bags = pl.read_parquet(_bound(inputs, native / "bags.parquet", stage["outputs"]["bags.parquet"]),
                           columns=["qid", "bag_id", "mol_id", "spectra", "lane", "variant"])
    roster = pl.read_parquet(_bound(inputs, selection / "queries.parquet", selected["outputs"]["queries.parquet"]))
    roles = reserve_primary_roles(roster, bags)
    families = pl.read_parquet(_bound(inputs, selection / "keys.parquet", selected["outputs"]["keys.parquet"]),
                               columns=["qid", "family"])
    if (len(roles) != 134 or not families["qid"].sort().equals(roles["qid"])
            or roles["spectra"].list.len().sum() != 364):
        raise ValueError("the independent plateau denominator changed")
    formula = data / STOCK_FORMULA
    fit = _read(inputs, formula / "fit/manifest.json", "a27cba95f0b1f1888b7bdef6b78f9a24fda5ea5f3a315b60487d90cb886dc9cc")
    feature = _read(inputs, formula / "features/manifest.json", fit["inputs"]["features"])
    fit_roles = pl.read_parquet(_bound(inputs, formula / "features/fit_truths.parquet",
                                      feature["outputs"]["fit_truths.parquet"]), columns=["qid"])
    fit_roster = _read(inputs, formula / "roster/manifest.json", feature["inputs"]["roster"])
    fit_scans = pl.read_parquet(_bound(inputs, formula / "roster/scans.parquet",
                                      fit_roster["outputs"]["scans.parquet"]), columns=["spectrum_row"])["spectrum_row"]
    scaffold = (pl.read_parquet(_bound(inputs, data / SCAFFOLDS, selected["inputs"]["scaffolds"]),
                                columns=["mol_id", "scaffold"]).select(
        pl.col("mol_id").cast(pl.Int64).alias("qid"), "scaffold",
    ))
    _reserve_guard(roles, families, fit_roles, fit_scans, scaffold)
    observed = pl.read_parquet(_bound(inputs, reference / "queries.parquet", donors_info["outputs"]["queries.parquet"]))
    donor_rows = pl.read_parquet(_bound(inputs, reference / "donors.parquet", donors_info["outputs"]["donors.parquet"]))
    attached = attach_donors(bags, observed, donor_rows)
    donors = (attached.join(roles.select(pl.col("bag_id").cast(attached.schema["bag_id"]), "qid"),
                            on="bag_id", validate="m:1").sort("qid", "rank"))
    fit_pack = _read(inputs, data / FIT_PACK.relative_to("data"),
                     "a18e26f51ca592601bde8336e9417ba0f03b88d5f324bfd6c71c7cb5f980aa20")
    fit_directory = data / V4_CORPUS.relative_to("data")
    fit_corpus = _read(inputs, fit_directory / "manifest.json", fit_pack["binding"]["corpus"])
    fit_donors = pl.read_parquet(_bound(inputs, fit_directory / "donor-members.parquet",
                                       fit_corpus["outputs"]["donor-members.parquet"]), columns=["spectra"])
    if not donors["lib_row"].is_in(fit_donors["spectra"].explode(empty_as_null=False).implode()).all():
        raise ValueError("a plateau donor left the signed V4 reference bank")
    model = _read(inputs, data / V7 / "encoded/encode.json",
                  "dd69efd8e6ad3802f14f8e828b6925c2ae9db597853e041b37b3640c89246939")
    stock_checkpoint = _bound(inputs, data / V7 / "fit/ema.pt", model["checkpoint"])
    frozen = _read(inputs, data / REFERENCE / "prep.json",
                   "8dae0178bbb6c9a92a2fc574bc87be91e29dcbdb7b273d9ae799274cd84db8c0")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        dst = Path(scratch) / "top3"
        dst.mkdir()
        prior = _read(inputs, data / WIDE / "w1-input/input.json", ARCHIVES["w1"][1])["stores"]["query_store"]
        prior_measurement = _read(
            inputs, data / ROOT / "formula-picker/w1-stock/prediction.json", PANEL_SPEC["w1"][1],
        )["config"]["physical"]
        stores = {}
        for role, spec in donors_info["stores"].items():
            root = check_unsealed(Path(spec["path"]))
            if role == "query_store" and spec == prior and set(spec["files"]) == set(prior_measurement):
                # The raw corpus was checked at formula-prediction time on these exact files.
                if any(receipt.raw_file_identity(check_unsealed(root / name)) != stamp
                       for name, stamp in prior_measurement.items()):
                    raise ValueError("the already verified raw corpus generation changed")
            else:
                for name, digest in spec["files"].items():
                    _bound(inputs, root / name, digest)
            stores[role] = SpectrumStore(root)
        raw, lib = (stores[role] for role in ("query_store", "reference_store"))
        scan = roles["spectra"].explode(empty_as_null=False).to_numpy()
        meta = pl.read_parquet(raw.path / "meta.parquet", columns=["spec_id", "mol_id"])
        if (not np.array_equal(meta["spec_id"].gather(scan), roles["spec_ids"].explode(empty_as_null=False))
                or not np.array_equal(meta["mol_id"].gather(scan), roles["qid"].repeat_by(
                    roles["spectra"].list.len()).explode(empty_as_null=False))):
            raise ValueError("reserve raw scan ordinals do not match their frozen acquisition IDs")
        physical = roles.select(*QUERY, "spectra")
        physical.write_parquet(dst / "physical.parquet")
        predict(queries=dst / "physical.parquet", spectra=raw.path, fitted=formula / "fit",
                features=formula / "features", index=check_unsealed(data / "e2s/isomers"), out=dst / "formula",
                prefix=formula_limit)
        ranks = pl.read_parquet(dst / "formula/ranks.parquet", columns=["qid", "formula", "rank", "posterior"])
        active, lanes = held_requests(physical, ranks, formula_limit)
        if lanes.is_empty():
            raise ValueError("the reserve has no label-free formula hypotheses")
        qscan = donors["query_row"].to_numpy()
        dscan = donors["lib_row"].to_numpy()
        eligible = ((raw.adduct_id[qscan] >= 0) & (lib.adduct_id[dscan] >= 0)
                    & (np.asarray(raw.adducts.names)[raw.adduct_id[qscan]] ==
                       np.asarray(lib.adducts.names)[lib.adduct_id[dscan]]))
        donors = donors.filter(eligible).join(active.select("qid"), on="qid", how="semi")
        donor_ord = donors["lib_row"].unique().sort().to_numpy()
        canonical = pl.read_parquet(_bound(inputs, data / "corpus/structures.parquet", fit_pack["binding"]["structures"]),
                                    columns=["mol_id", "smiles"])
        donor_owners = lib.mol_id[donor_ord]
        if not np.array_equal(canonical["mol_id"].gather(donor_owners), donor_owners):
            raise ValueError("the reserve's donor owners lack exact corpus drawings")
        drawings = canonical["smiles"].gather(donor_owners)
        fingerprints = expanded_fingerprints(drawings, cached_fingerprints)
        contexts = (active.join(lanes.filter(formula_rank=1).select("qid", pl.col("formula").alias("truth_formula")),
                                on="qid", validate="1:1", maintain_order="left").to_dicts())
        # query_rows has a historical formula field. Its blind placeholder is discarded.
        fields = query_rows(raw, contexts, CalibrationDonors(lib, donors), donor_ord, fingerprints, fit_pack["vocab"])
        np.savez(dst / "spectral-inputs.npz", **dict(zip(DENSE_NAMES[1:], fields[1:], strict=True)))
        lanes.write_parquet(dst / "queries.parquet")
        empty_mask = physical.select(QUERY).head(0).with_columns(metric_key=pl.lit(None, dtype=pl.String))
        for name in ("catalogue-exclusions.parquet", "active-catalogue-exclusions.parquet"):
            empty_mask.write_parquet(dst / name)
        files = ("physical.parquet", "queries.parquet", "catalogue-exclusions.parquet",
                 "active-catalogue-exclusions.parquet", "spectral-inputs.npz", "formula/prediction.json",
                 "formula/ranks.parquet", "formula/queries.parquet")
        info = {
            "format": PREP_FORMAT, "panel": RESERVE, "policy": POLICY, "global_limit": limit,
            "formula_limit": formula_limit, "inputs": inputs.digests, "scope": scope.report(),
            "checkpoint": model["checkpoint"], "checkpoint_path": str(stock_checkpoint),
            "whole_fp_stamp": frozen["whole_fp_stamp"],
            "physical_sources": {"raw": str(raw.path), "selection": receipt.file_digest(selection / "manifest.json"),
                                 "raw_stamps": {name: receipt.raw_file_identity(raw.path / name)
                                                for name in donors_info["stores"]["query_store"]["files"]}},
            "queries": len(physical), "queries_encoded": len(active), "formula_lanes": len(lanes),
            "outputs": {name: receipt.file_digest(dst / name) for name in files},
        }
        receipt.write(dst / "prep.json", info)
        dst.rename(out)
    return info


def prepare(data: Path, panel: str, limit: int, out: Path, selector_read: Path | None = None,
            formula_limit: int = FORMULA_LIMIT) -> dict:
    from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES
    from scripts.specworld.substructure_nominate import V7_ROLES_SHA

    inputs = Inputs()
    data, out = check_unsealed(data), check_unsealed(out)
    if not 1 <= limit <= 512 or formula_limit not in FORMULA_LIMITS or out.exists():
        raise ValueError("choose one new held output directory and shared K up to 512")
    roster, ranks, physical = _panel_roles(data, panel, inputs, selector_read)
    active, lanes = held_requests(roster, ranks, formula_limit)
    if lanes.is_empty():
        raise ValueError("no stock formula hypothesis on the frozen evaluation panel")
    reference = data / REFERENCE
    index = _read(inputs, reference / "prep.json", "8dae0178bbb6c9a92a2fc574bc87be91e29dcbdb7b273d9ae799274cd84db8c0")
    if physical["stock_stage"] not in index["inputs"].values():
        raise ValueError("the frozen V7 encoder context does not bind this physical stage")
    model = _read(inputs, data / V7 / "encoded/encode.json",
                  "dd69efd8e6ad3802f14f8e828b6925c2ae9db597853e041b37b3640c89246939")
    stock_checkpoint = _bound(inputs, data / V7 / "fit/ema.pt", model["checkpoint"])
    roles = pl.read_parquet(_bound(inputs, reference / "query-roles.parquet", V7_ROLES_SHA), columns=QUERY)
    if len(roles) != model["queries"] or roles.select(QUERY).is_duplicated().any():
        raise ValueError("frozen V7 physical reference has ambiguous row identities")
    if roster.join(roles, on=QUERY, how="anti").height:
        raise ValueError("one or more signed raw spectrum bags lack native V7 context")
    rows = (active.join(roles.with_row_index("input_row"), on=QUERY, validate="1:1", maintain_order="left")
            .sort("query_row")["input_row"].to_numpy())
    spectrum_path = _bound(inputs, reference / "spectral-inputs.npz", model["spectra"])
    if panel == "w1":
        folder = data / ROOT / "w1-archive-union"
        proof = _read(inputs, folder / "inputs.json", "b4fccbbd93b8b9f72ab9168f347c8eb484fb795e250b6826007cd4b7ac609a2d")
        mask = pl.read_parquet(_bound(inputs, folder / "c3-mask.parquet", proof["outputs"]["c3-mask.parquet"]))
        if mask.height != 739 or mask.select(*QUERY, "metric_key").is_duplicated().any():
            raise ValueError("unexpected W1 disjoint catalogue exclusion set")
    else:
        mask = roster.select(QUERY).head(0).with_columns(metric_key=pl.lit(None, dtype=pl.String))
    exclusions(mask, roster)
    active_mask = mask.join(active.select(QUERY), on=QUERY, how="semi")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "top3"
        stage.mkdir()
        with np.load(spectrum_path, allow_pickle=False) as original:
            # Avoid opening the archived truth-formula covariate.
            np.savez(stage / "spectral-inputs.npz", **{name: original[name][rows] for name in DENSE_NAMES[1:]})
        tables = {"physical.parquet": roster, "queries.parquet": lanes,
                  "catalogue-exclusions.parquet": mask, "active-catalogue-exclusions.parquet": active_mask}
        for name, frame in tables.items():
            frame.write_parquet(stage / name)
        info = {
            "format": PREP_FORMAT, "panel": panel, "policy": POLICY, "global_limit": limit,
            "formula_limit": formula_limit, "inputs": inputs.digests, "scope": scope.report(),
            "checkpoint": model["checkpoint"], "checkpoint_path": str(stock_checkpoint),
            "whole_fp_stamp": index["whole_fp_stamp"], "physical_sources": physical,
            "queries": len(roster), "queries_encoded": len(active), "formula_lanes": len(lanes),
            "outputs": {name: receipt.file_digest(stage / name) for name in (*tables, "spectral-inputs.npz")},
        }
        receipt.write(stage / "prep.json", info)
        stage.rename(out)
    return info


def issue(prep: Path, nomination: Path, out: Path) -> dict:
    inputs = Inputs()
    prep, nomination, out = (check_unsealed(p) for p in (prep, nomination, out))
    prep_path, scored_path = prep / "prep.json", nomination / "nomination.json"
    plan, scored = _read(inputs, prep_path), _read(inputs, scored_path)
    limit = plan["global_limit"]
    if (plan["format"] != PREP_FORMAT or plan["policy"] != POLICY or plan["formula_limit"] not in FORMULA_LIMITS
            or scored["limit"] != limit or scored["queries"] != plan["formula_lanes"]):
        raise ValueError("expected the fixed held formula policy and the same full per-lane K")
    signed_files = {
        name: _bound(inputs, prep / name, plan["outputs"][name]) for name in (
            "physical.parquet", "queries.parquet", "catalogue-exclusions.parquet", "active-catalogue-exclusions.parquet",
        )
    }
    for file in (prep_path, signed_files["queries.parquet"], signed_files["active-catalogue-exclusions.parquet"]):
        if scored["inputs"].get(str(file.resolve())) != inputs.digests[str(file.resolve())]:
            raise ValueError(f"native nomination does not bind held Top3 input {file.name}")
    ref = scored["formula_encode"]
    encoded = _read(inputs, Path(ref["path"]), {name: ref[name] for name in ("bytes", "sha256")})
    if (encoded["formula_requests"] != plan["outputs"]["queries.parquet"]
            or encoded["formula_lanes"] != plan["formula_lanes"] or encoded["checkpoint"] != plan["checkpoint"]
            or encoded["spectra"] != plan["outputs"]["spectral-inputs.npz"]):
        raise ValueError("held Top3 nomination read a different ordered encoder request")
    views = pl.read_parquet(signed_files["physical.parquet"])
    lanes = pl.read_parquet(signed_files["queries.parquet"])
    mask = pl.read_parquet(signed_files["catalogue-exclusions.parquet"])
    active_mask = pl.read_parquet(signed_files["active-catalogue-exclusions.parquet"])
    candidates = pl.read_parquet(_bound(inputs, nomination / "nominations.parquet", scored["nominations"]))
    if (len(candidates) != scored["offers"] or len(views) != plan["queries"] or len(lanes) != plan["formula_lanes"]
            or lanes.filter(~pl.col("formula_rank").is_between(1, plan["formula_limit"])).height
            or candidates.select(QUERY).unique().height != scored["queries_with_offers"]
            or active_mask.select(QUERY).unique().height != scored["mask_queries"]):
        raise ValueError("native nomination and plan disagree on measured rows")
    slate = scored_slate(lanes, candidates, mask, limit)
    return _publish(inputs, plan, signed_files["physical.parquet"], slate, out, "native")


def _publish(inputs: Inputs, plan: dict, physical: Path, slate: pl.DataFrame, out: Path, origin: str) -> dict:
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "slate"
        stage.mkdir()
        slate.write_parquet(stage / "slate.parquet")
        (stage / "queries.parquet").symlink_to(physical)
        info = {"format": SLATE_FORMAT, "panel": plan["panel"], "policy": POLICY, "limit": plan["global_limit"],
                "inputs": inputs.digests, "queries": plan["queries"], "scope": scope.report(),
                "formula_limit": plan["formula_limit"],
                "queries_with_offers": slate["qid"].n_unique(), "rows": len(slate),
                "nomination_origin": origin,
                "physical_sources": plan["physical_sources"],
                "outputs": {name: receipt.file_digest(stage / name) for name in ("slate.parquet", "queries.parquet")}}
        receipt.write(stage / "manifest.json", info)
        stage.rename(out)
    return info


def reuse_h1(data: Path, prep: Path, out: Path) -> dict:
    """Reissue an append-only held slate from the pinned original H1 formula lanes."""
    from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES

    inputs = Inputs()
    data, prep, out = (check_unsealed(p) for p in (data, prep, out))
    plan = _read(inputs, prep / "prep.json")
    limit = plan["global_limit"]
    if (plan["format"] != PREP_FORMAT or plan["panel"] != "h1-k128" or plan["policy"] != POLICY
            or plan["formula_limit"] != FORMULA_LIMIT or plan["queries"] != 154 or limit != 512):
        raise ValueError("archived reuse requires the frozen, same-cap H1 Top3 plan")
    old = data / ROOT / "h1-multiformula"
    prev = _read(inputs, old / "prep/prep.json",
                 "77d8c50ac063a82654f47152946a7d9c7198579bb34072ed085baf576fc827fd")
    encoded = _read(inputs, old / "encoded/encode.json",
                    "86a10289f2ca6ccb7958bd18b94f5ed7c1e0ee90cbfb2ce40e4ac88f9af465fb")
    scored = _read(inputs, old / "score/nomination.json",
                   "f1e1a3df9f41d45d1b88d95cfa92eb5f6868c7355b132cf385b4b74437e8d26a")
    if (prev["checkpoint"] != plan["checkpoint"] or encoded["checkpoint"] != plan["checkpoint"]
            or prev["whole_fp_stamp"] != plan["whole_fp_stamp"]
            or prev["outputs"]["queries.parquet"] != encoded["formula_requests"]
            or prev["outputs"]["spectral-inputs.npz"] != encoded["spectra"]
            or scored["limit"] != limit or scored["mask_queries"]):
        raise ValueError("archived native H1 lane law differs from the fixed Top3 source")
    for name in ("prep/prep.json", "encoded/encode.json", "encoded/query-weights.npy"):
        path = check_unsealed(old / name)
        _bound(inputs, path, scored["inputs"][str(path)])
    new_paths = {name: _bound(inputs, prep / name, plan["outputs"][name]) for name in (
        "physical.parquet", "queries.parquet", "spectral-inputs.npz", "catalogue-exclusions.parquet",
    )}
    old_lanes = pl.read_parquet(_bound(inputs, old / "prep/queries.parquet", prev["outputs"]["queries.parquet"]))
    lanes = pl.read_parquet(new_paths["queries.parquet"])
    roles, mask = (pl.read_parquet(new_paths[name]) for name in ("physical.parquet", "catalogue-exclusions.parquet"))
    lane_id = [*QUERY, "formula", "formula_rank", "formula_posterior"]
    selected = old_lanes.filter(pl.col("formula_rank") <= FORMULA_LIMIT)
    if (not mask.is_empty() or len(lanes) != plan["formula_lanes"] or len(roles) != plan["queries"]
            or not selected.select(lane_id).sort("qid", "formula_rank").equals(lanes.select(lane_id).sort(
                "qid", "formula_rank"))):
        raise ValueError("H1 archive used a different physical query or stored formula posterior")
    order = (lanes.select(*QUERY, "query_row").unique().sort("query_row")
             .join(old_lanes.select(*QUERY, pl.col("query_row").alias("old_row")).unique(), on=QUERY, validate="1:1",
                   maintain_order="left"))
    if not order.select(QUERY).sort("qid").equals(roles.select(QUERY).sort("qid")):
        raise ValueError("H1 archive does not cover every frozen physical query")
    previous = _bound(inputs, old / "prep/spectral-inputs.npz", encoded["spectra"])
    with (np.load(previous, allow_pickle=False) as before,
          np.load(new_paths["spectral-inputs.npz"], allow_pickle=False) as after):
        for name in DENSE_NAMES[1:]:
            a = np.ascontiguousarray(before[name][order["old_row"].to_numpy()])
            b = np.ascontiguousarray(after[name])
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"stored H1 spectral context changed in {name}")
    offers = pl.read_parquet(_bound(inputs, old / "score/nominations.parquet", scored["nominations"]))
    if len(offers) != scored["offers"]:
        raise ValueError("stored H1 nomination row count changed")
    selected_offers = offers.join(lanes.select(*QUERY, "formula"), on=[*QUERY, "formula"], how="semi")
    slate = scored_slate(lanes, selected_offers, mask, limit)
    return _publish(inputs, plan, new_paths["physical.parquet"], slate, out, "archived_h1_top5_exact_top3_lanes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=unsealed_path, default=Path("data"))
    prep.add_argument("--panel", choices=(*PANEL_SPEC, RESERVE), required=True)
    prep.add_argument("--limit", type=int, choices=range(1, 513), required=True, metavar="1–512")
    prep.add_argument("--formula-limit", type=int, choices=FORMULA_LIMITS, default=FORMULA_LIMIT)
    prep.add_argument("--out", type=unsealed_path, required=True)
    prep.add_argument("--selector-read", type=unsealed_path, help="optional signed lattice-selector score manifest")
    run = commands.add_parser("issue")
    for name in ("prep", "nomination", "out"):
        run.add_argument(f"--{name}", type=unsealed_path, required=True)
    replay = commands.add_parser("reuse-h1")
    replay.add_argument("--data", type=unsealed_path, default=Path("data"))
    for name in ("prep", "out"):
        replay.add_argument(f"--{name}", type=unsealed_path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare" and args["panel"] == RESERVE:
        if args.pop("selector_read") is not None:
            parser.error("a held selector read cannot be used on the independent reserve")
        args.pop("panel")
        result = prepare_reserve(**args)
    elif command == "reuse-h1":
        result = reuse_h1(**args)
    else:
        result = (prepare if command == "prepare" else issue)(**args)
    print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "physical_sources")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
