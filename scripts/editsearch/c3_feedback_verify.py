"""Stage and score exact C3 feedback drawings using two admitted pointwise readers."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import CUT_SHA, _sealed_directory
from scripts.editsearch.c3_inputs import ROOT
from scripts.editsearch.c3_neighbor_w1 import ISSUED, W1_NATIVE, W1_SOURCE

C3 = Path("tmp/c3_search_20261124/inputs")
FIT = Path("tmp/iso_unified_20261124/lists-s3-strict")
FIT_COPY = Path("tmp/iso_rag_20261124/fit-input/input.json")
OMNI_RUN = Path("omni/omni-np/v2-clean")
CUT_RUN = Path("forward/simdata-cut-only-v2")
CLEAN = Path("tmp/omni_np_v2_20261124/clean-coverage")
V3_COPY = Path("tmp/omni_np_v3_20261125/fit")
NEIGHBOR_SLATES = Path("tmp/c3_neighbor_20261125/slates")
NATIVE_W1_COPY = Path("tmp/iso_rag_20261124/fit-impact")
NEIGHBOR_FORMAT = "c3-neighbor-beam-v1"
ARCHIVE = Path("tmp/omni_np_v2_20261124/clean-startup/0226af2d13bf525e593c33ca9948e00e28569d6362f038a392bae0a5207c3a13")
SCHEDULE, CYCLE = 9627, 3077
BAG = ["panel", "qid"]
KEY = ["qid", "ik14"]
IDENTITY = [*BAG, "mkey", "smiles"]
DRAWING = [*IDENTITY, "formula"]
SCORES = ["spectral", "explained"]
STAGE = "c3-feedback-verify-stage-v1"
PROTOCOL = "omni-v2-fresh-rho-ll-plus-pointwise-r-cell-fp16+c3-cut-intensity-v1"
NEIGHBOR_PROTOCOL = "omni-v2-fresh-rho-ll-plus-pointwise-r-cell-fp16+constant-zero-explained-v1"
NEIGHBOR_REUSE_INPUTS = ("slates", "queries", "c3", "c3_panels", "c3_queries", "spectra_meta", "w1_v3_fit",
                         "w1_v3_copy_closure", "w1_native", "w1_bags", "w1_source", "w1_observed",
                         "w1_copy_quarantine", "w1_copy_flags")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def signed(path: Path, expected: dict) -> Path:
    actual = receipt.file_digest(path)
    if actual != {key: expected.get(key) for key in actual}:
        raise ValueError(f"receipt does not bind {path}")
    if "path" in expected and Path(expected["path"]).resolve() != path.resolve():
        raise ValueError(f"receipt binds another path for {path}")
    return path


def outputs(meta: dict) -> dict:
    return meta["outputs"] if "outputs" in meta else meta["config"]["outputs"]


def snapshot(path: Path) -> dict:
    from casmi.omni.startup import file_identity

    return {p.name: file_identity(p) for p in sorted(path.iterdir()) if p.is_file()}


def validate_owners(q: pl.DataFrame, spectrum_meta: Path) -> None:
    """Every acquisition ordinal must address the query owner in the signed corpus store."""
    owners = pl.read_parquet(spectrum_meta, columns=["mol_id"]).to_series().to_numpy()
    for owner, scans in q.select("mol_id", "spectra").iter_rows():
        if (owner is None or scans is None or len(scans) != len(set(scans))
                or any(s is None or not 0 <= s < len(owners) for s in scans)
                or (scans and not np.all(owners[np.asarray(scans)] == owner))):
            raise ValueError("a verifier query has invalid physical scans or crosses a measured owner")


def held_inputs(data: Path, ledger: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    stamp = ledger / "draws.json"
    meta = read(stamp)
    c3 = signed(data / C3 / "manifest.json", meta["inputs"]["c3"])
    queries = signed(c3.parent / "queries.parquet", meta["inputs"]["queries"])
    official = read(c3)
    signed(queries, official["outputs"][queries.name])
    path = c3.parent / "panels.json"
    panels = signed(path, official["inputs"][str(path.resolve())])
    policy = read(panels)
    signed(queries, policy["outputs"][queries.name])
    path = data / "corpus/spectra_store/meta.parquet"
    physical = signed(path, policy["inputs"][str(path.resolve())])
    pools = meta["config"]["pools"]
    if not pools or len(set(pools)) != len(pools) or not set(pools).issubset({"z_np", "z_other"}):
        raise ValueError("the held feedback verifier only accepts sealed clean-z pools")
    q = pl.scan_parquet(queries).filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(pools)).select(
        *BAG, "formula", "spectra", mol_id=pl.col("qid")).collect()
    validate_owners(q, physical)
    candidates = signed(ledger / "candidates.parquet", outputs(meta)["candidates.parquet"])
    return pl.read_parquet(candidates, columns=[*DRAWING, "ik14"]), q, {
        "draws": stamp, "candidates": candidates, "queries": queries, "c3": c3, "c3_panels": panels, "spectra_meta": physical,
    }


def _w1_neighbor_source(data: Path, binding: dict, physical: Path) -> tuple[pl.DataFrame, dict[str, Path]]:
    """Bind the observed formula, native acquisitions and inherited W1 quarantine without truth columns."""
    role, guard = binding["native"], binding["guard"]
    native = signed(data / W1_NATIVE / "eval.json", role["native_eval"])
    native_meta = read(native)
    if (native_meta["inputs"]["source_queries"] != guard["w1_queries"]
            or native_meta["inputs"]["spectrum_metadata"] != receipt.file_digest(physical)
            or native_meta["outputs"]["bags.parquet"] != role["native_bags"]):
        raise ValueError("neighbor W1 uses another signed native source or acquisition namespace")
    bags = signed(native.parent / "bags.parquet", role["native_bags"])
    source = signed(data / W1_SOURCE, guard["w1_queries"])
    observed = signed(data / ISSUED / "queries.parquet", binding["issue_queries"])
    impact = signed(data / NATIVE_W1_COPY / "manifest.json", role["copy_quarantine"])
    impact_meta = read(impact)
    if (impact_meta["inputs"]["native_w1"] != role["native_eval"]
            or impact_meta["inputs"]["w1_bags"] != role["native_bags"]
            or impact_meta["outputs"]["w1-query-flags.parquet"] != role["copy_flags"]):
        raise ValueError("neighbor W1 quarantine does not bind its native acquisitions")
    flags = signed(impact.with_name("w1-query-flags.parquet"), role["copy_flags"])
    rows = pl.scan_parquet(source)
    if "qid" not in rows.collect_schema():
        rows = rows.with_row_index("qid")
    raw = rows.select(pl.col("qid", "mol_id").cast(pl.Int64), source_scans="spectra").collect()
    packed = pl.read_parquet(bags, columns=["qid", "bag_id", "spectra"]).cast({"qid": pl.Int64, "bag_id": pl.Int64})
    formulas = (pl.read_parquet(observed, columns=["qid", "w1_formula", "cls"]).filter(cls="C3")
                .select(pl.col("qid").cast(pl.Int64), formula="w1_formula"))
    veto = pl.read_parquet(flags, columns=["qid", "bag_id", "exclude_from_strict_w1"]).cast(
        {"qid": pl.Int64, "bag_id": pl.Int64})
    joined = (packed.join(veto, on=("qid", "bag_id"), validate="1:1").join(raw, on="qid", validate="1:1")
              .join(formulas, on="qid", validate="1:1"))
    if joined.filter(pl.col("spectra").list.set_difference("source_scans").list.len() != 0).height:
        raise ValueError("a native neighbor W1 scan falls outside its physical source bag")
    return joined.drop("bag_id", "source_scans").with_columns(panel=pl.lit("w1"), pool=pl.lit("w1_c3")), {
        "w1_native": native, "w1_bags": bags, "w1_source": source, "w1_observed": observed,
        "w1_copy_quarantine": impact, "w1_copy_flags": flags,
    }


def neighbor_inputs(data: Path, ledger: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    """Bind a sealed beam drawing union to the two panel acquisition namespaces."""
    stamp = ledger / "draws.json"
    meta = read(stamp)
    if (meta.get("format") or meta.get("protocol") or meta.get("config", {}).get("format")) != NEIGHBOR_FORMAT:
        raise ValueError("neighbor scoring needs a sealed C3 beam ledger")
    slates = signed(data / NEIGHBOR_SLATES / "slates.json", meta["inputs"]["slates"])
    plan = read(slates)
    if plan["config"]["format"] != "c3-neighbor-slates-v1":
        raise ValueError("neighbor scoring requires the registered two-panel slates")
    queries = signed(slates.with_name("queries.parquet"), outputs(plan)["queries.parquet"])
    q = pl.read_parquet(queries, columns=[*BAG, "pool", "formula", "spectra"]).cast({"qid": pl.Int64})
    if (q.select(BAG).is_duplicated().any() or not q["panel"].is_in(["clean_z", "w1"]).fill_null(False).all()
            or any(q.select(*BAG, "pool", "spectra").null_count().row(0))):
        raise ValueError("neighbor slates have invalid or repeated panel query roles")
    c3 = signed(data / C3 / "manifest.json", plan["inputs"]["c3"])
    signed_c3 = read(c3)
    cp = c3.with_name("panels.json")
    c3_panels = signed(cp, signed_c3["inputs"][str(cp.resolve())])
    policy = read(c3_panels)
    clean_q = signed(c3.with_name("queries.parquet"), signed_c3["outputs"]["queries.parquet"])
    signed(clean_q, policy["outputs"]["queries.parquet"])
    raw_meta = data / "corpus/spectra_store/meta.parquet"
    physical = signed(raw_meta, policy["inputs"][str(raw_meta.resolve())])
    clean = (pl.scan_parquet(clean_q).filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(("z_np", "z_other")))
             .select("panel", pl.col("qid").cast(pl.Int64), "pool", "formula", "spectra").collect())
    if not q.filter(panel="clean_z").sort(BAG).equals(clean.sort(BAG)):
        raise ValueError("neighbor clean-z acquisition or observed formula roster differs from the signed panel")
    w1, w1_paths = _w1_neighbor_source(data, plan["config"]["w1"], physical)
    w1 = w1.join(q.filter(panel="w1").select(BAG), on=BAG, how="semi")
    if len(w1) != sum(plan["config"]["w1"]["denominator"].values()) or not (
        w1.select(q.columns).sort(BAG).equals(q.filter(panel="w1").sort(BAG))
    ):
        raise ValueError("neighbor W1 acquisitions or observed formulas differ from the signed native roster")
    owners = pl.concat([clean.with_columns(mol_id=pl.col("qid")), w1.select(*q.columns, "mol_id")])
    validate_owners(owners, physical)
    v3_fit = data / V3_COPY / "manifest.json"
    closure = signed(v3_fit.with_name("copy-closure.json"), read(v3_fit)["new_acquisition_components"])
    proof = read(closure)
    if (proof["inputs"].get(f"data/{W1_SOURCE.as_posix()}") != receipt.file_digest(w1_paths["w1_source"])
            or w1["qid"].is_in(proof["counts"]["w1_source_qids"]).any()):
        raise ValueError("neighbor W1 includes acquisitions linked to V2 fit in the later V3 copy audit")
    candidates = signed(ledger / "candidates.parquet", outputs(meta)["candidates.parquet"])
    rows = pl.read_parquet(candidates, columns=[*DRAWING, "ik14"])
    if rows.schema["qid"] != pl.Int64:
        raise ValueError("neighbor drawing IDs must use the sealed Int64 query namespace")
    if rows.join(w1.filter("exclude_from_strict_w1").select(BAG), on=BAG, how="semi").height:
        raise ValueError("neighbor candidates include an inherited-copy-quarantined W1 query")
    return rows, owners, {"draws": stamp, "slates": slates, "candidates": candidates, "queries": queries,
                           "c3": c3, "c3_panels": c3_panels, "c3_queries": clean_q, "spectra_meta": physical,
                           "w1_v3_fit": v3_fit, "w1_v3_copy_closure": closure} | w1_paths


def _native_qids(rows: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    if (mapping.select(BAG).is_duplicated().any() or mapping["native_qid"].is_duplicated().any()
            or mapping["native_qid"].null_count()):
        raise ValueError("native verifier qid crosswalk must be one-to-one")
    joined = rows.join(mapping, on=BAG, how="left", validate="m:1", maintain_order="left")
    if joined["native_qid"].null_count():
        raise ValueError("a verifier row lacks a native qid crosswalk entry")
    return joined.drop("qid").rename({"native_qid": "qid"})


def fit_inputs(data: Path, ledger: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    stamp = ledger / "fit-cohort.json"
    meta = read(stamp)
    if meta["format"] != "c3-preference-fit-cohort-v1" or meta["config"]["scope"] != "fit":
        raise ValueError("preference scoring requires a sealed fit-only cohort")
    native = signed(data / FIT / "manifest.json", meta["inputs"]["native_roster"])
    copy = signed(data / FIT_COPY, meta["inputs"]["iso_rag_input"])
    strict, audit = read(native), read(copy)
    if audit["lane"] != "fit" or audit["native_roster"] != receipt.file_digest(native):
        raise ValueError("the preference copy audit refers to another fit roster")
    if strict["format"] != "iso-unified-lists-s3-v1" or "edit_series" not in strict["inputs"]:
        raise ValueError("fit candidates require the series-qualified Stage 3 roster")
    native_bags = signed(native.parent / "bags.parquet", strict["outputs"]["bags.parquet"])
    native_lists = signed(native.parent / "lists_s3.parquet", strict["outputs"]["lists_s3.parquet"])
    draws = signed(copy.parent / "drawings.parquet", outputs(audit)["drawings.parquet"])
    spectra_meta = signed(data / "corpus/spectra_store/meta.parquet", meta["inputs"]["corpus_meta"])
    queries = signed(ledger / "queries.parquet", outputs(meta)["queries.parquet"])
    candidates = signed(ledger / "candidates.parquet", outputs(meta)["candidates.parquet"])
    q = (pl.read_parquet(queries, columns=["qid", "bag_id", "mol_id", "formula", "spectra"])
         .cast({"qid": pl.Int64, "bag_id": pl.Int64, "mol_id": pl.Int64, "spectra": pl.List(pl.Int64)})
         .with_columns(panel=pl.lit("fit")))
    source = (pl.scan_parquet(native_bags).filter(split="fit").select(
        pl.col("qid", "bag_id", "mol_id").cast(pl.Int64), formula="truth_formula",
        native_spectra=pl.col("spectra").cast(pl.List(pl.Int64))).collect())
    validate_owners(q, spectra_meta)
    joined = q.join(source, on=["qid", "bag_id", "mol_id", "formula"], how="left", validate="1:1")
    mismatch = (pl.col("spectra").list.set_difference("native_spectra").list.len() != 0).fill_null(True)
    if joined["native_spectra"].null_count() or joined.filter(mismatch).height:
        raise ValueError("preference acquisitions differ from the signed fit bag")
    rows = (pl.read_parquet(candidates, columns=["qid", "bag_id", "row", "metric_key", "key", "formula", "graph_smiles"])
            .cast({"qid": pl.Int64, "bag_id": pl.Int64, "row": pl.Int64})
            .rename({"metric_key": "mkey", "graph_smiles": "smiles"})
            .with_columns(panel=pl.lit("fit"), ik14=pl.col("row").cast(pl.String)))
    native_keys = (pl.scan_parquet(native_lists).select(pl.col("bag_id").cast(pl.Int64), "row", "key", "formula")
                   .join(rows.select("bag_id").unique().lazy(), on="bag_id", how="semi").collect(engine="streaming"))
    raw = (pl.scan_parquet(draws).select("row", "smiles")
           .join(rows.select("row").unique().lazy(), on="row", how="semi").collect(engine="streaming"))
    if (raw["row"].is_duplicated().any() or rows.join(raw, on=["row", "smiles"], how="anti").height
            or rows.join(native_keys, on=["bag_id", "row", "key", "formula"], how="anti").height
            or rows.select("qid", "bag_id").unique().join(q.select("qid", "bag_id"), on=["qid", "bag_id"], how="anti").height):
        raise ValueError("preference candidates differ from the signed Stage 3 slate")
    return rows.select(*DRAWING, "ik14", "row", "bag_id"), q, {
        "fit_cohort": stamp, "candidates": candidates, "queries": queries, "native_roster": native,
        "native_bags": native_bags, "native_lists": native_lists, "native_drawings": draws, "iso_rag_input": copy,
        "spectra_meta": spectra_meta, "queries.parquet": queries, "candidates.parquet": candidates,
    }


def validate_drawings(rows: pl.DataFrame, q: pl.DataFrame) -> None:
    if (rows.is_empty() or any(rows.select(*DRAWING, "ik14").null_count().row(0))
            or q.select(BAG).is_duplicated().any() or rows.select(*BAG, "ik14").is_duplicated().any()
            or rows.select(*BAG, "smiles").is_duplicated().any()):
        raise ValueError("the verifier needs a nonempty unique drawing union and unique queries")
    fit = rows.join(q.select(*BAG, target="formula"), on=BAG, how="left", validate="m:1")
    if fit.filter(~pl.col("mkey").str.contains(r"^[A-Z]{14}$") | (pl.col("ik14").str.len_bytes() == 0) |
                  (pl.col("smiles").str.len_bytes() == 0) | (pl.col("target") != pl.col("formula")).fill_null(True)).height:
        raise ValueError("a drawing lacks its exact key, query, or query formula")


def check_fresh(state: dict, fresh: dict, result: dict, fit: dict, closure: dict, archive: dict) -> None:
    config = state.get("config", {})
    window = result.get("slice", [])
    if (fresh.get("schedule_steps") != SCHEDULE or fresh.get("cycle_steps") != CYCLE
            or fresh.get("fit_binding") != fit or fresh.get("new_acquisition_components") != closure
            or fresh.get("archive") != archive or any(x.get("retracted") for x in (state, fresh, result))
            or result.get("status") != "done" or result.get("step") != SCHEDULE or len(window) != 2
            or not (0 <= window[0] < window[1] == SCHEDULE) or any(result.get(k) != v for k, v in fresh.items())
            or state.get("fresh") != fresh or state.get("fit_binding") != fit or state.get("weights") != "ema"
            or state.get("step") != SCHEDULE or config.get("init") != "" or config.get("arm") != "full"
            or config.get("readout_list") is not False or state.get("omni", {}).get("readout_list") is not False):
        raise ValueError("Omni must be the unretracted final EMA of the fresh copy-closed pointwise fit")


def admitted_models(data: Path, runs: Path, *, use_cut: bool = True) -> tuple[Path, Path | None, dict[str, Path]]:
    import torch

    omni_run, cut_run = runs / OMNI_RUN, runs / CUT_RUN
    omni, cut = omni_run / f"ema_{SCHEDULE}.pt", cut_run / "best.pt"
    if use_cut and receipt.file_digest(cut)["sha256"] != CUT_SHA:
        raise ValueError("the explained-intensity model differs from the registered guarded checkpoint")
    fresh, result = omni_run / "fresh.json", omni_run / "result.json"
    status = read(result)
    if status.get("status") != "done" or (omni_run / "RETRACTED.json").exists():
        raise ValueError("the live Omni-V2 fresh fit has not released a usable final checkpoint")
    fit = data / CLEAN / "manifest.json"
    coverage = read(fit)
    proof = signed(fit.with_name("copy-closure.json"), coverage["new_acquisition_components"])
    blocked = signed(fit.with_name("blocked-copy-scans.npy"), read(proof)["blocked"])
    archive = data / ARCHIVE / "manifest.json"
    build = read(archive)
    step_archive = archive.parent / "steps-0/manifest.json"
    steps = read(step_archive)
    stats = snapshot(step_archive.parent)
    plan = signed(archive.with_name("plan.npz"), build["plan"])
    config = build["binding"]["config"]
    suffix = (CLEAN / "manifest.json").as_posix()
    if (steps["first"] != 0 or steps["stop"] != CYCLE or steps["plan_key"] != archive.parent.name
            or any(stats.get(k) != v for k, v in steps["identity"].items())
            or config.get("init") != "" or config.get("arm") != "full" or not config["sealed_fit"].endswith(suffix)
            or build["binding"]["data"].get(str(fit.resolve())) != snapshot(fit.parent)[fit.name]
            or coverage.get("zero_exposure") is not True):
        raise ValueError("the fresh Omni archive or its audited fit binding changed")
    state = torch.load(omni, map_location="cpu", mmap=True, weights_only=False)
    check_fresh(state, read(fresh), status, receipt.file_digest(fit), receipt.file_digest(proof), receipt.file_digest(archive))
    if not state["config"]["sealed_fit"].endswith(suffix):
        raise ValueError("the checkpoint names another sealed fit path")
    models = {"omni": omni, "omni_fresh": fresh, "omni_result": result, "omni_fit": fit,
              "omni_copy_closure": proof, "omni_blocked_copies": blocked, "omni_archive": archive,
              "omni_steps_archive": step_archive, "omni_plan": plan}
    if use_cut:
        models |= {"cut": cut, "cut_refit": cut_run / "refit.json"}
    return omni, cut if use_cut else None, models


def reusable(reuse: Path, rows: pl.DataFrame, inputs: dict[str, Path], *, scope: str = "held",
             crosswalk: Path | None = None) -> tuple[pl.DataFrame, dict[str, Path]]:
    if scope not in {"held", "neighbor"}:
        raise ValueError("archived verifier reuse supports held and neighbor scopes")
    stamp = reuse / "scores.json"
    meta = read(stamp)
    settings = meta["config"]
    neighbor = scope == "neighbor"
    protocol = NEIGHBOR_PROTOCOL if neighbor else PROTOCOL
    roles = NEIGHBOR_REUSE_INPUTS if neighbor else ("queries", "c3")
    if (settings["scope"] != scope or settings.get("independent") is not True or settings.get("protocol") != protocol
            or any(receipt.file_digest(inputs[k]) != meta["inputs"].get(k) for k in roles)):
        raise ValueError("cached verifier scores used another reader or query roster")
    reuse_inputs = {"reused": stamp}
    if neighbor:
        mapping = receipt.file_digest(crosswalk) if crosswalk is not None else None
        if mapping is None or mapping != settings.get("query_map") or mapping != meta["outputs"].get("query-map.parquet"):
            raise ValueError("cached neighbor scores used another native query crosswalk")
        reuse_inputs["reused_query_map"] = signed(reuse / "query-map.parquet", mapping)
    old_scores = signed(reuse / "scores.parquet", meta["outputs"]["scores.parquet"])
    old_drawings = signed(reuse / "candidates.parquet", meta["outputs"]["candidates.parquet"])
    prior = pl.read_parquet(old_drawings, columns=DRAWING)
    values = pl.read_parquet(old_scores, columns=[*IDENTITY, *SCORES])
    if prior.select(IDENTITY).is_duplicated().any() or values.select(IDENTITY).is_duplicated().any():
        raise ValueError("cached verifier scores repeat an exact drawing")
    if neighbor and ((values["explained"] != 0).fill_null(True).any() or len(values) != len(prior)
                     or values.join(prior.select(IDENTITY), on=IDENTITY, how="anti").height):
        raise ValueError("cached neighbor scores do not preserve their exact Omni-only drawing union")
    matched = rows.select(DRAWING).join(prior, on=DRAWING, how="semi")
    result = matched.join(values, on=IDENTITY, how="inner", validate="1:1")
    if len(result) != len(matched):
        raise ValueError("cached verifier scores lost an exact drawing")
    return result, reuse_inputs | {"reused_scores": old_scores, "reused_candidates": old_drawings}


def stage(data: Path, ledger: Path, dest: Path, scope: str, reuse: Path | None = None) -> dict:
    from casmi.e2s.kpack import PackedStore, pack_store
    from casmi.e2s.ktrain import KConfig, keys_of
    from casmi.eval.candidates import metric_keys
    from casmi.molstore import mol_cache
    from casmi.omni import evaluate as ev
    from casmi.omni.data import store_peak_counts
    from casmi.omni.serve import FWD_V2_PACKING, checked
    from casmi.omni.startup import file_identity
    from casmi.spectra import SpectrumStore
    from scripts.omni_np.edges import stage_missing

    rows, q, inputs = {"held": held_inputs, "fit": fit_inputs, "neighbor": neighbor_inputs}[scope](data, ledger)
    validate_drawings(rows, q)
    rows.write_parquet(dest / "candidates.parquet")
    mapping, crosswalk = None, None
    if scope == "neighbor":
        mapping = q.select(BAG).sort(BAG).with_row_index("native_qid").cast({"native_qid": pl.Int64}).rechunk()
        crosswalk = dest / "query-map.parquet"
        mapping.write_parquet(crosswalk)
    fresh = rows
    if reuse is not None:
        old, reused_inputs = reusable(reuse, rows, inputs, scope=scope, crosswalk=crosswalk)
        old.write_parquet(dest / "reused.parquet")
        inputs |= reused_inputs
        fresh = rows.join(old.select(IDENTITY), on=IDENTITY, how="anti", maintain_order="left")
    small = sorted(p.name for p in dest.iterdir())
    spectra_path = data / "corpus/spectra_store"
    raw_files = snapshot(spectra_path)
    if fresh.is_empty():
        stats, stores, count, adducts, buffers = {"unique_pairs": 0}, {}, {}, [], []
    else:
        workers = min(grant(), 4 if scope == "neighbor" else 8)
        exact = metric_keys(fresh["smiles"].unique().to_list(), workers).rename({"key": "exact_key"})
        check = fresh.join(exact, on="smiles", how="left", validate="m:1")
        if check.select((pl.col("mkey") != pl.col("exact_key")).fill_null(True).any()).item():
            raise ValueError("a verifier drawing has a different competition key")
        physical = SpectrumStore(spectra_path)
        q = q.join(fresh.select(BAG).unique(), on=BAG, how="semi")
        native_draws, native_queries = (fresh, q) if mapping is None else (
            _native_qids(fresh, mapping), _native_qids(q, mapping))
        table, queries = checked(native_draws, native_queries, physical)
        cache = mol_cache()
        prepared = ev.prepare(table, queries, physical, SimpleNamespace(**FWD_V2_PACKING), workers)
        if not prepared.t.select(KEY).equals(native_draws.select(KEY)):
            raise ValueError("native verifier preparation changed exact drawing order")
        packed = dest / "packed"
        pack_store([(prepared.mols, int(i)) for i in prepared.rows], packed, chunk=1024, threads=min(workers, 4))
        prepared.spectra.save(dest / "spectra")
        np.save(dest / "raw_peaks.npy", store_peak_counts(prepared.spectra, spectra_path), allow_pickle=False)
        np.save(dest / "cache_rows.npy", prepared.rows, allow_pickle=False)
        prepared.t.write_parquet(dest / "table.parquet")
        prepared.q.write_parquet(dest / "queries.parquet")
        terms = prepared.t.filter("ok").select("qid", "row").join(prepared.q, on="qid").explode("spectra", empty_as_null=False)
        keys = np.unique(keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()))
        np.save(dest / "pair_keys.npy", keys, allow_pickle=False)
        count = stage_missing(dest, keys, PackedStore(packed), prepared.spectra, KConfig(count_pairs=1_500_000))
        if raw_files != snapshot(spectra_path):
            raise ValueError("the physical spectrum store changed during preparation")
        buffers = [name for name in ("count-batches.npy", "count-ends.npy") if (dest / name).exists()]
        small += ["table.parquet", "queries.parquet", "pair_keys.npy", "cache_rows.npy", "raw_peaks.npy"]
        stats, adducts = prepared.summary | {"unique_pairs": len(keys)}, physical.adducts.names
        stores = {"packed": snapshot(packed), "spectra": snapshot(dest / "spectra"),
                  "cache": str(cache.root.resolve()), "generation": cache.generation()}
    return {"format": STAGE, "inputs": {k: receipt.file_digest(p) for k, p in inputs.items()},
            "paths": {k: str(p) for k, p in inputs.items()},
            "config": {"scope": scope, "packing": FWD_V2_PACKING, "adducts": adducts},
            "outputs": {name: receipt.file_digest(dest / name) for name in small},
            "file_identity": {name: file_identity(dest / name) for name in buffers},
            "stores": stores | {"raw_spectra": raw_files}, "count": count,
            "stats": stats | {"drawings": len(rows), "reused": len(rows) - len(fresh)}, "sources": receipt.source_digests()}


def exact_scores(rows: pl.DataFrame, readings: pl.DataFrame) -> pl.DataFrame:
    if (len(readings) != len(rows) or readings.select(IDENTITY).is_duplicated().any()
            or rows.select(IDENTITY).join(readings.select(IDENTITY), on=IDENTITY, how="anti").height):
        raise ValueError("score heads did not return the exact verifier drawing union")
    return rows.select(*IDENTITY, *(["row", "bag_id"] if "row" in rows.columns else [])).join(
        readings.select(*IDENTITY, *SCORES), on=IDENTITY, how="left", validate="1:1", maintain_order="left")


def rewards(scored: pl.DataFrame) -> pl.DataFrame:
    joint = scored.filter(pl.all_horizontal(pl.col(*SCORES).is_finite()) & pl.col("explained").is_between(0., 1.))
    ranks = [pl.col(name).rank(method="average").over(BAG) / pl.len().over(BAG) for name in SCORES]
    return joint.select("qid", "row", metric_key="mkey", reward=.75 * ranks[0] + .25 * ranks[1])


def reader_binding() -> dict:
    paths = [Path(__file__), *(ROOT / "src/casmi" / name for name in
             ("omni/evaluate.py", "omni/train.py", "omni/model.py", "omni/readout.py", "forward/score.py"))]
    return {name.relative_to(ROOT).as_posix(): receipt.file_digest(name)["sha256"] for name in paths}


def verify_reuse(meta: dict, model_inputs: dict, raw: dict, pair_budget: int, reader: dict) -> None:
    if "reused" not in meta["inputs"]:
        return
    prior = read(Path(meta["paths"]["reused"]))
    config = prior["config"]
    neighbor = meta["config"]["scope"] == "neighbor"
    protocol = NEIGHBOR_PROTOCOL if neighbor else PROTOCOL
    if (config["protocol"] != protocol or config.get("independent") is not True
            or (neighbor and (config.get("scope") != "neighbor" or config.get("query_map") != meta["outputs"]["query-map.parquet"]))
            or config.get("pair_budget") != pair_budget or config.get("raw_spectra") != raw or config.get("reader") != reader
            or any(prior["inputs"].get(k) != v for k, v in model_inputs.items())):
        raise ValueError("cached feedback scores used different checkpoints, acquisitions, or a different reader")


def native_scores(data: Path, src: Path, dest: Path, new: pl.DataFrame, meta: dict, omni: Path, cut: Path | None,
                  pair_budget: int) -> tuple[pl.DataFrame, int]:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import CountShape, PackedSpectra, PackedStore, RaggedShape
    from casmi.e2s.ktrain import count_pass
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni import evaluate as ev
    from casmi.omni import train as ot
    from casmi.omni.data import QueryReadSet
    from casmi.spectra import SpectrumStore
    from scripts.omni_np.edges import CountInputs

    if new.is_empty():
        return new.select(IDENTITY).with_columns([pl.lit(None, pl.Float64).alias(k) for k in SCORES]), 0
    stores = meta["stores"]
    cache = mol_cache()
    if (str(cache.root.resolve()) != stores["cache"] or cache.generation() != stores["generation"]
            or snapshot(src / "packed") != stores["packed"] or snapshot(src / "spectra") != stores["spectra"]):
        raise ValueError("the prepared spectrum or molecule row generation changed")
    table, queries = (pl.read_parquet(src / name) for name in ("table.parquet", "queries.parquet"))
    native = _native_qids(new, pl.read_parquet(src / "query-map.parquet")) if meta["config"]["scope"] == "neighbor" else new
    if not native.select(KEY).equals(table.select(KEY)):
        raise ValueError("packed verifier rows differ from the exact drawing union")
    keys = np.load(src / "pair_keys.npy", allow_pickle=False)
    spectral = np.full(len(new), np.nan)
    explained = np.full(len(new), np.nan) if cut is not None else np.zeros(len(new))
    widest = 0
    if len(keys):
        use_expandable_segments()
        use_blocking_sync()
        ot._Bypasses.installed()
        dev = torch.device("cuda")
        cfg, net, _ = ev.network(omni, None)
        if net.cfg.readout_list or tuple(net.cfg.adducts) != tuple(meta["config"]["adducts"]):
            raise ValueError("Omni read must be pointwise and share the physical adduct vocabulary")
        cfg = replace(cfg, workers=min(grant(), 2))
        shape = CountShape(RaggedShape(**meta["count"]["shape"]))
        loader = CountInputs(src, meta, workers=1)
        if (int(loader.ends[-1]) != len(keys) or (np.diff(np.r_[0, loader.ends]) <= 0).any()
                or loader.buffers.shape != (len(loader.ends), shape.layout()[1])):
            raise ValueError("staged geometry does not cover the physical pair keys")
        isotope = ot.isotope_counter(dev, net.cfg.adducts)
        edges, widest = count_pass(shape, loader, len(keys), print, "feedback", lambda _: isotope)
        if widest > ev.COUNT_HITS:
            raise ValueError("a verifier match window exceeds the registered cap")
        counts = dest / "edges.npz"
        np.savez(counts, keys=keys, edges=edges, widest=widest, hits=ev.COUNT_HITS)
        del loader
        packed, spectra = PackedStore(src / "packed"), PackedSpectra.load(src / "spectra")
        rs = QueryReadSet(str(src), packed, spectra, ev.read_cells(table, queries), cfg.cands)
        with torch.no_grad():
            net = net.to(dev).eval()
            reader = ev.TableReader(cfg, widest, dev, {"feedback": (rs, counts, np.load(src / "raw_peaks.npy"))})
            pool = torch.cuda.graph_pool_handle()
            reader.graphs(net, lambda: pool, torch.float16)
            ot.prewarm(reader.warm_inputs())
            native = reader("feedback")
            if native["over"] or np.any(native["r_list"]):
                raise ValueError("Omni verifier encountered an overflow or candidate-list evidence")
            spectral = ev.channels(table, rs.i_cell, native)["score"].to_numpy()
        counts.unlink()
        del reader, net, native, pool
        eligible = table["ok"].to_numpy()
        if cut is not None:
            from casmi.forward.score import load_model, score_items

            raw = SpectrumStore(data / "corpus/spectra_store")
            cache_rows = np.load(src / "cache_rows.npy", allow_pickle=False)[table["row"].to_numpy()[eligible]]
            scans = dict(queries.iter_rows())
            items = [(int(m), scans[qid]) for m, qid in zip(cache_rows, table["qid"].to_numpy()[eligible], strict=True)]
            model, fcfg = load_model(cut, dev)
            fcfg.pair_budget = pair_budget
            _, explained[eligible] = score_items(model, MolStore(cache), raw, items, fcfg, workers=cfg.workers)
        if not np.isfinite(spectral[eligible]).all() or not np.isfinite(explained[eligible]).all():
            raise ValueError("a supported exact drawing received nonfinite verifier evidence")
    return new.select(IDENTITY).with_columns(pl.Series("spectral", spectral, nan_to_null=True),
                                            pl.Series("explained", explained, nan_to_null=True)), widest


def _neighbor_model_binding(meta: dict, models: dict) -> None:
    proof = read(Path(meta["paths"]["w1_v3_copy_closure"]))
    paths = proof["inputs"]
    if (proof["parent_fit"] != models["omni_fit"]
            or paths.get(f"data/{CLEAN.as_posix()}/manifest.json") != models["omni_fit"]
            or paths.get(f"runs/{OMNI_RUN.as_posix()}/result.json") != models["omni_result"]):
        raise ValueError("the W1 copy exclusion was audited against a different Omni-V2 fit or terminal trajectory")


def score(data: Path, runs: Path, src: Path, dest: Path, pair_budget: int) -> dict:
    import torch

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("C3 verifier scoring requires the project GPU queue and gpuscope")
    stamp = src / "stage.json"
    meta = read(stamp)
    scope = meta["config"]["scope"]
    if meta["format"] != STAGE or scope not in {"held", "fit", "neighbor"}:
        raise ValueError("expected a checksummed verifier CPU stage")
    for key, path in meta["paths"].items():
        signed(Path(path), meta["inputs"][key])
    for name, digest in meta["outputs"].items():
        signed(src / name, digest)
    raw = snapshot(data / "corpus/spectra_store")
    if raw != meta["stores"]["raw_spectra"]:
        raise ValueError("the physical spectrum store changed after CPU staging")
    omni, cut, model_files = admitted_models(data, runs, use_cut=scope != "neighbor")
    models = {key: receipt.file_digest(path) for key, path in model_files.items()}
    if scope == "neighbor":
        _neighbor_model_binding(meta, models)
    reader = reader_binding()
    verify_reuse(meta, models, raw, pair_budget, reader)
    rows = pl.read_parquet(src / "candidates.parquet")
    new = rows
    old = None
    if "reused" in meta["inputs"]:
        old = pl.read_parquet(src / "reused.parquet")
        new = rows.join(old.select(IDENTITY), on=IDENTITY, how="anti", maintain_order="left")
    readings, widest = native_scores(data, src, dest, new, meta, omni, cut, pair_budget)
    if old is not None:
        readings = pl.concat([old.select(*IDENTITY, *SCORES), readings])
    scores = exact_scores(rows, readings)
    source = Path(meta["paths"]["candidates"])
    if scope in {"held", "neighbor"} and not pl.read_parquet(source, columns=rows.columns).equals(rows):
        raise ValueError("the exact scored drawings differ from the original candidate ledger")
    copyfile(source, dest / "candidates.parquet")
    signed(dest / "candidates.parquet", meta["inputs"]["candidates"])
    scores.write_parquet(dest / "scores.parquet")
    reward_stats = {}
    if scope == "fit":
        fit_rewards = rewards(scores)
        fit_rewards.write_parquet(dest / "rewards.parquet")
        per_query = fit_rewards.group_by("qid").agg(n=pl.len(), unique_reward=pl.col("reward").n_unique())
        reward_stats = {"reward_candidates": len(fit_rewards),
                        "reward_informative_queries": per_query.filter((pl.col("n") > 1) & (pl.col("unique_reward") > 1)).height}
    config = {"scope": scope, "independent": True, "protocol": PROTOCOL, "raw_spectra": raw,
              "shared_readable_scans": True, "pair_budget": pair_budget, "widest": widest}
    if scope == "neighbor":
        copyfile(src / "query-map.parquet", dest / "query-map.parquet")
        mapping = meta["outputs"]["query-map.parquet"]
        signed(dest / "query-map.parquet", mapping)
        config |= {"protocol": NEIGHBOR_PROTOCOL, "query_map": mapping, "explained": "constant zero for schema compatibility",
                   "w1_copy_scope": "disjoint from all W1 source qids in the signed V3 audit of the final V2 trajectory"}
    if scope == "fit":
        config["reward"] = "75/25 mean-rank percentiles over finite joint within-query support"
    return {"inputs": meta["inputs"] | models | {"stage": receipt.file_digest(stamp)}, "config": config | {"reader": reader},
            "outputs": {p.name: receipt.file_digest(p) for p in dest.iterdir()},
            "stats": {"rows": len(scores), "scored": scores["spectral"].is_not_null().sum(), "new": len(new),
                      "peak_allocated_cuda": torch.cuda.max_memory_allocated()} | reward_stats, "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for name in ("stage", "stage-fit", "stage-neighbor", "score"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", type=Path, default=ROOT / "data")
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--stage" if name == "score" else "--ledger", type=Path, required=True)
        if name in ("stage", "stage-neighbor"):
            cmd.add_argument("--reuse", type=Path)
        if name == "score":
            cmd.add_argument("--runs", type=Path, default=ROOT / "runs")
            cmd.add_argument("--pair-budget", type=int, default=950_000)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(args.out) as out:
        with usage.Scope() as measured:
            if args.phase == "score":
                if args.pair_budget <= 0:
                    p.error("--pair-budget must be positive")
                meta = score(args.data.resolve(), args.runs.resolve(), args.stage.resolve(), out, args.pair_budget)
            else:
                scope = {"stage": "held", "stage-fit": "fit", "stage-neighbor": "neighbor"}[args.phase]
                meta = stage(args.data.resolve(), args.ledger.resolve(), out, scope,
                             args.reuse.resolve() if getattr(args, "reuse", None) else None)
        meta["usage"] = measured.report()
        receipt.write(out / ("scores.json" if args.phase == "score" else "stage.json"), meta)
    print(json.dumps(meta["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
