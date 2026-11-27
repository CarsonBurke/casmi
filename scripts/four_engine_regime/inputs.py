"""Bind archived engine rows and serving-observable regime features to each issued panel."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.forward.refit import signed
from scripts.frontier_autopsy.run import quarantine
from scripts.frontier_autopsy.sources import (
    TC, TC_PARENT, TC_RUN, FrontierPanel, panels as frontier_panels, pinned,
)
from scripts.frontier_autopsy.structure import acquisitions
from scripts.subspec.panels import DRAW, MODEL_ROW, _require_same

COPY_VETO = Path("tmp/codex_frontier_autopsy_20261126/treecross-copy-veto.json")
COPY_SHA = "304fd8d5b5bda4da0186b631306c2c7e1b675473449845d1fc54c3ee7f8e7b75"
TC_STEP = 21328
TC_RELEASE = {
    "gate_s2/gate.json": "5480499ea86e4b11fb0de4abdd86c4ae4e8046208c3a4b6c28ef8953eba6bcac",
    "gate_s2/h1_k128.parquet": "ca536ffa32a9315dcf0325b308cf87ffce29a00c2f995b2bfb49fca86433ef52",
    "gate_s2/np500_table_k64.parquet": "09202bfdf650042059925482f667c10d65285159032139e9f3834eb5897b7052",
    "gate_s2/np500_table_perm_k64.parquet": "5991eb1d4d9a2ca62802eea10a1120be4437a19dbba20401668eb4bf2f4f9e70",
    "gate_s2_w1/gate.json": "c66ff5199d453914bddcd6666d0ece9427bf5411f9f773fbf6403c22fff53933",
    "gate_s2_w1/w1.parquet": "882c6d4b418e9262bad81ba47bd27061b62717ad5d5bd794f82d5079d51d72e7",
}
TC_TAPES = {
    "np500-table": "gate_s2/np500_table_k64.parquet",
    "np500-table_perm": "gate_s2/np500_table_perm_k64.parquet",
    "w1-disjoint": "gate_s2_w1/w1.parquet",
    "h1-k128": "gate_s2/h1_k128.parquet",
}
TC_FINAL_CONFIG = "a77b48914f23b4e9ad843fc4392e1be30f611f329cd4db0b0c73ed1ce6442f1a"
TC_FINAL_CKPT = "f5548403ee09d0c785e4ca51f9b224cdd08a82475daaaca76205dfdc3e1ac57e"
TC_FIRST_CONFIG = "0bc95de6bf5634953ce94a03cd5a3550e16a8b39a38e52b20b1ba634fba87e46"
GEOMETRY = Path("tmp/codex_compset_align_20261126/geometry")
GEOMETRY_SHA = {
    "np500-table": "ee28c452d4387a6be565f763e8aabed1e0f2d81d031ea4958a3f5dd6b2594c75",
    "np500-table_perm": "37f0d8aec8c318853d4c562a9b664ef748793c21b64065cf992114f13f1f2c97",
    "w1-disjoint": "7e11b80b2b7e580a73ec1a1154320212d93f92c8fd11a904af25428c86f8685b",
    "h1-k128": "b37d46db74ed20d5f41d2f3aa65670d79c4930fe5ff80fccb14259757456c7c8",
}
EXPECTED = {
    "np500-table": (500, 24787, None),
    "np500-table_perm": (500, 24787, None),
    "w1-disjoint": (1713, 218896, 853685),
    "h1-k128": (154, 19703, None),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _check_treecross_continuation(first: dict, final: dict) -> None:
    def fit_config(config: dict) -> dict:
        return config | {"train": {k: v for k, v in config["train"].items()
                                   if k not in ("resume", "stop_after_sec")}}

    if fit_config(first) != fit_config(final) or Path(final["train"]["resume"]) != TC_RUN / "ckpt_last.pt":
        raise ValueError("final TreeCross run is outside the audited training continuation")


def treecross_final(data: Path) -> tuple[dict[str, Path], list[Path]]:
    """Bind Slice 2 and require the audited Slice 1 corpus and model configuration."""
    first = pinned(data / TC_PARENT / "config.json", TC_FIRST_CONFIG)
    config = pinned(data.parent / TC_RUN / "config.json", TC_FINAL_CONFIG)
    checkpoint = pinned(data.parent / TC_RUN / "ema_fixed.pt", TC_FINAL_CKPT)
    _check_treecross_continuation(_read(first), _read(config))
    releases = {name: pinned(data / TC / name, digest) for name, digest in TC_RELEASE.items()}
    for name in ("gate_s2/gate.json", "gate_s2_w1/gate.json"):
        gate = _read(releases[name])
        if gate["step"] != TC_STEP or Path(gate["ckpt"]) != TC_RUN / "ema_fixed.pt":
            raise ValueError("TreeCross score gate names a different endpoint")
    return {lane: releases[name] for lane, name in TC_TAPES.items()}, [first, config, checkpoint, *releases.values()]


def _latest_treecross(panel: FrontierPanel, source: Path) -> FrontierPanel:
    is_np = panel.name.startswith("np500-")
    identity = DRAW if is_np else MODEL_ROW
    original = panel.rows
    updated = pl.read_parquet(source)
    if not is_np:
        updated = updated.join(panel.queries.select("bag_id"), on="bag_id", how="semi")
    fields = [*identity, "formula", "row", "ok", *(("is_true",) if is_np else ("key",))]
    _require_same(original, updated, fields, f"{panel.name} TreeCross Slice 2 geometry")
    if is_np:
        proposal = updated.select(*identity, kin2=pl.col("_prop").cast(original.schema["kin2"]))
        _require_same(original, proposal, [*identity, "kin2"], f"{panel.name} TreeCross Slice 2 nomination")
    scores = updated.select(*identity, treecross=pl.col("tc_score"), treecross_bi=pl.col("tc_bi"))
    rows = original.drop("treecross", "treecross_bi").join(scores, on=identity, validate="1:1")
    return replace(panel, rows=rows, provenance=panel.provenance | {
        "treecross": "v4-dualbi step 21328 tc_score; tc_bi retained as diagnostic",
        "treecross_copy_scope": "the Slice 1 positive-role copy audit transfers under identical fit roster and sampler",
    })


def acquisition_features(panel: FrontierPanel) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Extract observed mass, ion and CE from this lane's own physical spectra."""
    physical = panel.queries.select("qid", "spectra")
    if physical["qid"].n_unique() != len(physical) or physical["spectra"].null_count():
        raise ValueError("regime acquisition roster is incomplete")
    # The shared acquisition reader also has an optional annotated-mass sidecar.
    # Supply null there so no truth formula or supplied truth mass can enter the gate.
    tape = physical.with_columns(pl.lit(None, pl.String).alias("truth_formula"),
                                 pl.lit(None, pl.Float64).alias("mass"))
    features, audit, paths = acquisitions(replace(panel, queries=tape))
    return (features.drop("neutral_mass", "heavy")
            .with_columns(ce_present=pl.col("n_ce_scans") > 0)), audit, paths


def two_cut_features(panel: FrontierPanel, data: Path) -> tuple[pl.DataFrame, list[Path]]:
    """Use the archived sqrt-TIC match irrespective of score exposure or labels."""
    proof = pinned(data / GEOMETRY / f"{panel.name}.json", GEOMETRY_SHA[panel.name])
    bound = _read(proof)
    if bound["config"]["panel"] != panel.name:
        raise ValueError("two-cut geometry cites another acquisition lane")
    path = signed(proof.with_name(f"{panel.name}-scores.parquet"), bound["inputs"]["scores"])
    source = pl.read_parquet(path, columns=[*DRAW, "tight_raw"])
    _require_same(panel.rows, source, DRAW, f"{panel.name} two-cut score geometry")
    finite = source.filter(pl.col("tight_raw").is_finite())
    if finite.filter(~pl.col("tight_raw").is_between(-1.e-9, 1. + 1.e-9)).height:
        raise ValueError("two-cut product support is outside a fraction")
    return source.select(*DRAW, two_cut_hit=pl.when(pl.col("tight_raw").is_finite()).then("tight_raw")), [proof, path]


def _legacy_kin2(panel: FrontierPanel, data: Path) -> tuple[pl.DataFrame, list[Path], str]:
    if panel.name.startswith("np500-"):
        # The frontier reader verifies the independent historical proposal and matches every drawing.
        return panel.rows, [], "matched right or swap historical Kin2 proposal"
    if panel.name == "w1-disjoint":
        proof = data / "tmp/iso_unified_20261124/eval/w1/eval.json"
        path = signed(data / "tmp/setrank_20261124/w1-union-top128-diagnostic.parquet", _read(proof)["inputs"]["union"])
        source = pl.read_parquet(path, columns=[*DRAW, "formula", "kin2"]).join(
            panel.queries.select("qid"), on="qid", how="semi")
        _require_same(panel.rows, source, [*DRAW, "formula"], "W1 native Kin2 nomination")
        rows = panel.rows.join(source.select(*DRAW, "kin2"), on=DRAW, validate="1:1")
        return rows, [path, proof], "signed current-acquisition FP16 Kin2 nomination"
    log = data / "tmp/lead/h1e2e/run_warm.log"
    served = "kaggle/casmi-overlay-s2o-nbl-mk-em1-safe-fix/data/models/omni/ema_2822.pt"
    if f"{served}: 76600 cells" not in log.read_text():
        raise ValueError("H1 rerank log does not identify the archived Kin2 pass")
    source = data.parent / "runs/omni/ladder/omni-kin2/ema_2822.pt"
    copy = signed(data / served, receipt.file_digest(source))
    return (panel.rows.with_columns(kin2=pl.col("omni_total")), [log, source, copy],
            "served H1 Omni total from the verified Kin2 checkpoint")


def _decorate(
    panel: FrontierPanel, data: Path, tc_source: Path, tc_proof: list[Path], veto: Path, audit: dict, right=None,
) -> FrontierPanel:
    latest = _latest_treecross(panel, tc_source)
    guarded = quarantine(latest, veto, audit, right)
    physics, scan_audit, acq_sources = acquisition_features(guarded)
    match, match_sources = two_cut_features(guarded, data)
    rows, kin2_sources, kin2_scope = _legacy_kin2(guarded, data)
    rows = rows.join(match, on=DRAW, validate="1:1")
    summary = rows.group_by("qid").agg(
        max_two_cut_hit=pl.col("two_cut_hit").max(),
        max_forward_explained=pl.when(pl.col("forward_explained").is_finite()).then("forward_explained").max(),
    )
    queries = guarded.queries.join(physics, on="qid", validate="1:1").join(
        summary, on="qid", how="left", validate="1:1").sort("qid")
    # Keep the archived writer tail and supervised exposure columns away from the fusion inputs.
    parent = guarded.shelf
    if parent is not None:
        parent = parent.select(*MODEL_ROW, "key", "formula", "is_true", "full", "full_2q", "noprov", "noprov_2q")
    observed = (len(queries), len(rows), None if parent is None else len(parent))
    if observed != EXPECTED[panel.name]:
        raise ValueError(f"{panel.name} candidate or query scope changed: {observed}")
    provenance = guarded.provenance | {
        "observed_acquisitions": scan_audit,
        "kin2": kin2_scope,
        "kin2_scope": "legacy reference only; measured W1 copy and H1 negative exposure, see 25801",
        "w_hit": "max over every native candidate of tight 5 ppm / 1 mDa retained sqrt-TIC support; label-free score",
        "forward_explained": "native Forward-v3.1 posterior explained weight; distinct from the binary 2-cut match",
        "shelf": "853685 donor-disjoint rows projected from the complete 1371319-row W1 parent, with neural scores on the native window",
    }
    paths = list(dict.fromkeys([*guarded.inputs, *tc_proof, *acq_sources, *match_sources, *kin2_sources]))
    return replace(guarded, rows=rows.sort(DRAW), queries=queries, shelf=parent, inputs=paths, provenance=provenance)


def panels(data: Path) -> Iterator[FrontierPanel]:
    """Read the fixed ordered lanes, with independent swap acquisition features."""
    data = data.resolve()
    tc, tc_proof = treecross_final(data)
    veto = pinned(data / COPY_VETO, COPY_SHA)
    audit = _read(veto)["config"]
    right = None
    for panel in frontier_panels(data):
        if panel.name == "np500-table":
            right = panel
        elif panel.name == "np500-table_perm" and right is None:
            raise ValueError("NP500 must bind the registered right lane before the swap veto")
        yield _decorate(panel, data, tc[panel.name], tc_proof, veto, audit,
                        right=right if panel.name == "np500-table_perm" else None)
