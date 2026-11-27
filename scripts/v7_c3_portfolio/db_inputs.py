"""Bind writer-free DB score tapes to the native W1, NP500 and H1 slates."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import polars as pl

from casmi.forward.refit import signed
from scripts.four_engine_regime.inputs import COPY_SHA, COPY_VETO, _latest_treecross, treecross_final
from scripts.four_engine_regime.route_inputs import _read_wide, parent_scope, tree_veto
from scripts.frontier_autopsy.run import quarantine
from scripts.frontier_autopsy.sources import FrontierPanel, forward, forward_fit, pinned
from scripts.modifinder_align.panels import _read_np500
from scripts.subspec.panels import DRAW, H1_SPECTRA, ISO, MODEL_ROW, Z_SPECTRA, _read, _require_same, _wide_panel

V5_GATE = Path("tmp/gemini_20261125/treecross_v5/gate_s1/gate.json")
V5_SHA = "5797fb4db2c638afac2d69d8cd729003b2786064185372d4f71037fec12ae1df"


def score_w1(data: Path, tc_tape: Path, fw_seal: dict, inputs: list[Path]) -> FrontierPanel:
    bags, shelf, parent_inputs = parent_scope(data)
    native, _, wide, native_inputs = _read_wide(data, bags)
    scores = pl.read_parquet(tc_tape)
    _require_same(native, scores, [*MODEL_ROW, "key", "formula", "ok", "row"], "W1 final TreeCross-v4")
    veto, copy_inputs = tree_veto(data, bags)
    tc = scores.select(*MODEL_ROW, treecross=pl.when(~pl.col("qid").is_in(sorted(veto))).then("tc_score"))

    proof = data / ISO / "w1-norag.receipt.json"
    reference_path = proof.with_name("w1.receipt.json")
    endpoint = proof.with_name("e2e-v7-summary.json")
    no_rag = _read(proof)
    reference = _read(reference_path)
    sources = no_rag["inputs"]
    if (no_rag["config"]["library_ablated"] is not True or sources["checkpoint"] != _read(endpoint)["checkpoint"]
            or any(sources[k] != reference["inputs"][k] for k in ("checkpoint", "bags", "candidates"))
            or any(sources[k] != wide["tables"][k]["digest"] for k in ("bags", "candidates"))):
        raise ValueError("W1 v7 no-library release cites another slate")
    tape = signed(proof.with_name("w1-norag.parquet"), no_rag["output"])
    e2e = pl.read_parquet(tape, columns=[*MODEL_ROW, "score"]).rename({"score": "e2e"})
    _require_same(native, e2e, MODEL_ROW, "W1 v7 no-library candidates")
    labels = bags.select("qid", "truth_key")
    native = native.join(labels, on="qid", validate="m:1").with_columns(
        is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)).drop("truth_key")
    # Parent routing exposes only fields needed to select or place, so bind formula separately.
    parent_rows = next(p for p in parent_inputs if p.name == "rows_full.parquet")
    formula = pl.read_parquet(parent_rows, columns=[*DRAW, "formula"])
    if not formula.select(DRAW).equals(shelf.select(DRAW)):
        raise ValueError("W1 formula archive is not in intact parent order")
    shelf = shelf.with_columns(formula["formula"]).rename({"legacy_2q": "full_2q"})
    panel = FrontierPanel("w1-disjoint", bags, data / Z_SPECTRA, native, [], shelf, {})
    fw, fpaths = forward(data, panel, fw_seal)
    rows = native.join(tc, on=MODEL_ROW, validate="1:1").join(e2e, on=MODEL_ROW, validate="1:1").join(
        fw, on=MODEL_ROW, validate="1:1")
    provenance = {"treecross_veto_qids": sorted(veto), "e2e_v7_library": False}
    return replace(panel, name="w1", rows=rows, provenance=provenance,
                   inputs=[*inputs, *parent_inputs, *native_inputs, *copy_inputs, *fpaths, proof, endpoint,
                           reference_path, tape])


def panels(data: Path):
    tc, tc_proof = treecross_final(data)
    fw, fw_proof = forward_fit(data)
    veto = pinned(data / COPY_VETO, COPY_SHA)
    copy = _read(veto)["config"]
    sources = [*tc_proof, *fw_proof, veto]
    right = None
    h1 = _wide_panel(data, "h1-k128", 154, data / H1_SPECTRA)
    for p in (*_read_np500(data), h1):
        q = p.queries.with_columns(writer_guard_clear=pl.lit(True))
        source = FrontierPanel(p.name, q, p.spectra, p.rows, p.inputs, None, {"e2e_v7_library": p.name == "h1-k128"})
        placeholder = replace(source, rows=source.rows.with_columns(treecross=pl.lit(None), treecross_bi=pl.lit(None)))
        tc_panel = _latest_treecross(placeholder, tc[p.name])
        if p.name == "np500-table":
            right = tc_panel
        masked = quarantine(tc_panel, veto, copy, right if p.name.endswith("_perm") else None)
        score, fpaths = forward(data, masked, fw)
        ids = DRAW if p.name.startswith("np500-") else MODEL_ROW
        yield replace(masked, rows=masked.rows.join(score, on=ids, validate="1:1"),
                      inputs=[*masked.inputs, *sources, *fpaths])
    yield score_w1(data, tc["w1-disjoint"], fw, sources)
