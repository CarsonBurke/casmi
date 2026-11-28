"""Exact cached-Morgan formula slices and signed NP500 swap controls."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, unpack_bits
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.evaluate import STAGES, open_panel
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.analog_stage1 import HeldAnalogs
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    DATA,
    FormulaCatalogue,
    compare_recall,
    freeze_truth_rows,
    load_roster,
    rank_slice,
    result_row,
)
from scripts.specworld.substructure_data import STRUCTURES, cached_fingerprints, formula_features
from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda
from scripts.specworld.train_substructure import FORMAT, logits

METHODS = ("calibrated", "formula_odds", "posterior", "no_analog")


def held_donor_fingerprints(analogs, inputs, structure_receipt, fp_reader=cached_fingerprints):
    owners = analogs.donors.owners
    active = np.unique([row for lane in analogs.lanes.values() for pairs in lane.values() for row, _ in pairs])
    # The roll-up and target bank both use corpus drawings keyed by physical mol_id.
    smi = pl.read_parquet(inputs.bind(STRUCTURES, structure_receipt),
                          columns=["mol_id", "smiles"]).with_columns(pl.col("mol_id").cast(pl.Int64))
    selected = (owners.filter(pl.col("packed_row").is_in(pl.Series(active).implode()))
                .select("packed_row", "mol_id").join(smi, on="mol_id", how="left", validate="m:1")
                .sort("packed_row"))
    if selected["smiles"].null_count() or not np.array_equal(selected["packed_row"].to_numpy(), active):
        raise ValueError("held analog fingerprint ordinals disagree with signed owners")
    return active, fp_reader(selected["smiles"])


class PosteriorScorer:
    def __init__(self, payload, analogs, inputs):
        if payload["format"] != FORMAT:
            raise ValueError("unsupported SpecWorld substructure checkpoint")
        self.vocab, self.analogs = payload["adduct_vocab"], analogs
        self.max_scans, self.max_peaks = payload["max_scans"], payload["max_peaks"]
        self.coef = payload["calibration_coef"].cuda()
        self.model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(self.vocab)).cuda().eval()
        self.model.load_state_dict(payload["model"])
        self.owners, self.fingerprints = held_donor_fingerprints(analogs, inputs, payload["fit_binding"]["structures"])

    def queries(self, store, queries, *, controls):
        result = {}
        forms = formula_features([q["truth_formula"] for q in queries])
        for start in range(0, len(queries), 64):
            tile = queries[start:start + 64]
            query_arrays = spectrum_arrays(store, [q["spectra"] for q in tile], self.vocab,
                                           max_scans=self.max_scans, max_peaks=self.max_peaks)
            rows, analog_arrays = self.analogs.batch([(q["panel"], q["qid"]) for q in tile], self.vocab)
            if len(self.owners):
                indices = np.searchsorted(self.owners, rows).clip(max=len(self.owners) - 1)
                analog_bits = self.fingerprints[indices]
                analog_bits[rows < 0] = 0
            else:
                analog_bits = np.zeros((*rows.shape, MORGAN_BITS // 8), dtype=np.uint8)
            f, packed, *all_arrays = to_cuda((forms[start:start + len(tile)], analog_bits, *query_arrays, *analog_arrays))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prior, residual, x = logits(self.model, f, packed, *all_arrays)
                silent = (*all_arrays[:-2], torch.zeros_like(all_arrays[-2]), all_arrays[-1])
                _, bare_residual, bare_x = logits(self.model, f, packed, *silent)
            centered = residual - x @ self.coef
            bare = bare_residual - bare_x @ self.coef
            output = torch.stack((centered, residual, prior + residual, bare), dim=1) if controls else (
                torch.stack((centered, bare), dim=1)
            )
            result.update((q["bag_id"], score) for q, score in zip(tile, output.cpu(), strict=True))
        return result


def candidate_scores(packed, slopes):
    """The absent-bit LLR intercept is shared by every candidate of this formula."""
    (fp,) = to_cuda((np.array(packed, copy=True),))
    bits = unpack_bits(fp).float()
    return (slopes.cuda() @ bits.T).cpu().numpy()


def whole_read(catalogue, sources, requests, model):
    freeze_truth_rows(catalogue, requests)
    buckets = defaultdict(list)
    for bags in requests.values():
        for bag in bags:
            buckets[(bag["panel"], bag["raw_path"])].append(bag)
    coefficients = {name: model.queries(sources[path], bags, controls=False)
                    for (name, path), bags in buckets.items()}
    result = []
    drawings = 0
    for formula, bags in requests.items():
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            result.extend(result_row(b, 0, None, 0, 0., (None, 0, 0.)) for b in bags)
            continue
        count = group.stop - group.start
        drawings += count
        ids = catalogue.identities(group)
        slopes = torch.stack([coefficients[b["panel"]][b["bag_id"]] for b in bags])
        packed = catalogue.store.fp[group.start:group.stop].view(np.uint8)
        scores = candidate_scores(packed, slopes.flatten(0, 1)).reshape(len(bags), 2, count)
        for b, (right, bare) in zip(bags, scores, strict=True):
            row = b["truth_row"]
            truth = int(ids[row - group.start]) if row >= group.start else -1
            actual = rank_slice(right, ids, group.reps, truth)
            control = rank_slice(bare, ids, group.reps, truth)
            result.append(result_row(b, count, *actual, control))
    if drawings != 8261601 or len(result) != 3390:
        raise ValueError(f"whole-slice roster changed: {drawings} drawings and {len(result)} queries")
    return pl.DataFrame(result), drawings


def fixed_fingerprints(panel, inputs, fp_reader=cached_fingerprints):
    layout = json.loads((DATA / STAGES / "eval-bounded" / panel.name / "manifest.json").read_text())
    path, = (Path(p) for p in layout["bindings"] if p.endswith("/np500-native/panel.parquet"))
    native = pl.read_parquet(inputs.bind(path, layout["bindings"][str(path)]), columns=["qid", "ik14", "smiles"])
    rows = panel.rows.join(native, on=["qid", "ik14"], how="left", validate="m:1", maintain_order="left")
    if rows["smiles"].null_count():
        raise ValueError("NP500 drawing crosswalk has missing rows")
    formulas = panel.bags.select("bag_id", "truth_formula")
    same_formula = rows.join(formulas, on="bag_id", validate="m:1").select(
        (pl.col("formula") == pl.col("truth_formula")).all()
    ).item()
    if not same_formula:
        raise ValueError("K64 contains a candidate outside the query formula")
    return fp_reader(rows["smiles"])


def fixed_read(panel, coeffs, inputs):
    fps = fixed_fingerprints(panel, inputs)
    blocks = []
    for indices in panel.rows.group_by("bag_id", maintain_order=True).agg(pl.col("cell_index"))["cell_index"]:
        i = indices.to_numpy()
        rows = panel.rows[i]
        b = rows["bag_id"][0]
        scores = torch.cat([coeff[b] for coeff in coeffs])
        values = candidate_scores(fps[i], scores)
        blocks.append((rows.select(PHYSICAL), values))
    ids = pl.concat([p for p, _ in blocks])
    columns = np.concatenate([v for _, v in blocks], axis=1)
    return tuple(ids.with_columns(*(pl.Series(k, v) for k, v in zip(METHODS, lanes, strict=True)))
                 for lanes in np.split(columns, len(coeffs)))


def read_k64(name, table, inputs):
    results = {}
    for key in METHODS:
        scores = table.select(*PHYSICAL, pl.col(key).alias("score"), pl.col(key).alias("ll"))
        report, _ = score_k64(DATA, name, scores, inputs)
        results[key] = {k: report["mrr_at_25"][k] for k in ("pathion", "pathion_with_tail")}
    return results


def matched_rhos(right, swap):
    other = swap.select("qid", "ik14", *(pl.col(k).alias(k + "_wrong") for k in METHODS))
    cells = right.join(other, on=["qid", "ik14"], validate="1:1")
    return {key: cells.group_by("qid").agg(rho=pl.corr(key, key + "_wrong", method="spearman"))
            .filter(pl.col("rho").is_finite())["rho"].median() for key in METHODS}


@torch.inference_mode()
def evaluate(args):
    started = time.perf_counter()
    inputs, panels = Inputs(), {}
    payload = torch.load(inputs.bind(check_unsealed(args.checkpoint)), map_location="cpu", weights_only=True)
    sources, requests = load_roster(inputs, panels)
    right, perm = (open_panel(DATA, name, inputs) for name in ACQUISITIONS)
    panels.update({p.name: p for p in (right, perm)})
    keys = {b["truth_key"] for group in requests.values() for b in group}
    analogs = HeldAnalogs(DATA, keys, panels, inputs, max_peaks=payload["analog_peaks"])
    model = PosteriorScorer(payload, analogs, inputs)
    coeffs = [model.queries(p.spectra, p.bags.with_columns(pl.lit(p.name).alias("panel")).to_dicts(), controls=True)
              for p in (right, perm)]
    right_score, swap = fixed_read(right, coeffs, inputs)
    perm_score, = fixed_read(perm, coeffs[1:], inputs)
    tapes = {right.name: right_score, perm.name: perm_score, "np500-perm-on-right": swap}
    fixed = {key: read_k64(perm.name if key == perm.name else right.name, tape, inputs)
             for key, tape in tapes.items()}
    rho = matched_rhos(right_score, swap)
    print(json.dumps({"fixed": fixed, "matched_rho": rho}), flush=True)
    catalogue = FormulaCatalogue(inputs)
    fp_stamp = receipt.file_identity(catalogue.store.path / "fp.npy")
    whole, drawings = whole_read(catalogue, sources, requests, model)
    if fp_stamp != receipt.file_identity(catalogue.store.path / "fp.npy"):
        raise ValueError("catalogue fingerprint array changed during evaluation")
    gate = max(*fixed[perm.name]["calibrated"].values(), *fixed["np500-perm-on-right"]["calibrated"].values())
    output = {"format": FORMAT, "drawings": drawings, "fixed_np500_k64": fixed, "matched_rho": rho,
              "perm_gate": gate <= .095 and rho["calibrated"] is not None and rho["calibrated"] <= .15,
              "whole_slice": compare_recall(whole), "analog_coverage": analogs.binding,
              "catalogue_fp_stamp": fp_stamp, "wall_s": time.perf_counter() - started}
    out = check_unsealed(args.out)
    out.mkdir(parents=True, exist_ok=True)
    whole.write_parquet(out / "queries.parquet")
    for name, tape in tapes.items():
        tape.write_parquet(out / f"{name}-k64.parquet")
    (out / "report.json").write_text(json.dumps({**output, "inputs": inputs.digests}, indent=2) + "\n")
    print(json.dumps(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check_unsealed(args.out)
    use_expandable_segments()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("SpecWorld substructure evaluation requires native BF16 under mlq")
    evaluate(args)


if __name__ == "__main__":
    main()
