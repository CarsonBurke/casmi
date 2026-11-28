"""Fit signed shared modes and measure light projection of a frozen substructure posterior."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    DATA,
    FormulaCatalogue,
    compare_recall,
    rank_slice,
    result_row,
)
from scripts.specworld.evaluate_substructure_families import catalogue_extra
from scripts.specworld.evaluate_substructure_v2 import lookup_queries, packed_score
from scripts.specworld.pack_substructure_v2 import CAL_FIT
from scripts.specworld.substructure_families import BITS, FORMAT, ExtraCatalogue, append_targets
from scripts.specworld.substructure_swap import shared_modes
from scripts.specworld.train_substructure_v2 import load_bank, resident_inputs

DEPTHS = (4, 8, 12, 16)
TREATMENTS = tuple(f"k{k}" for k in DEPTHS)
METHODS = ("native", *TREATMENTS)


@torch.inference_mode()
def fit(checkpoint, pack, extra_targets, out):
    start = time.perf_counter()
    inputs = Inputs()
    payload = torch.load(inputs.bind(checkpoint), map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["bits"] != BITS:
        raise ValueError("expected the frozen expanded SpecWorld checkpoint")
    pack_receipt = json.loads(inputs.bind(pack / "pack.json").read_text())
    for name in ("cal_owner", "cal_views", "cal_donors", "cal_swap"):
        inputs.bind(pack / f"{name}.npy", pack_receipt["files"][name])
    meta, bank = load_bank(pack)
    proof = append_targets(bank, meta, extra_targets)
    if payload["extra_families"] != proof or payload["fit_binding"] != meta["binding"]:
        raise ValueError("signed controls differ from the expanded checkpoint inputs")
    model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(meta["vocab"]),
                              bits=BITS, aligned_donors=True).cuda().eval()
    model.load_state_dict(payload["model"])
    owners, views, donors, swap = (bank["cal_" + name] for name in ("owner", "views", "donors", "swap"))
    pair = torch.where(swap[:CAL_FIT] >= 0)[0]
    if torch.any(swap[pair] >= CAL_FIT):
        raise ValueError("a projection fit pair points into audit controls")

    @torch.compile(fullgraph=True)
    def encode(left, scan):
        spec, bits = resident_inputs(bank, views[scan], donors[scan])
        return model(spec, bank["formula"][owners[left]], bits)[2]

    right = torch.empty((len(pair), BITS), dtype=torch.float32, device="cuda")
    wrong = torch.empty_like(right)
    batch = 192
    slot = torch.arange(batch, device="cuda")
    for i in range(0, len(pair), batch):
        count = min(batch, len(pair) - i)
        left = pair[(i + slot).clamp_max(len(pair) - 1)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            right[i:i + count] = encode(left, left)[:count]
            wrong[i:i + count] = encode(left, swap[left].long())[:count]
    right.sub_(right.mean(0))
    wrong.sub_(wrong.mean(0))
    basis, eigen, ritz = shared_modes(right, wrong, DEPTHS[-1])
    if eigen[-1] <= 0:
        raise ValueError("fewer than 16 positive shared fit modes")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "basis.npy"
    np.save(path, basis.cpu().numpy(), allow_pickle=False)
    report = {"checkpoint": inputs.digests[str(checkpoint.resolve())], "basis": receipt.file_digest(path),
              "fit_swaps": len(pair), "eigenvalues": eigen.tolist(), "ritz_relative": ritz,
              "wall_s": time.perf_counter() - start, "inputs": inputs.digests}
    (out / "basis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


def projection(weights, basis):
    """Yield the raw coefficient vector minus each requested subspace component."""
    coordinates = weights @ basis
    return (
        weights - coordinates[:, :k] @ basis[:, :k].T
        for k in DEPTHS
    )


def fixed(prep, weights, index, basis, out, inputs):
    tables = {}
    for panel in ACQUISITIONS:
        rows = pl.read_parquet(inputs.bind(prep / f"{panel}-rows.parquet"))
        fingerprint_path = inputs.bind(prep / f"{panel}-fingerprints.npy")
        encoded = np.load(fingerprint_path, mmap_mode="r", allow_pickle=False)
        lanes = ACQUISITIONS if panel == ACQUISITIONS[0] else (panel,)
        values = np.empty((len(rows), len(lanes), len(METHODS)), np.float32)
        for at in rows.with_row_index("at").group_by("qid").agg(pl.col("at"))["at"]:
            at = at.to_numpy()
            qid = int(rows["qid"][int(at[0])])
            raw = weights[[index[lane, qid] for lane in lanes]]
            slopes = np.stack((raw, *projection(raw, basis)), axis=1).reshape(-1, BITS)
            scores = packed_score(encoded[at].view(np.uint64), slopes)
            values[at] = scores.reshape(len(at), len(lanes), -1)
        for i, lane in enumerate(lanes):
            name = panel if lane == panel else "np500-perm-on-right"
            tables[name] = rows.select(*PHYSICAL).with_columns(
                *(pl.Series(method, values[:, i, j]) for j, method in enumerate(METHODS)),
            )

    paired = tables[ACQUISITIONS[0]].join(tables["np500-perm-on-right"], on=list(PHYSICAL),
                                          suffix="_swap", validate="1:1")
    rho, mrr = {}, {}
    for method in METHODS:
        r = paired.group_by("qid").agg(rho=pl.corr(method, method + "_swap", method="spearman"))
        valid = r.filter(pl.col("rho").is_finite())["rho"]
        rho[method] = {"median": valid.median(), "usable": len(valid)}
    for name, table in tables.items():
        table.write_parquet(out / f"{name}-k64.parquet")
        panel = ACQUISITIONS[0] if name == "np500-perm-on-right" else name
        mrr[name] = {}
        for method in METHODS:
            scores = table.select(*PHYSICAL, pl.col(method).alias("score"), pl.col(method).alias("ll"))
            report, _ = score_k64(DATA, panel, scores, inputs)
            mrr[name][method] = report["mrr_at_25"]["pathion"]
    passing = [m for m in METHODS if rho[m]["median"] is not None and rho[m]["median"] <= .12
               and mrr[ACQUISITIONS[1]][m] <= .09]
    return {"mrr": mrr, "rho": rho, "passing": passing, "inputs": inputs.digests}


def whole(prep, tape, index, weights, basis, out, inputs):
    catalogue = FormulaCatalogue(inputs)
    store = catalogue.store
    stamp = receipt.file_identity(store.path / "fp.npy")
    if stamp != json.loads(inputs.bind(prep / "prep.json").read_text())["whole_fp_stamp"]:
        raise ValueError("whole-slice catalogue stamp differs from the held frozen tape")
    plan, missing = [], []
    roster = tape.filter(~pl.col("panel").is_in(ACQUISITIONS))
    for (formula,), group_bags in roster.group_by("truth_formula", maintain_order=True):
        bags = group_bags.to_dicts()
        try:
            plan.append((store.group(formula), bags))
        except KeyError:
            missing.extend(bags)
    width = len(METHODS)
    slopes = []
    for _, bags in plan:
        sites = [index[b["panel"], b["qid"]] for b in bags]
        raw = weights[sites]
        slopes.append(np.stack((raw, *projection(raw, basis)), axis=1).reshape(-1, BITS))

    # All five query laws use the same candidate stream and cached fingerprint rows.
    streamed = [(group, bags * width) for group, bags in plan]
    extra, row_off, score_off = catalogue_extra(store, ExtraCatalogue(store), streamed, slopes)
    if row_off[-1] != 8261601 or len(roster) != 3390:
        raise ValueError("whole-slice drawing or query denominator changed")
    result = {method: [result_row(bag, 0, None, 0, 0.) for bag in missing] for method in METHODS}
    for i, ((group, bags), coefficient) in enumerate(zip(plan, slopes, strict=True)):
        bits = store.fp[group.start:group.stop]
        score = packed_score(bits, coefficient[:, :MORGAN_BITS])
        score += extra[score_off[i]:score_off[i + 1]].reshape(score.shape)
        score = score.reshape(len(bits), len(bags), width)
        ids = catalogue.identities(group)
        for j, bag in enumerate(bags):
            row = bag["truth_row"]
            truth = int(ids[row - group.start]) if row is not None and row >= group.start else -1
            for k, method in enumerate(METHODS):
                rank = rank_slice(score[:, j, k], ids, group.reps, truth)
                result[method].append(result_row(bag, len(bits), *rank))
    tables = {name: pl.DataFrame(rows) for name, rows in result.items()}
    pl.concat([table.with_columns(pl.lit(name).alias("method"))
               for name, table in tables.items()]).write_parquet(out / "queries.parquet")
    metrics = {name: compare_recall(table) for name, table in tables.items()}
    panels = ("w1", "w1_disjoint_1713", "np500-k128", "h1-k128")
    losses = {name: {p: metrics[name][p]["r128"] - metrics["native"][p]["r128"] for p in panels}
              for name in TREATMENTS}
    retained = [name for name, delta in losses.items() if all(d > -.01 for d in delta.values())]
    return {"drawings": int(row_off[-1]), "whole_slice": metrics, "r128_delta_vs_native": losses,
            "all_panels_under_one_point_loss": retained}


def score(prep, encoded, out):
    start = time.perf_counter()
    inputs = Inputs()
    fitted = json.loads(inputs.bind(out / "basis.json").read_text())
    held = json.loads(inputs.bind(encoded / "encode.json").read_text())
    if held["checkpoint"] != fitted["checkpoint"]:
        raise ValueError("held weights belong to a different model")
    inputs.bind(prep / "spectral-inputs.npz", held["spectra"])
    inputs.bind(encoded / "query-weights.npy", held["weights"])
    inputs.bind(prep / "query-roles.parquet")
    basis = np.load(inputs.bind(out / "basis.npy", fitted["basis"]), allow_pickle=False)
    tape, index, weights = lookup_queries(prep, encoded)
    report = fixed(prep, weights, index, basis, out, inputs)
    (out / "fixed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"fixed": {k: v for k, v in report.items() if k != "inputs"}}), flush=True)
    report = whole(prep, tape, index, weights, basis, out, inputs)
    report.update({"wall_s": time.perf_counter() - start, "inputs": inputs.digests})
    (out / "whole.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"whole": {k: v for k, v in report.items() if k != "inputs"}}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, names in (("fit", ("checkpoint", "pack", "extra-targets")), ("score", ("prep", "encoded"))):
        sub = stages.add_parser(stage)
        for name in (*names, "out"):
            sub.add_argument("--" + name, required=True, type=lambda s: check_unsealed(Path(s)))
    args = parser.parse_args()
    if args.stage == "fit":
        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("requires native BF16 GPU admission")
        fit(args.checkpoint, args.pack, args.extra_targets, args.out)
    else:
        score(args.prep, args.encoded, args.out)
