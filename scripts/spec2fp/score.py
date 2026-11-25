"""Calibrate on signed internal scans and score frozen held-out hypotheses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.cuda_graph import use_expandable_segments
from casmi.spec2fp.fingerprints import BITS, family_weights
from casmi.spec2fp.model import Evidence, FingerprintLaw, SharedSpec2FP, Spec2FP
from casmi.spec2fp.odds import linear_terms, null_moments
from scripts.spec2fp.eval_pack import EVIDENCE_KEYS, PANELS
from scripts.spec2fp.train import unpack

ENCODE_BATCH = 256
SCORE_BATCH = 4096
HYPOTHESIS_CHUNK = 2048


def stage_array(path: Path) -> torch.Tensor:
    return torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False)).to("cuda")


def calibrated(prior, residual, target, weights) -> dict:
    """Choose inverse temperatures on the internal partition under proper bit BCE."""
    prior_values = (0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7)
    residual_values = (0.2, 0.35, 0.5, 0.7, 0.85, 1.0, 1.2, 1.4)
    grid = torch.stack([F.binary_cross_entropy_with_logits(prior * v, target, weights) for v in prior_values])
    loss = grid.tolist()
    a = prior_values[int(np.argmin(loss))]
    grid = torch.stack([F.binary_cross_entropy_with_logits(prior * a + residual * v, target, weights)
                        for v in residual_values])
    delta_loss = grid.tolist()
    b = residual_values[int(np.argmin(delta_loss))]
    return {"prior_scale": a, "residual_scale": b, "prior_bce": min(loss), "posterior_bce": min(delta_loss),
            "raw_prior_bce": loss[3], "raw_joint_bce": float(F.binary_cross_entropy_with_logits(
                prior + residual, target, weights))}


def shuffled(spec: Evidence, row: torch.Tensor, scans: torch.Tensor) -> Evidence:
    """Break peak/product and peak/intensity associations at fixed formula and hardware."""
    # Within each acquisition, keep the measured m/z, valid count, CE, adduct and precursor in place.
    # The stable position tiebreaker gives a deterministic permutation even at equal random keys.
    t = torch.arange(spec.mz.size(1), device=spec.mz.device)
    lane = torch.where(scans[:, None] == 3, t // 32, t // 64)
    identity = (lane[:, :, None] == lane[:, None, :]) & spec.valid[:, None, :]
    local = (identity & (t[None, None, :] < t[None, :, None])).sum(-1)
    counts = identity.sum(-1)
    # A nonzero per-bag cyclic permutation keeps the valid marginal values exactly.
    period = (counts - 1).clamp_min(1)
    shift = (row[:, None] * 2411 + 9197) % period + 1
    another = (row[:, None] * 2693 + 439) % period + 1
    target = (local + shift) % counts.clamp_min(1)
    target_w = (local + another) % counts.clamp_min(1)
    take = (identity & (local[:, None, :] == target[:, :, None])).long().argmax(-1)
    take_w = (identity & (local[:, None, :] == target_w[:, :, None])).long().argmax(-1)
    return spec._replace(fragment=spec.fragment.gather(1, take[..., None].expand_as(spec.fragment)),
                         annotated=spec.annotated.gather(1, take), weight=spec.weight.gather(1, take_w))


def encode(model: Spec2FP, tensors: dict, ranges: np.ndarray, first: int, last: int,
           scan_counts: torch.Tensor | None = None) -> FingerprintLaw:
    """One spectral law per query and exact formula, averaging equal acquisition-block evidence."""
    lo, hi = ranges[first], ranges[last]
    outs = []
    for i in range(lo, hi, ENCODE_BATCH):
        end = min(i + ENCODE_BATCH, hi)
        values = {name: val[i:end] for name, val in tensors.items()}
        flags = values.pop("flags")
        spec = Evidence(**values, valid=flags > 0, annotated=flags == 2)
        if scan_counts is not None:
            spec = shuffled(spec, torch.arange(i, end, device="cuda"), scan_counts[i:end])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model(spec))
    lengths = torch.from_numpy(np.diff(ranges[first:last + 1])).to("cuda")
    flatten = [torch.cat(col, 0).float() for col in zip(*outs, strict=True)]
    return FingerprintLaw(*(torch.segment_reduce(x, "mean", lengths=lengths) for x in flatten))


def load_evidence(path: Path, arm: str) -> tuple[dict, np.ndarray]:
    root = path / arm
    arrays = {name: stage_array(root / f"{name}.npy") for name in EVIDENCE_KEYS if name != "block_start"}
    starts = np.load(root / "block_start.npy", allow_pickle=False)
    return arrays, np.r_[starts, len(arrays["mz"])]


def score_batch(packed, bit_row, hyp, shifts, slopes, offsets, null_offsets, contrast, project, null_scale=None):
    selected = packed[bit_row]
    bits = unpack(selected, shifts)
    present = (bits * slopes[hyp]).sum(-1)
    latent = F.normalize(F.linear(bits.to(torch.bfloat16), project), dim=-1)
    match = (latent.float() * contrast[hyp]).sum(-1)
    values = (present + offsets[hyp], present, match, null_offsets[hyp])
    if null_scale is not None:
        values += ((present + null_offsets[hyp]) * null_scale[hyp],)
    scores = torch.stack(values, 1)
    return scores.masked_fill(~(selected != 0).any(-1, keepdim=True), torch.nan)


def score_panel(model, input_path, scales, weights, shifts, scoring,
                shuffle_lanes: Path | None, mass_control: Path | None) -> tuple[pl.DataFrame, dict]:
    definition = json.loads((input_path / "pack.json").read_text())
    rows = pl.read_parquet(input_path / "rows.parquet")
    n = rows.height
    order = rows["hyp"].arg_sort().to_numpy().astype(np.int64)
    ordered = rows[order]
    grouped = ordered["hyp"].to_numpy().astype(np.int64)
    if not np.array_equal(np.unique(grouped), np.arange(grouped[-1] + 1)):
        raise ValueError("held candidate hypotheses are not a complete grid")
    borders = np.searchsorted(grouped, np.arange(grouped[-1] + 2))
    device_hyp = torch.from_numpy(grouped).to("cuda")
    device_bits = torch.from_numpy(ordered["bit_row"].to_numpy().astype(np.int64)).to("cuda")
    bits = stage_array(input_path / "fingerprint.npy")
    project = model.fingerprint.weight.to(torch.bfloat16)
    out = {"right": ("right", ""), "perm": ("perm", "_perm"), "shuffle": ("right", "_shuffle")}
    modes = ("right", "perm", "shuffle") if definition["name"] == "np500" else ("right",)
    scan_counts = None
    if "shuffle" in modes:
        if shuffle_lanes is None:
            raise ValueError("the np500 control requires signed physical acquisition lanes")
        lanes = json.loads(shuffle_lanes.read_text())
        if lanes["pack"] != receipt.file_digest(input_path / "pack.json"):
            raise ValueError("peak-shuffle lanes address another np500 pack")
        scan_counts = torch.tensor(lanes["block_scan_counts"], device="cuda")
    if mass_control is not None and definition["name"] == "np500":
        control = json.loads((mass_control / "controls.json").read_text())
        if control["pack"] != receipt.file_digest(input_path / "pack.json"):
            raise ValueError("mass-scramble acquisitions address a different candidate pack")
        for key in EVIDENCE_KEYS:
            if receipt.file_digest(mass_control / "mass" / f"{key}.npy") != control["outputs"][key]:
                raise ValueError(f"mass-scramble evidence array changed: {key}")
        right_starts = np.load(input_path / "right/block_start.npy", allow_pickle=False)
        mass_starts = np.load(mass_control / "mass/block_start.npy", allow_pickle=False)
        if not np.array_equal(right_starts, mass_starts):
            raise ValueError("mass-scramble evidence does not share physical block starts")
        out["mass_scramble"] = ("mass", "_mass_scramble")
        modes += ("mass_scramble",)
    shared = isinstance(model, SharedSpec2FP)
    columns = ("spec2fp", "bit_projection", "contrast", "null_offset")
    if shared:
        columns += ("prior_standardized",)
    timings = {}
    for mode in modes:
        started = monotonic()
        arm, suffix = out[mode]
        tensors, ranges = load_evidence(mass_control if mode == "mass_scramble" else input_path, arm)
        if mode == "shuffle" and len(scan_counts) != ranges[-1]:
            raise ValueError("shuffle lane count differs from the frozen number of blocks")
        scores = torch.empty((n, len(columns)), device="cuda")
        for i in range(0, len(ranges) - 1, HYPOTHESIS_CHUNK):
            end = min(i + HYPOTHESIS_CHUNK, len(ranges) - 1)
            law = encode(model, tensors, ranges, i, end, scan_counts if mode == "shuffle" else None)
            prior = law.prior * scales["prior_scale"]
            resid = law.residual * scales["residual_scale"]
            slope, offset = linear_terms(prior, resid, weights)
            # Center the cross-formula score by its expectation under the calibrated formula law.
            # This diagnostic retains exactly the same within-formula rank.
            if shared:
                mean, scale = null_moments(prior, slope)
                null = -mean
            else:
                null = -(prior.sigmoid() * slope).sum(-1)
                scale = None
            for j in range(borders[i], borders[end], SCORE_BATCH):
                k = min(j + SCORE_BATCH, borders[end])
                hix = device_hyp[j:k] - i
                bix = device_bits[j:k]
                if k - j != SCORE_BATCH:
                    pad = SCORE_BATCH - (k - j)
                    hix, bix = F.pad(hix, (0, pad)), F.pad(bix, (0, pad))
                projected = scoring(bits, bix, hix, shifts, slope, offset, null, law.contrast, project, scale)
                scores[j:k] = projected[:k - j]
        matrix = np.empty((n, len(columns)), np.float32)
        matrix[order] = scores.cpu().numpy()
        for j, name in enumerate(columns):
            rows = rows.with_columns(pl.Series(name + suffix, matrix[:, j], nan_to_null=True))
        timings[mode] = monotonic() - started
    return rows, timings


@torch.inference_mode()
def run(root: Path, model_path: Path, out: Path, panels: list[str], calibration: Path | None,
        shuffle_lanes: Path | None, mass_control: Path | None) -> dict:
    use_expandable_segments()
    loaded = torch.load(model_path, map_location="cuda", weights_only=True)
    if loaded["bits"] != BITS:
        raise ValueError("model and held candidate bit supports differ")
    architecture = loaded.get("architecture", "independent")
    model_class = {"independent": Spec2FP, "shared": SharedSpec2FP}[architecture]
    model = model_class(BITS, len(loaded["adducts"])).cuda().eval()
    model.load_state_dict(loaded["state"])
    del loaded
    weights = torch.from_numpy(family_weights()).cuda()
    shifts = torch.arange(8, device="cuda", dtype=torch.uint8)
    model_digest = receipt.file_digest(model_path)
    if calibration is None:
        select = root / "selection"
        tensors, ranges = load_evidence(select, "right")
        rows = pl.read_parquet(select / "rows.parquet").sort("hyp")
        law = encode(model, tensors, ranges, 0, len(rows))
        bit_rows = torch.from_numpy(rows["bit_row"].to_numpy().astype(np.int64)).cuda()
        target = unpack(stage_array(select / "fingerprint.npy")[bit_rows], shifts).float()
        scales = calibrated(law.prior, law.residual, target, weights)
        scales.update(model=model_digest, selection=receipt.file_digest(select / "pack.json"), keys=len(rows))
        receipt.write(out / "calibration.json", scales)
        del tensors, ranges, rows, law, target
    else:
        scales = json.loads(calibration.read_text())
        if scales["model"] != model_digest:
            raise ValueError("the internal temperatures belong to another checkpoint")
    print(json.dumps(scales), flush=True)
    scoring = torch.compile(score_batch, fullgraph=True, dynamic=True)
    report = {}
    for panel in panels:
        source = root / panel
        rows, timing = score_panel(model, source, scales, weights, shifts, scoring, shuffle_lanes, mass_control)
        output = out / f"{panel}.parquet"
        rows.drop("bit_row", "hyp").write_parquet(output)
        report[panel] = {"pack": receipt.file_digest(source / "pack.json"),
                         "output": receipt.file_digest(output), "seconds": timing}
        print(f"{panel}: {len(rows):,} scored rows, timing {timing}", flush=True)
    return {"model": model_digest, "architecture": architecture, "calibration": scales, "panels": report,
            "mass_control": receipt.file_digest(mass_control / "controls.json") if mass_control else None,
            "shuffle_lanes": receipt.file_digest(shuffle_lanes) if shuffle_lanes else None,
            "cuda_allocated_peak": torch.cuda.max_memory_allocated(), "cuda_reserved_peak": torch.cuda.max_memory_reserved(),
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", choices=PANELS[:-1], required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--shuffle-lanes", type=Path)
    p.add_argument("--mass-control", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        report = run(args.eval, args.model, args.out, args.panels, args.calibration, args.shuffle_lanes, args.mass_control)
    report["usage"] = scope.report()
    receipt.write(args.out / "score.json", report)


if __name__ == "__main__":
    main()
