"""Replay the sealed Forward-v3.1 peak checkpoint over exact held endpoint scans on CPU."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.gpumatch import _search, expand
from casmi.e2s.kpack import _copy_rows
from casmi.forward.data import ITEMS, MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.forward.likelihood import measurement_log_density, mixture_likelihood, scatter_lse
from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.score import LL, checked_endpoint, physical_slots
from scripts.path_ion_fit.inputs import open_staged

FORMAT = "shared-yield-cpu-replay-v1"
CHECKPOINT = "7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca"
KEY = ["panel", "bag_id", "qid", "row", "ik14"]
PANELS = ("w1", "np500-table", "h1-k128")


def sparse_match(batch, edge_capacity, hits):
    """Use the native mass search and expand only actual window rows on CPU."""
    valid, at, lo, hi, mz, width, real_peak = _search(batch, MATCH_PPM, MATCH_ABS)
    counts = (hi - lo).T.masked_fill(~real_peak[:, None], 0).reshape(-1)
    if int(counts.max()) > hits or "row_order" in batch:
        raise ValueError("native match window exceeds its signed hit bound or row order is incompatible")
    ends = counts.cumsum(0)
    n = int(ends[-1])
    windows = torch.arange(len(counts)).repeat_interleave(counts, output_size=n)
    peak, col = windows.div(ITEMS, rounding_mode="floor"), windows.remainder(ITEMS)
    shift = torch.arange(n) - (ends - counts)[windows]
    row = lo[col, peak] + shift
    mass = at(row, col)
    peak_mz = mz[peak]
    tol = width[peak]
    ok = valid[row, col] & (mass >= peak_mz - tol) & (mass <= peak_mz + tol)
    mask = (valid.long() << torch.arange(ITEMS)).sum(1)
    mask[-1] = 1
    selected = torch.where(ok)[0]
    if len(selected) > edge_capacity:
        raise ValueError("native match edges exceed the signed staged capacity")
    return {"item_valid": mask, "e_peak": peak[selected], "e_item": (row * ITEMS + col)[selected],
            "e_dmz": (peak_mz - mass)[selected], "e_mz": peak_mz[selected]}


def peak_features(views, i_spec, shape, sidecar):
    distinct = physical_slots(views["i_spec"][:len(i_spec)].numpy(), i_spec)
    lengths = views["s_peaks"].numpy()
    phys_count = sidecar.off[distinct + 1] - sidecar.off[distinct]
    n = int(phys_count.sum())
    if (np.count_nonzero(lengths) != len(distinct) or not np.array_equal(phys_count, lengths[:len(distinct)])
            or n > shape.upeaks):
        raise ValueError("compact replay peak feature and acquisition counts disagree")
    out = np.zeros((shape.upeaks, N_PEAK_FEATURES), np.float32)
    _copy_rows(out.reshape(-1), sidecar.features.reshape(-1), sidecar.off, distinct, N_PEAK_FEATURES)
    return torch.from_numpy(out)


def tight_signal(batch, fields, likelihood, model):
    """Use the same ion normalizer and measurement law on the tight support subset."""
    tight = fields["e_dmz"].abs() <= (fields["e_mz"] * 5e-6).clamp_min(.001)
    peak = fields["e_peak"][tight]
    spec = batch["peak_spec"][peak]
    log_mass = likelihood["log_item"].reshape(-1)[fields["e_item"][tight]]
    density = measurement_log_density(
        fields["e_mz"][tight].float(), fields["e_dmz"][tight].float(), batch["domain_id"][spec],
        batch["mode"][spec], model.offset_ppm, model.log_sigma_ppm, model.log_sigma_abs,
    )
    return scatter_lse(log_mass + density, peak, len(batch["peak_spec"]))


def score_tile(model, packed, sidecar, hits):
    shape = replace(packed.shape, peak_feats=N_PEAK_FEATURES)
    views = packed.shape.views(packed.buf)
    views["p_feat"] = peak_features(views, packed.i_spec, shape, sidecar)
    base, matching = expand(views, shape)
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in base.items()}
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        logits, glob, cond, _ = model._ion_logits(indexed)
        gate = model.noise_logits(indexed, glob, cond)
    batch = indexed | matching
    fields = sparse_match(batch, shape.edges, hits)
    observed = {**fields, "e_mz": fields["e_mz"].float(), "e_dmz": fields["e_dmz"].float()}
    scored = mixture_likelihood(batch | observed, logits, gate, model.offset_ppm,
                                model.log_sigma_ppm, model.log_sigma_abs, per_peak=True, peak_signal=True)
    tight = tight_signal(batch, fields, scored, model)
    return batch, scored, tight, len(fields["e_peak"])


def score_panel(model, stage, sidecar):
    cells, scans = stage.cell_index, stage.i_spec
    physical = stage.rows.select(KEY)
    if not np.array_equal(stage.rows["cell_index"].to_numpy(), np.arange(physical.height)):
        raise ValueError("staged candidate rows lost their compact ordinals")
    peak_counts = stage.spectra.off[scans + 1] - stage.spectra.off[scans]
    starts = np.r_[0, peak_counts.cumsum()]
    n, peaks = len(scans), int(starts[-1])
    scan_fields = np.empty((3, n), np.float32)
    log_fields = np.empty((3, peaks), np.float32)
    mz = np.empty(peaks, np.float64)
    weights = np.empty(peaks, np.float32)
    edges = 0
    first_step_s = None
    for idx in range(len(stage)):
        started = time.monotonic()
        packed = stage.batch(idx)
        a, b = stage.inst_off[idx:idx + 2]
        lo, hi = starts[a], starts[b]
        batch, scored, tight, tile_edges = score_tile(model, packed, sidecar, stage.hits)
        live_peaks = hi - lo
        expected_owner = np.repeat(np.arange(b - a), peak_counts[a:b])
        if (int(batch["spec_valid"].sum()) != b - a
                or not np.array_equal(batch["peak_spec"][:live_peaks].numpy(), expected_owner)
                or not np.array_equal(physical["row"].to_numpy()[cells[a:b]], packed.i_mol)):
            raise ValueError("expanded peaks lost physical candidate/spectrum alignment")
        scan_fields[:, a:b] = np.stack([x[:b - a].numpy() for x in (scored["spec_ll"], scored["explained"],
                                                                  batch["log_range"])])
        log_fields[:, lo:hi] = np.stack([x[:live_peaks].numpy() for x in (scored["peak_signal"], tight, scored["noise_gate"])])
        mz[lo:hi] = batch["peak_mz"][:live_peaks].numpy()
        weights[lo:hi] = batch["peak_w"][:live_peaks].numpy()
        edges += tile_edges
        if first_step_s is None:
            first_step_s = time.monotonic() - started
            print(f"{stage.panel}: first real tile {first_step_s:.3f} s, {len(stage)} tiles", flush=True)
        if (idx + 1) % 32 == 0:
            print(f"{stage.panel}: {idx + 1}/{len(stage)} tiles", flush=True)
    if not np.isfinite(scan_fields).all() or np.isnan(log_fields).any() or np.isposinf(log_fields).any():
        raise ValueError("CPU replay produced invalid likelihoods or unsupported nonnegative infinity")
    if not (peak_counts > 0).all() or not (weights >= 0).all():
        raise ValueError("CPU replay lost a retained positive acquisition")
    precursor = stage.spectra.precursor_mz[scans]
    scan_coords = physical[cells].with_columns(pl.Series("scan", scans))
    scan_values = scan_coords.with_columns(
        pl.Series("native_ll", scan_fields[0]), pl.Series("mean_explained", scan_fields[1]),
        pl.Series("precursor_mz", precursor), pl.Series("log_range", scan_fields[2]),
    )
    peak_slot = np.repeat(np.arange(n), peak_counts)
    ordinal = np.arange(peaks) - starts[peak_slot]
    geometry = stage.spectra.off[scans][peak_slot] + ordinal
    if not np.array_equal(mz, stage.spectra.mz[geometry]) or not np.array_equal(weights, stage.spectra.w[geometry]):
        raise ValueError("CPU replay changed the signed retained m/z or measured weights")
    peak_values = scan_coords[peak_slot].with_columns(
        pl.Series("peak_ordinal", ordinal.astype(np.uint16)), pl.Series("mz", mz), pl.Series("weight_sqrt", weights),
        *[pl.Series(name, value) for name, value in zip(("log_signal", "tight_log_signal", "noise_logit"),
                                                        log_fields, strict=True)],
    )
    summary = {"instances": n, "peaks": peaks, "edges": edges, "steps": len(stage), "first_step_s": first_step_s}
    return scan_values, peak_values, summary


def archive_panel(root, panel, release, checkpoint):
    marker = root / f"{panel}.json"
    table = root / f"{panel}.parquet"
    meta = json.loads(marker.read_text())
    if (receipt.file_digest(marker) != release["panels"][panel] or receipt.file_digest(table) != meta["output"]
            or meta["binding"]["matching_law"] != "monoisotopic" or meta["binding"]["checkpoint"] != checkpoint):
        raise ValueError(f"archived {panel} forward baseline changed")
    return table, meta


def parity(scans, archive):
    ref = pl.read_parquet(archive, columns=[*KEY, LL, "scan_count"]).rename({LL: "archived_gpu_ll"})
    candidate = scans.group_by(KEY).agg(
        pl.col("native_ll").cast(pl.Float64).sum().alias(LL), pl.len().alias("scan_count"),
        pl.col("scan").n_unique().alias("unique_scans"),
    )
    candidate = candidate.join(ref, on=[*KEY, "scan_count"], how="left", validate="1:1")
    if (candidate["archived_gpu_ll"].null_count() or not candidate["archived_gpu_ll"].is_finite().all()
            or not candidate.select(pl.col("unique_scans").eq(pl.col("scan_count")).all()).item()):
        raise ValueError("compact replay is not the exact archived candidate/scan projection")
    delta = (candidate[LL] - candidate["archived_gpu_ll"]).abs().to_numpy()
    return candidate.drop("unique_scans"), {"candidates": len(delta), "mae": float(delta.mean()),
                                           "p95_abs": float(np.quantile(delta, .95)), "max_abs": float(delta.max())}


@torch.inference_mode()
def replay(args):
    torch.set_num_threads(grant())
    torch.set_num_interop_threads(1)
    if args.treatment:
        from scripts.shared_yield.train import checked_yield_endpoint

        saved, finish = checked_yield_endpoint(args.run, args.audit)
        pair_checkpoint = saved["config"]["initializer"]["checkpoint"]
    else:
        saved, finish = checked_endpoint(args.run, args.audit)
        pair_checkpoint = finish["checkpoint"]
    admission_path = args.stage / "receipt.json"
    admission = json.loads(admission_path.read_text())
    if (pair_checkpoint["sha256"] != CHECKPOINT or admission["checkpoint"] != pair_checkpoint
            or saved["config"]["model"]["noise_gate"] != "peak"):
        raise ValueError("shared yield requires the original frozen native peak pair admission")
    if "avx512_bf16" not in Path("/proc/cpuinfo").read_text():
        raise RuntimeError("shared-yield reference replay requires native CPU BF16")
    model = ForwardModel(ForwardConfig(**saved["config"]["model"])).eval()
    model.load_state_dict(saved["weights"], strict=True)
    archive_path = args.archive / "scores.json"
    archive = json.loads(archive_path.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in PANELS:
        started = time.monotonic()
        stage_path = args.stage / name
        stage = open_staged(stage_path)
        if stage.panel != name or tuple(stage.adducts) != tuple(saved["config"]["adducts"]):
            raise ValueError("stage does not reproduce the checkpoint's acquisition vocabulary")
        sidecar = PeakFeatureSidecar.open(args.features / name, packed_eval_path(stage_path))
        baseline, meta = archive_panel(args.archive, name, archive, finish["checkpoint"])
        if meta["binding"]["peaks"] != sidecar.digest or meta["binding"]["guard"] != finish["guard"]:
            raise ValueError("peak features or fit guard differ from the frozen archive")
        scans, peaks, counts = score_panel(model, stage, sidecar)
        counts_table, drift = parity(scans, baseline)
        outputs = {}
        for kind, table in (("scans", scans), ("peaks", peaks), ("parity", counts_table)):
            path = args.out / f"{name}-{kind}.parquet"
            table.write_parquet(path)
            outputs[kind] = {"file": path.name, "digest": receipt.file_digest(path)}
        results[name] = {"stage": receipt.file_digest(stage_path / "manifest.json"), "peak_sidecar": sidecar.digest,
                         "source_archive": receipt.file_digest(baseline), "outputs": outputs, "counts": counts,
                         "cpu_gpu_parity": drift, "wall_s": time.monotonic() - started}
        print(json.dumps({"panel": name, **results[name]}), flush=True)
    return {"format": FORMAT, "checkpoint": finish["checkpoint"], "fit_guard": finish["guard"],
            "pair_checkpoint": pair_checkpoint, "pair_admission": receipt.file_digest(admission_path),
            "arithmetic": "CPU native BF16 matmuls with float32 likelihood", "code": receipt.file_digest(Path(__file__)),
            "archive": receipt.file_digest(archive_path), "panels": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--run", type=Path, default=Path("runs/forward/v31-peak-long"))
    cli.add_argument("--audit", type=Path, default=Path("data/tmp/path_ion_full_20261126/audit.json"))
    cli.add_argument("--features", type=Path, default=Path("data/tmp/forward_v3_20261126/held-peak-features"))
    cli.add_argument("--archive", type=Path, default=Path("data/tmp/forward_v31_20261126/peak-mono-scores"))
    cli.add_argument("--treatment", action="store_true", help="Require a sealed shared-yield treatment and its native score tape.")
    args = cli.parse_args()
    with usage.Scope() as scope:
        result = replay(args)
    receipt.write(args.out / "replay.json", result | {"usage": scope.report()})


if __name__ == "__main__":
    main()
