"""Export gate-free per-peak log-densities (`dens.npy`, fp16) & `PeakNoise` logits (`noise.npy`, fp16) for frozen Forward-v4 models.

Reuses `scripts/forward_v3/score.py`'s pre-staged native panels (`w1`, `h1-k128`, `np500-k128`, `np500-table`,
`np500-table_perm`) and `match_likelihood(..., peak_signal=True)` inside the fused Triton kernel (zero extra FLOPs).
Strictly zero-exposure: never reads H2 or any held labels during export.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.transfer import peak_descriptors
from scripts.forward_v3 import report as native
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.score import PeakBuffer, physical_slots
from scripts.forward_v3.train import AugmentedForward
from scripts.fwd_cascade.eval_run import resolve_endpoint
from scripts.fwd_gap import fit_eval
from scripts.path_ion_fit.inputs import StagedEval, open_staged
from scripts.path_ion_fit.replay import replay_buffers

DEFAULT_REBIND = Path("/home/marvin/Documents/repositories/casmi/data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
if DEFAULT_REBIND.is_file():
    os.environ.setdefault("CASMI_FILE_IDENTITY_REBIND", str(DEFAULT_REBIND))

FORMAT = "casreadout-v1-peak-export-v1"
N_DESC = 8  # 4 classic (mz/pmz, nl/100, rel_int, iso13C) + 4 adduct/mass (is_neg, is_na, is_cl, log_pmz)
TOL_PPM = 15.0
TOL_ABS = 0.005


class PeakExportTile(AugmentedForward):
    """Fused Forward-v4 tile returning scalar scores AND per-peak gate-free log-density + PeakNoise logits."""

    def _forward_tensor(self, views):
        from casmi.e2s.gpumatch import expand
        from casmi.forward.model import INDEX_FIELDS

        batch, matching = expand(views, self.shape)
        model = self.model
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        rows, glob, cond, _ = model._ion_logits(indexed)
        t = model.noise_logits(indexed, glob, cond)
        out = self.matcher(
            batch | matching,
            rows,
            t,
            model.offset_ppm,
            model.log_sigma_ppm,
            model.log_sigma_abs,
            edges=self.shape.edges,
            hits=self.hits,
            per_peak=model.per_peak_noise,
            peak_signal=True,
        )
        ps = batch["peak_spec"].long()
        # Gate-free density relative to uniform: u + log_range[peak_spec] (exact match to casmi.forward.transfer.gate_free_density!)
        dens = (out["peak_signal"] + batch["log_range"][ps]).to(torch.float16)
        noise = (out["noise_gate"] if model.per_peak_noise else out["noise_gate"][ps]).to(torch.float16)
        return (
            out["spec_ll"],
            out["explained"],
            dens,
            noise,
            out["edges"],
            out["edge_overflow"],
            out["hit_overflow"],
        )


def _build_panel_peak_layout(panel: StagedEval) -> dict:
    """Precompute canonical per-bag peak layout (`desc`, `w`, `queries`) and per-candidate peak offsets."""
    spectra = panel.spectra
    adduct_names = panel.adducts
    spec_off = spectra.off
    spec_len = np.diff(spec_off).astype(np.int64)
    adduct_id = spectra.adduct_id
    pmz_all = spectra.precursor_mz
    mz_all = spectra.mz
    w_all = spectra.w

    bags = panel.bags.sort("bag_id")
    q_records: list[dict] = []
    desc_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    # Map (bag_id, physical_scan_id) -> local offset inside that bag's concatenated peak vector
    bag_scan_local_off: dict[tuple[int, int], int] = {}
    bag_n_peaks: dict[int, int] = {}
    cursor = 0
    for row in bags.iter_rows(named=True):
        bid = int(row["bag_id"])
        qid = int(row["qid"])
        scans = [int(s) for s in row["spectra"]]
        q_start = cursor
        local = 0
        for s in scans:
            bag_scan_local_off[(bid, s)] = local
            a, b = int(spec_off[s]), int(spec_off[s + 1])
            n = b - a
            if n > 0:
                mz = np.asarray(mz_all[a:b], dtype=np.float64)
                wt = np.asarray(w_all[a:b], dtype=np.float32)
                pmz = float(pmz_all[s])
                # Reconstruct relative intensity proxy from normalized weights (`w` is intensity^p / sum)
                d4 = peak_descriptors(mz, wt, pmz, TOL_PPM, TOL_ABS)
                aname = adduct_names[int(adduct_id[s])] if 0 <= int(adduct_id[s]) < len(adduct_names) else ""
                is_neg = 1.0 if aname.endswith("-") else 0.0
                is_na = 1.0 if "Na" in aname else 0.0
                is_cl = 1.0 if "Cl" in aname else 0.0
                log_pmz = float(np.log(max(pmz, 50.0) / 300.0))
                extra = np.broadcast_to(
                    np.array([is_neg, is_na, is_cl, log_pmz], dtype=np.float32), (n, 4)
                )
                desc_chunks.append(np.concatenate([d4, extra], axis=1))
                w_sum = float(wt.sum(dtype=np.float64))
                w_chunks.append((wt / w_sum).astype(np.float32) if w_sum > 0 else np.zeros(n, dtype=np.float32))
                local += n
        bag_n_peaks[bid] = local
        q_records.append({"bag_id": bid, "qid": qid, "peak_off": q_start, "n_peaks": local})
        cursor += local

    desc = np.concatenate(desc_chunks, axis=0) if desc_chunks else np.zeros((0, N_DESC), dtype=np.float32)
    weights = np.concatenate(w_chunks, axis=0) if w_chunks else np.zeros((0,), dtype=np.float32)

    rows = panel.rows
    if not np.array_equal(rows["cell_index"].to_numpy(), np.arange(rows.height)):
        raise ValueError(f"{panel.panel}: cell_index is not 0..N-1")
    row_bids = rows["bag_id"].to_numpy()
    cand_n_peaks = np.array([bag_n_peaks[int(b)] for b in row_bids], dtype=np.int64)
    cand_peak_off = np.zeros(len(cand_n_peaks), dtype=np.int64)
    if len(cand_n_peaks) > 1:
        cand_peak_off[1:] = np.cumsum(cand_n_peaks[:-1])
    total_cand_peaks = int(cand_n_peaks.sum())

    # Precompute flat destination start offset and length for every physical instance in `0..len(panel.cell_index)-1`
    cells = panel.cell_index
    scans = panel.i_spec
    n_inst = len(cells)
    inst_dest = np.empty(n_inst, dtype=np.int64)
    inst_len = spec_len[scans]
    for i in range(n_inst):
        c = int(cells[i])
        b = int(row_bids[c])
        s = int(scans[i])
        inst_dest[i] = cand_peak_off[c] + bag_scan_local_off[(b, s)]

    return {
        "queries": pl.DataFrame(q_records),
        "desc": desc,
        "w": weights,
        "cand_peak_off": cand_peak_off,
        "cand_n_peaks": cand_n_peaks,
        "total_cand_peaks": total_cand_peaks,
        "inst_dest": inst_dest,
        "inst_len": inst_len,
    }


def export_panel_peaks(
    net: ForwardModel,
    panel: StagedEval,
    sidecar,
    out_dir: Path,
    workers: int,
    device: torch.device,
) -> dict:
    """Score one pre-staged panel and write flat fp16 `dens.npy` + `noise.npy` + metadata."""
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = _build_panel_peak_layout(panel)
    total_peaks = layout["total_cand_peaks"]
    inst_dest = layout["inst_dest"]
    inst_len = layout["inst_len"]

    dens_path = out_dir / "dens.npy"
    noise_path = out_dir / "noise.npy"
    dens_mm = np.lib.format.open_memmap(dens_path, mode="w+", dtype=np.float16, shape=(total_peaks,))
    noise_mm = np.lib.format.open_memmap(noise_path, mode="w+", dtype=np.float16, shape=(total_peaks,))
    dens_mm[:] = np.float16(-np.inf)
    noise_mm[:] = np.float16(0.0)

    native_ll = torch.empty(len(panel.cell_index), device=device, dtype=torch.float32)
    signal_ex = torch.empty_like(native_ll)

    readers = []
    features = []
    for shape in panel.shapes:
        if shape.peak_feats:
            raise ValueError("held tape already has peak feature columns")
        augmented = replace(shape, peak_feats=N_PEAK_FEATURES) if net.per_peak_noise else shape
        tile = PeakExportTile(net, augmented, panel.hits).eval()
        static = StaticBatch(shape, device)
        pbuf = PeakBuffer(shape, device) if net.per_peak_noise else None
        if pbuf is not None:
            static.views["p_feat"] = pbuf.output
        features.append(pbuf)
        readers.append(GraphedForward(tile, compile_static(tile, variants=1, fullgraph=True), static, torch.bfloat16))

    matching = torch.zeros(3, dtype=torch.int64, device=device)
    peaks_written = 0
    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step : step + 2])
        n_batch = b - a
        views = panel.shapes[bucket].views(raw)
        scans = physical_slots(views["i_spec"][:n_batch].numpy(), panel.i_spec[a:b])
        counts = views["s_peaks"].numpy()
        if int(views["n"][1]) != n_batch or np.count_nonzero(counts) != len(scans):
            raise ValueError(f"{panel.panel}: instance or distinct spectrum count differs from sealed tape")
        readers[bucket].batch.load(raw)
        if features[bucket] is not None:
            features[bucket].load(sidecar, scans, counts[: len(scans)])
        ll, explained, d_out, n_out, edges, edge_overflow, hit_overflow = readers[bucket](None)
        native_ll[a:b].copy_(ll[:n_batch])
        signal_ex[a:b].copy_(explained[:n_batch])
        matching.add_(torch.stack((edges, edge_overflow, hit_overflow)))

        # Real peaks for instances `0..n_batch-1` occupy `0..n_tile_peaks-1` contiguously in exact instance order!
        lens = inst_len[a:b]
        n_tile_peaks = int(lens.sum())
        if n_tile_peaks > 0:
            d_cpu = d_out[:n_tile_peaks].cpu().numpy()
            n_cpu = n_out[:n_tile_peaks].cpu().numpy()
            dests = inst_dest[a:b]
            src_pos = 0
            for i_loc in range(n_batch):
                L = int(lens[i_loc])
                if L > 0:
                    dst = int(dests[i_loc])
                    dens_mm[dst : dst + L] = d_cpu[src_pos : src_pos + L]
                    noise_mm[dst : dst + L] = n_cpu[src_pos : src_pos + L]
                    src_pos += L
            peaks_written += n_tile_peaks
        if (step + 1) % 1024 == 0:
            print(f"[{panel.panel}] {step + 1}/{len(panel)} tiles ({time.monotonic() - started:.1f}s)", flush=True)

    dens_mm.flush()
    noise_mm.flush()
    del dens_mm, noise_mm

    edges_n, edge_ov, hit_ov = matching.tolist()
    if edges_n <= 0 or edge_ov or hit_ov:
        raise ValueError(f"{panel.panel}: invalid matching totals: {edges_n}, {edge_ov}, {hit_ov}")
    if peaks_written != total_peaks:
        raise ValueError(f"{panel.panel}: wrote {peaks_written} peaks != expected {total_peaks}")

    cells = panel.cell_index
    data = torch.stack((native_ll, signal_ex)).cpu().numpy()
    n_rows = panel.rows.height
    cnt = np.bincount(cells, minlength=n_rows)
    if not np.isfinite(data).all() or (cnt == 0).any():
        raise ValueError(f"{panel.panel}: missing or nonfinite scan score")

    cands = panel.rows.select("panel", "bag_id", "qid", "row", "ik14", "formula", "key", "rank").with_columns(
        pl.Series("fwd_ll", np.bincount(cells, data[0], minlength=n_rows), dtype=pl.Float64),
        pl.Series("fwd_explained", np.bincount(cells, data[1], minlength=n_rows) / cnt, dtype=pl.Float64),
        pl.Series("scan_count", cnt.astype(np.uint32)),
        pl.Series("peak_off", layout["cand_peak_off"], dtype=pl.Int64),
        pl.Series("n_peaks", layout["cand_n_peaks"], dtype=pl.Int64),
    )
    cands.write_parquet(out_dir / "cands.parquet")
    layout["queries"].write_parquet(out_dir / "queries.parquet")
    np.save(out_dir / "desc.npy", layout["desc"], allow_pickle=False)
    np.save(out_dir / "w.npy", layout["w"], allow_pickle=False)

    rec = {
        "format": FORMAT,
        "panel": panel.panel,
        "rows": n_rows,
        "bags": len(layout["queries"]),
        "instances": len(cells),
        "total_cand_peaks": total_peaks,
        "total_query_peaks": int(len(layout["w"])),
        "dens_mb": round(dens_path.stat().st_size / 2**20, 2),
        "peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "wall_s": round(time.monotonic() - started, 2),
    }
    receipt.write(out_dir / "export.json", rec)
    print(json.dumps(rec), flush=True)
    return rec


def export_all(
    data: Path,
    run_dir: Path,
    out_root: Path,
    *,
    workers: int = 2,
    panels_filter: set[str] | None = None,
) -> dict:
    _, stages, peaks, _ = fit_eval.registered_inputs(data, native.Inputs())
    audit = data / fit_eval.GUARD
    saved, finish = resolve_endpoint(run_dir, audit)
    vocab = tuple(saved["config"]["adducts"])

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = ForwardModel(ForwardConfig(**saved["config"]["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)

    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict = {"format": FORMAT, "run": str(run_dir), "checkpoint": finish["checkpoint"], "panels": {}}
    with usage.Scope() as scope:
        for path in stages:
            manifest = json.loads((path / "manifest.json").read_text())
            name = manifest["panel"]
            if panels_filter is not None and name not in panels_filter:
                continue
            p_out = out_root / name
            if (p_out / "export.json").is_file():
                rec = json.loads((p_out / "export.json").read_text())
                if rec.get("format") == FORMAT:
                    summary["panels"][name] = rec
                    continue
            packed = packed_eval_path(path)
            sidecar = PeakFeatureSidecar.open(peaks[name], packed)
            panel = open_staged(path)
            if panel.adducts != vocab:
                raise ValueError(f"{name}: physical adduct vocabulary differs from model")
            torch.cuda.reset_peak_memory_stats()
            rec = export_panel_peaks(model, panel, sidecar, p_out, workers, device)
            summary["panels"][name] = rec
            del panel
            torch.cuda.empty_cache()
    summary["usage"] = scope.report()
    receipt.write(out_root / "export_all.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--panels", default=None, help="Optional comma-separated panel subset")
    args = ap.parse_args()
    pfilt = {s.strip() for s in args.panels.split(",") if s.strip()} if args.panels else None
    export_all(args.data, args.run, args.out, workers=args.workers, panels_filter=pfilt)


if __name__ == "__main__":
    main()
