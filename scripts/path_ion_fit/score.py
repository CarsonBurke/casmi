"""Score the guarded fixed checkpoint on prepacked full physical slates."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, use_expandable_segments
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_fit.network import PathIonScorer, peak_marks
from scripts.path_ion_fit.replay import replay_buffers
from scripts.path_ion_fit.train import FORMAT, RECIPES

# Leave the final fused reader enough parallel work without staging a full
# dense candidate-by-peak activation matrix for the whole panel.
BLOCK_INSTANCES = 4096


def prefix(lengths):
    return np.r_[0, np.cumsum(lengths, dtype=np.int64)]


@dataclass
class PeakLayout:
    scan: np.ndarray
    instance_off: np.ndarray
    formula_off: np.ndarray
    target: np.ndarray
    group_count: np.ndarray
    scan_rows: np.ndarray
    scan_off: np.ndarray

    @classmethod
    def build(cls, rows, cell, spec, spectrum_off):
        if not np.array_equal(rows["cell_index"].to_numpy(), np.arange(rows.height)):
            raise ValueError("candidate offsets differ from signed draw order")
        if not len(cell) or cell.min() < 0 or cell.max() >= rows.height or len(spec) != len(cell):
            raise ValueError("physical candidate/scan map is out of range")
        scans, sx = np.unique(spec, return_inverse=True)
        length = np.diff(spectrum_off)[scans]
        if (length <= 0).any():
            raise ValueError("empty acquisition in physical score tape")
        names = ("bag_id", "formula")
        groups = rows.select(*names).unique(maintain_order=True).with_row_index("formula_slate")
        per_cell = rows.join(groups, on=names, validate="m:1", maintain_order="left")["formula_slate"].to_numpy()
        formula_scan = per_cell[cell].astype(np.int64) * len(scans) + sx
        unique, order, target, count = np.unique(formula_scan, return_index=True,
                                                 return_inverse=True, return_counts=True)
        if len(np.unique(cell.astype(np.int64) * len(scans) + sx)) != len(cell):
            raise ValueError("one candidate/acquisition would contribute twice")
        # The existence of each candidate/scan cartesian cell was sealed by CPU
        # staging. Each reconstructed slate-peak denominator contains exactly
        # the real candidates with that same formula and acquisition.
        assert np.array_equal(unique % len(scans), sx[order])
        return cls(sx, prefix(length[sx]), prefix(length[sx[order]]), target, count, scans, prefix(length))

    @staticmethod
    def ids(offset, base, lengths, start, stop):
        local = np.arange(offset[stop] - offset[start]) - np.repeat(offset[start:stop] - offset[start], lengths)
        return np.repeat(base, lengths) + local


class EmitTile(nn.Module):
    def __init__(self, scorer, shape, hits):
        super().__init__()
        self.scorer, self.shape, self.hits = scorer, shape, hits

    def forward(self, v):
        out, batch, _ = self.scorer.emit(v, self.shape, self.hits)
        density = out.get("peak_signal")
        if density is not None:
            density = density + batch["log_range"][batch["peak_spec"]]
        return density, out["spec_ll"], out["explained"], out["edge_overflow"], out["hit_overflow"]



@torch.inference_mode()
def score_panel(net, panel, workers, device):
    corrected = net.readout is not None
    if corrected:
        order = PeakLayout.build(panel.rows, panel.cell_index, panel.i_spec, panel.spectra.off)
        flat = torch.empty(int(order.instance_off[-1]), device=device)
    native = torch.empty(len(panel.cell_index), device=device)
    explained = torch.empty_like(native) if not corrected else None
    readers = []
    for shape in panel.shapes:
        tile = EmitTile(net, shape, panel.hits).eval()
        readers.append(GraphedForward(tile, tile, StaticBatch(shape, device), torch.bfloat16))
    overflow = torch.zeros((), device=device, dtype=torch.int64)
    for i, bucket, buffer in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[i:i + 2])
        density, ll, signal, edge_over, hit_over = readers[bucket](buffer)
        if corrected:
            p, q = map(int, order.instance_off[[a, b]])
            flat[p:q].copy_(density[:q - p])
        native[a:b].copy_(ll[:b - a])
        if explained is not None:
            explained[a:b].copy_(signal[:b - a])
        overflow.add_(edge_over + hit_over)
        if (i + 1) % 1024 == 0:
            if int(overflow):
                raise ValueError(f"{panel.panel} native forward matching overflow")
            print(f"{panel.panel} {i + 1}/{len(panel)} physical tiles", flush=True)
    if int(overflow):
        raise ValueError(f"{panel.panel} native forward matching overflow")

    if not corrected:
        cell = torch.as_tensor(panel.cell_index.copy(), device=device)
        empty = native.new_zeros(panel.rows.height)
        summed = empty.index_add(0, cell, native)
        signal = empty.index_add(0, cell, explained)
        count = empty.index_add(0, cell, torch.ones_like(native))
        if not bool(torch.isfinite(summed).all() & torch.isfinite(signal).all() & (count > 0).all()):
            raise ValueError(f"{panel.panel} contains incomplete likelihood scores")
        values = summed.cpu().numpy()
        return panel.rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
            pl.Series("score", values), pl.Series("ll", values), pl.Series("correction", np.zeros_like(values)),
            pl.Series("mean_explained", (signal / count).cpu().numpy()),
        )

    best = torch.full((int(order.formula_off[-1]),), -torch.inf, device=device)
    reached = torch.zeros_like(best)
    counts = torch.as_tensor(np.repeat(order.group_count, np.diff(order.formula_off)),
                             device=device, dtype=torch.float32)
    lens = np.diff(order.instance_off)
    group_base = order.formula_off[order.target]
    for a in range(0, len(native), BLOCK_INSTANCES):
        b = min(a + BLOCK_INSTANCES, len(native))
        ids = order.ids(order.instance_off, group_base[a:b], lens[a:b], a, b)
        index = torch.as_tensor(ids, device=device)
        signal = flat[order.instance_off[a]:order.instance_off[b]]
        best.scatter_reduce_(0, index, signal, reduce="amax")
        reached.index_add_(0, index, signal.isfinite().float())
    reach = reached / counts

    store = panel.spectra
    scan_len = np.diff(order.scan_off)
    kept_peaks = order.ids(order.scan_off, store.off[order.scan_rows], scan_len, 0, len(scan_len))
    weight = store.w[kept_peaks]
    marks = peak_marks(
        torch.as_tensor(store.mz[kept_peaks], dtype=torch.float32, device=device),
        torch.as_tensor(weight, device=device),
        torch.as_tensor(np.repeat(store.precursor_mz[order.scan_rows], scan_len), dtype=torch.float32, device=device),
        torch.as_tensor(np.repeat(np.maximum.reduceat(weight, order.scan_off[:-1]), scan_len), device=device),
        torch.as_tensor(np.repeat(scan_len, scan_len), device=device),
    )
    weight = torch.as_tensor(weight, device=device)
    correction = torch.zeros(panel.rows.height, device=device)
    ll_sum = torch.zeros_like(correction)
    for a in range(0, len(native), BLOCK_INSTANCES):
        b = min(a + BLOCK_INSTANCES, len(native))
        p, q = order.instance_off[[a, b]]
        size = lens[a:b]
        ids = torch.as_tensor(order.ids(order.instance_off, group_base[a:b], size, a, b), device=device)
        peaks = torch.as_tensor(order.ids(order.instance_off, order.scan_off[order.scan[a:b]], size, a, b), device=device)
        cells = panel.cell_index[a:b]
        cell = torch.as_tensor(cells.copy(), device=device)
        peak_cell = torch.as_tensor(np.repeat(cells, size), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            term = net.correction(flat[p:q], best[ids], reach[ids], marks[peaks], weight[peaks])
        correction.index_add_(0, peak_cell, term)
        ll_sum.index_add_(0, cell, native[a:b])
    score = net.readout.a.exp() * ll_sum + correction
    if not bool(torch.isfinite(score).all() & torch.isfinite(ll_sum).all()):
        raise ValueError(f"{panel.panel} contains nonfinite eligible scores")
    return panel.rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
        pl.Series("score", score.cpu().numpy()),
        pl.Series("ll", ll_sum.cpu().numpy()),
        pl.Series("correction", correction.cpu().numpy()),
    )


def score(run, inputs, out, workers):
    artifact = run / "ema_fixed.pt"
    finish = json.loads((run / "result.json").read_text())
    digest = receipt.file_digest(artifact)
    recipe = finish.get("recipe", "v1")
    if finish["checkpoint"] != digest or finish["initializer"] is not None:
        raise ValueError("unqualified PathIon checkpoint")
    saved = torch.load(artifact, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if recipe == "v3":
        from scripts.path_ion_full.train import qualify_checkpoint

        total = qualify_checkpoint(cfg, finish)
    else:
        total = RECIPES[recipe]
    if finish["step"] != total:
        raise ValueError("unqualified PathIon endpoint")
    if (cfg["format"] != FORMAT or cfg["initializer"] is not None or cfg["guard"] != finish["guard"]
            or saved["step"] != total or cfg["fixed_steps"] != total or cfg.get("recipe", "v1") != recipe):
        raise ValueError("PathIon fixed endpoint disagrees with guarded receipt")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")
    vocab = tuple(cfg["adducts"])
    net = PathIonScorer(len(vocab), recipe).to(device).eval()
    net.load_state_dict(saved["weights"], strict=True)
    outcomes = []
    bindings = {}
    with usage.Scope() as scope:
        for path in inputs:
            t0 = time.monotonic()
            manifest = path / "manifest.json"
            name = json.loads(manifest.read_text())["panel"]
            if name in bindings or Path(name).name != name:
                raise ValueError("duplicate or invalid evaluation panel")
            bindings[name] = receipt.file_digest(manifest)
            binding = {"checkpoint": digest, "guard": finish["guard"], "input": bindings[name]}
            tape = out / f"{name}.parquet"
            marker = out / f"{name}.json"
            if marker.is_file():
                recorded = json.loads(marker.read_text())
                if recorded["binding"] != binding or recorded["output"] != receipt.file_digest(tape):
                    raise ValueError(f"completed {name} panel no longer matches its inputs")
                result = pl.read_parquet(tape)
            else:
                panel = open_staged(path)
                if panel.adducts != vocab:
                    raise ValueError(f"{name} adduct vocabulary differs from guarded fit")
                result = score_panel(net, panel, workers, device)
                del panel
                torch.cuda.empty_cache()
                pending = tape.with_suffix(".tmp")
                result.write_parquet(pending)
                pending.replace(tape)
                receipt.write(marker, {"binding": binding, "output": receipt.file_digest(tape)})
            outcomes.append(result)
            print(json.dumps({"panel": name, "rows": result.height, "wall_s": time.monotonic() - t0,
                              "peak_gib": torch.cuda.max_memory_reserved() / 2**30}), flush=True)
        tape = out / "scores.parquet"
        pending = tape.with_suffix(".tmp")
        pl.concat(outcomes, how="vertical_relaxed").write_parquet(pending)
        pending.replace(tape)
        receipt.write(out / "scores.json", {
            "checkpoint": digest, "guard": finish["guard"], "fit_result": receipt.file_digest(run / "result.json"),
            "output": receipt.file_digest(tape),
            "panels": bindings, "usage": scope.report(),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    score(a.run, a.inputs, a.out, a.workers)


if __name__ == "__main__":
    main()
