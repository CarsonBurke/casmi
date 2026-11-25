"""Score signed physical analog panels using the frozen CUDA reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.analog_ctx.model import AnalogCtx, ContextBatch, GraphBatch
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from scripts.analog_ctx.coverage import checked
from scripts.analog_ctx.train import shuffled_peak_channels

GRAPH_BLOCK = 1024
PAIR_BLOCK = 768


def load_arrays(path: Path, outputs: dict) -> dict[str, torch.Tensor]:
    arrays = {}
    for key, expected in outputs.items():
        file = path / f"{key}.npy"
        if file.stat().st_size != expected["bytes"]:
            raise ValueError(f"changed packed array: {file}")
        value = np.load(file, allow_pickle=False)
        arrays[key] = torch.from_numpy(value).to("cuda")
    return arrays


class Reader:
    def __init__(self, model: AnalogCtx):
        self.model = model
        self.graph = torch.compile(model.graphs, fullgraph=True, dynamic=True)
        self.scores = torch.compile(model.read, fullgraph=True, dynamic=True)

    def graph_states(self, d: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        n, a, _ = d["atoms"].shape
        states = torch.empty(n, a, self.model.width, device="cuda", dtype=torch.bfloat16)
        axis = torch.arange(a, device="cuda")
        mask = axis < d["n_atoms"][:, None]
        for lo in range(0, n, GRAPH_BLOCK):
            hi = min(lo + GRAPH_BLOCK, n)
            r = torch.arange(lo, lo + GRAPH_BLOCK, device="cuda").clamp_max(n - 1)
            batch = GraphBatch(d["atoms"][r], mask[r], d["adjacent"][r].long(), d["bonds"][r])
            states[lo:hi] = self.graph(batch)[:hi - lo]
        return states, mask

    def __call__(self, d: dict[str, torch.Tensor], shuffle: bool) -> dict[str, np.ndarray]:
        atoms, mask = self.graph_states(d)
        donor = d["donor"].long()
        dv = (donor >= 0) & (d["n_atoms"][donor.clamp_min(0)] > 0)
        valid = torch.arange(d["peaks"].shape[2], device="cuda") < d["peak_len"][..., None]
        peak_state = self.model.encode_peaks(d["peaks"], d["delta"])
        matched = ((d["peaks"][..., 3] > 0) | (d["peaks"][..., 5] > 0) | (d["peaks"][..., 7] > 0)).any(-1)
        n = len(d["candidate"])
        scores = torch.empty(n, device="cuda")
        supported = torch.empty(n, device="cuda", dtype=torch.bool)
        formula_shift = torch.empty_like(supported)
        placebo = torch.empty_like(scores) if shuffle else None
        exact = ((d["peaks"][..., 5] > 0) & valid).any(-1)
        if shuffle:
            placebo_peaks = shuffled_peak_channels(d["peaks"], valid)
            placebo_state = self.model.encode_peaks(placebo_peaks, d["delta"])
        for lo in range(0, n, PAIR_BLOCK):
            hi = min(lo + PAIR_BLOCK, n)
            r = torch.arange(lo, lo + PAIR_BLOCK, device="cuda").clamp_max(n - 1)
            query = d["context"][r].long()
            graph = d["candidate"][r].long()
            eligibility = d["eligible"][r]
            context = ContextBatch(d["peaks"], valid, d["delta"], donor.clamp_min(0), dv, graph, query,
                                   d["map"][r].long(), d["changed"][r], eligibility)
            score, _ = self.scores(atoms, mask, context, peak_state=peak_state)
            scores[lo:hi] = score[:hi - lo]
            valid_row = (eligibility & dv[query] & matched[query]).any(-1) & mask[graph].any(-1)
            supported[lo:hi] = valid_row[:hi - lo]
            formula_shift[lo:hi] = (eligibility & dv[query] & exact[query]).any(-1)[:hi - lo]
            if shuffle:
                ctrl = ContextBatch(placebo_peaks, *context[1:])
                value, _ = self.scores(atoms, mask, ctrl, peak_state=placebo_state)
                placebo[lo:hi] = value[:hi - lo]
        result = {"analog_ctx": scores, "context_available": supported, "formula_shift_available": formula_shift}
        if placebo is not None:
            result["local_shuffle"] = placebo
        return {name: value.cpu().numpy() for name, value in result.items()}


@torch.inference_mode()
def run(checkpoint: Path, paths: list[Path], out: Path) -> dict:
    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(20261124)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AnalogCtx(width=state["width"]).cuda().eval()
    model.load_state_dict(state["state"])
    read = Reader(model)
    results = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for path in paths:
            meta_path = path / "eval-pack.json"
            meta = json.loads(meta_path.read_text())
            sections: dict[str, list[np.ndarray]] = {}
            started = monotonic()
            for name, shard in meta["shards"].items():
                arrays = load_arrays(path / name, shard["output"])
                columns = read(arrays, shuffle=meta["panel"] == "np500")
                values = columns["analog_ctx"]
                if len(values) != shard["rows"] or not np.isfinite(values).all():
                    raise ValueError(f"{path}/{name}: invalid model predictions")
                for key, array in columns.items():
                    sections.setdefault(key, []).append(array)
                del arrays
            outputs = {key: np.concatenate(arrays) for key, arrays in sections.items()}
            rows = pl.read_parquet(checked(path / "rows.parquet", meta["roster"]))
            if len(outputs["analog_ctx"]) != len(rows) or len(rows) != meta["rows"]:
                raise ValueError("panel scores and signed candidate roster differ")
            result = rows.with_columns(*(pl.Series(key, value) for key, value in outputs.items()))
            file = out / f"{meta['panel']}.parquet"
            result.write_parquet(file)
            supported = int(outputs["context_available"].sum())
            results[meta["panel"]] = {"rows": len(rows), "supported_rows": supported,
                                       "wall_seconds": monotonic() - started, "scores": receipt.file_digest(file),
                                       "pack": receipt.file_digest(meta_path)}
            print(f"{meta['panel']}: {len(rows):,} scores, {supported:,} supported", flush=True)
    return {"checkpoint": receipt.file_digest(checkpoint), "panels": results,
            "cuda_peak_allocated": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved": torch.cuda.max_memory_reserved(), "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packs", type=Path, nargs="+")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = run(args.checkpoint, args.packs, args.out)
    result["scope"] = scope.report()
    receipt.write(args.out / "scores.json", result)


if __name__ == "__main__":
    main()
