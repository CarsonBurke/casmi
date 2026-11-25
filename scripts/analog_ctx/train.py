"""Train AnalogCtx on the signed listwise pack with template withholding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.analog_ctx.model import AnalogCtx, ContextBatch, GraphBatch, template_dropout
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments


class TrainingPack:
    def __init__(self, path: Path):
        meta = json.loads((path / "training-pack.json").read_text())
        self.data = {}
        for name, expected in meta["outputs"].items():
            src = path / f"{name}.npy"
            if src.stat().st_size != expected["bytes"]:
                raise ValueError(f"{src} no longer addresses the signed training pack")
            value = np.load(src, allow_pickle=False)
            self.data[name] = torch.from_numpy(value).to("cuda")
        self.binding = receipt.file_digest(path / "training-pack.json")
        self.queries = int(meta["queries"])


def select_batch(data: dict[str, torch.Tensor], rows: torch.Tensor) -> tuple[GraphBatch, ContextBatch, torch.Tensor]:
    cs, ds = data["candidate"][rows], data["donor"][rows]
    b, c = cs.shape
    k = ds.shape[1]
    indices = torch.cat((cs.flatten(), ds.flatten())).clamp_min(0).to(torch.int64)
    atoms = data["atoms"][indices]
    axis = torch.arange(atoms.shape[1], device=atoms.device)
    valid = axis < data["n_atoms"][indices, None]
    gb = GraphBatch(atoms, valid, data["adjacent"][indices].to(torch.int64), data["bonds"][indices])
    peaks = data["peaks"][rows]
    present = torch.arange(peaks.shape[2], device=atoms.device) < data["peak_len"][rows, :, None]
    candidate_rows = torch.arange(b * c, device=atoms.device)
    donor_rows = torch.arange(b * k, device=atoms.device).reshape(b, k) + b * c
    batch = ContextBatch(peaks, present, data["delta"][rows], donor_rows, (ds >= 0) & valid[b * c:].any(-1).reshape(b, k),
                         candidate_rows, candidate_rows // c,
                         data["map"][rows].reshape(b * c, k, -1).to(torch.int64),
                         data["changed"][rows].reshape(b * c, k, -1), data["eligible"][rows].reshape(b * c, k))
    return gb, batch, (cs >= 0) & valid[:b * c].any(-1).reshape(b, c)


def shuffled_peak_channels(peaks: torch.Tensor, peak_valid: torch.Tensor) -> torch.Tensor:
    """Relocate donor-ion evidence among valid query peaks without changing the donor graphs or masks."""
    n = peak_valid.sum(-1)
    p = peaks.shape[-2]
    shift = 1 + (torch.rand(n.shape, device=n.device) * (n - 1).clamp_min(0)).to(torch.int64)
    new_peak = (torch.arange(p, device=n.device) + shift[..., None]) % n.clamp_min(1)[..., None]
    channels = peaks[..., 3:9]
    shuffled = channels.gather(-2, new_peak[..., None].expand_as(channels))
    shuffled = shuffled * peak_valid[..., None]
    return torch.cat((peaks[..., :3], shuffled, peaks[..., 9:]), dim=-1)


def objective(model: AnalogCtx, data: dict[str, torch.Tensor], rows: torch.Tensor,
              shuffle_weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gb, batch, valid = select_batch(data, rows)
    k = batch.donor_valid.shape[-1]
    ranks = torch.arange(k, device=rows.device).expand_as(batch.donor_valid)
    ranks = ranks.masked_fill(~batch.donor_valid, -1)
    count = torch.randint(0, k + 1, rows.shape, device=rows.device)
    r = torch.rand(rows.shape, device=rows.device)
    radius = torch.where(r < 0.5, 1.1, 0.6 + (r - 0.5) * 0.6)
    drop = template_dropout(ranks, data["radii"][rows], count, radius)
    state = model.graphs(gb)
    scores, _ = model.read(state, gb.valid, batch, drop)
    scores = scores.float().reshape_as(valid).masked_fill(~valid, -torch.inf)
    classification = -F.log_softmax(scores, dim=-1)[:, 0].mean()

    control_peaks = shuffled_peak_channels(batch.peaks, batch.peak_valid)
    placebo, _ = model.read(state, gb.valid, ContextBatch(control_peaks, *batch[1:]), drop)
    placebo = placebo.float().reshape_as(valid).masked_fill(~valid, 0)
    centered = placebo - placebo.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
    control = (centered.square() * valid).sum(-1) / valid.sum(-1)
    control = control.mean()
    return classification + shuffle_weight * control, classification, control


def train(path: Path, out: Path, steps: int, batch_size: int, width: int) -> dict:
    if steps < 4:
        raise ValueError("the recipe requires substantial listwise optimization")
    use_expandable_segments()
    use_blocking_sync()
    device = torch.device("cuda")
    torch.manual_seed(20261124)
    pack = TrainingPack(path)
    model = AnalogCtx(width=width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.02, fused=True, capturable=True)
    compiled = torch.compile(objective, fullgraph=True)
    rows = torch.empty(batch_size, dtype=torch.int64, device=device)
    totals = torch.zeros(3, device=device)
    started = monotonic()

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = compiled(model, pack.data, rows, 0.15)
        result[0].backward()
        optimizer.step()
        with torch.no_grad():
            for i, value in enumerate(result):
                totals[i].add_(value)

    # Prime the forward/backward compile caches and allocate optimizer state
    # on the same training stream before capturing the full update.
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            rows.random_(pack.queries)
            step()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    compile_seconds = monotonic() - started
    print(f"compiled objective and first three updates in {compile_seconds:.3f} s", flush=True)
    graph = torch.cuda.CUDAGraph()
    rows.random_(pack.queries)
    with torch.cuda.graph(graph):
        step()

    pure = monotonic()
    for s in range(3, steps):
        rows.random_(pack.queries)
        graph.replay()
        if (s + 1) % 256 == 0:
            m = (totals / (s + 1)).tolist()
            print(f"{s + 1}/{steps} loss={m[0]:.4f} list={m[1]:.4f} perm_var={m[2]:.5f}", flush=True)
    metrics = (totals / steps).tolist()
    if not np.isfinite(metrics).all():
        raise ValueError("AnalogCtx training produced a non-finite objective")
    train_seconds = monotonic() - pure
    checkpoint = out / "model.pt"
    torch.save({"state": model.state_dict(), "width": width, "steps": steps, "pack": pack.binding}, checkpoint)
    return {"checkpoint": receipt.file_digest(checkpoint), "pack": pack.binding, "batch_size": batch_size,
            "steps": steps, "queries": pack.queries, "width": width, "compile_seconds": compile_seconds,
            "train_seconds": train_seconds, "loss_list_perm_var": metrics,
            "cuda_allocated_peak": torch.cuda.max_memory_allocated(),
            "cuda_reserved_peak": torch.cuda.max_memory_reserved(), "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1792)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--width", type=int, default=32)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = train(args.pack, args.out, args.steps, args.batch, args.width)
    result["scope"] = scope.report()
    receipt.write(args.out / "fit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
