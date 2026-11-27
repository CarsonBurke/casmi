"""Profile, fit and score the differential head from sealed interaction tapes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from casmi import receipt, usage
from casmi.analog_ctx.differential import DifferentialAligner, contrast
from casmi.cuda_graph import capture, compiled, eager, use_blocking_sync, use_expandable_segments

METRICS = ("loss", "column_ce", "interaction_ce", "swap_loss", "column_margin", "swap_margin", "column_top1")
WARMUP = 3
WINDOW = 256


class Pack:
    """Validate the named arrays before loading them into the GPU lease."""

    def __init__(self, path: Path, fit: bool):
        self.path = path
        self.manifest = path / "pack.json"
        envelope = json.loads(self.manifest.read_text())
        self.binding = receipt.file_digest(self.manifest)
        self.payload = {}
        self.arrays = {}
        names = ("x", "swap", "valid") if fit else ("x", "valid")
        for role in names:
            member = path / f"{role}.npy"
            outputs = envelope.get("outputs", {})
            expected = outputs.get(member.name, outputs.get(role))
            if not expected or receipt.file_digest(member) != {k: expected[k] for k in ("bytes", "sha256")}:
                raise ValueError(f"array outside the signed interaction pack: {member}")
            self.payload[role] = expected
            self.arrays[role] = np.load(member, allow_pickle=False, mmap_mode="c")
        x, valid = self.arrays["x"], self.arrays["valid"]
        if x.ndim not in (3, 4) or x.dtype != np.float16 or not x.size or not x.flags.c_contiguous:
            raise ValueError(f"expected a nonempty C-order fp16 interaction tape: {path}")
        if valid.shape != x.shape[:-2] or valid.dtype != np.bool_:
            raise ValueError(f"valid mask does not bind the candidate and reference slots: {path}")
        if fit:
            swap = self.arrays["swap"]
            if x.ndim != 4 or swap.shape != x.shape or swap.dtype != x.dtype or not swap.flags.c_contiguous:
                raise ValueError("both training views must bind the same contexts, rivals, and feature layout")
            if valid.shape[1] < 2 or not valid[:, 0].all() or (valid.sum(axis=1) < 2).any():
                raise ValueError("every training context needs its truth in slot zero and a valid rival")
        self.feature_names = envelope.get("feature_names", envelope.get("config", {}).get("feature_names"))

    def seal(self) -> dict:
        return {"manifest": self.binding, "payload": self.payload,
                "shape": list(self.arrays["x"].shape), "feature_names": self.feature_names}


def objective(model: DifferentialAligner, x: torch.Tensor, swap: torch.Tensor,
              valid: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    right, wrong = model(torch.stack((x[rows], swap[rows]), dim=0)).unbind(0)
    return contrast(right, wrong, valid[rows])


def cuda_setup() -> None:
    if torch.version.cuda is None:
        raise RuntimeError("DiffSpec training and score require a CUDA build")
    use_expandable_segments()
    use_blocking_sync()


def memory() -> dict:
    return {"cuda_allocated_peak": torch.cuda.max_memory_allocated(),
            "cuda_reserved_peak": torch.cuda.max_memory_reserved()}


def metric_values(totals: torch.Tensor, count: int) -> dict:
    metrics = (totals / count).tolist()
    if not np.isfinite(metrics).all():
        raise RuntimeError(f"non-finite contrast: {dict(zip(METRICS, metrics, strict=True))}")
    return dict(zip(METRICS, metrics, strict=True))


def fit(pack_path: Path, out: Path, steps: int, batch: int, width: int, lr: float, *, profile: bool) -> dict:
    if steps <= WARMUP or min(batch, width) < 1 or lr <= 0.:
        raise ValueError("choose a positive replay count, batch, width and learning rate")
    loaded = monotonic()
    pack = Pack(pack_path, fit=True)
    cuda_setup()
    torch.manual_seed(20261126)
    x, swap, valid = (torch.from_numpy(pack.arrays[k]).to("cuda") for k in ("x", "swap", "valid"))
    model = DifferentialAligner(x.shape[-1], width).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.02, fused=True, capturable=True)
    call = compiled(objective, variants=1, fullgraph=True, dynamic=False)
    rows = torch.empty(batch, device="cuda", dtype=torch.long)
    totals = torch.zeros(len(METRICS), device="cuda")

    def step() -> None:
        rows.random_(len(x))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = call(model, x, swap, valid, rows)
        loss.backward()
        optimizer.step()
        totals.add_(metrics)

    torch.cuda.synchronize()
    load_seconds = monotonic() - loaded
    warm_start = monotonic()
    warm = torch.cuda.Stream()
    for _ in range(WARMUP):
        eager(step, warm)
    torch.cuda.synchronize()
    warm_metrics = metric_values(totals, WARMUP)
    if profile:
        totals.zero_()
    graph = capture(step)
    setup_seconds = monotonic() - warm_start

    windows = []
    repeats = steps if profile else steps - WARMUP
    began = monotonic()
    for first in range(0, repeats, WINDOW):
        count = min(WINDOW, repeats - first)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        wall_start = monotonic()
        for _ in range(count):
            graph.replay()
        stop.record()
        stop.synchronize()
        done = first + count + (0 if profile else WARMUP)
        metrics = metric_values(totals, done)
        window = {"updates": count, "step": done, "cuda_ms": start.elapsed_time(stop),
                  "replay_wall_seconds": monotonic() - wall_start, **metrics, **memory()}
        windows.append(window)
        print(json.dumps(window), flush=True)

    if not profile:
        state = {"model": model.state_dict(), "channels": int(x.shape[-1]), "peaks": int(x.shape[-2]),
                 "width": width, "steps": steps, "pack": pack.seal()}
        checkpoint = out / "model.pt"
        torch.save(state, checkpoint)

    return {"kind": "profile" if profile else "train", "pack": pack.seal(), "steps": steps,
            "warm_updates": WARMUP, "batch": batch, "width": width, "lr": lr,
            "parameters": sum(p.numel() for p in model.parameters()), "load_seconds": load_seconds,
            "warm_compile_and_capture_seconds": setup_seconds, "replay_seconds": monotonic() - began,
            "warm_metrics": warm_metrics, "windows": windows,
            "checkpoint": receipt.file_digest(checkpoint) if not profile else None,
            **memory(), "source": receipt.source_digests(), "versions": receipt.versions()}


@torch.inference_mode()
def score(checkpoint: Path, packs: list[Path], out: Path, batch: int) -> dict:
    if batch < 1 or len({path.name for path in packs}) != len(packs):
        raise ValueError("score requires a positive batch and distinct pack directory names")
    wrapped = json.loads((checkpoint.parent / "fit.json").read_text())
    digest = receipt.file_digest(checkpoint)
    if wrapped.get("kind") != "train" or wrapped.get("checkpoint") != digest:
        raise ValueError("checkpoint does not match a completed signed fit")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["pack"] != wrapped["pack"]:
        raise ValueError("checkpoint and fit report bind different training packs")
    cuda_setup()
    model = DifferentialAligner(state["channels"], state["width"]).to("cuda")
    model.load_state_dict(state["model"])
    model.eval()
    call = compiled(model, variants=1, fullgraph=True, dynamic=False)
    indices = torch.empty(batch, dtype=torch.long, device="cuda")
    panels = {}
    for path in packs:
        start = monotonic()
        pack = Pack(path, fit=False)
        tensor = pack.arrays["x"]
        if tensor.shape[-2:] != (state["peaks"], state["channels"]) or pack.feature_names != state["pack"]["feature_names"]:
            raise ValueError(f"held feature definition differs from the learned interaction tape: {path}")
        known = np.flatnonzero(pack.arrays["valid"].ravel())
        result = np.full(pack.arrays["valid"].shape, np.nan, dtype=np.float32)
        if len(known):
            flat = torch.from_numpy(tensor).view(-1, *tensor.shape[-2:]).to("cuda")
            rows = torch.from_numpy(known).to("cuda")
            active = torch.empty(len(known), device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for left in range(0, len(known), batch):
                    take = rows[left:left + batch]
                    indices[:len(take)].copy_(take)
                    indices[len(take):].fill_(0)
                    active[left:left + len(take)] = call(flat[indices])[:len(take)]
            values = active.cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError(f"non-finite scores for the supported held rows of {path}")
            result.flat[known] = values
            del flat, rows, active
        directory = out if len(packs) == 1 else out / path.name
        directory.mkdir(exist_ok=True)
        target = directory / "scores.npy"
        np.save(target, result, allow_pickle=False)
        panel = {"pack": pack.seal(), "supported_rows": len(known), "seconds": monotonic() - start,
                 "scores": receipt.file_digest(target), "path": str(target.relative_to(out))}
        panels[path.name] = panel
        print(json.dumps({"panel": path.name, **panel, **memory()}), flush=True)
    return {"kind": "score", "checkpoint": digest, "fit": receipt.file_digest(checkpoint.parent / "fit.json"),
            "batch": batch, "panels": panels, **memory(),
            "source": receipt.source_digests(), "versions": receipt.versions()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name in ("profile", "train"):
        train = modes.add_parser(name)
        train.add_argument("--pack", type=Path, required=True)
        train.add_argument("--out", type=Path, required=True)
        train.add_argument("--steps", type=int, default=16 if name == "profile" else 1024)
        train.add_argument("--batch", type=int, default=256)
        train.add_argument("--width", type=int, default=32)
        train.add_argument("--lr", type=float, default=.001)
        if name == "train":
            train.add_argument("--eval-pack", type=Path, action="append")
            train.add_argument("--score-out", type=Path)
    reader = modes.add_parser("score")
    reader.add_argument("--pack", type=Path, action="append", required=True)
    reader.add_argument("--out", type=Path, required=True)
    reader.add_argument("--checkpoint", type=Path, required=True)
    reader.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if args.action == "train" and bool(args.eval_pack) != bool(args.score_out):
        parser.error("train requires both --eval-pack and --score-out to attach scoring")
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        if args.action == "score":
            result = score(args.checkpoint, args.pack, args.out, args.batch)
        else:
            result = fit(args.pack, args.out, args.steps, args.batch, args.width, args.lr,
                         profile=args.action == "profile")
    receipt.write(args.out / f"{args.action if args.action != 'train' else 'fit'}.json", result | {"scope": scope.report()})
    if args.action == "train" and args.eval_pack:
        args.score_out.mkdir(exist_ok=False, parents=True)
        with usage.Scope() as scope:
            result = score(args.out / "model.pt", args.eval_pack, args.score_out, 4096)
        receipt.write(args.score_out / "score.json", result | {"scope": scope.report()})


if __name__ == "__main__":
    main()
