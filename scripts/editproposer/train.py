"""Profile or fit the matched edit-proposer arms from a signed CPU training pack."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from casmi import receipt, usage
from casmi.cuda_graph import capture, compiled, eager
from casmi.edit_proposer import EditProposer, edit_loss

FIELDS = ("atom_features", "bonds", "atom_valid", "peaks", "peak_valid", "delta", "actions", "action_valid", "positive")
WARM_STEPS = 2
PROFILE_STEPS = 50
QUERY_ATOM_TAIL = 2


@dataclass(frozen=True)
class TrainingPack:
    arrays: tuple[np.ndarray, ...]
    operations: int
    digest: dict

    @property
    def rows(self) -> int:
        return len(self.arrays[0])

    @property
    def model_dimensions(self) -> dict[str, int]:
        atoms, _, _, peaks, _, delta, *_ = self.arrays
        return {"atom_features": atoms.shape[-1], "peak_features": peaks.shape[-1],
                "delta_features": delta.shape[-1], "operations": self.operations}

    @classmethod
    def load(cls, directory: Path) -> TrainingPack:
        path = directory / "train.npz"
        manifest = json.loads((directory / "pack.json").read_text())
        digest = receipt.file_digest(path)
        if manifest.get("outputs", {}).get(path.name) != digest:
            raise ValueError("training archive does not match its signed pack.json")
        with np.load(path, allow_pickle=False) as packed:
            missing = set(FIELDS) - set(packed.files)
            if missing:
                raise ValueError(f"training archive lacks {', '.join(sorted(missing))}")
            arrays = tuple(packed[field] for field in FIELDS)
        return cls(arrays, validate(arrays), digest)

    def to_device(self, device: torch.device) -> tuple[Tensor, ...]:
        return tuple(torch.from_numpy(values).to(device) for values in self.arrays)


def validate(arrays: tuple[np.ndarray, ...]) -> int:
    atoms, bonds, atom_valid, peaks, peak_valid, delta, actions, action_valid, positive = arrays
    if atoms.ndim != 3 or not min(atoms.shape) or atoms.shape[2] <= QUERY_ATOM_TAIL:
        raise ValueError("atom_features must have (rows, atoms, features), including two query-only features")
    n, a = atoms.shape[:2]
    if bonds.shape != (n, a, a) or bonds.dtype.kind not in "iu":
        raise ValueError("bonds must contain square integer atom-pair tables")
    if peaks.ndim != 3 or peaks.shape[0] != n or not min(peaks.shape[1:]):
        raise ValueError("peaks must have nonempty (rows, peaks, features)")
    if delta.ndim != 2 or delta.shape[0] != n or not delta.shape[1]:
        raise ValueError("delta must have nonempty (rows, elements)")
    if actions.ndim != 3 or actions.shape[0] != n or actions.shape[1] == 0 or actions.shape[2] != 5:
        raise ValueError("actions must have nonempty (rows, actions, 5)")
    if actions.dtype.kind != "i":
        raise ValueError("actions must use signed integers for the -1 endpoint sentinel")
    if any(v.dtype not in (np.float16, np.float32) for v in (atoms, peaks, delta)):
        raise ValueError("atom, peak and formula-delta features must use float16 or float32")
    for name, mask, shape in (
        ("atom_valid", atom_valid, (n, a)), ("peak_valid", peak_valid, peaks.shape[:2]),
        ("action_valid", action_valid, actions.shape[:2]), ("positive", positive, actions.shape[:2]),
    ):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError(f"{name} must be boolean with shape {shape}")
    operations = 0
    for begin in range(0, n, 512):
        group = slice(begin, begin + 512)
        atoms_live, peaks_live = atom_valid[group], peak_valid[group]
        if (not np.isfinite(atoms[group][atoms_live]).all() or not np.isfinite(peaks[group][peaks_live]).all()
                or not np.isfinite(delta[group]).all()):
            raise ValueError("active atom, peak and delta features must be finite")
        present = action_valid[group]
        labels = positive[group]
        if (labels & ~present).any() or not labels.any(1).all():
            raise ValueError("every training row needs a positive action and labels must point to live actions")
        bag, slot = np.nonzero(present)
        live = actions[group][bag, slot]
        op, ends = live[:, 0], live[:, 1:]
        if (op < 0).any() or (ends < -1).any() or (ends >= a).any():
            raise ValueError("active action references an invalid operation or atom")
        if not (atoms_live[bag[:, None], ends.clip(min=0)] | (ends == -1)).all():
            raise ValueError("active action points into atom padding")
        switch = op == 0
        if (ends[switch, 0] < 0).any() or (ends[switch, 2] < 0).any():
            raise ValueError("2-switch endpoints a and c must be heavy atoms")
        valid_bonds = bonds[group][atoms_live[:, None, :] & atoms_live[:, :, None]]
        if (valid_bonds < 0).any() or (valid_bonds > 4).any():
            raise ValueError("live atom pairs require bond types 0–4")
        operations = max(operations, int(op.max()) + 1)
    return operations


def batches(rows: int, batch_size: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Whole-epoch permutations with zero-weight tail padding and a fixed shape."""
    if min(rows, batch_size, steps) <= 0:
        raise ValueError("batch planning requires positive rows, width and steps")
    per_epoch = math.ceil(rows / batch_size)
    rng = np.random.default_rng(0)
    indices = np.empty((steps, batch_size), np.int64)
    counts = np.full(steps, batch_size, np.int64)
    for first in range(0, steps, per_epoch):
        take = min(per_epoch, steps - first)
        perm = rng.permutation(rows)[:take * batch_size]
        extra = take * batch_size - len(perm)
        indices[first:first + take] = np.pad(perm, (0, extra), mode="edge").reshape(take, batch_size)
        counts[first + take - 1] -= extra
    return indices, counts


def zero_query_atom_features_(atoms: Tensor) -> Tensor:
    """Remove query-derived fragment features from an owned atom batch in-place."""
    atoms[..., -QUERY_ATOM_TAIL:] = 0
    return atoms


def batch_loss(logits: Tensor, positive: Tensor, live: Tensor) -> Tensor:
    # All legal slots are declared positive in padded rows, whose loss is
    # exactly zero. Rescale the batch mean by the count of actual rows.
    return edit_loss(logits, positive | ~live[:, None]) * (len(live) / live.sum())


class Fitter:
    def __init__(self, model: EditProposer, arrays: tuple[Tensor, ...], indices: Tensor, counts: Tensor,
                 lr: float, weight_decay: float):
        self.model, self.arrays, self.indices, self.counts = model, arrays, indices, counts
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                          fused=True, capturable=True)
        self.device = indices.device
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.last_loss = torch.empty((), device=self.device)
        self.batch_slots = torch.arange(indices.shape[1], device=self.device)

    def _loss(self, position: Tensor) -> Tensor:
        indices = self.indices.index_select(0, position).squeeze(0)
        live = self.batch_slots < self.counts.index_select(0, position)
        atoms, *features, positive = (value[indices] for value in self.arrays)
        if self.model.peak_read is None:
            zero_query_atom_features_(atoms)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.model(atoms, *features)
        return batch_loss(logits, positive, live)

    def run(self, steps: int) -> tuple[dict, float]:
        loss_fn = compiled(self._loss, variants=1, fullgraph=True)

        def step():
            self.optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(self.position)
            loss.backward()
            self.optimizer.step()
            self.last_loss.copy_(loss.detach())
            self.position.add_(1)

        warm = min(WARM_STEPS, steps)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        stream = torch.cuda.Stream(device=self.device)
        for _ in range(warm):
            eager(step, stream)
        graph = capture(step) if warm < steps else None
        torch.cuda.synchronize(self.device)
        setup = time.perf_counter() - start
        before = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        if graph is not None:
            for _ in range(warm, steps):
                graph.replay()
        end.record()
        end.synchronize()
        final_loss = float(self.last_loss.item())
        if int(self.position.item()) != steps or not math.isfinite(final_loss):
            raise RuntimeError("captured training did not complete its finite loss schedule")
        return {
            "optimizer_steps": steps,
            "warmup_steps": warm,
            "measured_steps": steps - warm,
            "setup_seconds": setup,
            "captured_seconds": begin.elapsed_time(end) / 1000,
            "allocated_warm_bytes": before,
            "reserved_warm_bytes": reserved,
            "allocated_peak_bytes": torch.cuda.max_memory_allocated(self.device),
            "reserved_peak_bytes": torch.cuda.max_memory_reserved(self.device),
        }, final_loss


def action_embargo(path: Path, manifest: Path, digest: dict, rows: int) -> None:
    audit = json.loads(path.read_text())
    inputs = audit["binding"]["inputs"]
    if (audit["matches"] or audit["fit_cases"] != rows or inputs["train_pack"] != digest
            or inputs["train_manifest"] != receipt.file_digest(manifest)):
        raise ValueError("fit requires a passing exact action-product embargo for its pack")


def run(args) -> None:
    pack_dir, destination = args.pack, args.out
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("the output directory already contains another run")
    destination.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=destination.parent, prefix=".edit-fit-") as tmp:
        staged = Path(tmp)
        began = time.perf_counter()
        pack = TrainingPack.load(pack_dir)
        inputs_bytes = sum(x.nbytes for x in pack.arrays)
        rows = pack.rows
        action_embargo(args.action_audit, pack_dir / "pack.json", pack.digest, rows)
        fit_steps = args.epochs * math.ceil(rows / args.batch_size)
        profile_steps = WARM_STEPS + PROFILE_STEPS
        steps = profile_steps if args.mode == "profile" else fit_steps
        # Keep all compiled input shapes identical in the profile and in the fit.
        plan, counts = batches(rows, args.batch_size, max(fit_steps, profile_steps))
        dimensions = pack.model_dimensions | {"width": args.width, "heads": args.heads, "layers": args.layers}
        binding = receipt.receipt({"pack": pack_dir / "pack.json", "action_audit": args.action_audit}, {
            "mode": args.mode, "epochs": args.epochs, "steps": steps, "schedule_steps": len(plan),
            "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay, "model": dimensions,
            "structure_atom_zero_tail": QUERY_ATOM_TAIL, "dtype": "autocast-bfloat16",
        })
        binding["inputs"]["train"] = pack.digest
        ready = time.perf_counter()
        resident = pack.to_device(dev)
        del pack
        indices = torch.from_numpy(plan).to(dev)
        live_counts = torch.from_numpy(counts).to(dev)
        torch.cuda.synchronize(dev)
        report = {"binding": binding, "rows": rows, "input_bytes": inputs_bytes,
                  "host_setup_seconds": ready - began, "device_stage_seconds": time.perf_counter() - ready, "arms": {}}
        for name, spectral in (("spectral", True), ("structure", False)):
            torch.manual_seed(0)
            model_config = dimensions | {"spectral": spectral}
            model = EditProposer(**model_config).to(dev)
            fitter = Fitter(model, resident, indices, live_counts, args.lr, args.weight_decay)
            performance, final_loss = fitter.run(steps)
            report["arms"][name] = performance
            if args.mode == "fit":
                performance["last_batch_loss"] = final_loss
                checkpoint = staged / f"{name}.pt"
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "model_config": model_config, "binding": binding,
                            "structure_atom_zero_tail": 0 if spectral else QUERY_ATOM_TAIL}, checkpoint)
                performance["checkpoint"] = receipt.file_digest(checkpoint)
            print(json.dumps({name: performance}), flush=True)
            del fitter, model
        report["elapsed_seconds"] = time.perf_counter() - began
        report["usage"] = scope.report()
        receipt.write(staged / f"{args.mode}.json", report)
        os.replace(staged, destination)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("profile", "fit"))
    cli.add_argument("--pack", type=Path, required=True, help="signed CPU pack directory")
    cli.add_argument("--out", type=Path, required=True, help="new output directory")
    cli.add_argument("--action-audit", type=Path, required=True, help="passing exact action-product embargo")
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--width", type=int, default=64)
    cli.add_argument("--heads", type=int, default=4)
    cli.add_argument("--layers", type=int, default=2)
    cli.add_argument("--lr", type=float, default=.002)
    cli.add_argument("--weight-decay", type=float, default=.05)
    args = cli.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.heads, args.layers) <= 0 or args.width % args.heads:
        cli.error("use positive epochs and dimensions, with width divisible by heads")
    if not 0 < args.lr < 1 or not 0 <= args.weight_decay < 1:
        cli.error("invalid AdamW learning rate or weight decay")
    if not torch.cuda.is_available():
        cli.error("training and profiling require CUDA")
    run(args)


if __name__ == "__main__":
    main()
