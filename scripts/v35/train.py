"""Fit the registered four evidence models using the training role alone."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from casmi.usage import Scope, process
from casmi.v35 import choice
from scripts.v35 import choice_plan, features

OUTPUT = Path("data/tmp/v35_choices_20261211")
EPOCHS = 10
BUDGET = 2048


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    return {Path(m.__file__).name: sha(m.__file__) for m in (choice, features, choice_plan)}


@dataclass
class Batch:
    x: torch.Tensor
    g: torch.Tensor
    w: torch.Tensor
    valid: torch.Tensor
    slots: np.ndarray
    target: torch.Tensor | None

    def inputs(self):
        return self.x, self.g, self.w, self.valid


def prepare(data, device, *, training):
    expected = {"start", "ion_off", "global", "obs"} | ({"target"} if training else set())
    if data.keys() != expected:
        raise ValueError("wrong training or inference fields")
    start, off = data["start"], data["ion_off"]
    if data["obs"].shape != (off[-1], 16) or data["global"].shape != (start[-1], 4):
        raise ValueError("unaligned physical slots")
    if training:
        target = data["target"]
        if (
            target.dtype != np.int64
            or target.shape != (len(start) - 1,)
            or not ((target >= 0) & (target < np.diff(start))).all()
        ):
            raise ValueError("invalid target slot")
    batches = []
    obs = torch.as_tensor(data["obs"], device=device)
    g = torch.as_tensor(data["global"], device=device)
    # A single empty observation makes the zero-peak-only case gatherable.
    if not len(obs):
        obs = obs.new_zeros(1, 16)
    for ids in choice_plan.plan(start, off, budget=BUDGET):
        slots, peaks = choice_plan.boundaries(start, off, ids)
        i = torch.from_numpy(slots).to(device)
        p = torch.from_numpy(peaks).to(device)
        valid = i >= 0
        args = features.normalize(obs[p.clamp_min(0)], g[i.clamp_min(0)], valid, p >= 0)
        y = torch.as_tensor(target[ids], device=device) if training else None
        batches.append(Batch(*args, valid, slots, y))
    return batches


def fit_arm(batches, arm, device, *, epochs=EPOCHS):
    torch.manual_seed(421)
    model = choice.PeakCompetition(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.025, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    order = np.random.default_rng(191)
    history = []
    n = sum(len(batch.slots) for batch in batches)
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for idx in order.permutation(len(batches)):
            batch = batches[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(*batch.inputs())
                loss = cross_entropy(logits, batch.target, reduction="sum")
            # A mean inside each bucket would upweight wide slates and short tail batches.
            (loss * (len(batches) / n)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            total.add_(loss.detach())
        history.append(total / n)
        sched.step()
    values = torch.stack(history).cpu().tolist()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite training loss")
    return model.eval().cpu(), values


def train(tmp, grid_sha):
    from scripts.v35 import choices

    then = perf_counter()
    data = choices.fit(uniform=True, grid_sha=grid_sha)
    batches = prepare(data, "cuda", training=True)
    report = dict(
        schema="casmi.v35.fit.v1",
        role="fit",
        allow_promotion=False,
        arms=choice.ARMS,
        uniform=True,
        grid_sha=grid_sha,
        sources=sources(),
        trainer=sha(__file__),
        inputs=sha(choices.__file__),
        epochs=EPOCHS,
        scans=len(data["start"]) - 1,
        slots=len(data["global"]),
        ions=len(data["obs"]),
        batches=len(batches),
        padded_slots=sum(b.slots.size for b in batches),
        padded_ions=sum(b.x.numel() // 16 for b in batches),
        stats={},
    )
    del data
    torch.cuda.synchronize()
    report["load_s"] = perf_counter() - then
    print("Prepared", report, flush=True)
    weights = {}
    for arm in choice.ARMS:
        start = perf_counter()
        model, hist = fit_arm(batches, arm, "cuda")
        weights[arm] = model.state_dict()
        stats = dict(
            train_s=perf_counter() - start, loss=hist, parameters=sum(v.numel() for v in model.parameters())
        )
        report["stats"][arm] = stats
        print(arm, stats, flush=True)
    torch.save(weights, tmp / "weights.pt")
    report.update(
        weights=sha(tmp / "weights.pt"),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        elapsed_s=perf_counter() - then,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-sha", required=True)
    args = parser.parse_args()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with TemporaryDirectory(dir=OUTPUT.parent) as d:
        stage = Path(d) / "fit"
        stage.mkdir()
        with Scope() as scope:
            report = train(stage, args.grid_sha)
        report.update(usage=process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.rename(stage, OUTPUT)
    print("Frozen", sha(OUTPUT / "receipt.json"), flush=True)


if __name__ == "__main__":
    main()
