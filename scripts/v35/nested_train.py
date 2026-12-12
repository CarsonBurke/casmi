"""Train the escape probability on anonymous withheld proposals from the fit grid alone."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from casmi.usage import Scope, process
from casmi.v35 import choice, nested
from scripts.v35 import choices, nested_view, provenance, train

TEACHER = "a30278f8992c03fef54916429c0b1e9ef65429a1f2a12831f57ef0829bda6631"
OUTPUT = Path("data/tmp/v35_nested_20261211/fit")
EPOCHS = 16


def authenticated(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Failed input authentication: {path.name}")
    return raw


def sources():
    modules = (choices, train, nested, nested_view, provenance)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {**train.sources(), **{p.name: train.sha(p) for p in files}}


def weights(path, digest):
    raw = authenticated(path, digest)
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def teacher(device):
    meta = json.loads(authenticated(train.OUTPUT / "receipt.json", TEACHER))
    if (
        meta["sources"] != train.sources()
        or meta["inputs"] != train.sha(choices.__file__)
        or meta["trainer"] != train.sha(train.__file__)
        or meta["allow_promotion"] is not False
        or meta["role"] != "fit"
        or not meta["uniform"]
        or meta["grid_sha"] != provenance.FIT
    ):
        raise ValueError("Different teacher or projection")
    state = weights(train.OUTPUT / "weights.pt", meta["weights"])
    model = choice.PeakCompetition("full")
    model.load_state_dict(state["full"])
    return model.to(device=device, dtype=torch.double).eval().requires_grad_(False)


class Batch(NamedTuple):
    features: torch.Tensor
    valid: torch.Tensor
    absent: torch.Tensor
    coarse: torch.Tensor


def _indices(slots, start):
    """Map first flattened slot back to its anonymous query after width bucketing."""
    ids = np.searchsorted(start[:-1], slots[:, 0])
    if not np.array_equal(start[:-1][ids], slots[:, 0]):
        raise ValueError("First slot does not begin a query")
    return ids


def _double(batch):
    return batch.x.double(), batch.g.double(), batch.w.double(), batch.valid


@torch.no_grad()
def _target(teacher_model, full, device):
    # Separate lifetime from the small view. Only one scalar per training
    # question crosses the full-to-visible boundary.
    rows, values = [], []
    for batch in train.prepare(full, device, training=False):
        rows.append(_indices(batch.slots, full["start"]))
        values.append(nested.withheld_probability(teacher_model(*_double(batch)), batch.valid))
    ids = np.concatenate(rows)
    if not np.array_equal(np.sort(ids), np.arange(len(full["start"]) - 1)):
        raise ValueError("Incomplete full supervision")
    return torch.cat(values)[torch.as_tensor(np.argsort(ids), device=device)].float()


@torch.no_grad()
def prepare(data, model, device):
    smaller, _ = nested_view.half(data)
    target = smaller.pop("target")
    if (data["target"] < 0).any():
        raise ValueError("Complete teacher requires the original fit choice")
    full = {k: v for k, v in data.items() if k != "target"}
    coarse = _target(model, full, device)
    seen, rows = [], []
    for batch in train.prepare(smaller, device, training=False):
        ids = _indices(batch.slots, smaller["start"])
        rows.append(ids)
        x, g, w, valid = _double(batch)
        logits = model(x, g, w, valid)
        features = nested.evidence(x, g, w, valid, logits).float()
        cy = coarse[torch.as_tensor(ids, device=device)]
        y = torch.as_tensor(target[ids] < 0, device=device, dtype=torch.float32)
        seen.append(Batch(features, valid, y, cy))
    if not np.array_equal(np.sort(np.concatenate(rows)), np.arange(len(target))):
        raise ValueError("Incomplete visible grid")
    if not torch.stack(
        [torch.isfinite(b.features).all() & torch.isfinite(b.coarse).all() for b in seen]
    ).all():
        raise ValueError("Nonfinite physical features or supervision")
    return seen


def labels(batch, arm):
    if arm not in nested.ARMS:
        raise ValueError("Unknown objective")
    return 0.5 * (batch.absent + batch.coarse) if arm == "nested" else batch.absent


def fit(batches, arm, device, epochs=EPOCHS):
    torch.manual_seed(421)
    model = nested.Outside(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    rng = np.random.default_rng(191)
    supervision = [labels(b, arm) for b in batches]
    n = sum(len(b.absent) for b in batches)
    values = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for i in rng.permutation(len(batches)):
            b = batches[i]
            opt.zero_grad(set_to_none=True)
            logit = model(b.features, b.valid)
            loss = F.binary_cross_entropy_with_logits(logit, supervision[i], reduction="sum")
            (loss * (len(batches) / n)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            total.add_(loss.detach())
        sched.step()
        values.append(total / n)
    history = torch.stack(values).cpu().tolist()
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite loss")
    return model.eval().cpu(), history


def load(fit_sha, device="cuda"):
    meta = json.loads(authenticated(OUTPUT / "receipt.json", fit_sha))
    if (
        meta["sources"] != sources()
        or meta["schema"] != "casmi.v35.nested.fit.v1"
        or meta["allow_promotion"] is not False
        or meta["teacher"] != TEACHER
        or meta["scans"] != 27292
        or meta["grid"] != provenance.FIT
        or tuple(meta["arms"]) != nested.ARMS
        or meta["epochs"] != EPOCHS
    ):
        raise ValueError("Different nested training contract")
    state = weights(OUTPUT / "weights.pt", meta["weights"])
    if tuple(state) != nested.ARMS:
        raise ValueError("Changed score menu")
    heads = {}
    for arm in nested.ARMS:
        m = nested.Outside(arm)
        m.load_state_dict(state[arm])
        heads[arm] = m.to(device=device, dtype=torch.double).eval().requires_grad_(False)
    return teacher(device), heads


def run(tmp):
    tick = perf_counter()
    model = teacher("cuda")
    data = choices.fit(uniform=True, grid_sha=provenance.FIT)
    batches = prepare(data, model, "cuda")
    del data, model
    n = sum(len(b.valid) for b in batches)
    report = dict(
        schema="casmi.v35.nested.fit.v1",
        allow_promotion=False,
        teacher=TEACHER,
        sources=sources(),
        arms=nested.ARMS,
        epochs=EPOCHS,
        scans=n,
        grid=provenance.FIT,
        shape="first-half",
        batches=len(batches),
        stats={},
    )
    report["absent"] = int(torch.cat([b.absent for b in batches]).sum().item())
    report["teacher_outside"] = torch.cat([b.coarse for b in batches]).mean().item()
    report["load_s"] = perf_counter() - tick
    state = {}
    for arm in nested.ARMS:
        start = perf_counter()
        m, history = fit(batches, arm, "cuda")
        state[arm] = m.state_dict()
        report["stats"][arm] = dict(
            loss=history, parameters=sum(p.numel() for p in m.parameters()), elapsed_s=perf_counter() - start
        )
    torch.save(state, tmp / "weights.pt")
    return dict(
        report,
        weights=train.sha(tmp / "weights.pt"),
        elapsed_s=perf_counter() - tick,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with TemporaryDirectory(dir=OUTPUT.parent) as root:
        folder = Path(root)
        with Scope() as scope:
            report = run(folder)
        report.update(process=process(), usage=scope.report())
        (folder / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        folder.rename(OUTPUT)
    print("Sealed", train.sha(OUTPUT / "receipt.json"), report["elapsed_s"])
