"""Fit local, relational and recycled scorers on the same signed V35 training cells."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from casmi.usage import Scope, process
from casmi.v34.receipt import authenticated
from casmi.v35 import relational
from scripts.v35 import choices, provenance, train

OUTPUT = Path("data/tmp/v35_relation_20261211/fit")
SCHEMA = "casmi.v35.relation.fit.v1"
GRID_SHA = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
EPOCHS = 10
SIZE = dict(scans=27292, slots=139808, ions=6403104)


def sources():
    modules = (relational, train, choices, provenance, choices.nomination, choices.grid, provenance.tape)
    paths = (Path(__file__), *(Path(m.__file__) for m in modules))
    return {**train.sources(), **{p.name: train.sha(p) for p in paths}}


def contract():
    if (
        provenance.FIT != GRID_SHA
        or relational.ARMS != ("local", "paired", "recycled")
        or train.EPOCHS != EPOCHS
        or train.BUDGET != 2048
    ):
        raise ValueError("Changed relation comparison")
    code = sources()
    return dict(
        schema=SCHEMA,
        role="fit",
        allow_promotion=False,
        uniform=True,
        grid_sha=GRID_SHA,
        arms=list(relational.ARMS),
        sources=code,
        trainer=code[Path(__file__).name],
        inputs=code["choices.py"],
        epochs=EPOCHS,
        budget=train.BUDGET,
        **SIZE,
    )


def _initial_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(repr((name, value.dtype, value.shape)).encode())
        h.update(value.contiguous().numpy())
    return h.hexdigest()


def initialize():
    """Check the entire CPU state before any treatment updates its parameters."""
    models = {}
    with torch.random.fork_rng(devices=[]):
        for arm in relational.ARMS:
            torch.random.default_generator.manual_seed(421)
            models[arm] = relational.Relation(arm)
    digests = {_initial_digest(model) for model in models.values()}
    if len(digests) != 1:
        raise ValueError("Different initial relation weights")
    return models, digests.pop()


def fit_arm(batches, model, device, *, epochs=EPOCHS):
    """Match the original choices optimizer, scan weighting and batch order."""
    model = model.train().to(device)
    backend = torch.device(device).type
    cuda = backend == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.025, fused=cuda)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    rng = np.random.default_rng(191)
    n = sum(len(b.slots) for b in batches)
    scale = len(batches) / n
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for i in rng.permutation(len(batches)):
            b = batches[i]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(backend, dtype=torch.bfloat16, enabled=cuda):
                logits = model(*b.inputs())
                loss = cross_entropy(logits, b.target, reduction="sum")
            # Scan count varies across buckets. Each scan has the same coefficient before clipping.
            (loss * scale).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            total.add_(loss.detach())
        history.append(total / n)
        scheduler.step()
    losses = torch.stack(history).cpu().tolist()
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite relation loss")
    return model.eval().cpu(), losses


def _state(model, state):
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Wrong relation state fields")
    for name, value in state.items():
        if (
            type(value) is not torch.Tensor
            or value.shape != expected[name].shape
            or value.dtype != expected[name].dtype
            or value.layout != torch.strided
            or value.device.type != "cpu"
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid fitted parameter {name}")


def load(fit_sha, device):
    """Authenticate the fit independently of the inference data and return all frozen arms."""
    meta = json.loads(authenticated(OUTPUT / "receipt.json", fit_sha))
    if any(meta.get(k) != v for k, v in contract().items()) or meta["allow_promotion"] is not False:
        raise ValueError("Changed relation fit contract")
    models, initial = initialize()
    if meta["initial"] != initial or tuple(meta["stats"]) != relational.ARMS:
        raise ValueError("Changed relation initialization or menu")
    raw = authenticated(OUTPUT / "weights.pt", meta["weights"])
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or tuple(state) != relational.ARMS:
        raise ValueError("Changed relation weight roster")
    for arm, model in models.items():
        _state(model, state[arm])
        model.load_state_dict(state[arm], strict=True)
        model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    return models


def run(stage, grid_sha, device):
    tick = perf_counter()
    if grid_sha != GRID_SHA:
        raise ValueError("Expected the uniform relation fit grid")
    report = contract()
    models, report["initial"] = initialize()
    data = choices.fit(uniform=True, grid_sha=grid_sha)
    actual = dict(scans=len(data["start"]) - 1, slots=len(data["global"]), ions=len(data["obs"]))
    if actual != SIZE:
        raise ValueError("Changed training population")
    batches = train.prepare(data, device, training=True)
    del data
    if sum(len(b.slots) for b in batches) != actual["scans"]:
        raise ValueError("Incomplete relation batches")
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
    report.update(
        batches=len(batches),
        padded_slots=sum(b.slots.size for b in batches),
        padded_ions=sum(b.x.numel() // 16 for b in batches),
        load_s=perf_counter() - tick,
        stats={},
    )
    print("Prepared", report, flush=True)
    weights = {}
    for arm, model in models.items():
        start = perf_counter()
        model, losses = fit_arm(batches, model, device)
        stats = dict(
            train_s=perf_counter() - start,
            loss=losses,
            parameters=sum(p.numel() for p in model.parameters()),
        )
        report["stats"][arm] = stats
        weights[arm] = model.state_dict()
        _state(model, weights[arm])
        print(arm, stats, flush=True)
    if sources() != report["sources"]:
        raise ValueError("Fit dependencies changed during training")
    torch.save(weights, stage / "weights.pt")
    report.update(
        weights=train.sha(stage / "weights.pt"),
        allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0,
        reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if cuda else 0,
        elapsed_s=perf_counter() - tick,
    )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grid-sha", required=True)
    args = cli.parse_args()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        with Scope() as scope:
            report = run(stage, args.grid_sha, "cuda")
        report.update(usage=process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(OUTPUT)
    print("Frozen", train.sha(OUTPUT / "receipt.json"), report["weights"], report["elapsed_s"])


if __name__ == "__main__":
    main()
