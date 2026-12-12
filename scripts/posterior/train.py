"""Run the fixed factorial on the GPU, without access to validation labels."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from casmi.eval.transfer import checked
from casmi.rival import RivalPosterior, objective
from casmi.usage import process
from scripts.posterior.protocol import (
    BATCH,
    EPOCHS,
    GROUP_INPUTS,
    STUDIES,
    recipe,
    seal,
    verify_group_inputs,
    verify_inputs,
)


def load(path: Path, sha: str):
    with np.load(checked(path, sha), allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]).to("cuda") for k in data.files}


def features(data, flags):
    """Apply only the registered auxiliary-channel ablations to a private copy."""
    if len(flags) == 4 or not any(flags[5:]):
        return data
    x = data["x"].clone()
    if flags[5]:
        x[..., 3:5] = 0
    if flags[6]:
        x[..., 2] = 0
    return {**data, "x": x}


def fit(model, net, train, flags, batches, group_loss=None):
    attend, include, reference, separate, residual = flags
    lr = torch.tensor(0.003, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    idx = torch.empty(BATCH, dtype=torch.long, device="cuda")
    keep = torch.empty(BATCH, 1, 1, device="cuda", dtype=torch.bool)

    def step():
        opt.zero_grad(set_to_none=True)
        x = train["x"].index_select(0, idx)
        x[..., 8:] *= keep
        gen = train["gen"].index_select(0, idx)
        valid = train["valid"].index_select(0, idx)
        target = train["target"].index_select(0, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if group_loss is None:
                result = net(x, gen, valid, attend, reference, separate, residual)
                loss = objective(*result, target, include)
            else:
                group = train["group"].index_select(0, idx)
                extra = train["extra"].index_select(0, idx)
                weight = train["weight"].index_select(0, idx)
                result = net(x, gen, valid, group, extra, attend, reference)
                loss = group_loss(*result, target, include, gen, weight, keep, residual)
        loss.backward()
        opt.step()
        return loss.detach()

    # First three real updates warm compilation and allocator. Capturing records the
    # fourth step without executing it. Replay once for each remaining batch.
    graph = torch.cuda.CUDAGraph()
    times = [torch.cuda.Event(enable_timing=True) for _ in range(EPOCHS + 1)]
    steps = len(batches)
    losses = torch.empty(steps, device="cuda")
    start = time.monotonic()
    for t, (rows, mask) in enumerate(batches):
        idx.copy_(rows)
        keep.copy_(mask)
        lr.fill_(0.0015 * (1 + math.cos(math.pi * t / steps)))
        if t % (steps // EPOCHS) == 0:
            times[t // (steps // EPOCHS)].record()
        if t < 3:
            losses[t].copy_(step())
            continue
        if t == 3:
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = step()
        graph.replay()
        losses[t].copy_(captured)
    times[-1].record()
    curve = losses.reshape(EPOCHS, -1).mean(1).cpu().numpy()
    if not np.isfinite(curve).all():
        raise RuntimeError("nonfinite training")
    return {
        "loss": curve.tolist(),
        "wall_s": time.monotonic() - start,
        "warm_step_ms": times[1].elapsed_time(times[-1]) / (steps - steps // EPOCHS),
    }


def main(root: Path, out: Path, study: str):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    audit, receipt = verify_inputs(root)
    hashes = audit["outputs"]
    train = load(root / "train.npz", hashes["train.npz"])
    test = load(root / "test.npz", hashes["test.npz"])
    n = len(train["target"])
    group_loss = None
    if study == "groups":
        from casmi.rival_v3 import RivalPosteriorV3, grouped_objective, member_weights

        verify_group_inputs(root, receipt)
        for file, split in (("train.npz", train), ("test.npz", test)):
            details = load(root / "group_inputs" / file, GROUP_INPUTS[file])
            split["extra"] = details["extra"]
            split["group"] = details["group"].long()
        train["weight"] = member_weights(train["x"], train["gen"], train["target"])
        group_loss = torch.compile(grouped_objective, dynamic=False, fullgraph=True)
    torch.manual_seed(2026)
    # Last batch is padded with ignored rows. The fixed-size graph always sees BATCH rows.
    batches = []
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device="cuda")
        for ids in perm.split(BATCH):
            if len(ids) < BATCH:
                ids = torch.nn.functional.pad(ids, (0, BATCH - len(ids)), value=n)
            batches.append((ids, torch.rand((BATCH, 1, 1), device="cuda") > 0.5))
    train = {k: torch.cat((v, v[:1]), dim=0) for k, v in train.items()}
    train["target"][-1] = -100
    if study == "groups":
        model = RivalPosteriorV3().cuda()
    elif study == "signed":
        from casmi.rival_v2 import RivalPosteriorV2

        model = RivalPosteriorV2().cuda()
    else:
        model = RivalPosterior().cuda()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    net = torch.compile(model, dynamic=False, fullgraph=True)
    info = {
        "receipt": receipt,
        **recipe(study),
        "study": study,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "arms": {},
        "epochs": EPOCHS,
        "n_train": n,
        "steps": len(batches),
    }
    # Evaluate all frozen checkpoints after every arm has finished fitting.
    for name, flags in STUDIES[study].items():
        model.load_state_dict(initial)
        model.train()
        switches = torch.tensor((*flags[:4], len(flags) > 4 and flags[4]), device="cuda").unbind()
        report = fit(model, net, features(train, flags), switches, batches, group_loss)
        print(name, report, flush=True)
        info["arms"][name] = report
        torch.save(model.state_dict(), out / f"{name}.pt")
    model.eval()
    outputs = {
        "slots": test["slots"][test["valid"]].cpu().numpy(),
        "questions": test["questions"].cpu().numpy(),
    }
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for name, flags in STUDIES[study].items():
            model.load_state_dict(torch.load(out / f"{name}.pt", weights_only=True))
            attend, _, reference, separate, residual = torch.tensor(
                (*flags[:4], len(flags) > 4 and flags[4]), device="cuda"
            ).unbind()
            test_x = features(test, flags)["x"]
            for clear in (False, True):
                x = test_x.clone() if clear else test_x
                if clear:
                    x[..., 8:] = 0
                if study == "groups":
                    scores, spectral, outside = net(
                        x, test["gen"], test["valid"], test["group"], test["extra"], attend, reference
                    )
                else:
                    scores, spectral, outside = net(
                        x, test["gen"], test["valid"], attend, reference, separate, residual
                    )
                key = name + ("_clear" if clear else "")
                outputs[key] = scores[test["valid"]].cpu().numpy()
                if not clear:
                    outputs[name + "_evidence"] = spectral[test["valid"]].cpu().numpy()
                if flags[1]:
                    outputs[key + "_miss"] = (outside[:, 0] - scores.logsumexp(1)).sigmoid().cpu().numpy()
    np.savez(out / "scores.npz", **outputs)
    info["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    info["process"] = process()
    seal(out, info)
    print("done", info["peak_vram_gib"], info["process"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--study", choices=tuple(STUDIES), default="factorial")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.root, args.out, args.study)
