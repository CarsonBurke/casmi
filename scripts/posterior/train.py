"""Run the fixed 3-arm factorial on the GPU, without access to validation labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from casmi.eval.transfer import checked
from casmi.rival import RivalPosterior, objective
from casmi.usage import process

BATCH = 64
EPOCHS = 32
ARMS = {"local": (False, False), "rivals": (True, False), "open": (True, True)}


def load(path: Path, sha: str):
    with np.load(checked(path, sha), allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]).to("cuda") for k in data.files}


def fit(model, net, train, attend, include, batches):
    lr = torch.tensor(0.003, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    idx = torch.empty(BATCH, dtype=torch.long, device="cuda")
    keep = torch.empty(BATCH, 1, 1, device="cuda", dtype=torch.bool)

    def step():
        opt.zero_grad(set_to_none=True)
        x = train["x"].index_select(0, idx)
        x[..., 8:] *= keep
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = net(x, train["gen"].index_select(0, idx), train["valid"].index_select(0, idx), attend)
            loss = objective(*result, train["target"].index_select(0, idx), include)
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


def main(root: Path, out: Path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    raw = (root / "prepare.json").read_bytes()
    hashes = json.loads(raw)["outputs"]
    train = load(root / "train.npz", hashes["train.npz"])
    test = load(root / "test.npz", hashes["test.npz"])
    n = len(train["target"])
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
    model = RivalPosterior().cuda()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    net = torch.compile(model, dynamic=False, fullgraph=True)
    info = {
        "receipt": hashlib.sha256(raw).hexdigest(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "arms": {},
        "epochs": EPOCHS,
        "n_train": n,
        "steps": len(batches),
    }
    # Evaluate all frozen checkpoints after every arm has finished fitting.
    for name, (attention, open_set) in ARMS.items():
        model.load_state_dict(initial)
        model.train()
        attend = torch.tensor(attention, device="cuda")
        include = torch.tensor(open_set, device="cuda")
        report = fit(model, net, train, attend, include, batches)
        print(name, report, flush=True)
        info["arms"][name] = report
        torch.save(model.state_dict(), out / f"{name}.pt")
    model.eval()
    outputs = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for name, (attention, open_set) in ARMS.items():
            model.load_state_dict(torch.load(out / f"{name}.pt", weights_only=True))
            attend = torch.tensor(attention, device="cuda")
            for clear in (False, True):
                x = test["x"].clone()
                if clear:
                    x[..., 8:] = 0
                scores, spectral, outside = net(x, test["gen"], test["valid"], attend)
                key = name + ("_clear" if clear else "")
                outputs[key] = scores[test["valid"]].cpu().numpy()
                if not clear:
                    outputs[name + "_evidence"] = spectral[test["valid"]].cpu().numpy()
                if open_set:
                    outputs[key + "_miss"] = (outside[:, 0] - scores.logsumexp(1)).sigmoid().cpu().numpy()
    np.savez(out / "scores.npz", **outputs)
    info["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    info["process"] = process()
    (out / "train.json").write_text(json.dumps(info, indent=2))
    print("done", info["peak_vram_gib"], info["process"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.root, args.out)
