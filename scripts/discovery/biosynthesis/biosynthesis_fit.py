"""Optimize graph compatibility on two FIT challenges, with checkpoint choice inside FIT."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import biosynthesis_energy as model
from scripts.discovery import biosynthesis_inputs as source
from scripts.discovery import refit_model
from scripts.discovery.refit_model_data import digest, require, sha

BATCH = 256
EPOCHS = 16
ROOT = source.ROOT
PINS = dict(
    fit="6c55c2296d2c07697bfa2c78d77d7db4b571ed4bc0561d1e6fce65d83d2efda9",
    held="d412240eebb465f35520d25a3b98d0ac8e18d2b13c9b724203814967d58a839c",
)
ARMS = ("position", "retrieved")


def read(name):
    doc = json.loads(source.checked(ROOT / f"{name}.json", PINS[name]).read_bytes())
    with np.load(source.checked(ROOT / f"{name}.npz", doc["payload"]), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}, doc


def upload(a):
    return torch.as_tensor(np.ascontiguousarray(a), device="cuda")


class Store:
    def __init__(self, sites):
        self.nodes = torch.empty((len(sites), 48, 64), device="cuda", dtype=torch.uint8)
        self.edges = torch.empty((len(sites), 48, 48), device="cuda", dtype=torch.uint8)
        for i in range(0, len(sites), 8192):
            sl = slice(i, i + 8192)
            x, a = model.drawing(upload(sites[sl]))
            self.nodes[sl].copy_(x)
            self.edges[sl].copy_(a)

    def score(self, net, ids):
        seq = ids.flatten()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(self.nodes.index_select(0, seq), self.edges.index_select(0, seq))
        return logits.reshape(ids.shape)


def prepare():
    cols, doc = read("fit")
    measured = cols["index"]
    mask = cols["valid"]
    ids = np.zeros(mask.shape, np.int32)
    ids[mask] = np.arange(mask.sum(), dtype=np.int32) + len(cols["sites"])
    synthetic = np.c_[measured[:, 0], ids]
    sites = np.concatenate((cols["sites"], cols["moved"][mask]))
    require(len(sites) == 435085 and (measured[:, 0] > 0).all() and doc["held"] == 4008, "invalid challenge")
    return Store(sites), dict(position=synthetic, retrieved=measured), cols["held"]


def schedule(index, held, profile):
    rng = np.random.default_rng(37883)
    fit = np.flatnonzero(~held & (index[:, 1] > 0))
    check = np.flatnonzero(held & (index[:, 1] > 0))
    nb = (len(fit) + BATCH - 1) // BATCH
    epochs = 2 if profile else EPOCHS
    order = np.zeros((epochs, nb * BATCH), np.int32)
    for row in order:
        row[: len(fit)] = rng.permutation(fit)
        row[len(fit) :] = fit[0]
    valid = np.arange(nb * BATCH).reshape(nb, BATCH) < len(fit)
    steps = np.arange(1, EPOCHS * nb + 1)
    rate = 0.0012 * np.minimum(steps / (nb * 0.5), 1) * (0.55 + 0.45 * np.cos(np.pi * steps / (nb * EPOCHS)))
    n = 48 if profile else nb
    arrays = (
        order.reshape(epochs, nb, BATCH)[:, :n],
        valid[:n],
        rate.astype(np.float32).reshape(EPOCHS, nb)[:epochs, :n],
    )
    return (
        tuple(map(upload, arrays)),
        upload(check.astype(np.int32)),
        dict(nfit=len(fit), check=len(check), training=sha(fit), validation=sha(check)),
    )


def metrics(net, store, indices):
    logit = store.score(net, indices).masked_fill(indices == 0, -torch.inf)
    loss = -F.log_softmax(logit, dim=-1)[:, 0]
    equal = logit == logit[:, :1]
    better = logit > logit[:, :1]
    first = (~better.any(1)).float() / equal.sum(1)
    pair = 1 - (better.sum(1) + 0.5 * (equal.sum(1) - 1)) / ((indices != 0).sum(1) - 1)
    return torch.stack((loss, first, pair))


def run(store, idx, held, arm, profile):
    (steps, mask, rates), check, record = schedule(idx, held, profile)
    index = upload(idx)
    torch.manual_seed(37883)
    net = model.Energy().cuda()
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, betas=(0.9, 0.95), weight_decay=0.05, fused=True, capturable=True
    )
    ids = torch.empty_like(steps[0, 0])
    live = torch.empty_like(mask[0])
    totals = torch.zeros(3, device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        values = (metrics(net, store, index[ids]) * live).sum(1)
        (values[0] / BATCH).backward()
        opt.step()
        totals.add_(values.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    history = []
    best, choice, state = float("inf"), 0, None
    with torch.cuda.stream(stream):
        for epoch in range(len(steps)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            totals.zero_()
            a.record()
            for j in range(steps.shape[1]):
                ids.copy_(steps[epoch, j])
                live.copy_(mask[j])
                rate.copy_(rates[epoch, j])
                if epoch == 0 and j < 4:
                    update()
                    continue
                if epoch == 0 and j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        update()
                graph.replay()
            b.record()
            b.synchronize()
            seconds = a.elapsed_time(b) / 1000
            if profile:
                history.append(dict(seconds=seconds, ms=seconds * 1000 / steps.shape[1]))
                continue
            with torch.no_grad():
                scores = torch.cat([metrics(net, store, index[x]) for x in check.split(BATCH)], dim=1)
                row = torch.stack((totals / mask.sum(), scores.mean(1))).cpu().numpy()
            require(np.isfinite(row).all(), "nonfinite score")
            history.append(dict(seconds=seconds, training=row[0].tolist(), held=row[1].tolist()))
            print(arm, epoch + 1, history[-1], flush=True)
            if row[1, 0] < best:
                best, choice = float(row[1, 0]), epoch + 1
                state = {k: v.cpu() for k, v in net.state_dict().items()}
            elif epoch + 1 >= choice + 3 and row[1, 0] > best + 0.005:
                break
    torch.cuda.current_stream().wait_stream(stream)
    require(
        {int(s["step"]) for s in opt.state.values()} == {len(history) * steps.shape[1]}, "wrong update count"
    )
    record.update(
        choice=choice,
        history=history,
        steps=int(steps.shape[1]),
        params=sum(p.numel() for p in net.parameters()),
    )
    if not profile:
        path = ROOT / f"{arm}.pt"
        with path.open("xb") as f:
            torch.save(state, f)
        record["weights"] = digest(path)
    return record


def main(profile):
    refit_model.configure()
    start = perf_counter()
    record = dict(program=digest(__file__), model=digest(model.__file__), source=PINS["fit"])
    with usage.Scope() as scope:
        store, axes, held = prepare()
        torch.cuda.synchronize()
        record["staging"] = perf_counter() - start
        for arm in ARMS[:1] if profile else ARMS:
            record[arm] = run(store, axes[arm], held, arm, profile)
        require(
            record["program"] == digest(__file__) and record["model"] == digest(model.__file__),
            "program changed",
        )
        record.update(
            seconds=perf_counter() - start,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            scope=scope.report(),
            process=usage.process(),
        )
        path = ROOT / ("profile.json" if profile else "training.json")
        with path.open("x") as f:
            json.dump(record, f, allow_nan=False, indent=2)
        print(digest(path), record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["profile", "train"])
    main(parser.parse_args().mode == "profile")
