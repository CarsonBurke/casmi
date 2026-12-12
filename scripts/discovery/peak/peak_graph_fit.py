"""Fit the physical residual with a family-separated internal validation curve."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import peak_graph_competition as model
from scripts.discovery import peak_graph_inputs as inputs
from scripts.discovery import refit_model
from scripts.discovery.refit_model_data import digest, require, sha

BATCH = 128
EPOCHS = 40
RATE = 0.00025
ROOT = inputs.ROOT


def split(labels):
    retained = labels.target < 128
    family = labels.family.astype(np.uint64)
    held = ((family * np.uint64(0x9E3779B97F4A7C15)) >> 60) == 0
    fit, check = (np.flatnonzero(mask & retained) for mask in (~held, held))
    require(
        len(fit) + len(check) == 65960
        and 2500 <= len(check) <= 6500
        and not np.intersect1d(family[fit], family[check]).size,
        "family holdout drift",
    )
    return fit, check


def schedule(fit, profile):
    batches = (len(fit) + BATCH - 1) // BATCH
    rng = np.random.default_rng(37883)
    order = np.zeros((2 if profile else EPOCHS, batches * BATCH), np.int32)
    for row in order:
        row[: len(fit)] = rng.permutation(fit)
        row[len(fit) :] = row[0]
    active = np.arange(order.shape[1]).reshape(batches, BATCH) < len(fit)
    steps = np.arange(1, EPOCHS * batches + 1)
    warm = batches // 2
    factor = np.where(
        steps <= warm, steps / warm, 0.55 + 0.45 * np.cos(np.pi * (steps - warm) / (len(steps) - warm))
    )
    lr = (RATE * factor).astype(np.float32).reshape(EPOCHS, batches)
    k = 32 if profile else batches
    return tuple(
        inputs.upload(np.ascontiguousarray(x))
        for x in (order.reshape(len(order), batches, BATCH)[:, :k], active[:k], lr[: len(order), :k])
    )


def metrics(net, table, ids, targets):
    batch = table.batch(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*batch)
    price, valid = batch[-2:]
    scores = (price + delta).masked_fill(~valid, -torch.inf)
    y = targets[ids]
    loss = F.cross_entropy(scores, y, reduction="none")
    correct = scores.gather(1, y[:, None])
    rank = (scores > correct).sum(-1) + 1
    rr = (rank <= 25) / rank.float()
    return torch.stack((loss, (rank == 1).float(), rr, delta.square().mean(-1)))


def train(profile):
    start = perf_counter()
    refit_model.configure()
    policy = dict(
        trainer=digest(__file__),
        model=digest(model.__file__),
        inputs=digest(inputs.__file__),
        marks=inputs.PINS["fit"],
        width=384,
        depth=8,
        batch=BATCH,
        epochs=EPOCHS,
        rate=RATE,
    )
    table, labels = inputs.fit_table()
    fit, check = split(labels)
    order, live, rates = schedule(fit, profile)
    check_dev = inputs.upload(check.astype(np.int32))
    targets = inputs.upload(labels.target.astype(np.int64))
    torch.manual_seed(37883)
    net = model.Reader().cuda()
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.05, fused=True, capturable=True, betas=(0.9, 0.95)
    )
    idx = torch.empty_like(order[0, 0])
    active = torch.empty_like(live[0])
    totals = torch.zeros(4, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        result = (metrics(net, table, idx, targets) * active).sum(1)
        (result[0] / BATCH).backward()
        opt.step()
        totals.add_(result.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    history = []
    best, best_epoch, state = float("inf"), 0, None
    print(
        "Prepared",
        len(fit),
        len(check),
        sum(p.numel() for p in net.parameters()),
        perf_counter() - start,
        flush=True,
    )
    with torch.cuda.stream(stream):
        for ep in range(len(order)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            totals.zero_()
            a.record()
            for j in range(order.shape[1]):
                idx.copy_(order[ep, j])
                active.copy_(live[j])
                rate.copy_(rates[ep, j])
                if ep == 0 and j < 4:
                    step()
                    continue
                if ep == 0 and j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        step()
                graph.replay()
            b.record()
            with torch.no_grad():
                val = torch.cat([metrics(net, table, x, targets) for x in check_dev.split(BATCH)], 1)
                row = torch.stack((totals / live.sum(), val.mean(1))).cpu().numpy()
            require(np.isfinite(row).all(), "nonfinite update")
            report = dict(
                epoch=ep + 1,
                fit=row[0].tolist(),
                validation=row[1].tolist(),
                seconds=a.elapsed_time(b) * 0.001,
            )
            print(report, flush=True)
            history.append(report)
            if not profile and row[1, 0] < best:
                best, best_epoch = float(row[1, 0]), ep + 1
                state = {k: v.cpu() for k, v in net.state_dict().items()}
            if not profile and ep + 1 >= best_epoch + 5 and row[1, 0] > best + 0.01:
                break
    torch.cuda.current_stream().wait_stream(stream)
    require(
        len(opt.state) == len(tuple(net.parameters()))
        and {int(s["step"]) for s in opt.state.values()} == {len(history) * order.size(1)},
        "skipped updates",
    )
    record = dict(
        policy=policy,
        fit=sha(fit),
        check=sha(check),
        nfit=len(fit),
        ncheck=len(check),
        history=history,
        selected=best_epoch,
        elapsed_s=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(
        policy["trainer"] == digest(__file__) and policy["model"] == digest(model.__file__),
        "changed reader during fit",
    )
    if not profile:
        weights = ROOT / "reader.pt"
        with weights.open("xb") as f:
            torch.save(state, f)
        record["weights"] = digest(weights)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope:
        record = train(mode == "profile")
    record.update(scope=scope.report(), process=usage.process())
    path = ROOT / (mode + ".json")
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(digest(path), record["process"], record["reserved"], record["allocated"], record["elapsed_s"])
