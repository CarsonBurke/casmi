"""Synthetic, single-thread CPU profiles for the V35 dense relation path."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi.usage import Scope, process
from casmi.v35 import relation_cpu
from casmi.v35.relational import ARMS, Relation
from scripts.v35 import relation_issue, train


def example(scans, width, peaks, *, repeated):
    """Generate a padded workload with tied rows and one global-only acquisition."""
    rng = np.random.default_rng(43)
    widths = np.full(scans, width, "i8")
    widths[1::11] -= 1
    start = np.r_[0, widths.cumsum()]
    length = np.full(scans, peaks, "i8")
    length[0] = 0
    length[1::7] -= 1
    off = np.r_[0, np.repeat(length, widths).cumsum()]
    g = rng.normal(size=(start[-1], 4)).astype("f")
    if repeated:
        g[:] = g[0]
    obs = rng.random((off[-1], 16), dtype=np.float32)
    for a in start[:-1]:
        g[a + 1] = g[a]
        obs[off[a + 1] : off[a + 2]] = obs[off[a] : off[a + 1]]
    return {"start": start, "ion_off": off, "global": g, "obs": obs}


def models():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(621)
        result = {arm: Relation(arm).double().eval() for arm in ARMS}
        result["recycled"].recycle.weight.normal_(std=0.1)
        return result


def _time(call, *args):
    start = perf_counter()
    value = call(*args)
    return value, round((perf_counter() - start) * 1000, 3)


def check(x, y, valid):
    if not torch.isfinite(y[valid]).all() or not torch.isneginf(y[~valid]).all():
        raise ValueError("lost real candidate or changed padding")
    diffs = int((x != y).sum())
    order = torch.argsort(x)
    same = torch.equal(
        x.gather(1, order).diff().nan_to_num().sign(),
        y.gather(1, order).diff().nan_to_num().sign(),
    )
    return dict(changed=diffs, max=float((x[valid] - y[valid]).abs().max()), same_order=same)


def _split(model, inputs, n):
    if n >= len(inputs[0]):
        return model(*inputs)
    return torch.cat([model(*batch) for batch in zip(*(x.split(n) for x in inputs), strict=True)])


def inputs(batch):
    return batch.x.double(), batch.g.double(), batch.w.double(), batch.valid


@torch.inference_mode()
def pilot():
    net = models()
    shape = (49, 41, 48)
    timing = {}
    for repeated in (False, True):
        data = example(*shape, repeated=repeated)
        (clean, _), timing[f"canonical_{repeated}"] = _time(relation_issue.canonical, data)
    (b,), timing["prepare"] = _time(lambda: train.prepare(clean, "cpu", training=False))
    tensors, timing["double"] = _time(inputs, b)
    for name, model in net.items():
        ref, timing[name] = _time(model, *tensors)
    print(dict(stages_ms=timing), flush=True)
    sizes = [49, 2, 4, 8]
    for n in sizes:
        _split(net["recycled"], tensors, n)
    for n in sizes + sizes[::-1]:
        scores, t = _time(_split, net["recycled"], tensors, n)
        print(dict(tile=n, ms=t, **check(ref, scores, tensors[-1])), flush=True)


def random_inputs(scans, width, peaks):
    generator = torch.Generator(device="cpu").manual_seed(301)
    x = torch.rand(scans, width, peaks, 16, dtype=torch.double, generator=generator)
    g = torch.randn(scans, width, 4, dtype=torch.double, generator=generator)
    w = torch.rand(scans, peaks, dtype=torch.double, generator=generator)
    valid = torch.ones(scans, width, dtype=torch.bool)
    if width > 1:
        x[:, 1] = x[:, 0]
        g[:, 1] = g[:, 0]
        valid[1::2, -1] = False
    w[::7] = 0
    return x, g, w, valid


def _capture(model, tensors, n):
    records = {"input": []}
    hooks = []
    for name, layer in model.read.named_children():

        def record(module, args, output, key=name):
            if key == "0":
                records["input"].append(args[0])
            records.setdefault(key, []).append(output)

        hooks.append(layer.register_forward_hook(record))
    try:
        _split(model, tensors, n)
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(parts) for k, parts in records.items()}


@torch.inference_mode()
def trace():
    model = models()["recycled"]
    (b,) = train.prepare(
        relation_issue.canonical(example(49, 41, 48, repeated=True))[0], "cpu", training=False
    )
    tensors = inputs(b)
    whole = _capture(model, tensors, 49)
    for n in (2, 4):
        got = _capture(model, tensors, n)
        for k in whole:
            diff = (whole[k] - got[k]).abs()
            print(dict(readout=k, tile=n, changed=int((diff != 0).sum()), maximum=float(diff.max())))
    for shape in [
        (49, 41, 39),
        (41, 41, 17),
        (127, 15, 39),
        (512, 4, 45),
        (333, 2, 23),
        (17, 3, 13),
        (25, 1, 48),
        (49, 41, 1),
    ]:
        t = random_inputs(*shape)
        ref = model(*t)
        n = max(4, 4096 // (shape[1] * shape[2]) // 4 * 4)
        print(dict(shape=shape, tile=n, **check(ref, _split(model, t, n), t[-1])), flush=True)


@torch.no_grad()
def _run(net, data, tiled):
    (clean, order), pre = _time(relation_issue.canonical, data)
    (batch,), prepare = _time(lambda: train.prepare(clean, "cpu", training=False))
    tensors, cast = _time(inputs, batch)
    timing = dict(sort=pre, prepare=prepare, double=cast)
    results = {}
    for name, model in net.items():
        if tiled:
            scores, timing[name] = _time(relation_cpu.score, model, *tensors)
        else:
            scores, timing[name] = _time(model, *tensors)
        flat, slots = scores.numpy(), batch.slots
        keep = slots >= 0
        if not np.isfinite(flat[keep]).all() or not np.isneginf(flat[~keep]).all():
            raise ValueError("invalid scores")
        restored = np.empty(len(order), dtype=np.float64)
        restored[order[slots[keep]]] = flat[keep]
        results[name] = restored
    return results, timing


def bench():
    net = models()
    for shape in [(49, 41, 39), (49, 41, 48), (512, 4, 45)]:
        data = example(*shape, repeated=True)
        times = {False: [], True: []}
        ref, _ = _run(net, data, False)
        for j, tiled in enumerate((True, False, True, True, False)):
            (out, stages), total = _time(_run, net, data, tiled)
            for name in ARMS:
                if not np.array_equal(out[name], ref[name]):
                    delta = np.abs(out[name] - ref[name])
                    raise ValueError((shape, name, int(np.count_nonzero(delta)), float(delta.max())))
            if j:
                times[tiled].append(total)
                print(json.dumps(dict(shape=shape, tiled=tiled, ms=total, **stages)), flush=True)
        print(json.dumps(dict(shape=shape, ratio=sum(times[False]) / sum(times[True]))), flush=True)


@torch.no_grad()
def sweep():
    net = models()
    counts = {"ions": 0, "scores": 0, "ties": 0}
    for width in range(1, 43):
        peaks = 7 + ((width + 7) * 23) % 42
        step = 4 * max(1, 4096 // (4 * width * peaks))
        scans = 2 * step + 1 + width % 5
        t = random_inputs(scans, width, peaks)
        counts["ions"] += scans * width * peaks
        for name, model in net.items():
            baseline = model(*t)
            got = relation_cpu.score(model, *t)
            if not torch.equal(baseline, got):
                raise ValueError(name, tuple(t[0].shape), check(baseline, got, t[-1]))
            counts["scores"] += int(t[-1].sum())
            counts["ties"] += int((baseline.sort(dim=1).values.diff(dim=1) == 0).sum())
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "trace", "bench", "sweep"])
    options = parser.parse_args()
    torch.set_num_threads(1)
    with Scope() as scope:
        {"pilot": pilot, "trace": trace, "bench": bench, "sweep": sweep}[options.mode]()
    print(json.dumps(dict(process=process(), scope=scope.report())))
