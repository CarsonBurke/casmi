"""Synthetic, single-thread CPU profiles for the V35 dense relation path."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi.usage import Scope, process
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
    for i, a in enumerate(start[:-1]):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot"])
    options = parser.parse_args()
    torch.set_num_threads(1)
    with Scope() as scope:
        pilot()
    print(json.dumps(dict(process=process(), scope=scope.report())))
