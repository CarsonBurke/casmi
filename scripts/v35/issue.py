"""Issue precommitted neural comparisons on anonymous measured and Direct slates."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.usage import process
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import choices, hold, provenance, slates, train

FIT = "a30278f8992c03fef54916429c0b1e9ef65429a1f2a12831f57ef0829bda6631"


def load(device):
    meta = slates.fit_receipt(FIT)
    require(
        meta["trainer"] == train.sha(train.__file__)
        and meta["inputs"] == train.sha(choices.__file__)
        and meta["sources"] == train.sources()
        and meta["uniform"] is True
        and meta["grid_sha"] == provenance.FIT
        and meta["epochs"] == train.EPOCHS,
        "wrong fit source",
    )
    weights = torch.load(train.OUTPUT / "weights.pt", map_location="cpu", weights_only=True)
    require(tuple(weights) == ARMS, "incomplete model roster")
    models = {}
    for arm, state in weights.items():
        m = PeakCompetition(arm)
        m.load_state_dict(state, strict=True)
        models[arm] = m.to(device=device, dtype=torch.double).eval()
    return models


@torch.no_grad()
def score(models, data, device):
    batches = train.prepare(data, device, training=False)
    ids = np.concatenate([b.slots.ravel() for b in batches])
    live = ids >= 0
    require(np.array_equal(np.sort(ids[live]), np.arange(len(data["global"]))), "incomplete issuance")
    scores = {k: [] for k in models}
    for b in batches:
        inputs = (b.x.double(), b.g.double(), b.w.double(), b.valid)
        for k, model in models.items():
            scores[k].append(model(*inputs).reshape(-1))
    result = {}
    for arm, chunks in scores.items():
        values = torch.cat(chunks).cpu().numpy()
        require(np.isfinite(values[live]).all() and np.isneginf(values[~live]).all(), "wrong padding")
        arr = np.empty(len(data["global"]), dtype=np.float64)
        arr[ids[live]] = values[live]
        result[arm] = arr
    return result


def verify(a, b, start):
    """No rank reversals or creation or destruction of ties under rival permutation."""
    require(a.keys() == b.keys() and len(a) > 0, "changed arms")
    errors = {}
    for name, x in a.items():
        y = b[name]
        np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)
        for i, j in zip(start[:-1], start[1:], strict=True):
            order = np.argsort(x[i:j])
            if not np.array_equal(np.sign(np.diff(x[i:j][order])), np.sign(np.diff(y[i:j][order]))):
                raise ValueError(f"changed weak order in {name} at {i}")
        errors[name] = float(np.max(np.abs(x - y)))
    return errors


def held_scores(models):
    def run(second):
        data = hold.held(second, uniform=True, grid_sha=provenance.HELD)
        return {k: hold.restore(v, second) for k, v in score(models, data, "cuda").items()}

    a, b = run(False), run(True)
    errors = verify(a, b, hold._start())
    print("maximum permutation errors", errors, flush=True)
    return a


def main():
    start = perf_counter()
    models = load("cuda")
    held = held_scores(models)
    direct = score(models, slates.transfer(), "cuda")
    print("held", hold.issue(held, FIT, uniform=True, grid_sha=provenance.HELD), flush=True)
    print("transfer", slates.issue(direct, FIT), flush=True)
    print(
        json.dumps(
            dict(
                seconds=perf_counter() - start,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
                usage=process(),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
