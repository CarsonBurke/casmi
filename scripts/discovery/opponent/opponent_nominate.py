"""Seal a FIT-only queue of close competitors before reading any answer fields."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import opponent_pairs as data
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = data.ROOT
PRIOR = "8f46d42a9a709a93c98982bb9fe973068f6e9e3299fca6ec9f380b1c573f735e"
PAD = 255
PENALTY = 0.04 * np.log1p(np.arange(128))


def choose(pair, accepted):
    """Return at most four same-composition positions. Never use the head as its own rival."""
    score = 0.5 * (pair[..., 0] + pair[..., 1]) - pair[..., 6] - PENALTY[: pair.shape[-2]]
    score = np.where(accepted, score, -np.inf)
    score[..., 0] = -np.inf
    first = np.argsort(-score, axis=-1, kind="stable")[..., :4]
    return np.where(np.take_along_axis(accepted, first, axis=-1) & (first > 0), first, PAD).astype(np.uint8)


def check(queue, same):
    active = queue < PAD
    safe = np.where(active, queue, 0)
    require(
        queue.dtype == np.uint8
        and queue.shape == (len(same), 4)
        and (queue > 0).all()
        and (safe < same.shape[1]).all()
        and (active[:, 1:] <= active[:, :-1]).all()
        and np.take_along_axis(same, safe, axis=1)[active].all()
        and np.array_equal(active.sum(1), np.minimum(4, same[:, 1:].sum(1))),
        "bad nomination",
    )
    ranks = np.sort(queue, axis=1)
    require(((ranks[:, 1:] == PAD) | (ranks[:, 1:] > ranks[:, :-1])).all(), "duplicate rival")


def binding():
    return dict(
        code=digest(__file__),
        pair=digest(data.__file__),
        reference=digest(data.one.__file__),
        sample=PRIOR,
        menu=data.menus.inputs.MENU,
        graph=data.one.graphs.PINS["fit"],
        bridge=data.one.bridges.PINS["fit"],
        scan=data.one.scans.PINS["fit"],
    )


def load(pin, identity):
    receipt = read_receipt(ROOT / "queue.json", pin)
    require(
        receipt["binding"] == binding()
        and receipt["axis"] == identity
        and identity["role"] == "fit"
        and not receipt["promotion"]
        and not receipt["allow_evaluation"],
        "unbound queue",
    )
    q = data.IO.load(ROOT / "queue.npz", receipt["payload"]).queue
    require(q.shape == (70902, 4) and q.dtype == np.uint8, "wrong queue extent")
    return q


def main(scope):
    contract = binding()
    prior = read_receipt(ROOT / "fit.json", PRIOR)
    m, ids, _ = data.source("fit")
    require(
        prior["menu"] == m.identity()
        and prior["program"] == contract["pair"]
        and prior["reference"] == contract["reference"]
        and prior["role"] == "fit"
        and all(prior[k] == contract[k] for k in ("graph", "bridge", "scan")),
        "mixed sample",
    )
    original = data.IO.load(ROOT / "fit.npz", prior["payload"])
    same = m.valid & (m.groups == m.groups[:, :1])
    require(
        np.array_equal(original.ids, ids)
        and np.array_equal(original.owner, m.owners[ids])
        and np.array_equal(original.same, same[ids])
        and (original.order == np.arange(128)).all(),
        "wrong prior FIT projection",
    )
    queue = np.full((len(m.owners), 4), PAD, np.uint8)
    queue[ids] = choose(original.pair, original.same)
    del original
    raw = data.one.scans.load("fit")
    require(np.array_equal(raw.owners, m.owners), "different acquisitions")
    draws, graph = data.geometry(m)
    todo = np.ones(len(m.owners), bool)
    todo[ids] = False
    for i in np.flatnonzero(todo):
        mz, weight, strong = data.one.spectrum(raw, i)
        idx = mz.argsort()
        pair = data.project(draws[i], mz[idx], weight[idx], strong[idx], *graph)
        queue[i] = choose(pair, same[i])
    check(queue, same)
    require(contract == binding(), "source drift")
    total = np.bincount((queue < PAD).sum(1), minlength=5).tolist()
    ranks = queue[queue < PAD].astype(int) + 1
    summary = dict(
        sizes=total, mean=float(ranks.mean()), beyond15=float((ranks > 15).mean()), reused=len(ids)
    )
    print(summary, flush=True)
    data.IO.publish(
        ROOT / "queue.json",
        scope,
        binding=contract,
        axis=m.identity(),
        allow_evaluation=False,
        order=sha(queue),
        payload=data.IO.save(ROOT / "queue.npz", queue=queue),
        summary=summary,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
