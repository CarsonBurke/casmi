"""Select the issued parent-local blind nominees, retaining original H path references."""

import argparse
import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import rival_mask_price as producer
from scripts.discovery.refit_model_data import digest, require

p = producer.p
ROOT = p.ROOT
KEEP = 15


@njit(cache=True)
def ranked(parent, off, ptr, scores, keep):
    """Ties break by deterministic physical move order, independently per parent."""
    idx = np.full((len(parent), keep), -1, np.int32)
    for i, u in enumerate(parent):
        if off[u + 1] - off[u] != ptr[i + 1] - ptr[i]:
            raise ValueError("lost context")
        q = -scores[ptr[i] : ptr[i + 1]]
        order = np.argsort(q, kind="mergesort")
        n = min(keep, len(order))
        idx[i, :n] = off[u] + order[:n]
    return idx


def load(pin):
    d = json.loads(checked(ROOT / "ranks.json", pin).read_bytes())
    require(d["program"] == digest(__file__) and d["keep"] == KEEP and not d["promotion"], "changed rank")
    return p.blind.io.load(ROOT / "ranks.npz", d["payload"]), producer.load(d["prices"])


def issue(scope, pin):
    z = producer.load(pin)
    x = p.load(producer.bits.PRODUCTS)
    parent = x.index.ravel()
    idx = ranked(parent, x.ptr, z.ptr, z.scores, KEEP)
    address = np.where(idx >= 0, idx + (z.ptr[:-1] - x.ptr[parent])[:, None], 0)
    scores = np.where(idx >= 0, z.scores[address], -np.inf)
    require((scores[:, :-1] >= scores[:, 1:]).all(), "inverted rank")
    stats = {}
    for n in (1, 2, 4, 8, 15):
        ids = idx[:, :n]
        chosen = ids[ids >= 0]
        unique = len(np.unique(x.keys[chosen]))
        stats[n] = dict(offers=len(chosen), distinct=unique)
    print(stats, flush=True)
    shape = (*x.index.shape, KEEP)
    payload = p.blind.io.save(ROOT / "ranks.npz", index=idx.reshape(shape), scores=scores.reshape(shape))
    p.blind.io.publish(
        ROOT / "ranks.json",
        scope,
        program=digest(__file__),
        prices=pin,
        keep=KEEP,
        payload=payload,
        stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
