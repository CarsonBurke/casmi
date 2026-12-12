"""Encode only within-owner equality, preferring public rows over generated proposals."""

import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_joint_keys as key
from scripts.discovery.refit_model_data import digest, require

ROOT = key.ROOT
io = key.io
PLAN = "6ed4ba8f8ebe168f5c4b419116dd0bfb002b58578a7876e8790af8b4bb84e697"
SOURCES = dict(
    H="4938169ff1d12eb5b55bc106a73025ebdabc8c801f9be3c88d32778544c57740",
    G="3bfd97bbab8d0ad7e7d003bb68fd2d66493bd063fe64745515cd07c719364e6b",
    db="4639ee8476972d5cf1b393ba4a9ca17f99f2788cdc4ba9921eaada177020a03f",
)


@njit(cache=True)
def classes(db, gen, exact):
    out = np.zeros(gen.shape, np.uint8)
    for i in range(len(out)):
        for j in range(gen.shape[1]):
            if exact[i, j] == 0:
                continue
            label = 129 + j
            word = gen[i, j]
            if word:
                for k in range(128):
                    if db[i, k] == word:
                        if label <= 128:
                            raise ValueError("multiple public aliases")
                        label = k + 1
            for k in range(j):
                same = exact[i, k] == exact[i, j]
                equal = word != 0 and word == gen[i, k]
                if same and word and gen[i, k] and not equal:
                    raise ValueError("inconsistent rendering")
                if same or equal:
                    if min(label, out[i, k]) <= 128 and label != out[i, k]:
                        raise ValueError("mismatched public key")
                    label = out[i, k]
                    break
            out[i, j] = label
    return out


def assign(ids, indices, values):
    a = np.minimum(np.searchsorted(ids, indices), len(ids) - 1)
    return np.where(ids[a] == indices, values[a], 0).astype(np.int32)


def load(pin):
    d = json.loads(checked(ROOT / "alias.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["sources"] == SOURCES
        and d["plan"] == PLAN
        and not d["promotion"],
        "different classes",
    )
    return io.load(ROOT / "alias.npz", d["payload"])


def issue(scope):
    ids = key.narrow.load(PLAN)
    old = key.plan.load(key.narrow.PIN)
    sid = key.plan.public()
    parts = [key.load(tag, pin, PLAN) for tag, pin in SOURCES.items()]
    _, inv = np.unique(np.concatenate(parts), return_inverse=True)
    h, g, db = np.split(inv.astype(np.int32) + 1, np.cumsum(list(map(len, parts)))[:2])
    generated = np.column_stack((assign(ids.H, old.hi, h), assign(ids.G, old.gi, g)))
    public = assign(ids.db, sid, db)
    token = classes(public, generated, ids.key)
    require(np.array_equal(token > 0, ids.key > 0), "changed slots")
    stats = dict(
        public=int(((token > 0) & (token <= 128)).sum()),
        late=int(((token > 16) & (token <= 128)).sum()),
        cross=int(((token[:, 12:, None] == token[:, None, :12]) & (token[:, 12:, None] != 0)).any(2).sum()),
    )
    print(stats, flush=True)
    payload = io.save(ROOT / "alias.npz", token=token, count=(sid >= 0).sum(1).astype(np.uint8))
    io.publish(
        ROOT / "alias.json",
        scope,
        program=digest(__file__),
        plan=PLAN,
        sources=SOURCES,
        payload=payload,
        stats=stats,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
