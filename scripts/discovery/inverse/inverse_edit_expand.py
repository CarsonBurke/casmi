"""Stage only new route measurements and new drawings for the broader parent search."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import inverse_edit_wide as wide
from scripts.discovery.refit_model_data import digest, require

s = wide.s
source = wide.issue.source
ROOT = wide.ROOT
PIN = "447ed613f21a1b8b7effae3ba1de95ecf81dc3ab0502b8d81d21f8203df6edb6"


def recipe():
    return dict(prefix=PIN, issuer=digest(__file__), source=wide.recipe(), features=source.binding())


def read():
    report = wide.issue.read(ROOT / "wide.json", PIN)
    require(
        report["binding"] == wide.recipe() and digest(ROOT / "wide.npz") == report["file"],
        "changed wide prefix",
    )
    with np.load(ROOT / "wide.npz") as z:
        return dict(z)


def stimulus(a, b, keys, old):
    """Offsets into a compact sequence of identity once and transport for every requested key."""
    ptr = np.searchsorted(keys, np.arange(a, b + 1) * s.D)
    oldptr = np.searchsorted(old, np.arange(a, b + 1) * s.D)
    n = b - a
    rows = np.arange(n + 1) + ptr - ptr[0]
    select = np.empty(rows[-1], np.int64)
    select[rows[:-1]] = np.arange(n) + (oldptr[:-1] - oldptr[0]) * 5
    live = keys[ptr[0] : ptr[-1]]
    within = np.searchsorted(old, live)
    valid = within < len(old)
    valid[valid] = old[within[valid]] == live[valid]
    group = live // s.D - a
    select[group + 1 + np.arange(len(group))] = np.where(valid, group + 4 + (within - oldptr[0]) * 5, -1)
    return select


def compact(oldptr, original, newptr, extra, select, fallback):
    """Gather packed rows without duplicating the original five feature planes."""
    buf = np.concatenate((original, extra))
    ptr = np.r_[oldptr, newptr[1:] + len(original)]
    ix = np.where(select >= 0, select, fallback + len(oldptr) - 1)
    count = np.diff(ptr)[ix]
    target = np.r_[0, count.cumsum()]
    take = np.arange(target[-1]) + np.repeat(ptr[ix] - target[:-1], count)
    return target, buf[take]


def run(folder):
    h = read()
    old, _ = source.axis()
    ids = h["link"] < 0
    look = np.empty(len(h["who"]), np.int32)
    look[np.argsort(h["who"])] = np.arange(len(look))
    owner = look[h["ordinal"][ids]]
    keys = h["keys"]
    query = np.searchsorted(keys, owner * s.D + h["shift"][ids]).astype(np.int32)
    require(np.array_equal(keys[query], owner * s.D + h["shift"][ids]), "changed query order")
    logical = h["logical"][ids]
    loc = np.searchsorted(h["missing"], logical)
    new = loc < len(h["missing"])
    new[new] = h["missing"][loc[new]] == logical[new]
    loc[~new] = len(h["missing"]) + np.searchsorted(old["logical"], logical[~new])
    require(np.array_equal(np.r_[h["missing"], old["logical"]][loc], logical), "changed drawing order")
    np.savez(
        folder / "plan.npz",
        owner=owner,
        query=query,
        draw=loc.astype(np.int32),
        native=h["native"][ids],
        keys=keys,
    )
    missing = h["missing"]
    del h, owner, query, loc, logical
    readout = s.shared.gather(missing, folder / "new.npy")
    print("drawings", readout, flush=True)
    files = wide.issue.read(s.ROOT / "inputs.json", wide.issue.INPUTS)
    require(files["binding"] == source.binding(), "foreign observations")
    obs, info = source.observations(old["first"])
    require(info == files["observation"], "different attribution")
    need = np.setdiff1d(keys, old["keys"], assume_unique=True)
    ptr = np.searchsorted(need, np.arange(len(old["first"]) + 1) * s.D)
    delta = s.local_parent.SHIFT[need % s.D]

    def block(item):
        a, b = item["begin"], item["end"]
        path = source.FOLDER / f"{a}.npz"
        require(digest(path) == item["pin"], "missing original inputs")
        with np.load(path) as z:
            o, w = z["offsets"], z["packed"]
        p, u = source.view.transport(a, b, ptr, delta, *obs, 2048)
        select = stimulus(a, b, keys, old["keys"])
        fallback = stimulus(a, b, keys, need)
        require(np.all((select >= 0) | (fallback >= 0)), "missing request")
        out, packed = compact(o, w, p, u, select, fallback)
        path = folder / f"{a}.npz"
        np.savez(path, offsets=out, packed=packed)
        return dict(begin=a, end=b, max_tokens=int(np.diff(out).max()), pin=digest(path))

    one = block(files["files"][0])
    with ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        chunks = [one, *pool.map(block, files["files"][1:])]
    return dict(
        binding=recipe(),
        plan=digest(folder / "plan.npz"),
        new=digest(folder / "new.npy"),
        chunks=chunks,
        drawings=readout,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        doc = run(Path(tmp))
        Path(tmp).rename(ROOT / "stage")
    doc.update(process=usage.process(), scope=scope.report())
    print(doc["process"], doc["scope"])
    print(s.shared.save(doc, ROOT / "expand.json"))
