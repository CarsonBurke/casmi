"""Retain exact authorized physical descriptors and old observation terms in the new traversal."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import observed_bank, observed_bank_release, unified_graphs
from scripts.discovery import rel_completion_branch_schedule as schedule
from scripts.discovery import rel_completion_placement_targets as prior
from scripts.discovery.refit_model_data import require

ROOT = schedule.ROOT.parent / "cache"
PLAN = "af6cb2d2874335fee9e48e897d9d5c0938e1966c14cea376c83e3bcc96530753"


def binding():
    return dict(
        plan=PLAN,
        sources=schedule.binding(),
        producer=grammar.digest(__file__),
        catalogue=observed_bank_release.SHA,
        codec=grammar.digest(observed_bank.codec.__file__),
        reader=grammar.digest(observed_bank.__file__),
        earlier=prior.binding(),
        allow_promotion=False,
        allow_evaluation=False,
    )


def load(pin):
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "foreign physical descriptors")
    with np.load(checked(ROOT / "rows.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


def earlier(rows):
    a = prior.prep.read(prior.issue.PROFILE)
    del a["recipe"], a["known"]
    prices = prior.prices(a)
    pieces = prior.prep.collect(("chemistry", "spectrum"))
    slots = [prior.mapping(x)[2] for x in pieces]
    order = np.argsort(rows)
    values = np.empty((len(rows), prior.WIDTH), np.float32)
    values[order] = prior.features(pieces, slots, prices, rows[order])
    return values


def attach(bits, positions):
    for k, pin in (("profile", prior.issue.PROFILE), ("remaining", prior.REMAINING)):
        root = prior.prep.ROOT / k
        doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
        require(doc["binding"] == prior.prep.binding(), "prior descriptor source")
        mask = (positions >= doc["low"]) & (positions < doc["high"])
        previous = np.memmap(
            checked(root / "packed.u8", doc["fingerprints"]), dtype=np.uint8, mode="r"
        ).reshape(-1, prior.prep.WIDTH)
        cache.random_access(previous)
        bits[mask] = previous[positions[mask] - doc["low"]]
        del previous


def catalogue(bits, pos):
    bank = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    rows = np.flatnonzero(pos >= 0)
    rows = rows[np.argsort(pos[rows])]
    keys = pos[rows] // observed_bank.TILE
    boundary = np.r_[0, 1 + np.flatnonzero(np.diff(keys)), len(keys)]
    n = grant()
    with bank.file.open("rb") as f, ThreadPoolExecutor(max_workers=n) as pool:

        def gather(a, b):
            k = keys[a]
            lo, hi = map(int, bank.off[k : k + 2])
            raw = bank.unpack(k, os.pread(f.fileno(), hi - lo, lo))
            os.posix_fadvise(f.fileno(), lo, hi - lo, os.POSIX_FADV_DONTNEED)
            return rows[a:b], raw[pos[rows[a:b]] % observed_bank.TILE]

        spans = zip(boundary[:-1], boundary[1:], strict=True)
        for ix, values in unified_graphs.bounded(pool, spans, gather, 2 * n):
            bits[ix] = values
    return len(boundary) - 1


def make(dst):
    t = perf_counter()
    _, plan = schedule.load(PLAN)
    ids = plan["cached"]
    select = np.flatnonzero(plan["previous"] >= 0).astype(np.int32)
    rows = plan["previous"][select]
    del plan
    _, a = schedule.identity.load(schedule.IDENTITY)
    known = a["previous"][ids]
    address = a["compact"][ids]
    address[known >= 0] = -1
    del a
    require(((known >= 0) ^ (address >= 0)).all(), "incomplete lookup")
    bits = np.zeros((len(ids), prior.prep.WIDTH), np.uint8)
    ready = perf_counter()
    attach(bits, known)
    attached = perf_counter()
    tiles = catalogue(bits, address)
    require(bits.any(1).all(), "empty existing bits")
    restored = perf_counter()
    obs = earlier(rows)
    path = dst / "rows.npz"
    np.savez(path, bits=bits, select=select, obs=obs)
    return dict(
        sha=grammar.digest(path),
        tiles=tiles,
        copies=len(bits),
        observations=len(select),
        setup_s=ready - t,
        attached_s=attached - ready,
        native_s=restored - attached,
        old_s=perf_counter() - restored,
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "existing physical cache")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = make(dst)
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(), **stats, scope=scope.report(), usage=usage.process()),
        )
        dst.rename(ROOT)
    print(stats, usage.process(), scope.report())
