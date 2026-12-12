"""Signed acquisition features for every unlabelled FIT route and raw search cell."""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import observed_regime as model
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_crossfit_stream as stream
from scripts.discovery import observed_search_regime_context as observation
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

CONTEXT = "51e70dc97b4c04627f4f495a597df194bfa4ec89f60cfe93b1d0a444d0a21a51"
PRODUCTS = "4e434a3d0bea1063a186a0f14cfd2ce3c1f8f1fd04c03e94731a6c8e8f2e7df4"
ROOT = observation.ROOT / "features"
PROFILE = 2048


def binding():
    return dict(
        schema="casmi.discovery.regime.physical.v1",
        issuer=data.digest(__file__),
        measured=CONTEXT,
        source=observation.proof(),
        products=PRODUCTS,
        offset=control.binding(),
        stream=data.digest(stream.__file__),
        model=data.digest(model.__file__),
        channels=list(model.FEATURES),
        signed=list(model.SIGNED),
        allow_promotion=False,
    )


def fit_axis():
    doc, _ = control.receipt(PRODUCTS)
    counts, groups, channels = stream.axes({**doc, "total": doc["stats"]["total"]})
    require(data.sha(channels) == doc["axes"]["channels"], "different carrier opportunities")
    return counts, groups, channels


def role_axis(role):
    if role == "fit":
        counts, groups, _ = fit_axis()
    else:
        raw = observation.obs.load(role, observation.chemistry.PINS[role])
        groups = raw.routes.group
        counts = np.bincount(raw.routes.owner, minlength=len(raw.ids)).astype(np.int32)
    return counts, groups


def receipt(pin):
    require(len(pin) == 64 and all(k in "0123456789abcdef" for k in pin), "invalid physical signature")
    path = ROOT / pin / "receipt.json"
    require(path.absolute() == path.resolve() and data.digest(path) == pin, "wrong physical release")
    doc = json.loads(path.read_bytes())
    require(doc["proof"] == binding(), "changed feature builder")
    return doc


def load(pin, role):
    doc = receipt(pin)
    require(role in doc["roles"], "wrong measured role")
    info = doc["roles"][role]
    path = ROOT / pin / (role + ".npy")
    require(not path.is_symlink() and data.digest(path) == info["sha256"], "changed measurement values")
    result = np.load(path, allow_pickle=False, mmap_mode="c")
    require(result.dtype == np.float16 and result.shape == (info["n"], model.WIDTH), "bad measurement layout")
    if role == "fit":
        return result, None, info
    path = ROOT / pin / (role + "-branch.npy")
    require(not path.is_symlink() and data.digest(path) == info["branch"], "changed carrier evidence")
    physical = np.load(path, allow_pickle=False)
    require(physical.shape == (len(result), 3) and physical.dtype == np.float32, "bad branch layout")
    return result, physical, info


def project(role, grid, path, pin):
    x = observation.load(CONTEXT, role)
    vocab = observation.inverse_live.adducts()
    counts, groups = role_axis(role)
    n = PROFILE if pin is None else len(counts)
    require(len(counts) == len(x.counts) and int(counts.sum()) == len(groups), "bad measurement axis")
    cuts = np.r_[0, counts[:n].cumsum()]
    precursors = np.r_[0, x.counts[:n].cumsum()]
    size = int(cuts[-1])
    dest = path / (role + ".npy")
    matrix = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float16, shape=(size, model.WIDTH))
    carrier = np.empty((size, 3), np.float32) if role != "fit" else None
    first = 0
    if pin is not None and role == "fit":
        prior, _, info = load(pin, role)
        require(
            info["owners"] == PROFILE
            and len(prior) == cuts[PROFILE]
            and data.sha(groups[: len(prior)]) == info["groups"]
            and data.sha(counts[:PROFILE]) == info["counts"],
            "changed profile axis",
        )
        matrix[: len(prior)] = prior
        first = PROFILE

    def task(a, b):
        t = perf_counter()
        u = slice(precursors[a], precursors[b])
        sl = slice(cuts[a], cuts[b])
        selected = observation.Measurements(x.counts[a:b], x.adduct[u], x.mz[u], x.values[u])
        values = model.project(selected, vocab, grid, counts[a:b], groups[sl])
        matrix[sl] = values[:, : model.WIDTH]
        if carrier is not None:
            carrier[sl] = values[:, model.WIDTH :]
        posterior = values[:, -2:]
        return np.array(
            [
                len(values),
                np.dot(x.counts[a:b].astype(np.int64), counts[a:b]),
                *(posterior > 0.5).sum(0),
                *posterior.sum(0, dtype=np.float64),
                perf_counter() - t,
            ]
        )

    started = perf_counter()
    queue = deque()
    workers = grant()
    work = np.r_[0, np.cumsum(x.counts[:n] * counts[:n], dtype=np.int64)]
    total = np.zeros(7)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        a = first
        while a < n:
            b = max(a + 1, int(np.searchsorted(work, work[a] + 165000, side="right") - 1))
            queue.append(pool.submit(task, a, b))
            if len(queue) >= workers * 3:
                total += queue.popleft().result()
            a = b
        while queue:
            total += queue.popleft().result()
    elapsed = perf_counter() - started
    require(
        total[0] == size - cuts[first] and total[1] == work[-1] - work[first],
        "incomplete physical projection",
    )
    matrix.flush()
    stats = dict(
        zip(
            (
                "computed",
                "exposures",
                "carrier",
                "isotope",
                "expected_carrier",
                "expected_isotope",
                "worker_seconds",
            ),
            total.tolist(),
            strict=True,
        )
    )
    stats["elapsed"] = elapsed
    doc = dict(
        n=size,
        owners=n,
        groups=data.sha(groups[:size]),
        counts=data.sha(counts[:n]),
        stats=stats,
        sha256=data.digest(dest),
    )
    if carrier is not None:
        file = path / (role + "-branch.npy")
        np.save(file, carrier, allow_pickle=False)
        doc["branch"] = data.digest(file)
    print(role, doc, flush=True)
    return doc


def issue(scope, pin):
    before = binding()
    grid = observation.obs.catalogue()
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / "response"
        path.mkdir()
        roles = ("fit",) if pin is None else observation.ROLES
        reports = {role: project(role, grid, path, pin) for role in roles}
        require(before == binding(), "changed deployment path")
        doc = dict(proof=before, profile=pin, roles=reports, usage=usage.process(), scope=scope.report())
        p = path / "receipt.json"
        p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        digest = data.digest(p)
        path.rename(ROOT / digest)
    print(digest, doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.profile)
