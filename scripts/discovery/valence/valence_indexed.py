"""Exact role-aware WL statistics for the complete physical catalogue competition."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import pickled
from scripts.discovery import reader_fit_gap_grade as reader
from scripts.discovery import valence_global as prior
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_indexed_20261212")
CONTROL = "a84d872597cd5a742f3dcee62f8bc00886d659528fe5d0abcf1ba5e98fbd6795"
law = prior.law
io = prior.io
D = law.TERMS * law.DEPTH


def binding():
    return dict(
        program=digest(__file__),
        source=prior.binding(),
        global_pin=CONTROL,
        fit=reader.FIT_PIN,
        fit_target=law.fit.audit.FOLDS,
        reader=digest(reader.__file__),
        promotion=False,
    )


def bank():
    root = prior.ROOT / "transfer"
    doc = read_receipt(root / "receipt.json", CONTROL)
    require(doc["binding"] == prior.binding(), "foreign asset")
    portable = io.load(root / "chemistry.npz", doc["asset"])
    (tags, freq), route, owners = law.vocabulary()
    present = tags > 0
    require(
        np.array_equal(portable.tags, tags[present])
        and np.array_equal(portable.frequency, freq[present].sum(1)),
        "different donor counts",
    )
    return tags, freq, route, owners, portable.beta


def table():
    menu, scores, ref = reader.load_fit()
    labels = reader.fit_routes_target.load(ref["policy"]["target"])
    require(
        labels.sha256 == law.fit.audit.FOLDS
        and labels.menu == ref["policy"]["menu"]
        and (labels.target < 128).sum() == 65960,
        "wrong FIT release",
    )
    return menu, scores, labels


def map_keys(addresses, keys):
    valid = keys >= 0
    out = np.full(keys.shape, -1, np.int32)
    out[valid] = np.searchsorted(addresses, keys[valid])
    require(np.array_equal(addresses[out[valid]], keys[valid]), "foreign address")
    return out


@njit(cache=True, nogil=True)
def neighborhoods(ao, atoms, bo, edges, flags, keys, freq, side, pointers, out):
    v = np.empty(D + 1, np.float32)
    for r in range(len(ao) - 1):
        atom = atoms[ao[r] : ao[r + 1]]
        z = np.empty(len(atom), np.int64)
        for j in range(len(atom)):
            z[j] = (
                pickled.ATOMIC_NUMBERS[atom[j, 0]] + ((16 + int(atom[j, 3])) << 8) + (int(atom[j, 2]) << 13)
            )
        a, b = bo[r], bo[r + 1]
        for pos in range(pointers[r], pointers[r + 1]):
            law.contexts(z, edges[a:b], flags[a:b, 0], keys, freq, int(side[pos]), False, v)
            out[pos] = v[1:]


def project(addresses, keys, freq):
    unique, ptr = np.unique(addresses // 3, return_index=True)
    ptr = np.r_[ptr, len(addresses)]
    side = (addresses % 3).astype(np.uint8)
    ctrl = prior.src.observed_writer_control
    out = np.empty((len(addresses), D), np.float32)

    def work(span, cols):
        require(not cols["status"].any(), "invalid public drawing")
        neighborhoods(
            *(cols[k] for k in prior.FIELDS), keys, freq, side, ptr[span.start : span.stop + 1], out
        )

    pool_size = grant()
    pending = deque()
    start = perf_counter()
    profile = None
    with ThreadPoolExecutor(pool_size) as pool:
        for span, cols in prior.src.observed_sites.ordered(
            ctrl.mount.CATALOGUE / "graph", unique, ctrl.GRAPH
        ):
            pending.append(pool.submit(work, span, cols))
            if len(pending) >= 2 * pool_size:
                pending.popleft().result()
            if profile is None and span.stop >= 65536:
                while pending:
                    pending.popleft().result()
                profile = perf_counter() - start
                print("profile", span.stop, profile, "total", len(unique), flush=True)
                require(profile < 25, "unexpected issue cost")
        for task in pending:
            task.result()
    return out, dict(
        profile=profile, elapsed=perf_counter() - start, drawings=len(unique), entries=len(addresses)
    )


def run(root):
    started = perf_counter()
    keys, freq, route, owners, beta = bank()
    menu, scores, labels = table()
    require(
        np.array_equal(route, labels.folds >= 3)
        and sha(owners) == reader.route_training.fit_projection.OWNERS_SHA,
        "role misalignment",
    )
    sid = menu.sid
    ids = {"fit": sid * 3 + route[:, None]}
    for system in prior.SETS:
        for role in io.ROLES:
            db, _, _ = prior.exposure(system, role)
            ids[system + "_" + role] = db.sid.astype(np.int32) * 3 + 2
    addresses = np.unique(np.concatenate([x[x >= 0] for x in ids.values()]))
    lookup = {name: map_keys(addresses, x) for name, x in ids.items()}
    del ids
    setup = perf_counter() - started
    print("positions", len(addresses), setup, flush=True)
    values, summary = project(addresses, keys, freq)
    doc = read_receipt(prior.ROOT / "transfer" / "receipt.json", CONTROL)
    diffs = {}
    for name, refs in lookup.items():
        if name == "fit":
            continue
        old = io.load(prior.ROOT / "transfer" / (name + ".npz"), doc["reports"][name]["payload"])
        valid = refs >= 0
        released = old.signal[:, :128][valid]
        diff = np.abs(values[refs[valid]] @ beta.T - released)
        diffs[name] = float(diff.max(initial=0))
        require(np.allclose(diff, 0, atol=2e-5, rtol=0), "different chemical score")
    return dict(
        binding=binding(),
        checks=diffs,
        summary=summary,
        setup=setup,
        payload=io.save(root / "rows.npz", **lookup, features=values, addresses=addresses),
        fit=sha(sid),
        prices=sha(scores),
        elapsed=perf_counter() - started,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        report = run(folder)
        print(report["summary"], report["checks"], flush=True)
        io.publish(folder / "receipt.json", scope, **report)
        folder.rename(ROOT / "data")
