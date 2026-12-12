"""Strict other-fold analog evidence over the original 15-way listed competition."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import config, set_num_threads
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import neighbor_adaptation_edits as edits
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

base = edits.base
lookup = base.retrieval
ROOT = base.ROOT
archive = base.archive


def binding():
    return dict(code=digest(__file__), neighbors=base.PIN, screen=lookup.binding(), alignment=edits.binding())


def training_analogs(menu, y, rows, train):
    donor = lookup.rel_ions.load_fit()
    raw = lookup.physical.load("fit")
    require(
        np.array_equal(menu.owners, donor.owners) and np.array_equal(menu.owners, raw.owners),
        "wrong FIT acquisitions",
    )
    dp = lookup.matcher.project(donor.values)
    address = np.full((len(rows), lookup.KEEP), -1, np.int32)
    signal = np.zeros((*address.shape, len(lookup.matcher.MATCH)), np.float32)
    checks = []
    for fold in range(1, 5):
        start = perf_counter()
        take = np.flatnonzero(y.folds[rows] == fold)
        donors = train[y.folds[train] != fold]
        require(
            len(take) > 0 and not np.isin(y.family[rows[take]], y.family[donors]).any(),
            "same family in reference",
        )
        idx = lookup.matcher.make_index(dp, donors)
        loaded = perf_counter()
        z = lookup.execute(idx, donor.values, raw, dp, donor.values, dp, raw, rows[take])
        end = perf_counter()
        address[take] = z.rows
        signal[take] = z.features
        audit = dict(
            fold=fold,
            n=len(take),
            donors=len(donors),
            index=loaded - start,
            match=end - loaded,
            copies=int(z.copies.sum()),
            active=int((z.rows >= 0).any(1).sum()),
        )
        checks.append(audit)
        print(audit, usage.process(), flush=True)
        del idx, z
    require(
        sum(c["n"] for c in checks) == len(rows)
        and np.all((address < 0) | (y.train[address] & (y.folds[address] != y.folds[rows, None]))),
        "out-of-fold retrieval failed",
    )
    return address, signal, checks


def context(menu, y, rows):
    bank = edits.mixed.bank.load(edits.mixed.PIN)
    role, owner, target, pos, native = edits.mixed.examples(bank)
    prior = edits.priced.offset.load(edits.priced.PIN, role, owner, target, pos, native)
    axis = dict(edits.priced.offset.AXIS, conditional=sha(prior))
    full, _ = edits.read.read(edits.teacher.PINS, axis, owner, bank.family, bank.held[owner], pos >= 0)
    keep = (role == 0) & y.train[owner] & (target < 15) & (target == y.target[owner])
    require(
        np.array_equal(bank.owners, menu.owners)
        and np.array_equal(y.held, bank.held)
        and np.array_equal(owner[keep], rows)
        and np.array_equal(pos[keep, :15], rows[:, None] * 144 + np.arange(15))
        and menu.valid[rows, :15].all(),
        "incorrect listed competition",
    )
    return full[keep, :15]


def views(pool, menu, y, train, rows, neighbors):
    root = base.build.graphs.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", base.build.graphs.PINS["fit"])
    require(menu.identity() == doc["menu"], "wrong native chemistry")
    index = base.build.read(root, doc, "index", "<i4", tuple(doc["shape"]))
    addr = index[rows, :15]
    extra = index[train, y.target[train]]
    ids, *state = base.encode(pool, base.build.native(pool, root, doc), np.r_[addr.ravel(), extra])
    query = (ids[: addr.size].reshape(addr.shape), *state)
    donors = (ids[addr.size :, None], *state)
    restore = np.full(len(menu.owners), -1, np.int32)
    restore[train] = np.arange(len(train))
    links = np.where(neighbors >= 0, restore[neighbors], -1)
    require(np.array_equal(links >= 0, neighbors >= 0), "ineligible donor")
    return base.kernel(pool, query, donors, links)[:, :, 0]


def run(pool):
    menu, y = lookup.inputs.fit()
    train = np.flatnonzero(y.train)
    rows = np.flatnonzero(y.train & (y.target < 15))
    require(len(rows) == 54319 and len(train) == 61952, "unexpected exposure")
    strong = context(menu, y, rows)
    links, signal, checks = training_analogs(menu, y, rows, train)
    similarity = views(pool, menu, y, train, rows, links)
    return (
        dict(
            rows=rows,
            links=links,
            signal=signal,
            similarity=similarity,
            price=menu.price[rows, :15],
            teacher=strong,
            target=y.target[rows],
            fold=y.folds[rows],
            family=y.family[rows],
        ),
        checks,
    )


if __name__ == "__main__":
    spec = binding()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool,
        threadpool_limits(limits=1, user_api="blas"),
    ):
        result, checks = run(pool)
        maximum = result["similarity"].max(2)
        reach = np.where(maximum < 0.999999, maximum, 0.0).max(1)
        require(spec == binding(), "program drift")
        payload = archive.save(ROOT / "calibration_data.npz", **result)
    archive.publish(
        ROOT / "calibration_data.json",
        scope,
        binding=spec,
        checks=checks,
        payload=payload,
        distances=np.histogram(reach, [0.0, 0.25, 0.4, 1.0])[0].tolist(),
        allow_evaluation=False,
        allow_promotion=False,
    )
