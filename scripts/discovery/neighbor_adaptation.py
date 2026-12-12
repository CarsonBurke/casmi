"""Seal strict donor addresses by spectrum alone before transferring any OOF gradient."""

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import config, set_num_threads
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory as matcher
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import reaction_memory_issue as axes
from scripts.discovery import rel_ions, rel_ions_encode
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_neighbor_adaptation_20261212")
DEPTH = 48
KEEP = 16
physical = axes.events.physical
archive = axes.events.archive


def binding():
    return dict(
        menu=inputs.MENU,
        target=inputs.TARGET,
        ions=rel_ions.FIT,
        raw=physical.PINS,
        literal=axes.literal.literal.INPUT,
        code=digest(__file__),
        reader=digest(matcher.__file__),
        copy=digest(matcher.ref.__file__),
        encoder=digest(rel_ions_encode.__file__),
        depth=DEPTH,
        keep=KEEP,
    )


def bundle(x):
    return SimpleNamespace(
        starts=x.owner_offsets,
        pmz=x.pmz,
        negative=x.charge < 0,
        scans=np.arange(len(x.pmz)),
        offsets=x.peak_off,
        mz=x.mz,
        power=x.intensity,
    )


def sources():
    for role in ("history", "prospective"):
        yield role, physical.load(role)
    root = axes.local.ROOT
    spec = read_receipt(root / "inputs.json", axes.literal.literal.INPUT)
    require(
        not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and spec["archive"] == axes.local.PREPARED,
        "wrong literal exposure",
    )
    for role in axes.local.PANELS:
        yield role, archive.load(root / f"{role}.npz", spec["files"][role])


def queries(raw):
    polarity = np.sign(raw.charge)
    return rel_ions_encode._select(
        raw.owner_offsets.astype(np.int64),
        raw.peak_off.astype(np.int64),
        raw.pmz,
        np.column_stack((raw.adduct, polarity)).astype(np.int32),
        raw.ce,
        raw.mz,
        raw.intensity,
    )


def execute(index, bank, x, dp, q, qp, acquired, rows):
    selected, priority = matcher.lookup(index, qp, rows, depth=DEPTH)
    return matcher.select(rows, selected, q, bank, qp, dp, bundle(acquired), bundle(x), priority, keep=KEEP)


def run():
    menu, y = inputs.fit()
    train = np.flatnonzero(y.train)
    held = np.flatnonzero(y.validation)
    require(
        len(train) == 61952 and len(held) == 4008 and not np.isin(y.family[train], y.family[held]).any(),
        "role overlap",
    )
    owners = menu.owners
    wrong = menu.groups[train] == menu.groups[train, y.target[train], None]
    wrong[np.arange(len(train)), y.target[train]] = False
    mistakes = np.zeros(len(owners), bool)
    mistakes[train] = (
        np.max(np.where(wrong, menu.price[train], -np.inf), axis=1) > menu.price[train, y.target[train]]
    )
    del menu, wrong
    donor = rel_ions.load_fit()
    x = physical.load("fit")
    require(
        np.array_equal(owners, x.owners) and np.array_equal(x.owners, donor.owners), "unaligned acquisitions"
    )
    bank = donor.values
    dp = matcher.project(bank)
    index = matcher.make_index(dp, train)
    print("index", len(index.owner), usage.process(), flush=True)
    out = {}
    panel = {}

    def store(role, ids, results):
        rows, feat, copies = [
            np.concatenate([getattr(t, key) for t in results]) for key in ("rows", "features", "copies")
        ]
        live = rows >= 0
        total = feat[:, :, 0] + feat[:, :, 1]
        require(
            (~live | y.train[rows]).all()
            and np.isfinite(feat).all()
            and (total <= 1.00001).all()
            and (np.diff(total, axis=1) <= 1e-6).all()
            and (live == (total > 0)).all()
            and rows.shape == (len(ids), KEEP),
            "selection drift",
        )
        out[role + "_neighbors"] = rows
        out[role + "_features"] = feat
        top = total[:, 0]
        panel[role] = dict(
            owners=sha(ids),
            queries=len(ids),
            reached=int(live.any(1).sum()),
            copies=int(copies.sum()),
            median=float(np.median(top)),
            above40=int((top >= 0.4).sum()),
            above60=int((top >= 0.6).sum()),
            mistake=int((mistakes[rows[:, 0]] & live[:, 0]).sum()),
            unique=len(np.unique(rows[live])),
        )
        print(role, panel[role], usage.process(), flush=True)

    start = perf_counter()
    first = execute(index, bank, x, dp, bank, dp, x, held[:128])
    print("128", perf_counter() - start, usage.process(), flush=True)
    store("validation", x.owners[held], [first, execute(index, bank, x, dp, bank, dp, x, held[128:])])
    for role, raw in sources():
        query = queries(raw)
        store(
            role,
            raw.owners,
            [execute(index, bank, x, dp, query, matcher.project(query), raw, np.arange(len(query)))],
        )
    return out, panel, sha(train), sha(owners)


if __name__ == "__main__":
    contract = binding()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        output, panels, training, owners = run()
        ROOT.mkdir(exist_ok=True)
        require(contract == binding(), "changed projection")
        payload = archive.save(ROOT / "neighbors.npz", **output)
    archive.publish(
        ROOT / "neighbors.json",
        scope,
        binding=contract,
        payload=payload,
        panels=panels,
        training=training,
        owners=owners,
        allow_evaluation=False,
        allow_promotion=False,
    )
