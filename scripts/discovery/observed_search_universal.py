"""Owner-ordered analytical census for the source-independent precursor search."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import observed_acquisition as field
from casmi.inverse import universal_composition as model
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_universal_composition_20261212")
ROLES = ("history", "prospective")
PROFILE = 32


def binding():
    return dict(
        schema="casmi.discovery.universal.v1",
        subjects=list(ROLES),
        observation=inventory.PIN,
        raw=inventory.arms.PINS,
        model=data.digest(model.__file__),
        code=data.digest(__file__),
        measurements=data.digest(field.__file__),
        profile=PROFILE,
        allow_promotion=False,
    )


def observe(role):
    require(role in ROLES, "invalid measurement scope")
    measured, batch = inventory.arms.load(role, "all", inventory.PIN, batch=True)
    x = field.observations(batch, measured.counts)
    require(np.array_equal(x.counts, measured.precursors), "raw measurement mismatch")
    receipts = dict(
        ids=data.sha(measured.ids),
        counts=data.sha(x.counts),
        adduct=data.sha(x.adduct),
        mz=data.sha(x.mz),
        values=data.sha(x.values),
        names=list(batch._vocab),
    )
    return measured, batch, x, receipts


def descriptors(x, vocab):
    positions = np.r_[0, x.counts.cumsum()]

    def bands(i):
        rows = slice(positions[i], positions[i + 1])
        return model.branches(x.adduct[rows], x.mz[rows], vocab)

    return bands


def census(role, table, stage):
    _, batch, x, receipt = observe(role)
    bands = descriptors(x, batch._vocab)

    def one(i):
        b = bands(i)[0]
        off, probes = model.census(b, table)
        return np.diff(off), probes

    t0 = perf_counter()
    with ThreadPoolExecutor(max_workers=min(grant(), 2)) as pool:
        results = list(pool.map(one, range(len(x.counts))))
    widths = np.array([int(rows.sum()) for rows, _ in results], np.int64)
    probes = np.array([n for _, n in results], np.int64)
    counts = np.array([len(rows) for rows, _ in results], np.int64)
    bands = np.concatenate([rows for rows, _ in results])
    ticks = perf_counter() - t0
    out = stage / (role + ".npz")
    np.savez_compressed(out, counts=counts, branches=bands, widths=widths, probes=probes)
    return dict(
        receipt=receipt,
        digest=data.digest(out),
        owners=len(widths),
        bands=len(bands),
        empty=int(np.sum(widths == 0)),
        total=int(widths.sum()),
        largest=int(widths.max()),
        median=float(np.median(widths)),
        p99=float(np.quantile(widths, 0.99)),
        largest_band=int(bands.max()),
        visits=int(probes.sum()),
        observations=int(x.counts @ widths),
        profile=int(widths[::PROFILE].sum()),
        wall_s=ticks,
    )


def run(scope):
    before = binding()
    table = model.index()
    path = ROOT / "work"
    require(not path.exists(), "census exists")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        reports = {}
        for role in ROLES:
            x = census(role, table, stage)
            reports[role] = x
            print(role, {k: v for k, v in x.items() if k != "receipt"}, flush=True)
        require(binding() == before, "changed implementation")
        doc = dict(
            binding=before,
            reports=reports,
            tails=len(table.mass),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(path)
    print(data.digest(path / "receipt.json"), doc["tails"], doc["usage"], doc["scope"])


def load(pin, role):
    require(role in ROLES, "unsupported role")
    root = ROOT / "work"
    path = root / "receipt.json"
    require(data.digest(path) == pin, "different census")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding(), "invalid implementation")
    item = doc["reports"][role]
    src = root / (role + ".npz")
    require(data.digest(src) == item["digest"], "changed census vectors")
    acquisition = observe(role)
    require(acquisition[3] == item["receipt"], "changed owner projection")
    with np.load(src, allow_pickle=False) as f:
        off = np.r_[0, f["counts"].cumsum()]
        offsets = np.r_[0, f["branches"].cumsum()]
        width = f["widths"]
        require(np.array_equal(np.diff(offsets[off]), width), "unverified counts")

    def row(i):
        return offsets[off[i] : off[i + 1] + 1] - offsets[off[i]]

    return acquisition[:3], width, row


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
