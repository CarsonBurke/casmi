"""Replace only the measured fragment channel on the signed historical queries."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import challenge_live_measure, common_e, inverse_live
from scripts.discovery import inverse_live_inputs as source
from scripts.discovery import inverse_live_issue as existing
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_mass_live_20261212")
OVERLAY = ROOT / "observations"
BOUND = 32768
GRID = "4d0eaf8c51897288a162e678834678558c176ad54c1c44f4cc859d61d8cd536b"


def mass_rows(p):
    mask = p.indices < BOUND
    counts = np.add.reduceat(mask.astype(np.int64), p.indptr[:-1])
    require((counts > 0).all() and counts.max() <= 128, "invalid m/z population")
    ptr = np.r_[0, counts.cumsum()]
    power = np.add.reduceat(p.values[mask].astype(float) ** 2, ptr[:-1])
    return mask, ptr, power


def validate(old, new):
    new.validate()
    require(
        all(np.array_equal(getattr(old, k), getattr(new, k)) for k in ("owner", "bits", "drawing")),
        "different molecular slots",
    )
    left, _, w0 = mass_rows(old)
    right, ptr, w1 = mass_rows(new)
    require(
        np.array_equal(
            np.add.reduceat((~left).astype(np.int64), old.indptr[:-1]),
            np.add.reduceat((~right).astype(np.int64), new.indptr[:-1]),
        )
        and np.array_equal(old.indices[~left], new.indices[~right])
        and np.array_equal(old.values[~left], new.values[~right]),
        "a non-mass coordinate changed",
    )
    gap = float(np.max(np.abs(w1 - w0)))
    require(gap <= 1e-6, "changed m/z channel power")
    return dict(indptr=ptr, indices=new.indices[right], values=new.values[right]), gap


def recover(p, fields):
    ptr, idx, val = (fields[k] for k in ("indptr", "indices", "values"))
    require(
        ptr.dtype == np.int64
        and ptr.shape == p.indptr.shape
        and ptr[0] == 0
        and np.all((np.diff(ptr) > 0) & (np.diff(ptr) <= 128))
        and idx.dtype == np.int32
        and val.dtype == np.float32
        and val.shape == idx.shape == (ptr[-1],)
        and (idx < BOUND).all(),
        "malformed m/z supplement",
    )
    old, offset, _ = mass_rows(p)
    full = p.indptr - offset + ptr
    chosen = np.arange(full[-1]) < np.repeat(full[:-1] + np.diff(ptr), np.diff(full))
    columns = {}
    for name in ("indices", "values"):
        x = getattr(p, name)
        merged = np.empty(full[-1], dtype=x.dtype)
        merged[chosen] = fields[name]
        merged[~chosen] = x[~old]
        columns[name] = merged
    out = replace(p, indptr=full, **columns)
    validate(p, out)
    return out


def inputs():
    from scripts.discovery import mass_grid

    require(mass_grid.PIN == GRID and mass_grid.SIZE == BOUND, "changed mass vocabulary")
    grid = mass_grid.load()
    require(
        isinstance(grid, np.ndarray)
        and grid.shape == (BOUND - 1,)
        and grid.dtype == np.float64
        and np.isfinite(grid).all()
        and (np.diff(grid) > 0).all(),
        "invalid grid",
    )
    proof = dict(
        issuer=common_e.sha(__file__),
        grid_code=common_e.sha(mass_grid.__file__),
        signed_grid=mass_grid.PIN,
        grid=common_e.digest(grid),
        shape=list(grid.shape),
        dtype=str(grid.dtype),
        raw=source.RAW_SHA,
        features=existing.FEATURES,
        slots=common_e.SLOTS,
        allow_promotion=False,
    )
    return grid, proof


def load(p, pin):
    doc = json.loads(checked(OVERLAY / "receipt.json", pin).read_bytes())
    require(inputs()[1] == doc["binding"], "different grid or measurement")
    with np.load(checked(OVERLAY / "mass.npz", doc["sha256"]), allow_pickle=False) as z:
        return recover(p, dict(z))


def project(grid):
    from scripts.discovery import mass_grid

    p = existing.load()["pooled"]
    ids, owner, _ = source.offers()
    raw = source.raw_inputs().partition_by("molecule_id", as_dict=True)
    batch = inverse_live.acquisitions(
        [raw[(source.base.opaque(k),)].to_dicts() for k in ids], inverse_live.adducts()
    )
    history = json.loads(
        checked(
            challenge_live_measure.SUPPLEMENT / "receipt.json",
            "fc00ba902173ab4155da0d810f6eef7abea6fa50b4f4a3c87b8962dc376e25fe",
        ).read_bytes()
    )
    require(
        history["binding"]["features"] == existing.FEATURES and history["binding"]["raw"] == source.RAW_SHA,
        "different reference acquisitions",
    )
    with np.load(
        checked(challenge_live_measure.SUPPLEMENT / "delta.npz", history["sha256"]), allow_pickle=False
    ) as z:
        require(
            np.array_equal(batch.owner_offsets, z["offsets"])
            and np.array_equal(owner, p.owner)
            and np.array_equal(batch.owners, p.owners)
            and np.array_equal(batch.scan, np.arange(2053)),
            "different acquisition index",
        )
    for x in (p.indptr, p.indices, p.values):
        x.setflags(write=False)
    ptr, idx, val = mass_grid.replace(batch, grid, p.indptr, p.indices, p.values)
    updated = replace(p, indptr=ptr, indices=idx, values=val)
    delta, gap = validate(p, updated)
    live = recover(p, delta)
    require(
        all(np.array_equal(getattr(updated, k), getattr(live, k)) for k in delta),
        "mass row reconstruction changed measurements",
    )
    _, old, _ = mass_rows(p)
    return delta, dict(
        scans=len(batch),
        owners=len(p.owners),
        nnz=len(live.indices),
        old=int(old[-1]),
        new=len(delta["indices"]),
        max_power_error=gap,
        at_limit=int((np.diff(delta["indptr"]) == 128).sum()),
    )


def main():
    require(not OVERLAY.exists(), "already issued")
    with usage.Scope() as scope:
        grid, proof = inputs()
        delta, doc = project(grid)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT, prefix=".measure-") as folder:
        stage = Path(folder)
        path = stage / "mass.npz"
        np.savez(path, **delta)
        doc.update(binding=proof, sha256=common_e.sha(path), usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(OVERLAY)
    print(common_e.sha(OVERLAY / "receipt.json"), doc)


if __name__ == "__main__":
    main()
