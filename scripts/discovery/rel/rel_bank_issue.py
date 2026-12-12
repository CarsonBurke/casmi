"""Publish complete FIT-only compositions, sharing existing projections by physical range."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay as replay
from scripts.discovery import fit_projection as fit
from scripts.discovery import isomer_support as sampled
from scripts.discovery import refit_catalogue as original
from scripts.discovery import refit_catalogue_build as builder
from scripts.discovery import sibling
from scripts.discovery.refit_catalogue_build import require, sha

ROOT = Path("data/tmp/discovery_rel_bank_20261212")
ROWS = 31_835_794
EXTRA = 12_878_597
COMPARISONS = 360_990_403


def sources():
    pins = {
        "refit_catalogue_build.py": "c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd",
        "refit_catalogue.py": replay.CONSUMER,
        "catalogue_replay.py": "3df68dc8db9c8bdfec195a75c2cbc1c72cacf030a86bb32c0f25735fef8f0e55",
        "isomer_support.py": "11d9e5054c5e2f41164ad501dde86977f9e3d942895ec384d7f5927749ebd2d4",
        "fit_projection.py": "994747bd9fefc53a62891852019828dac162654e7c6f1d518cad765a1b7df79b",
    }
    require(all(sha(sibling(k)) == v for k, v in pins.items()), "changed bank source")
    return {**pins, "rel_bank_issue.py": sha(Path(__file__))}


def _fit_formula():
    """Read just the axes of the earlier complement. Never open its sampled addresses or bits."""
    proof = json.loads(fit._read(fit.ROOT / "receipt.json", fit.RECEIPT_SHA))
    files = proof.pop("files")
    require(proof == fit._header() and files["owners"] == fit.OWNERS_SHA, "other FIT role")
    sizes = fit._sizes(proof["binding"])

    def axis(name, dtype):
        return np.frombuffer(fit._read(fit.ROOT / name, files[name], sizes[name]), dtype)

    owners, groups = axis("owners", "<u4"), axis("groups", "<i8")
    receipt = json.loads(fit._read(sampled.RELEASE, sampled.RECEIPT_SHA))
    layout = sampled.ROOT / "layout.npz"
    require(
        receipt["teacher"] == [0] and receipt["binding"]["pairs"] == fit.PAIRS_SHA,
        "other formula role",
    )
    with np.load(io.BytesIO(fit._read(layout, receipt["layout"], 6_564_712)), allow_pickle=False) as f:
        require(np.array_equal(owners, f["owners"]) and np.array_equal(groups, f["group"]), "FIT axis")
        return owners, f["formula"][groups]


def _shared():
    """The reusable matrix is indexed solely by physical representative prefix."""
    doc, projection = replay._proof()
    original._bits(replay.ROOT, projection, verify=False)
    layout = original._small(original.ROOT, "layout.npz", doc["header"]["assignments"])
    with np.load(io.BytesIO(layout), allow_pickle=False) as f:
        return {k: f[k] for k in ("off", "formula", "rep_start")}


def partition(layout, shared):
    """One base per formula in the old projection, -1 requests a fresh contiguous range."""
    starts = shared["rep_start"]
    pos = np.minimum(np.searchsorted(starts, layout["rep_start"]), len(starts) - 1)
    reuse = starts[pos] == layout["rep_start"]
    selected = pos[reuse]
    native = np.diff(layout["off"])
    require(
        np.all(np.diff(starts) >= np.diff(shared["off"])[:-1])
        and np.array_equal(layout["formula"][reuse], shared["formula"][selected])
        and np.array_equal(native[reuse], np.diff(shared["off"])[selected]),
        "shared representative mismatch",
    )
    base = np.where(reuse, shared["off"][pos], -1)
    extra = dict(rep_start=layout["rep_start"][~reuse], off=np.r_[np.int64(0), native[~reuse].cumsum()])
    return base, extra


def support():
    owners, vectors = _fit_formula()
    layout = dict(owners=owners, **builder._groups(vectors))
    base, extra = partition(layout, _shared())
    require(
        len(owners) == 70_902
        and len(layout["formula"]) == 18_957
        and layout["off"][-1] == ROWS
        and extra["off"][-1] == EXTRA
        and np.diff(layout["off"])[layout["group"]].sum() == COMPARISONS,
        "different composition support",
    )
    return dict(**layout, base=base), extra


def profile(extra):
    projector = builder.Projection(profile=True)
    for a in (EXTRA // 16, EXTRA // 2, 7 * EXTRA // 8):
        start = perf_counter()
        rows = builder.addresses(extra, a, a + 32768)
        values = projector.project(rows, verify=True)
        print(a, perf_counter() - start, values.nbytes, len(projector.checked), flush=True)


def issue():
    code = sources()
    layout, extra = support()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing bank")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".rel-bank-") as tmp:
        stage = Path(tmp)
        np.savez(stage / "layout.npz", **layout)
        bits = builder._stream(stage / "bits.u8", extra)
        require(code == sources() and bits["bytes"] == EXTRA * sampled.WIDTH, "changed projection")
        _shared()
        receipt = dict(
            schema="casmi.fit.compositions.v1",
            teacher=[0],
            fit=fit.RECEIPT_SHA,
            formulas=sampled.RECEIPT_SHA,
            shared=replay.RECEIPT_SHA,
            assignments=sha(stage / "layout.npz"),
            code=code,
            bits=bits,
            allow_promotion=False,
            allow_evaluation=False,
        )
        pin = builder._record(stage / "receipt.json", receipt)
        stage.rename(ROOT)
    print("receipt", pin, "bits", bits["sha256"], bits["bytes"], "bindings", code, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile", "issue"))
    with usage.Scope() as scope:
        if parser.parse_args().action == "profile":
            sources()
            profile(support()[1])
        else:
            issue()
    print(usage.process(), scope.report())
