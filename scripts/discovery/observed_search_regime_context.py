"""Observed calibration context for unique (owner, declared carrier, m/z) values."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes, inverse_live
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_calibration_complete as responses
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_acquisition_regime_20261212")
CAL = "f3dfdd0c2b3d02e1d871eff4594282577204f78eb2d0aba5804c53fe209f073f"
ROLES = ("fit", *chemistry.PINS)
FEATURES = (
    "scans",
    "peaks",
    "apex",
    "bias",
    "apex_rms",
    "anchor",
    "uncertainty",
    "chno",
    "chno_uncertainty",
    "anchors",
    "quality",
)


@dataclass(frozen=True)
class Measurements:
    counts: np.ndarray
    adduct: np.ndarray
    mz: np.ndarray
    values: np.ndarray

    @property
    def owner(self):
        return np.repeat(np.arange(len(self.counts), dtype=np.int32), self.counts)


def compact(scans, adduct, peaks, diag):
    scans = np.asarray(scans)
    n = len(scans)
    q = np.repeat(np.arange(n, dtype=np.int32), scans)
    require(
        len(q) == len(adduct) == len(diag) == len(peaks) and np.all(scans >= 0) and len(q) > 0,
        "wrong scan axes",
    )
    mz = diag[:, 8]
    order = np.lexsort((mz, adduct, q))
    k, c, x = q[order], adduct[order], mz[order]
    first = np.flatnonzero(np.r_[True, (np.diff(k) != 0) | (np.diff(c) != 0) | (np.diff(x) != 0)])
    size = np.diff(np.r_[first, len(q)])
    counts = np.bincount(k[first], minlength=n).astype(np.int32)

    def total(v):
        return np.add.reduceat(np.asarray(v, dtype=np.float64)[order], first)

    peak = diag[:, 9]
    present = peak > 0
    err = np.where(present, peak - mz, 0)
    number = total(present)
    divisor = number.clip(min=1.0)
    context = np.column_stack(
        (
            size,
            total(peaks) / size,
            number / size,
            total(err) / divisor,
            np.sqrt(total(err**2) / divisor),
            *(total(diag[:, j]) / size for j in (0, 1, 4, 5, 2, 3)),
        )
    )
    require(np.isfinite(context).all() and context.shape == (len(first), len(FEATURES)), "bad measurements")
    return Measurements(counts, c[first].astype(np.int16), x[first], context)


def proof():
    return dict(
        schema="casmi.discovery.measurement.v1",
        raw=chemistry.PINS,
        diags=CAL,
        source=responses.proof(),
        names=list(inverse_live.adducts()),
        features=list(FEATURES),
        code=data.digest(__file__),
        allow_promotion=False,
    )


def build(role):
    _, diag, doc = responses.load(CAL, role)
    if role == "fit":
        scans = responses.pilot.control.columns().context[:, 0].astype(np.int32)
        blocks = fit_routes.blocks(np.arange(len(scans), dtype=np.int32))
    else:
        raw = obs.load(role, chemistry.PINS[role])
        scans = raw.observed
        blocks = [(scans > 0, raw.batch)]
    require(data.sha(scans) == doc["axes"]["scans"], "other scan record")
    ad = np.empty(len(diag), np.int16)
    peaks = np.empty(len(diag), np.int32)
    pos = 0
    for sl, batch in blocks:
        end = pos + len(batch)
        require(
            np.array_equal(scans[sl], np.diff(batch.owner_offsets))
            and np.array_equal(diag[pos:end, 8], batch.precursor_mz)
            and tuple(batch._vocab) == tuple(inverse_live.adducts()),
            "wrong signed acquisition",
        )
        ad[pos:end] = batch.adduct_id
        peaks[pos:end] = np.diff(batch.peak_off)
        pos = end
    require(pos == len(diag), "missing acquisitions")
    return compact(scans, ad, peaks, diag)


def issue(scope):
    before = proof()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "observed"
        stage.mkdir()
        metadata = {}
        for role in ROLES:
            row = build(role)
            path = stage / (role + ".npz")
            np.savez(path, **vars(row))
            metadata[role] = dict(
                n=len(row.counts), measured=len(row.mz), sha256=data.digest(path), bytes=path.stat().st_size
            )
            print(role, metadata[role], flush=True)
        require(before == proof(), "changed measurement source")
        doc = dict(proof=before, roles=metadata, usage=usage.process(), scope=scope.report())
        p = stage / "receipt.json"
        p.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(p)
        stage.rename(ROOT / "observed")
    print(pin, doc["usage"], doc["scope"], flush=True)


def load(pin, role):
    root = ROOT / "observed"
    p = root / "receipt.json"
    require(
        role in ROLES and p.absolute() == p.resolve() and data.digest(p) == pin, "invalid measurement digest"
    )
    doc = json.loads(p.read_bytes())
    require(doc["proof"] == proof(), "changed measurement code")
    path = root / (role + ".npz")
    require(
        not path.is_symlink() and data.digest(path) == doc["roles"][role]["sha256"], "changed instrument data"
    )
    with np.load(path, allow_pickle=False) as f:
        return Measurements(**dict(f))


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
