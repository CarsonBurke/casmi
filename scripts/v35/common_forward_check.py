"""Independent readback of native v8 evidence and its acquisition identities."""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from casmi import usage
from casmi.forward import serve_scorer as engine
from scripts.v35 import common_forward as tape
from scripts.v35.common_forward_export import scans


def verify(pin):
    d, sp = tape.load(pin)
    raw = pl.read_parquet(
        tape.checked(tape.RAW, tape.RAW_SHA),
        columns=[
            "precursor_mz",
            "adduct",
            "instrument_type",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    spec = json.loads(tape.checked(tape.CHECKPOINT.with_name("config.json"), tape.CONFIG_SHA).read_bytes())
    groups, perm = scans(raw, np.arange(len(raw)), len(raw))
    np.testing.assert_array_equal(perm, np.arange(len(raw)))
    expected, _ = engine._pack_scan_records(
        [g[0] for g in groups], tuple(spec["adducts"]), max_peaks=tape.PEAKS
    )
    for key, value in vars(expected).items():
        np.testing.assert_array_equal(value, getattr(sp, key))
    data = tape.per_peak(d, sp)
    ids = data["inst_spec"]
    owner = data["inst_cand"]
    np.testing.assert_array_equal(d["owner"][owner], d["scan_owner"][ids])
    np.testing.assert_array_equal(d["mol_rows"][owner], d["rows"])
    np.testing.assert_array_equal(np.diff(d["off"]), np.diff(sp.off)[ids])
    ll = data["inst_bilat"].astype(np.float64)
    m = len(d["owner"])
    sums = np.bincount(owner, weights=ll, minlength=m)
    mx = np.full(m, -np.inf)
    np.maximum.at(mx, owner, ll)
    expected = [sums, mx]
    mh = np.array([engine.normalize_adduct_alias(r) in {"[M+H]+", "[M-H]-"} for r in raw["adduct"]])[ids]
    for mask in (mh, ~mh):
        n = np.bincount(owner[mask], minlength=m)
        summed = np.bincount(owner[mask], weights=ll[mask], minlength=m)
        expected.append(np.divide(summed, n, out=np.full(m, np.nan), where=n > 0))
    reconstructed = np.column_stack(expected)
    err = np.nanmax(np.abs(reconstructed - d["slots"]), axis=0)
    # "global" is float32. The four slot values are the exact float64 reductions.
    bound = np.bincount(owner, weights=np.abs(ll), minlength=m) * np.finfo(np.float32).eps
    tape.require(np.array_equal(np.isnan(reconstructed), np.isnan(d["slots"])), "adduct support drift")
    tape.require(np.all(np.nan_to_num(abs(reconstructed - d["slots"])) <= bound[:, None]), "beyond rounding")
    return dict(
        n=len(ids),
        peaks=len(d["obs"]),
        slots=m,
        scans=len(raw),
        owners=len(d["start"]),
        domain=np.bincount(sp.domain_id).tolist(),
        mh=np.isfinite(d["slots"][:, 2:]).sum(0).tolist(),
        max_abs=err.tolist(),
        k=np.unique(np.bincount(d["owner"]), return_counts=True)[0].tolist(),
        bytes=sum(f.stat().st_size for f in tape.ROOT.rglob("*.npy")),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = verify(sys.argv[1])
    print(json.dumps(dict(**report, process=usage.process(), scope=scope.report())))
