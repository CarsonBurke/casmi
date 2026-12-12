"""Check the visible scan-copy screen on physical links only. No training identities or answers."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path("data/tmp/discovery_reference_mounted_20261212").resolve()
FULL = ROOT.with_name("discovery_reference_production_20261212") / "portable"
PIN = "62703aa72e33650068ccef2af7841e7ee471e89569471625e24ba04b86eb3f6e"
FILES = {
    "data/raw/competition/test.parquet": "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0",
    "data/roster/v2/test/copies.parquet": "0b35c67f5b4be2745b0ea9fd3e55d2bb997479dcde95b2f46b59576ccf16590e",
    "data/library/spectra_store/meta.parquet": "97b1853a692f3f7b89da5bdc7e6ad21632d819a0e057af64ac3ad31faac6d4c3",
    "data/library_open_v2/spectra_store/meta.parquet": "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd",
}


def audit(folder):
    os.environ["NUMBA_CACHE_DIR"] = str(folder / "jit")
    sys.path.insert(0, str(FULL))
    import measured
    import numpy as np
    import polars as pl
    from measured import runtime

    require = runtime.require
    require(all(runtime.digest(p) == pin for p, pin in FILES.items()), "different physical inputs")
    test, links, first, second = FILES
    metadata = ["spec_id", "lib", "adduct", "precursor_mz", "mode", "n_peaks"]
    copy = pl.read_parquet(links, columns=["scan", "lib_row"]).sort("scan")
    rows = copy["lib_row"].to_numpy()
    require(
        np.array_equal(copy["scan"], np.arange(1213)) and len(np.unique(rows)) == 1213,
        "changed visible links",
    )

    def physical(path):
        return pl.read_parquet(path, columns=metadata)[rows]

    old = physical(first)
    require(old.equals(physical(second)) and (old["lib"] == "enveda-180").all(), "changed public row axis")
    raw = pl.read_parquet(test, columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    require(
        raw.select("adduct", "precursor_mz").equals(old.select("adduct", "precursor_mz")), "changed test axes"
    )
    q = runtime.observations(test)
    owner = (
        raw["molecule_id"]
        .replace_strict(dict(zip(q.ids.tolist(), range(len(q.ids)), strict=True)))
        .to_numpy()
    )
    index = measured.load(FULL, PIN).index
    permitted = np.isin(rows, index.provenance)
    pos, src, dest = np.intersect1d(rows, index.provenance, return_indices=True)
    require(
        len(pos) == permitted.sum() and len(np.unique(index.provenance)) == len(index.pmz),
        "nonunique physical links",
    )
    require(
        np.array_equal(index.pmz[dest], raw["precursor_mz"].to_numpy()[src])
        and np.array_equal(index.mode[dest], runtime.match.modes(raw["ionization_mode"])[src]),
        "wrong nominated pairs",
    )
    peaks = runtime.packed(index, dest)
    require(np.array_equal(np.diff(peaks[0]), old["n_peaks"].to_numpy()[src]), "mismatched peak widths")
    ids = np.arange(len(q.pmz))
    full = runtime.match._prepare(ids, q.native, q.pmz)
    trim = runtime.match._prepare(ids, q.clean, q.pmz)
    physical_scan = np.arange(len(dest))
    reference = runtime.match._prepare(physical_scan, peaks, index.pmz[dest])
    flag = runtime.contacts(
        owner[src], physical_scan, q.starts, q.native, q.clean, peaks, full, trim, reference
    )
    approved = np.bincount(owner[src], minlength=len(q.ids))
    guarded = np.bincount(owner[src][flag != 0], minlength=len(q.ids))
    return dict(
        files=FILES,
        measured=PIN,
        scans=len(rows),
        admitted=int(permitted.sum()),
        excluded=int((~permitted).sum()),
        direct=int(np.count_nonzero(flag & 3)),
        entropy=int(np.count_nonzero(flag & 12)),
        unflagged=int((flag == 0).sum()),
        owners=int(len(q.ids)),
        any_permitted=int((approved > 0).sum()),
        any_veto=int((guarded > 0).sum()),
        unprotected_owners=int(((approved > 0) & (guarded == 0)).sum()),
        unavailable=int((approved == 0).sum()),
        allow_evaluation=False,
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        doc = audit(Path(tmp))
        doc.update(
            scope=scope.report(),
            process=usage["process"](),
            program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    path = ROOT / "audit.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), doc)
