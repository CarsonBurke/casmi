"""Stage signed sparse FIT measurements for the edit-conditional inverse."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import inverse_edit_features as view
from scripts.discovery import inverse_edit_support as s
from scripts.discovery import recurrence_routes_inputs as measurements
from scripts.discovery import refit_spectra_features as features
from scripts.discovery import rel_issue_oof
from scripts.discovery.refit_model_data import digest, require

PIN = "0ba09a8a5c9c79c003f3b642866655946e6eaf132ff72b174ab5b10868da9faa"
FOLDER = s.ROOT / "inputs"
PREFIX = 128


def binding():
    return dict(
        support=PIN,
        source=s.binding(),
        modules={m.__name__: digest(m.__file__) for m in (view, features, rel_issue_oof, measurements)},
        inputs=digest(__file__),
        arms=list(view.ARMS),
    )


def axis():
    manifest = s.ROOT / "support.json"
    require(digest(manifest) == PIN, "untrusted support")
    doc = json.loads(manifest.read_bytes())
    path = s.STAGE / "index.npz"
    require(doc["binding"] == s.binding() and digest(path) == doc["files"][path.name], "changed axis")
    with np.load(path) as tables:
        x = dict(tables)
    return x, doc["files"]["rows.npy"]


def observations(rows):
    origin = rel_issue_oof.spectra(s.fit_routes.owners())
    size = np.diff(origin.indptr)[rows]
    ptr = np.r_[0, np.cumsum(size)]
    keep = np.arange(ptr[-1]) + np.repeat(origin.indptr[rows] - ptr[:-1], size)
    sparse = ptr, origin.indices[keep], origin.values[keep]
    del origin
    parts = [b for _, b in s.fit_routes.blocks(rows)]
    require(all(b._vocab == parts[0]._vocab for b in parts), "inconsistent carrier identity")
    b = measurements.merge(parts)
    own, events, error = view.occurrences(
        b.owner_offsets,
        b.peak_off,
        b.precursor_mz,
        b.adduct_id,
        features._adducts(b._vocab),
        b.mz,
        b.intensity,
        *sparse,
    )
    return (own, events, *sparse), dict(peaks=len(b.mz), scans=len(b), events=len(events), error=error)


def run(folder):
    start = perf_counter()
    x, _ = axis()
    obs, info = observations(x["first"])
    keys = x["keys"]
    ptr = np.searchsorted(keys, np.arange(len(x["first"]) + 1) * s.D)
    delta = s.local_parent.SHIFT[keys % s.D]
    print("observations", info, perf_counter() - start, flush=True)

    def write(begin):
        t = perf_counter()
        end = min(begin + 32, len(x["first"]))
        offsets, packed = view.transport(begin, end, ptr, delta, *obs, 2048)
        path = folder / f"{begin}.npz"
        np.savez(path, offsets=offsets, packed=packed)
        path.chmod(0o444)
        return dict(
            begin=begin,
            end=end,
            rows=len(offsets) - 1,
            tokens=len(packed),
            max_tokens=int(np.diff(offsets).max()),
            pin=digest(path),
            seconds=perf_counter() - t,
        )

    prefix = write(0)
    print("profile", prefix, flush=True)
    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        files = [prefix, *pool.map(write, range(32, len(x["first"]), 32))]
    return dict(
        binding=binding(),
        observation=info,
        files=files,
        seconds=perf_counter() - start,
        tokens=sum(a["tokens"] for a in files),
        rows=sum(a["rows"] for a in files),
    )


if __name__ == "__main__":
    require(not FOLDER.exists(), "already staged")
    with usage.Scope() as scope, TemporaryDirectory(dir=s.ROOT) as t:
        result = run(Path(t))
        Path(t).rename(FOLDER)
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("files", "binding")})
    print(s.shared.save(result, s.ROOT / "inputs.json"))
