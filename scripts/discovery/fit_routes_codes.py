"""Persist sparse rooted codes and packed public fields on the original physical graph axis."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes
from scripts.discovery import fit_routes_tiles as tiles
from scripts.discovery import observed_early as early
from scripts.discovery import observed_early_stream as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = fit_routes.ROOT / "codes"
ASSETS = Path("data/tmp/discovery_observed_bundle_20261212/bundle")
PINS = dict(
    graph="4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b",
    identity="38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591",
)
WINDOWS = ((160, 192), (1728, 1760), (4352, 4384))
ALL = (stream.N + stream.TILE - 1) // stream.TILE


def binding():
    return dict(
        schema="casmi.discovery.sparse-sites.v1",
        inputs=PINS,
        physical=stream.N,
        tile=stream.TILE,
        issuer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (early, stream, stream.rel_sites, stream.observed_bundle, stream.observed_sites)
        },
    )


@njit(cache=True, nogil=True)
def compact(lengths, codes):
    output = np.empty(np.int64(lengths.sum()), np.int16)
    p = 0
    for i, count in enumerate(lengths):
        for j in range(count):
            output[p] = codes[i, j]
            p += 1
    return output


def physical(grid, off, lo, hi):
    """Address packed presence rows in the graph store. Only the representatives have fingerprints."""
    pos = np.arange(lo, hi, dtype=np.int32)
    index = np.searchsorted(off, pos, side="right") - 1
    return (grid.off[index] + pos - off[index]).astype(np.int32)


def selections():
    grid = fit_routes.observed_search.catalogue()
    off = np.r_[np.int64(0), grid.reps.cumsum(dtype=np.int64)]
    require(off[-1] == tiles.N, "different physical inventory")
    chosen = set()
    for lo, hi in WINDOWS:
        sid = physical(grid, off, lo * tiles.TILE, hi * tiles.TILE)
        chosen.update(np.unique(sid // stream.TILE).tolist())
    return chosen


def load(pin):
    require(len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), "bad codes pin")
    root = ROOT / pin
    path = root / "receipt.json"
    require(
        not path.is_symlink() and path.resolve() == path.absolute() and data.digest(path) == pin,
        "changed codes",
    )
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding(), "different coding")
    out = load(doc["previous"]) if doc["previous"] else {}
    for name, info in doc["tiles"].items():
        i = int(name)
        require(i not in out and 0 <= i < ALL, "duplicate or invalid tile")
        out[i] = (root / str(i), info)
    return out


def read(item, n):
    path, (size, sha) = item
    require(path.stat().st_size == size and not path.is_symlink(), "bad physical tile")
    with path.open("rb") as f:
        raw = f.read()
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    require(hashlib.sha256(raw).hexdigest() == sha, "changed drawing projection")
    lengths = np.frombuffer(raw, np.uint8, count=n)
    public = np.frombuffer(raw, np.uint8, count=n * 7, offset=n).reshape(n, 7)
    codes = np.frombuffer(raw, np.int16, offset=n * 8)
    require(lengths.sum() == len(codes), "invalid rooted count")
    return np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)], codes, public


def issue(previous, scope):
    begin = perf_counter()
    done = load(previous) if previous else {}
    todo = set(range(ALL)) - set(done) if previous else selections()
    require(todo, "no new graph cells")
    contract = binding()
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "compact"
        dest.mkdir()
        files = {}

        def prepare(a, b):
            return np.arange(b - a, dtype=np.int64), None

        def save(left, rows, sites, public, codes, lengths, prices):
            i = left // stream.TILE
            flat = compact(lengths, codes)
            require(
                len(rows) == min(stream.TILE, stream.N - left)
                and flat.min() > 0
                and flat.max() < early.VOCAB,
                "invalid catalogue cell",
            )
            h = hashlib.sha256()
            with (dest / str(i)).open("xb", buffering=0) as out:
                for chunk in (lengths, np.ascontiguousarray(public), flat):
                    require(out.write(chunk) == chunk.nbytes, "short write")
                    h.update(chunk)
                files[i] = [out.tell(), h.hexdigest()]
                os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

        stats = stream.stream(
            ASSETS,
            PINS,
            np.zeros((7, 256)),
            prepare,
            lambda *args: 0,
            workers=min(7, grant()),
            verify=save,
            selected=todo,
        )
        require(set(files) == todo and binding() == contract, "incomplete physical issue")
        size = sum(a[0] for a in files.values())
        doc = dict(
            binding=contract,
            previous=previous,
            tiles=files,
            stats=stats,
            size=size,
            scope=scope.report(),
            seconds=perf_counter() - begin,
            usage=usage.process(),
        )
        receipt = dest / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = data.digest(receipt)
        dest.rename(ROOT / pin)
        print("sealed", pin, size, len(files), stats, doc["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.previous, scope)
    print(usage.process(), scope.report())
