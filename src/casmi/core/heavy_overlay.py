"""Host-only, lazy disk backing for Heavy3CutMolStore.

A heavy row is immutable for the lifetime of a molstore generation. A lock per
bucket serialises concurrent cold misses across threads and jobs. Hits need no
lock. The atomic rename publishes the whole checked record at once.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa

from casmi import fragments
from casmi import molstore as ms
from casmi.cache import CSRCache, locked, write_durable

# Order wider fields first, so every column decodes into an aligned read-only
# view of one buffer. Graph columns remain views of the shared parent store.
_FIELDS = sorted(
    (
        (name, np.dtype(dtype), shape, math.prod(shape), group == "frag_off")
        for group in ("frag_off", "formula_off")
        for name, (dtype, shape) in ms.GROUPS[group].items()
    ),
    key=lambda field: -field[1].itemsize,
)
_FRAG_BYTES, _FORMULA_BYTES = (
    sum(dt.itemsize * width for _, dt, _, width, frag in _FIELDS if frag == is_frag)
    for is_frag in (True, False)
)
# Recipe digest, row, fragment/formula counts, compressed size, payload CRC, header CRC.
_HEADER = struct.Struct("<16sQIIIII")
_OVERFLOW_GROUPS = {
    None: {"base_row": (np.int64, ())},
    "frag_off": ms.GROUPS["frag_off"],
    "formula_off": ms.GROUPS["formula_off"],
}


@functools.cache
def _algorithm() -> str:
    # The parent's digest excludes the heavy selector. Include its transitive
    # helpers here without renaming the shared store itself.
    functions = (
        ms.record_from_graph_3cut_deduped,
        ms.fragment_3cut_deduped,
        ms._select_3cut,
        ms._cut_lability_scores,
        ms._select_formula_deduped_indices,
        _from_suffix,
    )
    digest = hashlib.sha256(ms._featuriser_digest().encode())
    digest.update(repr((_FIELDS, _HEADER.format, ms._C_INDEX)).encode())
    for fn in functions:
        digest.update(inspect.getsource(getattr(fn, "py_func", fn)).encode())
    return digest.hexdigest()


def _from_suffix(store, row, extra, index, af, bd, bf, hy) -> ms.MolRecord:
    """Reassemble the raw prefix from the depth-two base and exact overflow_k3_v1 suffix."""
    cap = max(store.raw_cap, store.max_fragments)
    start, end = store.frag_off[row : row + 2]
    a = slice(start, min(end, start + cap))
    start, end = extra["frag_off"][index : index + 2]
    b = slice(start, min(end, start + cap - (a.stop - a.start)))
    cuts = np.concatenate((store.frag_cuts[a], extra["frag_cuts"][b]))
    if (store.frag_cuts[a] > 2).any() or (extra["frag_cuts"][b] != 3).any():
        raise ValueError(f"Invalid depth-three extension for row {row}")

    def join(name):
        return np.concatenate((getattr(store, name)[a], extra[name][b]))

    base_ids = store.formula_off[row] + store.frag_formula[a]
    extra_ids = extra["formula_off"][index] + extra["frag_formula"][b]
    raw = fragments.Fragments(
        join("frag_lo"),
        join("frag_hi"),
        cuts,
        join("frag_cut_bonds"),
        np.concatenate((store.formulas[base_ids], extra["formulas"][extra_ids])),
        np.concatenate((store.formula_mass[base_ids], extra["formula_mass"][extra_ids])),
        overflowed=b.stop < end,
    )
    graph = ms._graph_of(af, bd, bf, hy)
    return ms._fragment_record(0, af, graph, bf, ms._select_3cut(graph, raw, store.max_fragments))


class HeavyOverlay:
    def __init__(self, store: ms.Heavy3CutMolStore, generation: str | None):
        if generation is None:
            raise ValueError("Persistent heavy rows require a nonempty molstore generation")
        if min(store.max_fragments, store.raw_cap) < 1:
            raise ValueError("Persistent heavy rows require positive fragment limits")
        self.generation = generation
        self.root = store.root / "heavy_3cut_v1"
        self.index = store.root / "index" / (generation.split(".")[0] + ".parquet")
        self.limits = (store.max_fragments, store.raw_cap, store.computed)
        self._check_base()
        self._load_overflow()
        recipe = (
            json.dumps(
                {
                    "generation": generation,
                    "algorithm": _algorithm(),
                    "k": ms.MAX_K,
                    "max_fragments": store.max_fragments,
                    "raw_cap": store.raw_cap,
                    "computed": store.computed,
                    "format": "heavy_3cut_v1",
                    "byteorder": sys.byteorder,
                },
                sort_keys=True,
            )
            + "\n"
        )
        self.digest = hashlib.sha256(recipe.encode()).digest()[:16]
        self.manifest = manifest = self.root / "recipe.json"
        with locked(self.root / "lock"):
            if manifest.exists():
                if manifest.read_text() != recipe:
                    raise ValueError(f"{self.root}: incompatible generation or recipe")
            elif any(p.name not in {"lock", ".recipe.json.tmp"} for p in self.root.iterdir()):
                raise ValueError(f"{self.root}: missing recipe")
            else:
                write_durable(recipe, manifest)
            self._manifest_time = manifest.stat().st_mtime_ns

    def _check_base(self) -> None:
        # generation_of uses the first immutable index part. Stat only that
        # part on the hot path, never glob every append.
        stat = self.index.stat()
        if f"{self.index.stem}.{stat.st_size}.{stat.st_mtime_ns}" != self.generation:
            raise ValueError(f"{self.root}: molstore generation changed")

    def check(self, store) -> None:
        self._check_base()
        if self.manifest.stat().st_mtime_ns != self._manifest_time:
            raise ValueError(f"{self.root}: recipe changed while in use")
        if self.limits != (store.max_fragments, store.raw_cap, store.computed):
            raise ValueError(f"{self.root}: heavy row configuration changed")

    def _load_overflow(self) -> None:
        self._extra_rows = {}
        self._extra = None
        root = self.root.parent / "overflow_k3_v1"
        if self.limits[2] or not root.exists():
            return
        if (root / "base_generation").read_text().strip() != self.generation:
            raise ValueError(f"{root}: incompatible base generation")
        extra = CSRCache(root, None, _OVERFLOW_GROUPS).columns()
        rows = extra["base_row"]
        self._extra_rows = {int(r): i for i, r in enumerate(rows)}
        if len(self._extra_rows) != len(rows):
            raise ValueError(f"{root}: ambiguous depth-three extension")
        self._extra = extra

    def _path(self, row: int) -> Path:
        return self.root / f"{row % 256:02x}" / f"{row}.zst"

    def _header(self, f, row):
        header = f.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError(f"{f.name}: truncated heavy row")
        digest, key, nf, nu, size, crc, check = _HEADER.unpack(header)
        nbytes = _FRAG_BYTES * nf + _FORMULA_BYTES * nu
        if (
            digest != self.digest
            or key != row
            or not 0 < nu <= nf <= self.limits[0]
            or not 0 < size < 2 * nbytes + 512
            or zlib.crc32(header[:-4]) != check
        ):
            raise ValueError(f"{f.name}: invalid heavy row header")
        return nf, nu, size, nbytes, crc

    def sizes(self, row: int) -> tuple[int, int] | None:
        try:
            with self._path(row).open("rb", buffering=0) as f:
                return self._header(f, row)[:2]
        except FileNotFoundError:
            return None

    def _read(self, path, row, af, bd, bf) -> ms.MolRecord | None:
        try:
            with path.open("rb", buffering=0) as f:
                nf, nu, size, nbytes, crc = self._header(f, row)
                payload = f.read(size + 1)
        except FileNotFoundError:
            return None
        if len(payload) != size or zlib.crc32(payload) != crc:
            raise ValueError(f"{path}: invalid heavy row payload")
        data = pa.Codec("zstd").decompress(payload, nbytes, asbytes=True)
        columns = {}
        offset = 0
        for name, dtype, shape, width, frag in _FIELDS:
            count = nf if frag else nu
            arr = np.frombuffer(data, dtype, count * width, offset)
            columns[name] = arr.reshape(count, *shape)
            offset += arr.nbytes
        return ms.MolRecord(0, af, bd, bf, **columns)

    def _write(self, path, row, rec):
        data = b"".join(memoryview(getattr(rec, field[0])) for field in _FIELDS)
        payload = pa.Codec("zstd", compression_level=1).compress(data)
        header = _HEADER.pack(
            self.digest, row, len(rec.frag_lo), len(rec.formulas), len(payload), zlib.crc32(payload), 0
        )
        header = header[:-4] + struct.pack("<I", zlib.crc32(header[:-4]))
        # One reusable scratch file per locked bucket, even if a writer is killed.
        tmp = path.parent / ".pending"
        with tmp.open("wb") as f:
            f.write(header)
            f.write(payload)
        tmp.replace(path)

    def get(self, store, row, af, bd, bf, hy) -> ms.MolRecord:
        path = self._path(row)
        rec = self._read(path, row, af, bd, bf)
        if rec is not None:
            return rec
        with locked(path.parent / "lock"):
            rec = self._read(path, row, af, bd, bf)
            if rec is not None:
                return rec
            index = self._extra_rows.get(row)
            # Stored depth-two formulas use exact H counts. The full layout exposes
            # clipped counts only, so use the same graph path for potentially clipped H.
            if index is None or (hy >= 4).any():
                rec = ms.record_from_graph_3cut_deduped(
                    af,
                    bd,
                    bf,
                    hy,
                    max_fragments=store.max_fragments,
                    raw_cap=store.raw_cap,
                )
            else:
                rec = _from_suffix(store, row, self._extra, index, af, bd, bf, hy)
            self.check(store)
            self._write(path, row, rec)
            return rec
