from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from casmi.core.cache import ROOT, locked
from casmi.models.e2s.kpack import READ_SNAPPED, SIZE_BITS, RaggedShape, canonical, size_class
from casmi.models.omni.contracts import OmniShape

VERSION = 1
DIR = Path(os.environ.get("CASMI_CACHE_ROOT") or ROOT / "data/cache") / "omni_shapes"
FIT_FIELDS = ("eval_pairs", "shape_quantile", "read_shapes", "row_len", "chunk_len", "cands", "query", "emission",
              "count_pairs")
FIXED = frozenset({"row_len", "chunk_len", "cands", "members", "weighted", "raw_peaks", "drop", "lattice_sample",
                   "prior_inputs", "peak_feats"})


def key(cfg) -> dict:
    return {"version": VERSION, **{f: getattr(cfg, f) for f in FIT_FIELDS}}


def merge(a, b):
    if type(a) is not type(b):
        raise TypeError(f"{type(a).__name__} and {type(b).__name__} are no one shape class")
    out = {}
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name in FIXED:
            if x != y:
                raise ValueError(f"shapes of one family differ in {f.name}: {x} and {y}")
            out[f.name] = x
        else:
            out[f.name] = (x or y) if isinstance(x, bool) else max(x, y)
    out["chunks"] = out["rows"] + max(a.chunks - a.rows, b.chunks - b.rows)
    return type(a)(**out)


@dataclass(frozen=True)
class ShapeFamily:
    key: dict
    fitted: OmniShape | None = None
    shape: OmniShape | None = None
    chunks: tuple[int, ...] = ()
    rows: tuple[int, ...] = ()
    hits: int = 0
    count: RaggedShape | None = None

    def shapes(self) -> tuple[OmniShape, ...]:
        return tuple(replace(self.shape, rows=r, chunks=c, atoms=r * self.shape.row_len)
                     for c, r in zip(self.chunks, self.rows, strict=True))

    def assign(self, chunks: np.ndarray, rows: np.ndarray) -> np.ndarray:
        c, r = np.asarray(self.chunks, np.int64), np.asarray(self.rows, np.int64)
        fits = (chunks[:, None] <= c[None]) & (rows[:, None] <= r[None])
        return np.where(fits.any(1), fits.argmax(1), -1)

    def grow_ladder(self, chunks: np.ndarray, rows: np.ndarray) -> ShapeFamily:
        out = self.assign(chunks, rows) < 0
        if not out.any():
            return self
        top_c = max(self.chunks[-1], int(chunks[out].max()))
        top_r = max(self.rows[-1], int(size_class(int(rows[out].max()), SIZE_BITS["rows"])))
        return replace(self, chunks=(*self.chunks[:-1], top_c), rows=(*self.rows[:-1], top_r))

    def rebucket(self, chunks: np.ndarray, rows: np.ndarray, k: int) -> ShapeFamily:
        from casmi.models.e2s.ktrain import bucket_caps

        c = np.r_[np.asarray(chunks, np.int64), np.asarray(self.chunks, np.int64)]
        r = np.r_[np.asarray(rows, np.int64), np.asarray(self.rows, np.int64)]
        caps = bucket_caps(c, k)
        at = np.searchsorted(caps, c)
        tops = [int(size_class(int(r[at == b].max()), SIZE_BITS["rows"])) for b in range(len(caps))]
        return replace(self, chunks=tuple(map(int, caps)), rows=tuple(tops))

    def union(self, other: ShapeFamily) -> ShapeFamily:
        if self.key != other.key:
            raise ValueError("families of other read configs")
        pick = lambda a, b: a if b is None else b if a is None else merge(a, b)  # noqa: E731
        out = replace(self, fitted=pick(self.fitted, other.fitted), shape=pick(self.shape, other.shape),
                      hits=max(self.hits, other.hits), count=pick(self.count, other.count))
        if not other.chunks:
            return out
        if not self.chunks:
            return replace(out, chunks=other.chunks, rows=other.rows)
        if len(self.chunks) == len(other.chunks):
            return replace(out, chunks=tuple(map(max, self.chunks, other.chunks)), rows=tuple(map(max, self.rows, other.rows)))
        return out.grow_ladder(np.array(other.chunks, np.int64), np.array(other.rows, np.int64))

    def to_json(self) -> dict:
        return {"key": self.key, "fitted": asdict(self.fitted) if self.fitted else None,
                "shape": asdict(self.shape) if self.shape else None, "chunks": list(self.chunks),
                "rows": list(self.rows), "hits": self.hits, "count": asdict(self.count) if self.count else None}

    @classmethod
    def from_json(cls, d: dict) -> ShapeFamily:
        return cls(d["key"], OmniShape(**d["fitted"]) if d["fitted"] else None,
                   OmniShape(**d["shape"]) if d["shape"] else None, tuple(d["chunks"]), tuple(d["rows"]), d["hits"],
                   RaggedShape(**d["count"]) if d["count"] else None)


def digest(k: dict) -> str:
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16]


def path(k: dict, root: Path | None = None) -> Path:
    return (root or DIR) / f"{digest(k)}.json"


def _entries(file: Path) -> dict[str, dict]:
    return json.loads(file.read_text())["families"] if file.exists() else {}


def load(cfg, file: Path | None = None) -> ShapeFamily:
    k = key(cfg)
    got = _entries(file or path(k)).get(digest(k))
    if got is None:
        return ShapeFamily(k)
    fam = ShapeFamily.from_json(got)
    if fam.key != k:
        raise ValueError(f"{file}: the entry of {k} holds another key's shapes ({fam.key})")
    return fam


def save(fam: ShapeFamily, file: Path | None = None) -> ShapeFamily:
    file = file or path(fam.key)
    file.parent.mkdir(parents=True, exist_ok=True)
    with locked(file.with_suffix(".lock")):
        entries = _entries(file)
        d = digest(fam.key)
        if d in entries:
            fam = fam.union(ShapeFamily.from_json(entries[d]))
        entries[d] = fam.to_json()
        tmp = file.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({"version": VERSION, "families": entries}, indent=1) + "\n")
        tmp.replace(file)
    return fam


def read_hits(widest: int) -> int:
    return int(size_class(max(int(widest), 1), SIZE_BITS["hits"]))


def fit_count(fam: ShapeFamily, costs, cfg) -> tuple[ShapeFamily, RaggedShape]:
    own = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    sh = own if fam.count is None else merge(fam.count, own)
    rows = int(size_class(sh.rows, SIZE_BITS["rows"]))
    chunks = int(size_class(sh.chunks - sh.rows, SIZE_BITS["chunks"])) + rows
    sh = canonical(replace(sh, rows=rows, chunks=chunks, atoms=rows * sh.row_len), READ_SNAPPED)
    return replace(fam, count=sh), sh
