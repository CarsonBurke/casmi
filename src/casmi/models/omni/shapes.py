"""omni's fixed shape families: the static shapes a read config's tables are read and counted in, kept across tables
and processes so a new table reuses graphs already compiled and captured instead of fitting (and compiling) its own.

A read fitted to its table alone (`train.QueryLayout._fit` without a family) compiles anew whenever its table's fit
moves, as every new candidate table's does: a rebuilt table, the next beam round, a kaggle call. A `ShapeFamily`
holds what the fit produces, the unit caps the batches are packed under (`fitted`), the canonical shape they are
laid out in (`shape`), its bucket ladder (`chunks`, `rows`: one read graph each), the read's window rows (`hits`)
and the edge count's shape (`count`). A table that fits it reads in its shapes as they are; one that does not grows
it (`grow`), never shrinks it: a unit cap or the canonical shape by elementwise max (canonical sizes stay canonical
under max), the ladder's top bucket by what no bucket holds, so only what the table needs changes and the rest of
the ladder's graphs stay valid. A family is a function of its read config's fitting fields alone (`FIT_FIELDS`, its
`key`): networks of any structure read under it, each compiling its own graphs over the same shapes.

Shapes are padding: a batch's instances read the same in any shape that holds them, so a family's read is the
fitted read's to the precision's rounding (tests/scripts/test_omni_evaluate.py: its shape family section on the host,
test_a_family_reads_as_the_fitted_read on the GPU).

`load` and `save` keep a family in `DIR/<key digest>.json` (`path`) or a file named explicitly (one entry per read
config), merged under a lock with what another process wrote since, so two processes growing one family lose
nothing; a kaggle kernel ships the file with its compile artefacts. A family only grows: one outlier table widens the
shapes every later table of its read config pads to (a padding cost, never a wrong read); delete its file to refit.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from casmi.cache import ROOT, locked
from casmi.e2s.kpack import READ_SNAPPED, SIZE_BITS, RaggedShape, canonical, size_class
from casmi.omni.contracts import OmniShape

VERSION = 1  # bump when what a family's fields mean changes: every family on disk is then refitted
DIR = Path(os.environ.get("CASMI_CACHE_ROOT") or ROOT / "data/cache") / "omni_shapes"
# The read config's fields its fit reads (`train.QueryLayout._fit`, `fit_count`): equal ones fit the same shapes.
FIT_FIELDS = ("eval_pairs", "shape_quantile", "read_shapes", "row_len", "chunk_len", "cands", "query", "emission",
              "count_pairs")
# A shape's fields that are no capacity: equal in every shape of a family, never merged.
FIXED = frozenset({"row_len", "chunk_len", "cands", "members", "weighted", "raw_peaks", "drop", "lattice_sample",
                   "prior_inputs", "peak_feats"})


def key(cfg) -> dict:
    """What a family of `cfg` (an `OConfig`) is a function of."""
    return {"version": VERSION, **{f: getattr(cfg, f) for f in FIT_FIELDS}}


def merge(a, b):
    """The least shape holding both `a` and `b` (one class): each capacity's max, flags or'd; their fixed fields
    (`FIXED`) must agree."""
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
    # Chunks carry a row's padding each (`RaggedShape.from_caps`): the fragment chunks are the larger of the two
    # beside the larger rows, so the merge's fragment room (`RaggedShape.limits`) is at least either's.
    out["chunks"] = out["rows"] + max(a.chunks - a.rows, b.chunks - b.rows)
    return type(a)(**out)


@dataclass(frozen=True)
class ShapeFamily:
    """A read config's shapes (module docstring). `chunks`, `rows`: the ladder's buckets, ascending in chunks; a
    batch reads in the first bucket that holds both its chunks' size class and its token rows (`assign`).
    `fitted` None: no read fitted yet (a family that has only counted); `count` None: none counted yet."""

    key: dict
    fitted: OmniShape | None = None
    shape: OmniShape | None = None
    chunks: tuple[int, ...] = ()
    rows: tuple[int, ...] = ()
    hits: int = 0
    count: RaggedShape | None = None

    def shapes(self) -> tuple[OmniShape, ...]:
        """One read shape a bucket: the canonical shape at the bucket's chunks and token rows."""
        return tuple(replace(self.shape, rows=r, chunks=c, atoms=r * self.shape.row_len)
                     for c, r in zip(self.chunks, self.rows, strict=True))

    def assign(self, chunks: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Per batch (its chunks' size class, its token rows) the first bucket holding it; -1 where none does."""
        c, r = np.asarray(self.chunks, np.int64), np.asarray(self.rows, np.int64)
        fits = (chunks[:, None] <= c[None]) & (rows[:, None] <= r[None])
        return np.where(fits.any(1), fits.argmax(1), -1)

    def grow_ladder(self, chunks: np.ndarray, rows: np.ndarray) -> ShapeFamily:
        """This family with its top bucket grown to hold every batch (chunk classes, rows) no bucket holds."""
        out = self.assign(chunks, rows) < 0
        if not out.any():
            return self
        top_c = max(self.chunks[-1], int(chunks[out].max()))
        top_r = max(self.rows[-1], int(size_class(int(rows[out].max()), SIZE_BITS["rows"])))
        return replace(self, chunks=(*self.chunks[:-1], top_c), rows=(*self.rows[:-1], top_r))

    def rebucket(self, chunks: np.ndarray, rows: np.ndarray, k: int) -> ShapeFamily:
        """This family's ladder refitted to at most `k` buckets (`ktrain.bucket_caps`) over the batches (chunk classes,
        token rows) and its own buckets' points, so a ladder its first table fitted short (a small table: as many
        buckets as it had chunk classes) gains buckets as tables come. Each old bucket's point lands in a new bucket at
        least as large in both, so every batch an old bucket held a new one holds; buckets that move compile anew."""
        from casmi.e2s.ktrain import bucket_caps

        c = np.r_[np.asarray(chunks, np.int64), np.asarray(self.chunks, np.int64)]
        r = np.r_[np.asarray(rows, np.int64), np.asarray(self.rows, np.int64)]
        caps = bucket_caps(c, k)
        at = np.searchsorted(caps, c)
        tops = [int(size_class(int(r[at == b].max()), SIZE_BITS["rows"])) for b in range(len(caps))]
        return replace(self, chunks=tuple(map(int, caps)), rows=tuple(tops))

    def union(self, other: ShapeFamily) -> ShapeFamily:
        """The least family holding both (`save`'s merge with another process's): shapes and count by `merge`, the
        ladder bucket by bucket when both have as many buckets (else this one's, its top grown to the other's)."""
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
    """A key's default file under `root` (default `DIR`, read when called; one family in it; a file named explicitly
    may hold several read configs')."""
    return (root or DIR) / f"{digest(k)}.json"


def _entries(file: Path) -> dict[str, dict]:
    return json.loads(file.read_text())["families"] if file.exists() else {}


def load(cfg, file: Path | None = None) -> ShapeFamily:
    """`cfg`'s family from `file` (default: its `path`), or an empty one when the file holds none of its key: a
    file holds one family per read config (`key`), so the networks of several read configs share one file."""
    k = key(cfg)
    got = _entries(file or path(k)).get(digest(k))
    if got is None:
        return ShapeFamily(k)
    fam = ShapeFamily.from_json(got)
    if fam.key != k:
        raise ValueError(f"{file}: the entry of {k} holds another key's shapes ({fam.key})")
    return fam


def save(fam: ShapeFamily, file: Path | None = None) -> ShapeFamily:
    """`fam` merged with the entry of its key `file` holds now (another process's growth), written atomically with
    the file's other entries kept; returns the merge."""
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
    """The read's window rows for a widest window: its size class, as `gpumatch.RaggedModel` compiles it."""
    return int(size_class(max(int(widest), 1), SIZE_BITS["hits"]))


def fit_count(fam: ShapeFamily, costs, cfg) -> tuple[ShapeFamily, RaggedShape]:
    """The edge count's shape for `costs` (`kpack.Costs`) under `fam`: the count's own fit (`RaggedShape.fit` at
    `count_pairs`, quantile 1) merged into the family's, canonical (its capacities and token rows and chunks in
    their size classes), so tables whose fits differ by a little count in one compiled shape. Returns the family
    with it."""
    own = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    sh = own if fam.count is None else merge(fam.count, own)
    rows = int(size_class(sh.rows, SIZE_BITS["rows"]))
    chunks = int(size_class(sh.chunks - sh.rows, SIZE_BITS["chunks"])) + rows  # chunks carry a row's padding each
    # Every capacity in its size class (`READ_SNAPPED`: fragments, codes and pairs too), so the count shape, and with
    # it the held count's graph (`serve.OmniServer.count_graph`), moves only when a table outgrows a class.
    sh = canonical(replace(sh, rows=rows, chunks=chunks, atoms=rows * sh.row_len), READ_SNAPPED)
    return replace(fam, count=sh), sh
