"""Compact training stores of the inverse model, built once per content and read by the device collator.

Everything a training batch reads that does not depend on the sampled batch is computed here once, not per step and
not per run: the spectra's packed peaks and the annotation of every peak against its structure's formula, and each
molecule's fingerprint, graph record and fragments. `casmi.inverse.collate.DeviceCollator` keeps them resident on the
GPU (or the spectrum side in host memory) and assembles each batch there, byte for byte the batch
`casmi.inverse.data.InverseShape.collate` writes.

Two kinds of part, each a directory of arrays keyed by a digest of everything its contents depend on (`SpectrumPart.key`,
`MoleculePart.key`: input files by path, size and mtime, the code computing them, the recipe). Runs that differ in what
the model does with a batch (dropouts, losses, learning rates, seed, epochs) share them all; the spectrum part depends
on the spectrum recipe alone, the structure and formula decoy tables are stored whole, and the decoy tables owned by
structures (hard, foreign, mined, generated) hold the rows of the structures a run trains or ranks them for
(`casmi.inverse.train.store_parts`), so a run with another split or another set of sampled kinds builds those anew:

- spectra: the training store's eligible spectra (`casmi.training.eligible_spectra`'s fields), each its top-`max_peaks`
  peaks in m/z order (`spectrum_peaks`), its base peak, the cross head's queries without peak dropout (`cross_top`) and
  the compact annotation (`ANN_BYTES`) of its precursor and of every peak against its structure's formula;
- molecules: rows of one structure table (`casmi.inverse.train.TABLES`): fingerprints (CSR), graph records
  (`casmi.molgraph`) and fragments (`casmi.inverse.fragments.molecule_fragments`: the low atom-mask word and the cut
  count of each, mass-ascending; the high word only for molecules of more than 64 atoms). Fragment masses are not
  stored: the collator recomputes them on the device in the enumeration's own order (bit-exact).

    uv run python -m casmi.inverse.store --config runs/inverse/<run>/config.json  # build what a run needs
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.cache import CACHE, _fsync_dir, locked
from casmi.inverse.annotate import N_ELEMENTS

FORMAT = 1
STORE_ROOT = CACHE / "inverse_store"
# A compact annotation (`casmi.inverse.annotate`, N_ANN int16 fields) of one query against one formula: the
# subformula's element counts (N_ELEMENTS bytes; every formula count is below 256), matches, ion kind, and the
# error (int16, little-endian). F - f and `matched` follow from the formula and `matches`.
ANN_BYTES = N_ELEMENTS + 4
WIDE_ATOMS = 64  # molecules of more atoms carry a second mask word per fragment


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _stat(path: Path) -> dict:
    s = path.stat()
    return {"path": str(path.resolve()), "size": s.st_size, "mtime_ns": s.st_mtime_ns}


def _source_digest(*objects) -> str:
    """Digest of the source of the functions or modules a part's contents are computed by."""
    return hashlib.sha256("".join(inspect.getsource(o) for o in objects).encode()).hexdigest()


def _chem_digest() -> str:
    """Digest of what the parts read from `casmi.chem`: the element masses and formula parsing (the module whole
    would make every unrelated chem edit rebuild the stores)."""
    from casmi import chem

    values = {"monoisotopic": chem.MONOISOTOPIC, "electron": chem.ELECTRON, "elements": chem.ELEMENTS,
              "patterns": [chem._FORMULA_TOKEN.pattern, chem._FORMULA_CHARGE.pattern]}
    return _digest({"values": values, "code": _source_digest(chem.parse_formula, chem.formula_vector)})


def _workers(parts: list[dict]) -> dict:
    """The pool's CPU seconds and largest worker peak RSS (`casmi.usage.Workers`) from the chunks' readings."""
    from casmi.usage import Workers

    readings = Workers()
    for p in parts:
        readings.add(p.pop("usage"))
    return readings.report()


class _NpyStream:
    """An .npy file written by appending chunks along its first axis, so it is never whole in memory; its header (a
    fixed `HEADER` bytes, format 1.0) is written on close, once the length is known."""

    HEADER = 128

    def __init__(self, path: Path, dtype, tail: tuple = ()):
        self.f = open(path, "wb")  # noqa: SIM115 (closed by close())
        self.f.write(bytes(self.HEADER))
        self.dtype, self.tail, self.n = np.dtype(dtype), tuple(tail), 0

    def append(self, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a, self.dtype)
        assert a.shape[1:] == self.tail, f"chunk of shape {a.shape}, rows of {self.tail}"
        if a.size:
            self.f.write(memoryview(a.reshape(-1).view(np.uint8)))
        self.n += len(a)

    def close(self) -> None:
        header = {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False,
                  "shape": (self.n, *self.tail)}
        body = repr(header).encode("latin1")
        pad = self.HEADER - 10 - len(body) - 1
        assert pad >= 0, "header too long"
        self.f.flush()
        self.f.seek(0)
        self.f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", self.HEADER - 10) + body + b" " * pad + b"\n")
        os.fsync(self.f.fileno())
        self.f.close()


class _PartWriter:
    """A part's arrays written under a temporary name (whole with `save`, or streamed in chunks with `stream`), then
    `commit`ted with its manifest by renaming the directory into place. Used as a context manager under the part's
    lock: the temporary directories of earlier builds of the part (killed ones) are removed first, and this one's
    if the build raises before its commit."""

    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
        self.streams: list[_NpyStream] = []

    def __enter__(self) -> _PartWriter:
        for stale in self.path.parent.glob(f".{self.path.name}.tmp*"):
            shutil.rmtree(stale, ignore_errors=True)
        self.tmp.mkdir(parents=True)
        return self

    def __exit__(self, kind, *_) -> None:
        if kind is not None:
            for out in self.streams:
                out.f.close()
            shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, name: str, a: np.ndarray) -> None:
        with open(self.tmp / f"{name}.npy", "wb") as f:
            np.save(f, a)
            os.fsync(f.fileno())

    def stream(self, name: str, dtype, tail: tuple = ()) -> _NpyStream:
        out = _NpyStream(self.tmp / f"{name}.npy", dtype, tail)
        self.streams.append(out)
        return out

    def commit(self, manifest: dict) -> None:
        for out in self.streams:
            out.close()
        (self.tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
        os.replace(self.tmp, self.path)
        _fsync_dir(self.path.parent)


class _MemorySink:
    """`_PartWriter`'s interface collecting the arrays in memory (`arrays`): parts built in tests."""

    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}
        self.chunks: dict[str, tuple[list, np.dtype, tuple]] = {}

    def save(self, name: str, a: np.ndarray) -> None:
        self.arrays[name] = a

    def stream(self, name: str, dtype, tail: tuple = ()):
        chunks: list = []
        self.chunks[name] = (chunks, np.dtype(dtype), tuple(tail))
        return SimpleNamespace(append=lambda a: chunks.append(np.asarray(a, dtype)))

    def done(self) -> dict[str, np.ndarray]:
        for name, (chunks, dtype, tail) in self.chunks.items():
            self.arrays[name] = np.concatenate(chunks) if chunks else np.zeros((0, *tail), dtype)
        return self.arrays


def _load_part(path: Path) -> dict[str, np.ndarray]:
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(path.glob("*.npy"))}


def _pool(workers: int):
    return mp.get_context("forkserver").Pool(workers)


# ----------------------------------------------------------------------------------------------------- spectra


@dataclass(frozen=True)
class SpectrumRecipe:
    """What a spectrum part's contents depend on beyond the stores: eligibility, the peak cut and the queries."""

    min_peaks: int
    max_abs_ppm: float
    high_res_only: bool
    max_peaks: int
    cross_peaks: int

    def __post_init__(self):
        assert self.max_peaks <= 256 and self.cross_peaks <= self.max_peaks, "peak indices are bytes"

    @classmethod
    def of(cls, cfg) -> SpectrumRecipe:
        return cls(cfg.min_peaks, cfg.max_abs_ppm, cfg.high_res_only, cfg.max_peaks,
                   cfg.model.cross_peaks if cfg.model.cross_layers else 0)


def _ann_compact(ann: np.ndarray) -> np.ndarray:
    """(n, N_ANN) int16 annotations as (n, ANN_BYTES) uint8 records."""
    from casmi.inverse.annotate import A_ERR, A_KIND, A_MATCHES

    assert ((ann[:, :N_ELEMENTS] < 256).all() and (ann[:, A_MATCHES] < 256).all() and (ann[:, A_KIND] < 256).all()), \
        "compact annotations hold formula counts, matches and kinds below 256"
    out = np.zeros((len(ann), ANN_BYTES), np.uint8)
    out[:, :N_ELEMENTS] = ann[:, :N_ELEMENTS]
    out[:, N_ELEMENTS] = ann[:, A_MATCHES]
    out[:, N_ELEMENTS + 1] = ann[:, A_KIND]
    out[:, N_ELEMENTS + 2 :] = ann[:, A_ERR].astype("<i2")[:, None].view(np.uint8).reshape(-1, 2)
    return out


def ann_expand(rec: np.ndarray, formula: np.ndarray) -> np.ndarray:
    """(..., ANN_BYTES) records against `formula` (broadcastable (..., N_ELEMENTS)) as (..., N_ANN) int16: the
    annotation `casmi.inverse.annotate.annotate` writes."""
    from casmi.inverse.annotate import N_ANN

    E = N_ELEMENTS
    rec = np.asarray(rec)
    f = rec[..., :E].astype(np.int16)
    matches = rec[..., E].astype(np.int16)
    matched = matches > 0
    out = np.zeros((*rec.shape[:-1], N_ANN), np.int16)
    out[..., :E] = f
    out[..., E : 2 * E] = np.where(matched[..., None], np.asarray(formula, np.int16) - f, 0)
    out[..., 2 * E] = matched
    out[..., 2 * E + 1] = matches
    out[..., 2 * E + 2] = rec[..., E + 1]
    out[..., 2 * E + 3] = np.ascontiguousarray(rec[..., E + 2 :]).view("<i2")[..., 0]
    return out


def spectrum_arrays(spectra, ids: np.ndarray, formulas: np.ndarray, max_peaks: int, cross_peaks: int) -> dict:
    """Part arrays (`SpectrumPart`, without offsets: `n_peaks`, `q_len`) of spectra `ids` of a SpectrumStore, each
    annotated against its row of `formulas`."""
    from casmi.inverse.annotate import N_ANN, annotate_spectrum, ion_deltas
    from casmi.inverse.data import cross_top

    n_peaks = np.zeros(len(ids), np.int64)
    base = np.zeros(len(ids), np.uint8)
    q_len = np.zeros(len(ids), np.int64)
    mz_parts, int_parts, q_parts, ann_parts = [], [], [], []
    prec = np.zeros((len(ids), ANN_BYTES), np.uint8)
    for k, s in enumerate(np.asarray(ids).tolist()):
        m, i = spectra.peaks(s)
        if len(m) > max_peaks:
            keep = np.sort(np.argpartition(-i, max_peaks)[:max_peaks])
            m, i = m[keep], i[keep]
        # As `casmi.inverse.data.spectrum_peaks`: the base peak is the raw maximum (peak dropout keeps it).
        b = int(np.argmax(i)) if len(m) else 0
        m = np.asarray(m, np.float64)
        inten = (np.sqrt(i / i.max()) if len(m) else np.zeros(0)).astype(np.float32)
        n_peaks[k], base[k] = len(m), b
        mz_parts.append(m)
        int_parts.append(inten)
        if cross_peaks:
            q = cross_top(inten, cross_peaks).astype(np.uint8)
            q_parts.append(q)
            q_len[k] = len(q)
        a = int(spectra.adduct_id[s])
        ann = np.zeros((1 + len(m), N_ANN), np.int16)
        if a >= 0:
            deltas = ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a]))
            f = np.asarray(formulas[k], np.int64)
            assert (f < 256).all(), "compact annotations hold formula counts below 256"
            annotate_spectrum(f, float(spectra.precursor_mz[s]), m, deltas, ann)
        compact = _ann_compact(ann)
        prec[k] = compact[0]
        ann_parts.append(compact[1:])
    cat = lambda parts, dtype, shape=(): np.concatenate(parts) if parts else np.zeros((0, *shape), dtype)  # noqa: E731
    return {"n_peaks": n_peaks, "base": base, "q_len": q_len, "mz": cat(mz_parts, np.float64),
            "inten": cat(int_parts, np.float32), "q_idx": cat(q_parts, np.uint8),
            "ann": cat(ann_parts, np.uint8, (ANN_BYTES,)), "ann_prec": prec}


def write_spectrum_part(sink, chunks, ids: np.ndarray, formulas: np.ndarray) -> list[dict]:
    """A part's arrays written to `sink` (`_PartWriter`, `_MemorySink`) as they come: spectra `ids`, the formulas
    annotated against, and `spectrum_arrays` of consecutive chunks of them (an iterable, consumed once). Only the
    per-spectrum lengths are held whole. Returns the chunks' "usage" readings."""
    sink.save("spec", np.asarray(ids, np.int64))
    sink.save("formula", np.asarray(formulas, np.int16))
    names = {"mz": (np.float64, ()), "inten": (np.float32, ()), "base": (np.uint8, ()), "q_idx": (np.uint8, ()),
             "ann": (np.uint8, (ANN_BYTES,)), "ann_prec": (np.uint8, (ANN_BYTES,))}
    out = {k: sink.stream(k, dtype, tail) for k, (dtype, tail) in names.items()}
    n_peaks, q_len, usage = [], [], []
    for c in chunks:
        for k in names:
            out[k].append(c[k])
        n_peaks.append(c["n_peaks"])
        q_len.append(c["q_len"])
        if "usage" in c:
            usage.append(c["usage"])
    offsets = lambda lengths: np.r_[0, np.cumsum(np.concatenate(lengths) if lengths else [])].astype(np.int64)  # noqa: E731
    sink.save("peak_off", offsets(n_peaks))
    sink.save("q_off", offsets(q_len))
    return usage


def spectrum_part_arrays(chunks: list[dict], ids: np.ndarray, formulas: np.ndarray) -> dict[str, np.ndarray]:
    """`write_spectrum_part` into memory: spectra `ids`, their formulas and their chunks."""
    sink = _MemorySink()
    write_spectrum_part(sink, chunks, ids, formulas)
    return sink.done()


_SPECTRA: dict = {}


def _spectra_chunk(task) -> dict:
    from casmi.spectra import SpectrumStore
    from casmi.usage import process

    ids, formulas, max_peaks, cross_peaks, path = task
    if _SPECTRA.get("path") != path:
        _SPECTRA.update(path=path, store=SpectrumStore(Path(path)))
    return spectrum_arrays(_SPECTRA["store"], ids, formulas, max_peaks, cross_peaks) | {"usage": process()}


class _Part:
    """A part's arrays (memory-mapped when opened from its directory) and manifest."""

    def __init__(self, arrays: dict[str, np.ndarray], manifest: dict, path: Path | None = None):
        self.arrays, self.manifest, self.path = arrays, manifest, path
        for k, v in arrays.items():
            setattr(self, k, v)

    @classmethod
    def open(cls, path: Path):
        return cls(_load_part(path), json.loads((path / "manifest.json").read_text()), path)


class SpectrumPart(_Part):
    """The eligible spectra of a spectrum store under a recipe (module docstring). Arrays, by part row: `spec` (the
    store's spectrum id, ascending), `peak_off`, `mz` (float64), `inten` (float32, sqrt-scaled to max 1), `base` (the
    base peak's index), `q_off`/`q_idx` (cross-head queries without dropout, indices into the spectrum's peaks),
    `ann` (a record per peak against the structure's formula), `ann_prec` (the precursor's) and `formula`
    (the formula annotated against)."""

    @staticmethod
    def key(spectra_path: Path, recipe: SpectrumRecipe, structures: Path) -> str:
        from casmi.inverse import annotate, data
        from casmi.spectra import AdductVocab

        files = [_stat(p) for p in sorted(Path(spectra_path).glob("*")) if p.is_file()]
        # The annotations' ion deltas are computed from each adduct's charge and carrier mass, as parsed at load:
        # digested as values, which covers every function the parse calls.
        adducts = AdductVocab((Path(spectra_path) / "adducts.txt").read_text().split("\n"))
        ions = {"charge": adducts.charge.tolist(), "carrier_mass": adducts.carrier_mass.tolist()}
        return _digest({"format": FORMAT, "spectra": files, "recipe": recipe.__dict__, "structures": _stat(structures),
                        "chem": _chem_digest(), "adducts": ions,
                        "code": _source_digest(annotate, data.cross_top, data.spectrum_peaks, spectrum_arrays,
                                               _ann_compact)})

    @classmethod
    def path_for(cls, key: str) -> Path:
        return STORE_ROOT / f"spectra-{key[:20]}"

    @classmethod
    def build(cls, spectra, formula: np.ndarray, recipe: SpectrumRecipe, structures: Path, workers: int = 4,
              chunk: int = 8192) -> SpectrumPart:
        """The part of `spectra` (a SpectrumStore) under `recipe`, built if missing; `formula` is the structure
        table's (N_ELEMENTS counts by mol id)."""
        from casmi.training import eligible_spectra

        key = cls.key(spectra.path, recipe, structures)
        path = cls.path_for(key)
        with locked(STORE_ROOT / f"{path.name}.lock"):
            if not path.exists():
                ids = np.flatnonzero(eligible_spectra(spectra, None, recipe))
                tasks = [(ids[a : a + chunk], formula[spectra.mol_id[ids[a : a + chunk]]], recipe.max_peaks,
                          recipe.cross_peaks, str(spectra.path)) for a in range(0, len(ids), chunk)]
                with _PartWriter(path) as writer, _pool(workers) as pool:  # chunks written as they come, never all held
                    usage = write_spectrum_part(writer, pool.imap(_spectra_chunk, tasks), ids,
                                                formula[spectra.mol_id[ids]])
                    writer.commit({"key": key, "kind": "spectra", "recipe": recipe.__dict__, "spectra": str(spectra.path),
                                   "rows": len(ids), "workers": _workers([{"usage": u} for u in usage])})
        return cls.open(path)

    @classmethod
    def load(cls, spectra_path: Path, recipe: SpectrumRecipe, structures: Path) -> SpectrumPart:
        path = cls.path_for(cls.key(spectra_path, recipe, structures))
        if not path.exists():
            raise FileNotFoundError(f"{path}: the spectrum part is not built; run python -m casmi.inverse.store")
        return cls.open(path)


# --------------------------------------------------------------------------------------------------- molecules


def molecule_arrays(data: np.ndarray, off: np.ndarray, cuts: int) -> dict[str, np.ndarray]:
    """Per-molecule arrays of gathered graph records (`casmi.molgraph.GraphStore.gather`): record lengths, atoms and
    bonds, and with `cuts` the fragments (`MoleculePart`; lengths, not offsets)."""
    from casmi.inverse.fragments import molecule_fragments

    heads = off[:-1]
    atoms = np.asarray(data[heads], np.int64) if len(heads) else np.zeros(0, np.int64)
    bonds = (np.asarray(data[heads + 1], np.int64) + 256 * np.asarray(data[heads + 2], np.int64)) if len(heads) else atoms
    empty = np.diff(off) == 0
    atoms, bonds = np.where(empty, 0, atoms), np.where(empty, 0, bonds)
    out = {"g_data": np.asarray(data, np.uint8), "g_len": np.diff(off), "atoms": atoms.astype(np.uint8),
           "bonds": bonds.astype(np.uint16)}
    if cuts:
        frag_off, _, frag_cuts, masks = molecule_fragments(data, off, cuts)
        wide = atoms > WIDE_ATOMS
        counts = np.diff(frag_off)
        assert not masks[np.repeat(~wide, counts), 1].any(), "a narrow molecule's fragment has a high mask word"
        out |= {"f_len": counts, "f_cuts": frag_cuts, "f_lo": masks[:, 0].view(np.int64),
                "f_hi": masks[np.repeat(wide, counts), 1].view(np.int64), "f_wide": wide}
    return out


def write_molecule_part(sink, rows: np.ndarray, fp, chunks, cuts: int, fp_chunk: int = 1 << 18) -> list[dict]:
    """A part's arrays written to `sink` (`_PartWriter`, `_MemorySink`) as they come: rows `rows`, their
    fingerprints read from `fp` (a FingerprintStore of the table) a slice of rows at a time, and `molecule_arrays` of
    consecutive chunks of them (an iterable, consumed once). Only the per-molecule lengths are held whole. Returns
    the chunks' "usage" readings."""
    rows = np.asarray(rows, np.int64)
    sink.save("rows", rows)
    fp_idx, fp_val = sink.stream("fp_idx", np.int16), sink.stream("fp_val", np.uint8)
    fp_len = []
    for a in range(0, len(rows), fp_chunk):
        part = fp.take(rows[a : a + fp_chunk])
        assert (np.asarray(part.idx) < 2**15).all()
        fp_idx.append(part.idx)
        fp_val.append(part.val)
        fp_len.append(np.diff(part.off))
    sink.save("fp_off", np.r_[0, np.cumsum(np.concatenate(fp_len) if fp_len else [])].astype(np.int64))
    names = {"g_data": np.uint8, "atoms": np.uint8, "bonds": np.uint16}
    if cuts:
        names |= {"f_cuts": np.uint8, "f_lo": np.int64, "f_hi": np.int64}
    out = {k: sink.stream(k, dtype) for k, dtype in names.items()}
    lengths: dict[str, list] = {"g_len": [], "f_len": [], "f_wide": []}
    usage = []
    for c in chunks:
        for k in names:
            out[k].append(c[k])
        for k in lengths if cuts else ("g_len",):
            lengths[k].append(c[k])
        if "usage" in c:
            usage.append(c["usage"])
    cat = lambda k, dtype: np.concatenate(lengths[k]).astype(dtype) if lengths[k] else np.zeros(0, dtype)  # noqa: E731
    sink.save("g_off", np.r_[0, np.cumsum(cat("g_len", np.int64))].astype(np.int64))
    if cuts:
        f_len, wide = cat("f_len", np.int64), cat("f_wide", bool)
        hi_len = np.where(wide, f_len, 0)
        sink.save("f_off", np.r_[0, np.cumsum(f_len)].astype(np.int64))
        sink.save("f_hi_off", np.where(wide, np.r_[0, np.cumsum(hi_len)][:-1], -1).astype(np.int64))
    return usage


def molecule_part_arrays(rows: np.ndarray, fp, chunks: list[dict], cuts: int) -> dict[str, np.ndarray]:
    """`write_molecule_part` into memory: rows `rows`, their fingerprints from `fp` and their chunks."""
    sink = _MemorySink()
    write_molecule_part(sink, rows, fp, chunks, cuts)
    return sink.done()


_MOLS: dict = {}


def _mol_chunk(task) -> dict:
    from casmi.molgraph import GraphStore, graph_cache
    from casmi.usage import process

    graph_rows, cuts = task
    if "graphs" not in _MOLS:
        _MOLS["graphs"] = GraphStore.cached(graph_cache())
    data, off = _MOLS["graphs"].gather(graph_rows)
    return molecule_arrays(data, off, cuts) | {"usage": process()}


def _cached_molecule_chunks(arrays: dict[str, np.ndarray], rows: np.ndarray, cuts: int, chunk: int):
    """Copy the packed graph and fragment records for a subset of a complete molecule part."""
    def positions(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        offsets = np.cumsum(lengths)
        return np.arange(offsets[-1], dtype=np.int64) + np.repeat(starts - offsets + lengths, lengths)

    for start in range(0, len(rows), chunk):
        selected = rows[start : start + chunk]
        g_start = arrays["g_off"][selected]
        g_len = arrays["g_off"][selected + 1] - g_start
        item = {"g_data": arrays["g_data"][positions(g_start, g_len)], "g_len": g_len,
                "atoms": arrays["atoms"][selected], "bonds": arrays["bonds"][selected]}
        if cuts:
            f_start = arrays["f_off"][selected]
            f_len = arrays["f_off"][selected + 1] - f_start
            f_hi = arrays["f_hi_off"][selected]
            wide = f_hi >= 0
            idx = positions(f_start, f_len)
            item.update(f_len=f_len, f_cuts=arrays["f_cuts"][idx], f_lo=arrays["f_lo"][idx],
                        f_hi=arrays["f_hi"][positions(f_hi, np.where(wide, f_len, 0))], f_wide=wide)
        yield item


class MoleculePart(_Part):
    """Rows `rows` of one structure table (module docstring). Arrays, by part row: `rows` (the table rows),
    `fp_off`/`fp_idx`/`fp_val` (fingerprints, CSR), `g_off`/`g_data` (graph records), and with fragments `f_off`,
    `f_cuts`, `f_lo` (the low mask word, int64 bits) and `f_hi_off` (each molecule's first entry in `f_hi`, its
    fragments' high mask words, -1 for molecules of at most 64 atoms), `atoms`/`bonds` per molecule."""

    @staticmethod
    def key(source: int, rows: np.ndarray, cuts: int) -> str:
        from casmi.inverse import fragments, train
        from casmi.molgraph import graph_cache

        cache = graph_cache()
        fp = Path(train.ROOT / train.FP_STORES[source])
        return _digest({"format": FORMAT, "table": _stat(train.ROOT / train.TABLES[source]),
                        "fp": [_stat(fp / f"{n}.npy") for n in ("idx", "val", "off")],
                        "graphs": [cache.root.name, cache.generation()], "cuts": cuts,
                        "rows": hashlib.sha256(np.ascontiguousarray(rows, np.int64).tobytes()).hexdigest(),
                        "chem": _chem_digest(),
                        "code": _source_digest(fragments, molecule_arrays, write_molecule_part)})

    @classmethod
    def path_for(cls, source: int, key: str) -> Path:
        return STORE_ROOT / f"mols{source}-{key[:20]}"

    @classmethod
    def build(cls, source: int, rows: np.ndarray, graph_rows: np.ndarray, cuts: int, workers: int = 4,
              chunk: int = 32768) -> MoleculePart:
        """Rows `rows` (ascending) of table `source`, whose graph-cache rows are `graph_rows` (per table row)."""
        from casmi.inverse import train
        from casmi.inverse.data import FingerprintStore

        rows = np.asarray(rows, np.int64)
        assert (np.diff(rows) > 0).all(), "part rows are ascending and distinct"
        key = cls.key(source, rows, cuts)
        path = cls.path_for(source, key)
        with locked(STORE_ROOT / f"{path.name}.lock"):
            if not path.exists():
                fp = FingerprintStore.load(train.ROOT / train.FP_STORES[source])
                tasks = [(graph_rows[rows[a : a + chunk]], cuts) for a in range(0, len(rows), chunk)]
                # Formula decoys already have a whole-table part. A sampled view copies its records without
                # re-running fragment enumeration for those same structures.
                full = (cls.path_for(source, cls.key(source, np.arange(len(graph_rows)), cuts))
                        if source == train.DECOY and len(rows) < len(graph_rows) else None)
                with _PartWriter(path) as writer:
                    if full is not None and full.exists():
                        chunks = _cached_molecule_chunks(cls.open(full).arrays, rows, cuts, chunk)
                        usage = write_molecule_part(writer, rows, fp, chunks, cuts, fp_chunk=chunk)
                    else:
                        with _pool(workers) as pool:  # chunks written as they come, never all held
                            usage = write_molecule_part(writer, rows, fp, pool.imap(_mol_chunk, tasks), cuts,
                                                        fp_chunk=chunk)
                    writer.commit({"key": key, "kind": "molecules", "source": source, "rows": len(rows), "cuts": cuts,
                                   "workers": _workers([{"usage": u} for u in usage])})
        return cls.open(path)

    @classmethod
    def load(cls, source: int, rows: np.ndarray, cuts: int) -> MoleculePart:
        path = cls.path_for(source, cls.key(source, rows, cuts))
        if not path.exists():
            raise FileNotFoundError(f"{path}: the molecule part is not built; run python -m casmi.inverse.store")
        return cls.open(path)


def main(argv: list[str] | None = None) -> None:
    """Builds the parts a training config reads (`casmi.inverse.train.store_parts`), on the CPU."""
    from casmi.inverse import train
    from casmi.spectra import SpectrumStore
    from casmi.usage import Scope

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--config", required=True, help="a training config (json), as casmi.inverse.train reads it")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, as casmi.inverse.train takes them")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    cfg, _ = train.run_config(["--config", a.config, "--set", *a.set])
    with Scope() as scope:
        spectra = SpectrumStore()
        mols, pop = train.populations(cfg, spectra)
        spectrum, molecules = train.store_parts(cfg, spectra, mols, pop, build=True, workers=a.workers)
    parts = [spectrum, *molecules.values()]
    print(json.dumps({"parts": {str(x.path): {k: x.manifest.get(k) for k in ("kind", "rows", "workers")}
                                | {"bytes": sum(f.stat().st_size for f in x.path.glob("*.npy"))} for x in parts},
                      "scope": scope.report()}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
