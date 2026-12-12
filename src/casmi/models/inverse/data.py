from __future__ import annotations

import multiprocessing as mp
import zlib
from dataclasses import InitVar, asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from numba import njit
from tqdm import tqdm

from casmi.nn.batchbuf import Fields, Layout, layout, views
from casmi.core.cache import FingerprintCache
from casmi.models.inverse.annotate import N_ANN, N_ELEMENTS, annotate_spectrum, ion_deltas
from casmi.models.inverse.atom_masks import ATOM_MASK_BYTES, pack_atom_masks
from casmi.models.inverse.fingerprint import (  # noqa: F401
    FP_MORGAN,
    FP_MORGAN_RADIUS,
    FP_PAIR,
    FP_TORSION,
    _fp_chunk,
    fingerprint,
    fp_cache,
)
from casmi.models.inverse.fragments import (
    N_FRAGMENT_STATS,
    alternatives,
    match_fragments,
    molecule_fragments,
)
from casmi.models.inverse.model import TOWER_TOKENS
from casmi.core.molgraph import MAX_ATOMS, GraphStore, graph_fields, pack_graphs, reset_graphs
from casmi.core.spectra import SpectrumStore


def key_hash(key: str) -> int:
    return (zlib.crc32(key.encode()) << 31) ^ zlib.adler32(key.encode())


def build_fp_store(smiles: list[str], out: Path, workers: int = 20, chunk: int = 4096) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chunks = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    idx_parts, val_parts, len_parts = [], [], []
    with mp.get_context("forkserver").Pool(workers) as pool:
        for i, v, n in tqdm(pool.imap(_fp_chunk, chunks), total=len(chunks), desc=f"fingerprints {out.name}"):
            idx_parts.append(i)
            val_parts.append(v)
            len_parts.append(n)
    lens = np.concatenate(len_parts) if len_parts else np.zeros(0, np.int64)
    np.save(out / "idx.npy", np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.uint16))
    np.save(out / "val.npy", np.concatenate(val_parts) if val_parts else np.zeros(0, np.uint8))
    np.save(out / "off.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))


@dataclass
class FingerprintRows:
    idx: np.ndarray
    val: np.ndarray
    row: np.ndarray
    n: int

    @classmethod
    def from_lengths(cls, idx: np.ndarray, val: np.ndarray, lens: np.ndarray) -> FingerprintRows:
        return cls(np.asarray(idx, np.int64), np.asarray(val, np.uint8), np.repeat(np.arange(len(lens)), lens), len(lens))

    @classmethod
    def concat(cls, *parts: FingerprintRows) -> FingerprintRows:
        base = np.cumsum([0] + [p.n for p in parts[:-1]])
        return cls(np.concatenate([p.idx for p in parts]), np.concatenate([p.val for p in parts]),
                   np.concatenate([p.row + b for p, b in zip(parts, base, strict=True)]), sum(p.n for p in parts))

    def to(self, device) -> dict[str, torch.Tensor]:
        return {"fp_idx": torch.from_numpy(self.idx).to(device, non_blocking=True),
                "fp_val": torch.from_numpy(self.val).to(device, non_blocking=True),
                "fp_row": torch.from_numpy(self.row).to(device, non_blocking=True), "fp_n": self.n}


class FingerprintStore:
    def __init__(self, idx: np.ndarray, val: np.ndarray, off: np.ndarray):
        self.idx, self.val, self.off = idx, val, off

    @classmethod
    def load(cls, path: Path) -> FingerprintStore:
        return cls(np.load(path / "idx.npy", mmap_mode="r"), np.load(path / "val.npy", mmap_mode="r"),
                   np.load(path / "off.npy"))

    @classmethod
    def cached(cls, cache: FingerprintCache) -> FingerprintStore:
        return cls(*cache.arrays())

    def __len__(self) -> int:
        return len(self.off) - 1

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.off[i], self.off[i + 1])
        return self.idx[s], self.val[s]

    def lengths(self, rows: np.ndarray) -> np.ndarray:
        return self.off[rows + 1] - self.off[rows]

    def take(self, rows: np.ndarray) -> FingerprintStore:
        starts = self.off[rows]
        lens = self.off[rows + 1] - starts
        off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        pos = np.arange(int(off[-1]), dtype=np.int64) + np.repeat(starts - off[:-1], lens)
        return FingerprintStore(np.asarray(self.idx[pos]), None if self.val is None else np.asarray(self.val[pos]), off)

    def gather(self, rows: np.ndarray) -> FingerprintRows:
        part = self.take(rows)
        return FingerprintRows.from_lengths(part.idx, part.val, np.diff(part.off))


def collate_fingerprints(fps: list[tuple[np.ndarray, np.ndarray]]) -> FingerprintRows:
    return FingerprintRows.from_lengths(np.concatenate([i for i, _ in fps]), np.concatenate([v for _, v in fps]),
                                        np.array([len(i) for i, _ in fps], np.int64))


@njit(cache=True, nogil=True)
def pack_first_fit(sizes: np.ndarray, row_len: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(sizes)
    row = np.full(n, -1, np.int64)
    off = np.zeros(n, np.int64)
    fill = np.zeros(rows, np.int64)
    for i in np.argsort(-sizes, kind="mergesort"):
        for r in range(rows):
            if fill[r] + sizes[i] <= row_len:
                row[i], off[i] = r, fill[r]
                fill[r] += sizes[i]
                break
    return row, off


def spectrum_sizes(spectra: SpectrumStore, spec_ids: np.ndarray, max_peaks: int,
                   drop: np.ndarray | None = None) -> np.ndarray:
    if drop is None:
        return 1 + np.minimum(np.diff(spectra.peak_off)[spec_ids], max_peaks)
    return np.array([1 + len(spectrum_peaks(spectra, int(s), max_peaks, d)[0]) for s, d in zip(spec_ids, drop, strict=True)])


def spectrum_peaks(spectra: SpectrumStore, s: int, max_peaks: int,
                   drop: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    m, i = spectra.peaks(s)
    if len(m) > max_peaks:
        keep = np.sort(np.argpartition(-i, max_peaks)[:max_peaks])
        m, i = m[keep], i[keep]
    if drop is not None and len(m):
        keep = ~drop[: len(m)]
        keep[np.argmax(i)] = True
        m, i = m[keep], i[keep]
    return np.asarray(m, np.float64), (np.sqrt(i / i.max()) if len(m) else np.zeros(0)).astype(np.float32)


def pack_spectra(spectra: SpectrumStore, spec_ids: list[int], max_peaks: int, row_len: int,
                 rows: int | None = None, drop: np.ndarray | None = None) -> dict[str, np.ndarray]:
    assert len(spec_ids) <= np.iinfo(np.int16).max, "tok_spec is int16"
    peaks = [spectrum_peaks(spectra, s, max_peaks, None if drop is None else drop[k]) for k, s in enumerate(spec_ids)]
    sizes = np.array([1 + len(m) for m, _ in peaks], np.int64)
    assert (sizes <= row_len).all(), "row_len must hold a spectrum with max_peaks peaks"
    row, off = pack_first_fit(sizes, row_len, len(sizes) if rows is None else rows)
    if rows is None:
        rows = int(row.max()) + 1 if len(row) else 0
    out = {"tok_mz": np.zeros((rows, row_len), np.float64), "tok_int": np.zeros((rows, row_len), np.float32),
           "tok_spec": np.full((rows, row_len), -1, np.int16), "tok_cond": np.zeros((rows, row_len), bool),
           "spec_tok": np.zeros(len(spec_ids), np.int32), "spec_valid": row >= 0}
    for k, ((m, i), r, o) in enumerate(zip(peaks, row.tolist(), off.tolist(), strict=True)):
        if r < 0:
            continue
        out["tok_spec"][r, o : o + 1 + len(m)] = k
        out["tok_cond"][r, o] = True
        out["tok_mz"][r, o + 1 : o + 1 + len(m)] = m
        out["tok_int"][r, o + 1 : o + 1 + len(m)] = i
        out["spec_tok"][k] = r * row_len + o
    ids = np.asarray(spec_ids, np.int64)
    out |= {
        "precursor_mz": spectra.precursor_mz[ids].astype(np.float64),
        "adduct_id": spectra.adduct_id[ids].astype(np.int32),
        "domain_id": spectra.domain_id[ids].astype(np.int32),
        "lib_id": spectra.lib_id[ids].astype(np.int32),
        "ce": spectra.ce[ids].astype(np.float32),
    }
    return out


def collate_spectra(spectra: SpectrumStore, spec_ids: list[int], max_peaks: int, row_len: int) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in pack_spectra(spectra, spec_ids, max_peaks, row_len).items()}


def cross_top(intensity: np.ndarray, k: int) -> np.ndarray:
    if len(intensity) <= k:
        return np.arange(len(intensity))
    return np.sort(np.argpartition(-intensity, k)[:k])


@dataclass
class MolBatch:
    fps: FingerprintRows
    slots: np.ndarray
    hash: np.ndarray | None = None
    graphs: GraphStore | None = None
    graph_rows: np.ndarray | None = None


@njit(cache=True, nogil=True)
def _scatter_fragment_atoms(pair: np.ndarray, masks: np.ndarray, out: np.ndarray) -> None:
    for i in range(len(pair)):
        for query in range(masks.shape[1]):
            for group in range(masks.shape[2]):
                word = masks[i, query, group]
                atom = group * 64
                while word:
                    if word & np.uint64(1):
                        out[pair[i], query, atom] = True
                    word >>= np.uint64(1)
                    atom += 1


@dataclass(frozen=True)
class InverseShape:
    spectra: int
    rows: int
    row_len: int
    peaks: int
    mols: int
    entries: int
    ce_values: int
    graph_rows: int = 0
    graph_row_len: int = 136
    cross_peaks: int = 0
    fragment_cuts: int = 0
    fragment_alternatives: int = 0
    pairs: int = 0
    cross_only: bool = False
    formula_metadata: InitVar[bool] = False

    def __post_init__(self, formula_metadata: bool):
        object.__setattr__(self, "_formula_metadata", bool(formula_metadata))

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self.record() == other.record()

    def __hash__(self):
        return hash(tuple(self.record().items()))

    def record(self) -> dict:
        value = asdict(self)
        for name in ("pairs", "cross_only"):
            if not value[name]:
                del value[name]
        if self._formula_metadata:
            value["formula_metadata"] = True
        return value

    def fields(self) -> Fields:
        S, R, L, M, N = self.spectra, self.rows, self.row_len, self.mols, self.entries
        fields = {
            "tok_mz": (np.float64, (R, L)),
            "tok_int": (np.float32, (R, L)),
            "tok_spec": (np.int16, (R, L)),
            "tok_cond": (np.bool_, (R, L)),
            "spec_tok": (np.int32, (S,)),
            "spec_valid": (np.bool_, (S,)),
            "precursor_mz": (np.float64, (S,)),
            "adduct_id": (np.int32, (S,)),
            "domain_id": (np.int32, (S,)),
            "lib_id": (np.int32, (S,)),
            "ce": (np.float32, (S, self.ce_values)),
            "target_hash": (np.int64, (S,)),
            "fp_idx": (np.int16, (N,)),
            "fp_val": (np.uint8, (N,)),
            "fp_row": (np.int16, (N,)),
            "mol_hash": (np.int64, (M,)),
            "mol_valid": (np.bool_, (M,)),
        }
        if self.cross_only:
            fields["mol_cross_only"] = (np.bool_, (M,))
        if self.pairs:
            fields |= {"pair_mol": (np.int16, (S, self.pairs)), "pair_pos": (np.int16, (S,))}
        if self._formula_metadata:
            fields["mol_formula"] = (np.int16, (M, N_ELEMENTS))
        if self.graph_rows:
            fields |= graph_fields(self.graph_rows, self.graph_row_len, M, TOWER_TOKENS)
        if self.cross_peaks:
            fields |= {
                "x_tok": (np.int32, (S, 1 + self.cross_peaks)),
                "x_len": (np.int16, (S,)),
                "x_ann": (np.int16, (S, self.slots_per_spectrum, 1 + self.cross_peaks, N_ANN)),
            }
        if self.fragment_cuts:
            assert self.cross_peaks and self.graph_rows, "fragment evidence is for the cross head on the graph tower"
            fields |= {
                "x_frag": (np.uint8, (S, self.slots_per_spectrum, 1 + self.cross_peaks)),
                "x_fatoms": (np.bool_, (S, self.slots_per_spectrum, 1 + self.cross_peaks, MAX_ATOMS)),
                "x_fstat": (np.float32, (S, self.slots_per_spectrum, 1 + self.cross_peaks, N_FRAGMENT_STATS)),
            }
        if self.fragment_alternatives:
            assert self.fragment_cuts and self.fragment_alternatives >= self.cross_peaks + 1
            A, C = self.fragment_alternatives, self.slots_per_spectrum
            fields |= {"x_alt_query": (np.int16, (S, C, A)),
                       "x_alt_code": (np.uint8, (S, C, A)),
                       "x_alt_error": (np.float32, (S, C, A)),
                       "x_alt_mask": (np.uint8, (S, C, A, ATOM_MASK_BYTES)),
                       "x_alt_count": (np.int32, (S, C, 1 + self.cross_peaks))}
        return fields

    @property
    def slots_per_spectrum(self) -> int:
        return self.pairs or (self.mols - 1) // self.spectra

    @property
    def max_units(self) -> int:
        return min(self.spectra, (self.mols - 1) // self.slots_per_spectrum)

    def layout(self) -> tuple[Layout, int]:
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def collate(self, spectra: SpectrumStore, spec_ids: list[int], mols: MolBatch | None,
                target_hash: np.ndarray | None = None, drop: np.ndarray | None = None,
                formulas: np.ndarray | None = None, pair_mol: np.ndarray | None = None,
                pair_pos: np.ndarray | None = None, cross_only: np.ndarray | None = None,
                out: np.ndarray | None = None) -> tuple[torch.Tensor, int]:
        if out is None:
            buf = empty_batch(self).copy()
        else:
            buf = out
            np.copyto(buf, empty_batch(self))
        v = self.views(buf)
        n = len(spec_ids)
        assert n <= self.spectra
        if n:
            for k, a in pack_spectra(spectra, spec_ids, self.peaks, self.row_len, self.rows, drop).items():
                if k.startswith("tok_"):
                    v[k][:] = a
                else:
                    v[k][:n] = a
            if target_hash is not None:
                v["target_hash"][:n] = target_hash
        dropped = 0
        if mols is not None:
            fps, slots = mols.fps, np.asarray(mols.slots, np.int64)
            assert len(slots) == fps.n and (slots < self.mols - 1).all() and len(fps.idx) <= self.entries, \
                "molecules exceed the batch shape"
            e = len(fps.idx)
            v["fp_idx"][:e] = fps.idx
            v["fp_val"][:e] = fps.val
            v["fp_row"][:e] = slots[fps.row]
            v["mol_valid"][slots] = True
            if mols.hash is not None:
                v["mol_hash"][slots] = mols.hash
            if self.graph_rows:
                fit = pack_graphs(mols.graphs, mols.graph_rows, slots, v, pack_first_fit)
                v["mol_valid"][slots[~fit]] = False
                dropped = int((~fit).sum())
        if cross_only is not None:
            assert self.cross_only, "cross-only negatives need a shape with `cross_only`"
            v["mol_cross_only"][cross_only] = True
        if self.pairs:
            C = self.pairs
            if pair_mol is None:
                pair_mol = np.full((n, C), -1, np.int64)
                if mols is not None:
                    slots = np.asarray(mols.slots, np.int64)
                    pair_mol.reshape(-1)[slots] = slots
            assert pair_mol.shape == (n, C) and (pair_mol < self.mols - 1).all()
            v["pair_mol"][:] = self.mols - 1
            v["pair_mol"][:n] = np.where(pair_mol >= 0, pair_mol, self.mols - 1)
            if pair_pos is not None:
                v["pair_pos"][:n] = pair_pos
        if self._formula_metadata:
            if formulas is None or formulas.shape != (n, self.slots_per_spectrum, N_ELEMENTS):
                raise ValueError("enabled formula metadata needs exact (spectra, slots, elements) counts")
            v["mol_formula"][: n * self.slots_per_spectrum] = formulas.reshape(-1, N_ELEMENTS)
        if self.cross_peaks:
            query_mz, deltas = self._cross_queries(v, spectra, spec_ids, formulas)
            if self.fragment_cuts and mols is not None:
                self._fragments(v, mols, query_mz, deltas, pair_mol if self.pairs else None)
        return torch.from_numpy(buf), dropped

    def _cross_queries(self, v: dict, spectra: SpectrumStore, spec_ids: list[int],
                       formulas: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        v["x_len"][:] = 1
        query_mz = np.zeros((self.spectra, 1 + self.cross_peaks))
        all_deltas = np.full((self.spectra, 2), np.nan)
        L = self.row_len
        for k, s in enumerate(spec_ids):
            if not v["spec_valid"][k]:
                continue
            t = int(v["spec_tok"][k])
            r, o = divmod(t, L)
            n = int((v["tok_spec"][r] == k).sum()) - 1
            top = cross_top(v["tok_int"][r, o + 1 : o + 1 + n], self.cross_peaks)
            q = len(top)
            v["x_tok"][k, 0] = t
            v["x_tok"][k, 1 : 1 + q] = t + 1 + top
            v["x_tok"][k, 1 + q :] = t
            v["x_len"][k] = 1 + q
            if formulas is None:
                continue
            a = int(spectra.adduct_id[s])
            assert a >= 0, "spectra of unknown adducts cannot be annotated"
            deltas = ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a]))
            mz, prec = v["tok_mz"][r, o + 1 + top], float(spectra.precursor_mz[s])
            query_mz[k, 0], query_mz[k, 1 : 1 + q], all_deltas[k] = prec, mz, deltas
            counts = np.asarray(formulas[k], np.int64)
            if len(counts) and np.all(counts == counts[0]):
                ann = np.zeros((1 + q, N_ANN), np.int16)
                annotate_spectrum(counts[0], prec, mz, deltas, ann)
                v["x_ann"][k, :, : 1 + q] = ann
                continue
            uniq, slot_of = np.unique(counts, axis=0, return_inverse=True)
            for u, formula in enumerate(uniq):
                ann = np.zeros((1 + q, N_ANN), np.int16)
                annotate_spectrum(formula, prec, mz, deltas, ann)
                v["x_ann"][k, slot_of.ravel() == u, : 1 + q] = ann
        return query_mz, all_deltas

    def _fragments(self, v: dict, mols: MolBatch, query_mz: np.ndarray, deltas: np.ndarray,
                   pair_mol: np.ndarray | None = None) -> None:
        data, off = mols.graphs.gather(mols.graph_rows)
        frag_off, masses, cuts, masks = molecule_fragments(data, off, self.fragment_cuts)
        C, Lq = self.slots_per_spectrum, 1 + self.cross_peaks
        slots = np.asarray(mols.slots, np.int64)
        if pair_mol is None:
            pair, pair_molecule = slots, np.arange(len(slots))
        else:
            position = np.full(self.mols, -1, np.int64)
            position[slots] = np.arange(len(slots))
            pair = np.flatnonzero(pair_mol.reshape(-1) >= 0)
            pair_molecule = position[pair_mol.reshape(-1)[pair]]
            keep = pair_molecule >= 0
            pair, pair_molecule = pair[keep], pair_molecule[keep]
        code = np.zeros((len(pair), Lq), np.uint8)
        mask = np.zeros((len(pair), Lq, 2), np.uint64)
        stat = np.zeros((len(pair), Lq, N_FRAGMENT_STATS), np.float32)
        n_mz = np.where(np.isnan(deltas[:, 0]), 0, v["x_len"]).astype(np.int64)
        match_fragments(frag_off, masses, cuts, masks, pair_molecule, pair // C, query_mz, n_mz, deltas, code,
                        mask, stat)
        v["x_frag"].reshape(-1, Lq)[pair] = code
        _scatter_fragment_atoms(pair, mask, v["x_fatoms"].reshape(-1, Lq, MAX_ATOMS))
        v["x_fstat"].reshape(-1, Lq, N_FRAGMENT_STATS)[pair] = stat
        if self.fragment_alternatives:
            alt = alternatives((frag_off, masses, cuts, masks), pair_molecule, pair // C,
                               query_mz, n_mz, deltas, self.fragment_alternatives)
            alt["mask"] = pack_atom_masks(alt["mask"])
            for name, values in alt.items():
                v[f"x_alt_{name}"].reshape((-1, *values.shape[1:]))[pair] = values

if __name__ == "__main__":
    import polars as pl

    root = Path(__file__).resolve().parents[4]
    smiles = pl.read_parquet(root / "data/corpus/structures.parquet", columns=["smiles"])["smiles"].to_list()
    build_fp_store(smiles, root / "data/corpus/fp")


@lru_cache(maxsize=8)
def empty_batch(shape: InverseShape) -> np.ndarray:
    buf = np.zeros(shape.layout()[1], np.uint8)
    v = shape.views(buf)
    if shape.fragment_alternatives:
        v["x_alt_query"][:] = -1
    v["tok_spec"][:] = -1
    v["fp_row"][:] = shape.mols - 1
    if shape.graph_rows:
        reset_graphs(v, shape.mols - 1)
    buf.flags.writeable = False
    return buf
