"""Fingerprint stores and batches for the inverse model."""

from __future__ import annotations

import multiprocessing as mp
import zlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from casmi.cache import CACHE, FingerprintCache
from casmi.inverse.model import FP_MORGAN, FP_MORGAN_RADIUS, FP_PAIR, FP_TORSION, fingerprint
from casmi.spectra import SpectrumStore


def key_hash(key: str) -> int:
    """Stable signed 63-bit hash of a metric key, for in-batch duplicate masking."""
    return (zlib.crc32(key.encode()) << 31) ^ zlib.adler32(key.encode())


def _fp_chunk(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [fingerprint(x) for x in smiles]
    return (np.concatenate([i for i, _ in parts]), np.concatenate([v for _, v in parts]),
            np.array([len(i) for i, _ in parts], np.int64))


def build_fp_store(smiles: list[str], out: Path, workers: int = 20, chunk: int = 4096) -> None:
    """CSR fingerprint store (idx.npy, val.npy, off.npy), row i = smiles[i]. Workers return whole
    chunks, so the parent holds a few arrays per chunk rather than one per molecule."""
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


def fp_cache() -> FingerprintCache:
    """Candidate fingerprints, cached across runs; the name pins the fingerprint definition (count
    Morgan, atom-pair and topological-torsion generators and their sizes)."""
    return FingerprintCache(CACHE / f"fp_morgan{FP_MORGAN_RADIUS}-{FP_MORGAN}_ap{FP_PAIR}_tt{FP_TORSION}", _fp_chunk)


class FingerprintStore:
    """CSR rows of sparse fingerprints: feature indices `idx`, counts `val`, row offsets `off`."""

    def __init__(self, idx: np.ndarray, val: np.ndarray, off: np.ndarray):
        self.idx, self.val, self.off = idx, val, off

    @classmethod
    def load(cls, path: Path) -> FingerprintStore:
        """A store written by `build_fp_store`."""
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

    def gather(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        """Collated arbitrary rows, vectorised over the CSR arrays."""
        starts = self.off[rows]
        lens = self.off[rows + 1] - starts
        out_off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        pos = np.arange(int(lens.sum()), dtype=np.int64) + np.repeat(starts - out_off, lens)
        return {
            "fp_idx": torch.from_numpy(np.asarray(self.idx[pos], np.int64)),
            "fp_val": torch.from_numpy(np.asarray(self.val[pos])),
            "fp_off": torch.from_numpy(out_off),
        }

    def batch(self, a: int, b: int) -> dict[str, torch.Tensor]:
        """Collated rows [a, b) straight from the CSR arrays (no per-row Python)."""
        lo, hi = self.off[a], self.off[b]
        return {
            "fp_idx": torch.from_numpy(np.asarray(self.idx[lo:hi], np.int64)),
            "fp_val": torch.from_numpy(np.array(self.val[lo:hi])),
            "fp_off": torch.from_numpy(self.off[a:b] - lo),
        }


def collate_fingerprints(fps: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    lens = [len(i) for i, _ in fps]
    return {
        "fp_idx": torch.from_numpy(np.concatenate([i for i, _ in fps]).astype(np.int64)),
        "fp_val": torch.from_numpy(np.concatenate([v for _, v in fps])),
        "fp_off": torch.from_numpy(np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)),
    }


def concat_fingerprints(*parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Collated fingerprint batches (`FingerprintStore.gather`) stacked in order."""
    base = np.cumsum([0] + [len(p["fp_idx"]) for p in parts[:-1]])
    return {
        "fp_idx": torch.cat([p["fp_idx"] for p in parts]),
        "fp_val": torch.cat([p["fp_val"] for p in parts]),
        "fp_off": torch.cat([p["fp_off"] + int(b) for p, b in zip(parts, base, strict=True)]),
    }


def collate_spectra(spectra: SpectrumStore, spec_ids: list[int], max_peaks: int = 128) -> dict[str, torch.Tensor]:
    """Padded top-`max_peaks` peaks (by intensity, sqrt-scaled to max 1) and conditions."""
    S = len(spec_ids)
    mz = np.zeros((S, max_peaks), np.float64)
    it = np.zeros((S, max_peaks), np.float32)
    mask = np.zeros((S, max_peaks), bool)
    for r, s in enumerate(spec_ids):
        m, i = spectra.peaks(s)
        if len(m) > max_peaks:
            keep = np.sort(np.argpartition(-i, max_peaks)[:max_peaks])
            m, i = m[keep], i[keep]
        n = len(m)
        mz[r, :n] = m
        it[r, :n] = np.sqrt(i / i.max()) if n else 0
        mask[r, :n] = True
    ids = np.asarray(spec_ids)
    return {
        "mz": torch.from_numpy(mz),
        "intensity": torch.from_numpy(it),
        "peak_mask": torch.from_numpy(mask),
        "precursor_mz": torch.from_numpy(spectra.precursor_mz[ids].astype(np.float64)),
        "adduct_id": torch.from_numpy(spectra.adduct_id[ids].astype(np.int64)),
        "domain_id": torch.from_numpy(spectra.domain_id[ids].astype(np.int64)),
        "lib_id": torch.from_numpy(spectra.lib_id[ids].astype(np.int64)),
        "ce": torch.from_numpy(spectra.ce[ids]),
    }


if __name__ == "__main__":
    import polars as pl

    root = Path(__file__).resolve().parents[3]
    smiles = pl.read_parquet(root / "data/corpus/structures.parquet", columns=["smiles"])["smiles"].to_list()
    build_fp_store(smiles, root / "data/corpus/fp")
