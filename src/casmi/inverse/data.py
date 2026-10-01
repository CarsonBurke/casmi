"""Fingerprint stores and batches for the inverse model."""

from __future__ import annotations

import multiprocessing as mp
import zlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from casmi.inverse.model import fingerprint
from casmi.spectra import SpectrumStore


def key_hash(key: str) -> int:
    """Stable signed 63-bit hash of a metric key, for in-batch duplicate masking."""
    return (zlib.crc32(key.encode()) << 31) ^ zlib.adler32(key.encode())


def build_fp_store(smiles: list[str], out: Path, workers: int = 20) -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx_parts, val_parts, lens = [], [], []
    with mp.Pool(workers) as pool:
        for i, v in tqdm(pool.imap(fingerprint, smiles, chunksize=256), total=len(smiles), desc=f"fingerprints {out.name}"):
            idx_parts.append(i)
            val_parts.append(v)
            lens.append(len(i))
    np.save(out / "idx.npy", np.concatenate(idx_parts))
    np.save(out / "val.npy", np.concatenate(val_parts))
    np.save(out / "off.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))


class FingerprintStore:
    def __init__(self, path: Path):
        self.idx = np.load(path / "idx.npy", mmap_mode="r")
        self.val = np.load(path / "val.npy", mmap_mode="r")
        self.off = np.load(path / "off.npy")

    def __len__(self) -> int:
        return len(self.off) - 1

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.off[i], self.off[i + 1])
        return self.idx[s], self.val[s]


def collate_fingerprints(fps: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    lens = [len(i) for i, _ in fps]
    return {
        "fp_idx": torch.from_numpy(np.concatenate([i for i, _ in fps]).astype(np.int64)),
        "fp_val": torch.from_numpy(np.concatenate([v for _, v in fps])),
        "fp_off": torch.from_numpy(np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)),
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
