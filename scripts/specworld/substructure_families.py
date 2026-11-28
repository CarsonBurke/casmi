"""Cache-only Morgan r3 and atom-pair bit roles for the expanded posterior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.chem import MORGAN_BITS
from casmi.inverse.catalogue import STORE_KINDS, open_catalogue, shard_columns
from casmi.inverse.fingerprint import FP_MORGAN, FP_PAIR, fp_cache
from casmi.specworld.data import check_unsealed
from scripts.neuralms.fitdata import open_signed_fit

EXTRA_BITS = FP_MORGAN + FP_PAIR
BITS = MORGAN_BITS + EXTRA_BITS
FORMAT = "casmi-specworld-substructure-families-v1"
CORPUS_FP = Path("data/corpus/fp")
CATALOGUE_ROOT = Path("data/kaggle/casmi-inverse-catalogue-v1")
CATALOGUE_SHA = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
CANDIDATE_L2_SCALE = 16.


def packed_nnz(bits):
    """Count fingerprint presence once per physical drawing."""
    return np.bitwise_count(bits).sum(axis=-1, dtype=np.uint16)


@njit(cache=True)
def pack_presence(index, offset, rows):
    out = np.zeros((len(rows), EXTRA_BITS // 8), np.uint8)
    for i in range(len(rows)):
        row = rows[i]
        for at in range(offset[row], offset[row + 1]):
            bit = int(index[at])
            if bit < EXTRA_BITS:
                out[i, bit // 8] |= np.uint8(1 << (7 - bit % 8))
    return out


def extra_fingerprints(smiles: pl.Series) -> np.ndarray:
    cache = fp_cache()
    ids = (smiles.to_frame("smiles").join(cache.found(smiles), on="smiles", how="left",
                                          validate="m:1", maintain_order="left")["row"])
    if ids.null_count():
        raise ValueError(f"existing inverse cache is missing {ids.null_count()} signed exact drawings")
    idx, _, off = cache.arrays()
    rows = ids.to_numpy()
    if (off[rows] == off[rows + 1]).any():
        raise ValueError("signed inverse row has no cached features")
    return pack_presence(idx, off, rows)


def expanded_fingerprints(smiles, r2_reader):
    return np.concatenate((r2_reader(smiles), extra_fingerprints(smiles)), axis=1)


def build_targets(out):
    from scripts.specworld.substructure_data import STRUCTURES

    fit = open_signed_fit()
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id"])
    physical = corpus["mol_id"].to_numpy()
    ids = fit.members["mol_id"].to_numpy()
    if len(ids) != 240400 or not np.array_equal(physical, np.arange(len(physical))):
        raise ValueError("physical signed owner rows do not address the corpus fingerprint storage")
    idx, off = (np.load(CORPUS_FP / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("idx", "off"))
    if len(off) != len(physical) + 1 or off[-1] != len(idx) or (off[ids] == off[ids + 1]).any():
        raise ValueError("corpus fingerprint cache and signed positive IDs differ")
    bits = pack_presence(idx, off, ids)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "extra-targets.npy", bits, allow_pickle=False)
    meta = {"format": FORMAT, "owners": len(ids), "scan_corpus": fit.binding["corpus"],
            "extra_bits": EXTRA_BITS, "arrays": {k: receipt.file_identity(CORPUS_FP / f"{k}.npy")
                                                  for k in ("off", "idx")},
            "file": receipt.file_digest(out / "extra-targets.npy")}
    (out / "extra.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


class ExtraCatalogue:
    def __init__(self, store):
        self.manifest, _, _, self.ends = open_catalogue(CATALOGUE_ROOT, CATALOGUE_SHA)
        if self.manifest["catalogue_sha256"] != store.meta["database"]["sha256"]:
            raise ValueError("isomer store and inverse catalogue release differ")

    def columns(self, shard):
        spec = self.manifest["shards"][shard]
        return shard_columns(CATALOGUE_ROOT / spec["path"], STORE_KINDS["fp"], spec["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build_targets(check_unsealed(args.out))


def append_targets(bank, meta, directory):
    """Attach the signed 6,144-bit sidecar to the existing resident r2 view."""
    import torch

    proof = json.loads((directory / "extra.json").read_text())
    path = directory / "extra-targets.npy"
    if (proof["format"] != FORMAT or proof["scan_corpus"] != meta["binding"]["corpus"]
            or proof["file"] != receipt.file_digest(path)):
        raise ValueError("extra fingerprint targets differ from signed resident owners")
    extra = np.load(path, mmap_mode="c", allow_pickle=False)
    if extra.shape != (meta["owners"], EXTRA_BITS // 8) or extra.dtype != np.uint8:
        raise ValueError("unexpected extra fingerprint target shape or dtype")
    bank["target"] = torch.cat((bank["target"], torch.from_numpy(extra).to(bank["target"].device)), dim=-1)
    return proof
