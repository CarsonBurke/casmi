"""Regenerate the frozen FCP ranking batches (`data/tmp/fcp/batches/`, about 34 GiB) from the protocol's own
inputs and verify every file against the hashes recorded in `batches.json`.

The buffers are a cache of `prepare.py`'s collation: deleting them to free disk is fine, and this rebuilds them
without touching the frozen protocol (`protocol.json`, `batches.json`, the query and candidate tables). A hash
mismatch means the collation code no longer reproduces the protocol byte for byte; the script then stops.

    mlq submit --name fcp-replay --max-parallel-runs 2 --cwd REPO -- .venv/bin/python scripts/fcp/replay_batches.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from torch.utils.data import DataLoader

from casmi.config import apply_overrides
from casmi.forward.data import BatchShape, Collator, item_costs
from casmi.forward.ranking import ROOT, sha256
from casmi.forward.score import PackedItems
from casmi.forward.train import TrainConfig
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore

# prepare.py's worker count. Part order depends on it: a planned batch that overflows yields several parts, and
# the DataLoader interleaves workers' outputs round-robin by yield, so another count reorders the files.
WORKERS = 14


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "data/tmp/fcp/protocol.json")
    args = parser.parse_args()
    manifest = json.loads(args.protocol.read_text())
    inputs = {name: ROOT / entry["path"] for name, entry in manifest["inputs"].items()}
    for name in ("base_config", "dev_queries", "dev_candidates", "batches_index"):
        if sha256(inputs[name]) != manifest["inputs"][name]["sha256"]:
            raise SystemExit(f"frozen input changed: {name}")
    cfg = TrainConfig()
    cfg_dict = json.loads(inputs["base_config"].read_text())
    cfg_dict.pop("shape", None)
    apply_overrides(cfg, cfg_dict)
    index = json.loads(inputs["batches_index"].read_text())
    dev = pl.read_parquet(inputs["dev_queries"])
    candidates = pl.read_parquet(inputs["dev_candidates"])
    store_path = ROOT / manifest["molstore"]
    store = MolStore(store_path)
    stored = pl.read_parquet(store_path / "smiles.parquet")["smiles"].to_list()
    position = dict(zip(stored, range(len(stored)), strict=True))
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    query_spectra = dict(dev.select("qid", "spectra").iter_rows())
    m = np.asarray([position[s] for s in candidates["smiles"]])
    indices = np.flatnonzero(store.status[m] != 2)
    if indices.tolist() != index["candidate_indices"]:
        raise SystemExit("supported candidate set differs from the protocol's")
    items = [(int(m[i]), query_spectra[candidates["qid"][int(i)]]) for i in indices]
    units = [(i, mol, specs[j:j + cfg.spectra_per_mol]) for i, (mol, specs) in enumerate(items)
             for j in range(0, len(specs), cfg.spectra_per_mol)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(mol, specs) for _, mol, specs in units], cfg.max_peaks)
    shape = BatchShape(**index["shape"])
    collator = Collator(spectra, shape, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    loader = DataLoader(PackedItems(store, collator, units, costs), batch_size=None, num_workers=WORKERS)
    records = index["batches"]
    (ROOT / records[0]["buffer"]).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    for record, batch in zip(records, loader, strict=True):
        for name, array in (("buffer", batch["buf"]), ("owner", batch["owner"])):
            path = ROOT / record[name]
            np.save(path, array.numpy())
            if sha256(path) != record[f"{name}_sha256"]:
                path.unlink()
                raise SystemExit(f"{record[name]} does not reproduce the protocol's bytes")
        n += 1
    print(f"replayed and verified {n} batches", flush=True)


if __name__ == "__main__":
    main()
