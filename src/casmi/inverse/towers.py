"""The two towers of a trained inverse model read alone: unit embeddings of spectra by spectrum id and of structures
by mol id (rows of the structure table), collated on the device from the batch stores (`casmi.inverse.store`) the
checkpoint's run reads. One pass each, no candidates, for reads of what an embedding encodes, such as a linear
probe of the spectrum embedding for its source library, beside the physics and the true structure's embedding.

    uv run python -m casmi.inverse.towers CKPT OUT [--spectra ids.npy] [--mols ids.npy]   # GPU (mlq)

writes OUT/spectra.npy (n, d_embed) float32 in the order of --spectra, OUT/mols.npy likewise, and OUT/towers.json
(the checkpoint's digest, counts and timings).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from casmi.cuda_graph import compiled
from casmi.inverse.collate import DeviceBatch, DeviceCollator, MoleculeStore, SpectrumSide
from casmi.inverse.data import InverseShape, pack_first_fit
from casmi.spectra import MAX_CE_VALUES

SPECTRA = 256  # spectra per batch, each in its own token row
MOLS = 1024  # molecules per batch
ENTRIES = 1 << 19  # fingerprint entries per batch


def tower_shape(row_len: int, peaks: int, graph: bool, graph_row_len: int) -> InverseShape:
    """One static shape for both towers' batches: a spectrum per token row (`row_len` holds `peaks` peaks and the
    condition token), MOLS molecule slots and the dummy, as many graph rows; no cross head, no fragments."""
    assert peaks + 1 <= row_len, "a spectrum must fit one token row"
    return InverseShape(spectra=SPECTRA, rows=SPECTRA, row_len=row_len, peaks=peaks, mols=MOLS + 1, entries=ENTRIES,
                        ce_values=MAX_CE_VALUES, graph_rows=MOLS if graph else 0, graph_row_len=graph_row_len)


def molecule_runs(store: MoleculeStore, uid: np.ndarray, shape: InverseShape) -> list[np.ndarray]:
    """Consecutive runs of positions in `uid` (store molecules) that fit one batch of `shape`: at most MOLS
    molecules, `shape.entries` fingerprint entries and, for the graph tower, its graph rows."""
    fp_len = store.fp_off[uid + 1] - store.fp_off[uid]
    out, a = [], 0
    while a < len(uid):
        b = min(a + MOLS, len(uid))
        while True:
            ok = fp_len[a:b].sum() <= shape.entries
            if ok and shape.graph_rows:
                ok = bool((pack_first_fit(1 + store.atoms[uid[a:b]], shape.graph_row_len, shape.graph_rows)[0] >= 0)
                          .all())
            if ok:
                break
            if b == a + 1:
                raise ValueError(f"molecule {uid[a]} does not fit the tower shape")
            b = a + (b - a) * 7 // 8
        out.append(np.arange(a, b))
        a = b
    return out


def _read(collator: DeviceCollator, batch: DeviceBatch, tower: Callable, take: int) -> torch.Tensor:
    """`tower` over a collated batch's views, its first `take` rows as float32; the batch's buffer freed after."""
    stream = torch.cuda.current_stream() if batch.ready is not None else None
    if stream is not None:
        stream.wait_event(batch.ready)
    out = tower(collator.shape.views(batch.buf))[:take].float()
    if stream is not None:
        batch.free.record(stream)
    return out


@torch.no_grad()
def spectrum_embeddings(collator: DeviceCollator, tower: Callable, spec_ids: np.ndarray) -> torch.Tensor:
    """(n, d) embeddings of `spec_ids` by `tower` (the spectrum encoder), SPECTRA per batch."""
    outs = []
    collator.read_ahead(spec_ids[:SPECTRA])
    for a in range(0, len(spec_ids), SPECTRA):
        ids = spec_ids[a : a + SPECTRA]
        collator.read_ahead(spec_ids[a + SPECTRA : a + 2 * SPECTRA])  # the next batch's, while this one is read
        batch, _ = collator.collate(ids)
        outs.append(_read(collator, batch, tower, len(ids)))
    return torch.cat(outs) if outs else torch.zeros((0, 0))


@torch.no_grad()
def molecule_embeddings(collator: DeviceCollator, tower: Callable, source: int, rows: np.ndarray) -> torch.Tensor:
    """(n, d) embeddings of molecules `rows` of table `source` by `tower` (InverseModel.molecules' embeddings)."""
    store = collator.mols
    uid = store.ids(np.full(len(rows), source), rows)
    outs = []
    for run in molecule_runs(store, uid, collator.shape):
        batch, dropped = collator.collate(np.zeros(0, np.int64), (np.full(len(run), source), rows[run],
                                                                  np.arange(len(run))))
        assert dropped == 0, "molecule_runs packs every graph"
        outs.append(_read(collator, batch, tower, len(run)))
    return torch.cat(outs) if outs else torch.zeros((0, 0))


def embed(ckpt: Path, spec_ids: np.ndarray | None, mol_ids: np.ndarray | None, device: torch.device) -> dict:
    """The checkpoint's embeddings of `spec_ids` and of structure-table rows `mol_ids` (either may be None), with
    both towers compiled for one static shape and run in bf16 autocast, as training evaluates them; spectra
    conditioned as scoring conditions them (`casmi.inverse.score.load_inverse`)."""
    from casmi.config import apply_overrides
    from casmi.inverse.score import load_inverse
    from casmi.inverse.train import OWNER, InverseTrainConfig, populations, store_parts
    from casmi.spectra import SpectrumStore

    model, config = load_inverse(ckpt, device)
    cfg = InverseTrainConfig()
    apply_overrides(cfg, config)
    spectra = SpectrumStore()
    mols, pop = populations(cfg, spectra)
    spectrum_part, molecule_parts = store_parts(cfg, spectra, mols, pop)
    side = SpectrumSide(spectrum_part, len(spectra.precursor_mz), device, on_host=True)
    store = None
    if mol_ids is not None:  # the structures alone: the other tables' parts stay on disk
        store = MoleculeStore({OWNER: molecule_parts[OWNER]}, {OWNER: len(mols.hashes[OWNER])}, device)
    shape = tower_shape(cfg.row_len, cfg.max_peaks, cfg.model.mol_tower == "graph", cfg.graph_row_len)
    collator = DeviceCollator(shape, spectra, side, store, device)
    spec = compiled(model.spec, variants=2)  # the collator's one tower shape
    molecule = compiled(lambda views: model.molecules(views)[0], variants=2)
    out: dict = {"timing": {}}
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for name, ids, run in (("spectra", spec_ids, lambda ids: spectrum_embeddings(collator, spec, ids)),
                               ("mols", mol_ids, lambda ids: molecule_embeddings(collator, molecule, OWNER, ids))):
            if ids is None:
                continue
            t = time.perf_counter()
            out[name] = run(ids).cpu().numpy()
            out["timing"][f"{name}_s"] = time.perf_counter() - t
    return out


def main() -> None:
    from casmi.receipt import file_digest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--spectra", type=Path, help="spectrum ids (.npy)")
    ap.add_argument("--mols", type=Path, help="mol ids, rows of the structure table (.npy)")
    a = ap.parse_args()
    spec_ids = np.load(a.spectra).astype(np.int64) if a.spectra else None
    mol_ids = np.load(a.mols).astype(np.int64) if a.mols else None
    result = embed(a.ckpt, spec_ids, mol_ids, torch.device("cuda"))
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("spectra", "mols"):
        if name in result:
            np.save(a.out / f"{name}.npy", result[name])
    (a.out / "towers.json").write_text(json.dumps({
        "checkpoint": str(a.ckpt), "checkpoint_sha256": file_digest(a.ckpt),
        "spectra": None if spec_ids is None else len(spec_ids), "mols": None if mol_ids is None else len(mol_ids),
        "timing": result["timing"]}, indent=1))


if __name__ == "__main__":
    main()
