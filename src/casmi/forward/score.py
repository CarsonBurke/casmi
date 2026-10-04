"""Score (candidate structure, query spectra) pairs with a trained forward model.

    uv run python -m casmi.forward.score --ckpt runs/forward/base/best.pt \
        --candidates data/eval/candidates.parquet --out data/eval/scores/base.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.device import amp_dtype
from casmi.forward.data import BatchShape, Collator, MoleculeSource, item_costs, pack_greedy
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.train import TrainConfig, collate_fitting
from casmi.molstore import MolStore, build_store
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


class PackedItems(IterableDataset):
    """Units (item id, molecule index, spectra) packed in order into batches of `collator.shape`; every
    batch carries the item id of each of its spectra (`owner`)."""

    def __init__(self, store: MolStore, collator: Collator, units: list[tuple[int, int, list[int]]], costs: np.ndarray):
        self.store, self.collator = store, collator
        ends = pack_greedy(costs, collator.shape.limits())
        self.batches = [units[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]

    def __iter__(self):
        info = get_worker_info()
        for b, units in enumerate(self.batches):
            if info is None or b % info.num_workers == info.id:
                owner = np.concatenate([np.full(len(specs), i) for i, _, specs in units])
                parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for _, m, specs in units])
                for _, batch in parts:  # consecutive spectra
                    n = batch["n_spectra"]
                    batch["owner"] = torch.from_numpy(owner[:n])
                    owner = owner[n:]
                    yield batch

    def __len__(self) -> int:
        return len(self.batches)


def load_model(ckpt: Path, device: torch.device) -> tuple[ForwardModel, TrainConfig]:
    """The checkpoint's model (eval mode, on `device`) and its training configuration."""
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = ForwardModel(ForwardConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, state["config"], ignore_unknown=True)  # older runs had other batching options
    return model.eval(), train_cfg


@torch.no_grad()
def score_items(model, store, spectra: SpectrumStore, items, train_cfg: TrainConfig, workers=14):
    """Per item: summed log-likelihood over its spectra and mean explained intensity fraction."""
    device = next(model.parameters()).device
    n_peaks = np.diff(spectra.peak_off)
    # Items with more spectra than training batches held per molecule are scored in chunks.
    R = train_cfg.spectra_per_mol
    units = [(i, m, specs[j : j + R]) for i, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
    shape = BatchShape.fit(costs, train_cfg.pair_budget, train_cfg.shape_quantile, train_cfg.row_len,
                           train_cfg.chunk_len, train_cfg.edges_per_peak)
    collator = Collator(spectra, shape, max_peaks=train_cfg.max_peaks, intensity_power=train_cfg.intensity_power)
    ds = PackedItems(store, collator, units, costs)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4)
    forward = GraphedForward(model, compile_static(model, train_cfg.compile_mode), StaticBatch(shape, device), amp_dtype())
    ll = torch.zeros(len(items), device=device, dtype=torch.float64)
    expl = torch.zeros(len(items), device=device, dtype=torch.float64)
    for batch in loader:
        owner = batch["owner"].to(device, non_blocking=True)
        out = forward(batch["buf"])
        n = batch["n_spectra"]
        ll.index_add_(0, owner, out["spec_ll"][:n].double())
        expl.index_add_(0, owner, out["explained"][:n].double())
    n_spec = torch.tensor([len(s) for _, s in items], device=device, dtype=torch.float64)
    return ll.cpu().numpy(), (expl / n_spec).cpu().numpy()


def candidate_store(smiles: list[str], path: Path, workers: int) -> dict[str, int]:
    """Molecule store for candidate SMILES (index by SMILES), reused when `path` holds a store of exactly
    these SMILES and rebuilt otherwise."""
    built = (path / "status.npy").exists() and (path / "smiles.parquet").exists()
    if not built or pl.read_parquet(path / "smiles.parquet")["smiles"].to_list() != smiles:
        (path / "smiles.parquet").unlink(missing_ok=True)  # marks the store incomplete until rebuilt
        build_store(smiles, path, workers)
        pl.DataFrame({"smiles": smiles}).write_parquet(path / "smiles.parquet")
    return {s: i for i, s in enumerate(smiles)}


def forward_scores(ckpt: Path, cands: pl.DataFrame, query_spectra: dict[int, list[int]], spectra: SpectrumStore,
                   molstore: Path, workers: int) -> pl.DataFrame:
    """(qid, ik14, fwd_ll, fwd_explained) for `cands` (qid, ik14, smiles), each candidate scored against its
    query's spectra (`query_spectra`, ids in `spectra`); null for molecules the store cannot featurise."""
    device = torch.device("cuda")
    index = candidate_store(sorted(set(cands["smiles"].to_list())), molstore, workers)
    store = MolStore(molstore)
    model, train_cfg = load_model(ckpt, device)
    mol_idx = np.array([index[s] for s in cands["smiles"].to_list()])
    ok = (store.status != 2)[mol_idx]
    items = [(int(m), list(query_spectra[q])) for m, q, k in zip(mol_idx, cands["qid"].to_list(), ok, strict=True) if k]
    ll, expl = score_items(model, store, spectra, items, train_cfg, workers=workers)
    ll_full = np.full(len(cands), np.nan)
    ex_full = np.full(len(cands), np.nan)
    ll_full[ok] = ll
    ex_full[ok] = expl
    return cands.select("qid", "ik14").with_columns(pl.Series("fwd_ll", ll_full, nan_to_null=True),
                                                    pl.Series("fwd_explained", ex_full, nan_to_null=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--molstore", type=Path, default=ROOT / "data/molstore/eval_candidates")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    use_expandable_segments()

    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
    queries = read_queries(args.queries)
    out = forward_scores(args.ckpt, cands, dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(args.spectra),
                         args.molstore, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
