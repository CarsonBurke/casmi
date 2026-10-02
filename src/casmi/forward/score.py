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

from casmi.device import amp_dtype, compile_dynamic
from casmi.forward.data import Collator, MoleculeSource
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MolStore, build_store
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


class PackedItems(IterableDataset):
    """Packs (molecule index, spectra) items into pair-budgeted batches; tags each with item ids."""

    def __init__(self, store: MolStore, collator: Collator, items: list[tuple[int, list[int]]],
                 pair_budget: int, slot_budget: int, max_mols: int):
        self.store, self.collator, self.items = store, collator, items
        n_frag = np.diff(store.frag_off)
        order = np.argsort([n_frag[m] for m, _ in items], kind="stable")
        self.batches, cur, pairs = [], [], 0
        for i in order:
            m, specs = items[i]
            f = int(n_frag[m])
            over = pairs + f * len(specs) > pair_budget or f * (len(cur) + 1) > slot_budget
            if cur and (over or len(cur) == max_mols):
                self.batches.append(cur)
                cur, pairs = [], 0
            cur.append(int(i))
            pairs += f * len(specs)
        if cur:
            self.batches.append(cur)

    def __iter__(self):
        info = get_worker_info()
        for b, idx in enumerate(self.batches):
            if info is None or b % info.num_workers == info.id:
                batch = self.collator([(MoleculeSource(self.store, self.items[i][0]), self.items[i][1]) for i in idx])
                batch["item"] = torch.tensor(idx)
                yield batch

    def __len__(self) -> int:
        return len(self.batches)


def load_model(ckpt: Path, device: torch.device) -> ForwardModel:
    state = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ForwardConfig(**state["config"]["model"])
    model = ForwardModel(cfg).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def score_items(model, store, collator, items, pair_budget=400_000, slot_budget=160_000, max_mols=160, workers=14,
                compile=True):
    """Per item: summed log-likelihood over its spectra and mean explained intensity fraction."""
    device = next(model.parameters()).device
    ds = PackedItems(store, collator, items, pair_budget, slot_budget, max_mols)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4)
    fwd = compile_dynamic(model) if compile else model
    ll = torch.zeros(len(items), device=device, dtype=torch.float64)
    expl = torch.zeros(len(items), device=device, dtype=torch.float64)
    for batch in loader:
        item = batch.pop("item").to(device)
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            out = fwd(batch)
        owner = item[batch["spec_mol"]]
        ll.index_add_(0, owner, out["spec_ll"].double())
        expl.index_add_(0, owner, out["explained"].double())
    n_spec = torch.tensor([len(s) for _, s in items], device=device, dtype=torch.float64)
    return ll.cpu().numpy(), (expl / n_spec).cpu().numpy()


def candidate_store(smiles: list[str], path: Path, workers: int) -> dict[str, int]:
    """Molecule store for candidate SMILES (built once; index by SMILES)."""
    if not (path / "status.npy").exists():
        build_store(smiles, path, workers)
        pl.DataFrame({"smiles": smiles}).write_parquet(path / "smiles.parquet")
    stored = pl.read_parquet(path / "smiles.parquet")["smiles"].to_list()
    return {s: i for i, s in enumerate(stored)}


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

    device = torch.device("cuda")
    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
    queries = read_queries(args.queries)
    index = candidate_store(sorted(set(cands["smiles"].to_list())), args.molstore, 20)
    store = MolStore(args.molstore)
    model = load_model(args.ckpt, device)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    spectra = SpectrumStore(args.spectra)
    collator = Collator(spectra, max_peaks=state["config"]["max_peaks"], intensity_power=state["config"]["intensity_power"])
    q_spectra = dict(queries.select("qid", "spectra").iter_rows())
    usable = store.status != 2
    mol_idx = np.array([index[s] for s in cands["smiles"].to_list()])
    ok = usable[mol_idx]
    items = [(int(m), list(q_spectra[q])) for m, q, k in zip(mol_idx, cands["qid"].to_list(), ok, strict=True) if k]
    ll, expl = score_items(model, store, collator, items, workers=args.workers)
    ll_full = np.full(len(cands), np.nan)
    ex_full = np.full(len(cands), np.nan)
    ll_full[ok] = ll
    ex_full[ok] = expl
    out = cands.select("qid", "ik14").with_columns(pl.Series("fwd_ll", ll_full), pl.Series("fwd_explained", ex_full))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
