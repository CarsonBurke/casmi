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
from casmi.forward.data import (
    Collator,
    MoleculeSource,
    SegmentBatchShape,
    item_costs,
    pack_greedy,
)
from casmi.forward.local import LocalConfig, LocalForwardModel
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.reductions import (
    PAIR_LSE_BACKENDS,
    check_pair_lse_backend,
    configure_strict_numerics,
    require_native_bf16,
    require_segment_inference,
    require_strict_numerics,
    strict_numerics_admitted,
    validate_segment_fields,
)
from casmi.forward.train import TrainConfig, build_model, collate_fitting, fit_batch_shape, make_collator
from casmi.molstore import MolStore, mol_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]


class PackedItems(IterableDataset):
    """Units (owner, molecule index, spectra) packed in order into batches of `collator.shape`; every batch carries
    each of its spectra's owner (`owner`): the unit's item id, or an array of one id per spectrum."""

    def __init__(self, store: MolStore, collator: Collator, units: list[tuple[int, int, list[int]]], costs: np.ndarray):
        self.store, self.collator = store, collator
        ends = pack_greedy(costs, collator.shape.limits())
        self.batches = [units[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]

    def __iter__(self):
        info = get_worker_info()
        for b, units in enumerate(self.batches):
            if info is None or b % info.num_workers == info.id:
                owner = np.concatenate([np.broadcast_to(np.asarray(i, np.int64), len(specs)) for i, _, specs in units])
                parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for _, m, specs in units])
                for _, batch in parts:  # consecutive spectra
                    n = batch["n_spectra"]
                    batch["owner"] = torch.from_numpy(owner[:n])
                    owner = owner[n:]
                    yield batch

    def __len__(self) -> int:
        return len(self.batches)


def load_model(ckpt: Path, device: torch.device, *, pair_lse_backend: str = "scatter") -> tuple[ForwardModel | LocalForwardModel, TrainConfig]:
    """The checkpoint's model (eval mode, on `device`) and its training configuration."""
    backend = check_pair_lse_backend(pair_lse_backend)
    if backend != "scatter":
        if torch.device(device).type != "cuda":
            raise RuntimeError("experimental segments require CUDA; no CPU model fallback")
        require_strict_numerics()  # check before checkpoint tensors can initialize CUDA
    if torch.device(device).type == "cuda" and (backend != "scatter" or strict_numerics_admitted()):
        require_strict_numerics()  # capability queries can initialize CUDA
        require_native_bf16()
    state = torch.load(ckpt, map_location=device, weights_only=False)
    config = state["config"]
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)  # older runs had other batching options
    # Model recipes are strict: an unknown architecture field fails rather than being dropped.
    train_cfg.model = ForwardConfig(**config["model"])
    if "local" in config:
        train_cfg.local = LocalConfig(**config["local"])
    model = build_model(train_cfg, pair_lse_backend=backend).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), train_cfg


@torch.no_grad()
def score_items(model, store, spectra: SpectrumStore, items, train_cfg: TrainConfig, workers=14,
                *, pair_lse_backend: str | None = None, neighbours=None, per_spectrum: bool = False):
    """Per item: summed log-likelihood over its spectra and mean explained intensity fraction. A
    retrieval-augmented model reads `neighbours` (`casmi.forward.reference.Neighbours`, rows of `store`;
    None scores every item without a reference). `per_spectrum`: instead each spectrum's log-likelihood and
    explained fraction, flat in item order. One molecule read against many spectra (a candidate against several
    spectrum sets) is then one item, its graph collated once per `spectra_per_mol` spectra rather than once per set."""
    model_backend = getattr(model, "pair_lse_backend", "scatter")
    backend = check_pair_lse_backend(pair_lse_backend if pair_lse_backend is not None else model_backend)
    if backend != model_backend:
        raise ValueError("load the model with the requested operational pair_lse_backend before scoring")
    device = next(model.parameters()).device
    if backend != "scatter":
        require_segment_inference(model.training, device)
    strict_precision = backend != "scatter" or strict_numerics_admitted()
    if strict_precision:
        require_strict_numerics()
        require_native_bf16()
    precision = torch.bfloat16 if strict_precision else amp_dtype()
    n_peaks = np.diff(spectra.peak_off)
    # Items with more spectra than training batches held per molecule are scored in chunks.
    R = train_cfg.spectra_per_mol
    if per_spectrum:
        first = np.cumsum([0, *(len(specs) for _, specs in items)])
        units = [(first[i] + np.arange(j, min(j + R, len(specs))), m, specs[j : j + R])
                 for i, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    else:
        units = [(i, m, specs[j : j + R]) for i, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    n_out = int(first[-1]) if per_spectrum else len(items)
    costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
    shape = fit_batch_shape(costs, train_cfg, train_cfg.pair_budget)
    if backend != "scatter":
        shape = SegmentBatchShape(**vars(shape))
    if train_cfg.architecture == "rag":
        from casmi.forward.rag import make_rag_collator
        collator = make_rag_collator(spectra, shape, train_cfg.rag, neighbours, max_peaks=train_cfg.max_peaks,
                                     intensity_power=train_cfg.intensity_power)
    else:
        collator = make_collator(spectra, shape, train_cfg)
    ds = PackedItems(store, collator, units, costs)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4)
    forward = GraphedForward(model, compile_static(model, train_cfg.compile_mode), StaticBatch(shape, device), precision)
    ll = torch.zeros(n_out, device=device, dtype=torch.float64)
    expl = torch.zeros(n_out, device=device, dtype=torch.float64)
    for batch in loader:
        if backend != "scatter":
            # Revalidate the actual worker-produced buffer before the single transfer/capture.
            # No trusted GPU stamp or unsafe validation by copying a model input back to CPU.
            validate_segment_fields(shape.views(batch["buf"]))
        owner = batch["owner"].to(device, non_blocking=True)
        out = forward(batch["buf"])
        n = batch["n_spectra"]
        ll.index_add_(0, owner, out["spec_ll"][:n].double())
        expl.index_add_(0, owner, out["explained"][:n].double())
    if per_spectrum:
        return ll.cpu().numpy(), expl.cpu().numpy()
    n_spec = torch.tensor([len(s) for _, s in items], device=device, dtype=torch.float64)
    return ll.cpu().numpy(), (expl / n_spec).cpu().numpy()


def candidate_store(smiles: list[str], workers: int) -> tuple[MolStore, np.ndarray]:
    """Shared content-bound records and rows aligned to `smiles`, including repeated structures.

    Only previously unseen exact SMILES are featurised; the append-only cache names the RDKit
    version, featuriser and fragment limits. A local shortlist change never rebuilds old records.
    """
    cache = mol_cache()
    rows = cache.rows(pl.Series(smiles, dtype=pl.String), workers=workers, chunk=256)
    return MolStore(cache), rows


def forward_scores(ckpt: Path, cands: pl.DataFrame, query_spectra: dict[int, list[int]], spectra: SpectrumStore,
                   workers: int, *, pair_lse_backend: str = "scatter", strict_numerics: bool = False,
                   pair_budget: int | None = None) -> pl.DataFrame:
    """(qid, ik14, fwd_ll, fwd_explained) for `cands` (qid, ik14, smiles), each candidate scored against its
    query's spectra (`query_spectra`, ids in `spectra`); null for molecules the store cannot featurise.
    `pair_budget` overrides the checkpoint's inference batch capacity."""
    backend = check_pair_lse_backend(pair_lse_backend)
    if pair_budget is not None and pair_budget <= 0:
        raise ValueError("pair budget must be positive")
    configure_strict_numerics(strict_numerics)
    if backend != "scatter":
        require_strict_numerics()
    store, mol_idx = candidate_store(cands["smiles"].to_list(), workers)
    ok = store.status[mol_idx] != 2
    items = [(int(m), list(query_spectra[q])) for m, q, k in zip(mol_idx, cands["qid"].to_list(), ok, strict=True) if k]
    ll_full = np.full(len(cands), np.nan)
    ex_full = np.full(len(cands), np.nan)
    if items:
        if backend == "scatter":
            model, train_cfg = load_model(ckpt, torch.device("cuda"))
        else:
            model, train_cfg = load_model(ckpt, torch.device("cuda"), pair_lse_backend=backend)
        if pair_budget is not None:
            train_cfg.pair_budget = pair_budget
        ll, expl = score_items(model, store, spectra, items, train_cfg, workers=workers)
        ll_full[ok] = ll
        ex_full[ok] = expl
    return cands.select("qid", "ik14").with_columns(pl.Series("fwd_ll", ll_full, nan_to_null=True),
                                                    pl.Series("fwd_explained", ex_full, nan_to_null=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--pair-lse-backend", choices=PAIR_LSE_BACKENDS, default="scatter",
                    help="experimental_segments retains all pairs; dense GPU route and neural parity are unqualified")
    ap.add_argument("--strict-numerics", action="store_true",
                    help="set strict deterministic algorithms/workspace before CUDA; required for experimental segments")
    args = ap.parse_args()
    if args.pair_lse_backend != "scatter" and not args.strict_numerics:
        ap.error("experimental_segments requires --strict-numerics at process startup")
    configure_strict_numerics(args.strict_numerics)
    use_expandable_segments()

    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
    queries = read_queries(args.queries)
    out = forward_scores(args.ckpt, cands, dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(args.spectra),
                         args.workers, pair_lse_backend=args.pair_lse_backend)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
