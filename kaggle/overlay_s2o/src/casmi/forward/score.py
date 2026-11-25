"""Score (candidate structure, query spectra) pairs with a trained forward model.

The candidates' molecules are featurised once ever, in the store shared by every run (`candidate_store`).

    uv run python -m casmi.forward.score --ckpt runs/forward/base/best.pt \
        --candidates data/eval/candidates.parquet --out data/eval/scores/base.parquet
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.device import amp_dtype
from casmi.evalcache import Replay
from casmi.forward.data import BatchShape, Collator, MoleculeSource, item_costs, pack_greedy, peak_descriptors
from casmi.forward.model import PEAK_EXPL, ForwardConfig, ForwardModel
from casmi.forward.train import TrainConfig, collate_fitting
from casmi.inverse.data import FingerprintStore, fp_cache
from casmi.inverse.model import FP_DIM, GraphTower
from casmi.joint.model import is_joint, load_joint
from casmi.molstore import MolStore, mol_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


class PackedItems(IterableDataset):
    """Units (item id, molecule index, spectra) packed in order into batches of `collator.shape`; every
    batch carries the item id of each of its spectra (`owner`), and with `bases` (one array per unit) each
    spectrum's base (`base`: where its peaks go in a per-peak output)."""

    def __init__(self, store: MolStore, collator: Collator, units: list[tuple[int, int, list[int]]], costs: np.ndarray,
                 bases: list[np.ndarray] | None = None):
        self.store, self.collator = store, collator
        ends = pack_greedy(costs, collator.shape.limits())
        self.batches = [(units[a:b], None if bases is None else bases[a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]

    def __iter__(self):
        info = get_worker_info()
        for b, (units, bases) in enumerate(self.batches):
            if info is None or b % info.num_workers == info.id:
                owner = np.concatenate([np.full(len(specs), i) for i, _, specs in units])
                base = None if bases is None else np.concatenate(bases)
                parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for _, m, specs in units])
                for _, batch in parts:  # consecutive spectra
                    n = batch["n_spectra"]
                    batch["owner"] = torch.from_numpy(owner[:n])
                    owner = owner[n:]
                    if base is not None:
                        batch["base"] = torch.from_numpy(base[:n])
                        base = base[n:]
                    yield batch

    def __len__(self) -> int:
        return len(self.batches)


def load_model(ckpt: Path, device: torch.device) -> tuple[ForwardModel, TrainConfig]:
    """The checkpoint's model (eval mode, on `device`) and its training configuration: a forward run's, or
    a joint run's forward model (`casmi.joint`; its encoder reads fingerprints, `reads_fingerprints`)."""
    state = torch.load(ckpt, map_location=device, weights_only=False)
    config = state["config"]
    if is_joint(config):
        model, config = load_joint(state, device).fwd, config["forward"]
    else:
        model = ForwardModel(ForwardConfig(**config["model"])).to(device)
        model.load_state_dict(state["model"])
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)  # older runs had other batching options
    return model.eval(), train_cfg


def reads_fingerprints(model: ForwardModel) -> bool:
    """Whether the model's molecule encoder starts its global tokens from the molecules' fingerprints."""
    return isinstance(model.mol, GraphTower)


class ItemScorer:
    """Scores fixed (molecule index in `store`, spectra) items with a model: per item, the summed
    log-likelihood over its spectra, the mean explained intensity fraction and the summed score
    (`ForwardModel`'s `spec_score`: the likelihood, plus its discriminative readout if it has one). The
    batch shape and the captured forward are built once, so calling it again (e.g. after the weights
    changed) costs one pass.

    Items with more spectra than training batches held per molecule are scored in chunks. A model whose
    encoder reads fingerprints (`fingerprints`, with `fp_row`: see `casmi.forward.data.Collator`) gets
    them in its batches. `pool`: a graph memory pool to share (`casmi.cuda_graph.GraphedStep`). With
    `replay`, for a scorer called repeatedly (an evaluation), the batches are collated on the first call
    and replayed after (`casmi.evalcache`).

    With `peaks`, a call also returns each peak's `peak_dens` (`ForwardModel`) as one flat float16 array:
    item i's peaks at `peak_off[i]` .. `peak_off[i + 1]`, its spectra in order, each spectrum's kept peaks
    (`Collator.peaks`) in m/z order. Every item of a query has the same layout, so the query's peak
    descriptors and weights (`query_peaks`) line up with each of its candidates' peaks. A model with
    `peak_detail` set also gives each peak's explanation (`ForwardModel.peak_explanation`) in that
    layout: `self.expl`, (peaks, len(PEAK_EXPL)) uint8. A subclass may place another per-peak value of the
    batch at hand (`_peak_values`, stored as `peak_dtype`)."""

    peak_dtype = torch.float16

    def __init__(self, model, fwd, store: MolStore, spectra: SpectrumStore, items: list[tuple[int, list[int]]],
                 train_cfg: TrainConfig, amp: torch.dtype, workers: int = 14, fingerprints=None,
                 fp_row: np.ndarray | None = None, pool=lambda: None, replay: bool = False, peaks: bool = False):
        self.device = next(model.parameters()).device
        self.n_items, self.workers = len(items), workers
        n_peaks = np.diff(spectra.peak_off)
        R = train_cfg.spectra_per_mol
        by_row = sorted(range(len(items)), key=lambda i: items[i][0])  # store order: memory-mapped reads run forward
        chunks = [(i, j) for i in by_row for j in range(0, len(items[i][1]), R)]
        units = [(i, items[i][0], items[i][1][j : j + R]) for i, j in chunks]
        costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
        shape = BatchShape.fit(costs, train_cfg.pair_budget, train_cfg.shape_quantile, train_cfg.row_len,
                               train_cfg.chunk_len, train_cfg.edges_per_peak, FP_DIM if fingerprints is not None else 0)
        collator = Collator(spectra, shape, max_peaks=train_cfg.max_peaks, intensity_power=train_cfg.intensity_power,
                            fingerprints=fingerprints, fp_row=fp_row)
        self.peak_off = bases = None
        self.detail = peaks and model.peak_detail
        if peaks:
            kept = [np.minimum(n_peaks[np.asarray(specs, np.int64)], train_cfg.max_peaks) for _, specs in items]
            self.peak_off = np.r_[0, np.cumsum([k.sum() for k in kept])].astype(np.int64)
            # A spectrum's base: its item's offset plus the kept peaks of the item's earlier spectra.
            bases = [(self.peak_off[i] + np.r_[0, np.cumsum(kept[i])[:-1]])[j : j + R] for i, j in chunks]
        self.ds = ds = PackedItems(store, collator, units, costs, bases)
        # The loader factory holds the dataset, not the scorer: a cycle through `self` would keep the
        # scorer's CUDA graph and buffers alive until a garbage collection.
        self.batches = Replay(lambda: DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4),
                              "items", record=replay)
        self.forward = GraphedForward(model, fwd, StaticBatch(shape, self.device), amp, pool=pool)
        self.n_spec = torch.tensor([len(s) for _, s in items], device=self.device, dtype=torch.float64)

    @torch.no_grad()
    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(log-likelihood, explained fraction, score) per item, float64 on the device; with `peaks`, the
        per-peak densities in `self.dens`."""
        ll = torch.zeros(self.n_items, device=self.device, dtype=torch.float64)
        expl = torch.zeros(self.n_items, device=self.device, dtype=torch.float64)
        score = torch.zeros(self.n_items, device=self.device, dtype=torch.float64)
        if self.peak_off is not None:
            total = int(self.peak_off[-1])
            self.dens = torch.full((total + 1,), torch.nan, device=self.device, dtype=self.peak_dtype)  # the last: padding's sink
            self.expl = torch.zeros((total + 1, len(PEAK_EXPL)), device=self.device, dtype=torch.uint8) if self.detail else None
            written = torch.zeros((), device=self.device, dtype=torch.int64)
        self.waited, t = 0.0, time.perf_counter()  # seconds spent waiting for the batches
        for batch in self.batches:
            self.waited += time.perf_counter() - t
            out = self.forward(batch["buf"])
            owner = batch["owner"].to(self.device, non_blocking=True)  # after the replay is queued
            n = batch["n_spectra"]
            ll.index_add_(0, owner, out["spec_ll"][:n].double())
            expl.index_add_(0, owner, out["explained"][:n].double())
            score.index_add_(0, owner, out["spec_score"][:n].double())
            if self.peak_off is not None:
                written += self._place(out, batch["base"].to(self.device, non_blocking=True), n, total)
            t = time.perf_counter()
        if self.peak_off is not None:
            # As many placed as there are, and none left unwritten: each written once.
            assert written.item() == total and not self.dens[:total].isnan().any(), f"{written.item()} of {total} peaks placed"
        return ll, expl / self.n_spec, score

    def _place(self, out: dict[str, torch.Tensor], base: torch.Tensor, n: int, sink: int) -> torch.Tensor:
        """Writes a batch's peak densities (and explanations) to their places (`self.dens`, `self.expl`);
        returns how many. The batch's peaks are its spectra's, in slot order (`Collator`), and a padded
        peak's slot is beyond the real ones."""
        slot = self.forward.batch.views["peak_spec"].long()
        real = slot < n
        slot = slot.clamp(max=n - 1)
        count = torch.zeros(n, device=slot.device, dtype=torch.int64).index_add_(0, slot, real.long())
        first = torch.cumsum(count, 0) - count  # each slot's first peak in the batch
        pos = torch.where(real, base[slot] + torch.arange(len(slot), device=slot.device) - first[slot], sink)
        self.dens[pos] = self._peak_values(out, pos).to(self.peak_dtype)
        if self.detail:
            self.expl[pos] = out["peak_expl"]
        return count.sum()

    def _peak_values(self, out: dict[str, torch.Tensor], pos: torch.Tensor) -> torch.Tensor:
        """The value placed for each peak of the batch just run (`self.forward.batch`), at `pos` (the sink
        for padding)."""
        return out["peak_dens"]


def score_items(model, store, spectra: SpectrumStore, items, train_cfg: TrainConfig, workers=14, fingerprints=None,
                fp_row: np.ndarray | None = None, peaks: bool = False):
    """Per item: summed log-likelihood over its spectra, mean explained intensity fraction and summed score
    (`ItemScorer`); with `peaks`, also the scorer (its per-peak densities and their layout)."""
    scorer = ItemScorer(model, compile_static(model, train_cfg.compile_mode), store, spectra, items, train_cfg,
                        amp_dtype(), workers, fingerprints, fp_row, peaks=peaks)
    scores = tuple(x.cpu().numpy() for x in scorer())
    return (*scores, scorer) if peaks else scores


def query_peaks(collator: Collator, query_spectra: dict[int, list[int]]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Per query, its spectra's kept peaks in `ItemScorer`'s per-peak layout, which do not depend on the
    candidate: (qid, peak_off, n_peaks), the peaks' descriptors (`peak_descriptors`) and their weights within
    their spectrum (as `Collator` weighs them in the likelihood)."""
    sp = collator.spectra
    descs, weights, qids, lens = [], [], [], []
    for q, specs in query_spectra.items():
        n = 0
        for s in specs:
            mz, it = collator.peaks(s)
            descs.append(peak_descriptors(mz, it, float(sp.precursor_mz[s]), collator.tol_ppm, collator.tol_abs))
            w = it.astype(np.float64) ** collator.power
            weights.append((w / w.sum()).astype(np.float32))
            n += len(mz)
        qids.append(q)
        lens.append(n)
    off = np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64)
    table = pl.DataFrame({"qid": qids, "peak_off": off, "n_peaks": lens}, schema_overrides={"n_peaks": pl.Int64})
    return table, np.concatenate(descs), np.concatenate(weights)


def candidate_store(smiles: pl.Series | list[str], workers: int) -> tuple[MolStore, np.ndarray]:
    """The shared molecule store (`casmi.molstore.mol_cache`) holding every SMILES, and their rows in it.
    Only molecules no earlier run featurised are built, appended in SMILES order."""
    cache = mol_cache()
    # ~10 MB of records per worker chunk; a commit every few GB bounds the work an interruption loses
    rows = cache.rows(pl.Series(smiles, dtype=pl.String), workers=workers, chunk=256, commit_rows=1 << 16)
    return MolStore(cache), rows


def fp_row_map(store: MolStore, rows: np.ndarray, fp_rows: np.ndarray) -> np.ndarray:
    """Fingerprint row by store row (`casmi.forward.data.Collator`'s `fp_row`) for the molecules at store
    `rows`, whose fingerprints are at `fp_rows`."""
    out = np.zeros(len(store), np.int64)
    out[rows] = fp_rows
    return out


def forward_scores(ckpt: Path, cands: pl.DataFrame, query_spectra: dict[int, list[int]], spectra: SpectrumStore,
                   workers: int, lib_as: dict[str, str] | None = None, peaks: Path | None = None,
                   detail: bool = False, *, after_cache: Callable[[], None] | None = None) -> pl.DataFrame:
    """(qid, ik14, fwd_ll, fwd_explained[, fwd_score]) for `cands` (qid, ik14, smiles), each candidate scored
    against its query's spectra (`query_spectra`, ids in `spectra`); null for molecules the store cannot
    featurise.
    `lib_as` conditions the spectra of each key library as its value (`ForwardModel.condition_lib_as`).
    `peaks`: a directory for the per-peak densities (`ItemScorer`) and their layout, the input of a
    per-peak readout (`casmi.forward.readout`): `dens.npy` (float16), `cands.parquet` (qid, ik14, peak_off,
    n_peaks; null where unscored), `queries.parquet` (qid, peak_off, n_peaks) with `desc.npy` and `w.npy`,
    and `max_peaks.txt` (the peaks kept a spectrum).
    With `detail`, also `expl.npy`: each peak's explanation (`ForwardModel.peak_explanation`), for the
    combined readout (`casmi.combined`). `after_cache` runs after all candidate records have been opened, so a
    second consumer can score them on another GPU without changing this scorer's cache order."""
    assert peaks is not None or not detail, "the peaks' explanations go with their densities"
    device = torch.device("cuda")
    store, mol_row = candidate_store(cands["smiles"], workers)
    model, train_cfg = load_model(ckpt, device)
    model.peak_detail = detail
    for lib, as_lib in (lib_as or {}).items():
        model.condition_lib_as(lib, as_lib)
    ok = store.status[mol_row] != 2
    items = [(int(m), list(query_spectra[q])) for m, q, k in zip(mol_row, cands["qid"].to_list(), ok, strict=True) if k]
    fps = fp_row = None
    if reads_fingerprints(model):  # fingerprints from the cross-run cache
        cache = fp_cache()
        fp_row = fp_row_map(store, mol_row, cache.rows(cands["smiles"], workers=workers))
        fps = FingerprintStore.cached(cache)
    if after_cache is not None:
        after_cache()
    scores = score_items(model, store, spectra, items, train_cfg, workers=workers, fingerprints=fps, fp_row=fp_row,
                         peaks=peaks is not None)
    if peaks is not None:
        write_peaks(peaks, scores[-1], cands, ok, query_spectra)
        scores = scores[:-1]
    # `fwd_score` only from a model with a discriminative readout; otherwise it would repeat `fwd_ll`.
    names = ("fwd_ll", "fwd_explained", "fwd_score")[: 3 if model.cfg.disc else 2]
    columns = []
    for name, x in zip(names, scores[: len(names)], strict=True):
        full = np.full(len(cands), np.nan)
        full[ok] = x
        columns.append(pl.Series(name, full, nan_to_null=True))
    return cands.select("qid", "ik14").with_columns(columns)


def write_peaks(out: Path, scorer: ItemScorer, cands: pl.DataFrame, ok: np.ndarray, query_spectra: dict[int, list[int]]) -> None:
    """`forward_scores`'s per-peak output: the scorer's densities, the scored candidates' places in them
    and their queries' peak descriptors and weights."""
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dens.npy", scorer.dens[:-1].cpu().numpy())
    (out / "max_peaks.txt").write_text(str(scorer.ds.collator.max_peaks))  # the layout's, for the other sources (`casmi.peaks`)
    if scorer.detail:
        np.save(out / "expl.npy", scorer.expl[:-1].cpu().numpy())
    n = np.diff(scorer.peak_off)
    off_full, n_full = np.full(len(cands), -1, np.int64), np.zeros(len(cands), np.int64)
    off_full[ok], n_full[ok] = scorer.peak_off[:-1], n
    cands.select("qid", "ik14").with_columns(pl.Series("peak_off", off_full), pl.Series("n_peaks", n_full)).with_columns(
        pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c) for c in ("peak_off", "n_peaks")).write_parquet(out / "cands.parquet")
    used = cands["qid"].unique().sort().to_list()
    table, desc, w = query_peaks(scorer.ds.collator, {q: query_spectra[q] for q in used})
    # Every scored candidate has its query's layout.
    lens = cands.select("qid").with_columns(pl.Series("n", n_full)).filter(pl.Series(ok)).join(table, on="qid")
    assert (lens["n"] == lens["n_peaks"]).all(), "a candidate's peaks differ from its query's"
    table.write_parquet(out / "queries.parquet")
    np.save(out / "desc.npy", desc)
    np.save(out / "w.npy", w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--lib-as", nargs="*", default=[], metavar="LIB=AS",
                    help="condition spectra of library LIB as library AS (e.g. enveda-np-examples=enveda-180)")
    ap.add_argument("--peaks", type=Path, default=None, help="directory for the per-peak densities (forward_scores)")
    ap.add_argument("--peak-detail", action="store_true", help="with --peaks: also each peak's explanation (expl.npy)")
    args = ap.parse_args()
    use_expandable_segments()

    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
    queries = read_queries(args.queries)
    out = forward_scores(args.ckpt, cands, dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(args.spectra),
                         args.workers, dict(x.split("=", 1) for x in args.lib_as), args.peaks, args.peak_detail)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
