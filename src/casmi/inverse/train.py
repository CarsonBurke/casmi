"""Contrastive training of the inverse model with same-formula database decoys as hard negatives.

Each step takes B training molecules with one sampled spectrum each. Every spectrum is scored
against all B positives and all B*K decoys in the batch (K same-formula isomers per molecule);
entries sharing the target's metric key are masked. With a cross head, each spectrum is also scored
jointly against its own positive and K decoys (one softmax over those 1 + K), weighted `cross_weight`
in the loss. Validation measures isomer discrimination: the rank of the true structure among all its
same-formula decoys, per held-out spectrum, by the retrieval score, the cross head and their sum.

Spectra are packed into token rows with attention restricted to each spectrum (no compute on padded
peaks), and batches are padded to one static shape (InverseShape); the whole train step (forward, loss, backward,
clipping, optimisers, EMA) runs as one CUDA graph (casmi.cuda_graph), as does the evaluation forward.

    uv run python -m casmi.inverse.train --set run_dir=runs/inverse/base
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.tensorboard import SummaryWriter

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.model import scatter_lse
from casmi.holdout import STRUCTURES, binding_changes, require_kept_from, resolve, split_binding
from casmi.inverse.annotate import formula_counts
from casmi.inverse.data import (
    FingerprintRows,
    FingerprintStore,
    InverseShape,
    MolBatch,
    key_hash,
    pack_first_fit,
    spectrum_sizes,
)
from casmi.inverse.model import FP_DIM, GraphTower, InverseConfig, InverseModel, hidden_matrices
from casmi.molgraph import GraphStore, graph_cache
from casmi.receipt import file_digest
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.training import (
    EMA,
    GradNorms,
    device_lrs,
    eligible_spectra,
    ema_decay,
    group_by_mol,
    lr_at,
    make_optimizers,
    set_lr_scale,
)

ROOT = Path(__file__).resolve().parents[3]
AUTOCULL_EXIT = 3


@dataclass
class InverseTrainConfig:
    model: InverseConfig = field(default_factory=InverseConfig)
    splits: str = "data/splits"
    negative_exclusions: str = ""  # audited exact metric-key exclusion masks for all negative tables
    run_dir: str = "runs/inverse/base"
    epochs: float = 7.0  # validation peaks by epoch 7; longer runs memorise (MRR falls, CE rises)
    lr: float = 5e-4
    weight_decay: float = 0.05
    optimizer: str = "normuon"  # or "muon" (casmi.training.make_optimizers)
    muon_lr: float = 0.005  # 0.02 was too high: lower validation MRR, raw weights far behind the EMA
    muon_wd: float = 0.05  # decoupled, lr-scaled (cautious for normuon)
    # Durations in epochs. ema_epochs > 0: also evaluate an exponential moving average of the weights
    # over about this many epochs; the better of the two is kept.
    ema_epochs: float = 0.5
    warmup_epochs: float = 2.0
    min_lr_frac: float = 0.05
    eval_every_epochs: float = 1.0
    evaluate: str = ""  # a checkpoint: only validate it (its own model config), into run_dir/eval.json
    # A graph tower to start from (`init_graph_tower`): a casmi.inverse.pretrain checkpoint, or a forward model
    # (casmi.forward.train) whose molecule encoder becomes the tower's graph. The tower config must match.
    init_tower: str = ""
    val_spectra_per_mol: int = 4  # validation spectra per structure (a fixed random subset; the test has ~3)
    batch_mols: int = 256
    decoys: int = 15  # same-formula decoys per spectrum
    # Of those, this many are its hard decoys (casmi.data.hard: the database isomers most similar to the
    # structure, which a test query's truth competes with) instead of random ones.
    hard: int = 0
    # Molecules whose only spectra are enveda-180's (synthetic screening chemistry, 65 % of the
    # structures) enter each epoch as a random share of them; NP structures every time.
    e180_share: float = 1.0
    # Near-mass decoys of other formulas per spectrum (casmi.data.foreign): what a test query also
    # retrieves. Spectrum i owns 1 + decoys + foreign molecule slots.
    foreign: int = 0
    cross_weight: float = 1.0  # the cross head's loss, relative to the retrieval loss
    graph_row_len: int = 136  # graph tower token rows: a molecule of MAX_ATOMS atoms and its global token
    # Fingerprint entries per batch: this quantile over full batches; decoys beyond it are dropped.
    entry_quantile: float = 0.99
    max_peaks: int = 128
    # Augmentation: each training spectrum's peaks (after the top-max_peaks cut) are dropped with this
    # probability, except the base peak. Fewer tokens also mean fewer spectrum rows per batch.
    peak_dropout: float = 0.0
    # Spectrum token rows: a multiple of 8 holding a spectrum of max_peaks peaks (or several smaller).
    # Attention costs row_len per token, so short rows: at 136 tokens and attention are both 0.74x
    # padding every spectrum to max_peaks; at 264 attention is 1.4x. Rows per batch are the most any
    # sampled batch needs; a spectrum fitting no row (rare) is left out of the loss.
    row_len: int = 136
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    workers: int = 12
    seed: int = 0
    compile_mode: str = "default"
    # Activations the compiled step may keep for backward, as a share of keeping all it would by
    # default (torch._functorch.config.activation_memory_budget): below 1 the partitioner recomputes
    # the cheapest of them in backward instead. 0.9 (0.7 plans the same) keeps 0.58x the activations of
    # 1.0 at the same step time (graph tower, cross head with fragment evidence).
    activation_memory_budget: float = 0.9
    checkpoint_minutes: float = 5.0  # resumable last.pt at least this often (and at every evaluation)
    cull_warmup: int = 4
    cull_patience: int = 4
    # The validation metric (IsomerEval) that selects the best checkpoint: val_mrr ranks among the
    # random decoys, val_hard_mrr also among the hard ones (closer to a test query's thousands of isomers).
    select: str = "val_mrr"
    ranking_manifest: str = ""
    init_common: str = ""  # exact common tensors from fresh matched control; not historical weights
    session_minutes: float = 0.0  # graceful resumable process budget; full schedule remains unchanged
    session_eval_reserve_minutes: float = 8.0  # raw+EMA ranking, checkpoint and shutdown budget


# Molecule sources: corpus structures, same-formula decoys, near-mass decoys, hard same-formula decoys.
OWNER, DECOY, FOREIGN, HARD = 0, 1, 2, 3
# The structure table of each source, in that order.
TABLES = ("data/corpus/structures.parquet", "data/decoys/decoys.parquet", "data/decoys/foreign.parquet",
          "data/decoys/hard.parquet")


def owner_ranges(mol_id: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) row ranges per structure of a table sorted by mol_id."""
    counts = np.bincount(mol_id, minlength=n)
    hi = np.cumsum(counts)
    return hi - counts, hi


def enabled_training_sources(cfg: InverseTrainConfig) -> tuple[int, ...]:
    # Historical isomer evaluation reads foreign/hard lists even when not sampled
    # for training. Frozen shortlist evaluation owns its own candidate mapping.
    if not cfg.ranking_manifest:
        return OWNER, DECOY, FOREIGN, HARD
    return (OWNER, DECOY, *((FOREIGN,) if cfg.foreign else ()), *((HARD,) if cfg.hard else ()))


class MoleculeData:
    """Molecules by source (OWNER corpus structures, DECOY same-formula decoys, FOREIGN near-mass decoys
    of other formulas, HARD the structure's most similar isomers): fingerprints, graphs (for the graph
    tower), metric-key hashes and formulas (the cross head's annotations), with each structure's decoys
    of every kind.

    Structures in `held_out` (mol ids: validation and evaluation-query structures) are never trained as
    decoys of any kind (by metric key): as negatives they would be trained as wrong answers, depressing exactly the
    scores the validation and the evaluation measure (a hidden-test truth is a decoy only by chance).
    Validation ranks against them all the same (`train=False`)."""

    def __init__(self, held_out: np.ndarray, graphs: bool, negative_exclusions: str | Path | None = None,
                 enabled_sources: tuple[int, ...] = (OWNER, DECOY, FOREIGN, HARD)):
        enabled = frozenset(enabled_sources)
        if not {OWNER, DECOY} <= enabled or not enabled <= {OWNER, DECOY, FOREIGN, HARD}:
            raise ValueError("enabled molecule sources require owners/decoys and known source IDs")
        self.enabled_sources = enabled
        optional_schema = {"mol_id": pl.Int64, "formula": pl.String, "key": pl.String, "smiles": pl.String}
        structures = pl.read_parquet(ROOT / TABLES[OWNER], columns=["mol_id", "key", "formula", "smiles"])
        assert (structures["mol_id"].to_numpy() == np.arange(structures.height)).all()
        decoys = pl.read_parquet(ROOT / TABLES[DECOY], columns=["formula", "key", "smiles"]).with_row_index("row")
        foreign = (pl.read_parquet(ROOT / TABLES[FOREIGN], columns=list(optional_schema))
                   if FOREIGN in enabled else pl.DataFrame(schema=optional_schema))
        hard = (pl.read_parquet(ROOT / TABLES[HARD], columns=list(optional_schema))
                if HARD in enabled else pl.DataFrame(schema=optional_schema))
        assert foreign["mol_id"].is_sorted() and hard["mol_id"].is_sorted()
        n = structures.height
        ranges = decoys.group_by("formula").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
        r = structures.select("mol_id", "formula", "key").join(ranges, on="formula", how="left").sort("mol_id")
        self.lo = r["lo"].fill_null(0).to_numpy().astype(np.int64)
        self.hi = r["hi"].fill_null(0).to_numpy().astype(np.int64)
        self.f_lo, self.f_hi = owner_ranges(foreign["mol_id"].to_numpy(), n)
        self.h_lo, self.h_hi = owner_ranges(hard["mol_id"].to_numpy(), n)
        tables = (structures, decoys, foreign, hard)
        fp_paths = ("data/corpus/fp", "data/decoys/fp", "data/decoys/foreign_fp", "data/decoys/hard_fp")
        self.fps = [FingerprintStore.load(ROOT / path) if source in enabled else
                    FingerprintStore(np.empty(0, np.int16), np.empty(0, np.uint8), np.zeros(1, np.int64))
                    for source, path in enumerate(fp_paths)]
        self.fp_len = [np.diff(f.off) for f in self.fps]
        self.hashes = [np.array([key_hash(k) for k in t["key"].to_list()], np.int64) for t in tables]
        self.formulas = [formula_counts(t["formula"].to_list()) for t in tables]
        cache = graph_cache()
        self.graph_rows = [cache.rows(t["smiles"]) if source in enabled else np.empty(0, np.int64)
                           for source, t in enumerate(tables)]
        store = GraphStore.cached(cache)
        # Structures without a graph (casmi.molgraph) are neither trained on nor decoys, for either tower,
        # so that the fingerprint and graph towers are validated on the same candidate sets.
        self.usable = [store.atoms(g) > 0 for g in self.graph_rows]
        self.decoy_ok = self.usable[DECOY] & ~np.isin(self.hashes[DECOY], self.hashes[OWNER][held_out])
        self.foreign_ok = self.usable[FOREIGN] & ~np.isin(self.hashes[FOREIGN], self.hashes[OWNER][held_out])
        self.hard_ok = self.usable[HARD] & ~np.isin(self.hashes[HARD], self.hashes[OWNER][held_out])
        if negative_exclusions:
            from casmi.inverse.provenance import negative_exclusion_masks
            names = {DECOY: "decoys", FOREIGN: "foreign", HARD: "hard"}
            allowed = {DECOY: self.decoy_ok, FOREIGN: self.foreign_ok, HARD: self.hard_ok}
            masks = negative_exclusion_masks(ROOT, Path(negative_exclusions), held_out,
                                             {name: len(allowed[source]) for source, name in names.items() if source in enabled},
                                             {name: TABLES[source] for source, name in names.items() if source in enabled})
            for source, name in names.items():
                if source in enabled:
                    allowed[source] &= ~masks[name]
        self.graphs = store if graphs else None

    @property
    def formula(self) -> np.ndarray:
        return self.formulas[OWNER]

    def decoy_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Same-formula decoy rows of structure m (another metric key); for training, never a held-out
        structure, while validation ranks against every one (other held-out isomers are among the
        hardest competitors)."""
        rows = np.arange(self.lo[m], self.hi[m])
        ok = self.decoy_ok if train else self.usable[DECOY]
        return rows[(self.hashes[DECOY][rows] != self.hashes[OWNER][m]) & ok[rows]]

    def foreign_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Near-mass decoy rows of structure m (another formula, so never its key); for training, never a
        held-out structure, as for `decoy_rows`."""
        rows = np.arange(self.f_lo[m], self.f_hi[m])
        ok = self.foreign_ok if train else self.usable[FOREIGN]
        return rows[ok[rows]]

    def hard_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Hard decoy rows of structure m (another metric key, by construction); for training, never a
        held-out structure, as for `decoy_rows`."""
        rows = np.arange(self.h_lo[m], self.h_hi[m])
        ok = self.hard_ok if train else self.usable[HARD]
        return rows[ok[rows]]

    def _per_source(self, table: list[np.ndarray], src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        out = np.empty((len(src), *table[0].shape[1:]), table[0].dtype)
        for k, t in enumerate(table):
            mask = src == k
            out[mask] = t[rows[mask]]
        return out

    def fp_lengths(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self._per_source(self.fp_len, src, rows)

    def atoms(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self.graphs.atoms(self._per_source(self.graph_rows, src, rows))

    def formula_of(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self._per_source(self.formulas, src, rows)

    def batch(self, src: np.ndarray, rows: np.ndarray, slots: np.ndarray) -> MolBatch:
        """Molecules (source, row) for a batch, into molecule `slots`."""
        order = np.argsort(src, kind="stable")
        src, rows, slots = src[order], rows[order], slots[order]
        fps = FingerprintRows.concat(*(f.gather(rows[src == k]) for k, f in enumerate(self.fps)))
        graph_rows = None if self.graphs is None else self._per_source(self.graph_rows, src, rows)
        return MolBatch(fps, slots, self._per_source(self.hashes, src, rows), self.graphs, graph_rows)


def make_shape(cfg: InverseTrainConfig, entries: int, rows: int, graph_rows: int) -> InverseShape:
    """Spectrum i owns molecule slots i * C .. i * C + C - 1, C = 1 + decoys + foreign: its positive, its
    same-formula decoys, then its near-mass decoys."""
    mols = cfg.batch_mols * (1 + cfg.decoys + cfg.foreign) + 1  # + the dummy slot
    assert max(mols, FP_DIM) <= np.iinfo(np.int16).max, "fp_row, fp_idx and g_mol are int16"
    assert cfg.row_len >= 1 + cfg.max_peaks, "a row must hold a spectrum with max_peaks peaks"
    return InverseShape(spectra=cfg.batch_mols, rows=rows, row_len=cfg.row_len, peaks=cfg.max_peaks, mols=mols,
                        entries=entries, ce_values=MAX_CE_VALUES, graph_rows=graph_rows, graph_row_len=cfg.graph_row_len,
                        cross_peaks=cfg.model.cross_peaks if cfg.model.cross_layers else 0,
                        fragment_cuts=cfg.model.fragment_cuts,
                        fragment_alternatives=cfg.model.fragment_alternatives)


class ContrastiveBatches(IterableDataset):
    """Shuffles training molecules each epoch into batches of `batch_mols`, each molecule with one
    sampled spectrum and up to `decoys` sampled same-formula decoys (`hard` of them its hard decoys).
    Molecules in `downsampled` are sampled at `e180_share` the rate of the others. Every batch draws from
    its own random stream, so a loader worker builds only its own batches and batches do not depend on
    the worker count. The
    training loop sets `epoch` and `skip` (batches already consumed in that epoch, for exact
    resumption) and `shape`."""

    def __init__(self, groups: dict[int, np.ndarray], mols: MoleculeData, spectra: SpectrumStore,
                 cfg: InverseTrainConfig, seed: int, downsampled: np.ndarray | None = None):
        assert cfg.hard <= cfg.decoys, "hard decoys take same-formula decoy slots"
        self.mol_ids = np.array(sorted(groups))
        down = np.isin(self.mol_ids, downsampled if downsampled is not None else [])
        self.kept, self.down = self.mol_ids[~down], self.mol_ids[down]
        self.n_down = round(cfg.e180_share * len(self.down))
        self.groups, self.mols, self.spectra, self.cfg, self.seed = groups, mols, spectra, cfg, seed
        self.shape: InverseShape | None = None
        self.epoch = 0
        self.skip = 0
        self.stop: int | None = None
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.mol_ids) // self.cfg.batch_mols

    def order(self) -> np.ndarray:
        """The epoch's molecules: passes over every kept molecule and a fresh `n_down` of the downsampled
        ones, each pass shuffled, up to the epoch's `len(mol_ids)` (so the share reweights molecules and
        leaves the step count, and every schedule in epochs, as without it)."""
        if self._order is None or self._order[0] != self.epoch:
            rng = np.random.default_rng((self.seed, self.epoch))
            passes, n = [], 0
            while n < len(self.mol_ids):
                mols = self.mol_ids if self.n_down == len(self.down) else np.r_[
                    self.kept, rng.choice(self.down, self.n_down, replace=False)]
                passes.append(rng.permutation(mols))
                n += len(mols)
            self._order = (self.epoch, np.concatenate(passes)[: len(self.mol_ids)])
        return self._order[1]

    def plan(self, b: int) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Batch `b` of the current epoch: molecules, a spectrum of each, the batch's molecules as
        (source, row, slot) in slot order, and the spectra's dropped peaks (`pack_spectra`; None without
        peak dropout)."""
        cfg = self.cfg
        B, C = cfg.batch_mols, 1 + cfg.decoys + cfg.foreign
        chunk = self.order()[b * B : (b + 1) * B]
        rng = np.random.default_rng((self.seed, self.epoch, 1 + b))  # (seed, epoch, 0) would be the order's stream
        spec = [int(rng.choice(self.groups[m])) for m in chunk]
        src, rows, slots = [], [], []
        hashes = self.mols.hashes
        for i, m in enumerate(chunk.tolist()):
            h = self.mols.hard_rows(m) if cfg.hard else np.zeros(0, np.int64)
            h = rng.choice(h, min(cfg.hard, len(h)), replace=False)
            d = self.mols.decoy_rows(m)
            d = d[~np.isin(hashes[DECOY][d], hashes[HARD][h])]  # a hard decoy may also be a random one
            d = rng.choice(d, min(cfg.decoys - len(h), len(d)), replace=False)
            f = self.mols.foreign_rows(m)
            f = rng.choice(f, min(cfg.foreign, len(f)), replace=False)
            n = len(h) + len(d)
            src += [OWNER] + [HARD] * len(h) + [DECOY] * len(d) + [FOREIGN] * len(f)
            rows += [m, *h.tolist(), *d.tolist(), *f.tolist()]
            slots += [i * C, *(i * C + 1 + np.arange(n)).tolist(), *(i * C + 1 + cfg.decoys + np.arange(len(f))).tolist()]
        p = cfg.peak_dropout
        drop = rng.random((len(chunk), cfg.max_peaks)) < p if p > 0 else None
        return chunk, spec, np.array(src), np.array(rows, np.int64), np.array(slots, np.int64), drop

    def build(self, chunk: np.ndarray, spec: list[int], src: np.ndarray, rows: np.ndarray, slots: np.ndarray,
              drop: np.ndarray | None) -> torch.Tensor:
        mols, shape = self.mols, self.shape
        B, C = len(chunk), shape.slots_per_spectrum
        # Beyond the entry capacity (rare): fewer negatives, positives first.
        order = np.argsort(src != OWNER, kind="stable")
        fit = np.cumsum(mols.fp_lengths(src[order], rows[order])) <= shape.entries
        keep = np.sort(order[fit])
        src, rows, slots = src[keep], rows[keep], slots[keep]
        formulas = np.repeat(mols.formula[chunk][:, None], C, 1)
        formulas.reshape(B * C, -1)[slots] = mols.formula_of(src, rows)
        buf, _ = shape.collate(self.spectra, spec, mols.batch(src, rows, slots), target_hash=mols.hashes[OWNER][chunk],
                               drop=drop, formulas=formulas)
        return buf

    def __iter__(self):
        info = get_worker_info()
        for b in range(self.skip, len(self) if self.stop is None else self.stop):
            if info is None or (b - self.skip) % info.num_workers == info.id:
                yield {"index": b, "buf": self.build(*self.plan(b))}


def fit_capacity(ds: ContrastiveBatches, n: int = 256) -> tuple[int, int, int]:
    """Batch capacity from the first `n` batches of epoch 0 (deterministic, so a resumed run gets the
    same shape): fingerprint entries, the `entry_quantile` rounded up to 1024, and spectrum rows and
    graph rows (0 without the graph tower), the most any of them packs into."""
    cfg, mols = ds.cfg, ds.mols
    epoch, ds.epoch = ds.epoch, 0
    plans = [ds.plan(b) for b in range(min(n, len(ds)))]
    ds.epoch = epoch
    entries = np.quantile([mols.fp_lengths(src, rows).sum() for _, _, src, rows, _, _ in plans], cfg.entry_quantile)
    rows_needed = graph_rows = 0
    for _, spec, src, rows, _, drop in plans:
        sizes = spectrum_sizes(ds.spectra, np.asarray(spec), cfg.max_peaks, drop)
        rows_needed = max(rows_needed, int(pack_first_fit(sizes, cfg.row_len, len(sizes))[0].max()) + 1)
        if mols.graphs is not None:
            atoms = mols.atoms(src, rows)
            graph_rows = max(graph_rows, int(pack_first_fit(atoms + 1, cfg.graph_row_len, len(atoms))[0].max()) + 1)
    # Graph rows with a margin: a later batch that overflows them loses its smallest molecules (first-fit
    # decreasing), and a lost positive takes its spectrum out of the loss.
    return -(-int(np.ceil(entries)) // 1024) * 1024, rows_needed, graph_rows + -(-graph_rows * 3 // 100)


def contrastive_loss(out: dict[str, torch.Tensor], scale: torch.Tensor, batch: dict[str, torch.Tensor],
                     cross_weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss and its parts (summed over valid spectra by `stats_names`' order, divided by their count).

    Retrieval: cross-entropy of each valid spectrum's positive (molecule slot i * C for spectrum i)
    against every valid molecule slot not sharing its metric key. Cross head: cross-entropy of the
    positive among the spectrum's own valid slots. A spectrum counts when it and its positive are valid.
    Logits are float32: bf16 would quantise scale * cosine in steps of up to 0.4 at scale 100."""
    spec, mol = out["spec"], out["mol"]
    with torch.autocast("cuda", enabled=False):
        logits = scale * spec.float() @ mol.float().T  # (B, M)
    B, M = logits.shape
    C = (M - 1) // B
    target = torch.arange(B, device=spec.device) * C
    positive = torch.arange(M, device=spec.device)[None, :] == target[:, None]
    valid = batch["mol_valid"]
    exclude = ((batch["mol_hash"][None, :] == batch["target_hash"][:, None]) | ~valid[None, :]) & ~positive
    logits = logits.masked_fill(exclude, -torch.inf)
    counted = batch["spec_valid"] & valid[target]
    w = counted.float() / counted.sum().clamp(min=1)
    bi = torch.where(counted, F.cross_entropy(logits, target, reduction="none"), 0.0)
    stats = [(w * bi).sum(), (w * (logits.argmax(1) == target)).sum()]
    loss = stats[0]
    if "cross" in out:
        own = valid[: B * C].view(B, C)
        x = out["cross"].float().masked_fill(~own & (torch.arange(C, device=spec.device) > 0), -torch.inf)
        zero = torch.zeros(B, dtype=torch.long, device=spec.device)
        ce = torch.where(counted, F.cross_entropy(x, zero, reduction="none"), 0.0)
        stats += [(w * ce).sum(), (w * (x.argmax(1) == 0)).sum()]
        loss = loss + cross_weight * stats[2]
    return loss, torch.stack(stats)


def stats_names(cross: bool) -> list[str]:
    return ["loss", "acc"] + (["cross_loss", "cross_acc"] if cross else [])


class ContrastiveStep(GraphedStep):
    """One optimisation step on a batch buffer; after `warmup` eager steps, one CUDA graph replay.
    Static results: `grad_norm` (before clipping), `diag` (gradient norm per entry of `diag_names`,
    before clipping) and `totals` (the loss function's `n_stats` statistics, then steps, summed since
    the last `totals.zero_()`)."""

    def __init__(self, model: InverseModel, fwd, loss_fn, opts: list[torch.optim.Optimizer], ema: EMA | None,
                 batch: StaticBatch, n_stats: int, max_grad_norm: float = 1.0, warmup: int = 3):
        super().__init__(batch, warmup)  # gradients are allocated inside the graph's own pool and stay there
        self.model, self.fwd, self.loss_fn, self.opts, self.ema = model, fwd, loss_fn, opts, ema
        self.max_grad_norm = max_grad_norm
        self.params = list(model.parameters())
        device = self.params[0].device
        self.grad_norm = torch.zeros((), device=device)
        self.grad_norms = GradNorms(model)
        self.diag_names = self.grad_norms.names
        self.diag = torch.zeros(len(self.diag_names), device=device)
        self.totals = torch.zeros(n_stats + 1, device=device, dtype=torch.float64)

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(self.batch.views)
        loss, stats = self.loss_fn(out, self.model.scale(), self.batch.views)
        loss.backward()
        with torch.no_grad():
            self.diag.copy_(torch.stack(self.grad_norms()))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True))
            for opt in self.opts:
                opt.step()
            if self.ema is not None:
                self.ema.update()
            self.totals += torch.cat([stats.detach(), stats.new_ones(1)]).double()


def usable_spectra(spectra: SpectrumStore, mols: MoleculeData, cfg: InverseTrainConfig) -> np.ndarray:
    """Spectra eligible for training and validation (`eligible_spectra`) whose structure has a graph and
    same-formula decoys."""
    return eligible_spectra(spectra, None, cfg) & ((mols.hi > mols.lo) & mols.usable[OWNER])[spectra.mol_id]


def validation_spectra(spectra: SpectrumStore, mols: MoleculeData, cfg: InverseTrainConfig) -> np.ndarray:
    """The split's validation spectra that are usable (`usable_spectra`)."""
    val = np.load(ROOT / cfg.splits / "val_spectra.npy")
    return val[usable_spectra(spectra, mols, cfg)[val]]


def candidate_smiles(src: np.ndarray, rows: np.ndarray) -> list[str]:
    """SMILES of the structures (source, row)."""
    out = np.empty(len(src), object)
    for k, path in enumerate(TABLES):
        mask = src == k
        if mask.any():
            out[mask] = pl.read_parquet(ROOT / path, columns=["smiles"])["smiles"].gather(rows[mask]).to_numpy()
    return out.tolist()


def isomer_candidates(val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData,
                      per_mol: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The validation spectra (at most `per_mol` per structure, a fixed random subset, of structures with a
    same-formula decoy) and, for each in order, its candidates: (spectra, candidate source, candidate
    row), the candidates of spectrum k being the true structure, then its same-formula decoys, near-mass
    decoys and the hard decoys not among the same-formula ones."""
    rng = np.random.default_rng(0)
    groups = group_by_mol(val_specs, mol_id)
    groups = {m: s for m, s in groups.items() if len(mols.decoy_rows(m, train=False))}  # nothing to rank against
    specs = np.concatenate([rng.choice(s, min(per_mol, len(s)), replace=False) for s in groups.values()])
    src, rows = [], []
    for m in mol_id[specs].tolist():
        d, f, h = mols.decoy_rows(m, train=False), mols.foreign_rows(m, train=False), mols.hard_rows(m, train=False)
        h = h[~np.isin(mols.hashes[HARD][h], mols.hashes[DECOY][d])]
        src.append(np.r_[OWNER, np.full(len(d), DECOY), np.full(len(f), FOREIGN), np.full(len(h), HARD)])
        rows.append(np.r_[m, d, f, h])
    return specs, np.concatenate(src), np.concatenate(rows).astype(np.int64)


# Candidate sets of the validation metrics: prefix -> candidate sources ranked (the true structure's
# among them): same-formula decoys; plus hard decoys; plus near-mass decoys of other formulas.
ISOMER_SETS = {"val": (OWNER, DECOY), "val_hard": (OWNER, DECOY, HARD), "val_mixed": (OWNER, DECOY, FOREIGN)}


def rank_true(score: torch.Tensor, among: torch.Tensor, cand_spec: torch.Tensor, first: torch.Tensor,
              is_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per spectrum, the reciprocal rank (ties count half) and cross-entropy of its true structure (the
    candidate at `first`) by `score` among the candidates `among` (`cand_spec`: each candidate's spectrum)."""
    S = len(first)
    true = score[first]
    other = ~is_true & among
    above = torch.zeros(S, device=score.device).index_add_(0, cand_spec, ((score > true[cand_spec]) & other).float())
    tied = torch.zeros(S, device=score.device).index_add_(0, cand_spec, ((score == true[cand_spec]) & other).float())
    ce = scatter_lse(score.masked_fill(~among, -torch.inf), cand_spec, S) - true
    return 1 / (1 + above + 0.5 * tied), ce


class IsomerEval:
    """Rank of the true structure per held-out spectrum (at most `per_mol` per structure, a fixed random
    subset) by the retrieval score, the cross head and their sum: among all its same-formula decoys
    (`val_isomer_*`, `val_cross_*`, `val_sum_mrr`; `val_mrr` is the sum's with a cross head, else the
    retrieval score's), among those and its hard decoys (`val_hard_*`, `val_hard_mrr` as `val_mrr`), as a
    test query's truth competes with its database relatives, and among the same-formula decoys and its
    near-mass decoys of other formulas (`val_mixed_*`), as a test query mixes formulas.

    Each spectrum's candidates (the true structure, then its decoys) are scored in units of up to C,
    laid out as training batches lay out a spectrum and its slots; batches of units are collated by
    loader workers and run through a GraphedForward."""

    def __init__(self, val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData, spectra: SpectrumStore,
                 shape: InverseShape, per_mol: int, workers: int):
        self.mols, self.spectra, self.shape, self.workers = mols, spectra, shape, workers
        self.specs, self.cand_src, self.cand_row = isomer_candidates(val_specs, mol_id, mols, per_mol)
        self.cand_spec = np.cumsum(self.cand_src == OWNER) - 1  # each spectrum's candidates start with its own
        self.n_cands = np.bincount(self.cand_spec, minlength=len(self.specs))
        self.first = np.r_[0, np.cumsum(self.n_cands)[:-1]]
        self.cand_formula = mols.formula_of(self.cand_src, self.cand_row)
        self.C = C = shape.slots_per_spectrum
        units = [(k, a, min(a + C, self.first[k] + n)) for k, n in enumerate(self.n_cands.tolist())
                 for a in range(int(self.first[k]), int(self.first[k]) + n, C)]
        self.units = np.array(units, np.int64)
        self.plans = self._plan()

    def _fits(self, units: np.ndarray) -> bool:
        sh, m = self.shape, self.mols
        idx = np.concatenate([np.arange(a, b) for _, a, b in units])
        if m.fp_lengths(self.cand_src[idx], self.cand_row[idx]).sum() > sh.entries:
            return False
        sizes = spectrum_sizes(self.spectra, self.specs[units[:, 0]], sh.peaks)
        if (pack_first_fit(sizes, sh.row_len, sh.rows)[0] < 0).any():
            return False
        if not sh.graph_rows:
            return True
        atoms = m.atoms(self.cand_src[idx], self.cand_row[idx])
        return (pack_first_fit(atoms + 1, sh.graph_row_len, sh.graph_rows)[0] >= 0).all()

    def _plan(self) -> list[np.ndarray]:
        """Unit indices per batch: up to `spectra` units, fewer where they would overflow the shape."""
        plans, a = [], 0
        while a < len(self.units):
            b = min(a + self.shape.spectra, len(self.units))
            while not self._fits(self.units[a:b]):
                if b == a + 1:
                    raise ValueError("a frozen candidate scoring unit exceeds the training shape")
                b = a + max(1, (b - a) * 7 // 8)
            plans.append(np.arange(a, b))
            a = b
        return plans

    def __len__(self) -> int:
        return len(self.plans)

    def __getitem__(self, i: int) -> dict:
        units = self.units[self.plans[i]]
        idx = [np.arange(a, b) for _, a, b in units]
        slots = np.concatenate([u * self.C + np.arange(len(x)) for u, x in enumerate(idx)])
        idx = np.concatenate(idx)
        formulas = np.zeros((len(units), self.C, self.cand_formula.shape[1]), self.cand_formula.dtype)
        formulas.reshape(-1, formulas.shape[2])[slots] = self.cand_formula[idx]
        batch = self.mols.batch(self.cand_src[idx], self.cand_row[idx], slots)
        buf, dropped = self.shape.collate(self.spectra, self.specs[units[:, 0]].tolist(), batch, formulas=formulas)
        assert dropped == 0, "an evaluation batch overflowed its graph rows"
        return {"index": i, "buf": buf}

    @torch.no_grad()
    def scores(self, forward: GraphedForward, scale: float, device) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per candidate: the retrieval score and the cross head's logit (None without a cross head)."""
        n = len(self.cand_spec)
        bi = torch.empty(n, device=device)
        cross = torch.empty(n, device=device) if self.shape.cross_peaks else None
        C = self.C
        loader = DataLoader(self, batch_size=None, shuffle=False, num_workers=self.workers, pin_memory=False)
        for item in loader:
            units = self.units[self.plans[item["index"]]]
            out = forward(item["buf"])
            u = torch.from_numpy(np.repeat(np.arange(len(units)), units[:, 2] - units[:, 1])).to(device)
            c = torch.from_numpy(np.concatenate([np.arange(b - a) for _, a, b in units])).to(device)
            dest = torch.from_numpy(np.concatenate([np.arange(a, b) for _, a, b in units])).to(device)
            bi[dest] = scale * (out["spec"][u].float() * out["mol"][u * C + c].float()).sum(-1)
            if cross is not None:
                cross[dest] = out["cross"][u, c].float()
        return bi, cross

    def among(self, prefix: str, device) -> torch.Tensor:
        return torch.from_numpy(np.isin(self.cand_src, ISOMER_SETS[prefix])).to(device)

    @torch.no_grad()
    def __call__(self, forward: GraphedForward, scale: float, device) -> dict[str, float]:
        bi, cross = self.scores(forward, scale, device)
        metrics = {}
        for prefix in ISOMER_SETS:
            among = self.among(prefix, device)
            metrics |= {f"{prefix}_isomer_{k}": v for k, v in self._rank(bi, among, device).items()}
            if cross is not None:
                metrics |= {f"{prefix}_cross_{k}": v for k, v in self._rank(cross, among, device).items()}
                metrics[f"{prefix}_sum_mrr"] = self._rank(bi + cross, among, device)["mrr"]
        for prefix in ("val", "val_hard"):
            metrics[f"{prefix}_mrr"] = metrics[f"{prefix}_sum_mrr" if cross is not None else f"{prefix}_isomer_mrr"]
        metrics["val_decoys"] = float((self.cand_src == DECOY).sum() / len(self.specs))
        metrics["val_hard_decoys"] = float((self.cand_src == HARD).sum() / len(self.specs))
        return metrics

    def ranks(self, score: torch.Tensor, among: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per spectrum: reciprocal rank and cross-entropy of its true structure (`rank_true`)."""
        spec, first, is_true = (torch.from_numpy(a).to(device) for a in (self.cand_spec, self.first, self.cand_src == OWNER))
        return rank_true(score, among, spec, first, is_true)

    def _rank(self, score: torch.Tensor, among: torch.Tensor, device) -> dict[str, float]:
        """MRR and cross-entropy of the true structure among the candidates `among`."""
        rr, ce = self.ranks(score, among, device)
        return {"mrr": rr.mean().item(), "ce": ce.mean().item()}


def kept_from(cfg: InverseTrainConfig, structures: Path = STRUCTURES, *, selection: bool = True) -> dict:
    """The split binding of a run of `cfg` (`casmi.holdout`): its negatives are drawn under its negative-exclusion
    manifest, if any, and its best weights picked by its ranking manifest, if any (not read without `selection`,
    for checks that do not compare it)."""
    manifest = resolve(cfg.ranking_manifest) if cfg.ranking_manifest and selection else None
    return split_binding(ROOT / cfg.splits, resolve(cfg.negative_exclusions) if cfg.negative_exclusions else None,
                         selection=manifest, structures=structures)


def trained_negatives(ckpt: Path, config: dict) -> str:
    """The `negatives` of a split binding of the run of `config` that wrote `ckpt`, for checkpoints written before
    they carried one: from its negative-exclusion manifest as it is now (unverified)."""
    exclusions = config.get("negative_exclusions")
    if not exclusions:
        return ""
    try:
        return file_digest(resolve(exclusions))["sha256"]
    except OSError as error:
        raise ValueError(f"{ckpt} trained under negative exclusions {exclusions}, which cannot be read now "
                         f"({error!r}); its negatives cannot be checked") from error


def init_graph_tower(tower: GraphTower, ckpt: Path, splits: str, binding: dict) -> None:
    """Loads `tower` from a pretraining checkpoint (the whole tower) or a forward checkpoint. From a forward
    model only the molecule encoder is taken, as the tower's graph: the fingerprint MLP and the output start
    fresh, and the learned global token is dropped (the tower's global tokens come from the fingerprint).
    Either must have been kept from what this run (split path `splits`, split binding `binding`) is kept from
    (`casmi.holdout.require_kept_from`), so it has never seen a held-out structure; before checkpoints carried a
    binding, pretraining used MoleculeData's held-out-key masks and forward training no negatives."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    pretrained = "tower" in state
    require_kept_from(ckpt, state, binding, splits, legacy_negatives="" if pretrained else None)
    if pretrained:
        tower.load_state_dict(state["tower"])
        return
    graph = {k.removeprefix("mol."): v for k, v in state["model"].items() if k.startswith("mol.") and k != "mol.global_tok"}
    tower.graph.load_state_dict(graph)
    print(f"tower graph from forward model {ckpt} ({state.get('weights', 'raw')} weights, step {state['step']})", flush=True)


def transfer_common_state(model: torch.nn.Module, path: Path) -> list[str]:
    """Transfer every common tensor exactly; reject shape changes and unexpected source tensors."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    source = state["model"]
    expected = state.get("tensor_shapes")
    actual = {name: list(value.shape) for name, value in source.items()}
    if expected is None or actual != expected:
        raise ValueError("common initialization tensor names/shapes differ from frozen manifest")
    target = model.state_dict()
    for name, value in source.items():
        if name not in target or value.shape != target[name].shape:
            raise ValueError(f"unmatched common initialization tensor: {name}")
    model.load_state_dict(source, strict=False)
    return sorted(source)


def write_run_state(run: Path, status: str, step: int, total: int, best: float, reason: str = "") -> None:
    value = {"status": status, "step": step, "total_steps": total,
             "best": best if math.isfinite(best) else None, "reason": reason}
    temporary = run / "run_state.json.tmp"
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(run / "run_state.json")


def main(argv: list[str] | None = None) -> None:
    session_start = time.monotonic()
    cfg = parse_config(InverseTrainConfig(), argv)
    evaluated = torch.load(ROOT / cfg.evaluate, map_location="cpu", weights_only=False) if cfg.evaluate else None
    if evaluated is not None:
        cfg.model = InverseConfig(**evaluated["config"]["model"])
        cfg.max_peaks = evaluated["config"]["max_peaks"]
    use_expandable_segments()
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    splits = ROOT / cfg.splits
    if cfg.negative_exclusions:
        from casmi.inverse.provenance import verify_corrected_splits
        verify_corrected_splits(ROOT, Path(cfg.negative_exclusions), splits)
    held_out = np.load(splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=cfg.model.mol_tower == "graph", negative_exclusions=cfg.negative_exclusions,
                        enabled_sources=enabled_training_sources(cfg))
    ok = usable_spectra(spectra, mols, cfg)
    train = ok.copy()
    train[np.isin(spectra.mol_id, held_out)] = False
    train[np.load(splits / "train_excluded_spectra.npy")] = False
    val = validation_spectra(spectra, mols, cfg)
    groups = group_by_mol(np.nonzero(train)[0], spectra.mol_id)
    libs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    e180_only = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    ds = ContrastiveBatches(groups, mols, spectra, cfg, cfg.seed, downsampled=e180_only)
    shape = ds.shape = make_shape(cfg, *fit_capacity(ds))
    if cfg.ranking_manifest:
        from casmi.inverse.ranking import ShortlistEval
        isomer_eval = ShortlistEval(Path(cfg.ranking_manifest), spectra, shape, cfg.workers)
    else:
        isomer_eval = IsomerEval(val, spectra.mol_id, mols, spectra, shape, cfg.val_spectra_per_mol, cfg.workers)
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": asdict(shape)}, indent=2))

    steps_per_epoch = len(ds)
    total = int(cfg.epochs * steps_per_epoch)
    model = InverseModel(cfg.model).to(device)
    model.spec.set_seen_libs(spectra.lib_id[train])
    binding = kept_from(cfg)
    if cfg.init_tower:
        assert isinstance(model.mol, GraphTower), "init_tower is a graph tower"
        init_graph_tower(model.mol, ROOT / cfg.init_tower, cfg.splits, binding)
    if evaluated is not None:
        # Validated on this run's held-out data, which it must have been kept from; nothing trains from it here,
        # so how its weights were picked is not inherited.
        require_kept_from(ROOT / cfg.evaluate, evaluated, binding, cfg.splits,
                          legacy_negatives=trained_negatives(ROOT / cfg.evaluate, evaluated["config"]), selection=False)
        model.load_state_dict(evaluated["model"])
        forward = GraphedForward(model, compile_static(model, cfg.compile_mode), StaticBatch(shape, device), torch.bfloat16)
        metrics = isomer_eval(forward, model.scale().item(), device)
        print(" ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
        (run / "eval.json").write_text(json.dumps({"checkpoint": cfg.evaluate} | metrics, indent=2))
        return
    if cfg.init_common:
        transfer_common_state(model, ROOT / cfg.init_common)
        model.spec.set_seen_libs(spectra.lib_id[train])
        torch.manual_seed(cfg.seed)  # added modules must not shift training dropout RNG
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    eval_every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    cross = cfg.model.cross_layers > 0
    metrics_spec = {cfg.select: MetricSpec("max", 0.003)}
    if not cfg.ranking_manifest:
        metrics_spec["val_isomer_ce"] = MetricSpec("min", 0.01)
    if cross and not cfg.ranking_manifest:
        metrics_spec["val_cross_ce"] = MetricSpec("min", 0.01)
    if ema is not None:
        metrics_spec |= {f"ema_{k}": v for k, v in metrics_spec.items()}
    hook = AutoCullHook(metrics_spec, warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience)
    step, best, in_epoch = 0, -math.inf, 0
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("config") != asdict(cfg):
            raise SystemExit(f"{ckpt} recipe differs from the resumed configuration")
        if state.get("shape") != asdict(shape):
            raise SystemExit(f"{ckpt} was written for batch shape {state.get('shape')}, not {asdict(shape)}")
        if changed := binding_changes(state, binding):
            raise SystemExit(f"{ckpt} was kept from other data than this run's splits; differs in {', '.join(changed)}")
        model.load_state_dict(state["model"])
        for opt, s in zip(opts, state["opt"], strict=True):
            opt.load_state_dict(s)
        device_lrs(opts)
        if ema is not None:
            ema.load_state_dict(state["ema"])
        hook.load_state_dict(state["hook"])
        step, best, ds.epoch, in_epoch = state["step"], state["best"], state["epoch"], state["in_epoch"]
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    checkpointer = Checkpointer(ckpt, lambda: {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts], "hook": hook.state_dict(),
        "ema": ema.state_dict() if ema is not None else None, "step": step, "best": best, "epoch": ds.epoch,
        "in_epoch": in_epoch, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        "config": asdict(cfg), "shape": asdict(shape), "split_binding": binding}, cfg.checkpoint_minutes)

    fwd = compile_static(model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    loss_fn = torch.compile(partial(contrastive_loss, cross_weight=cfg.cross_weight), dynamic=False)
    names = stats_names(cross)
    train_step = ContrastiveStep(model, fwd, loss_fn, opts, ema, batch, len(names))
    # A resumed session may evaluate before its three train warmups finish.
    # Keep evaluation eager until it can share the training graph's pool.
    eval_forward = GraphedForward(model, fwd, batch, torch.bfloat16, pool=train_step.graph_pool,
                                 capture_ready=lambda: train_step.graph is not None)
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg) | {'shape': asdict(shape)}, indent=2)}\n```")
    print(f"train {len(groups)} molecules / {int(train.sum())} spectra; val {len(val)} spectra; "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {steps_per_epoch} steps/epoch, "
          f"{total} total; {shape}", flush=True)

    def evaluate() -> dict[str, float]:
        return isomer_eval(eval_forward, model.scale().item(), device)

    write_run_state(run, "running", step, total, best)
    t0 = time.time()
    while step < total:
        if in_epoch >= steps_per_epoch:
            ds.epoch += 1
            in_epoch = 0
        ds.skip = in_epoch
        ds.stop = in_epoch + min(eval_every - step % eval_every, total - step, steps_per_epoch - in_epoch)
        loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=False,
                            **({"prefetch_factor": 2} if cfg.workers else {}))
        for item in loader:
            next_evaluates = (step + 1) % eval_every == 0 or step + 1 == total
            elapsed = time.monotonic() - session_start
            reserve = 60 * cfg.session_eval_reserve_minutes if next_evaluates else 0
            if cfg.session_minutes > 0 and step > 0 and elapsed + reserve >= 60 * cfg.session_minutes:
                checkpointer.maybe_save(force=True)
                checkpointer.close()  # last.pt durable before the state announcing it
                write_run_state(run, "paused", step, total, best)
                writer.close()
                print(f"session paused before step {step + 1}/{total}; evaluation reserve {reserve:.0f}s", flush=True)
                return
            if eval_forward.calls == 0:
                # The evaluation forward's eager warm-up, before the train step's: its cached blocks are
                # released before the step's own warm-up, where after the step's capture they would add
                # to its pool (the evaluation capture then reuses that pool).
                eval_forward(item["buf"])
                torch.cuda.empty_cache()
            scale = lr_at(step, total, warmup, cfg) / cfg.lr
            set_lr_scale(opts, scale)
            train_step(item["buf"])
            step += 1
            in_epoch = item["index"] + 1
            if step % 100 == 0:
                dt = time.time() - t0
                *totals, n = train_step.totals.tolist()
                train_step.totals.zero_()
                for name, v in zip(names, totals, strict=True):
                    writer.add_scalar(f"train/{name}", v / n, step)
                writer.add_scalar("train/grad_norm", train_step.grad_norm.item(), step)
                for name, v in zip(train_step.diag_names, train_step.diag.tolist(), strict=True):
                    writer.add_scalar(name, v, step)
                writer.add_scalar("train/scale", model.scale().item(), step)
                writer.add_scalar("train/lr_scale", scale, step)
                writer.add_scalar("perf/spectra_per_s", 100 * cfg.batch_mols / dt, step)
                writer.add_scalar("perf/steps_per_s", 100 / dt, step)
                if step % 1000 == 0:
                    print(f"step {step} " + " ".join(f"{k} {v / n:.4f}" for k, v in zip(names, totals, strict=True))
                          + f" {100 * cfg.batch_mols / dt:.0f} spectra/s "
                          f"{100 / dt:.1f} steps/s", flush=True)
                t0 = time.time()
            evaluating = step % eval_every == 0 or step == total
            if not evaluating:
                checkpointer.maybe_save()
                if cfg.session_minutes > 0 and time.monotonic() - session_start >= 60 * cfg.session_minutes:
                    checkpointer.maybe_save(force=True)
                    checkpointer.close()
                    write_run_state(run, "paused", step, total, best)
                    writer.close()
                    print(f"session paused safely at step {step}/{total}", flush=True)
                    return
        # Exhausting the bounded iterator shuts down its worker pool before any
        # raw/EMA evaluation creates a new pool, including at the final batch.
        evaluating = step % eval_every == 0 or step == total
        if evaluating:
            metrics = evaluate()
            raw_scores = isomer_eval.last_scores.copy() if cfg.ranking_manifest else None
            candidates = [("raw", metrics[cfg.select], model.state_dict(), raw_scores, dict(metrics))]
            if ema is not None:
                with ema.applied():
                    m = evaluate()
                    ema_scores = isomer_eval.last_scores.copy() if cfg.ranking_manifest else None
                    candidates.append(("ema", m[cfg.select], {k: v.clone() for k, v in model.state_dict().items()},
                                       ema_scores, dict(m)))
                metrics |= {f"ema_{k}": v for k, v in m.items() if not k.endswith("_decoys")}
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, step)
            writer.flush()
            print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
            decision = hook(**{k: metrics[k] for k in metrics_spec})
            with (run / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": step, "metrics": metrics}, allow_nan=False) + "\n")
            kind, selected, weights, selected_scores, selected_metrics = max(candidates, key=lambda c: c[1])
            if selected > best:
                best = selected
                save_atomic({"model": weights, "config": asdict(cfg), "step": step, "weights": kind,
                             "selection": cfg.select, "selection_value": selected,
                             "metrics": selected_metrics, "split_binding": binding}, run / "best.pt")
                if selected_scores is not None:
                    from casmi.forward.ranking import query_ranks
                    scores = isomer_eval.candidates.with_columns(pl.Series("joint_mean", selected_scores))
                    ranks = query_ranks(isomer_eval.queries, isomer_eval.candidates, selected_scores)
                    for name, frame in (("best_scores.parquet", scores), ("best_ranks.parquet", ranks)):
                        temporary = run / (name + ".tmp")
                        frame.write_parquet(temporary)
                        temporary.replace(run / name)
                    temporary = run / "best_metrics.json.tmp"
                    temporary.write_text(json.dumps({"step": step, "weights": kind, "selection": cfg.select,
                                                     "selection_value": selected,
                                                     "metrics": selected_metrics}, indent=2, allow_nan=False) + "\n")
                    temporary.replace(run / "best_metrics.json")
            t0 = time.time()
        checkpointer.maybe_save(force=evaluating)
        if evaluating and decision.should_cull:
            print(f"AUTOCULL step {step}: {decision.reason}", flush=True)
            checkpointer.close()
            write_run_state(run, "culled", step, total, best, decision.reason)
            writer.close()
            sys.exit(AUTOCULL_EXIT)
        if step >= total:
            break
        if cfg.session_minutes > 0 and time.monotonic() - session_start >= 60 * cfg.session_minutes:
            checkpointer.maybe_save(force=True)
            checkpointer.close()
            write_run_state(run, "paused", step, total, best)
            writer.close()
            print(f"session paused safely at step {step}/{total}", flush=True)
            return
    checkpointer.maybe_save(force=True)
    checkpointer.close()
    write_run_state(run, "completed", step, total, best)
    writer.close()
    print(f"done step {step}, best {cfg.select} {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
