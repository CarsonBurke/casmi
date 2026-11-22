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

import hashlib
import json
import math
import sys
import time
import uuid
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.likelihood import scatter_lse
from casmi.holdout import (
    STRUCTURES,
    binding_changes,
    initialised_binding,
    require_kept_from,
    resolve,
    split_binding,
)
from casmi.inverse.annotate import N_ELEMENTS, formula_counts
from casmi.inverse.data import (
    FingerprintRows,
    FingerprintStore,
    InverseShape,
    MolBatch,
    key_hash,
    pack_first_fit,
    spectrum_sizes,
)
from casmi.inverse.model import FP_DIM, GraphTower, InverseConfig, InverseModel
from casmi.inverse.objectives import SUPERVISED_STATS, SIGReg, supervised_contrastive_loss
from casmi.inverse.regularization import make_inverse_optimizers
from casmi.molgraph import GraphStore, graph_cache
from casmi.receipt import differences, file_digest
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, SpectrumStore
from casmi.tb import SummaryWriter
from casmi.training import (
    EMA,
    GradNorms,
    device_lrs,
    eligible_spectra,
    ema_decay,
    group_by_mol,
    lr_at,
    set_lr_scale,
)

ROOT = Path(__file__).resolve().parents[3]
AUTOCULL_EXIT = 3
# The npx slice's domain conditionings (label -> domain; "": the spectra's own, timsTOF).
NPX_DOMAINS = {"native": "", "qtof": "qtof", "unknown": "unknown"}
# Model config fields a run started from a whole model (`init_model`) may set apart from it: training recipe and
# serving conditioning, no tensor.
RECIPE_FIELDS = ("dropout", "lib_dropout", "domain_dropout", "serve_domain")


@dataclass
class InverseTrainConfig:
    model: InverseConfig = field(default_factory=InverseConfig)
    splits: str = "data/splits"
    negative_exclusions: str = ""  # audited exact metric-key exclusion masks for all negative tables
    run_dir: str = "runs/inverse/base"
    epochs: float = 7.0  # validation peaks by epoch 7; longer runs memorise (MRR falls, CE rises)
    lr: float = 5e-4
    weight_decay: float = 0.05
    fp_weight_decay: float = 0.0  # explicit AdamW decay of the raw fingerprint projection only
    fp_bit_dropout: float = 0.0  # training-only dropout of sparse log1p count amplitudes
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
    # And this many its mined decoys (`data/decoys/mined.parquet`: the structures of its mass window, of any formula,
    # an inverse model ranks highest for its spectra), best first, taking same-formula decoy slots like `hard`.
    mined: int = 0
    # Whether the mined decoys are negatives of the retrieval loss too, or of the cross head alone (`v3_mined8x`:
    # the cross head alone).
    mined_retrieval: bool = True
    # Near-mass decoys of other formulas per spectrum (casmi.data.foreign): what a test query also
    # retrieves. Spectrum i owns 1 + decoys + foreign molecule slots.
    foreign: int = 0
    # "contrastive" (the batch layout above) or "lists": each spectrum ranks its structure among a list of
    # `list_size` same-formula rivals of the kind a test query's shortlist holds (`casmi.inverse.lists`).
    objective: str = "contrastive"
    list_size: int = 24  # molecules per list: the group's structures, then their rivals
    list_groups: int = 64  # formula groups per batch (batch_mols spectra in all)
    group_spectra: int = 4  # spectra per group: of distinct training structures of the formula where there are
    list_hard: float = 0.5  # share of a list's rival slots taken from the current model's mined rivals
    list_generated: float = 0.6  # share of the other rival slots taken from the generator's products
    list_inv_weight: float = 0.5  # list cross-entropy of the retrieval score alone, relative to the joint score's
    list_cross_weight: float = 0.5  # list cross-entropy of the cross head alone
    batch_weight: float = 0.25  # in-batch retrieval cross-entropy against every molecule of the batch
    refresh_steps: int = 0  # mine rivals with the current model every this many steps (from step 0); 0: never
    refresh_keep: int = 32  # mined rivals kept per structure
    refresh_spectra: int = 2  # training spectra per structure whose mean embedding mines its rivals
    # A training structure's chance of anchoring a group: (1 - b) uniform + b uniform over its novelty bin
    # (`casmi.inverse.novelty`, `novelty` its table), so that structures far from the rest of training count as
    # much as the familiar ones a test truth rarely is.
    novelty: str = ""
    novelty_balance: float = 0.0
    # A whole model to start from (its "model" weights; the model config must be identical): optimisers, EMA and
    # schedule start fresh. It must have been kept from what this run is kept from (`casmi.holdout`).
    init_model: str = ""
    # Validate spectra conditioned as test spectra (every library as `unseen_lib`, as `casmi.inverse.score`
    # serves them) instead of their own libraries.
    serving_condition: bool = False
    # Also validate (not select on) the held-out structures' enveda-np-examples spectra, timsTOF natural products of
    # a library without training spectra (the test's), at most this many per structure (0: not), conditioned as
    # test spectra with their own domain, as qtof and as the unknown domain (`npx_{native,qtof,unknown}_*`).
    npx_spectra_per_mol: int = 0
    cross_weight: float = 1.0  # the cross head's loss, relative to the retrieval loss
    iso_infonce_weight: float = 0.0
    csls_alpha: float = 0.0
    csls_topk: int = 0
    sigreg_weight: float = 0.0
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
    staged_batches: str = ""  # signed, losslessly compressed contrastive training inputs
    staged_selection_sha256: str = ""  # manifest of fixed native selection inputs under staged_batches
    staged_ema_epochs: list[int] = field(default_factory=list)  # selected epoch numbers for staged EMA-only selection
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


OBJECTIVE_DEFAULTS = {"iso_infonce_weight": 0.0, "csls_alpha": 0.0, "csls_topk": 0, "sigreg_weight": 0.0,
                      "fp_weight_decay": 0.0, "fp_bit_dropout": 0.0, "mined": 0, "mined_retrieval": True,
                      "objective": "contrastive", "list_size": 24, "list_groups": 64, "group_spectra": 4,
                      "list_hard": 0.5, "list_generated": 0.6, "list_inv_weight": 0.5, "list_cross_weight": 0.5,
                      "batch_weight": 0.25, "refresh_steps": 0, "refresh_keep": 32, "refresh_spectra": 2,
                      "novelty": "", "novelty_balance": 0.0, "init_model": "", "serving_condition": False,
                      "npx_spectra_per_mol": 0, "staged_batches": "", "staged_selection_sha256": "",
                      "staged_ema_epochs": []}


def canonical_objective_config(config: dict | None):
    if config is None:
        return None
    return OBJECTIVE_DEFAULTS | config


def supervised_enabled(cfg: InverseTrainConfig) -> bool:
    return bool(cfg.iso_infonce_weight or cfg.csls_alpha or cfg.sigreg_weight)


def validate_objective_config(cfg: InverseTrainConfig) -> None:
    for name in ("iso_infonce_weight", "csls_alpha", "sigreg_weight", "fp_weight_decay", "fp_bit_dropout"):
        value = getattr(cfg, name)
        if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if cfg.fp_bit_dropout >= 1:
        raise ValueError("fp_bit_dropout must be less than one")
    if not isinstance(cfg.csls_topk, int) or isinstance(cfg.csls_topk, bool) or cfg.csls_topk < 0:
        raise ValueError("csls_topk must be a nonnegative integer")
    if cfg.mined and not cfg.mined_retrieval and supervised_enabled(cfg):
        raise ValueError("cross-only mined decoys are not implemented for the supervised objectives")
    if cfg.objective not in ("contrastive", "lists"):
        raise ValueError(f"unknown objective {cfg.objective}")
    if cfg.staged_batches and (cfg.objective != "contrastive" or cfg.refresh_steps):
        raise ValueError("staged inputs require statically sampled contrastive batches")
    if cfg.staged_selection_sha256 and (not cfg.staged_batches or cfg.ranking_manifest or cfg.npx_spectra_per_mol):
        raise ValueError("staged selection requires a signed native isomer read")
    if cfg.staged_ema_epochs and (not cfg.staged_selection_sha256 or cfg.ema_epochs <= 0 or cfg.init_model
            or any(not isinstance(epoch, int) or isinstance(epoch, bool) or not 1 <= epoch <= cfg.epochs
                   for epoch in cfg.staged_ema_epochs)):
        raise ValueError("EMA-only selection requires a signed native selection cache and valid whole epochs")
    if cfg.objective == "lists":
        if supervised_enabled(cfg) or cfg.hard or cfg.mined or cfg.foreign:
            raise ValueError("the list objective samples its own rivals; contrastive options do not apply")
        if cfg.batch_mols != cfg.list_groups * cfg.group_spectra or cfg.group_spectra >= cfg.list_size:
            raise ValueError("lists need batch_mols = list_groups * group_spectra and group_spectra < list_size")
        if cfg.model.mol_tower != "graph" or cfg.ranking_manifest:
            raise ValueError("the list objective is for the graph tower, validated on isomer sets")
        for name in ("list_hard", "list_generated", "novelty_balance"):
            if not 0 <= getattr(cfg, name) <= 1:
                raise ValueError(f"{name} is a share")
        if cfg.novelty_balance and not cfg.novelty:
            raise ValueError("novelty_balance needs the novelty table")
        if not cfg.negative_exclusions:
            # Stored keys alone let held-out-equivalent mined and generated rows through.
            raise ValueError("the list objective trains on mined and generated decoys: it needs an audited manifest")
    if cfg.select.startswith("npx"):  # npx structures are evaluation queries: logged, never selected on
        raise ValueError(f"select {cfg.select} would pick weights on evaluation queries")


# Molecule sources: corpus structures, same-formula decoys, near-mass decoys, hard same-formula decoys, mined decoys
# (a model's best-ranked structures of each structure's mass window, `casmi.data.mined`) and generated decoys (the
# candidate generator's near-isomers of each structure, `casmi.data.generated`).
OWNER, DECOY, FOREIGN, HARD, MINED, GENERATED = 0, 1, 2, 3, 4, 5
# The structure table of each source, in that order, and its fingerprint store.
TABLES = ("data/corpus/structures.parquet", "data/decoys/decoys.parquet", "data/decoys/foreign.parquet",
          "data/decoys/hard.parquet", "data/decoys/mined.parquet", "data/decoys/generated_far.parquet")
FP_STORES = ("data/corpus/fp", "data/decoys/fp", "data/decoys/foreign_fp", "data/decoys/hard_fp",
             "data/decoys/mined_fp", "data/decoys/generated_far_fp")
# Decoy tables owned row by row by a structure (column mol_id), and each negative table's name in a
# negative-exclusion manifest (`casmi.inverse.exclusions`).
OWNED = (FOREIGN, HARD, MINED, GENERATED)
EXCLUSION_NAMES = {DECOY: "decoys", FOREIGN: "foreign", HARD: "hard", MINED: "mined", GENERATED: "generated"}


def owner_ranges(mol_id: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) row ranges per structure of a table sorted by mol_id."""
    counts = np.bincount(mol_id, minlength=n)
    hi = np.cumsum(counts)
    return hi - counts, hi


def table_arrays(table: Path, cache) -> dict[str, np.ndarray]:
    """Per row of a structure table: its metric key's hash (`hash`), formula (`formula`), row in the graph `cache`
    (`graph_row`) and heavy atoms there (`atoms`; 0: no graph). Tens of millions of rows, so computed once per
    version of the table (`casmi.cache.file_arrays`) and generation of the graph cache."""
    from casmi.cache import file_arrays
    from casmi.inverse.annotate import ELEMENTS

    def compute() -> dict[str, np.ndarray]:
        t = pl.read_parquet(table, columns=["key", "formula", "smiles"])
        rows = cache.rows(t["smiles"])
        uniq, inverse = np.unique(rows, return_inverse=True)  # in cache order: the records are read from disk
        return {"hash": np.array([key_hash(k) for k in t["key"].to_list()], np.int64),
                "formula": formula_counts(t["formula"].to_list()), "graph_row": rows,
                "atoms": GraphStore.cached(cache).atoms(uniq)[inverse].astype(np.uint8)}

    generation = cache.generation()
    if generation is None:  # the cache's first rows: nothing identifies them until they are written
        return compute()
    return file_arrays(cache.root.parent / f"table_arrays_{'.'.join(ELEMENTS)}_{cache.root.name}.{generation}", table,
                       compute)


def enabled_training_sources(cfg: InverseTrainConfig) -> tuple[int, ...]:
    # Historical isomer evaluation reads foreign/hard lists even when not sampled
    # for training. Frozen shortlist evaluation owns its own candidate mapping.
    extra = (*((MINED,) if cfg.mined or cfg.objective == "lists" else ()),
             *((GENERATED,) if cfg.objective == "lists" else ()))
    if not cfg.ranking_manifest:
        return OWNER, DECOY, FOREIGN, HARD, *extra
    return (OWNER, DECOY, *((FOREIGN,) if cfg.foreign else ()), *((HARD,) if cfg.hard else ()), *extra)


class MoleculeData:
    """Molecules by source (OWNER corpus structures, DECOY same-formula decoys, FOREIGN near-mass decoys
    of other formulas, HARD the structure's most similar isomers, MINED its model-mined competitors, GENERATED the
    candidate generator's near-isomers of it): fingerprints, graphs (for the graph tower), metric-key hashes and
    formulas (the cross head's annotations), with each structure's decoys of every kind.

    Structures in `held_out` (mol ids: validation and evaluation-query structures) are never trained as
    decoys of any kind (by metric key): as negatives they would be trained as wrong answers, depressing exactly the
    scores the validation and the evaluation measure (a hidden-test truth is a decoy only by chance).
    Validation ranks against them unless a signed selection mask withholds them (`train=False`)."""

    def __init__(self, held_out: np.ndarray, graphs: bool, negative_exclusions: str | Path | None = None,
                 enabled_sources: tuple[int, ...] = (OWNER, DECOY, FOREIGN, HARD)):
        enabled = frozenset(enabled_sources)
        if not {OWNER, DECOY} <= enabled or not enabled <= set(range(len(TABLES))):
            raise ValueError("enabled molecule sources require owners/decoys and known source IDs")
        self.enabled_sources = enabled
        structures = pl.read_parquet(ROOT / TABLES[OWNER], columns=["mol_id", "formula"])
        assert (structures["mol_id"].to_numpy() == np.arange(structures.height)).all()
        decoys = pl.read_parquet(ROOT / TABLES[DECOY], columns=["formula"]).with_row_index("row")
        n = structures.height
        ranges = decoys.group_by("formula").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
        r = structures.select("mol_id", "formula").join(ranges, on="formula", how="left").sort("mol_id")
        self.lo = r["lo"].fill_null(0).to_numpy().astype(np.int64)
        self.hi = r["hi"].fill_null(0).to_numpy().astype(np.int64)
        empty = FingerprintStore(np.empty(0, np.int16), np.empty(0, np.uint8), np.zeros(1, np.int64))
        self.fps = [FingerprintStore.load(ROOT / path) if source in enabled else empty
                    for source, path in enumerate(FP_STORES)]
        self.fp_len = [np.diff(f.off) for f in self.fps]
        cache = graph_cache()
        store = GraphStore.cached(cache)
        # Per table row: metric-key hash, formula, graph row and atoms (cached per table version, `table_arrays`).
        # Structures without a graph (casmi.molgraph) are neither trained on nor decoys, for either tower, so that
        # the fingerprint and graph towers are validated on the same candidate sets.
        self.hashes, self.formulas, self.graph_rows, self.usable = [], [], [], []
        self.owned, self.same_formula = {}, {}
        for source, table in enumerate(TABLES):
            if source in enabled:
                arrays = table_arrays(ROOT / table, cache)
                assert len(self.fp_len[source]) == len(arrays["hash"]), f"{FP_STORES[source]} does not match {table}"
            else:
                arrays = {"hash": np.zeros(0, np.int64), "formula": np.zeros((0, N_ELEMENTS), np.int16),
                          "graph_row": np.zeros(0, np.int64), "atoms": np.zeros(0, np.uint8)}
            self.hashes.append(arrays["hash"])
            self.formulas.append(arrays["formula"])
            self.graph_rows.append(arrays["graph_row"])
            self.usable.append(arrays["atoms"] > 0)
            if source in OWNED:
                self._load_owned(source, source in enabled, n)
        self.f_lo, self.f_hi = self.owned[FOREIGN][:2]
        self.h_lo, self.h_hi = self.owned[HARD][:2]
        self.ok = {source: self.usable[source] & ~np.isin(self.hashes[source], self.hashes[OWNER][held_out])
                   for source in EXCLUSION_NAMES}
        self.decoy_ok, self.foreign_ok, self.hard_ok = self.ok[DECOY], self.ok[FOREIGN], self.ok[HARD]
        self.selection_ok = self.usable.copy()
        if negative_exclusions:
            from casmi.inverse.provenance import negative_masks_and_selection
            names = {source: name for source, name in EXCLUSION_NAMES.items() if source in enabled}
            masks, selection = negative_masks_and_selection(
                ROOT, Path(negative_exclusions), held_out,
                {name: len(self.ok[source]) for source, name in names.items()},
                {name: TABLES[source] for source, name in names.items()},
            )
            for source, name in names.items():
                self.ok[source] &= ~masks[name]
                if name in selection:
                    self.selection_ok[source] = self.usable[source] & ~selection[name]
        self.graphs = store if graphs else None

    def _load_owned(self, source: int, enabled: bool, n: int) -> None:
        """An owned decoy table's owner ranges and same-formula rows (none if not enabled)."""
        if not enabled:
            self.owned[source] = (np.zeros(n, np.int64), np.zeros(n, np.int64), None)
            self.same_formula[source] = np.zeros(0, bool)
            return
        path = ROOT / TABLES[source]
        schema = pl.read_parquet_schema(path)
        t = pl.read_parquet(path, columns=["mol_id", *(["same_formula"] if "same_formula" in schema else [])])
        owner = t["mol_id"].to_numpy().astype(np.int64)
        # An extended generated table (`casmi.data.generated --far`) is its base's rows, then its far rows, each
        # sorted by owner.
        order = None if t["mol_id"].is_sorted() else np.argsort(owner, kind="stable")
        self.owned[source] = (*owner_ranges(owner, n), order)
        self.same_formula[source] = (t["same_formula"].to_numpy() if "same_formula" in t.columns else
                                     (self.formulas[source] == self.formulas[OWNER][owner]).all(1))

    @property
    def formula(self) -> np.ndarray:
        return self.formulas[OWNER]

    def decoy_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Same-formula decoy rows of structure m (another metric key); for training, never a held-out
        structure. Validation uses its own exclusions when the manifest supplies them."""
        rows = np.arange(self.lo[m], self.hi[m])
        ok = self.ok[DECOY] if train else self.selection_ok[DECOY]
        return rows[(self.hashes[DECOY][rows] != self.hashes[OWNER][m]) & ok[rows]]

    def owned_rows(self, source: int, m: int, train: bool = True, same_formula: bool = False) -> np.ndarray:
        """Rows of structure m in an owned decoy table (another metric key than m's), in the table's order (best
        first for the mined ones); for training, never a held-out structure, as for `decoy_rows`; with
        `same_formula`, only those of m's formula."""
        lo, hi, order = self.owned[source]
        rows = np.arange(lo[m], hi[m]) if order is None else order[lo[m] : hi[m]]
        keep = (self.ok[source] if train else self.selection_ok[source])[rows]
        keep &= self.hashes[source][rows] != self.hashes[OWNER][m]
        if same_formula:
            keep &= self.same_formula[source][rows]
        return rows[keep]

    def foreign_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Near-mass decoy rows of structure m (another formula, so never its key)."""
        return self.owned_rows(FOREIGN, m, train)

    def hard_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Hard decoy rows of structure m (another metric key, by construction)."""
        return self.owned_rows(HARD, m, train)

    def mined_rows(self, m: int, train: bool = True) -> np.ndarray:
        """Mined decoy rows of structure m, best first."""
        return self.owned_rows(MINED, m, train)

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
                        fragment_alternatives=cfg.model.fragment_alternatives,
                        cross_only=bool(cfg.mined and not cfg.mined_retrieval),
                        formula_metadata=bool(cfg.iso_infonce_weight or cfg.sigreg_weight))


def staged_batch_recipe(cfg: InverseTrainConfig) -> dict:
    """The native batch recipe apart from input delivery settings."""
    recipe = asdict(cfg)
    for key in ("workers", "staged_batches", "staged_selection_sha256", "staged_ema_epochs",
                "session_eval_reserve_minutes"):
        recipe.pop(key)
    return recipe


class StagedContrastiveInputs:
    """Read the native flat buffers produced before a GPU lease."""

    def __init__(self, directory: Path, cfg: InverseTrainConfig, shape: InverseShape, binding: dict,
                 steps_per_epoch: int):
        self.directory = directory
        encoded = (directory / "manifest.json").read_bytes()
        manifest = json.loads(encoded)
        self.digest = hashlib.sha256(encoded).hexdigest()
        self.start, self.stop = manifest["start_step"], manifest["stop_step"]
        self.target = manifest.get("target_stop_step", self.stop)
        self.steps_per_epoch = steps_per_epoch
        self.batch_bytes = shape.layout()[1]
        expected = {"format": 1, "codec": "lz4", "shape": shape.record(), "batch_bytes": self.batch_bytes,
                    "binding": binding, "recipe": staged_batch_recipe(cfg), "steps_per_epoch": steps_per_epoch}
        manifest["recipe"].pop("session_eval_reserve_minutes", None)
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("staged inputs describe a different training recipe, split or shape")
        self.files = manifest["outputs"]
        if not 0 <= self.start < self.stop <= self.target or set(self.files) != {
            f"{i:08d}.lz4" for i in range(self.start, self.stop)
        }:
            raise ValueError("staged inputs have missing or extra batch indices")

    def read(self, step: int) -> torch.Tensor:
        import pyarrow as pa

        from casmi.inverse.provenance import file_stat

        name = f"{step:08d}.lz4"
        if name not in self.files:
            raise ValueError(f"staged input is missing for update {step}")
        recorded = self.files[name]
        relative = Path(recorded.get("path", name))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"staged input path leaves the spool: {relative}")
        path = self.directory / relative
        if file_stat(path) != recorded["stat"]:
            raise ValueError(f"staged input changed: {path}")
        compressed = path.read_bytes()
        decoded = pa.decompress(compressed, decompressed_size=self.batch_bytes, codec="lz4")
        return torch.frombuffer(decoded, dtype=torch.uint8)

    def batches(self, start: int, stop: int, workers: int):
        """Read in order with bounded background decoding in the trainer process."""
        width = min(max(workers, 1), 2)
        with ThreadPoolExecutor(max_workers=width) as pool:
            pending = deque(pool.submit(self.read, i) for i in range(start, min(start + width, stop)))
            for i in range(start, stop):
                buffer = pending.popleft().result()
                if i + width < stop:
                    pending.append(pool.submit(self.read, i + width))
                yield {"index": i % self.steps_per_epoch, "buf": buffer}


class ContrastiveBatches(IterableDataset):
    """Shuffles training molecules each epoch into batches of `batch_mols`, each molecule with one
    sampled spectrum and up to `decoys` sampled same-formula decoys (`mined` of them its mined decoys, `hard`
    its hard decoys).
    Molecules in `downsampled` are sampled at `e180_share` the rate of the others. Every batch draws from
    its own random stream, so a loader worker builds only its own batches and batches do not depend on
    the worker count. The
    training loop sets `epoch` and `skip` (batches already consumed in that epoch, for exact
    resumption) and `shape`."""

    def __init__(self, groups: dict[int, np.ndarray], mols: MoleculeData, spectra: SpectrumStore,
                 cfg: InverseTrainConfig, seed: int, downsampled: np.ndarray | None = None):
        assert cfg.hard + cfg.mined <= cfg.decoys, "hard and mined decoys take same-formula decoy slots"
        self.mol_ids = np.array(sorted(groups))
        down = np.isin(self.mol_ids, downsampled if downsampled is not None else [])
        self.kept, self.down = self.mol_ids[~down], self.mol_ids[down]
        self.n_down = round(cfg.e180_share * len(self.down))
        self.groups, self.mols, self.spectra, self.cfg, self.seed = groups, mols, spectra, cfg, seed
        self.shape: InverseShape | None = None
        self.epoch = 0
        self.skip = 0
        self.stop: int | None = None
        self.staged: StagedContrastiveInputs | None = None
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
            if cfg.mined:
                g = self.mols.mined_rows(m)
                g = rng.choice(g, min(cfg.mined, len(g)), replace=False)
                taken = hashes[MINED][g]  # one structure can be a decoy of several kinds
            else:
                g = taken = np.zeros(0, np.int64)
            h = self.mols.hard_rows(m) if cfg.hard else np.zeros(0, np.int64)
            h = h[~np.isin(hashes[HARD][h], taken)]
            h = rng.choice(h, min(cfg.hard, len(h)), replace=False)
            d = self.mols.decoy_rows(m)
            d = d[~np.isin(hashes[DECOY][d], np.r_[hashes[HARD][h], taken])]
            d = rng.choice(d, min(cfg.decoys - len(h) - len(g), len(d)), replace=False)
            f = self.mols.foreign_rows(m) if cfg.foreign else np.zeros(0, np.int64)
            f = f[~np.isin(hashes[FOREIGN][f], taken)]
            f = rng.choice(f, min(cfg.foreign, len(f)), replace=False)
            n = len(g) + len(h) + len(d)
            src += [OWNER] + [MINED] * len(g) + [HARD] * len(h) + [DECOY] * len(d) + [FOREIGN] * len(f)
            rows += [m, *g.tolist(), *h.tolist(), *d.tolist(), *f.tolist()]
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
        cross_only = slots[src == MINED] if shape.cross_only else None
        buf, _ = shape.collate(self.spectra, spec, mols.batch(src, rows, slots), target_hash=mols.hashes[OWNER][chunk],
                               drop=drop, formulas=formulas, cross_only=cross_only)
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
                     cross_weight: float, *, iso_infonce_weight: float = 0.0,
                     csls_alpha: float = 0.0, csls_topk: int = 0,
                     sigreg_weight: float = 0.0, sigreg: SIGReg | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss and its parts (summed over valid spectra by `stats_names`' order, divided by their count).

    Retrieval: cross-entropy of each valid spectrum's positive (molecule slot i * C for spectrum i)
    against every valid molecule slot not sharing its metric key nor marked `mol_cross_only`. Cross head: cross-entropy of the
    positive among the spectrum's own valid slots. A spectrum counts when it and its positive are valid.
    Logits are float32: bf16 would quantise scale * cosine in steps of up to 0.4 at scale 100."""
    if iso_infonce_weight or csls_alpha or sigreg_weight:
        return supervised_contrastive_loss(
            out, scale, batch, cross_weight, iso_infonce_weight=iso_infonce_weight,
            csls_alpha=csls_alpha, csls_topk=csls_topk, sigreg_weight=sigreg_weight, sigreg=sigreg)
    spec, mol = out["spec"], out["mol"]
    with torch.autocast("cuda", enabled=False):
        logits = scale * spec.float() @ mol.float().T  # (B, M)
    B, M = logits.shape
    C = (M - 1) // B
    target = torch.arange(B, device=spec.device) * C
    positive = torch.arange(M, device=spec.device)[None, :] == target[:, None]
    valid = batch["mol_valid"]
    exclude = ((batch["mol_hash"][None, :] == batch["target_hash"][:, None]) | ~valid[None, :]) & ~positive
    if "mol_cross_only" in batch:
        exclude = exclude | batch["mol_cross_only"][None, :]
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


def stats_names(cross: bool, *, supervised: bool = False) -> list[str]:
    return ["loss", "acc"] + (["cross_loss", "cross_acc"] if cross else []) + (SUPERVISED_STATS if supervised else [])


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
    decoys and the hard decoys not among the same-formula ones, then (where loaded) its same-formula mined and
    generated decoys not among those. A structure's spectra are consecutive and have the same candidates."""
    rng = np.random.default_rng(0)
    groups = group_by_mol(val_specs, mol_id)
    groups = {m: s for m, s in groups.items() if len(mols.decoy_rows(m, train=False))}  # nothing to rank against
    specs = np.concatenate([rng.choice(s, min(per_mol, len(s)), replace=False) for s in groups.values()])
    src, rows = [], []
    for m in mol_id[specs].tolist():
        d, f, h = mols.decoy_rows(m, train=False), mols.foreign_rows(m, train=False), mols.hard_rows(m, train=False)
        h = h[~np.isin(mols.hashes[HARD][h], mols.hashes[DECOY][d])]
        seen = np.r_[mols.hashes[DECOY][d], mols.hashes[HARD][h]]
        extra_src, extra_rows = [], []
        for source in (MINED, GENERATED):
            if source in mols.enabled_sources:
                g = mols.owned_rows(source, m, train=False, same_formula=True)
                hashes = mols.hashes[source][g]
                _, first = np.unique(hashes, return_index=True)
                keep = np.sort(first[~np.isin(hashes[first], seen)])
                extra_src.append(np.full(len(keep), source))
                extra_rows.append(g[keep])
                seen = np.r_[seen, hashes[keep]]
        src.append(np.r_[OWNER, np.full(len(d), DECOY), np.full(len(f), FOREIGN), np.full(len(h), HARD), *extra_src])
        rows.append(np.r_[m, d, f, h, *extra_rows])
    return specs, np.concatenate(src), np.concatenate(rows).astype(np.int64)


# Candidate sets of the validation metrics: prefix -> candidate sources ranked (the true structure's
# among them): same-formula decoys; plus hard decoys; plus near-mass decoys of other formulas; and the same-formula
# candidates of every kind a test query's shortlist holds (database isomers, model-mined and generated ones), where
# the mined and generated decoys are loaded.
ISOMER_SETS = {"val": (OWNER, DECOY), "val_hard": (OWNER, DECOY, HARD), "val_mixed": (OWNER, DECOY, FOREIGN),
               "val_sf": (OWNER, DECOY, HARD, MINED, GENERATED)}
# Cross-head weights of the summed score also reported (`val_sum{w}_mrr`): the plain sum is not the best mix.
CROSS_WEIGHTS = (2.0, 4.0)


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
    test query's truth competes with its database relatives, among the same-formula decoys and its
    near-mass decoys of other formulas (`val_mixed_*`), as a test query mixes formulas, and, with the mined and
    generated decoys loaded, among the same-formula candidates of every kind (`val_sf_*`, `val_sf_mrr`).

    Each spectrum's candidates (the true structure, then its decoys) are scored in units of up to C,
    laid out as training batches lay out a spectrum and its slots; batches of units are collated by
    loader workers and run through a GraphedForward. With shared lists (`InverseShape.pairs`) the spectra of a
    structure, whose candidates are the same, share each unit (`unit_specs`): its molecules are encoded once
    for all of them. `prefix` names the metrics of another population than the validation split."""

    def __init__(self, val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData, spectra: SpectrumStore,
                 shape: InverseShape, per_mol: int, workers: int, prefix: str = ""):
        self.mols, self.spectra, self.shape, self.workers, self.prefix = mols, spectra, shape, workers, prefix
        self.specs, self.cand_src, self.cand_row = isomer_candidates(val_specs, mol_id, mols, per_mol)
        self.cand_spec = np.cumsum(self.cand_src == OWNER) - 1  # each spectrum's candidates start with its own
        self.n_cands = np.bincount(self.cand_spec, minlength=len(self.specs))
        self.first = np.r_[0, np.cumsum(self.n_cands)[:-1]]
        self.cand_formula = mols.formula_of(self.cand_src, self.cand_row)
        self.C = C = shape.slots_per_spectrum
        # Spectra sharing a unit: consecutive spectra of one structure, as many as a batch's spectra per unit.
        per_unit = shape.spectra // shape.max_units if shape.pairs else 1
        owner = self.cand_row[self.first]
        leads = [k for k in range(len(self.specs))
                 if k == 0 or owner[k] != owner[k - 1] or (k - self._lead(k, owner)) % per_unit == 0]
        units, self.unit_specs = [], []
        for j, k in enumerate(leads):
            end = leads[j + 1] if j + 1 < len(leads) else len(self.specs)
            n = int(self.n_cands[k])
            for a in range(int(self.first[k]), int(self.first[k]) + n, C):
                units.append((k, a, min(a + C, self.first[k] + n)))
                self.unit_specs.append(np.arange(k, end))
        self.units = np.array(units, np.int64)
        self.plans = self._plan()
        self.staged: StagedContrastiveInputs | None = None

    def staged_binding(self, split: dict) -> dict:
        digest = hashlib.sha256()
        for values in (self.specs, self.cand_src, self.cand_row, self.units, *self.plans):
            digest.update(str((values.shape, values.dtype.str)).encode())
            digest.update(np.ascontiguousarray(values))
        return {"split": split, "selection_plan": digest.hexdigest()}

    def _lead(self, k: int, owner: np.ndarray) -> int:
        """The first spectrum of spectrum k's structure."""
        while k > 0 and owner[k - 1] == owner[k]:
            k -= 1
        return k

    def _rows(self, plan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A batch's spectrum rows: (spectrum of each, its unit within the batch)."""
        specs = getattr(self, "unit_specs", None)
        if specs is None:  # one spectrum per unit
            return self.units[plan, 0], np.arange(len(plan))
        rows = [specs[u] for u in plan.tolist()]
        return np.concatenate(rows), np.repeat(np.arange(len(plan)), [len(r) for r in rows])

    def _fits(self, plan: np.ndarray) -> bool:
        sh, m = self.shape, self.mols
        units = self.units[plan]
        idx = np.concatenate([np.arange(a, b) for _, a, b in units])
        if m.fp_lengths(self.cand_src[idx], self.cand_row[idx]).sum() > sh.entries:
            return False
        rows, _ = self._rows(plan)
        if len(rows) > sh.spectra:
            return False
        sizes = spectrum_sizes(self.spectra, self.specs[rows], sh.peaks)
        if (pack_first_fit(sizes, sh.row_len, sh.rows)[0] < 0).any():
            return False
        if not sh.graph_rows:
            return True
        atoms = m.atoms(self.cand_src[idx], self.cand_row[idx])
        return (pack_first_fit(atoms + 1, sh.graph_row_len, sh.graph_rows)[0] >= 0).all()

    def _plan(self) -> list[np.ndarray]:
        """Unit indices per batch: up to `max_units` units, fewer where they would overflow the shape."""
        plans, a = [], 0
        while a < len(self.units):
            b = min(a + self.shape.max_units, len(self.units))
            while not self._fits(np.arange(a, b)):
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
        rows, row_unit = self._rows(self.plans[i])
        idx = [np.arange(a, b) for _, a, b in units]
        slots = np.concatenate([u * self.C + np.arange(len(x)) for u, x in enumerate(idx)])
        idx = np.concatenate(idx)
        unit_formulas = np.zeros((len(units), self.C, self.cand_formula.shape[1]), self.cand_formula.dtype)
        unit_formulas.reshape(-1, unit_formulas.shape[2])[slots] = self.cand_formula[idx]
        batch = self.mols.batch(self.cand_src[idx], self.cand_row[idx], slots)
        pair_mol = None
        if self.shape.pairs:
            pair_mol = np.full((len(units), self.C), -1, np.int64)
            pair_mol.reshape(-1)[slots] = slots
            pair_mol = pair_mol[row_unit]
        else:
            assert len(rows) == len(units), "without shared lists each spectrum owns its unit"
        buf, dropped = self.shape.collate(self.spectra, self.specs[rows].tolist(), batch,
                                          formulas=unit_formulas[row_unit], pair_mol=pair_mol)
        assert dropped == 0, "an evaluation batch overflowed its graph rows"
        return {"index": i, "buf": buf}

    @torch.no_grad()
    def scores(self, forward: GraphedForward, scale: float, device) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per candidate: the retrieval score and the cross head's logit (None without a cross head)."""
        n = len(self.cand_spec)
        bi = torch.empty(n, device=device)
        cross = torch.empty(n, device=device) if self.shape.cross_peaks else None
        C = self.C
        if self.staged is None:
            loader = DataLoader(self, batch_size=None, shuffle=False, num_workers=self.workers, pin_memory=False)
        else:
            loader = self.staged.batches(0, len(self), self.workers)
        for item in loader:
            plan = self.plans[item["index"]]
            units = self.units[plan]
            rows, row_unit = self._rows(plan)
            out = forward(item["buf"])
            length = (units[:, 2] - units[:, 1])[row_unit]
            r = np.repeat(np.arange(len(rows)), length)
            c = np.concatenate([np.arange(L) for L in length.tolist()])
            u = row_unit[r]
            # Spectrum k's candidate at the unit's offset into its lead spectrum's candidates.
            dest = self.first[rows[r]] + units[u, 1] - self.first[units[u, 0]] + c
            r, c, u, dest = (torch.from_numpy(x).to(device) for x in (r, c, u, dest))
            bi[dest] = scale * (out["spec"][r].float() * out["mol"][u * C + c].float()).sum(-1)
            if cross is not None:
                cross[dest] = out["cross"][r, c].float()
        return bi, cross

    def among(self, prefix: str, device) -> torch.Tensor:
        return torch.from_numpy(np.isin(self.cand_src, ISOMER_SETS[prefix])).to(device)

    def sets(self) -> list[str]:
        """The candidate sets measured: those whose sources are loaded."""
        loaded = self.mols.enabled_sources
        return [k for k, sources in ISOMER_SETS.items() if k != "val_sf" or {MINED, GENERATED} <= loaded]

    @torch.no_grad()
    def __call__(self, forward: GraphedForward, scale: float, device) -> dict[str, float]:
        bi, cross = self.scores(forward, scale, device)
        metrics = {}
        for prefix in self.sets():
            among = self.among(prefix, device)
            metrics |= {f"{prefix}_isomer_{k}": v for k, v in self._rank(bi, among, device).items()}
            if cross is not None:
                metrics |= {f"{prefix}_cross_{k}": v for k, v in self._rank(cross, among, device).items()}
                metrics[f"{prefix}_sum_mrr"] = self._rank(bi + cross, among, device)["mrr"]
                for w in CROSS_WEIGHTS:
                    metrics[f"{prefix}_sum{w:g}_mrr"] = self._rank(bi + w * cross, among, device)["mrr"]
            metrics[f"{prefix}_mrr"] = metrics[f"{prefix}_sum_mrr" if cross is not None else f"{prefix}_isomer_mrr"]
        metrics.pop("val_mixed_mrr", None)
        metrics["val_decoys"] = float((self.cand_src == DECOY).sum() / len(self.specs))
        metrics["val_hard_decoys"] = float((self.cand_src == HARD).sum() / len(self.specs))
        if "val_sf" in self.sets():
            metrics["val_sf_decoys"] = float(np.isin(self.cand_src, (DECOY, HARD, MINED, GENERATED)).sum() / len(self.specs))
        if self.prefix:
            metrics = {k.replace("val", self.prefix, 1): v for k, v in metrics.items()}
        return metrics

    def ranks(self, score: torch.Tensor, among: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per spectrum: reciprocal rank and cross-entropy of its true structure (`rank_true`)."""
        spec, first, is_true = (torch.from_numpy(a).to(device) for a in (self.cand_spec, self.first, self.cand_src == OWNER))
        return rank_true(score, among, spec, first, is_true)

    def _rank(self, score: torch.Tensor, among: torch.Tensor, device) -> dict[str, float]:
        """MRR and cross-entropy of the true structure among the candidates `among`."""
        rr, ce = self.ranks(score, among, device)
        return {"mrr": rr.mean().item(), "ce": ce.mean().item()}


@contextmanager
def conditioned(model: InverseModel, serving: bool, domain: str = ""):
    """Spectra conditioned as test spectra (every library as `unseen_lib`, the domain as `domain`, "": their own)
    inside the block, with `serving`; the buffers are updated in place, so captured graphs see it."""
    encoder = model.spec
    if not serving:
        yield
        return
    seen, domain_as = encoder.lib_seen.clone(), encoder.domain_as.clone()
    try:
        encoder.lib_seen.zero_()
        encoder.condition_domain_as(domain)
        yield
    finally:
        encoder.lib_seen.copy_(seen)
        encoder.domain_as.copy_(domain_as)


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


def training_input(cfg: InverseTrainConfig) -> tuple[SpectrumStore, MoleculeData, np.ndarray, np.ndarray]:
    """Load exactly the measured populations and candidate views used by training and model selection."""
    spectra = SpectrumStore()
    splits = ROOT / cfg.splits
    if cfg.negative_exclusions:
        from casmi.inverse.provenance import verify_corrected_splits

        verify_corrected_splits(ROOT, Path(cfg.negative_exclusions), splits)
    held_out = np.load(splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=cfg.model.mol_tower == "graph", negative_exclusions=cfg.negative_exclusions,
                        enabled_sources=enabled_training_sources(cfg))
    usable = usable_spectra(spectra, mols, cfg)
    train = usable & ~np.isin(spectra.mol_id, held_out)
    train[np.load(splits / "train_excluded_spectra.npy")] = False
    val = np.load(splits / "val_spectra.npy")
    return spectra, mols, train, val[usable[val]]


def training_checkpoint(model, opts, hook, ema, cfg, shape, binding, progress) -> dict:
    return {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts], "hook": hook.state_dict(),
        "ema": ema.state_dict() if ema is not None else None, "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
        "config": asdict(cfg), "shape": shape.record(), "split_binding": binding, **progress,
    }


def restore_training_checkpoint(ckpt: Path, model, opts, hook, ema, cfg, shape, binding) -> dict:
    """Restore the complete training cursor after checking the recipe, packing and physical split."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    previous = canonical_objective_config(state.get("config"))
    # ContrastiveBatches assigns its fixed per-index RNG stream independently
    # of the worker count. Prefetch concurrency can change when resuming.
    if previous is not None and cfg.objective == "contrastive":
        previous["workers"] = cfg.workers
        previous["staged_batches"] = cfg.staged_batches
        if not previous["staged_selection_sha256"]:
            previous["staged_selection_sha256"] = cfg.staged_selection_sha256
        if cfg.staged_ema_epochs and not previous["staged_ema_epochs"]:
            previous["staged_ema_epochs"] = cfg.staged_ema_epochs
        if cfg.staged_selection_sha256:
            previous["session_eval_reserve_minutes"] = cfg.session_eval_reserve_minutes
    if previous != asdict(cfg):
        raise SystemExit(f"{ckpt} recipe differs from the resumed configuration")
    if state.get("shape") != shape.record():
        raise SystemExit(f"{ckpt} was written for batch shape {state.get('shape')}, not {shape.record()}")
    if changed := binding_changes(state, binding):
        raise SystemExit(f"{ckpt} was kept from other data than this run's splits; differs in {', '.join(changed)}")
    model.load_state_dict(state["model"])
    for opt, s in zip(opts, state["opt"], strict=True):
        opt.load_state_dict(s)
    device_lrs(opts)
    if ema is not None:
        ema.load_state_dict(state["ema"])
    hook.load_state_dict(state["hook"])
    torch.set_rng_state(state["rng_cpu"])
    if next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(state["rng_cuda"])
    return {k: state[k] for k in ("step", "best", "epoch", "in_epoch", "attempt") if k in state}


def main(argv: list[str] | None = None) -> None:
    session_start = time.monotonic()
    cfg = parse_config(InverseTrainConfig(), argv)
    validate_objective_config(cfg)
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

    spectra, mols, train, val = training_input(cfg)
    cfg.model.n_adducts = len(spectra.adducts)
    groups = group_by_mol(np.nonzero(train)[0], spectra.mol_id)
    libs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    e180_only = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    lists = cfg.objective == "lists"
    if lists:
        from casmi.inverse import lists as list_objective
        mol_ids = np.array(sorted(groups))
        weights = list_objective.anchor_weights(mol_ids, cfg, e180_only, ROOT)
        ds = list_objective.ListBatches(groups, mols, spectra, cfg, cfg.seed, weights)
        shape = ds.shape = list_objective.list_shape(cfg, *list_objective.fit_list_capacity(ds))
    else:
        ds = ContrastiveBatches(groups, mols, spectra, cfg, cfg.seed, downsampled=e180_only)
        shape = ds.shape = make_shape(cfg, *fit_capacity(ds))
    if cfg.ranking_manifest:
        from casmi.inverse.ranking import ShortlistEval
        isomer_eval = ShortlistEval(Path(cfg.ranking_manifest), spectra, shape, cfg.workers)
    else:
        isomer_eval = IsomerEval(val, spectra.mol_id, mols, spectra, shape, cfg.val_spectra_per_mol, cfg.workers)
    npx_eval = None
    if cfg.npx_spectra_per_mol:
        held_out = np.load(ROOT / cfg.splits / "train_excluded_mols.npy")
        ok = usable_spectra(spectra, mols, cfg)
        npx = ok & (spectra.lib_id == LIB_INDEX["enveda-np-examples"]) & np.isin(spectra.mol_id, held_out)
        npx_eval = IsomerEval(np.flatnonzero(npx), spectra.mol_id, mols, spectra, shape, cfg.npx_spectra_per_mol,
                              cfg.workers, prefix="npx")

    def validate(forward: GraphedForward, scale: float) -> dict[str, float]:
        """The validation metrics (as test spectra are conditioned, with `serving_condition`) and the npx slice's."""
        with conditioned(model, cfg.serving_condition, cfg.model.serve_domain):
            metrics = isomer_eval(forward, scale, device)
        if npx_eval is not None:
            for label, domain in NPX_DOMAINS.items():
                with conditioned(model, True, domain):
                    metrics |= {k.replace("npx", f"npx_{label}", 1): v
                                for k, v in npx_eval(forward, scale, device).items() if not k.endswith("_decoys")}
        return metrics
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": shape.record()}, indent=2))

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
        model.eval()
        forward = GraphedForward(model, compile_static(model, cfg.compile_mode), StaticBatch(shape, device), torch.bfloat16)
        metrics = validate(forward, model.scale().item())
        print(" ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
        (run / "eval.json").write_text(json.dumps({"checkpoint": cfg.evaluate} | metrics, indent=2))
        return
    if cfg.init_model:
        # The whole model, kept from what this run is kept from; a run under an audited manifest started from one
        # trained under weaker exclusions its manifest contains records those (`initialised_binding`).
        initial = torch.load(ROOT / cfg.init_model, map_location="cpu", weights_only=False)
        architecture = {k: v for k, v in asdict(cfg.model).items() if k not in RECIPE_FIELDS}
        recorded = asdict(InverseConfig(**initial["config"]["model"]))  # fields added since at their defaults
        if changed := differences({k: recorded[k] for k in architecture}, architecture):
            raise ValueError(f"{cfg.init_model} has another model architecture; differs in {', '.join(changed)}")
        binding = initialised_binding(ROOT / cfg.init_model, initial, binding, cfg.splits,
                                      legacy_negatives=trained_negatives(ROOT / cfg.init_model, initial["config"]),
                                      exclusions=resolve(cfg.negative_exclusions) if cfg.negative_exclusions else None)
        model.load_state_dict(initial["model"])
        model.spec.set_seen_libs(spectra.lib_id[train])
        print(f"model from {cfg.init_model} ({initial.get('weights', 'raw')} weights, step {initial['step']}); "
              f"negatives recorded as {binding['negatives'] or 'held-out-key masks'}", flush=True)
        del initial
    if cfg.init_common:
        transfer_common_state(model, ROOT / cfg.init_common)
        model.spec.set_seen_libs(spectra.lib_id[train])
        torch.manual_seed(cfg.seed)  # added modules must not shift training dropout RNG
    opts = make_inverse_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    eval_every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    eval_steps = sorted({e * steps_per_epoch for e in cfg.staged_ema_epochs} | {total}) \
        if cfg.staged_ema_epochs else [*range(eval_every, total, eval_every), total]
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
    attempt = uuid.uuid4().hex  # a fresh start's; a resumed run continues its checkpoint's
    ckpt = run / "last.pt"
    if ckpt.exists():
        cursor = restore_training_checkpoint(ckpt, model, opts, hook, ema, cfg, shape, binding)
        step, best, ds.epoch, in_epoch = cursor["step"], cursor["best"], cursor["epoch"], cursor["in_epoch"]
        attempt = cursor.get("attempt", attempt)
    if cfg.staged_batches:
        ds.staged = StagedContrastiveInputs(ROOT / cfg.staged_batches, cfg, shape, binding, steps_per_epoch)
        if ds.staged.target != total or (step < total and not ds.staged.start <= step < ds.staged.stop):
            raise ValueError("the staged prefix must contain the next durable update and bind the complete schedule")
        print(f"staged inverse inputs [{ds.staged.start}, {ds.staged.stop}) {ds.staged.digest}", flush=True)
        if cfg.staged_selection_sha256:
            selection = ds.staged.directory / "selection"
            isomer_eval.staged = StagedContrastiveInputs(selection, cfg, shape, isomer_eval.staged_binding(binding),
                                                       len(isomer_eval))
            if (isomer_eval.staged.digest != cfg.staged_selection_sha256
                    or (isomer_eval.staged.start, isomer_eval.staged.stop) != (0, len(isomer_eval))):
                raise ValueError("staged selection differs from the sealed complete native isomer read")
            print(f"staged inverse selection {len(isomer_eval)} {isomer_eval.staged.digest}", flush=True)
        if cfg.staged_ema_epochs:
            max_evaluations = hook.state_dict()["evaluations"] + len(eval_steps) - bisect_right(eval_steps, step)
            if max_evaluations >= cfg.cull_warmup + cfg.cull_patience:
                raise ValueError("EMA-only selection cannot bypass an active cull decision")
            if math.isfinite(best):
                saved_best = torch.load(run / "best.pt", map_location="cpu", weights_only=False, mmap=True)
                if (saved_best["weights"] != "ema" or not 0 < saved_best["step"] <= step
                        or saved_best["selection_value"] != best or binding_changes(saved_best, binding)):
                    raise ValueError("EMA-only selection requires a matching earlier best EMA checkpoint")
                del saved_best
    checkpointer = Checkpointer(
        ckpt, lambda: training_checkpoint(model, opts, hook, ema, cfg, shape, binding,
                                          {"step": step, "best": best, "epoch": ds.epoch,
                                           "in_epoch": in_epoch, "attempt": attempt}), cfg.checkpoint_minutes)

    forward_model = partial(model, return_raw=True) if cfg.sigreg_weight else model
    fwd = compile_static(forward_model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    regularizer = SIGReg(256).to(device) if cfg.sigreg_weight else None
    if lists:
        loss_fn = torch.compile(partial(list_objective.list_loss, inv_weight=cfg.list_inv_weight,
                                        cross_weight=cfg.list_cross_weight, batch_weight=cfg.batch_weight), dynamic=False)
        names = list_objective.STATS
    else:
        loss_fn = torch.compile(partial(
            contrastive_loss, cross_weight=cfg.cross_weight, iso_infonce_weight=cfg.iso_infonce_weight,
            csls_alpha=cfg.csls_alpha, csls_topk=cfg.csls_topk, sigreg_weight=cfg.sigreg_weight,
            sigreg=regularizer), dynamic=False)
        names = stats_names(cross, supervised=supervised_enabled(cfg))
    train_step = ContrastiveStep(model, fwd, loss_fn, opts, ema, batch, len(names))
    # A resumed session may evaluate before its three train warmups finish.
    # Keep evaluation eager until it can share the training graph's pool.
    eval_forward = GraphedForward(model, fwd, batch, torch.bfloat16, pool=train_step.graph_pool,
                                 capture_ready=lambda: train_step.graph is not None)
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg) | {'shape': shape.record()}, indent=2)}\n```")
    print(f"train {len(groups)} molecules / {int(train.sum())} spectra; val {len(val)} spectra; "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {steps_per_epoch} steps/epoch, "
          f"{total} total; {shape}", flush=True)

    def evaluate() -> dict[str, float]:
        return validate(eval_forward, model.scale().item())

    def pause(message: str) -> None:
        checkpointer.maybe_save(force=True)
        checkpointer.close()  # last.pt durable before the state announcing it
        write_run_state(run, "paused", step, total, best)
        writer.close()
        print(message, flush=True)

    def selected(metrics: dict[str, float], kind: str) -> tuple:
        return kind, metrics[cfg.select], {k: v.clone() for k, v in model.state_dict().items()}, \
            isomer_eval.last_scores.copy() if cfg.ranking_manifest else None, dict(metrics)

    def keep_best(candidates: list[tuple]) -> None:
        nonlocal best
        kind, value, weights, selected_scores, selected_metrics = max(candidates, key=lambda c: c[1])
        if value <= best:
            return
        best = value
        save_atomic({"model": weights, "config": asdict(cfg), "step": step, "weights": kind,
                     "selection": cfg.select, "selection_value": value,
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
                                             "selection_value": value,
                                             "metrics": selected_metrics}, indent=2, allow_nan=False) + "\n")
            temporary.replace(run / "best_metrics.json")

    def record(metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, step)
        writer.flush()
        print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, "metrics": metrics}, allow_nan=False) + "\n")

    write_run_state(run, "running", step, total, best)
    if step == 0 and cfg.init_model:
        # The starting model's validation, the paired baseline of every later one (its EMA is itself); it is a
        # candidate for the best weights like any other.
        t_eval = time.time()
        metrics = evaluate()
        if cfg.serving_condition and cfg.model.serve_domain:
            # The initialiser as it was served (its own domain): its row of serve_domain may never have been trained,
            # so the served baseline is this one, logged beside the serve_domain one.
            with conditioned(model, True, ""):
                metrics |= {f"native_{k}": v for k, v in isomer_eval(eval_forward, model.scale().item(), device).items()
                            if not k.endswith("_decoys")}
        torch.cuda.empty_cache()
        record(metrics)
        keep_best([selected(metrics, "init")])
        print(f"initial evaluation {time.time() - t_eval:.0f}s", flush=True)
    refresh = cfg.refresh_steps if lists else 0
    if lists:
        ds.rivals = list_objective.Rivals.latest(run, attempt, step)
    t0 = time.time()
    while step < total:
        next_selection = eval_steps[bisect_right(eval_steps, step)]
        if cfg.staged_batches and step == ds.staged.stop:
            previous_stage = ds.staged
            following_stage = StagedContrastiveInputs(ROOT / cfg.staged_batches, cfg, shape, binding, steps_per_epoch)
            if (following_stage.start != previous_stage.start or following_stage.target != total
                    or following_stage.stop < previous_stage.stop
                    or any(following_stage.files.get(k) != v for k, v in previous_stage.files.items())):
                raise ValueError("an already published staged input changed")
            if following_stage.stop == previous_stage.stop:
                pause(f"session paused at staged input boundary {step}/{total}")
                return
            ds.staged = following_stage
            print(f"extended staged inverse inputs to {ds.staged.stop} {ds.staged.digest}", flush=True)
        if refresh and (ds.rivals is None or step % refresh == 0 and ds.rivals.step != step):
            if cfg.session_minutes > 0 and step > 0 and \
                    time.monotonic() - session_start + 60 * cfg.session_eval_reserve_minutes >= 60 * cfg.session_minutes:
                pause(f"session paused before mining rivals at step {step}/{total}")
                return
            t_mine = time.time()
            ds.rivals = list_objective.mine_rivals(model, ds, cfg, device, step, cfg.workers)
            ds.rivals.save(list_objective.Rivals.path(run, attempt, step))
            torch.cuda.empty_cache()
            counts = ds.rivals.hi - ds.rivals.lo
            writer.add_scalar("perf/mine_seconds", time.time() - t_mine, step)
            print(f"mined rivals at step {step} in {time.time() - t_mine:.0f}s: {counts[ds.mol_ids].mean():.1f} per "
                  f"structure", flush=True)
            t0 = time.time()
        if in_epoch >= steps_per_epoch:
            ds.epoch += 1
            in_epoch = 0
        ds.skip = in_epoch
        ds.stop = in_epoch + min(next_selection - step, steps_per_epoch - in_epoch,
                                 refresh - step % refresh if refresh else total)
        if cfg.staged_batches:
            ds.stop = min(ds.stop, in_epoch + ds.staged.stop - step)
            loader = ds.staged.batches(step, step + ds.stop - ds.skip, cfg.workers)
        else:
            loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=False,
                                **({"prefetch_factor": 2} if cfg.workers else {}))
        for item in loader:
            next_evaluates = step + 1 == next_selection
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
            evaluating = step == next_selection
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
        evaluating = step == next_selection
        decision = None
        if evaluating:
            metrics, candidates = {}, []
            if not cfg.staged_ema_epochs:
                metrics = evaluate()
                candidates.append(selected(metrics, "raw"))
            if ema is not None:
                with ema.applied():
                    m = evaluate()
                    candidates.append(selected(m, "ema"))
                metrics |= {f"ema_{k}": v for k, v in m.items() if not k.endswith("_decoys")}
            record(metrics)
            if not cfg.staged_ema_epochs:
                decision = hook(**{k: metrics[k] for k in metrics_spec})
            keep_best(candidates)
            t0 = time.time()
        checkpointer.maybe_save(force=evaluating)
        if decision is not None and decision.should_cull:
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
