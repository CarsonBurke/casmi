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

Batches are assembled on the GPU (`casmi.inverse.collate`) from compact stores built once per content by a CPU-only
step (`casmi.inverse.store`), which runs of the same data share; the host only plans each batch, while the previous
step runs, so no loader processes are involved:

    uv run python -m casmi.inverse.store --config <config.json>  # CPU only; once per data, not per run
    uv run python -m casmi.inverse.train --set run_dir=runs/inverse/base

Each finished epoch appends its input proof to `<run_dir>/inputs.jsonl` (`casmi.input_digest`): the digest of the
batch plans it trained on and of the prepared batch bytes the step read. A replay of the run (same code, data and
config) must write the same records; `python -m casmi.input_digest <run>/inputs.jsonl <replay>/inputs.jsonl` checks.
"""

from __future__ import annotations

import faulthandler
import json
import math
import os
import sys
import time
import uuid
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from casmi.autocull import AutoCullHook, CullDecision, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.cuda_graph import (
    GraphedForward,
    GraphedStep,
    StaticBatch,
    compile_static,
    compiled,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.forward.likelihood import scatter_lse
from casmi.holdout import (
    STRUCTURES,
    binding_changes,
    initialised_binding,
    require_kept_from,
    resolve,
    split_binding,
)
from casmi.input_digest import InputDigest, plan_key
from casmi.inverse.annotate import N_ELEMENTS, formula_counts
from casmi.inverse.collate import DeviceCollator, HostCollator, MoleculeStore, SpectrumSide
from casmi.inverse.data import (
    FingerprintRows,
    FingerprintStore,
    InverseShape,
    MolBatch,
    key_hash,
    pack_first_fit,
)
from casmi.inverse.model import FP_DIM, GraphTower, InverseConfig, InverseModel, SpectrumEncoder
from casmi.inverse.objectives import SUPERVISED_STATS, BitHead, SIGReg, supervised_contrastive_loss
from casmi.inverse.regularization import make_inverse_optimizers
from casmi.molgraph import GraphStore, graph_cache
from casmi.receipt import differences, file_digest
from casmi.spectra import LIB_INDEX, LIBS, MAX_CE_VALUES, SpectrumStore
from casmi.tb import SummaryWriter
from casmi.training import (
    EMA,
    SCHEDULES,
    GradNorms,
    device_lrs,
    eligible_spectra,
    ema_decay,
    grad_norm,
    group_by_mol,
    lr_at,
    make_optimizers,
    set_lr_scale,
)

ROOT = Path(__file__).resolve().parents[4]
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
    # modded-nanogpt's Muon treatment of the transformer blocks (`casmi.inverse.regularization.muon_parity`): Q, K and
    # V orthogonalised separately, and c_proj's rate twice c_fc's.
    muon_parity: bool = False
    # Durations in epochs. ema_epochs > 0: also evaluate an exponential moving average of the weights
    # over about this many epochs; the better of the two is kept.
    ema_epochs: float = 0.5
    warmup_epochs: float = 2.0
    min_lr_frac: float = 0.05
    # The decay after warm-up (`casmi.training.lr_at`): "cosine" over every later step, or "wsd", the lr held until
    # the last `decay_epochs`, then 1 - sqrt of their elapsed share down to min_lr_frac.
    schedule: str = "cosine"
    decay_epochs: float = 0.0
    # Optimiser groups (modded-nanogpt's split): with adam_io the input projections and the embedding outputs
    # (`casmi.inverse.model.io_matrices`) step in AdamW instead of Muon; scalar gains and residual weights
    # (parameters with `p.scalar = True`) step at scalar_lr_mult times lr in their own AdamW group.
    adam_io: bool = False
    scalar_lr_mult: float = 1.0
    max_grad_norm: float = 1.0  # the global gradient norm is clipped to this; inf: no clipping
    eval_every_epochs: float = 1.0
    # Epoch selection: evaluate the raw and the EMA weights at the ends of these whole epochs and at the last step
    # (instead of every eval_every_epochs), keep each as a checkpoint, select the best of all, never cull. Empty: raw
    # and EMA on the eval grid, with culling.
    ema_selection_epochs: list[int] = field(default_factory=list)
    # More epochs of epoch selection, evaluated and selected like ema_selection_epochs' (configs that once logged
    # them apart still list them here).
    ema_eval_epochs: list[int] = field(default_factory=list)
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
    # And this many its switch decoys (`casmi.data.switch_decoys`: structures one formula- and valence-preserving
    # 2-switch from it, the edit search's own move, `casmi.generate.switch`), drawn uniformly, taking same-formula
    # decoy slots like `hard`: the negatives that differ from the truth by one edit.
    switch_decoys: int = 0
    # Whether the mined decoys are negatives of the retrieval loss too, or of the cross head alone (`v3_mined8x`:
    # the cross head alone).
    mined_retrieval: bool = True
    # Near-mass decoys of other formulas per spectrum (casmi.data.foreign): what a test query also
    # retrieves. Spectrum i owns 1 + decoys + foreign molecule slots.
    foreign: int = 0
    # Of the same-formula decoy slots, this many hold training structures of the positive's formula measured in the
    # same acquisition domain as its sampled spectrum (prior-matched negatives: a domain's chemistry prior cannot
    # separate them from the positive), the rest random decoys, as are any the domain's pool cannot fill.
    matched_negatives: int = 0
    # Fixed same-formula slots by corpus mol_id, indexed into the audited negative tables.
    negative_plan: str = ""
    negative_plan_sha256: str = ""
    # Structure folds (`structure_fold`: of each structure's metric-key hash) for cross-fitting: with
    # `structure_fold` = k >= 0 the run trains on spectra whose structure is outside fold k (a source prior's fit,
    # `InverseConfig.source_prior`); its validation is the usual one, which no run trains on, and with
    # `fit_structures` the held-out fold's training structures are also ranked (`oof_*`).
    structure_folds: int = 2
    structure_fold: int = -1
    # Source priors, one per structure fold (priors[k] trained with structure_fold = k), frozen and added to every
    # training logit of both heads (logit adjustment): the logit of spectrum i and molecule j is offset by the prior
    # of j's structure fold, which never trained on j (for i's own structure, the prior of i's fold, which never
    # trained on i). Evaluation, selection and serving read the model alone.
    priors: list[str] = field(default_factory=list)
    # Training structures (a fixed random subset, a spectrum each) also ranked at every evaluation among their
    # same-formula decoys (`fit_*` metrics: the in-sample side of the train/validation gap); with `structure_fold`,
    # as many of the held-out fold's training structures too (`oof_*`: the same population out of sample). 0: none.
    fit_structures: int = 0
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
    # An auxiliary head on the spectrum embedding (`casmi.inverse.objectives.BitHead`) predicting the switch
    # fingerprint bits (`casmi.generate.switch.fingerprint`) of each training spectrum's structure, from `aux_bits` (a
    # `casmi.data.switch_decoys` bits file); its mean binary cross-entropy over the bits enters the loss at
    # `aux_weight`. A training device only: the head is not part of the model.
    aux_bits: str = ""
    aux_weight: float = 0.0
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
    workers: int = 12  # loader processes of the list objective's batches and rival mining (contrastive: none)
    # Where the spectrum side of the batch stores lives (`casmi.inverse.collate.SpectrumSide`): in its memory-mapped
    # part files, each batch's few peaks and annotations gathered by the host (True), or on the GPU, which costs the
    # step ~4.5 GB of device memory (S0's shape no longer fits a 32 GB card).
    spectra_on_host: bool = True
    # Where the molecule side lives (`casmi.inverse.collate.MoleculeStore`): on the GPU (False: every candidate's
    # fingerprint entries, graph records and fragments, 8.2 GiB of the S1 control's 15.4 GiB peak), or in the parts'
    # memory maps (True), each batch's molecules gathered by the host into the plan's upload. The batches are the same
    # byte for byte either way. True saves device memory, not host memory: the parts (8.3 GiB at S1) must then stay in
    # the page cache, which a job's memory cap is charged for. Under host memory pressure the kernel reclaims them
    # (host-wide, whatever the job's cap) and each batch's gather degrades to random 4 KiB reads from disk: measured
    # 2-5 s a batch of 4096 molecules from the 0.8 GiB owner part, 7-10 s from the 7.5 GiB decoy part, against
    # ~0.25 s of CPU, on a loaded host (2026-11-23). Opt in only where the parts stay cached.
    molecules_on_host: bool = False
    # With `molecules_on_host`, the parts' values read once into the process's memory (anon, which reclaim cannot
    # drop from a GPU scope: no swap) rather than left in their maps: a host store that holds its step rate under
    # host memory pressure, for the parts' size in host memory. The batches are the same.
    molecules_resident: bool = False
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
    # Epoch selection's cull: from the end of epoch cull_from_epoch on, a run whose best candidate (raw or EMA) at an
    # evaluation trails the reference run's (a run dir whose metrics.jsonl logs `select` at the same steps, the
    # better of raw and EMA) by more than cull_margin stops there. Empty: never culls.
    cull_reference: str = ""
    cull_margin: float = 0.01
    cull_from_epoch: int = 2
    # The validation metric (IsomerEval) that selects the best checkpoint: val_mrr ranks among the
    # random decoys, val_hard_mrr also among the hard ones (closer to a test query's thousands of isomers).
    select: str = "val_mrr"
    ranking_manifest: str = ""
    init_common: str = ""  # exact common tensors from fresh matched control; not historical weights
    session_minutes: float = 0.0  # graceful resumable process budget; full schedule remains unchanged
    session_eval_reserve_minutes: float = 8.0  # raw+EMA ranking, checkpoint and shutdown budget


OBJECTIVE_DEFAULTS = {"iso_infonce_weight": 0.0, "csls_alpha": 0.0, "csls_topk": 0, "sigreg_weight": 0.0,
                      "fp_weight_decay": 0.0, "fp_bit_dropout": 0.0, "mined": 0, "mined_retrieval": True, "switch_decoys": 0,
                      "aux_bits": "", "aux_weight": 0.0,
                      "objective": "contrastive", "list_size": 24, "list_groups": 64, "group_spectra": 4,
                      "list_hard": 0.5, "list_generated": 0.6, "list_inv_weight": 0.5, "list_cross_weight": 0.5,
                      "batch_weight": 0.25, "refresh_steps": 0, "refresh_keep": 32, "refresh_spectra": 2,
                      "novelty": "", "novelty_balance": 0.0, "init_model": "", "serving_condition": False,
                      "npx_spectra_per_mol": 0, "ema_selection_epochs": [], "ema_eval_epochs": [], "matched_negatives": 0,
                      "negative_plan": "", "negative_plan_sha256": "",
                      "structure_folds": 2, "structure_fold": -1, "priors": [], "fit_structures": 0,
                      "max_grad_norm": 1.0, "muon_parity": False, "cull_reference": "", "cull_margin": 0.01,
                      "cull_from_epoch": 2, "schedule": "cosine", "decay_epochs": 0.0, "adam_io": False,
                      "scalar_lr_mult": 1.0}
# Fields that place the run's data and leave its batches and recipe alone: a resumed run may change them.
PLACEMENT = ("spectra_on_host", "molecules_on_host", "molecules_resident")


def canonical_objective_config(config: dict | None):
    """A recorded configuration with the defaults of fields added since (the model's at `InverseConfig`'s), without
    the placement fields."""
    if config is None:
        return None
    out = {k: v for k, v in (OBJECTIVE_DEFAULTS | config).items() if k not in PLACEMENT}
    if "model" in out:
        out["model"] = asdict(InverseConfig(**out["model"]))
    return out


def supervised_enabled(cfg: InverseTrainConfig) -> bool:
    return bool(cfg.iso_infonce_weight or cfg.csls_alpha or cfg.sigreg_weight)


def validate_objective_config(cfg: InverseTrainConfig) -> None:
    for name in ("iso_infonce_weight", "csls_alpha", "sigreg_weight", "fp_weight_decay", "fp_bit_dropout"):
        value = getattr(cfg, name)
        if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not isinstance(cfg.max_grad_norm, int | float) or isinstance(cfg.max_grad_norm, bool) \
            or not cfg.max_grad_norm > 0:
        raise ValueError("max_grad_norm must be positive (no clipping: Infinity in a JSON config)")
    if cfg.schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {cfg.schedule}; one of {SCHEDULES}")
    if cfg.schedule == "wsd" and not 0 < cfg.decay_epochs <= cfg.epochs - cfg.warmup_epochs:
        raise ValueError("a wsd schedule decays over 0 < decay_epochs <= epochs - warmup_epochs")
    if not cfg.scalar_lr_mult > 0:
        raise ValueError("scalar_lr_mult must be positive")
    if cfg.fp_bit_dropout >= 1:
        raise ValueError("fp_bit_dropout must be less than one")
    if not isinstance(cfg.csls_topk, int) or isinstance(cfg.csls_topk, bool) or cfg.csls_topk < 0:
        raise ValueError("csls_topk must be a nonnegative integer")
    if cfg.mined and not cfg.mined_retrieval and supervised_enabled(cfg):
        raise ValueError("cross-only mined decoys are not implemented for the supervised objectives")
    if cfg.objective not in ("contrastive", "lists"):
        raise ValueError(f"unknown objective {cfg.objective}")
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
    if cfg.matched_negatives < 0 or cfg.matched_negatives + cfg.hard + cfg.mined + cfg.switch_decoys > cfg.decoys \
            or cfg.matched_negatives and cfg.objective != "contrastive":
        raise ValueError("matched negatives take contrastive same-formula decoy slots beside hard and mined ones")
    if cfg.switch_decoys < 0 or cfg.switch_decoys and cfg.objective != "contrastive":
        raise ValueError("switch decoys take contrastive same-formula decoy slots")
    if bool(cfg.aux_bits) != (cfg.aux_weight > 0) or cfg.aux_weight and (
            cfg.objective != "contrastive" or supervised_enabled(cfg) or cfg.priors or cfg.model.source_prior):
        raise ValueError("the bit head needs aux_bits and a positive aux_weight, on the plain contrastive objective")
    if bool(cfg.negative_plan) != bool(cfg.negative_plan_sha256):
        raise ValueError("negative_plan and its SHA-256 must be supplied together")
    if cfg.negative_plan and (cfg.objective != "contrastive" or not cfg.negative_exclusions or
                              any((cfg.hard, cfg.mined, cfg.foreign, cfg.matched_negatives, cfg.switch_decoys,
                                   cfg.fit_structures, cfg.ranking_manifest, cfg.model.source_prior))):
        raise ValueError("a fixed negative plan supplies all local contrastive decoys under an audited manifest")
    if cfg.ema_selection_epochs and (
            cfg.ema_epochs <= 0 or cfg.init_model
            or any(not isinstance(e, int) or isinstance(e, bool) or not 1 <= e <= cfg.epochs
                   for e in cfg.ema_selection_epochs)):
        raise ValueError("epoch selection needs an EMA (ema_epochs > 0), no init_model, and whole epochs in "
                         "[1, epochs]")
    if cfg.ema_eval_epochs and (not cfg.ema_selection_epochs or any(
            not isinstance(e, int) or isinstance(e, bool) or not 1 <= e <= cfg.epochs for e in cfg.ema_eval_epochs)):
        raise ValueError("ema_eval_epochs are whole epochs in [1, epochs] of a run with epoch selection")
    if cfg.select.startswith("npx"):  # npx structures are evaluation queries: logged, never selected on
        raise ValueError(f"select {cfg.select} would pick weights on evaluation queries")
    if cfg.select.startswith("fit"):  # training structures: the in-sample side of the gap, never selected on
        raise ValueError(f"select {cfg.select} would pick weights on training structures")
    if cfg.structure_folds < 2 or not -1 <= cfg.structure_fold < cfg.structure_folds:
        raise ValueError("structure_fold is -1 (no fold held out) or one of structure_folds >= 2 folds")
    if cfg.priors and (len(cfg.priors) != cfg.structure_folds or cfg.structure_fold >= 0):
        raise ValueError("priors are one per structure fold, for a run that holds no fold out")
    if (cfg.priors or cfg.model.source_prior) and (cfg.objective != "contrastive" or supervised_enabled(cfg)):
        raise ValueError("source priors are fit and applied on the contrastive objective's logits")
    if cfg.priors and cfg.model.source_prior:
        raise ValueError("a source prior is fit on the data alone, not offset by others")
    if cfg.model.source_prior and (cfg.init_model or cfg.init_common or cfg.init_tower):
        raise ValueError("a source prior starts fresh: initial weights could have trained on its held-out fold")
    if not isinstance(cfg.fit_structures, int) or isinstance(cfg.fit_structures, bool) or cfg.fit_structures < 0:
        raise ValueError("fit_structures is a nonnegative count")
    if cfg.select.startswith("oof") and not (cfg.structure_fold >= 0 and cfg.fit_structures):
        raise ValueError(f"select {cfg.select} needs a held-out structure fold and fit_structures")


# Molecule sources: corpus structures, same-formula decoys, near-mass decoys, hard same-formula decoys, mined decoys
# (a model's best-ranked structures of each structure's mass window, `casmi.data.mined`), generated decoys (the
# candidate generator's near-isomers of each structure, `casmi.data.generated`) and switch decoys (each structure's
# one-2-switch neighbours, `casmi.data.switch_decoys`).
OWNER, DECOY, FOREIGN, HARD, MINED, GENERATED, SWITCH = 0, 1, 2, 3, 4, 5, 6
# The structure table of each source, in that order, and its fingerprint store.
TABLES = ("data/corpus/structures.parquet", "data/decoys/decoys.parquet", "data/decoys/foreign.parquet",
          "data/decoys/hard.parquet", "data/decoys/mined.parquet", "data/decoys/generated_far.parquet",
          "data/decoys/switch1.parquet")
FP_STORES = ("data/corpus/fp", "data/decoys/fp", "data/decoys/foreign_fp", "data/decoys/hard_fp",
             "data/decoys/mined_fp", "data/decoys/generated_far_fp", "data/decoys/switch1_fp")
# Decoy tables owned row by row by a structure (column mol_id), and each negative table's name in a
# negative-exclusion manifest (`casmi.inverse.exclusions`).
OWNED = (FOREIGN, HARD, MINED, GENERATED, SWITCH)
EXCLUSION_NAMES = {DECOY: "decoys", FOREIGN: "foreign", HARD: "hard", MINED: "mined", GENERATED: "generated",
                   SWITCH: "switch"}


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
        # A row without a key hashes its SMILES: the switch decoys key only the rows that could share a key with a
        # structure of the corpus or a protected one (`casmi.data.switch_decoys`), so a keyless row equals none.
        return {"hash": np.array([key_hash(k if k is not None else s) for k, s in
                                  zip(t["key"].to_list(), t["smiles"].to_list(), strict=True)], np.int64),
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
             *((GENERATED,) if cfg.objective == "lists" or cfg.negative_plan else ()),
             *((SWITCH,) if cfg.switch_decoys else ()))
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
    Validation ranks against them all the same (`train=False`)."""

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
        # The rows validation ranks against: every usable one, less an audited manifest's selection exclusions.
        self.selection_ok = list(self.usable)
        if negative_exclusions:
            from casmi.inverse.provenance import negative_masks_and_selection
            names = {source: name for source, name in EXCLUSION_NAMES.items() if source in enabled}
            masks, selection = negative_masks_and_selection(
                ROOT, Path(negative_exclusions), held_out,
                {name: len(self.ok[source]) for source, name in names.items()},
                {name: TABLES[source] for source, name in names.items()})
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
        structure, while validation ranks against every one (other held-out isomers are among the
        hardest competitors) but those an audited manifest excludes from selection (`selection_ok`)."""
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

    def molecule_hashes(self, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self._per_source(self.hashes, src, rows)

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


class ContrastiveBatches:
    """Shuffles training molecules each epoch into batches of `batch_mols`, each molecule with one
    sampled spectrum and up to `decoys` sampled same-formula decoys (`mined` of them its mined decoys, `hard`
    its hard decoys).
    Molecules in `downsampled` are sampled at `e180_share` the rate of the others. Every batch draws from
    its own random stream, so a batch depends on its epoch and index alone (exact resumption). The training loop
    sets `epoch` and `shape`."""

    def __init__(self, groups: dict[int, np.ndarray], mols: MoleculeData, cfg: InverseTrainConfig, seed: int,
                 downsampled: np.ndarray | None = None, domain: np.ndarray | None = None,
                 negative_plan: tuple[np.ndarray, np.ndarray] | None = None):
        assert cfg.hard + cfg.mined + cfg.matched_negatives + cfg.switch_decoys <= cfg.decoys, \
            "hard, mined, matched and switch decoys take same-formula decoy slots"
        self.mol_ids = np.array(sorted(groups))
        down = np.isin(self.mol_ids, downsampled if downsampled is not None else [])
        self.kept, self.down = self.mol_ids[~down], self.mol_ids[down]
        self.n_down = round(cfg.e180_share * len(self.down))
        self.groups, self.mols, self.cfg, self.seed = groups, mols, cfg, seed
        self.shape: InverseShape | None = None
        self.epoch = 0
        self._order: tuple[int, np.ndarray] | None = None
        self.domain = domain
        self.negative_plan = negative_plan
        if cfg.matched_negatives:
            assert domain is not None, "matched negatives need each spectrum's acquisition domain"
            self.matched = MatchedPools(groups, mols.formula, domain)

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
        if self.negative_plan is not None:
            planned_sources, planned_rows = (a[chunk] for a in self.negative_plan)
            sources = np.column_stack((np.full(B, OWNER), planned_sources)).ravel()
            rows = np.column_stack((chunk, planned_rows)).ravel()
            valid = rows >= 0
            p = cfg.peak_dropout
            drop = rng.random((B, cfg.max_peaks)) < p if p > 0 else None
            return chunk, spec, sources[valid], rows[valid], np.flatnonzero(valid), drop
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
            if cfg.switch_decoys:  # drawn only when configured: a run without them keeps its random streams
                taken = np.r_[taken, hashes[HARD][h]]
                w = self.mols.owned_rows(SWITCH, m)
                w = w[~np.isin(hashes[SWITCH][w], taken)]
                w = rng.choice(w, min(cfg.switch_decoys, len(w)), replace=False)
                taken = np.r_[taken, hashes[SWITCH][w]]
            else:
                w = np.zeros(0, np.int64)
            if cfg.matched_negatives:
                taken = np.r_[taken, hashes[HARD][h]]
                o = self.matched.pool(m, int(self.domain[spec[i]]))
                o = o[(o != m) & (hashes[OWNER][o] != hashes[OWNER][m]) & ~np.isin(hashes[OWNER][o], taken)]
                o = rng.choice(o, min(cfg.matched_negatives, len(o)), replace=False)
                taken = np.r_[taken, hashes[OWNER][o]]
            else:
                o = np.zeros(0, np.int64)
            d = self.mols.decoy_rows(m)
            d = d[~np.isin(hashes[DECOY][d], np.r_[hashes[HARD][h], taken])]
            d = rng.choice(d, min(cfg.decoys - len(h) - len(g) - len(o) - len(w), len(d)), replace=False)
            f = self.mols.foreign_rows(m) if cfg.foreign else np.zeros(0, np.int64)
            f = f[~np.isin(hashes[FOREIGN][f], taken)]
            f = rng.choice(f, min(cfg.foreign, len(f)), replace=False)
            n = len(g) + len(h) + len(w) + len(o) + len(d)
            src += [OWNER] + [MINED] * len(g) + [HARD] * len(h) + [SWITCH] * len(w) + [OWNER] * len(o) \
                + [DECOY] * len(d) + [FOREIGN] * len(f)
            rows += [m, *g.tolist(), *h.tolist(), *w.tolist(), *o.tolist(), *d.tolist(), *f.tolist()]
            slots += [i * C, *(i * C + 1 + np.arange(n)).tolist(), *(i * C + 1 + cfg.decoys + np.arange(len(f))).tolist()]
        p = cfg.peak_dropout
        drop = rng.random((len(chunk), cfg.max_peaks)) < p if p > 0 else None
        return chunk, spec, np.array(src), np.array(rows, np.int64), np.array(slots, np.int64), drop

    def build(self, collator, chunk: np.ndarray, spec: list[int], src: np.ndarray, rows: np.ndarray, slots: np.ndarray,
              drop: np.ndarray | None):
        """A planned batch collated by `collator` (`casmi.inverse.collate`)."""
        buf, _ = collator.collate(**self.request(chunk, spec, src, rows, slots, drop))
        return buf

    def batches(self, collator, start: int, stop: int):
        """(index, batch) of batches start..stop-1, each planned and collated by `collator` as it is asked for (while
        the previous step runs), its spectra and molecules announced a batch earlier (`DeviceCollator.read_ahead`)."""
        return ((b, buf) for b, buf, _ in self.keyed_batches(collator, start, stop))

    def keyed_batches(self, collator, start: int, stop: int):
        """`batches`, each with its plan's `casmi.input_digest.plan_key`."""
        upcoming = self.plan(start) if start < stop else None
        if upcoming is not None:
            collator.read_ahead(upcoming[1], upcoming[2:4])
        for b in range(start, stop):
            planned, upcoming = upcoming, self.plan(b + 1) if b + 1 < stop else None
            if upcoming is not None:
                collator.read_ahead(upcoming[1], upcoming[2:4])
            buf = self.build(collator, *planned)
            yield b, buf, plan_key(self.epoch, b, planned)

    def request(self, chunk: np.ndarray, spec: list[int], src: np.ndarray, rows: np.ndarray, slots: np.ndarray,
                drop: np.ndarray | None) -> dict:
        """A planned batch as the collator's arguments."""
        mols, shape = self.mols, self.shape
        B, C = len(chunk), shape.slots_per_spectrum
        # Beyond the entry capacity (rare): fewer negatives, positives (each spectrum's first slot) first.
        order = np.argsort(slots % C != 0, kind="stable")
        fit = np.cumsum(mols.fp_lengths(src[order], rows[order])) <= shape.entries
        keep = np.sort(order[fit])
        src, rows, slots = src[keep], rows[keep], slots[keep]
        formulas = np.repeat(mols.formula[chunk][:, None], C, 1)
        formulas.reshape(B * C, -1)[slots] = mols.formula_of(src, rows)
        cross_only = slots[src == MINED] if shape.cross_only else None
        return dict(spec_ids=spec, mols=(src, rows, slots), mol_hash=mols.molecule_hashes(src, rows),
                    target_hash=mols.hashes[OWNER][chunk], drop=drop, formulas=formulas, cross_only=cross_only)


def acquisition_population(spectra: SpectrumStore) -> np.ndarray:
    """Each spectrum's acquisition population, which matched negatives share with their positive's sampled spectrum:
    its instrument domain."""
    return np.asarray(spectra.domain_id)


class MatchedPools:
    """Training structures by (acquisition domain, formula): a structure is in the pool of each domain it has
    training spectra in (`groups`: structure -> its training spectra; `domain` per spectrum)."""

    def __init__(self, groups: dict[int, np.ndarray], formula: np.ndarray, domain: np.ndarray):
        mol = np.concatenate([np.full(len(v), m, np.int64) for m, v in groups.items()])
        dom = np.asarray(domain, np.int64)[np.concatenate(list(groups.values()))]
        self.n_domains = int(np.asarray(domain).max()) + 1
        pair = np.unique(mol * self.n_domains + dom)  # distinct (structure, domain), ascending
        self.pair = pair
        pm, pd = pair // self.n_domains, pair % self.n_domains
        key = np.concatenate([pd[:, None], np.asarray(formula)[pm].astype(np.int64)], 1)
        _, group = np.unique(key, axis=0, return_inverse=True)
        group = group.ravel()
        order = np.argsort(group, kind="stable")
        self.members = pm[order]
        self.off = np.r_[0, np.cumsum(np.bincount(group))]
        self.group = group

    def pool(self, m: int, domain: int) -> np.ndarray:
        """The structures of m's formula with training spectra in `domain` (m among them if it has)."""
        k = np.searchsorted(self.pair, m * self.n_domains + domain)
        if k == len(self.pair) or self.pair[k] != m * self.n_domains + domain:
            return np.zeros(0, np.int64)
        g = self.group[k]
        return self.members[self.off[g] : self.off[g + 1]]


def fit_capacity(ds: ContrastiveBatches, sizes, n: int = 256) -> tuple[int, int, int]:
    """Batch capacity from the first `n` batches of epoch 0 (deterministic, so a resumed run gets the
    same shape): fingerprint entries, the `entry_quantile` rounded up to 1024, and spectrum rows and
    graph rows (0 without the graph tower), the most any of them packs into. `sizes(spec_ids, drop)`: the spectra's
    tokens (`casmi.inverse.collate`)."""
    cfg, mols = ds.cfg, ds.mols
    epoch, ds.epoch = ds.epoch, 0
    plans = [ds.plan(b) for b in range(min(n, len(ds)))]
    ds.epoch = epoch
    entries = np.quantile([mols.fp_lengths(src, rows).sum() for _, _, src, rows, _, _ in plans], cfg.entry_quantile)
    rows_needed = graph_rows = 0
    for _, spec, src, rows, _, drop in plans:
        sizes_ = sizes(np.asarray(spec), drop)
        rows_needed = max(rows_needed, int(pack_first_fit(sizes_, cfg.row_len, len(sizes_))[0].max()) + 1)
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
        if "prior" in out:  # a fixed offset of every pair's logit (`FoldedPrior`)
            logits = logits + out["prior"]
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
        x = out["cross"].float()
        if "prior" in out:  # each spectrum's own slots i * C .. i * C + C - 1
            x = x + out["prior"].gather(1, torch.arange(B * C, device=x.device).view(B, C))
        x = x.masked_fill(~own & (torch.arange(C, device=spec.device) > 0), -torch.inf)
        zero = torch.zeros(B, dtype=torch.long, device=spec.device)
        ce = torch.where(counted, F.cross_entropy(x, zero, reduction="none"), 0.0)
        stats += [(w * ce).sum(), (w * (x.argmax(1) == 0)).sum()]
        loss = loss + cross_weight * stats[2]
    return loss, torch.stack(stats)


def stats_names(cross: bool, *, supervised: bool = False, aux: bool = False) -> list[str]:
    return ["loss", "acc"] + (["cross_loss", "cross_acc"] if cross else []) + (SUPERVISED_STATS if supervised else []) \
        + (["aux_bce"] if aux else [])


def with_bit_head(out: dict[str, torch.Tensor], scale: torch.Tensor, batch: dict[str, torch.Tensor], *, loss_fn,
                  head: BitHead, weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`loss_fn`'s loss plus `weight` times the bit head's (`BitHead`) on the spectra the retrieval loss counts (a
    valid spectrum with a valid positive), and its statistics followed by the head's binary cross-entropy."""
    loss, stats = loss_fn(out, scale, batch)
    B, M = out["spec"].shape[0], out["mol"].shape[0]
    target = torch.arange(B, device=out["spec"].device) * ((M - 1) // B)
    counted = batch["spec_valid"] & batch["mol_valid"][target]
    aux = head(out["spec"], batch["target_hash"], counted)
    return loss + weight * aux, torch.cat([stats, aux.detach()[None]])


def load_bit_head(cfg: InverseTrainConfig, device: torch.device) -> BitHead | None:
    """The run's bit head (`aux_bits`: an npz of `hash`, int64 ascending metric-key hashes, and `packed`, their
    structures' packed switch fingerprints, `casmi.data.switch_decoys bits`), or None."""
    if not cfg.aux_bits:
        return None
    table = np.load(ROOT / cfg.aux_bits)
    return BitHead(torch.from_numpy(table["hash"]), torch.from_numpy(table["packed"]), cfg.model.d_embed).to(device)


class FoldedPrior(nn.Module):
    """Frozen source priors (`InverseConfig.source_prior`), one per structure fold, the k-th fit without fold k's
    structures: the offset (spectra, molecule slots) of a batch's training logits, each slot's column from the prior
    of its molecule's structure fold (by its `mol_hash`), so no logit is offset by a prior fit on that molecule as a
    positive, and a spectrum's own structure's by the prior of its fold, never fit on the spectrum."""

    def __init__(self, priors: list[InverseModel]):
        super().__init__()
        self.priors = nn.ModuleList(priors).eval().requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)  # frozen: no dropout, whatever the training mode

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        b = []
        for p in self.priors:
            e, _ = p.spec.encode(batch)
            h = p.molecules(batch)[0]
            with torch.autocast(e.device.type, enabled=False):
                b.append(p.scale() * e.float() @ h.float().T)
        b = torch.stack(b)  # (folds, spectra, slots)
        # Each slot's molecule by the prior of its structure's fold; a spectrum's own structure's slot then by the
        # prior of the spectrum's fold (`mol_hash` there is `target_hash`).
        fold = structure_fold(batch["mol_hash"], len(self.priors))
        return b.gather(0, fold[None, None, :].expand(1, *b.shape[1:]))[0]


def load_priors(cfg: InverseTrainConfig, binding: dict, device: torch.device) -> FoldedPrior | None:
    """The run's `priors`, checked to be source priors fit one per structure fold, in order, on this run's data."""
    if not cfg.priors:
        return None
    priors = []
    for k, path in enumerate(cfg.priors):
        state = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        recorded = state["config"]
        if not recorded["model"].get("source_prior") or recorded.get("structure_fold") != k \
                or recorded.get("structure_folds") != cfg.structure_folds:
            raise ValueError(f"priors[{k}] ({path}) is not a source prior fit without structure fold {k} of "
                             f"{cfg.structure_folds}")
        if changed := binding_changes(state, binding):
            raise ValueError(f"priors[{k}] ({path}) was fit on other data than this run's; differs in "
                             f"{', '.join(changed)}")
        prior = InverseModel(InverseConfig(**recorded["model"]))
        prior.load_state_dict(state["model"])
        priors.append(prior)
    return FoldedPrior(priors).to(device)


class ContrastiveStep(GraphedStep):
    """One optimisation step on a batch buffer; after `warmup` eager steps, one CUDA graph replay.
    Static results: `grad_norm` (before clipping; an infinite `max_grad_norm` clips nothing), `diag` (gradient norm
    per entry of `diag_names`, before clipping: per submodule, and of a spectrum encoder per child and layer) and `totals` (the loss function's `n_stats` statistics, then steps, summed since
    the last `totals.zero_()`)."""

    def __init__(self, model: InverseModel, fwd, loss_fn, opts: list[torch.optim.Optimizer], ema: EMA | None,
                 batch: StaticBatch, n_stats: int, max_grad_norm: float = 1.0, warmup: int = 3,
                 prior: FoldedPrior | None = None):
        super().__init__(batch, warmup)  # gradients are allocated inside the graph's own pool and stay there
        self.model, self.fwd, self.loss_fn, self.opts, self.ema = model, fwd, loss_fn, opts, ema
        self.prior = prior  # a fixed offset of the training logits (`FoldedPrior`), or None
        self.max_grad_norm = max_grad_norm
        self.params = list(model.parameters())
        device = self.params[0].device
        self.grad_norm = torch.zeros((), device=device)
        self.grad_norms = GradNorms(model, ("spec", "spec.layers") if isinstance(model.spec, SpectrumEncoder) else ())
        self.diag_names = self.grad_norms.names
        self.diag = torch.zeros(len(self.diag_names), device=device)
        self.totals = torch.zeros(n_stats + 1, device=device, dtype=torch.float64)

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(self.batch.views)
            if self.prior is not None:
                with torch.no_grad():
                    out = out | {"prior": self.prior(self.batch.views)}
        loss, stats = self.loss_fn(out, self.model.scale(), self.batch.views)
        loss.backward()
        with torch.no_grad():
            self.diag.copy_(torch.stack(self.grad_norms()))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True)
                                 if math.isfinite(self.max_grad_norm) else grad_norm(self.params))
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


@dataclass
class Populations:
    """A run's spectra: `held_out` structures (mol ids), `train` (a mask over the spectra) and its `groups` by
    structure, the `val` spectra and the npx slice's (`npx`, empty without it), the structures whose only
    spectra are enveda-180's (`e180_only`, sampled at `e180_share`), and with `structure_fold` the training spectra
    of the held-out fold by structure (`held_fold`, empty without it)."""

    held_out: np.ndarray
    train: np.ndarray
    groups: dict[int, np.ndarray]
    val: np.ndarray
    npx: np.ndarray
    e180_only: np.ndarray
    held_fold: dict[int, np.ndarray]


def structure_fold(hashes, folds: int):
    """Each structure's fold of `folds`, from its metric-key hash (`casmi.inverse.data.key_hash`): its CRC half,
    the better mixed. The same expression on numpy arrays and on a batch's `target_hash` tensor."""
    return (hashes >> 31) % folds


def populations(cfg: InverseTrainConfig, spectra: SpectrumStore, *,
                enabled_sources: tuple[int, ...] | None = None) -> tuple[MoleculeData, Populations]:
    """The molecules (`MoleculeData`) and spectra of a run of `cfg`."""
    splits = ROOT / cfg.splits
    if cfg.negative_exclusions:
        from casmi.inverse.provenance import verify_corrected_splits
        verify_corrected_splits(ROOT, Path(cfg.negative_exclusions), splits)
    held_out = np.load(splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=cfg.model.mol_tower == "graph", negative_exclusions=cfg.negative_exclusions,
                        enabled_sources=enabled_training_sources(cfg) if enabled_sources is None else enabled_sources)
    ok = usable_spectra(spectra, mols, cfg)
    train = ok.copy()
    train[np.isin(spectra.mol_id, held_out)] = False
    train[np.load(splits / "train_excluded_spectra.npy")] = False
    val = validation_spectra(spectra, mols, cfg)
    held_fold = np.zeros(0, np.int64)
    if cfg.structure_fold >= 0:  # cross-fit: train outside fold k
        fold = structure_fold(mols.hashes[OWNER], cfg.structure_folds)[spectra.mol_id]
        held_fold = np.flatnonzero(train & (fold == cfg.structure_fold))
        train &= fold != cfg.structure_fold
    npx = np.zeros(0, np.int64)
    if cfg.npx_spectra_per_mol:
        npx = np.flatnonzero(ok & (spectra.lib_id == LIB_INDEX["enveda-np-examples"]) & np.isin(spectra.mol_id, held_out))
    libs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    e180_only = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    return mols, Populations(held_out, train, group_by_mol(np.nonzero(train)[0], spectra.mol_id), val, npx, e180_only,
                             group_by_mol(held_fold, spectra.mol_id))


def load_negative_plan(cfg: InverseTrainConfig, mols: MoleculeData,
                       groups: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Check every fixed slot against the same usability and identity masks as live draws."""
    path = ROOT / cfg.negative_plan
    from casmi.inverse.provenance import file_digest as sha256

    if sha256(path) != cfg.negative_plan_sha256:
        raise ValueError(f"negative plan changed: {path}")
    with np.load(path, allow_pickle=False) as data:
        source, rows = data["source"], data["row"]
    shape = (len(mols.hashes[OWNER]), cfg.decoys)
    allowed = (DECOY, HARD, GENERATED)
    if source.dtype != np.uint8 or rows.dtype != np.int32 or source.shape != shape or rows.shape != shape:
        raise ValueError("fixed negative slots require uint8 sources and int32 rows by corpus owner and slot")
    if (rows < -1).any() or not np.isin(source[rows >= 0], allowed).all():
        raise ValueError("fixed negative slots contain unknown sources or row indices")
    owners = np.flatnonzero((rows >= 0).any(axis=1))
    if not np.isin(owners, np.fromiter(groups, np.int64)).all():
        raise ValueError("fixed negative slots belong to an excluded or unsupported training owner")
    for start in range(0, len(owners), 4096):
        batch_owners = owners[start : start + 4096]
        s, r = source[batch_owners], rows[batch_owners]
        keys = np.full(s.shape, np.iinfo(np.int64).min, np.int64)
        for kind in allowed:
            i, j = np.nonzero((s == kind) & (r >= 0))
            selected, owner = r[i, j], batch_owners[i]
            if ((selected >= len(mols.ok[kind])).any() or not mols.ok[kind][selected].all()
                    or not (mols.formulas[kind][selected] == mols.formula[owner]).all()):
                raise ValueError("fixed negative slot is out of bounds, unfit, excluded or off formula")
            key = mols.hashes[kind][selected]
            if (key == mols.hashes[OWNER][owner]).any():
                raise ValueError("fixed negative slot has the positive metric key")
            keys[i, j] = key
        sorted_keys = np.sort(keys, axis=1)
        if ((sorted_keys[:, 1:] == sorted_keys[:, :-1]) &
                (sorted_keys[:, 1:] != np.iinfo(np.int64).min)).any():
            raise ValueError("fixed negative slots repeat a metric key for one training owner")
    return source, rows


def store_parts(cfg: InverseTrainConfig, spectra: SpectrumStore, mols: MoleculeData, pop: Populations,
                build: bool = False, workers: int = 4,
                negative_plan: tuple[np.ndarray, np.ndarray] | None = None):
    """The batch stores (`casmi.inverse.store`) a run of `cfg` reads, loaded or, with `build`, built where missing:
    the spectrum part of its recipe, and per molecule source the rows its batches can hold: every structure and
    formula decoy, and of the decoy tables owned by structures the rows of the structures it samples them for
    (training, when it samples that kind) or ranks them for (validation and npx)."""
    from casmi.inverse.store import MoleculePart, SpectrumPart, SpectrumRecipe

    recipe = SpectrumRecipe.of(cfg)
    structures = ROOT / TABLES[OWNER]
    if build:
        spectrum = SpectrumPart.build(spectra, mols.formula, recipe, structures, workers)
        if cfg.negative_plan:
            negative_plan = load_negative_plan(cfg, mols, pop.groups)
    else:
        spectrum = SpectrumPart.load(spectra.path, recipe, structures)
    sampled = {FOREIGN: cfg.foreign > 0, HARD: cfg.hard > 0, MINED: cfg.mined > 0, GENERATED: False,
               SWITCH: cfg.switch_decoys > 0}
    train_owners = np.array(sorted(pop.groups), np.int64)
    # A ranking manifest replaces the validation split's ranking (its candidates are collated on the host), not npx's.
    eval_owners = np.unique(spectra.mol_id[pop.npx if cfg.ranking_manifest else np.r_[pop.val, pop.npx]])
    cuts = cfg.model.fragment_cuts if cfg.model.cross_layers else 0
    parts = {}
    for source in sorted(mols.enabled_sources):
        if negative_plan is not None and source != OWNER:
            plan_source, plan_row = negative_plan
            selected = plan_row[(plan_source == source) & (plan_row >= 0)]
            if source == DECOY:
                evaluation = [mols.decoy_rows(m, train=False) for m in eval_owners]
            elif source == GENERATED:
                evaluation = []  # this source only enters the treatment's training slots
            else:
                evaluation = [mols.owned_rows(source, m, train=False) for m in eval_owners]
            rows = np.unique(np.concatenate([selected, *evaluation]))
        elif source in (OWNER, DECOY):
            rows = np.arange(len(mols.hashes[source]))
        else:
            owners = np.union1d(eval_owners, train_owners) if sampled[source] and cfg.objective != "lists" \
                else eval_owners
            lo, hi, order = mols.owned[source]
            spans = [np.arange(lo[m], hi[m]) for m in owners.tolist() if hi[m] > lo[m]]
            rows = np.unique(np.concatenate(spans)) if spans else np.zeros(0, np.int64)
            if order is not None:
                rows = np.unique(order[rows])
        graph_rows = mols.graph_rows[source]
        if build:
            parts[source] = MoleculePart.build(source, rows, graph_rows, cuts, workers)
        else:
            parts[source] = MoleculePart.load(source, rows, cuts)
    return spectrum, parts


def batch_stores(cfg: InverseTrainConfig, spectra: SpectrumStore, mols: MoleculeData, pop: Populations,
                 device: torch.device, negative_plan: tuple[np.ndarray, np.ndarray] | None = None
                 ) -> tuple[SpectrumSide, MoleculeStore]:
    """The run's batch stores (`store_parts`) loaded for device collation: spectra and molecules each on the GPU, or
    in their parts' memory maps with `spectra_on_host` and `molecules_on_host`."""
    spectrum_part, molecule_parts = store_parts(cfg, spectra, mols, pop, negative_plan=negative_plan)
    side = SpectrumSide(spectrum_part, len(spectra.precursor_mz), device, cfg.spectra_on_host)
    return side, MoleculeStore(molecule_parts, {k: len(v) for k, v in enumerate(mols.hashes)}, device,
                               cfg.molecules_on_host, cfg.molecules_resident)


def contrastive_batches(cfg: InverseTrainConfig, mols: MoleculeData, pop: Populations, sizes,
                        domain: np.ndarray | None = None, negative_plan: tuple[np.ndarray, np.ndarray] | None = None
                        ) -> ContrastiveBatches:
    """The training batches of the contrastive objective, their shape fitted (`fit_capacity`, `sizes` as there;
    `domain`: each spectrum's acquisition domain, for matched negatives)."""
    ds = ContrastiveBatches(pop.groups, mols, cfg, cfg.seed, downsampled=pop.e180_only, domain=domain,
                            negative_plan=negative_plan)
    ds.shape = make_shape(cfg, *fit_capacity(ds, sizes))
    return ds


def candidate_smiles(src: np.ndarray, rows: np.ndarray) -> list[str]:
    """SMILES of the structures (source, row)."""
    out = np.empty(len(src), object)
    for k, path in enumerate(TABLES):
        mask = src == k
        if mask.any():
            out[mask] = pl.read_parquet(ROOT / path, columns=["smiles"])["smiles"].gather(rows[mask]).to_numpy()
    return out.tolist()


def isomer_candidates(val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData,
                      per_mol: int, same_formula_only: bool = False,
                      exclude_generated: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The validation spectra (at most `per_mol` per structure, a fixed random subset, of structures with a
    same-formula decoy) and, for each in order, its candidates: (spectra, candidate source, candidate
    row), the candidates of spectrum k being the true structure, then its same-formula decoys, near-mass
    decoys and the hard decoys not among the same-formula ones, then (where loaded) its same-formula mined and
    generated decoys not among those; with `same_formula_only`, the true structure and its same-formula decoys
    alone. A structure's spectra are consecutive and have the same candidates."""
    rng = np.random.default_rng(0)
    groups = group_by_mol(val_specs, mol_id)
    groups = {m: s for m, s in groups.items() if len(mols.decoy_rows(m, train=False))}  # nothing to rank against
    specs = np.concatenate([rng.choice(s, min(per_mol, len(s)), replace=False) for s in groups.values()])
    src, rows = [], []
    for m in mol_id[specs].tolist():
        if same_formula_only:
            d = mols.decoy_rows(m, train=False)
            src.append(np.r_[OWNER, np.full(len(d), DECOY)])
            rows.append(np.r_[m, d])
            continue
        d, f, h = mols.decoy_rows(m, train=False), mols.foreign_rows(m, train=False), mols.hard_rows(m, train=False)
        h = h[~np.isin(mols.hashes[HARD][h], mols.hashes[DECOY][d])]
        seen = np.r_[mols.hashes[DECOY][d], mols.hashes[HARD][h]]
        extra_src, extra_rows = [], []
        for source in (MINED,) if exclude_generated else (MINED, GENERATED):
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
# Cross-head weights searched by `val_mix_mrr` (the best of bi + w * cross): 1/16 .. 64 in quarter octaves, with
# either channel alone (0, inf). The plain sum weighs the cross head 1/scale per unit of cosine, which drifts as the
# scale trains, so a selection on it compares checkpoints through their scales as much as through their scores.
MIX_WEIGHTS = (0.0, *(2.0 ** (k / 4) for k in range(-16, 25)), math.inf)
# Multiples of the learned scale at which the retrieval cross-entropy is also reported (`val_isomer_ce_x{f}`).
CE_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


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
    generated decoys loaded, among the same-formula candidates of every kind (`val_sf_*`, `val_sf_mrr`). Per set,
    `*_mix_mrr` is the best MRR of bi + w * cross over `MIX_WEIGHTS` (a selection that does not depend on the
    learned scale) with the cross head's share of it, and `*_isomer_ce_x{f}` the retrieval cross-entropy at f times
    the scale (`CE_SCALES`).

    Each spectrum's candidates (the true structure, then its decoys) are scored in units of up to C,
    laid out as training batches lay out a spectrum and its slots; batches of units are collated by `collator`
    (`casmi.inverse.collate`; host annotations of other formulas cached across evaluations) and run through a
    GraphedForward. With shared lists (`InverseShape.pairs`) the spectra of a
    structure, whose candidates are the same, share each unit (`unit_specs`): its molecules are encoded once
    for all of them. `prefix` names the metrics of another population than the validation split. A host
    collator (`HostCollator`) can collate in `workers` loader processes. With `lib_id` (each spectrum's library),
    `val_lib/{library}_mrr` is `val_mrr` within each library's spectra; with `same_formula_only`, only the
    same-formula set (`val_*`) is ranked (the in-sample `fit` evaluation, whose other decoy kinds the batch
    stores hold for the validation structures alone)."""

    def __init__(self, val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData, collator, per_mol: int,
                 prefix: str = "", workers: int = 0, lib_id: np.ndarray | None = None,
                 same_formula_only: bool = False, exclude_generated: bool = False):
        self.mols, self.collator, self.shape, self.prefix, self.workers = mols, collator, collator.shape, prefix, workers
        self.same_formula_only = same_formula_only
        shape = self.shape
        self.specs, self.cand_src, self.cand_row = isomer_candidates(val_specs, mol_id, mols, per_mol,
                                                                     same_formula_only, exclude_generated)
        self.libs = None if lib_id is None else np.asarray(lib_id)[self.specs]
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
        sizes = self.collator.sizes(self.specs[rows])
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

    def batch(self, i: int):
        """Batch i of the evaluation, collated."""
        units = self.units[self.plans[i]]
        rows, row_unit = self._rows(self.plans[i])
        idx = [np.arange(a, b) for _, a, b in units]
        slots = np.concatenate([u * self.C + np.arange(len(x)) for u, x in enumerate(idx)])
        idx = np.concatenate(idx)
        unit_formulas = np.zeros((len(units), self.C, self.cand_formula.shape[1]), self.cand_formula.dtype)
        unit_formulas.reshape(-1, unit_formulas.shape[2])[slots] = self.cand_formula[idx]
        src, row = self.cand_src[idx], self.cand_row[idx]
        pair_mol = None
        if self.shape.pairs:
            pair_mol = np.full((len(units), self.C), -1, np.int64)
            pair_mol.reshape(-1)[slots] = slots
            pair_mol = pair_mol[row_unit]
        else:
            assert len(rows) == len(units), "without shared lists each spectrum owns its unit"
        buf, dropped = self.collator.collate(self.specs[rows], (src, row, slots),
                                             mol_hash=self.mols.molecule_hashes(src, row),
                                             formulas=unit_formulas[row_unit], pair_mol=pair_mol,
                                             fallback_key=(self.prefix or "val", i))
        assert dropped == 0, "an evaluation batch overflowed its graph rows"
        return buf

    def __getitem__(self, i: int) -> dict:
        return {"index": i, "buf": self.batch(i)}

    def batches(self):
        """(index, batch) of every batch, in order: each planned and collated while the previous one is scored, or
        collated ahead by `workers` loader processes."""
        if not self.workers:
            return self._announced()
        from torch.utils.data import DataLoader

        assert isinstance(self.collator, HostCollator), "loader processes collate on the host"
        loader = DataLoader(self, batch_size=None, shuffle=False, num_workers=self.workers, pin_memory=False)
        return ((item["index"], item["buf"]) for item in loader)

    @torch.no_grad()
    def scores(self, forward: GraphedForward, scale: float, device) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per candidate: the retrieval score and the cross head's logit (None without a cross head)."""
        n = len(self.cand_spec)
        bi = torch.empty(n, device=device)
        cross = torch.empty(n, device=device) if self.shape.cross_peaks else None
        C = self.C
        for i, buf in self.batches():
            plan = self.plans[i]
            units = self.units[plan]
            rows, row_unit = self._rows(plan)
            out = forward(buf)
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
        if getattr(self, "same_formula_only", False):
            return ["val"]
        loaded = self.mols.enabled_sources
        return [k for k, sources in ISOMER_SETS.items() if k != "val_sf" or {MINED, GENERATED} <= loaded]

    def _announced(self):
        """`batches` in this process: each batch's spectra and candidates announced a batch before it is collated
        (`DeviceCollator.read_ahead`)."""
        def announce(plan):
            idx = np.concatenate([np.arange(a, b) for _, a, b in self.units[plan]])
            self.collator.read_ahead(self.specs[self._rows(plan)[0]], (self.cand_src[idx], self.cand_row[idx]))

        for i in range(len(self.plans)):
            if i == 0:
                announce(self.plans[0])
            if i + 1 < len(self.plans):
                announce(self.plans[i + 1])
            yield i, self.batch(i)

    @torch.no_grad()
    def __call__(self, forward: GraphedForward, scale: float, device) -> dict[str, float]:
        bi, cross = self.scores(forward, scale, device)
        metrics = {}
        # Per spectrum, for paired reads between runs (`save_ranks`): the reciprocal rank of its truth by each score
        # among each candidate set.
        self.per_spectrum = {"spectrum": self.specs, "mol": self.cand_row[self.first]}
        for prefix in self.sets():
            among = self.among(prefix, device)
            for name, score in (("isomer", bi), ("cross", cross), ("sum", None if cross is None else bi + cross)):
                if score is not None:
                    self.per_spectrum[f"{prefix}_{name}_rr"] = self.ranks(score, among, device)[0].cpu().numpy()
        for prefix in self.sets():
            among = self.among(prefix, device)
            metrics |= {f"{prefix}_isomer_{k}": v for k, v in self._rank(bi, among, device).items()}
            if cross is not None:
                metrics |= {f"{prefix}_cross_{k}": v for k, v in self._rank(cross, among, device).items()}
                metrics[f"{prefix}_sum_mrr"] = self._rank(bi + cross, among, device)["mrr"]
                for w in CROSS_WEIGHTS:
                    metrics[f"{prefix}_sum{w:g}_mrr"] = self._rank(bi + w * cross, among, device)["mrr"]
                # The best MRR and the first (least cross) weight reaching it, as the cross head's share w / (1 + w)
                # (0: bi alone, 1: cross alone; w = share / (1 - share)), which a JSON record holds where inf is not.
                mix = [(self._rank(cross if w == math.inf else bi + w * cross, among, device)["mrr"],
                        1.0 if w == math.inf else w / (1 + w)) for w in MIX_WEIGHTS]
                metrics[f"{prefix}_mix_mrr"], metrics[f"{prefix}_mix_cross_share"] = max(mix, key=lambda m: m[0])
            for f in CE_SCALES:
                metrics[f"{prefix}_isomer_ce_x{f:g}"] = self._rank(f * bi, among, device)["ce"]
            metrics[f"{prefix}_mrr"] = metrics[f"{prefix}_sum_mrr" if cross is not None else f"{prefix}_isomer_mrr"]
        if getattr(self, "libs", None) is not None:
            rr, _ = self.ranks(bi if cross is None else bi + cross, self.among("val", device), device)
            rr = rr.cpu().numpy()
            for lib in np.unique(self.libs).tolist():
                metrics[f"val_lib/{LIBS[lib]}_mrr"] = float(rr[self.libs == lib].mean())
        metrics.pop("val_mixed_mrr", None)
        metrics["val_decoys"] = float((self.cand_src == DECOY).sum() / len(self.specs))
        metrics["val_hard_decoys"] = float((self.cand_src == HARD).sum() / len(self.specs))
        if "val_sf" in self.sets():
            metrics["val_sf_decoys"] = float(np.isin(self.cand_src, (DECOY, HARD, MINED, GENERATED)).sum() / len(self.specs))
        if self.prefix:
            metrics = {k.replace("val", self.prefix, 1): v for k, v in metrics.items()}
        return metrics

    def save_ranks(self, path: Path) -> None:
        """The last evaluation's per-spectrum reciprocal ranks (`per_spectrum`), as an npz written atomically
        (nothing for an evaluation that keeps none, `casmi.inverse.ranking.ShortlistEval`)."""
        if not hasattr(self, "per_spectrum"):
            return
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **self.per_spectrum)
        tmp.replace(path)

    def ranks(self, score: torch.Tensor, among: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per spectrum: reciprocal rank and cross-entropy of its true structure (`rank_true`)."""
        spec, first, is_true = (torch.from_numpy(a).to(device) for a in (self.cand_spec, self.first, self.cand_src == OWNER))
        return rank_true(score, among, spec, first, is_true)

    def _rank(self, score: torch.Tensor, among: torch.Tensor, device) -> dict[str, float]:
        """MRR and cross-entropy of the true structure among the candidates `among`."""
        rr, ce = self.ranks(score, among, device)
        return {"mrr": rr.mean().item(), "ce": ce.mean().item()}


def reference_curve(cfg: InverseTrainConfig) -> dict[int, float]:
    """The `cull_reference` run's `select` metric by step: the better of its raw and EMA values at each evaluation."""
    curve = {}
    for line in (ROOT / cfg.cull_reference / "metrics.jsonl").open():
        record = json.loads(line)
        values = [record["metrics"][k] for k in (cfg.select, f"ema_{cfg.select}") if k in record["metrics"]]
        if values:
            curve[record["step"]] = max(values)
    return curve


def evaluation_steps(cfg: InverseTrainConfig, steps_per_epoch: int, total: int) -> list[int]:
    """The steps after which a run evaluates, each a selection candidate: every eval_every_epochs and the last, or
    with epoch selection the ends of its selection epochs (`ema_selection_epochs`, `ema_eval_epochs`) and the last."""
    if cfg.ema_selection_epochs:
        return sorted({e * steps_per_epoch for e in (*cfg.ema_selection_epochs, *cfg.ema_eval_epochs)} | {total})
    every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    return [*range(every, total, every), total]


def seen_libraries(model: InverseModel, lib_ids: np.ndarray) -> None:
    """The training spectra's libraries, for a library-conditioned encoder (`SpectrumEncoder.set_seen_libs`)."""
    if model.spec.redirectable:
        model.spec.set_seen_libs(lib_ids)


@contextmanager
def conditioned(model: InverseModel, serving: bool, domain: str = ""):
    """Spectra conditioned as test spectra (every library as `unseen_lib`, the domain as `domain`, "": their own)
    inside the block, with `serving`; the buffers are updated in place, so captured graphs see it. A
    physics-conditioned encoder conditions every spectrum as itself: serving changes nothing."""
    encoder = model.spec
    if not serving or not encoder.redirectable:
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
    """The spectra, molecules, training-spectrum mask and validation spectra of a run of `cfg` (`populations`)."""
    spectra = SpectrumStore()
    mols, pop = populations(cfg, spectra)
    return spectra, mols, pop.train, pop.val


def training_checkpoint(model, opts, hook, ema, cfg, shape, binding, progress) -> dict:
    """A resumable training state (`last.pt`): weights, optimisers, cull hook, EMA, RNGs, the recipe, batch shape and
    split binding, and the loop's `progress` (step, best, epoch, in_epoch, attempt, ...)."""
    return {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts], "hook": hook.state_dict(),
        "ema": ema.state_dict() if ema is not None else None, "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
        "config": asdict(cfg), "shape": shape.record(), "split_binding": binding, **progress,
    }


def restore_training_checkpoint(ckpt: Path, model, opts, hook, ema, cfg, shape, binding, prior_digests=()) -> dict:
    """Restore a `training_checkpoint` after checking its recipe, priors, batch shape and split binding; returns its
    cursor (step, best, epoch, in_epoch, attempt, input_digest: those it holds)."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    previous = canonical_objective_config(state.get("config"))
    if previous is not None and cfg.objective == "contrastive":
        previous["workers"] = cfg.workers  # contrastive batches are planned in the trainer: no loader width to keep
    if previous != canonical_objective_config(asdict(cfg)):
        raise SystemExit(f"{ckpt} recipe differs from the resumed configuration")
    if state.get("prior_digests", []) != list(prior_digests):
        raise SystemExit(f"{ckpt} was trained against other priors than the files now at {cfg.priors}")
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
    return {k: state[k] for k in ("step", "best", "epoch", "in_epoch", "attempt", "input_digest") if k in state}


def run_config(argv: list[str] | None = None) -> tuple[InverseTrainConfig, dict | None]:
    """The run's config from the command line, and with `evaluate` the checkpoint evaluated, whose model and peak cut
    the config takes."""
    cfg = parse_config(InverseTrainConfig(), argv)
    validate_objective_config(cfg)
    evaluated = torch.load(ROOT / cfg.evaluate, map_location="cpu", weights_only=False) if cfg.evaluate else None
    if evaluated is not None:
        cfg.model = InverseConfig(**evaluated["config"]["model"])
        cfg.max_peaks = evaluated["config"]["max_peaks"]
    return cfg, evaluated


STALL_DUMP = "CASMI_STALL_DUMP"
_stall_seconds = 0.0  # while `watching_stalls`: the period of its dumps; 0: off


@contextmanager
def watching_stalls():
    """Dump every thread's stack to stderr when the run makes no progress (`progress`) for `CASMI_STALL_DUMP`
    seconds, and again each period while the stall lasts. Default 600 under mlq (MLQ_JOB_ID set), else off; 0: off.
    A stalled job then names its own wait in its log, where py-spy cannot attach."""
    global _stall_seconds
    _stall_seconds = float(os.environ.get(STALL_DUMP, "600" if "MLQ_JOB_ID" in os.environ else "0"))
    progress()
    try:
        yield
    finally:
        _stall_seconds = 0.0
        faulthandler.cancel_dump_traceback_later()


def progress() -> None:
    """Restart the stall clock of `watching_stalls` (a no-op outside it)."""
    if _stall_seconds > 0:
        faulthandler.dump_traceback_later(_stall_seconds, repeat=True)


def main(argv: list[str] | None = None) -> None:
    session_start = time.monotonic()
    cfg, evaluated = run_config(argv)
    if evaluated is None and not cfg.negative_exclusions:
        # Every objective trains decoys as wrong answers. Stored keys alone can be stale or canonicalised
        # differently, letting held-out-equivalent rows through as negatives (`casmi.inverse.exclusions`).
        raise ValueError("training needs an audited negative-exclusion manifest (negative_exclusions)")
    use_expandable_segments()
    use_blocking_sync()
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    mols, pop = populations(cfg, spectra)
    train, val, npx, groups = pop.train, pop.val, pop.npx, pop.groups
    lists = cfg.objective == "lists"
    t_store = time.time()
    negative_plan = load_negative_plan(cfg, mols, groups) if cfg.negative_plan else None
    side, store = batch_stores(cfg, spectra, mols, pop, device, negative_plan)
    if lists:
        from casmi.inverse import lists as list_objective
        mol_ids = np.array(sorted(groups))
        weights = list_objective.anchor_weights(mol_ids, cfg, pop.e180_only, ROOT)
        ds = list_objective.ListBatches(groups, mols, spectra, cfg, cfg.seed, weights)
        shape = ds.shape = list_objective.list_shape(cfg, *list_objective.fit_list_capacity(ds))
    else:
        ds = contrastive_batches(cfg, mols, pop, lambda ids, drop=None: side.sizes(ids, cfg.max_peaks, drop),
                                 acquisition_population(spectra), negative_plan)
        shape = ds.shape
    collator = DeviceCollator(shape, spectra, side, store, device)
    where = lambda on_host: "host" if on_host else "device"  # noqa: E731
    print(f"batch stores loaded in {time.time() - t_store:.0f}s, on the GPU: molecules {store.nbytes() / 2**30:.2f} GiB "
          f"({where(cfg.molecules_on_host)}), spectra {side.nbytes() / 2**30:.2f} GiB ({where(cfg.spectra_on_host)})",
          flush=True)
    if cfg.ranking_manifest:
        from casmi.inverse.ranking import ShortlistEval
        isomer_eval = ShortlistEval(Path(cfg.ranking_manifest), spectra, shape, cfg.workers)
    else:
        isomer_eval = IsomerEval(val, spectra.mol_id, mols, collator, cfg.val_spectra_per_mol, lib_id=spectra.lib_id,
                                 exclude_generated=negative_plan is not None)
    npx_eval = None
    if cfg.npx_spectra_per_mol:
        npx_eval = IsomerEval(npx, spectra.mol_id, mols, collator, cfg.npx_spectra_per_mol, prefix="npx",
                              exclude_generated=negative_plan is not None)
    def structure_eval(by_structure: dict[int, np.ndarray], prefix: str) -> IsomerEval | None:
        """A fixed random subset of these structures (`fit_structures` of them), a spectrum each, ranked among their
        same-formula decoys."""
        if not cfg.fit_structures or not by_structure:
            return None
        picked = np.random.default_rng(0).choice(np.array(sorted(by_structure)),
                                                 min(cfg.fit_structures, len(by_structure)), replace=False)
        return IsomerEval(np.concatenate([by_structure[m] for m in picked.tolist()]), spectra.mol_id, mols, collator,
                          1, prefix=prefix, lib_id=spectra.lib_id, same_formula_only=True)

    # The training structures (in sample) and, of a fold's fit, the held-out fold's (the same population, out of it).
    structure_evals = [e for e in (structure_eval(groups, "fit"), structure_eval(pop.held_fold, "oof")) if e]

    def validate(forward: GraphedForward, scale: float) -> dict[str, float]:
        """The validation metrics (as test spectra are conditioned, with `serving_condition`) and the npx slice's."""
        with conditioned(model, cfg.serving_condition, cfg.model.serve_domain):
            metrics = isomer_eval(forward, scale, device)
            for structures in structure_evals:
                metrics |= {k: v for k, v in structures(forward, scale, device).items() if not k.endswith("_decoys")}
        if npx_eval is not None:
            for label, domain in (NPX_DOMAINS if model.spec.redirectable else {"native": ""}).items():
                with conditioned(model, True, domain):
                    metrics |= {k.replace("npx", f"npx_{label}", 1): v
                                for k, v in npx_eval(forward, scale, device).items() if not k.endswith("_decoys")}
        return metrics
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": shape.record()}, indent=2))

    steps_per_epoch = len(ds)
    total = int(cfg.epochs * steps_per_epoch)
    model = InverseModel(cfg.model).to(device)
    seen_libraries(model, spectra.lib_id[train])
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
        isomer_eval.save_ranks(run / "eval_ranks.npz")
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
        seen_libraries(model, spectra.lib_id[train])
        print(f"model from {cfg.init_model} ({initial.get('weights', 'raw')} weights, step {initial['step']}); "
              f"negatives recorded as {binding['negatives'] or 'held-out-key masks'}", flush=True)
        del initial
    if cfg.init_common:
        transfer_common_state(model, ROOT / cfg.init_common)
        seen_libraries(model, spectra.lib_id[train])
        torch.manual_seed(cfg.seed)  # added modules must not shift training dropout RNG
    opts = make_inverse_optimizers(model, cfg)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        bit_head = load_bit_head(cfg, device)  # its initialisation must not shift the training dropout RNG
    if bit_head is not None:  # its own optimisers, stepped with the model's; the head is not part of the model
        found = bit_head.covers(torch.from_numpy(np.unique(mols.hashes[OWNER][np.unique(spectra.mol_id[train])])).to(device))
        print(f"bit head: {found:.4f} of the training structures' keys have bits", flush=True)
        if found < 0.95:
            raise ValueError(f"{cfg.aux_bits} covers {found:.3f} of the training structures; is it this split's?")
        opts += make_optimizers(bit_head, [m.weight for m in bit_head.modules() if isinstance(m, nn.Linear)], cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    schedule = SimpleNamespace(lr=cfg.lr, min_lr_frac=cfg.min_lr_frac, schedule=cfg.schedule,
                               decay=round(cfg.decay_epochs * steps_per_epoch))
    epoch_selection = bool(cfg.ema_selection_epochs)
    eval_steps = evaluation_steps(cfg, steps_per_epoch, total)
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
    prior_digests = [file_digest(ROOT / path) for path in cfg.priors]  # the priors' bytes, not just their paths
    inputs = InputDigest(device)  # the epoch's input proof (`casmi.input_digest`), written to inputs.jsonl
    if ckpt.exists():
        cursor = restore_training_checkpoint(ckpt, model, opts, hook, ema, cfg, shape, binding, prior_digests)
        if bit_head is not None:
            bit_head.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["bit_head"])
        step, best, ds.epoch, in_epoch = cursor["step"], cursor["best"], cursor["epoch"], cursor["in_epoch"]
        attempt = cursor.get("attempt", attempt)
        inputs.load(cursor.get("input_digest"), in_epoch if in_epoch < steps_per_epoch else 0)
        if epoch_selection and math.isfinite(best):
            saved = torch.load(run / "best.pt", map_location="cpu", weights_only=False, mmap=True)
            if saved["weights"] not in ("raw", "ema") or not 0 < saved["step"] <= step or saved["selection_value"] != best \
                    or binding_changes(saved, binding) or saved.get("prior_digests", []) != prior_digests:
                raise SystemExit("epoch selection resumed without its matching best checkpoint")
            del saved
    reference, cull_from = {}, cfg.cull_from_epoch * steps_per_epoch
    if cfg.cull_reference:
        if not epoch_selection or cfg.cull_margin < 0:
            raise ValueError("cull_reference culls epoch selection's runs, at a margin of 0 or more")
        reference = reference_curve(cfg)
        if missing := [s for s in eval_steps if s >= cull_from and s not in reference]:
            raise ValueError(f"cull_reference {cfg.cull_reference} logged no {cfg.select} at steps {missing}")
    if epoch_selection and hook.state_dict()["evaluations"] + len(eval_steps) - bisect_right(eval_steps, step) >= \
            cfg.cull_warmup + cfg.cull_patience:
        raise ValueError("epoch selection would skip a cull decision the schedule could reach")
    checkpointer = Checkpointer(ckpt, lambda: training_checkpoint(
        model, opts, hook, ema, cfg, shape, binding,
        {"step": step, "best": best, "epoch": ds.epoch, "in_epoch": in_epoch, "attempt": attempt,
         "prior_digests": prior_digests, "input_digest": inputs.state(),
         **({"bit_head": bit_head.state_dict()} if bit_head is not None else {})}), cfg.checkpoint_minutes)

    forward_model = partial(model, return_raw=True) if cfg.sigreg_weight else model
    fwd = compile_static(forward_model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    regularizer = SIGReg(256).to(device) if cfg.sigreg_weight else None
    if lists:
        loss_fn = compiled(partial(list_objective.list_loss, inv_weight=cfg.list_inv_weight,
                                   cross_weight=cfg.list_cross_weight, batch_weight=cfg.batch_weight), variants=2)
        names = list_objective.STATS
    else:
        loss_fn = partial(
            contrastive_loss, cross_weight=cfg.cross_weight, iso_infonce_weight=cfg.iso_infonce_weight,
            csls_alpha=cfg.csls_alpha, csls_topk=cfg.csls_topk, sigreg_weight=cfg.sigreg_weight,
            sigreg=regularizer)
        if bit_head is not None:
            loss_fn = partial(with_bit_head, loss_fn=loss_fn, head=bit_head, weight=cfg.aux_weight)
        loss_fn = compiled(loss_fn, variants=2)
        names = stats_names(cross, supervised=supervised_enabled(cfg), aux=bit_head is not None)
    train_step = ContrastiveStep(model, fwd, loss_fn, opts, ema, batch, len(names), cfg.max_grad_norm,
                                 prior=load_priors(cfg, binding, device))
    train_step.after_load = inputs.observe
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
        progress()
        metrics = validate(eval_forward, model.scale().item())
        progress()
        return metrics

    def pause(message: str) -> None:
        checkpointer.maybe_save(force=True)
        checkpointer.close()  # last.pt durable before the state announcing it
        write_run_state(run, "paused", step, total, best)
        writer.close()
        print(message, flush=True)

    def selected(metrics: dict[str, float], kind: str) -> tuple:
        return kind, metrics[cfg.select], {k: v.clone() for k, v in model.state_dict().items()}, \
            isomer_eval.last_scores.copy() if cfg.ranking_manifest else None, dict(metrics)

    def candidate(kind: str, value: float, weights: dict, metrics: dict) -> dict:
        return {"model": weights, "config": asdict(cfg), "step": step, "weights": kind, "selection": cfg.select,
                "selection_value": value, "metrics": metrics, "split_binding": binding,
                "prior_digests": prior_digests}

    def keep_candidates(candidates: list[tuple]) -> None:
        """With epoch selection, each candidate (raw and EMA) as its own checkpoint (`{kind}-step{step}.pt`): a later
        read can take one the selection passed over without retraining."""
        for kind, value, weights, _, metrics in candidates:
            save_atomic(candidate(kind, value, weights, metrics), run / f"{kind}-step{step}.pt")

    def keep_best(candidates: list[tuple]) -> None:
        nonlocal best
        kind, value, weights, selected_scores, selected_metrics = max(candidates, key=lambda c: c[1])
        if value <= best:
            return
        best = value
        save_atomic(candidate(kind, value, weights, selected_metrics), run / "best.pt")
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
        next_eval = eval_steps[bisect_right(eval_steps, step)]
        stop = in_epoch + min(next_eval - step, steps_per_epoch - in_epoch,
                              refresh - step % refresh if refresh else total)
        if lists:  # list batches are collated on the host, by loader processes
            from torch.utils.data import DataLoader
            ds.skip, ds.stop = in_epoch, stop
            loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=False,
                                **({"prefetch_factor": 2} if cfg.workers else {}))
            items = ((item["index"], item["buf"], item["key"]) for item in loader)
        else:  # planned here while the previous step runs, collated on the device
            items = ds.keyed_batches(collator, in_epoch, stop)
        for index, buf, key in items:
            next_evaluates = step + 1 == next_eval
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
                eval_forward(buf)
                torch.cuda.empty_cache()
            scale = lr_at(step, total, warmup, schedule) / cfg.lr
            set_lr_scale(opts, scale)
            train_step(buf)
            inputs.index(key)
            step += 1
            progress()
            in_epoch = index + 1
            if in_epoch == steps_per_epoch or step == total:
                with (run / "inputs.jsonl").open("a") as stream:
                    stream.write(json.dumps(inputs.close(ds.epoch, step) | {"attempt": attempt}) + "\n")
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
            evaluating = step == next_eval
            if not evaluating:
                checkpointer.maybe_save()
                if cfg.session_minutes > 0 and time.monotonic() - session_start >= 60 * cfg.session_minutes:
                    checkpointer.maybe_save(force=True)
                    checkpointer.close()
                    write_run_state(run, "paused", step, total, best)
                    writer.close()
                    print(f"session paused safely at step {step}/{total}", flush=True)
                    return
        # Exhausting the bounded iterator shuts down a list loader's worker pool before any
        # raw/EMA evaluation, including at the final batch.
        evaluating = step == next_eval
        decision = None
        if evaluating:
            metrics = evaluate()
            ranks = run / "val_ranks"
            ranks.mkdir(exist_ok=True)
            isomer_eval.save_ranks(ranks / f"raw-step{step}.npz")
            candidates = [selected(metrics, "raw")]
            if ema is not None:
                with ema.applied():
                    m = evaluate()
                    isomer_eval.save_ranks(ranks / f"ema-step{step}.npz")
                    candidates.append(selected(m, "ema"))
                metrics |= {f"ema_{k}": v for k, v in m.items() if not k.endswith("_decoys")}
            record(metrics)
            if epoch_selection:
                keep_candidates(candidates)
                value = max(c[1] for c in candidates)
                if reference and step >= cull_from and value < reference[step] - cfg.cull_margin:
                    decision = CullDecision(True, len(eval_steps), 0, (), (
                        f"{cfg.select} {value:.4f} trails {cfg.cull_reference}'s {reference[step]:.4f} at step "
                        f"{step} by more than {cfg.cull_margin}"))
            else:
                decision = hook(**{k: metrics[k] for k in metrics_spec})
            keep_best(candidates)
            del candidates  # their weight copies outside the step's graph pool, until the next evaluation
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
    with watching_stalls():
        main()
