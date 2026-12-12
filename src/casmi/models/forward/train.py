"""Generative training of the forward model: maximise log P(spectrum | molecule, conditions).

Molecules are the sampling unit (every eligible molecule once per epoch, with up to R of its spectra),
so heavily re-measured library compounds do not dominate. Shuffled molecules are packed greedily into
batches of a static shape (BatchShape, fitted to a budget of (spectrum, fragment) pairs, which dominate
compute), and the whole train step runs as one CUDA graph (casmi.forward.graph).

The schedule counts planned batches (`Progress`): a batch that overflows the static shape trains as several
physical updates, and the run still trains every planned batch whole. Until 2026-10-24 the schedule's length,
warmup, evaluations and end were planned batches but its position was physical updates, so each overflow part
put a run's schedule one batch ahead of its data and the run ended that many batches short of its epochs (the
FCP control was two ahead at its cull, the query arm one); those checkpoints lack `batches` and are not resumed
under this schedule.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic, to_cpu
from casmi.config import parse_config
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, compiled, use_expandable_segments
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import (
    N_PEAK_FEATURES,
    BatchOverflow,
    BatchShape,
    Collator,
    MoleculeSource,
    item_costs,
    pack_greedy,
)
from casmi.forward.graph import TrainStep
from casmi.forward.local import LocalConfig, LocalForwardModel
from casmi.forward.model import NOISE_GATES, ForwardConfig, ForwardModel
from casmi.forward.rag import RagForwardModel, RagSettings, RefBatchShape, make_rag_collator, shape_from
from casmi.forward.reference import Neighbours
from casmi.holdout import STRUCTURES, binding_changes, require_kept_from, split_binding
from casmi.molstore import MolStore
from casmi.spectra import LIB_INDEX, SpectrumStore
from casmi.tb import SummaryWriter
from casmi.training import (
    EMA,
    device_lrs,
    eligible_spectra,
    ema_decay,
    group_by_mol,
    lr_at,
    make_optimizers,
    set_lr_scale,
)

if TYPE_CHECKING:
    from casmi.forward.refit import PreparedFit

ROOT = Path(__file__).resolve().parents[4]
AUTOCULL_EXIT = 3


@dataclass
class TrainConfig:
    # "graph": ForwardModel (graph transformer, `model`); "local": LocalForwardModel (`local`); "rag":
    # RagForwardModel (`model` plus the reference side `rag`, casmi.forward.rag)
    architecture: str = "graph"
    model: ForwardConfig = field(default_factory=ForwardConfig)
    local: LocalConfig = field(default_factory=LocalConfig)
    rag: RagSettings = field(default_factory=RagSettings)
    molstore: str = "data/molstore/corpus"
    splits: str = "data/splits"
    run_dir: str = "runs/forward/base"
    epochs: float = 30.0
    lr: float = 4e-4
    weight_decay: float = 0.05
    # "normuon": Muon with Polar Express, neuron-wise normalisation and cautious weight decay on hidden
    # weight matrices, AdamW on the rest (casmi.optim); "muon": plain Muon. The inverse model's sweep set
    # the lr (0.02 was too high).
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05  # decoupled, lr-scaled (cautious for normuon)
    # Durations in epochs, so the schedule does not depend on the batch size.
    # > 0: also evaluate an exponential moving average of the weights over about this many epochs; the
    # better of the two is kept.
    ema_epochs: float = 0.5
    warmup_epochs: float = 1.0
    min_lr_frac: float = 0.05
    spectra_per_mol: int = 4
    # Static batch shape (BatchShape.fit): pairs per batch; every other dimension at this quantile of
    # pair-budgeted batches; token rows and fragment chunks; edge capacity per peak.
    pair_budget: int = 1_900_000  # ~13.9 GiB peak (6.8 GiB per million pairs): the old step's 11.7 GiB plus ~2 GB
    shape_quantile: float = 0.99
    row_len: int = 256
    chunk_len: int = 256
    edges_per_peak: float = 2.5
    max_peaks: int = 128
    intensity_power: float = 0.5
    acquisition_augmentation: bool = False
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    eval_every_epochs: float = 0.5
    workers: int = 14
    seed: int = 0
    compile_mode: str = "default"
    checkpoint_minutes: float = 5.0  # resumable last.pt at least this often (and at every evaluation)
    session_minutes: float = 0.0  # graceful resumable session; 0 means unlimited
    ranking_manifest: str = ""  # frozen development candidate lists; empty selects likelihood
    retain_eval_snapshots: bool = False  # full half-epoch inference archive, if disk budget permits
    cull_warmup: int = 6
    cull_patience: int = 8
    cull_min_delta: float = 0.005
    ranking_cull_min_delta: float = 0.003
    # Start from this checkpoint's weights (`initialise`): a model of this recipe, kept from this run's held-out data.
    init: str = ""
    # Fit one library's condition embedding row of the `init` model and nothing else (`train_only_lib_row`), with every
    # training and validation spectrum conditioned as that library: a row for spectra of a library the model never
    # trained on (the competition test's, `casmi.data.test_set.PROXY_LIB`) from the spectra it did train on.
    fit_lib: str = ""
    libs: list[str] = field(default_factory=list)  # train and validate on these libraries' spectra only; empty: all


@dataclass(frozen=True)
class Schedule:
    """An epoch's batches as flat arrays: item i is molecule `mol[i]` with spectra
    `spec[spec_off[i]:spec_off[i + 1]]`, batch j items `ends[j - 1]:ends[j]`. Forked loader workers share it
    through copy-on-write: arrays carry no per-object reference counts, so reading them dirties no pages,
    and a batch's Python lists exist only while it is collated."""

    mol: np.ndarray
    spec_off: np.ndarray
    spec: np.ndarray
    ends: np.ndarray

    @classmethod
    def pack(cls, items: list[tuple[int, list[int]]], ends: np.ndarray) -> Schedule:
        counts = np.fromiter((len(s) for _, s in items), np.int64, len(items))
        return cls(np.fromiter((m for m, _ in items), np.int64, len(items)), np.r_[0, np.cumsum(counts)],
                   np.fromiter((x for _, s in items for x in s), np.int64, int(counts.sum())),
                   np.asarray(ends, np.int64))

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, j):
        if isinstance(j, slice):
            return [self[k] for k in range(*j.indices(len(self)))]
        j = range(len(self))[j]
        a, b = (int(self.ends[j - 1]) if j else 0), int(self.ends[j])
        return [(int(self.mol[i]), self.spec[self.spec_off[i] : self.spec_off[i + 1]].tolist()) for i in range(a, b)]

    def __iter__(self) -> Iterator[list[tuple[int, list[int]]]]:
        return (self[j] for j in range(len(self)))


class MoleculeBatchSampler:
    """Shuffles molecules each epoch, samples up to `spectra_per_mol` spectra each, and packs them in that
    order into batches: a batch closes when the next molecule would exceed one of `limits` (per COSTS
    dimension; set from the BatchShape before use).

    The training loop sets `epoch` and `skip` (batches already consumed in that epoch, for exact
    resumption); workers receive a fresh copy every epoch. An epoch's schedule is a pure function of
    (seed, epoch, limits) and is kept once built: `make_loader`'s loader builds it in the main process
    before its workers start, so they inherit it rather than each rebuilding it. With `all_spectra` (evaluation,
    no shuffle), every spectrum is used: a molecule's spectra are split into items of `spectra_per_mol`.
    """

    def __init__(self, groups: dict[int, np.ndarray], store: MolStore, n_peaks: np.ndarray, cfg: TrainConfig, seed: int,
                 shuffle: bool = True, all_spectra: bool = False):
        self.mols = np.array(sorted(groups))
        self.groups = groups
        self.store = store
        self.n_peaks = n_peaks
        self.cfg = cfg
        self.seed = seed
        self.shuffle = shuffle
        self.all_spectra = all_spectra
        self.limits: np.ndarray | None = None
        self.epoch = 0
        self.skip = 0
        self._schedule: tuple[tuple, Schedule] | None = None

    def items(self) -> list[tuple[int, list[int]]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.mols) if self.shuffle else self.mols
        R = self.cfg.spectra_per_mol
        caps = (rng.choice([1, min(2, R), R], len(order), p=[.20, .10, .70])
                if self.cfg.acquisition_augmentation and self.shuffle and R > 1 else np.full(len(order), R))
        items = []
        for m, cap in zip(order, caps, strict=True):
            specs = self.groups[m]
            if self.all_spectra:
                items.extend((int(m), [int(x) for x in specs[i : i + R]]) for i in range(0, len(specs), R))
                continue
            if len(specs) > cap:
                specs = rng.choice(specs, cap, replace=False) if self.shuffle else specs[:cap]
            items.append((int(m), [int(x) for x in specs]))
        return items

    def costs(self, items: list[tuple[int, list[int]]]) -> np.ndarray:
        return item_costs(self.store, self.n_peaks, items, self.cfg.max_peaks)

    def batches(self) -> Schedule:
        """This epoch's batches (built once per (epoch, limits))."""
        key = (self.epoch, None if self.limits is None else self.limits.tobytes())
        if self._schedule is None or self._schedule[0] != key:
            items = self.items()
            self._schedule = (key, Schedule.pack(items, pack_greedy(self.costs(items), self.limits)))
        return self._schedule[1]


def fit_shape(sampler: MoleculeBatchSampler, cfg: TrainConfig) -> BatchShape:
    """The static batch shape for this data (deterministic, so a resumed run gets the same one)."""
    return fit_batch_shape(sampler.costs(sampler.items()), cfg, cfg.pair_budget)


def fit_batch_shape(costs: np.ndarray, cfg: TrainConfig, pair_budget: int) -> BatchShape:
    """`BatchShape.fit` for items of these costs under `cfg`'s recipe (with the reference fields for "rag", the
    per-peak spectrum features for a per-peak noise model)."""
    shape = BatchShape.fit(costs, pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len, cfg.edges_per_peak)
    if cfg.architecture != "local" and cfg.model.noise_gate == "peak":
        shape = replace(shape, peak_feats=N_PEAK_FEATURES)
    return RefBatchShape.extend(shape, cfg.rag.ref_entries_per_spectrum) if cfg.architecture == "rag" else shape


def collate_fitting(collator: Collator, items: list[tuple[MoleculeSource, list[int]]]) -> list[tuple[list, dict]]:
    """(items, batch) parts covering `items`: one batch unless they overflow the static shape (edges or
    row packing, which the sampler cannot see), then halves, recursively, down to single spectra."""
    try:
        return [(items, collator(items))]
    except BatchOverflow:
        if len(items) > 1:
            h = len(items) // 2
            return collate_fitting(collator, items[:h]) + collate_fitting(collator, items[h:])
        src, specs = items[0]
        if len(specs) == 1:
            raise
        h = len(specs) // 2
        return collate_fitting(collator, [(src, specs[:h])]) + collate_fitting(collator, [(src, specs[h:])])


class StoreCollator:
    """Maps a sampler batch (index, molecule ids) to {"index", "parts": [batch, ...]}; picklable for workers."""

    def __init__(self, store: MolStore, collator: Collator):
        self.store = store
        self.collator = collator

    def __call__(self, batch):
        ((index, items),) = batch
        parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for m, specs in items])
        return {"index": index, "parts": [b for _, b in parts]}


class _SamplerDataset(torch.utils.data.IterableDataset):
    """Yields the sampler's (index, batch) pairs from `skip` on, sharded round-robin across loader workers
    (order preserved); a worker materialises only its own batches."""

    def __init__(self, sampler: MoleculeBatchSampler):
        self.sampler = sampler

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        schedule, skip = self.sampler.batches(), self.sampler.skip
        for k, i in enumerate(range(skip, len(schedule))):
            if info is None or k % info.num_workers == info.id:
                yield i, schedule[i]


class ScheduledLoader:
    """A `DataLoader` over a sampler's epoch that builds the epoch's schedule in this process before each
    pass starts its workers (forked, they inherit it; `MoleculeBatchSampler.batches`)."""

    def __init__(self, loader: DataLoader, sampler: MoleculeBatchSampler):
        self.loader = loader
        self.sampler = sampler

    def __iter__(self):
        self.sampler.batches()
        return iter(self.loader)


def make_loader(sampler: MoleculeBatchSampler, store, collator, workers: int) -> ScheduledLoader:
    return ScheduledLoader(DataLoader(
        _SamplerDataset(sampler), batch_size=1, collate_fn=StoreCollator(store, collator),
        num_workers=workers, pin_memory=True, persistent_workers=False,
        prefetch_factor=4 if workers else None,
        # Iterator creation must not advance dropout RNG, including after a session resume.
        generator=torch.Generator().manual_seed(sampler.seed),
    ), sampler)


class ReplayLoader:
    """A loader over a fixed input (the validation set): the first pass collates through `loader` and keeps
    the items, later passes replay them, so repeated evaluations never re-collate identical batches."""

    def __init__(self, loader: Iterable[dict]):
        self.loader = loader
        self.items: list[dict] | None = None

    def __iter__(self) -> Iterator[dict]:
        if self.items is None:
            self.items = list(self.loader)
        return iter(self.items)


def build_model(cfg: TrainConfig, pair_lse_backend: str = "scatter") -> ForwardModel | LocalForwardModel:
    if cfg.architecture == "graph":
        return ForwardModel(cfg.model, pair_lse_backend=pair_lse_backend)
    if cfg.architecture == "rag":
        return RagForwardModel(cfg.model, cfg.rag, pair_lse_backend=pair_lse_backend)
    if cfg.architecture == "local":
        if pair_lse_backend != "scatter":
            raise ValueError("the local forward model reduces pairs by scatter only")
        return LocalForwardModel(cfg.local)
    raise ValueError(f"unknown forward architecture {cfg.architecture!r}")


def make_collator(spectra: SpectrumStore, shape: BatchShape, cfg: TrainConfig,
                  neighbours: Neighbours | None = None) -> Collator:
    """The recipe's collator. For "rag", `neighbours` are the target store's (default: the training corpus's,
    `cfg.rag.neighbours`)."""
    kwargs = {"max_peaks": cfg.max_peaks, "intensity_power": cfg.intensity_power}
    if cfg.architecture == "rag":
        if neighbours is None:
            neighbours = Neighbours.load(ROOT / cfg.rag.reference_dir / cfg.rag.neighbours)
        return make_rag_collator(spectra, shape, cfg.rag, neighbours, **kwargs)
    return Collator(spectra, shape, pair_codes=cfg.architecture != "local", **kwargs)


def hidden_matrices(model: ForwardModel | LocalForwardModel) -> list[torch.nn.Parameter]:
    """Weights Muon applies to: Linear layers between hidden states, i.e. not the item head (an output
    layer over a large vocabulary) and not the narrow score / gate projections. A model declares its output layers
    (`output_layers`); one that does not has the item head alone."""
    outs = model.output_layers if hasattr(model, "output_layers") else (model.item_out,)
    return [m.weight for m in model.modules()
            if isinstance(m, torch.nn.Linear) and min(m.weight.shape) >= 16 and not any(m is out for out in outs)]


def initialise(model: ForwardModel | LocalForwardModel, ckpt: Path, cfg: TrainConfig, binding: dict) -> None:
    """Loads the weights of `ckpt` into `model`, a model of the same recipe kept from what this run (of split binding
    `binding`) is kept from (`casmi.holdout.require_kept_from`; the forward trainer sees no negatives).

    A retrieval-augmented run also starts from a plain graph model of its `model` recipe: its reference modules
    enter at zero, so it starts as exactly that model. A run may also replace the noise model (`ForwardConfig.
    noise_gate`) of an otherwise identical recipe: the old gate's parameters are dropped and the new gate starts
    from its own initialisation."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    recorded = state["config"]
    architecture = recorded.get("architecture", "graph")
    extends = architecture == "graph" and cfg.architecture == "rag"
    if architecture in ("graph", "rag"):
        base = ForwardConfig(**recorded["model"])
        regated = base.noise_gate != cfg.model.noise_gate
        gate_fields = {k: getattr(cfg.model, k) for k in ("noise_gate", "noise_dim", "noise_layers")}
        same = (replace(base, **gate_fields) if regated else base) == cfg.model
    else:
        regated, same = False, LocalConfig(**recorded["local"]) == cfg.local
    if not same or not (architecture == cfg.architecture or extends):
        raise ValueError(f"{ckpt} is a model of another recipe than this run's")
    require_kept_from(ckpt, state, binding, cfg.splits, None)
    if not extends and not regated:
        model.load_state_dict(state["model"])
        return
    weights = state["model"]
    if regated:
        old = NOISE_GATES[base.noise_gate]
        weights = {k: v for k, v in weights.items() if k.split(".")[0] != old}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    added = set(RagForwardModel.REFERENCE_MODULES) if extends else set()
    if regated:
        added.add(NOISE_GATES[cfg.model.noise_gate])
    if unexpected or set(missing) != {name for name in model.state_dict() if name.split(".")[0] in added}:
        raise ValueError(f"{ckpt}: not the base of this model ({missing}, {unexpected})")


def train_only_lib_row(model: ForwardModel | LocalForwardModel, lib: str) -> None:
    """Freezes every parameter of `model` but its library embedding, whose gradient is masked to the row of `lib`.
    Embeddings take no weight decay (`casmi.training.param_groups`), so AdamW leaves every other row bitwise as it
    was: their moments stay zero."""
    for p in model.parameters():
        p.requires_grad_(False)
    weight = model.cond.lib.weight
    weight.requires_grad_(True)
    row = torch.zeros_like(weight[:, :1])
    row[LIB_INDEX[lib]] = 1
    weight.register_hook(lambda grad: grad * row)


@dataclass
class Progress:
    """A run's place in its schedule. The schedule (warmup, cosine decay, evaluations, the end) counts planned
    batches, `total` of them (`epochs` times the first epoch's count): a planned batch that overflows the static
    shape (`collate_fitting`) trains as several physical updates, each at its share of the batch's position, so
    every planned batch trains whole and a run's exposure does not depend on how much of it overflowed.

    `step` counts physical (optimizer) updates and `batches` completed planned batches; `in_epoch` and `in_part`
    are the next update's batch of the epoch (`MoleculeBatchSampler.epoch`) and part of that batch."""

    step: int = 0
    batches: int = 0
    in_epoch: int = 0
    in_part: int = 0


def physical_updates(loader: Iterable[dict], sampler: MoleculeBatchSampler, progress: Progress,
                     total: int) -> Iterator[tuple[dict, float, bool]]:
    """(part, schedule position in planned batches, whether it completes its planned batch) of each physical
    update until `total` planned batches have trained, from `progress` on; `progress` (and `sampler.epoch`)
    already count an update when it is yielded, so a checkpoint taken after training it resumes after it."""
    while progress.batches < total:
        sampler.skip = progress.in_epoch
        for item in loader:
            parts = item["parts"]
            for k in range(progress.in_part, len(parts)):
                position = progress.batches + k / len(parts)
                completes = k == len(parts) - 1
                progress.step += 1
                if completes:
                    progress.batches += 1
                    progress.in_epoch, progress.in_part = item["index"] + 1, 0
                else:
                    progress.in_part = k + 1
                yield parts[k], position, completes
                if progress.batches >= total:
                    return
        sampler.epoch += 1
        progress.in_epoch = progress.in_part = 0


def evaluates(progress: Progress, completes: bool, eval_every: int, total: int) -> bool:
    """Whether the update just trained (`progress` already counts it) is followed by an evaluation: once the last
    part of every `eval_every`-th planned batch, and of the last, has trained."""
    return completes and (progress.batches % eval_every == 0 or progress.batches == total)


def after_update(status: str, progress: Progress, total: int, *, evaluated: bool, culled: bool,
                 session_due: bool) -> tuple[str, bool]:
    """(status, whether last.pt is saved now) after an update: culled by the evaluation that followed it,
    completed at the end of the schedule, paused when a running session is due. last.pt is saved at every
    evaluation, at a session's end and at a terminal status, and otherwise when the checkpointer is due."""
    if culled:
        status = "culled"
    elif progress.batches >= total:
        status = "completed"
    if session_due and status == "running":
        status = "paused"
    return status, evaluated or session_due or status != "running"


def kept_from(cfg: TrainConfig, structures: Path = STRUCTURES) -> dict:
    """The split binding of a run of `cfg` (`casmi.holdout`): it trains on no negatives, and its best weights are
    picked by its ranking manifest, if any."""
    return split_binding(ROOT / cfg.splits, negatives=False,
                         selection=ROOT / cfg.ranking_manifest if cfg.ranking_manifest else None, structures=structures)


def model_record(model: dict, cfg: TrainConfig, shape: BatchShape, progress: Progress, binding: dict,
                 **extra) -> dict:
    """A checkpoint of the model state `model` after `progress`, with `extra`: what scores, initialises or resumes
    from it reads (`config`, `split_binding`)."""
    return {"model": model, "config": asdict(cfg), "shape": asdict(shape), "step": progress.step,
            "batches": progress.batches, "split_binding": binding, **extra}


def resume_record(model: ForwardModel | LocalForwardModel, opts: list, hook: AutoCullHook, ema: EMA | None, progress: Progress,
                  sampler: MoleculeBatchSampler, best: float, status: str, selection_metric: str,
                  evaluations: list[dict], cfg: TrainConfig, shape: BatchShape, binding: dict) -> dict:
    """last.pt: everything a session resumes from, at its place in the schedule and in every random stream."""
    return model_record(
        model.state_dict(), cfg, shape, progress, binding, opt=[opt.state_dict() for opt in opts],
        hook=hook.state_dict(), ema=ema.state_dict() if ema is not None else None, in_epoch=progress.in_epoch,
        in_part=progress.in_part, best=best, epoch=sampler.epoch, rng_cpu=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state(), rng_numpy=np.random.get_state(), rng_python=random.getstate(),
        status=status, selection_metric=selection_metric, evaluations=evaluations)


def evaluate(forward: GraphedForward, loader) -> dict[str, float]:
    """Mean spectrum log-likelihood and explained intensity over the loader's spectra."""
    sums = torch.zeros(3, device=forward.batch.buf.device, dtype=torch.float64)
    for item in loader:
        for part in item["parts"]:
            out = forward(part["buf"])
            valid = forward.batch.views["spec_valid"]
            sums += torch.stack([out["spec_ll"].sum(), out["explained"].sum(), valid.sum()]).double()
    ll, expl, n = sums.tolist()
    return {"val_ll": ll / n, "val_explained": expl / n}


@contextmanager
def preserve_rng():
    """Evaluation and its loaders/compilation cannot change subsequent training random draws."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    numpy = np.random.get_state()
    python = random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(numpy)
        random.setstate(python)


def terminal_checkpoint_status(state: dict, total: int) -> str | None:
    """Never continue a completed or culled run just because another session was requested."""
    if state.get("status") in ("completed", "culled"):
        return state["status"]
    if state.get("hook", {}).get("culled"):
        return "culled"
    # Without `batches`, the checkpoint's schedule ended at `total` physical updates.
    if state.get("batches", state["step"]) >= total:
        return "completed"
    return None


def publish_run_state(run: Path, state: dict, total: int, selection_metric: str,
                      *, status: str | None = None) -> None:
    """Publish small orchestration metadata from an already completed checkpoint write.

    Also used on terminal resume: last.pt is authoritative if a process died between
    its atomic rename and this metadata's rename.
    """
    best = state["best"]
    metadata = run / "run_state.json"
    temporary = metadata.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "status": status or state["status"], "step": state["step"], "batches": state.get("batches"),
        "total_batches": total,
        "epoch": state["epoch"], "in_epoch": state["in_epoch"], "in_part": state["in_part"],
        "selection_metric": state.get("selection_metric", selection_metric),
        "best": best if math.isfinite(best) else None,
        "evaluations": len(state.get("evaluations", [])),
    }, indent=2))
    temporary.replace(metadata)


def training_population(cfg: TrainConfig, spectra: SpectrumStore, store: MolStore) -> tuple[np.ndarray, np.ndarray]:
    ok = eligible_spectra(spectra, store, cfg)
    if cfg.libs:
        ok &= np.isin(spectra.lib_id, [LIB_INDEX[lib] for lib in cfg.libs])
    if cfg.fit_lib:
        spectra.lib_id = np.full_like(spectra.lib_id, LIB_INDEX[cfg.fit_lib])
    splits = ROOT / cfg.splits
    train_mask = ok.copy()
    train_mask[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    train_mask[np.load(splits / "train_excluded_spectra.npy")] = False
    val = np.load(splits / "val_spectra.npy")
    return np.flatnonzero(train_mask), val[ok[val]]


def train(cfg: TrainConfig, *, refit: PreparedFit | None = None,
          yield_requested: Callable[[], bool] | None = None, resident_inputs=None, resident_window_capacity: int = 0,
          record_io: Callable[[str, int], None] | None = None, residual_geometry=None) -> None:
    if cfg.session_minutes < 0:
        raise ValueError("session_minutes must be non-negative")
    if cfg.fit_lib and not cfg.init:
        raise ValueError("fit_lib fits a row of a trained model: set init")
    if bool(cfg.model.rearrangement_terms) != (residual_geometry is not None) or (
            residual_geometry is not None and (resident_inputs is None or cfg.architecture != "graph" or
                                               residual_geometry.terms != cfg.model.rearrangement_terms)):
        raise ValueError("rearrangement training requires matching resident geometry and a graph forward model")
    if cfg.acquisition_augmentation and (cfg.intensity_power != 0.5 or cfg.model.noise_gate != "molecule"):
        raise ValueError("acquisition augmentation expects sqrt-intensity targets and no peak-side feature cache")
    session_start = time.monotonic()
    use_expandable_segments()

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    ckpt = run / "last.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else None
    if record_io is not None:
        record_io("checkpoint", state["step"] if state is not None else 0)
    if refit is None:
        spectra = SpectrumStore()
        binding = kept_from(cfg)
    else:
        if state is not None:
            refit.require_resume(state)
        spectra = SpectrumStore(refit.data / "corpus/spectra_store")
        binding = refit.binding
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = cfg.local.n_adducts = len(spectra.adducts)
    train_specs, val_specs = refit.rows(spectra) if refit is not None else training_population(cfg, spectra, store)

    n_peaks = np.diff(spectra.peak_off)
    train_groups = group_by_mol(train_specs, spectra.mol_id)
    val_groups = group_by_mol(val_specs, spectra.mol_id)
    sampler = MoleculeBatchSampler(train_groups, store, n_peaks, cfg, cfg.seed)
    val_sampler = MoleculeBatchSampler(val_groups, store, n_peaks, cfg, 0, shuffle=False, all_spectra=True)
    shape = fit_shape(sampler, cfg)
    if residual_geometry is not None:
        shape = residual_geometry.shape(shape)
    sampler.limits = val_sampler.limits = shape.limits()
    if resident_inputs is None:
        collator = make_collator(spectra, shape, cfg)
        train_loader = make_loader(sampler, store, collator, cfg.workers)
        val_loader = ReplayLoader(make_loader(val_sampler, store, collator, cfg.workers))
    else:
        from casmi.forward.resident import ResidentCollator, ResidentLoader

        if record_io is not None:
            record_io("before_upload", state["step"] if state is not None else 0)
        if residual_geometry is None:
            resident = ResidentCollator(resident_inputs.store, resident_inputs.spectra, shape, device,
                                        window_capacity=resident_window_capacity)
        else:
            from casmi.forward.residual_resident import ResidualResident

            resident = ResidualResident(resident_inputs.store, resident_inputs.spectra, shape, device, residual_geometry,
                                        window_capacity=resident_window_capacity)
        if record_io is not None:
            record_io("after_upload", state["step"] if state is not None else 0)
        expand_batch = resident.expand
        if cfg.acquisition_augmentation and residual_geometry is None:
            def expand_batch(descriptor):
                fields, status = resident.expand(descriptor)
                # A changed view sampler can hit wider raw windows than the original
                # plan. Split the physical batch instead of truncating or aborting it.
                return fields, torch.stack((status.sum(), torch.zeros_like(status[0])))

        expand = compiled(expand_batch, variants=2, fullgraph=True)  # one fixed-length descriptor
        train_loader = ResidentLoader(sampler, store, resident_inputs, resident, expand)
        val_loader = ResidentLoader(val_sampler, store, resident_inputs, resident, expand)
    epoch0 = sampler.batches()
    steps_per_epoch = len(epoch0)
    total = int(cfg.epochs * steps_per_epoch)
    # Loss = summed spectrum log-likelihood over a fixed per-batch spectrum count, so every spectrum gets
    # the same gradient weight whatever the size of the batch it lands in.
    spectra_per_batch = sum(len(sp) for b in epoch0 for _, sp in b) / steps_per_epoch

    selection_metric = "ranking_macro_mrr25" if cfg.ranking_manifest else "val_ll"
    if state is not None and (terminal := terminal_checkpoint_status(state, total)) is not None:
        publish_run_state(run, state, total, selection_metric, status=terminal)
        print(f"run already {terminal}: step {state['step']}", flush=True)
        if terminal == "culled":
            sys.exit(AUTOCULL_EXIT)
        return
    if refit is not None and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("the guarded forward-v2 recipe requires native CUDA BF16")
    model = build_model(cfg).to(device)
    if cfg.init:
        initialise(model, ROOT / cfg.init, cfg, binding)
    if cfg.fit_lib:
        train_only_lib_row(model, cfg.fit_lib)
    trained = [p for p in model.parameters() if p.requires_grad]
    # Additional treatment modules must not change dropout/sampling random streams.
    torch.manual_seed(cfg.seed)
    opts = make_optimizers(model, [p for p in hidden_matrices(model) if p.requires_grad], cfg)
    ema = EMA(trained, ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    eval_every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    tolerance = cfg.ranking_cull_min_delta if cfg.ranking_manifest else cfg.cull_min_delta
    metrics_spec = {selection_metric: MetricSpec("max", tolerance)}
    if ema is not None:
        metrics_spec[f"ema_{selection_metric}"] = MetricSpec("max", tolerance)
    hook = AutoCullHook(metrics_spec, warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience)
    progress, best = Progress(), -math.inf
    status, evaluations = "running", []
    if state is not None:
        if "batches" not in state:
            raise SystemExit(f"{ckpt} counts its schedule in physical updates (before `Progress`); finish it with "
                             "the source it started with")
        previous_config = state.get("config", {})
        current_config = asdict(cfg)
        for key in set(previous_config) | set(current_config):
            if key in {"session_minutes", "checkpoint_minutes", "workers", "retain_eval_snapshots"}:
                continue
            # Older checkpoints lack newly introduced operational fields.
            previous_value = previous_config.get(key, current_config.get(key))
            if key == "model":
                # Newly explicit historical defaults must not invalidate an
                # otherwise identical Progress-era baseline resume. Unknown or
                # unsupported recipes still fail through the strict constructor.
                previous_value = asdict(ForwardConfig(**previous_value))
            if previous_value != current_config.get(key):
                raise ValueError(f"cannot resume with changed training config: {key}")
        evaluations = state.get("evaluations", [])
        # Recorded shapes predating optional fields (`BatchShape.peak_feats`) lack them; compare as shapes.
        saved_shape = state.get("shape")
        if saved_shape is None or (type(shape)(**saved_shape) if residual_geometry is not None else shape_from(saved_shape)) != shape:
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
        best, sampler.epoch = state["best"], state["epoch"]
        progress = Progress(state["step"], state["batches"], state["in_epoch"], state["in_part"])
        if "rng_numpy" in state:
            np.random.set_state(state["rng_numpy"])
            random.setstate(state["rng_python"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    def current_record() -> dict:
        return resume_record(
            model, opts, hook, ema, progress, sampler, best, status, selection_metric, evaluations, cfg, shape, binding,
        )

    if refit is not None and state is None:
        # Cold CUDA compilation can spend a large part of a lease before the first physical update.
        snapshot = to_cpu(current_record())
        save_atomic(snapshot, ckpt)
        publish_run_state(run, snapshot, total, selection_metric)
        del snapshot
    del state
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": asdict(shape)}, indent=2))
    checkpointer = Checkpointer(ckpt, current_record, cfg.checkpoint_minutes)

    ranking = None
    if cfg.ranking_manifest:
        from casmi.forward.ranking import RankingEvaluator
        with preserve_rng():
            ranking = RankingEvaluator(ROOT / cfg.ranking_manifest, cfg, spectra=spectra, device=device)

    fwd = compile_static(model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    train_step = TrainStep(model, fwd, opts, ema, batch, spectra_per_batch,
                           acquisition_augmentation=cfg.acquisition_augmentation, initial_step=progress.step)
    eval_forward = GraphedForward(model, fwd, batch, torch.bfloat16, pool=train_step.graph_pool)
    writer = SummaryWriter(run / "tb")
    if progress.step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg) | {'shape': asdict(shape)}, indent=2)}\n```")
    print(f"train {len(train_groups)} molecules / {len(train_specs)} spectra; val {len(val_groups)} molecules / "
          f"{len(val_specs)} spectra; {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters "
          f"({sum(p.numel() for p in trained):,} in trained tensors); "
          f"{steps_per_epoch} batches/epoch, {total} total, {spectra_per_batch:.0f} spectra/batch; {shape}", flush=True)

    t0, seen, split_batches = time.time(), 0, 0
    for part, position, completes in physical_updates(train_loader, sampler, progress, total):
        step = progress.step
        split_batches += position != int(position) and completes  # planned batches trained as several updates
        scale = lr_at(position, total, warmup, cfg) / cfg.lr
        set_lr_scale(opts, scale)
        train_step(part["buf"])
        seen += part["n_spectra"]
        if step % 100 == 0:
            dt = time.time() - t0
            if record_io is not None:
                record_io("fit", step)
            nll, n = train_step.totals.tolist()
            train_step.totals.zero_()
            for name, v in zip(train_step.diag_names, train_step.diag.tolist(), strict=True):
                writer.add_scalar(name, v, step)
            writer.add_scalar("train/nll_per_spectrum", nll / n, step)
            writer.add_scalar("train/grad_norm", train_step.grad_norm.item(), step)
            writer.add_scalar("train/lr_scale", scale, step)
            writer.add_scalar("train/split_batches", split_batches, step)
            writer.add_scalar("train/planned_batches", progress.batches, step)
            writer.add_scalar("perf/spectra_per_s", seen / dt, step)
            writer.add_scalar("perf/steps_per_s", 100 / dt, step)
            for dom in ("timstof", "qtof", "orbitrap"):
                writer.add_scalar(f"measure/sigma_ppm_{dom}", model.log_sigma_ppm[DOMAIN_INDEX[dom]].exp().item(), step)
                for mode, name in ((0, "neg"), (1, "pos")):
                    writer.add_scalar(f"measure/offset_ppm_{dom}_{name}", model.offset_ppm[DOMAIN_INDEX[dom], mode].item(), step)
            writer.add_scalar("measure/sigma_abs_mda", 1e3 * model.log_sigma_abs.exp().item(), step)
            if step % 1000 == 0:
                print(f"step {step} nll {nll / n:.4f} {seen / dt:.0f} spectra/s {100 / dt:.1f} steps/s", flush=True)
            seen, t0 = 0, time.time()
        evaluating = evaluates(progress, completes, eval_every, total)
        if evaluating:
            if record_io is not None:
                record_io("before_validation", step)
            with preserve_rng():
                metrics = evaluate(eval_forward, val_loader)
                if ranking is not None:
                    metrics |= ranking.evaluate(model)
                candidates = [("raw", metrics[selection_metric], model.state_dict())]
                if cfg.retain_eval_snapshots:
                    save_atomic(model_record(model.state_dict(), cfg, shape, progress, binding, weights="raw"),
                                run / f"eval_{step:08d}_raw.pt")
                if ema is not None:
                    with ema.applied():
                        m = evaluate(eval_forward, val_loader)
                        if ranking is not None:
                            m |= ranking.evaluate(model)
                        candidates.append(("ema", m[selection_metric],
                                           {k: v.clone() for k, v in model.state_dict().items()}))
                        if cfg.retain_eval_snapshots:
                            save_atomic(model_record(model.state_dict(), cfg, shape, progress, binding, weights="ema"),
                                        run / f"eval_{step:08d}_ema.pt")
                    metrics |= {f"ema_{k}": v for k, v in m.items()}
            evaluations.append({"step": step, "batches": progress.batches, **metrics})
            (run / "evaluations.json").write_text(json.dumps(evaluations, indent=2))
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, step)
            writer.flush()
            decision = hook(**{k: metrics[k] for k in metrics_spec})
            print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
            kind, val, weights = max(candidates, key=lambda c: c[1])
            if val > best:
                best = val
                save_atomic(model_record(weights, cfg, shape, progress, binding, weights=kind,
                                         selection_metric=selection_metric, selection_value=val, metrics=metrics),
                            run / "best.pt")
            if record_io is not None:
                record_io("after_validation", step)
            seen, t0 = 0, time.time()
        culled = evaluating and decision.should_cull
        session_due = (cfg.session_minutes > 0 and time.monotonic() - session_start >= 60 * cfg.session_minutes
                       or yield_requested is not None and yield_requested())
        status, save = after_update(status, progress, total, evaluated=evaluating, culled=culled,
                                    session_due=session_due)
        # The run state is published from the checkpoint writer once last.pt is durable.
        checkpointer.maybe_save(force=save,
                                then=partial(publish_run_state, run, {
                                    "status": status, **asdict(progress), "epoch": sampler.epoch, "best": best,
                                    "evaluations": list(evaluations),
                                }, total, selection_metric))
        if culled:
            print(f"AUTOCULL step {step}: {decision.reason}", flush=True)
            checkpointer.close()
            writer.close()
            sys.exit(AUTOCULL_EXIT)
        if session_due and status == "paused":
            checkpointer.close()
            writer.close()
            print(f"SESSION_PAUSED step {step}: resumable last.pt saved", flush=True)
            return
    checkpointer.close()
    writer.close()
    print(f"done step {progress.step} ({progress.batches} planned batches), best {selection_metric} {best:.4f}",
          flush=True)


def main(argv: list[str] | None = None) -> None:
    train(parse_config(TrainConfig(), argv))


if __name__ == "__main__":
    main()
