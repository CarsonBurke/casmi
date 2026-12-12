"""Fragment-kinetics trainer, rung 1: fwd-v2's model trained on formula groups
(`docs/history/fragment-kinetics-trainer-2026-11-12.md`, sections 3-5 and 7, step 2).

    python -m casmi.e2s.ktrain prepare              # edges per instance; fwd-v2's base read
    python -m casmi.e2s.ktrain train --arm mle      # the matched likelihood-only control (runs first)
    python -m casmi.e2s.ktrain train --arm full     # likelihood + raw-u ranking CE + separate prior head

Data (`casmi.e2s.kgroups`, read sets `casmi.e2s.ksel`). Members of the held-out lists (S2) train in no arm.
  NLL stream   fwd-v2's items: each member once an epoch with up to `spectra_per_mol` of its spectra, shuffled;
               phase A (the first 1 - `phase_b` of the steps) on L's members, phase B on L and R's.
  rank stream  (full arm, phase A) one unit per R member of a list group: its list (the group's shared C_g) against
               up to `spectra_per_mol` of its spectra, fewer where the list is so large that the unit would exceed
               `rank_pairs`. A unit is atomic: all its (row, spectrum) instances are in one batch. Units of a group
               are adjacent, so the batch encodes the shared list once.
Both arms see the same NLL stream, batch for batch (the plan's digest is recorded and the full arm checks it
against the mle arm's). A phase-A step of the full arm is one batch of both streams in the smallest of
`comb_shapes` static shapes that holds it (its fragment slots vary twofold between steps; `bucket_caps`); every other
step is an NLL batch alone in its own shape.

Objective. Per unit q with spectra S_q and list C_g, u(c) = sum over x in S_q of log p(x | c) (raw, no PMI);
  loss = NLL / spectra per batch + alpha * CE_q(u, truth) / units per batch + CE_q(prior, truth) / units per batch.
The prior head reads the trunk's molecule state detached (structure only; section 3's separate head); its CE leaves
other members' truths out of the denominator (real molecules, not negatives). alpha is an index into `alphas` set at
each phase-A read from the NLL guard's gap to the mle arm (`next_alpha`: one step down over the line, one back up
well inside it). Phase B drops the rank stream (and with it alpha and the prior). S2's truth keys are dropped from
every training list (`Groups.load`): no arm sees an S2 structure, not even as a rival.

Optimisers: fwd-v2's on the likelihood model (NorMuon on its hidden matrices, AdamW on the rest) and the prior head's
own AdamW, stepped only in steps with rank units: in phase B the prior is frozen (not decayed), and NorMuon's
same-shape stacks never change membership (`casmi.optim.Muon` raises if they do). Gradients are clipped per model.

Each step is one CUDA graph (expansion and matching on the device, `casmi.e2s.gpumatch`; the model, loss,
backward, clipping, optimisers and EMA), compiled with `casmi.cuda_graph.compile_static`, bf16 autocast. The
gradient cosine of the two losses on the likelihood model's parameters is a second graph on the same batch every
`diag_every` steps. Reads (`Reader`) run the EMA weights through captured graphs of a few eval shapes (each batch the
smallest that holds its fragment chunks), bf16 and, on S1's own lists (a read set of their own), fp32. No graph keeps persistent state in its pool (parameters, optimiser state, EMA, totals and the
schedule's tensors are all allocated outside capture), so the graphs share one pool (`torch.cuda.graph_pool_handle`) and never run concurrently.

Writes `run_dir` (default runs/e2s/ktrain/<arm>/; it must not exist): config.json, plan.json, index.npz, log.jsonl,
reads.jsonl, reads/<step>.npz (`casmi.e2s.kread`'s raw read), ema_<step>.pt, ckpt.pt (at each read: live weights,
optimiser states, EMA and the loop's state; `--resume` continues from it, the data streams being functions of the
step) and result.json (done, the kill line that stopped it, or the crash and its traceback). Inputs are paths in
`KConfig` (kgroups, ksel, the fwd-v2 checkpoint whose configuration the arms train, prepare's base read, and the mle
arm's run, which the full arm reads as its reference).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import (
    GraphedForward,
    GraphedStep,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.data.held_panels import SERIES, Exclusion, exclusion
from casmi.e2s.gpumatch import TRIM, EdgeCount, RaggedModel, expand
from casmi.e2s.kpack import (
    COSTS,
    INST_COSTS,
    READ_SNAPPED,
    SIZE_BITS,
    Costs,
    CountCollator,
    CountShape,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    _first_fit,
    canonical,
    first_unique,
    fit_caps,
    pack_instances,
    ranges,
    size_class,
    within,
)
from casmi.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    ForwardConfig,
    ForwardModel,
    PairHeading,
    recorded_model,
    scatter_lse,
)
from casmi.forward.train import hidden_matrices
from casmi.kernels.match_lik import match_likelihood
from casmi.kernels.pair_lse import pair_lse
from casmi.tb import SummaryWriter
from casmi.training import (
    EMA,
    Waited,
    device_lrs,
    ema_decay,
    lr_at,
    make_optimizers,
    param_groups,
    set_lr_scale,
)

ROOT = Path(__file__).resolve().parents[4]
GROUPS = ROOT / "data/e2s/kgroups"
SEL = ROOT / "data/e2s/ksel"
RUNS = ROOT / "runs/e2s/ktrain"
FWD_V2 = ROOT / "runs/forward/v2/best.pt"
FWD_V2_PAIRS = 5180 * 1_900_000  # fwd-v2's selected checkpoint: steps x pair budget
UNITS = "units"  # the rank stream's item dimension, after `COSTS`


@dataclass
class KConfig:
    arm: str = "full"  # "full" or "mle"
    steps: int = 16_400  # FWD_V2_PAIRS / nll_pairs: fwd-v2's likelihood pairs
    nll_pairs: int = 600_000
    rank_pairs: int = 600_000
    eval_pairs: int = 1_200_000
    count_pairs: int = 1_000_000  # prepare's edge count
    phase_b: float = 0.15
    spectra_per_mol: int = 4
    cands: int = 64  # the longest list
    alphas: tuple[float, ...] = (0.3, 0.1, 0.0)
    prior_hidden: int = 256
    # The likelihood model's size; 0 keeps fwd-v2's (d 256, 6 layers, 8 heads, d_pair 128, 4 attention-pooling
    # heads). Everything else in its config (and the optimiser and schedule) is fwd-v2's. d_pair must be a power of
    # two >= 16 (the fused read head); the fused fragment pooling takes at most 64 features per pooling head, so a
    # wider model needs more pooling heads (d 512: 8).
    d_model: int = 0
    n_layers: int = 0
    n_heads: int = 0
    d_pair: int = 0
    attn_pool_heads: int = 0
    # Attention residuals over the molecule encoder (`ForwardConfig.attn_res`), on top of the base config's (a run
    # trains from scratch: the base's weights are read only by `prepare`). False keeps the base's.
    attn_res: bool = False
    read_every: int = 1500
    # S2, memorisation, probes and the fp32 agreement (diagnostics: they gate nothing) at the multiples of
    # `full_read_every * read_every`, the boundary and the last step; S1's bf16 read (every gate and kill line) at
    # every read.
    full_read_every: int = 3
    # The full reads' fp32 agreement (`kread.fp32_agreement`): S1's own lists read again in fp32, their own graphs.
    fp32_reads: bool = True
    diag_every: int = 200
    log_every: int = 100
    shape_quantile: float = 0.99
    comb_shapes: int = 3  # static shapes of the combined step, one chosen per step (`bucket_caps`)
    read_shapes: int = 3  # static shapes of the reads, one chosen per read batch (`bucket_caps`)
    row_len: int = 256
    chunk_len: int = 256
    count_hits: int = 16
    workers: int = 2  # one sustains a 10 ms step at the largest shape (data/tmp/fast_20261114/agents/loader); two for host load
    seed: int = 0
    compile_mode: str = "default"
    lambdas: tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    # Kill lines (the run stops, result.json names the line).
    kill_wait: float = 0.20  # GPU idle share (wall time the step graphs did not cover) over `kill_wait_steps`
    kill_wait_steps: int = 1000
    kill_nll: float = 1.0  # S1 truth NLL per spectrum over base's, nats, after `kill_nll_after` of the steps
    kill_nll_after: float = 0.30
    kill_donor: float = 0.05  # donor-spectra RR gain over the reference at two consecutive reads (full arm)
    nll_tol: float = 0.03  # NLL guard: paired mean per-spectrum NLL over the reference + 2 SE within this, nats
    gate_detach: bool = False  # the noise gate reads the rank instances' molecule states detached (section 3)
    # Paths: inputs (kgroups, ksel, fwd-v2) and outputs (base read; this run; the mle arm's run, the full arm's
    # reference). A run directory must not exist unless `resume`.
    groups: str = str(GROUPS)
    sel: str = str(SEL)
    fwd: str = str(FWD_V2)
    base_dir: str = str(RUNS / "base")
    run_dir: str = ""
    mle_dir: str = str(RUNS / "mle")
    resume: bool = False
    # Held-out panels whose scans no member trains on (`casmi.data.held_panels`; comma-separated names, "" none).
    exclude: str = SERIES

    def __post_init__(self):
        if self.read_every < 1 or self.full_read_every < 1:
            raise ValueError("read_every and full_read_every must be positive")
        if min(self.d_model, self.n_layers, self.n_heads, self.d_pair, self.attn_pool_heads) < 0:
            raise ValueError("model sizes are nonnegative (0 keeps fwd-v2's)")
        if self.d_pair and (self.d_pair < 16 or self.d_pair & (self.d_pair - 1)):
            raise ValueError("d_pair must be a power of two >= 16")

    def model(self, base: ForwardConfig) -> ForwardConfig:
        """fwd-v2's model config `base` with this run's size overrides (and `attn_res`)."""
        sizes = {k: getattr(self, k) for k in ("d_model", "n_layers", "n_heads", "d_pair", "attn_pool_heads")
                 if getattr(self, k)}
        cfg = replace(base, **sizes, **({"attn_res": True} if self.attn_res else {}))
        if cfg.d_model % cfg.n_heads:
            raise ValueError(f"n_heads {cfg.n_heads} must divide d_model {cfg.d_model}")
        if cfg.d_model % cfg.attn_pool_heads or cfg.d_model // cfg.attn_pool_heads > 64:
            raise ValueError(f"attn_pool_heads {cfg.attn_pool_heads} must divide d_model {cfg.d_model} into at most "
                             "64 features a head (the fused fragment pooling)")
        return cfg

    def excluded(self) -> Exclusion | None:
        """What `exclude`'s panels hold out of training (None: no panel)."""
        names = tuple(n for n in self.exclude.split(",") if n)
        return exclusion(names) if names else None

    @property
    def boundary(self) -> int:
        """The first phase-B step."""
        return round(self.steps * (1 - self.phase_b))

    def read_steps(self) -> list[int]:
        return sorted({*range(self.read_every, self.steps, self.read_every), self.boundary, self.steps})

    def full_reads(self) -> set[int]:
        """The read steps that read every set (`Reader.__call__`'s `full`)."""
        return {*range(self.full_read_every * self.read_every, self.steps, self.full_read_every * self.read_every),
                self.boundary, self.steps}


# ---------------------------------------------------------------------------------------------------------- data


def list_keys(groups: Path = GROUPS) -> pl.DataFrame:
    """(row, key): the metric key (`casmi.chem.metric_key`) of every kgroups list row's structure (smiles.parquet),
    computed once per version of that file (`casmi.cache.file_arrays`), so a load reads one array instead of
    looking 1.3M SMILES up in the cross-run key cache."""
    from casmi.cache import CACHE, file_arrays
    from casmi.e2s.isomers import metric_keys_of

    def compute() -> dict[str, np.ndarray]:
        s = pl.read_parquet(groups / "smiles.parquet")
        return {"row": s["row"].to_numpy(), "key": metric_keys_of(s["smiles"].to_list(), 8)}

    a = file_arrays(CACHE / "kgroups_list_keys", groups / "smiles.parquet", compute)
    return pl.DataFrame({"row": a["row"], "key": a["key"].astype(str)})


@dataclass
class Groups:
    """kgroups as arrays. Members (by mol_id order): store rows (`row` the database form the likelihood reads,
    `list_row` the form its list shows), group, R, held (S2: its list group is held out), spectra (CSR), position of
    its truth in its group's list (-1: the group has no list). Lists (CSR over groups, kgroups' order): row, kind,
    owner, drawn."""

    mol_id: np.ndarray
    row: np.ndarray
    list_row: np.ndarray
    group: np.ndarray
    is_r: np.ndarray
    held: np.ndarray
    e180: np.ndarray
    spec_off: np.ndarray
    spec: np.ndarray
    truth_pos: np.ndarray
    g_off: np.ndarray
    l_row: np.ndarray
    l_kind: np.ndarray
    l_owner: np.ndarray
    l_drawn: np.ndarray
    dropped_s2: int = 0  # training-list rows taken out: S2's structures (by key or store row)
    excluded: int = 0  # training members' spectra taken out by `exclude` (held-out panels' scans)
    guarded: int = 0  # training-list rows taken out by `exclude`: held structures (by key, or a held member's row)
    likelihood_repeats: np.ndarray | None = None  # positive likelihood views per owner and unit epoch

    @property
    def trains(self) -> np.ndarray:
        """Per member: whether it trains. Not S2 (held out), and with a spectrum left after `load`'s exclusion."""
        return ~self.held & (np.diff(self.spec_off) > 0)

    @classmethod
    def load(cls, held_groups: np.ndarray, groups: Path = GROUPS, exclude: Exclusion | None = None) -> Groups:
        """kgroups' members and lists, with S2's truths taken out of every training list: S2's structures are seen
        by no arm, not even as rivals. A row is S2's by key, or by store row (a drawn form without a key can be the
        very record of an S2 member's database form). `exclude` (`casmi.data.held_panels`): held-out panels'
        structures and scans, which nothing trains on, outside S2 (read, never trained on): no training member
        keeps a held scan, a held member keeps none, and no training list keeps a held structure (by key, or by a
        held member's store rows, or by its structure re-keyed: a held formula's list rows), as S2's are taken
        out. A member left without spectra stops training (`trains`) but keeps its place and group."""
        m = pl.read_parquet(groups / "members.parquet").sort("mol_id")
        c = pl.read_parquet(groups / "cands.parquet").with_row_index("i").sort("group", "i")
        held = pl.col("group").is_in(pl.Series(held_groups).implode())
        s2 = c.filter(held & (pl.col("kind") == 0))
        s2_keys = s2.filter(pl.col("key") != "")["key"].unique().implode()
        s2_m = m.filter(held)
        s2_rows = pl.concat([s2["row"], s2_m["row"], s2_m["list_row"]]).unique().implode()
        drop = ~held & (pl.col("key").is_in(s2_keys) | pl.col("row").is_in(s2_rows))
        assert c.filter(drop & (pl.col("kind") == 0)).height == 0, "an S2 truth is a training list's truth"
        dropped = c.filter(drop).height
        c = c.filter(~drop)
        guarded, held_m = 0, np.zeros(m.height, bool)
        if exclude is not None:
            held_m = (m["mol_id"].is_in(pl.Series(exclude.mols).implode()) & ~m["group"].is_in(
                pl.Series(held_groups).implode())).to_numpy()
            gm = m.filter(pl.Series(held_m))
            # A list row's stored key can miss its identity: a drawn copy is listed without one, and a stored key
            # can differ from the structure's metric key. So every list row is also matched by its structure's own key.
            held_rows = list_keys(groups).filter(pl.col("key").is_in(exclude.keys.implode()))["row"]
            out = ~held & (pl.col("key").is_in(exclude.keys.implode())
                           | pl.col("row").is_in(pl.concat([gm["row"], gm["list_row"], held_rows]).unique().implode()))
            assert c.filter(out & (pl.col("kind") == 0) & ~pl.col("owner").is_in(gm["mol_id"].implode())).height == 0, \
                "a held structure is an unheld member's truth"
            guarded = c.filter(out).height
            c = c.filter(~out)
        n_groups = int(m["group"].max()) + 1
        g_off = np.searchsorted(c["group"].to_numpy(), np.arange(n_groups + 1)).astype(np.int64)
        pos = np.arange(c.height) - g_off[c["group"].to_numpy()]
        truths = c.with_columns(pos=pl.Series(pos)).filter(pl.col("kind") == 0).select(
            mol_id="owner", lgroup="group", pos="pos", trow="row")
        m = m.join(truths, on="mol_id", how="left", maintain_order="left")
        has = m["pos"].is_not_null()
        assert (m.filter(has)["lgroup"] == m.filter(has)["group"]).all(), "a truth listed outside its group"
        assert (m.filter(has)["trow"] == m.filter(has)["list_row"]).all(), "a list's truth row is not its list_row"
        lens = np.diff(g_off)
        assert lens.max() <= 64 and (lens[np.unique(c["group"].to_numpy())] > 0).all()
        group = m["group"].to_numpy()
        held = np.isin(group, held_groups)
        spec = m["spectra"].explode(empty_as_null=False).to_numpy().astype(np.int64)
        owner = np.repeat(np.arange(m.height), m["spectra"].list.len().to_numpy())
        gone = np.zeros(len(spec), bool) if exclude is None else (exclude.spectra[spec] | held_m[owner]) & ~held[owner]
        spec, owner = spec[~gone], owner[~gone]
        repeats = m["likelihood_repeats"].to_numpy() if "likelihood_repeats" in m.columns else None
        if repeats is not None and (repeats.dtype.kind not in "iu" or (repeats < 1).any()):
            raise ValueError("likelihood_repeats must contain positive integer view counts")
        return cls(mol_id=m["mol_id"].to_numpy(), row=m["row"].to_numpy(), list_row=m["list_row"].to_numpy(), group=group,
                   is_r=(m["split"] == "R").to_numpy(), held=held, e180=m["e180"].to_numpy(),
                   spec_off=np.r_[0, np.cumsum(np.bincount(owner, minlength=m.height))].astype(np.int64),
                   spec=spec, truth_pos=m["pos"].fill_null(-1).to_numpy().astype(np.int64),
                   g_off=g_off, l_row=c["row"].to_numpy(), l_kind=c["kind"].to_numpy().astype(np.int64),
                   l_owner=c["owner"].to_numpy(), l_drawn=c["drawn"].to_numpy(), dropped_s2=dropped,
                   excluded=int(gone.sum()), guarded=guarded, likelihood_repeats=repeats)

    def list_len(self, groups: np.ndarray) -> np.ndarray:
        return self.g_off[groups + 1] - self.g_off[groups]


def held_groups(sel: Path = SEL, groups: Path = GROUPS) -> np.ndarray:
    """S2's list groups, as written: ksel's `s2.parquet` (its one draw, `ksel.draw_held`) and the copy a list
    source pins beside its lists (`groups`/s2.parquet: kgroups_all holds ksel's), which must agree where both
    exist. Never drawn again here: a replay over another source's lists (kgroups_all lists every eligible group)
    would draw another S2. Raises if neither file exists, if they differ, or if a held group has no list in
    `groups`."""
    found = {p: np.unique(pl.read_parquet(p, columns=["group"])["group"].to_numpy())
             for p in (sel / "s2.parquet", groups / "s2.parquet") if p.exists()}
    if not found:
        raise FileNotFoundError(f"no S2 set: neither {sel / 's2.parquet'} nor {groups / 's2.parquet'} exists "
                                "(build ksel, or copy its s2.parquet beside the lists)")
    (first, held), *rest = found.items()
    for p, other in rest:
        if not np.array_equal(held, other):
            raise ValueError(f"S2 sets differ: {first} and {p}")
    listed = np.unique(pl.read_parquet(groups / "cands.parquet", columns=["group"])["group"].to_numpy())
    if not np.isin(held, listed).all():
        raise ValueError(f"{int((~np.isin(held, listed)).sum())} S2 groups have no list in {groups}")
    return held


def pick(off: np.ndarray, spec: np.ndarray, order: np.ndarray, k: np.ndarray, rng: np.random.Generator):
    """For items `order` (rows of the CSR `off`/`spec`), a random choice of at most k[i] of each one's spectra, kept in
    the stored order: (spec_off, spec) of the choices."""
    idx, lens = ranges(off, order)
    item = np.repeat(np.arange(len(order)), lens)
    o = np.lexsort((rng.random(len(idx)), item))
    keep = np.zeros(len(idx), bool)
    keep[o[within(lens) < np.repeat(k, lens)]] = True  # o is item-major: within() numbers each item's draws
    counts = np.minimum(lens, k)
    return np.r_[0, np.cumsum(counts)].astype(np.int64), spec[idx[keep]]


@dataclass
class Stream:
    """One stream's items over the run, in order, and its batches: item i is `item[i]` (NLL: a store row; rank: a
    member) with spectra spec[spec_off[i]:spec_off[i + 1]]; batch b holds items ends[b - 1]:ends[b]."""

    item: np.ndarray
    spec_off: np.ndarray
    spec: np.ndarray
    ends: np.ndarray

    def batch(self, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, e = (int(self.ends[b - 1]) if b else 0), int(self.ends[b])
        off = self.spec_off[a : e + 1]
        return self.item[a:e], off - off[0], self.spec[off[0] : off[-1]]

    def digest(self) -> str:
        h = hashlib.sha256()
        for x in (self.item, self.spec_off, self.spec, self.ends):
            h.update(np.ascontiguousarray(x).tobytes())
        return h.hexdigest()[:16]


def nll_instances(item: np.ndarray, spec_off: np.ndarray, spec: np.ndarray):
    """(i_mol, i_spec, item_off): each item's molecule against each of its spectra."""
    return np.repeat(item, np.diff(spec_off)), spec, spec_off


def rank_instances(g: Groups, units: np.ndarray, spec_off: np.ndarray, spec: np.ndarray):
    """(i_mol, i_spec, item_off, cell): each unit's list rows (c-major) against each of its spectra; `cell` the
    row's position c in the list."""
    grp = g.group[units]
    n, k = g.list_len(grp), np.diff(spec_off)
    cnt = n * k
    t = within(cnt)
    rep = np.repeat(np.arange(len(units)), cnt)
    kk = k[rep]
    c = t // kk
    return g.l_row[g.g_off[grp][rep] + c], spec[spec_off[rep] + t % kk], np.r_[0, np.cumsum(cnt)].astype(np.int64), c


class CostTables:
    """Per store row and per spectrum the packing costs (`COSTS`), and the counted edges of each (row, spectrum)."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, edges: Path | None):
        d = lambda off: np.diff(np.asarray(off, np.int64))  # noqa: E731
        atoms, self.frags, self.formulas = d(store.atom_off), d(store.frag_off), d(store.formula_off)
        self.mol = np.stack([np.ones_like(atoms), atoms + 1, self.frags, d(store.bond_off), self.formulas, atoms * atoms], 1)
        self.npk = d(spectra.off)
        self.spec = np.stack([np.ones_like(self.npk), self.npk], 1)
        self.atoms = atoms
        self.kept = np.asarray(spectra.kept)
        self._edge_path = edges
        if edges is not None:
            # A cached plan only needs the per-axis costs. Validate the archive's inventory without reading its arrays.
            with np.load(edges) as archive:
                for column in ("keys", "edges"):
                    if column not in archive.files:
                        raise KeyError(f"{column} is not a file in the archive")

    @cached_property
    def _edge_counts(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self._edge_path is None:
            return None, None
        with np.load(self._edge_path) as archive:
            return archive["keys"], archive["edges"]

    @property
    def keys(self) -> np.ndarray | None:
        return self._edge_counts[0]

    @property
    def edges(self) -> np.ndarray | None:
        return self._edge_counts[1]

    def instance_edges(self, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray | None:
        """Exact per-instance totals, or None when there is no counted archive."""
        if self.keys is None:
            return None
        key = (i_mol.astype(np.int64) << 32) | i_spec
        pos = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        assert (self.keys[pos] == key).all(), "an instance without a counted edge total: rerun prepare"
        return self.edges[pos]

    def inst(self, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray:
        assert self.kept[i_spec].all(), "a spectrum the packed spectra did not keep"
        edges = self.instance_edges(i_mol, i_spec)
        if edges is None:
            edges = np.zeros(len(i_mol), np.int64)
        return np.stack([np.ones_like(i_mol), self.formulas[i_mol], self.frags[i_mol], self.npk[i_spec], edges], 1)


@njit(cache=True)
def _pack_items(item_off, i_mol, i_spec, inst_cost, mol_cost, spec_cost, item_cost, limits, tok_dim, rows, row_len):
    """Items (instance ranges item_off[i]:item_off[i + 1]) packed whole, in order: a batch closes when the next item
    would exceed a limit, counting each distinct molecule and spectrum once per batch, or (rows > 0) when one of its
    new molecules finds no room in the batch's token rows (`first_fit` in arrival order, as `RaggedCollator` places
    them). Returns each batch's end item, its totals (molecule, spectrum, instance, then item dimensions) and
    whether it overflows (an item that alone does not fit)."""
    n = len(item_off) - 1
    Dm, Ds, Di, Dt = mol_cost.shape[1], spec_cost.shape[1], inst_cost.shape[1], item_cost.shape[1]
    D = Dm + Ds + Di + Dt
    seen_m = np.full(mol_cost.shape[0], -1, np.int64)
    seen_s = np.full(spec_cost.shape[0], -1, np.int64)
    trial_m = np.full(mol_cost.shape[0], -1, np.int64)
    trial_s = np.full(spec_cost.shape[0], -1, np.int64)
    ends = np.empty(n, np.int64)
    totals = np.zeros((n + 1, D), np.int64)
    over = np.zeros(n + 1, np.bool_)
    free = np.full(max(rows, 1), row_len, np.int64)
    trial_free = free.copy()
    add = np.zeros(D, np.int64)
    k, start, stamp = 0, 0, 0
    if n == 0:
        return ends, totals[:0], over[:0]
    for i in range(n):
        ok = True
        for _attempt in range(2):
            stamp += 1
            add[:] = 0
            trial_free[:] = free
            ok = True
            for t in range(item_off[i], item_off[i + 1]):
                m, s = i_mol[t], i_spec[t]
                if seen_m[m] != k and trial_m[m] != stamp:
                    trial_m[m] = stamp
                    for d in range(Dm):
                        add[d] += mol_cost[m, d]
                    if rows > 0:
                        r = _first_fit(trial_free, mol_cost[m, tok_dim])
                        if r < 0:
                            ok = False
                        else:
                            trial_free[r] -= mol_cost[m, tok_dim]
                if seen_s[s] != k and trial_s[s] != stamp:
                    trial_s[s] = stamp
                    for d in range(Ds):
                        add[Dm + d] += spec_cost[s, d]
                for d in range(Di):
                    add[Dm + Ds + d] += inst_cost[t, d]
            for d in range(Dt):
                add[Dm + Ds + Di + d] += item_cost[i, d]
            for d in range(D):
                if totals[k, d] + add[d] > limits[d]:
                    ok = False
            if ok or start == i:
                break
            ends[k] = i  # close the batch; the item opens the next
            k += 1
            start = i
            free[:] = row_len
        for t in range(item_off[i], item_off[i + 1]):
            seen_m[i_mol[t]] = k
            seen_s[i_spec[t]] = k
        if not ok:
            over[k] = True
        for d in range(D):
            totals[k, d] += add[d]
        free[:] = trial_free
    ends[k] = n
    return ends[: k + 1], totals[: k + 1], over[: k + 1]


def pack_items(ct: CostTables, i_mol, i_spec, item_off, item_cost, limits, rows=0, row_len=0, query=None):
    """`_pack_items` under the cost tables. `query` (per instance, or None): a batch lays its spectra out per
    (query, spectrum) slot (the omni trainer's Q layout), so the spectrum costs (`SPEC_COSTS`) count once per slot,
    a spectrum two queries share twice; without it once per spectrum, as `RaggedCollator` lays them out."""
    key, spec_cost = i_spec, ct.spec
    if query is not None:
        slots, key = np.unique((np.asarray(query, np.int64) << 32) | np.asarray(i_spec, np.int64), return_inverse=True)
        spec_cost = ct.spec[slots & 0xFFFFFFFF]
    return _pack_items(item_off, i_mol, key, ct.inst(i_mol, i_spec), ct.mol, spec_cost, item_cost,
                       np.asarray(limits, np.int64), COSTS.index("tokens"), rows, row_len)


def stream_caps(ct: CostTables, parts: list[tuple], budget: int, quantile: float) -> np.ndarray:
    """Capacities (`COSTS` then item dimensions) for batches of `budget` pairs of these items (parts: (i_mol, i_spec,
    item_off, item_cost) or with `pack_items`' per-instance `query` after them): `fit_caps` over the pair-budgeted
    packing, at least the largest single item."""
    totals, single = [], []
    for i_mol, i_spec, item_off, item_cost, *query in parts:
        q = query[0] if query else None
        D = len(COSTS) + item_cost.shape[1]
        lim = np.full(D, np.iinfo(np.int64).max // 4)
        lim[COSTS.index("pairs")] = budget
        totals.append(pack_items(ct, i_mol, i_spec, item_off, item_cost, lim, query=q)[1])
        single.append(pack_items(ct, i_mol, i_spec, item_off, item_cost, np.zeros(D, np.int64), query=q)[1].max(0))
    return fit_caps(np.concatenate(totals), np.max(single, 0), COSTS.index("pairs"), budget, quantile)


def caps_dict(caps: np.ndarray) -> dict[str, int]:
    return dict(zip(COSTS, caps[: len(COSTS)].tolist(), strict=True))


@dataclass(frozen=True)
class KShape(RaggedShape):
    """A `RaggedShape` with `units` ranking units of up to `cands` list rows: per instance its cell (unit x C +
    position in the list; units x C for an NLL or padding instance) and whether the likelihood reads it; per unit its
    truth's position and its list length; per cell the batch's molecule index and whether the prior's denominator
    holds it."""

    units: int = 0
    cands: int = 64

    def fields(self):
        f = super().fields()
        if self.units:
            U, C, S = self.units, self.cands, self.spectra
            f |= {"i_cell": (np.int32, (S,)), "i_nll": (np.uint8, (S,)), "q_truth": (np.int32, (U,)),
                  "q_n": (np.int32, (U,)), "q_mol": (np.int32, (U * C,)), "q_prior": (np.uint8, (U * C,))}
        return f

    def unit_limits(self) -> np.ndarray:
        return np.r_[self.limits(), self.units]


@njit(cache=True)
def _place(m, b, seen, free, tot, atoms, frags) -> int:
    """Places molecule m in step b's token rows (first fit, once per step): its row (-2: already placed, -1: none)."""
    if seen[m] == b:
        return -2
    seen[m] = b
    r = _first_fit(free, atoms[m] + 1)
    if r >= 0:
        free[r] -= atoms[m] + 1
        tot[r] += frags[m]
    return r


@njit(cache=True)
def _combined_layout(n_end, n_item, r_end, r_unit, unit_group, g_off, l_row, atoms, frags, row_len, chunk_len, max_rows):
    """The token rows and fragment chunks `RaggedCollator` needs for each step b (rows (steps, 2)): NLL batch b's
    molecules, then rank batch b's (each unit's list rows in list order), distinct molecules placed first-fit in
    order of first appearance. A step that needs more than `max_rows` rows gets (-1, -1)."""
    seen = np.full(len(atoms), -1, np.int64)
    free = np.empty(max_rows, np.int64)
    tot = np.empty(max_rows, np.int64)
    need = np.empty((len(n_end), 2), np.int64)
    for b in range(len(n_end)):
        free[:] = row_len
        tot[:] = 0
        used = 0
        for i in range(n_end[b - 1] if b else 0, n_end[b]):
            r = _place(n_item[i], b, seen, free, tot, atoms, frags)
            if r == -1:
                used = -1
                break
            used = max(used, r + 1)
        if used >= 0 and len(r_end):
            for u in range(r_end[b - 1] if b else 0, r_end[b]):
                grp = unit_group[r_unit[u]]
                for c in range(g_off[grp], g_off[grp + 1]):
                    r = _place(l_row[c], b, seen, free, tot, atoms, frags)
                    if r == -1:
                        used = -1
                        break
                    used = max(used, r + 1)
                if used < 0:
                    break
        if used < 0:
            need[b] = -1
            continue
        chunks = 0
        for r in range(used):
            chunks += -(-tot[r] // chunk_len)
        need[b, 0], need[b, 1] = used, chunks
    return need


def bucket_caps(need: np.ndarray, k: int) -> np.ndarray:
    """At most `k` caps on `need` (one value a step) minimising the sum over steps of the smallest cap that holds the
    step: the padded work of `k` static shapes, one chosen per step. Exact (dynamic programme over distinct values)."""
    if k < 1:
        raise ValueError(f"bucket_caps needs at least one shape, not {k}")
    vals, counts = np.unique(need, return_counts=True)
    u = len(vals)
    k = min(k, u)
    # cost[j][i]: best padded sum of the steps with values vals[: i + 1] in j + 1 buckets, the last capped at vals[i].
    cum = np.r_[0, np.cumsum(counts)]
    cost = np.full((k, u), np.inf)
    arg = np.zeros((k, u), np.int64)
    cost[0] = vals * cum[1:]
    for j in range(1, k):
        for i in range(j, u):
            # the last bucket holds vals[p + 1 : i + 1], capped at vals[i]
            prev = cost[j - 1, j - 1 : i] + vals[i] * (cum[i + 1] - cum[j : i + 1])
            p = int(np.argmin(prev))
            cost[j, i], arg[j, i] = prev[p], p + j - 1
    j = int(np.argmin(cost[:, -1]))
    caps, i = [], u - 1
    while j >= 0:
        caps.append(vals[i])
        i, j = arg[j, i], j - 1
    return np.array(caps[::-1], np.int64)


@dataclass
class Plan:
    nll: Stream
    rank: Stream | None
    nll_shape: KShape
    comb_shapes: tuple[KShape, ...]  # phase A of the full arm: smallest first; each step takes `comb_bucket`'s
    comb_bucket: np.ndarray | None  # per phase-A step, its index into `comb_shapes`
    steps_per_epoch: int
    nll_per_batch: float
    units_per_batch: float
    info: dict = field(default_factory=dict)


def rank_units(g: Groups, ct: CostTables, cfg: KConfig) -> tuple[np.ndarray, np.ndarray]:
    """R members of training list groups, and how many spectra each unit takes: at most `spectra_per_mol`, fewer
    where its list's fragments times its spectra would exceed `rank_pairs`."""
    units = np.flatnonzero(g.is_r & g.trains & (g.truth_pos >= 0))
    cs = np.r_[0, np.cumsum(ct.frags[g.l_row])]
    lf = (cs[g.g_off[1:]] - cs[g.g_off[:-1]])[g.group[units]]
    k = np.minimum(np.minimum(cfg.spectra_per_mol, np.diff(g.spec_off)[units]), cfg.rank_pairs // np.maximum(lf, 1))
    assert (k >= 1).all(), "a list whose fragments alone exceed the rank budget"
    return units, k


def build_plan(cfg: KConfig, g: Groups, ct: CostTables) -> Plan:
    """Both streams over the run (module docstring), packed under their shapes; the combined phase-A shape is the
    sum of the two streams' capacities with token rows and fragment chunks measured on every combined step."""
    t0 = time.monotonic()
    k_nll = lambda pool: np.full(len(pool), cfg.spectra_per_mol)  # noqa: E731
    pool_a = np.flatnonzero(g.trains & ~g.is_r)
    pool_b = np.flatnonzero(g.trains)
    units, k_rank = rank_units(g, ct, cfg)
    k_of = np.zeros(len(g.mol_id), np.int64)
    k_of[units] = k_rank
    no_items = lambda n: np.zeros((n, 0), np.int64)  # noqa: E731

    def nll_epoch(pool, phase, epoch):
        rng = np.random.default_rng((cfg.seed, 0, phase, epoch))
        order = rng.permutation(pool)
        off, spec = pick(g.spec_off, g.spec, order, k_nll(order), rng)
        return g.row[order], off, spec

    def rank_epoch(epoch):
        rng = np.random.default_rng((cfg.seed, 1, epoch))
        grp = g.group[units]
        order = units[np.lexsort((rng.random(len(units)), rng.permutation(len(g.g_off) - 1)[grp]))]
        off, spec = pick(g.spec_off, g.spec, order, k_of[order], rng)
        return order, off, spec

    def nll_parts(item, off, spec):
        i_mol, i_spec, item_off = nll_instances(item, off, spec)
        return i_mol, i_spec, item_off, no_items(len(item))

    def rank_parts(item, off, spec):
        i_mol, i_spec, item_off, _ = rank_instances(g, item, off, spec)
        return i_mol, i_spec, item_off, np.ones((len(item), 1), np.int64)

    nll_caps = stream_caps(ct, [nll_parts(*nll_epoch(pool_a, 0, 0)), nll_parts(*nll_epoch(pool_b, 1, 0))],
                           cfg.nll_pairs, cfg.shape_quantile)
    nll_shape = KShape.from_caps(caps_dict(nll_caps), cfg.row_len, cfg.chunk_len, cands=cfg.cands)

    def packed(epochs, parts, limits, rows, n_batches):
        """Whole epochs, packed in order, until `n_batches` batches: the last epoch is cut there."""
        items, offs, specs, ends = [], [], [], []
        n_items = n_specs = e = 0
        while len(ends) < n_batches:
            item, off, spec = epochs(e)
            e += 1
            en, _, over = pack_items(ct, *parts(item, off, spec), limits, rows, cfg.row_len)
            assert not over.any(), "an item alone exceeds the shape"
            en = en[: n_batches - len(ends)]
            keep = int(en[-1])
            items.append(item[:keep])
            offs.append(off[1 : keep + 1] + n_specs)
            specs.append(spec[: off[keep]])
            ends += (en + n_items).tolist()
            n_items, n_specs = n_items + keep, n_specs + int(off[keep])
        if not ends:  # a phase of no steps (phase_b 0)
            z = np.zeros(0, np.int64)
            return Stream(z, np.zeros(1, np.int64), z, z), 0
        return Stream(np.concatenate(items), np.r_[0, np.concatenate(offs)].astype(np.int64), np.concatenate(specs),
                      np.asarray(ends, np.int64)), e

    lim_n = nll_shape.limits()
    a_stream, a_epochs = packed(lambda e: nll_epoch(pool_a, 0, e), nll_parts, lim_n, nll_shape.rows, cfg.boundary)
    b_stream, b_epochs = packed(lambda e: nll_epoch(pool_b, 1, e), nll_parts, lim_n, nll_shape.rows, cfg.steps - cfg.boundary)
    nll = Stream(np.r_[a_stream.item, b_stream.item], np.r_[a_stream.spec_off, b_stream.spec_off[1:] + a_stream.spec_off[-1]],
                 np.r_[a_stream.spec, b_stream.spec], np.r_[a_stream.ends, b_stream.ends + len(a_stream.item)])
    # The packer bounds fragments, not the chunks each token row rounds them up to, so the shape's chunks carry a
    # row's worth of slack each; cut them to the most any NLL step lays out (the same stream in both arms).
    z = np.zeros(0, np.int64)
    nll_need = _combined_layout(nll.ends, nll.item, z, z, z, z, z, ct.atoms, ct.frags, cfg.row_len, cfg.chunk_len,
                                nll_shape.rows)
    assert (nll_need[:, 0] > 0).all(), "an NLL step needs more token rows than its shape has"
    nll_shape = replace(nll_shape, chunks=int(nll_need[:, 1].max()))
    first_epoch = len(nll_epoch(pool_a, 0, 0)[0])
    steps_per_epoch = int(np.searchsorted(a_stream.ends, first_epoch) + 1)
    n_inst = np.diff(np.r_[0, nll.spec_off[nll.ends]])
    info = {"nll": {"members_a": len(pool_a), "members_b": len(pool_b), "epochs_a": a_epochs, "epochs_b": b_epochs,
                    "steps_per_epoch_a": steps_per_epoch, "instances_per_batch": float(n_inst.mean()),
                    "caps": caps_dict(nll_caps), "digest": nll.digest()}}
    rank = comb_bucket = None
    comb_shapes: tuple[KShape, ...] = ()
    units_per_batch = 0.0
    if cfg.arm == "full":
        r0 = rank_epoch(0)
        r_caps = stream_caps(ct, [rank_parts(*r0)], cfg.rank_pairs, cfg.shape_quantile)
        r_shape = KShape.from_caps(caps_dict(r_caps), cfg.row_len, cfg.chunk_len, units=int(r_caps[-1]), cands=cfg.cands)
        rank, r_epochs = packed(rank_epoch, rank_parts, r_shape.unit_limits(), r_shape.rows, cfg.boundary)
        both = caps_dict(lim_n + r_shape.limits())  # the limits the NLL stream was packed under
        comb = KShape.from_caps(both, cfg.row_len, cfg.chunk_len, units=r_shape.units, cands=cfg.cands)
        need = _combined_layout(nll.ends[: cfg.boundary], nll.item, rank.ends, rank.item, g.group, g.g_off, g.l_row,
                                ct.atoms, ct.frags, cfg.row_len, cfg.chunk_len, comb.rows + 64)
        assert (need[:, 0] > 0).all(), "a combined step needs more token rows than allowed"
        # Fragment slots dominate a step's work and vary twofold between steps (the lists' molecules), so the step
        # takes the smallest of a few shapes that holds it; each shape's token rows are the most its steps need.
        caps = bucket_caps(need[:, 1], cfg.comb_shapes)
        comb_bucket = np.searchsorted(caps, need[:, 1])
        rows = [int(need[comb_bucket == b, 0].max()) for b in range(len(caps))]
        comb_shapes = tuple(replace(comb, rows=r, chunks=int(c), atoms=r * cfg.row_len) for c, r in zip(caps, rows, strict=True))
        info["comb"] = {"chunks": caps.tolist(), "rows": [s.rows for s in comb_shapes],
                        "steps": np.bincount(comb_bucket, minlength=len(caps)).tolist(),
                        "chunks_needed": {"mean": float(need[:, 1].mean()), "max": int(need[:, 1].max())},
                        "chunks_padded_mean": float(caps[comb_bucket].mean())}
        units_per_batch = float(np.diff(np.r_[0, rank.ends]).mean())
        info["rank"] = {"units": len(units), "spectra_per_unit": float(k_rank.mean()), "capped_units": int((k_rank < np.minimum(
            cfg.spectra_per_mol, np.diff(g.spec_off)[units])).sum()), "epochs": r_epochs, "units_per_batch": units_per_batch,
            "caps": caps_dict(r_caps) | {UNITS: int(r_caps[-1])}, "digest": rank.digest()}
    info["seconds"] = time.monotonic() - t0
    return Plan(nll, rank, nll_shape, comb_shapes, comb_bucket, steps_per_epoch, float(n_inst.mean()), units_per_batch, info)


class KCollator:
    """A step's NLL batch and (phase A of the full arm) rank batch -> one `KShape` buffer."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: KShape, g: Groups):
        self.base = RaggedCollator(store, spectra, shape)
        self.shape, self.g = shape, g
        self.nbytes = self.base.nbytes

    def instances(self, nll: tuple, rank: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The step's instances (store rows, spectra), as collating it reads them."""
        n_mol, n_spec, _ = nll_instances(*nll)
        if rank is None:
            return n_mol, n_spec
        r_mol, r_spec, *_ = rank_instances(self.g, *rank)
        return np.r_[n_mol, r_mol], np.r_[n_spec, r_spec]

    def read_ahead(self, nll: tuple, rank: tuple | None = None) -> None:
        """Starts reading what collating this step will read into the page cache (`RaggedCollator.read_ahead`)."""
        self.base.read_ahead(*self.instances(nll, rank))

    def __call__(self, nll: tuple, rank: tuple | None = None, out: np.ndarray | None = None) -> dict:
        n_mol, n_spec, _ = nll_instances(*nll)
        if rank is None:
            assert not self.shape.units
            return self.base(n_mol, n_spec, out)
        g, sh = self.g, self.shape
        units, off, spec = rank
        r_mol, r_spec, item_off, cell = rank_instances(g, units, off, spec)
        i_mol = np.r_[n_mol, r_mol]
        res = self.base(i_mol, np.r_[n_spec, r_spec], out)
        v = self.base.views(res["buf"].numpy())
        U, C = sh.units, sh.cands
        nu, nn_ = len(units), len(n_mol)
        assert nu <= U
        rep = np.repeat(np.arange(nu), np.diff(item_off))
        v["i_cell"][:] = U * C
        v["i_cell"][nn_ : nn_ + len(r_mol)] = rep * C + cell
        v["i_nll"][:] = 0
        v["i_nll"][:nn_] = 1
        grp = g.group[units]
        n = g.list_len(grp)
        for k in ("q_truth", "q_n", "q_mol", "q_prior"):
            v[k][:] = 0
        v["q_truth"][:nu] = g.truth_pos[units]
        v["q_n"][:nu] = n
        im = v["i_mol"][: len(i_mol)]
        first = nn_ + item_off[:-1]  # each unit's first instance; its cells' first instances k apart
        k = np.diff(off)
        q = np.repeat(np.arange(nu), n)
        c = within(n)
        v["q_mol"][q * C + c] = im[np.repeat(first, n) + c * np.repeat(k, n)]
        lpos = g.g_off[grp][q] + c
        v["q_prior"][q * C + c] = (g.l_kind[lpos] != 0) | (g.l_owner[lpos] == g.mol_id[units][q])
        return res


class StepBatches(IterableDataset):
    """Steps [start, stop) collated, round-robin over workers: worker w takes the steps start + w + k * workers,
    which the DataLoader, reading its workers in turn from worker 0, then yields in order. Each step comes with its
    shape's index: `collates[i]` collates shape i's batches (combined steps: `Plan.comb_bucket`; NLL steps: 0).

    With `read_ahead` (the default), a worker asks for a step's records when the step is asked of it, then collates
    it (`KCollator.read_ahead`: exactly the byte ranges it will read, the maps advised random): the reads run in
    parallel, and collation waits on reads in flight rather than starting each one. Without it, a store larger than
    the page cache is read one blocking page fault at a time, each reading ahead megabytes the step does not use
    (`casmi.e2s.kio`, which measures both: off is its baseline). Collated, the step's pages are unmapped from the
    worker (`casmi.cache.release_random`; they stay cached), so a worker holds one step's records, not every page it
    has read.

    Not a step earlier: a worker ahead of the trainer then waits on the DataLoader's prefetch limit, for about
    workers x prefetch_factor of the trainer's steps (~0.5 s at 80 ms a step), while the pages it asked for sit unused
    in a page cache under pressure. Asked for a step early, on kgroups_all at a trainer's pace (80 ms a step, 6
    workers, a host at load ~30 with its swap full), 5-7x as many pages were missing at collation (evicted, or never
    read: read-ahead gives up rather than reclaim), each a blocking fault (on a compressed btrfs extent, a 128 KiB
    read and decompression); under memory pressure collation's p90 rose to 0.9 s against 31 ms asked for here, the
    loader stall that killed job 20913 for GPU idle. Unthrottled, the two run alike (~100 steps/s)."""

    def __init__(self, plan: Plan, collates: list[KCollator], start: int, stop: int, with_rank: bool,
                 read_ahead: bool = True):
        self.plan, self.collates, self.start, self.stop, self.with_rank = plan, collates, start, stop, with_rank
        self.read_ahead = read_ahead

    def step(self, s: int) -> tuple[int, tuple]:
        """Step s's shape index and its batches (its collation's arguments)."""
        if self.with_rank:
            return int(self.plan.comb_bucket[s]), (self.plan.nll.batch(s), self.plan.rank.batch(s))
        return 0, (self.plan.nll.batch(s),)

    def collate(self, s: int, b: int, batches: tuple) -> dict:
        return self.collates[b](*batches)

    def __iter__(self):
        info = get_worker_info()
        for s in range(self.start + (info.id if info else 0), self.stop, info.num_workers if info else 1):
            b, batches = self.step(s)
            if self.read_ahead:
                self.collates[b].read_ahead(*batches)
            batch = self.collate(s, b, batches)
            if self.read_ahead:
                release_random()
            yield s, b, batch


# --------------------------------------------------------------------------------------------------------- model


MATCH_INFO = ("edges", "edge_overflow", "hit_overflow")  # the matching's counts, which a batch needs zero


class FusedPairHead(PairHeading):
    """fwd-v2's pair head (`PairHeading`) on an expanded, unmatched batch, with the matching and the mixture
    likelihood fused (`casmi.kernels.match_lik`): `KForward`'s, and `casmi.omni.emission.PairHead`'s, which holds
    the head without the trunk."""

    def emit(self, batch: dict[str, torch.Tensor], frag: torch.Tensor, glob: torch.Tensor, edges: int, hits: int,
             gate_detach: torch.Tensor | None = None, read: bool = False,
             gate: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """`KForward.parts` past the trunk: the FiLM pair head on the fragment states `frag` and molecule states
        `glob` (`fragment_states` of `batch`, whose index fields are already int64), the noise gate and the fused
        likelihood; `parts`' arguments. `gate`: bounded per-peak noise logits (the batch's instance peaks,) from
        elsewhere (a query trunk's, candidate-independent) in place of this head's own gate; `gate_detach` then has
        nothing to detach."""
        with torch.autocast(frag.device.type, enabled=False):
            cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                             batch["precursor_mz"])
            gamma, beta = self.film(cond).chunk(2, -1)
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            if self.cfg.frag_cascade_modes:
                raise ValueError("FusedPairHead does not support frag_cascade_modes > 0; use ForwardModel")
            projected = self.fragment_context(projected, batch, glob)
        assert self.pair_lse_backend == "scatter"
        if read:
            norm = self.item_hidden[2]
            row_logits, logit_absmax = pair_lse(
                projected, gamma, beta, self.item_hidden[1].weight, self.item_hidden[1].bias, norm.weight, norm.bias,
                self.item_out.weight, self.item_out.bias, batch["pair_frag"], batch["pair_row"], batch["row_spec"],
                eps=norm.eps, cap=LOGIT_CAP)
        else:
            pair_spec = batch["row_spec"][batch["pair_row"]]
            h = projected[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
            hidden = self.item_hidden(h)
            with torch.autocast(h.device.type, enabled=False):
                raw_logits = self.item_out(hidden.float())
                logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
            row_logits = scatter_lse(logits, batch["pair_row"], batch["row_spec"].shape[0])
            logit_absmax = raw_logits.detach().abs().amax()
        if gate is not None:
            t = gate
        elif gate_detach is None:
            t = self.noise_logits(batch, glob, cond)
        else:  # states [live; detached], each instance indexing the copy it reads
            mol = batch["spec_mol"] + gate_detach.long() * glob.shape[0]
            t = self.noise_logits(batch | {"spec_mol": mol}, torch.cat([glob, glob.detach()]), cond)
        out = match_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs,
                               edges=edges, hits=hits, per_peak=gate is not None or self.per_peak_noise)
        return out | {"logit_absmax": logit_absmax}


class KForward(FusedPairHead, ForwardModel):
    """`ForwardModel` on an expanded, unmatched `RaggedShape` batch (`gpumatch.expand`'s two dicts, merged): matching
    and the mixture likelihood run fused (`casmi.kernels.match_lik`), and its molecule states are returned too (the
    prior head's and the probes' input). `parts` is `ForwardModel._forward_tensor`'s body with `glob` kept and the
    fused likelihood; `tests/models/test_e2s_ktrain.py` asserts the outputs equal `RaggedModel` over `ForwardModel`."""

    def parts(self, batch: dict[str, torch.Tensor], edges: int, hits: int, gate_detach: torch.Tensor | None = None,
              read: bool = False) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """`edges`, `hits`: the shape's edge capacity and window cap. `gate_detach` (per spectrum instance, bool):
        instances whose noise gate reads their molecule's state detached (the state's other uses, and the same
        molecule's other instances, keep its gradient). `read`: forward only (no autograd), the pair head and its
        row log-sum-exp fused (`casmi.kernels.pair_lse`: no per-pair intermediates; the same function, its
        rounding within ~1e-5 of the compiled torch sequence). Outputs include the matching's "edges",
        "edge_overflow" and "hit_overflow", which the caller must find zero."""
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        frag, glob = self.fragment_states(batch)
        return self.emit(batch, frag, glob, edges, hits, gate_detach, read), glob


class Prior(nn.Module):
    """p(c): a structure-only score from the trunk's molecule state (section 3's separate prior head)."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, glob: torch.Tensor) -> torch.Tensor:
        return self.net(glob).float().squeeze(-1)


class KNet(nn.Module):
    def __init__(self, model_cfg, prior_hidden: int = 0):
        super().__init__()
        self.f = KForward(model_cfg)
        self.prior = Prior(model_cfg.d_model, prior_hidden) if prior_hidden else None

    def optimizers(self, tcfg) -> tuple[list[torch.optim.Optimizer], list[torch.optim.Optimizer]]:
        """The likelihood model's (NorMuon on `hidden_matrices`, AdamW on the rest: fwd-v2's) and the prior head's
        own AdamW (at fwd-v2's AdamW lr and weight decay). Apart, because the prior has no gradient in phase B:
        it stays frozen there, and Muon's same-shape stacks never change membership (`casmi.optim.Muon`)."""
        return make_optimizers(self.f, hidden_matrices(self.f), tcfg), prior_optimizers(self.prior, tcfg)


def prior_optimizers(prior: Prior | None, tcfg) -> list[torch.optim.Optimizer]:
    """The prior head's own AdamW, at fwd-v2's AdamW lr and weight decay (none without a head)."""
    if prior is None:
        return []
    opts = [torch.optim.AdamW(param_groups(list(prior.parameters()), prior, tcfg.weight_decay), lr=tcfg.lr,
                              betas=(0.9, 0.98), fused=True, capturable=True)]
    device_lrs(opts)
    return opts


class KLoss(RaggedModel):
    """The training step's forward on a `KShape` batch: NLL over the likelihood's instances and, with units, each
    unit's CE over its list on raw u and the prior's CE (module docstring). Sums, not means: the step normalises."""

    def __init__(self, net: KNet, shape: KShape, hits: int, gate_detach: bool = False):
        super().__init__(net.f, shape, hits)
        self.prior, self.gate_detach = net.prior, gate_detach and bool(shape.units)

    def _forward_tensor(self, v):
        b, x = expand(v, self.shape)
        valid = b["spec_valid"]
        # The rank instances' gates read their molecules' states detached: the CE's path into the gate stops there.
        detach = valid & (v["i_nll"] == 0) if self.gate_detach else None
        out, glob = self.model.parts(b | x, self.shape.edges, self.hits, detach)
        spec_ll = out["spec_ll"].float()
        res = {k: out[k] for k in ("logit_absmax", *MATCH_INFO)}
        sh = self.shape
        if not sh.units:
            return res | {"nll": -(spec_ll * valid).sum(), "n_nll": valid.sum()}
        is_nll = valid & (v["i_nll"] == 1)
        res |= {"nll": -(spec_ll * is_nll).sum(), "n_nll": is_nll.sum()}
        U, C = sh.units, sh.cands
        dev = spec_ll.device
        u = torch.zeros(U * C + 1, device=dev).index_add(0, v["i_cell"].long(), spec_ll)[: U * C].view(U, C)
        qn = v["q_n"].long()
        qv = qn > 0
        pos = torch.arange(C, device=dev)
        live = pos[None, :] < qn[:, None]
        pad = ~qv[:, None] & (pos[None, :] == 0)  # a padding unit: one zero cell, CE 0
        truth = v["q_truth"].long()[:, None]
        ce = torch.logsumexp(torch.where(live | pad, u, -torch.inf), 1) - u.gather(1, truth).squeeze(1)
        p = self.prior(glob.detach().float())[v["q_mol"].long()].view(U, C)
        den = (live & (v["q_prior"].view(U, C) == 1)) | pad
        pce = torch.logsumexp(torch.where(den, p, -torch.inf), 1) - p.gather(1, truth).squeeze(1)
        best = torch.where(live, u, -torch.inf).argmax(1)
        return res | {"ce": torch.where(qv, ce, 0).sum(), "prior_ce": torch.where(qv, pce, 0).sum(), "units": qv.sum(),
                      "top1": (qv & (best == truth.squeeze(1))).sum()}


class KRead(RaggedModel):
    """The read forward: per instance its log-likelihood; per distinct molecule its state and prior score."""

    def __init__(self, net: KNet, shape: RaggedShape, hits: int):
        super().__init__(net.f, shape, hits)
        self.prior = net.prior

    def _forward_tensor(self, v):
        b, x = expand(v, self.shape)
        out, glob = self.model.parts(b | x, self.shape.edges, self.hits, read=True)
        g = glob.float()
        prior = self.prior(g) if self.prior is not None else torch.zeros(g.shape[0], device=g.device)
        return {"spec_ll": out["spec_ll"].float(), "gate": out["noise_gate"].float(), "glob": g, "prior": prior,
                **{k: out[k] for k in MATCH_INFO}}


TOTALS = ("nll", "n_nll", "ce", "prior_ce", "units", "top1", "edge_overflow", "hit_overflow", "nonfinite", "grad_norm",
          "prior_grad_norm", "steps", "logit_absmax")


class KStep(GraphedStep):
    """One optimisation step (forward, backward, clipping, optimisers, EMAs) as a CUDA graph; `totals` (`TOTALS`)
    accumulate on the device until the caller reads and zeroes them. `alpha` is a device tensor (no recapture).
    `opts` = (the likelihood model's, the prior's): the prior's step only where the batch has rank units (its
    gradient is clipped on its own: the prior head's loss is not the likelihood's). `emas`: the averages this step
    updates (the prior's, too, only where it steps: its average is over its own training steps)."""

    def __init__(self, net: KNet, fwd, opts: tuple[list, list], emas: list[EMA], batch: StaticBatch, nll_per: float,
                 units_per: float, alpha: torch.Tensor, totals: torch.Tensor | None = None, pool=lambda: None,
                 max_grad_norm: float = 1.0, warmup: int = 3):
        super().__init__(batch, warmup, pool)
        self.fwd, self.emas, self.alpha = fwd, emas, alpha
        self.f_opts, self.prior_opts = opts
        self.opts = [*self.f_opts, *self.prior_opts]
        self.params = [p for p in net.f.parameters() if p.requires_grad]
        self.prior_params = [p for p in net.prior.parameters() if p.requires_grad] if self.prior_opts else []
        self.nll_per, self.units_per, self.max_grad_norm = nll_per, max(units_per, 1.0), max_grad_norm
        self.totals = torch.zeros(len(TOTALS), dtype=torch.float64, device=alpha.device) if totals is None else totals

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(self.batch.views)
        loss = out["nll"] / self.nll_per
        zero = torch.zeros((), device=loss.device)
        if "ce" in out:
            loss = loss + (self.alpha * out["ce"] + out["prior_ce"]) / self.units_per
        loss.backward()
        with torch.no_grad():
            gn = torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True)
            gp = (torch.nn.utils.clip_grad_norm_(self.prior_params, self.max_grad_norm, foreach=True)
                  if self.prior_params else zero)
            for opt in self.opts:
                opt.step()
            for ema in self.emas:
                ema.update()
            get = lambda k: out[k].double() if k in out else zero.double()  # noqa: E731
            nonfinite = (~torch.isfinite(loss) | ~torch.isfinite(gn) | ~torch.isfinite(gp)).double()
            self.totals += torch.stack([get("nll"), get("n_nll"), get("ce"), get("prior_ce"), get("units"), get("top1"),
                                        get("edge_overflow"), get("hit_overflow"), nonfinite, gn.double(), gp.double(),
                                        torch.ones((), dtype=torch.float64, device=loss.device), zero.double()])
            self.totals[-1] = torch.maximum(self.totals[-1], out["logit_absmax"].double())


class GradCosine(GraphedStep):
    """The cosine between the NLL's and the ranking CE's gradients on the likelihood model's parameters, on a
    batch, without a step (`cos` holds it after each call)."""

    def __init__(self, net: KNet, fwd, batch: StaticBatch, nll_per: float, units_per: float, pool=lambda: None):
        super().__init__(batch, 2, pool)
        self.fwd, self.nll_per, self.units_per = fwd, nll_per, max(units_per, 1.0)
        self.params = [p for p in net.f.parameters() if p.requires_grad]
        self.cos = torch.zeros(3, device=self.params[0].device)  # cosine, |g_nll|, |g_ce|

    def _body(self) -> None:
        # One forward per gradient: the compiled forward is shared with the step, whose backward donates its buffers,
        # so a graph cannot be retained for a second backward.
        grads = []
        for key, per in (("nll", self.nll_per), ("ce", self.units_per)):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = self.fwd(self.batch.views)
            grads.append(torch.autograd.grad(out[key] / per, self.params, allow_unused=True))
        g1, g2 = grads
        with torch.no_grad():
            pairs = [(a, b) for a, b in zip(g1, g2, strict=True) if a is not None and b is not None]
            dot = sum((a.float() * b.float()).sum() for a, b in pairs)
            n1 = torch.sqrt(sum((a.float() ** 2).sum() for a in g1 if a is not None))
            n2 = torch.sqrt(sum((b.float() ** 2).sum() for b in g2 if b is not None))
            self.cos.copy_(torch.stack([dot / (n1 * n2).clamp_min(1e-30), n1, n2]))


# --------------------------------------------------------------------------------------------------------- reads


def s1_tables(sel: Path = SEL) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """ksel's S1 lists (cells, with q the query's index; per query the truth first, then the stored order: the same
    cells in every read) and queries, and the reads per query (own + donors)."""
    queries = pl.read_parquet(sel / "queries.parquet").sort("qid").with_row_index("q")
    lists = (pl.read_parquet(sel / "lists.parquet").with_row_index("li").join(queries.select("qid", "q"), on="qid")
             .sort("q", "is_true", "li", descending=[False, True, False]).drop("li"))
    reads = 1 + int(queries["donors"].list.len().max())
    return lists, queries, reads


def s1_terms(lists: pl.DataFrame, queries: pl.DataFrame, reads: int, keep_window: bool = False) -> pl.DataFrame:
    """(cell, read, row, spectrum) of every S1 term: read 0 the query's own spectra, read 1 + d donor d's. Donor
    reads leave out the window's rows (no rival set of a swap read holds them: `casmi.e2s.kread.S1.swap`) unless
    `keep_window`: a score that reads its whole list (omni's R_list) must see under a donor's spectra the list it
    sees under the query's own, or the swap control measures the change of list along with the spectra."""
    qrs = []
    for q, own, donors in queries.select("q", "own", "donors").iter_rows():
        qrs += [(q, 0, s) for s in own]
        qrs += [(q, 1 + d, s) for d, don in enumerate(donors) for s in don["spectra"] if s >= 0]
    qrs = pl.DataFrame(qrs, schema={"q": pl.UInt32, "read": pl.Int64, "spectrum": pl.Int64}, orient="row")
    cells = lists.with_row_index("cell").select("cell", "q", "row", "kind")
    t = cells.join(qrs, on="q")
    if not keep_window:
        t = t.filter((pl.col("read") == 0) | (pl.col("kind") != "window"))
    return t.select("cell", "read", "row", "spectrum").sort("cell", "read", "spectrum")


def s1_donor_rows(lists: pl.DataFrame, queries: pl.DataFrame, reads: int) -> np.ndarray:
    """(cells, reads) bool: the cell's row is donor read r's own structure (its ik14), which that read's rivals leave
    out (under its own spectra the donor's structure is no rival of the truth's: it is the answer)."""
    d = (queries.select("q", "donors").explode("donors", empty_as_null=False)
         .with_columns(read=pl.int_range(pl.len()).over("q") + 1, dik14=pl.col("donors").struct.field("ik14")))
    hit = (lists.with_row_index("cell").select("cell", "q", "ik14").join(d.select("q", "read", "dik14"), on="q")
           .filter(pl.col("ik14") == pl.col("dik14")))
    out = np.zeros((lists.height, reads), bool)
    out[hit["cell"].to_numpy(), hit["read"].to_numpy()] = True
    return out


def group_terms(g: Groups, members: np.ndarray, spectra: list[list[int]]) -> pl.DataFrame:
    """(cell, member, pos, row, spectrum) of each member's list (its group's) against its fixed spectra; cells are
    (member, list position) in member order."""
    grp = g.group[members]
    n = g.list_len(grp)
    cell_m = np.repeat(np.arange(len(members)), n)
    pos = within(n)
    cells = pl.DataFrame({"cell": np.arange(len(cell_m)), "m": cell_m, "pos": pos, "row": g.l_row[g.g_off[grp][cell_m] + pos]})
    ms = pl.DataFrame({"m": np.repeat(np.arange(len(members)), [len(s) for s in spectra]),
                       "spectrum": np.concatenate([np.asarray(s, np.int64) for s in spectra])})
    return cells.join(ms, on="m").sort("cell", "spectrum")


def keys_of(rows, spectra) -> np.ndarray:
    return (np.asarray(rows, np.int64) << 32) | np.asarray(spectra, np.int64)


class ReadSet:
    """One store's read instances: unique (row, spectrum) `keys`, sorted, which is also their packing order (by row,
    then spectrum: a molecule's spectra share its encoding). Positions (`index`, the read's arrays) are key order."""

    def __init__(self, name: str, store: PackedStore, spectra: PackedSpectra, keys: np.ndarray, ct: CostTables | None):
        self.name, self.store, self.spectra = name, store, spectra
        self.keys = np.unique(keys)
        self.i_mol, self.i_spec = (self.keys >> 32), (self.keys & 0xFFFFFFFF)
        self.costs = None if ct is None else Costs.of(store, spectra, self.i_mol, self.i_spec, ct.inst(self.i_mol, self.i_spec)[:, -1])
        self.ends = self.buckets = None

    def index(self, rows, spectra) -> np.ndarray:
        """Positions of the (row, spectrum) instances."""
        k = keys_of(rows, spectra)
        at = np.searchsorted(self.keys, k)
        assert (self.keys[np.minimum(at, len(self.keys) - 1)] == k).all()
        return at


class ReadBatches(IterableDataset):
    """Batches (starts, ends) of a read set, round-robin over workers; each with its read shape (`buckets`, an index
    into `collates`) and its distinct molecules (store rows, in the collator's order)."""

    def __init__(self, rs: ReadSet, collates: list[RaggedCollator], starts: np.ndarray, ends: np.ndarray, buckets: np.ndarray):
        self.rs, self.collates, self.starts, self.ends, self.buckets = rs, collates, starts, ends, buckets

    def __iter__(self):
        info = get_worker_info()
        for b, (a, e, k) in enumerate(zip(self.starts, self.ends, self.buckets, strict=True)):
            if info is None or b % info.num_workers == info.id:
                mols, _ = first_unique(self.rs.i_mol[a:e])
                yield int(a), int(e), int(k), mols, self.collates[k](self.rs.i_mol[a:e], self.rs.i_spec[a:e])["buf"]


class Reader:
    """S1 (own and donor reads, ksel's store), S2 and the memorisation sample (kgroups' store), packed under one eval
    shape and each batch read at the smallest of `read_shapes` shapes that holds its token rows and fragment chunks
    (the read shape is fitted to pairs, so fragment slots run ~3x padded at one shape); S1's own instances again in
    fp32, as a read set of their own ("s1_own": packed alone, so the fp32 read runs only their batches and the bf16
    read keeps each S1 row's own and donor spectra in one batch). `__call__` returns the raw read
    (`casmi.e2s.kread`) and the probe rows' states."""

    def __init__(self, cfg: KConfig, g: Groups, hits: int, device, with_counts: bool = True,
                 edges: tuple[Path, Path] | None = None):
        """`edges`: kgroups' and ksel's counted edges (default prepare's, in their data directories)."""
        # The graphs' match window (`gpumatch.RaggedModel` snaps it to a size class): recorded as the graphs use it.
        self.cfg, self.g, self.hits, self.device = cfg, g, size_class(hits, SIZE_BITS["hits"]), device
        groups, sel = Path(cfg.groups), Path(cfg.sel)
        kg_edges, s1_edges = edges or (groups / "edges.npz", sel / "edges.npz")
        kg_store, kg_spec = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
        s1_store, s1_spec = PackedStore(sel / "packed"), PackedSpectra.load(sel / "spectra")
        self.lists, self.queries, self.n_reads = s1_tables(sel)
        self.terms = s1_terms(self.lists, self.queries, self.n_reads)
        mid = {m: i for i, m in enumerate(g.mol_id.tolist())}
        s2 = pl.read_parquet(sel / "s2.parquet").sort("mol_id")
        memo = pl.read_parquet(sel / "memo.parquet").sort("mol_id")
        self.s2_m = np.array([mid[m] for m in s2["mol_id"].to_list()], np.int64)
        self.memo_m = np.array([mid[m] for m in memo["mol_id"].to_list()], np.int64)
        self.s2_terms = group_terms(g, self.s2_m, s2["spectra"].to_list())
        self.memo_terms = group_terms(g, self.memo_m, memo["spectra"].to_list())
        self.probe_rows = np.unique(self.s2_terms["row"].to_numpy())
        ct_kg = CostTables(kg_store, kg_spec, kg_edges if with_counts else None)
        ct_s1 = CostTables(s1_store, s1_spec, s1_edges if with_counts else None)
        t = self.terms
        kg_keys = np.r_[keys_of(self.s2_terms["row"], self.s2_terms["spectrum"]),
                        keys_of(self.memo_terms["row"], self.memo_terms["spectrum"])]
        own_t = t.filter(pl.col("read") == 0)
        self.sets = {"s1": ReadSet("s1", s1_store, s1_spec, keys_of(t["row"], t["spectrum"]), ct_s1 if with_counts else None),
                     "s1_own": ReadSet("s1_own", s1_store, s1_spec, keys_of(own_t["row"], own_t["spectrum"]),
                                       ct_s1 if with_counts else None),
                     "kg": ReadSet("kg", kg_store, kg_spec, kg_keys, ct_kg if with_counts else None)}
        if not with_counts:
            return
        caps = np.maximum.reduce([fit_caps(rs.costs.pack(_unlimited(cfg.eval_pairs))[1],
                                           np.r_[rs.costs.mol.max(0), rs.costs.spec.max(0), rs.costs.inst.max(0)],
                                           COSTS.index("pairs"), cfg.eval_pairs, cfg.shape_quantile)
                                  for rs in self.sets.values()])
        # Packed under the fitted shape, laid out in its size classes (`kpack.canonical`), as the per-query reads.
        fitted = KShape.from_caps(caps_dict(caps), cfg.row_len, cfg.chunk_len)
        z = np.zeros(0, np.int64)
        need = {}
        for (name, rs), ct in zip(self.sets.items(), (ct_s1, ct_s1, ct_kg), strict=True):
            rs.ends = pack_instances(rs.costs, fitted)
            need[name] = _combined_layout(rs.ends, rs.i_mol, z, z, z, z, z, ct.atoms, ct.frags, cfg.row_len, cfg.chunk_len,
                                          fitted.rows)
            assert (need[name][:, 0] > 0).all(), "a read batch's molecules do not place as packed"
        self.shape = canonical(fitted, READ_SNAPPED)
        classed = {n: size_class(nd[:, 1], SIZE_BITS["chunks"]) for n, nd in need.items()}
        every, every_class = np.concatenate(list(need.values())), np.concatenate(list(classed.values()))
        chunks = bucket_caps(every_class, cfg.read_shapes)
        bucket = np.searchsorted(chunks, every_class)
        self.shapes = tuple(replace(self.shape, rows=r, chunks=int(c), atoms=r * cfg.row_len) for c, r in zip(
            chunks, (size_class(int(every[bucket == b, 0].max()), SIZE_BITS["rows"]) for b in range(len(chunks))),
            strict=True))
        for name, rs in self.sets.items():
            rs.buckets = np.searchsorted(chunks, classed[name])
        self.layout = {"chunks": chunks.tolist(), "rows": [sh.rows for sh in self.shapes], "batches": np.bincount(bucket).tolist(),
                       "chunks_needed_mean": float(every[:, 1].mean()), "chunks_padded_mean": float(chunks[bucket].mean()),
                       "chunks_one_shape": self.shape.chunks}

    def graphs(self, net: KNet, pool) -> None:
        """Per read shape a bf16 read graph, and an fp32 one for the shapes S1's own batches take (a static batch a
        shape; their pool `pool`)."""
        fp32 = set(self.sets["s1_own"].buckets.tolist()) if self.cfg.fp32_reads else set()
        self.bf16, self.fp32 = [], []
        for b, shape in enumerate(self.shapes):
            batch = StaticBatch(shape, self.device)
            self.bf16.append(GraphedForward(*self._compiled(net, shape), batch, torch.bfloat16, pool=pool))
            self.fp32.append(GraphedForward(*self._compiled(net, shape), batch, torch.float32, pool=pool) if b in fp32 else None)
        self.collate = {k: [RaggedCollator(rs.store, rs.spectra, sh) for sh in self.shapes] for k, rs in self.sets.items()}

    def _compiled(self, net: KNet, shape: KShape):
        read = KRead(net, shape, self.hits)
        return read, compile_static(read, self.cfg.compile_mode)

    def _run(self, name: str, fwds: list[GraphedForward], batches: np.ndarray | None = None, glob_rows: np.ndarray | None = None):
        """Per key of read set `name` its log-likelihood (NaN outside `batches`, default all) by `fwds` (a graph a read
        shape); per store row its prior score and, for `glob_rows`, its state; and the overflow count."""
        rs = self.sets[name]
        starts, ends, buckets = np.r_[0, rs.ends[:-1]], rs.ends, rs.buckets
        if batches is not None:
            starts, ends, buckets = starts[batches], ends[batches], buckets[batches]
        # The outputs stay on the device (copies taken in stream order, before the next replay overwrites the static
        # outputs) and come to the host once: no per-batch synchronisation, so collation and copies overlap replays.
        spans, mol_ids, want_ids, lls, gates, priors, globs = [], [], [], [], [], [], []
        over = torch.zeros((), dtype=torch.int64, device=self.device)
        loader = DataLoader(ReadBatches(rs, self.collate[name], starts, ends, buckets), batch_size=None,
                            num_workers=self.cfg.workers, pin_memory=True,
                            prefetch_factor=4 if self.cfg.workers else None)
        for a, e, k, mols, buf in loader:
            out = fwds[k](buf)
            spans.append((a, e))
            lls.append(out["spec_ll"][: e - a].clone())
            gates.append(out["gate"][: e - a].clone())
            mol_ids.append(mols)
            priors.append(out["prior"][: len(mols)].clone())
            if glob_rows is not None:
                want = np.flatnonzero(np.isin(mols, glob_rows))
                if len(want):
                    want_ids.append(mols[want])
                    globs.append(out["glob"][torch.from_numpy(want).to(self.device, non_blocking=True)])
            over += out["edge_overflow"].long() + out["hit_overflow"].long()
        ll = np.full(len(rs.keys), np.nan, np.float32)
        gate = np.full(len(rs.keys), np.nan, np.float32)
        at = np.concatenate([np.arange(a, e) for a, e in spans]) if spans else np.zeros(0, np.int64)
        if spans:
            ll[at] = torch.cat(lls).cpu().numpy()
            gate[at] = torch.cat(gates).cpu().numpy()
        prior = dict(zip(np.concatenate(mol_ids).tolist(), torch.cat(priors).cpu().tolist(), strict=True)) if spans else {}
        glob = dict(zip(np.concatenate(want_ids).tolist(), torch.cat(globs).cpu().numpy(), strict=True)) if globs else {}
        return ll, gate, prior, glob, int(over)

    @torch.no_grad()
    def __call__(self, full: bool = True) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        """The raw read (`casmi.e2s.kread`), and the states of `probe_rows` (kept out of the saved read: 256 floats
        a row). Without `full`, S1's bf16 read alone (its fields; no probe states): what every gate and kill line
        reads."""
        t0 = time.monotonic()
        ll1, gate1, prior1, _, over1 = self._run("s1", self.bf16)
        s1, s1_own, kg = self.sets["s1"], self.sets["s1_own"], self.sets["kg"]
        t = self.terms
        cells, R = self.lists.height, self.n_reads
        idx = s1.index(t["row"], t["spectrum"])
        flat = t["cell"].to_numpy() * R + t["read"].to_numpy()
        n = np.bincount(flat, minlength=cells * R)
        u = np.where(n > 0, np.bincount(flat, weights=ll1[idx], minlength=cells * R), np.nan).reshape(cells, R)
        own = t["read"].to_numpy() == 0
        n_own = np.bincount(flat[own] // R, minlength=cells)
        gate_own = np.bincount(flat[own] // R, weights=gate1[idx[own]], minlength=cells) / np.maximum(n_own, 1)
        is_true = self.lists["is_true"].to_numpy()[t["cell"].to_numpy()]
        truth_own = own & is_true  # the NLL guard's spectra, in term order (the same every read)
        res = {"s1_u": u.astype(np.float32), "s1_gate": gate_own.astype(np.float32),
               "s1_prior": np.array([prior1[r] for r in self.lists["row"].to_list()], np.float32),
               "nll": -ll1[idx[truth_own]], "overflow": np.int64(over1), "seconds": np.array([time.monotonic() - t0])}
        if not full:
            assert res["overflow"] == 0, "a read batch overflowed"
            return res, None
        t1 = time.monotonic()
        llk, gatek, priork, globk, overk = self._run("kg", self.bf16, glob_rows=self.probe_rows)
        t2 = time.monotonic()
        res |= {"overflow": np.int64(over1 + overk), "seconds": np.array([t1 - t0, t2 - t1])}
        if self.cfg.fp32_reads:
            ll32, _, _, _, over32 = self._run("s1_own", self.fp32)
            idx32 = s1_own.index(t["row"].to_numpy()[own], t["spectrum"].to_numpy()[own])
            res |= {"s1_u32": np.bincount(flat[own] // R, weights=ll32[idx32], minlength=cells).astype(np.float32),
                    "nll32": -ll32[s1_own.index(t["row"].to_numpy()[truth_own], t["spectrum"].to_numpy()[truth_own])],
                    "ll_absdiff_max": np.float32(np.max(np.abs(ll32 - ll1[s1.index(s1_own.i_mol, s1_own.i_spec)]))),
                    "overflow": np.int64(res["overflow"] + over32),
                    "seconds": np.r_[res["seconds"], time.monotonic() - t2]}
        for name, terms in (("s2", self.s2_terms), ("memo", self.memo_terms)):
            ix = kg.index(terms["row"], terms["spectrum"])
            nc = int(terms["cell"].max()) + 1
            cell = terms["cell"].to_numpy()
            res[f"{name}_u"] = np.bincount(cell, weights=llk[ix], minlength=nc).astype(np.float32)
            res[f"{name}_gate"] = (np.bincount(cell, weights=gatek[ix], minlength=nc)
                                   / np.maximum(np.bincount(cell, minlength=nc), 1)).astype(np.float32)
        res["s2_prior"] = np.array([priork[r] for r in self.index_rows("s2")], np.float32)
        glob = np.stack([globk[r] for r in self.probe_rows.tolist()]).astype(np.float32)
        assert res["overflow"] == 0, "a read batch overflowed"
        return res, glob

    def index_rows(self, name: str) -> list[int]:
        terms = self.s2_terms if name == "s2" else self.memo_terms
        return terms.unique("cell", keep="first").sort("cell")["row"].to_list()

    def index(self) -> dict[str, np.ndarray]:
        """The read's static structure (`casmi.e2s.kread`): S1 cells and queries; S2 and memo cells; probe rows."""
        g, lists, q = self.g, self.lists, self.queries
        kind = lists["kind"].replace_strict({"truth": 0, "slice": 1, "generated": 2, "window": 3}, return_dtype=pl.Int64)
        cell = self.terms["cell"].to_numpy()
        guard = (self.terms["read"].to_numpy() == 0) & lists["is_true"].to_numpy()[cell]  # `__call__`'s "nll" spectra
        out = {"s1_q": lists["q"].to_numpy().astype(np.int64), "s1_kind": kind.to_numpy(), "s1_true": lists["is_true"].to_numpy(),
               "nll_q": lists["q"].to_numpy().astype(np.int64)[cell[guard]],
               "s1_e180": q["e180"].to_numpy(), "s1_window_n": q["window_n"].to_numpy(), "probe_rows": self.probe_rows,
               "s1_donor_row": s1_donor_rows(lists, q, self.n_reads)}
        for name, members, terms in (("s2", self.s2_m, self.s2_terms), ("memo", self.memo_m, self.memo_terms)):
            cells = terms.group_by("cell").agg(pl.col("m", "pos", "row").first(), nspec=pl.len()).sort("cell")
            m = cells["m"].to_numpy()
            gm = members[m]
            lpos = g.g_off[g.group[gm]] + cells["pos"].to_numpy()
            out |= {f"{name}_m": m, f"{name}_pos": cells["pos"].to_numpy(), f"{name}_truth": g.truth_pos[gm],
                    f"{name}_group": g.group[gm], f"{name}_kind": g.l_kind[lpos], f"{name}_drawn": g.l_drawn[lpos],
                    f"{name}_owner": g.l_owner[lpos], f"{name}_mol": g.mol_id[gm], f"{name}_row": cells["row"].to_numpy(),
                    f"{name}_nspec": cells["nspec"].to_numpy()}
        return out


def _unlimited(budget: int) -> np.ndarray:
    lim = np.full(len(COSTS), np.iinfo(np.int64).max // 4)
    lim[COSTS.index("pairs")] = budget
    return lim


# ------------------------------------------------------------------------------------------------------ prepare


class CountBatches:
    """Keys [a, e) a batch (`ends`), each collated by `collate` (it takes `out=`) in a worker into a slot of a
    `casmi.batchring.BatchRing` bound for `device`: iterating yields (a, e, host buffer), in order. The buffer is
    the ring's, valid until the item after next (`BatchRing`)."""

    def __init__(self, i_mol, i_spec, ends, collate, workers: int, device: torch.device):
        from casmi.batchring import BatchRing

        self.i_mol, self.i_spec, self.ends, self.collate = i_mol, i_spec, ends, collate
        self.starts = np.r_[0, ends[:-1]].astype(np.int64)
        self.ring = BatchRing(np.full(len(ends), collate.nbytes, np.int64), self._fill, max(workers, 1), device)

    def _fill(self, b: int, buf: np.ndarray) -> None:
        a, e = int(self.starts[b]), int(self.ends[b])
        self.collate(self.i_mol[a:e], self.i_spec[a:e], buf)

    def __len__(self) -> int:
        return len(self.ends)

    def __iter__(self):
        for b, buf in self.ring:
            yield int(self.starts[b]), int(self.ends[b]), buf


def count_pass(shape, loader, n_keys: int, log, name: str, rows_of=None, counter: EdgeCount | None = None
               ) -> tuple[np.ndarray, int]:
    """Edges per key of every batch of `loader` ((a, e, buf): keys [a, e) collated into one host buffer of `shape`),
    counted on the GPU (`gpumatch.EdgeCount`: compiled, one CUDA graph a batch, no synchronisation until the pass
    ends), and the widest window. Raises if any window's ends failed the exact bounds past `gpumatch.TRIM`.
    `counter`: a held one of `shape` (its compiled graph replayed, never compiled anew; `rows_of` is then its own);
    default a new one."""
    if counter is None:
        counter = EdgeCount(shape, torch.device("cuda"), rows_of)
    elif counter.shape != shape:
        raise ValueError("a held counter of another shape")
    counter.reset()
    counted = torch.zeros(n_keys, dtype=torch.int32, device="cuda")
    batches = len(loader)
    for b, (a, e, buf) in enumerate(loader):
        counted[a:e] = counter(buf)[: e - a]
        if b % 2000 == 0 or b == batches - 1:
            log(f"  {name}: batch {b}/{batches}")
    trimmed = int(counter.trimmed_total)
    assert trimmed == 0, f"{trimmed} windows with more than {TRIM} end rows outside the exact bounds"
    return counted.cpu().numpy(), int(counter.widest_max)


def count_universe(store: PackedStore, spectra: PackedSpectra, keys: np.ndarray, cfg: KConfig, out: Path, log,
                   rows=None, fit=None, counter_of=None, *, allow_wider_hits: bool = False) -> dict:
    """Every (row, spectrum) of `keys` (unique, sorted): its edges (`count_pass`; a measurement made once and stored,
    as `casmi.e2s.kpack` counts); raises if a window is wider than `count_hits`, the window cap a step matches with
    (unless `allow_wider_hits=True`, in which case exact `widest` is recorded and `hits = max(count_hits, widest)`).
    `rows`: `count_edges`' (the kinetics head's isotope sub-rows). `fit`: the shape to count in, a function of the
    instances' costs (`kpack.Costs`; default `RaggedShape.fit` at `count_pairs`, quantile 1: the batches' own), as
    `casmi.omni.shapes.fit_count` gives one shape for many counts; the edges are the same in any shape that holds
    the instances. `counter_of`: the `gpumatch.EdgeCount` to count in, a function of the count's `CountShape` (a
    held one, so a server's next count replays its graph; default a new one each pass)."""
    i_mol, i_spec = keys >> 32, keys & 0xFFFFFFFF
    costs = Costs.of(store, spectra, i_mol, i_spec)
    fit = fit or (lambda c: RaggedShape.fit(c, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len))
    ragged = fit(costs)
    ends = pack_instances(costs, ragged)
    shape = CountShape(ragged)  # the count's columns alone (`kpack.CountCollator`)
    t0 = time.monotonic()
    loader = CountBatches(i_mol, i_spec, ends, CountCollator(store, spectra, shape), cfg.workers, torch.device("cuda"))
    edges, widest = count_pass(shape, loader, len(keys), log, out.name, None if rows is None else lambda v: rows,
                               None if counter_of is None else counter_of(shape))
    if not allow_wider_hits:
        assert widest <= cfg.count_hits, f"a window of {widest} rows: count with more hits"
    eff_hits = max(int(cfg.count_hits), int(widest))
    np.savez(out, keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(eff_hits))
    pairs = int(costs.inst[:, INST_COSTS.index("pairs")].sum())
    return {"instances": len(keys), "pairs": pairs, "batches": len(ends), "widest": widest, "seconds": time.monotonic() - t0,
            "edges": {"mean": float(edges.mean()), "p99": float(np.percentile(edges, 99)), "max": int(edges.max())}}


def kgroups_universe(g: Groups, reader: Reader, cfg: KConfig) -> np.ndarray:
    """Every (row, spectrum) any arm or read may score on kgroups' store: each member's database row against all its
    spectra (the likelihood), each rank unit's list against all its spectra (any epoch's choice), and the reads."""
    n = np.diff(g.spec_off)
    keys = [keys_of(np.repeat(g.row, n), g.spec)]
    units = np.flatnonzero(g.is_r & g.trains & (g.truth_pos >= 0))
    i_mol, i_spec, _, _ = rank_instances(g, units, *pick(g.spec_off, g.spec, units, n[units], np.random.default_rng(0)))
    keys.append(keys_of(i_mol, i_spec))
    keys.append(reader.sets["kg"].keys)
    return np.unique(np.concatenate(keys))


def prepare(cfg: KConfig) -> None:
    """Edges of every instance any arm or read scores (both stores), then fwd-v2's read: every arm's base."""
    from casmi.forward.score import load_model

    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    groups, sel, base = Path(cfg.groups), Path(cfg.sel), Path(cfg.base_dir)
    g = Groups.load(held_groups(sel, groups), groups)
    reader = Reader(cfg, g, hits=0, device=torch.device("cuda"), with_counts=False)
    res = {"dropped_s2_rows": g.dropped_s2}
    kg = kgroups_universe(g, reader, cfg)
    log(f"kgroups universe: {len(kg)} instances")
    res["kgroups"] = count_universe(reader.sets["kg"].store, reader.sets["kg"].spectra, kg, cfg, groups / "edges.npz", log)
    log(json.dumps(res["kgroups"]))
    s1 = reader.sets["s1"]
    res["ksel"] = count_universe(s1.store, s1.spectra, s1.keys, cfg, sel / "edges.npz", log)
    log(json.dumps(res["ksel"]))
    hits = max(res["kgroups"]["widest"], res["ksel"]["widest"], 1)
    model, _ = load_model(Path(cfg.fwd), torch.device("cuda"))
    net = KNet(model.cfg).cuda()
    net.f.load_state_dict(model.state_dict())
    del model
    reader = Reader(cfg, g, hits, torch.device("cuda"))
    handle = torch.cuda.graph_pool_handle()  # the read graphs' one pool: they never run concurrently
    reader.graphs(net, lambda: handle)
    base.mkdir(parents=True, exist_ok=True)
    index = reader.index()
    np.savez(base / "index.npz", **index)
    raw, glob = reader()
    np.savez(base / "read.npz", **raw)
    from casmi.e2s import kread

    res["base"] = kread.summarise(index, raw, raw, cfg.lambdas, glob=glob, tol=cfg.nll_tol)
    res["hits"] = hits
    res["read_shapes"] = [asdict(sh) for sh in reader.shapes]
    res["read_layout"] = reader.layout
    res["read_batches"] = {k: len(rs.ends) for k, rs in reader.sets.items()}
    res["seconds"] = time.monotonic() - t0
    res["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (base / "prepare.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(json.dumps(res["base"], default=float)[:4000])


# -------------------------------------------------------------------------------------------------------- train


class _Killed(Exception):
    pass


def next_alpha(i: int, guard: dict, n: int, tol: float) -> int:
    """alpha's index (into `KConfig.alphas`, decreasing) from the NLL guard's current gap to the mle arm, gap = the
    paired mean NLL excess + 2 SE - tol: over the line, one step down; inside half the tolerance, one step back up
    (the gap closed); between, unchanged."""
    gap = guard["excess"] + 2 * guard["se"] - tol
    if gap > 0:
        return min(i + 1, n - 1)
    if gap < -tol / 2:
        return max(i - 1, 0)
    return i


def same_index(index: dict[str, np.ndarray], path: Path, name: str) -> None:
    """Reads pair cell by cell: `name`'s read index must be this run's."""
    other = np.load(path)
    assert set(other.files) == set(index) and all(np.array_equal(other[k], index[k]) for k in index), (
        f"{name}'s read index ({path}) differs from this run's: its reads cannot be paired with this run's")


# TensorBoard (<run>/tb, tags flattened by `casmi.tb.flat_tag`). A read is of the averaged weights; its headline
# numbers go under the val/ names the retired flow trainer (`casmi.e2s.train`) used, so runs compare on one chart, and every
# other numeric field of the read goes under read/ by its path, less what READ_RESTATED names (the gates and
# pre-registered comparisons `kread.summarise` copies out of s1: each is already there).
READ_TAGS = {"sel/sel": "val/sel", "s1/all/own/rr/all": "val/rr", "s1/all/own/rr/e180": "val/rr_e180",
             "s1/all/own/rr/other": "val/rr_other", "s1/all/own/top1/all": "val/top1",
             "s1/all/swap/rr/all": "val/rr_swap", "s1/generated/own/rr/all": "val/rr_vs_generated",
             "nll/mean": "val/nll"}
TRAIN_TAGS = {"nll": "train/nll", "ce": "train/ce", "prior_ce": "train/prior_ce", "train_top1": "train/top1",
              "grad_norm": "train/grad_norm", "prior_grad_norm": "train/prior_grad_norm",
              "logit_absmax": "train/logit_absmax", "alpha": "train/alpha", "lr": "train/lr",
              "grad_cos": "train/grad_cos", "grad_nll": "train/grad_nll", "grad_ce": "train/grad_ce",
              "ms_per_step": "perf/ms_per_step", "loader_wait": "perf/loader_wait", "gpu_idle": "perf/gpu_idle",
              "edge_overflow": "perf/edge_overflow", "hit_overflow": "perf/hit_overflow"}
READ_RESTATED = ("swap_gate", "pass", "vs_ref/dep_all", "vs_ref/dep_generated", "vs_base/dep_generated")


def numeric_leaves(d: dict, prefix: str) -> dict[str, float]:
    """Every int or float leaf of a nested record, keyed by its path under `prefix` (booleans and strings left out)."""
    out = {}
    for k, v in d.items():
        tag = f"{prefix}/{k}"
        if isinstance(v, dict):
            out |= numeric_leaves(v, tag)
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[tag] = float(v)
    return out


def train_scalars(rec: dict) -> dict[str, float]:
    """A log.jsonl record's TensorBoard scalars."""
    return {tag: float(rec[k]) for k, tag in TRAIN_TAGS.items() if k in rec} | {"perf/steps_per_s": 1e3 / rec["ms_per_step"]}


def read_scalars(summ: dict) -> dict[str, float]:
    """A reads.jsonl record's TensorBoard scalars."""
    leaves = numeric_leaves({k: v for k, v in summ.items() if k != "step"}, "read")
    headline = {tag: leaves.pop(f"read/{path}") for path, tag in READ_TAGS.items() if f"read/{path}" in leaves}
    restated = tuple(f"read/{path}/" for path in READ_RESTATED)
    return headline | {tag: v for tag, v in leaves.items() if not f"{tag}/".startswith(restated)}


class Board:
    """The run's TensorBoard writer, rebuilt from its JSONL logs when opened: tb/ always shows exactly what
    log.jsonl and reads.jsonl hold (a resumed run truncates those to its checkpoint first). `sync` adds the records
    appended since (a run whose own code writes no tb/: `tb --follow`)."""

    LOGS = (("log.jsonl", train_scalars), ("reads.jsonl", read_scalars))
    DESCRIPTIONS: dict[str, str] = {}  # tags' descriptions, written with each value (TensorBoard shows them)

    def __init__(self, out: Path, tb: Path | None = None):
        self.out, self.tb, self.writer = out, tb or out / "tb", None
        self.rebuild()

    def rebuild(self) -> None:
        if self.writer is not None:
            self.writer.close()
        shutil.rmtree(self.tb, ignore_errors=True)
        self.writer = SummaryWriter(self.tb)
        self.offsets = dict.fromkeys((name for name, _ in self.LOGS), 0)
        self.sync()

    def sync(self) -> None:
        """Adds every complete record appended to the logs since the last sync; rebuilds if a log was truncated (a
        resume)."""
        paths = [self.out / name for name, _ in self.LOGS]
        if any(p.exists() and p.stat().st_size < self.offsets[p.name] for p in paths):
            return self.rebuild()
        for name, scalars in self.LOGS:
            if not (self.out / name).exists():
                continue
            with open(self.out / name, "rb") as f:
                f.seek(self.offsets[name])
                data = f.read()
            done = data.rfind(b"\n") + 1  # a record still being written waits for the next sync
            for line in data[:done].decode().splitlines():
                self.add(json.loads(line), scalars, flush=False)
            self.offsets[name] += done
        self.writer.flush()

    def add(self, rec: dict, scalars, flush: bool = True) -> None:
        for tag, v in scalars(rec).items():
            self.writer.add_scalar(tag, v, rec["step"], description=self.DESCRIPTIONS.get(tag))
        if flush:
            self.writer.flush()

    def train(self, rec: dict) -> None:
        self.add(rec, train_scalars)

    def read(self, summ: dict) -> None:
        self.add(summ, read_scalars)

    def close(self) -> None:
        self.writer.close()


def truncate_jsonl(path: Path, upto: int) -> None:
    """Drops the records after step `upto` (a resumed run redoes them)."""
    if path.exists():
        keep = [r for r in path.read_text().splitlines() if json.loads(r)["step"] <= upto]
        path.write_text("".join(r + "\n" for r in keep))


def train(cfg: KConfig) -> None:
    from casmi.e2s import kread
    from casmi.forward.score import load_model

    t_start = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t_start:7.0f}s] {m}", flush=True)  # noqa: E731
    assert cfg.arm in ("full", "mle")
    groups, sel, base_dir, mle_dir = Path(cfg.groups), Path(cfg.sel), Path(cfg.base_dir), Path(cfg.mle_dir)
    out = Path(cfg.run_dir or RUNS / cfg.arm)
    if cfg.resume:
        assert (out / "ckpt.pt").exists(), f"nothing to resume in {out}"
    else:
        assert not out.exists(), f"{out} exists: a run directory is opened fresh (or pass --resume)"
    # Everything that can refuse the run is checked before its directory exists.
    device = torch.device("cuda")
    hits = int(json.loads((base_dir / "prepare.json").read_text())["hits"])
    _, tcfg = load_model(Path(cfg.fwd), torch.device("cpu"))
    model_cfg = cfg.model(tcfg.model)
    exclude = cfg.excluded()
    g = Groups.load(held_groups(sel, groups), groups, exclude)
    # The reads index the groups without the exclusion: a read is no training, and reading the same sets as every
    # earlier run keeps their reads pairable (`same_index`).
    g_read = g if exclude is None else Groups.load(held_groups(sel, groups), groups)
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    plan = build_plan(cfg, g, CostTables(store, spectra, groups / "edges.npz"))
    log(f"plan: {json.dumps(plan.info)}; S2 structures dropped from training lists: {g.dropped_s2}; held-out panels' spectra excluded: {g.excluded}, list rows {g.guarded} ({cfg.exclude or 'none'})")
    reader = Reader(cfg, g_read, hits, device)
    index = reader.index()
    same_index(index, base_dir / "index.npz", "base")
    log(f"read shapes {[asdict(sh) for sh in reader.shapes]}; layout {reader.layout}")
    if cfg.arm == "full":
        mle = json.loads((mle_dir / "plan.json").read_text())
        assert mle["nll"]["digest"] == plan.info["nll"]["digest"], "the mle arm saw another NLL stream"
        mle_model = json.loads((mle_dir / "config.json").read_text())["model"]
        assert recorded_model(mle_model, type(model_cfg)) == asdict(model_cfg), \
            "the mle arm is another model: the reference must be this arm's size"
        mle_reads = [json.loads(r) for r in (mle_dir / "reads.jsonl").read_text().splitlines()]
        assert set(cfg.read_steps()) <= {r["step"] for r in mle_reads}, "the mle arm has not read at every step this arm reads"
        # A full read compares S2 against the mle arm's S2 read at the same step.
        assert cfg.full_reads() <= {r["step"] for r in mle_reads if "s2" in r}, \
            "the mle arm has not read S2 at every step this arm reads it (its full_read_every or steps differ)"
        same_index(index, mle_dir / "index.npz", "the mle arm")
    digests = lambda info: (info["nll"]["digest"], info.get("rank", {}).get("digest"))  # noqa: E731
    if cfg.resume:
        saved = json.loads((out / "plan.json").read_text())
        assert digests(saved) == digests(plan.info), "the plan differs from the run's: a resumed run must see its streams"
        schedule = ("steps", "phase_b", "read_every", "full_read_every")
        run_cfg = json.loads((out / "config.json").read_text())
        assert all(run_cfg[k] == getattr(cfg, k) for k in schedule), f"a resumed run keeps its read schedule {schedule}"
        assert recorded_model(run_cfg["model"], type(model_cfg)) == asdict(model_cfg), "a resumed run keeps its model"
    else:
        (out / "reads").mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg) | {"train": {k: getattr(tcfg, k) for k in (
            "lr", "muon_lr", "weight_decay", "muon_wd", "optimizer", "ema_epochs", "warmup_epochs", "min_lr_frac")},
            "model": asdict(model_cfg), "hits": hits}, indent=1) + "\n")
        shapes = {"nll": asdict(plan.nll_shape)} | ({"comb": [asdict(sh) for sh in plan.comb_shapes]} if plan.comb_shapes else {})
        (out / "plan.json").write_text(json.dumps(plan.info | {"shapes": shapes}, indent=1) + "\n")
        np.savez(out / "index.npz", **index)
    base_raw = dict(np.load(base_dir / "read.npz"))

    result: dict = {"status": "running"}
    state = {"alpha_i": 0, "donor_high": 0, "step": 0, "edge_overflow": 0, "hit_overflow": 0}
    progress = [0]  # steps done (the checkpoint's are state["step"])
    reads_log = train_log = board = None
    try:
        torch.manual_seed(cfg.seed)  # the same likelihood model in both arms: the prior is built after it
        net = KNet(model_cfg, cfg.prior_hidden if cfg.arm == "full" else 0).to(device)
        f_opts, prior_opts = net.optimizers(tcfg)
        all_opts = [*f_opts, *prior_opts]
        decay = ema_decay(tcfg, plan.steps_per_epoch)
        emas = [EMA([p for p in net.f.parameters() if p.requires_grad], decay)]
        if net.prior is not None:
            emas.append(EMA([p for p in net.prior.parameters() if p.requires_grad], decay))
        warmup = max(1, round(tcfg.warmup_epochs * plan.steps_per_epoch))
        if cfg.resume:  # before any capture: every tensor a graph reads is loaded in place
            ck = torch.load(out / "ckpt.pt", map_location=device, weights_only=False)
            net.load_state_dict(ck["model"])
            for opt, sd in zip(all_opts, ck["opts"], strict=True):
                opt.load_state_dict(sd)
            for ema, sd in zip(emas, ck["emas"], strict=True):
                ema.load_state_dict(sd)
            state = ck["state"]
            for name in ("log.jsonl", "reads.jsonl"):
                truncate_jsonl(out / name, state["step"])
            log(f"resumed at step {state['step']}")
        progress[0] = state["step"]
        reads_log, train_log = (out / "reads.jsonl").open("a"), (out / "log.jsonl").open("a")
        board = Board(out)
        alpha = torch.tensor(cfg.alphas[state["alpha_i"]], device=device)
        totals = torch.zeros(len(TOTALS), dtype=torch.float64, device=device)  # every step graph adds to it
        graphs: dict[tuple, tuple] = {}
        handle = torch.cuda.graph_pool_handle()  # one pool for every graph: they never run concurrently
        pool = lambda: handle  # noqa: E731

        def step_graph(key: tuple, shape: KShape):
            """The step graph of `shape` (one per shape) and its gradient-cosine graph (shapes with rank units;
            captured at its first use). The prior trains, and its average moves, where the shape has rank units."""
            if key not in graphs:
                batch = StaticBatch(shape, device)
                fwd = compile_static(KLoss(net, shape, hits, cfg.gate_detach), cfg.compile_mode)
                opts = (f_opts, prior_opts if shape.units else [])
                step = KStep(net, fwd, opts, emas if shape.units else emas[:1], batch, plan.nll_per_batch,
                             plan.units_per_batch, alpha, totals, pool)
                diag = GradCosine(net, fwd, batch, plan.nll_per_batch, plan.units_per_batch, pool) if shape.units else None
                graphs[key] = (step, diag)
            return graphs[key]

        def do_read(step: int) -> dict:
            t = time.monotonic()
            with contextlib.ExitStack() as averaged:
                for ema in emas:
                    averaged.enter_context(ema.applied())
                raw, glob = reader(full=step in full_reads)
                ema_weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            np.savez(out / "reads" / f"{step}.npz", **raw)
            mle_raw = dict(np.load(mle_dir / "reads" / f"{step}.npz")) if cfg.arm == "full" else None
            summ = kread.summarise(index, raw, base_raw, cfg.lambdas, mle=mle_raw, glob=glob, tol=cfg.nll_tol)
            summ |= {"step": step, "alpha": float(alpha.item()), "read_seconds": time.monotonic() - t,
                     "train_overflow": {k: state[k] for k in ("edge_overflow", "hit_overflow")}}
            save_atomic({"model": ema_weights, "weights": "ema", "step": step, "config": asdict(cfg),
                         "model_config": asdict(model_cfg)}, out / f"ema_{step}.pt")
            reads_log.write(json.dumps(summ, default=float) + "\n")
            reads_log.flush()
            board.read(json.loads(json.dumps(summ, default=float)))
            log(f"read {step}: " + json.dumps({k: summ.get(k) for k in ("sel", "vs_ref", "nll", "swap_gate", "pass", "probe")},
                                              default=float))
            if cfg.arm == "full" and step < cfg.boundary:
                i = next_alpha(state["alpha_i"], summ["nll"]["guard"], len(cfg.alphas), cfg.nll_tol)
                if i != state["alpha_i"]:
                    log(f"NLL guard gap: alpha {cfg.alphas[state['alpha_i']]} -> {cfg.alphas[i]}")
                    state["alpha_i"] = i
                    alpha.fill_(cfg.alphas[i])
            state["donor_high"] = state["donor_high"] + 1 if summ["swap_gate"]["gain"] > cfg.kill_donor else 0
            state["step"] = step
            # Resumable: live weights, optimisers, averages and the loop's state (the streams are functions of the step).
            save_atomic({"model": net.state_dict(), "opts": [o.state_dict() for o in all_opts],
                         "emas": [e.state_dict() for e in emas], "state": dict(state), "config": asdict(cfg)}, out / "ckpt.pt")
            return summ

        def kill(reason: str, step: int) -> None:
            result.update(status="killed", reason=reason, step=step)
            raise _Killed(reason)

        read_at, full_reads = set(cfg.read_steps()), cfg.full_reads()
        first = state["step"]
        phases = [("A", 0, cfg.boundary, cfg.arm == "full"), ("B", cfg.boundary, cfg.steps, False)]
        for phase, start, stop, with_rank in phases:
            start = max(start, first)
            if start >= stop:
                continue
            shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
            if not hasattr(reader, "bf16"):
                reader.graphs(net, pool)
            collates = [KCollator(store, spectra, sh, g) for sh in shapes]
            loader = Waited(DataLoader(StepBatches(plan, collates, start, stop, with_rank),
                                       batch_size=None, num_workers=cfg.workers, pin_memory=True,
                                       prefetch_factor=4 if cfg.workers else None))
            # GPU busy time per log window, from events around each step's work. The host's wait on the loader is
            # reported too, but it is not the GPU's loss: graph replays are asynchronous, so the host waits while
            # queued steps still run.
            marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for _ in range(cfg.log_every)]
            t_log, waits, expect, n_marked = time.monotonic(), [], start, 0
            for step, b, batch in loader:
                assert step == expect, f"step {step} arrived where {expect} was due"
                expect += 1
                graph, diag = step_graph(("comb", b) if with_rank else ("nll",), shapes[b])
                set_lr_scale(all_opts, lr_at(step, cfg.steps, warmup, tcfg) / tcfg.lr)
                cos = None
                if n_marked < len(marks):
                    marks[n_marked][0].record()
                if diag is not None and step % cfg.diag_every == 0:
                    diag(batch["buf"])
                    cos = diag.cos.tolist()
                graph(batch["buf"])
                if n_marked < len(marks):
                    marks[n_marked][1].record()
                    n_marked += 1
                progress[0] = step + 1
                if (step + 1) % cfg.log_every == 0 or step + 1 == stop or cos is not None:
                    tot = dict(zip(TOTALS, totals.tolist(), strict=True))  # synchronises
                    totals.zero_()
                    wall, wait = time.monotonic() - t_log, loader.take()
                    t_log = time.monotonic()
                    busy = sum(a.elapsed_time(e) for a, e in marks[:n_marked]) / 1e3
                    idle = max(wall - busy, 0.0)
                    n_marked = 0
                    if step + 1 - start > cfg.log_every:  # a loader's first window is its startup (workers, cold pages)
                        waits.append((step, idle, wall))
                    for k in ("edge_overflow", "hit_overflow"):
                        state[k] += int(tot[k])
                    n, units = max(tot["steps"], 1), max(tot["units"], 1)
                    rec = {"step": step + 1, "phase": phase, "lr": lr_at(step, cfg.steps, warmup, tcfg),
                           "alpha": float(alpha.item()) if with_rank else 0.0, "nll": tot["nll"] / max(tot["n_nll"], 1),
                           "ce": tot["ce"] / units, "prior_ce": tot["prior_ce"] / units, "train_top1": tot["top1"] / units,
                           "grad_norm": tot["grad_norm"] / n, "prior_grad_norm": tot["prior_grad_norm"] / n,
                           "logit_absmax": tot["logit_absmax"], "steps": tot["steps"],
                           "ms_per_step": 1e3 * wall / n, "loader_wait": wait / max(wall, 1e-9), "gpu_idle": idle / max(wall, 1e-9),
                           "edge_overflow": tot["edge_overflow"], "hit_overflow": tot["hit_overflow"]}
                    if cos is not None:
                        rec |= dict(zip(("grad_cos", "grad_nll", "grad_ce"), cos, strict=True))
                    train_log.write(json.dumps(rec) + "\n")
                    train_log.flush()
                    board.train(rec)
                    if tot["edge_overflow"] or tot["hit_overflow"]:
                        kill("overflow", step + 1)
                    if tot["nonfinite"]:
                        kill("non-finite loss or gradient", step + 1)
                    recent = [(w, t) for s_, w, t in waits if s_ > step - cfg.kill_wait_steps]
                    if step - start >= cfg.kill_wait_steps and sum(w for w, _ in recent) > cfg.kill_wait * sum(t for _, t in recent):
                        kill("GPU idle", step + 1)
                if step + 1 in read_at:
                    summ = do_read(step + 1)
                    t_log = time.monotonic()
                    loader.take()
                    if step + 1 >= cfg.kill_nll_after * cfg.steps and summ["nll"]["base"]["excess"] > cfg.kill_nll:
                        kill("NLL over base + kill_nll", step + 1)
                    if cfg.arm == "full" and state["donor_high"] >= 2:
                        kill("donor gain over kill_donor at two consecutive reads", step + 1)
            assert expect == stop, f"phase {phase} ended at step {expect}, not {stop}"
            del loader
        result.update(status="done", step=cfg.steps)
    except _Killed:
        pass
    except BaseException as e:  # a crash still leaves its status
        import traceback

        result.update(status="crashed", error=repr(e), traceback=traceback.format_exc(), step=progress[0])
        raise
    finally:
        result["checkpoint_step"] = state["step"]
        result["seconds"] = time.monotonic() - t_start
        result["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        for f in (reads_log, train_log, board):
            if f is not None:
                f.close()
    log(json.dumps(result))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prepare", "train", "plan", "tb"))
    ap.add_argument("--follow", type=float, default=0.0, help="tb: seconds between syncs of a live run (0: once)")
    for f, v in asdict(KConfig()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{f.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, tuple):
            ap.add_argument(f"--{f.replace('_', '-')}", type=lambda s: tuple(float(x) for x in s.split(",")), default=v)
        else:
            ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()
    cfg = KConfig(**{f: getattr(args, f) for f in asdict(KConfig())})
    use_expandable_segments()  # the process's allocator and device schedule, before CUDA starts
    use_blocking_sync()
    if args.stage == "prepare":
        prepare(cfg)
    elif args.stage == "train":
        train(cfg)
    elif args.stage == "tb":  # rebuild a run's tb/ from its JSONL logs (runs from before the writer existed)
        board = Board(Path(cfg.run_dir))
        try:
            while args.follow:  # and keep adding what a live run without its own writer appends (until killed)
                time.sleep(args.follow)
                board.sync()
        finally:
            board.close()
    else:  # the plan alone (CPU): sizes for the predictions
        groups = Path(cfg.groups)
        g = Groups.load(held_groups(Path(cfg.sel), groups), groups, cfg.excluded())
        store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
        edges = groups / "edges.npz"
        plan = build_plan(cfg, g, CostTables(store, spectra, edges if edges.exists() else None))
        print(json.dumps(plan.info | {"dropped_s2_rows": g.dropped_s2, "edges_counted": edges.exists(),
                                      "nll_shape": asdict(plan.nll_shape)} |
                         ({"comb_shapes": [asdict(sh) for sh in plan.comb_shapes]} if plan.comb_shapes else {}), indent=1))


if __name__ == "__main__":
    main()
