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
against the mle arm's). A phase-A step of the full arm is one batch of both streams in one static shape; every
other step is an NLL batch alone in its own shape.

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
`diag_every` steps. Reads (`Reader`) run the EMA weights through captured graphs of one eval shape, bf16 and, on S1's
own lists, fp32. No graph keeps persistent state in its pool (parameters, optimiser state, EMA, totals and the
schedule's tensors are all allocated outside capture), so the graphs share one pool and never run concurrently.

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
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi.checkpoint import save_atomic
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.gpumatch import RaggedModel, count_edges
from casmi.e2s.kpack import (
    COSTS,
    INST_COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    _first_fit,
    first_unique,
    fit_caps,
    pack_instances,
    ranges,
    within,
)
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardModel, mixture_likelihood, scatter_lse
from casmi.forward.train import hidden_matrices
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

ROOT = Path(__file__).resolve().parents[3]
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
    read_every: int = 1500
    diag_every: int = 200
    log_every: int = 100
    shape_quantile: float = 0.99
    row_len: int = 256
    chunk_len: int = 256
    count_hits: int = 16
    workers: int = 6
    seed: int = 0
    compile_mode: str = "default"
    lambdas: tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    # Kill lines (the run stops, result.json names the line).
    kill_wait: float = 0.20  # loader wait share over `kill_wait_steps`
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

    @property
    def boundary(self) -> int:
        """The first phase-B step."""
        return round(self.steps * (1 - self.phase_b))

    def read_steps(self) -> list[int]:
        return sorted({*range(self.read_every, self.steps, self.read_every), self.boundary, self.steps})


# ---------------------------------------------------------------------------------------------------------- data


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

    @classmethod
    def load(cls, held_groups: np.ndarray, groups: Path = GROUPS) -> Groups:
        """kgroups' members and lists, with S2's truths taken out of every training list: S2's structures are seen
        by no arm, not even as rivals. A row is S2's by key, or by store row (a drawn form without a key can be the
        very record of an S2 member's database form)."""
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
        spec = m["spectra"]
        group = m["group"].to_numpy()
        return cls(mol_id=m["mol_id"].to_numpy(), row=m["row"].to_numpy(), list_row=m["list_row"].to_numpy(), group=group,
                   is_r=(m["split"] == "R").to_numpy(), held=np.isin(group, held_groups), e180=m["e180"].to_numpy(),
                   spec_off=np.r_[0, np.cumsum(spec.list.len().to_numpy())].astype(np.int64),
                   spec=spec.explode(empty_as_null=False).to_numpy().astype(np.int64), truth_pos=m["pos"].fill_null(-1).to_numpy().astype(np.int64),
                   g_off=g_off, l_row=c["row"].to_numpy(), l_kind=c["kind"].to_numpy().astype(np.int64),
                   l_owner=c["owner"].to_numpy(), l_drawn=c["drawn"].to_numpy(), dropped_s2=dropped)

    def list_len(self, groups: np.ndarray) -> np.ndarray:
        return self.g_off[groups + 1] - self.g_off[groups]


def held_groups(sel: Path = SEL, groups: Path = GROUPS) -> np.ndarray:
    """S2's list groups: ksel's, or (before ksel is built: the plan stage) the same draw replayed."""
    if (sel / "s2.parquet").exists():
        return np.unique(pl.read_parquet(sel / "s2.parquet", columns=["group"])["group"].to_numpy())
    from casmi.e2s.ksel import SelConfig, draw_held

    sc = SelConfig()
    list_groups = np.unique(pl.read_parquet(groups / "cands.parquet", columns=["group"])["group"].to_numpy())
    return draw_held(np.random.default_rng(sc.seed), list_groups, sc.heldout)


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
        self.keys = self.edges = None  # without counted edges (a sizing plan before prepare): edges cost 0
        if edges is not None:
            z = np.load(edges)
            self.keys, self.edges = z["keys"], z["edges"]

    def inst(self, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray:
        assert self.kept[i_spec].all(), "a spectrum the packed spectra did not keep"
        if self.keys is None:
            edges = np.zeros(len(i_mol), np.int64)
        else:
            key = (i_mol.astype(np.int64) << 32) | i_spec
            pos = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
            assert (self.keys[pos] == key).all(), "an instance without a counted edge total: rerun prepare"
            edges = self.edges[pos].astype(np.int64)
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


def pack_items(ct: CostTables, i_mol, i_spec, item_off, item_cost, limits, rows=0, row_len=0):
    return _pack_items(item_off, i_mol, i_spec, ct.inst(i_mol, i_spec), ct.mol, ct.spec, item_cost,
                       np.asarray(limits, np.int64), COSTS.index("tokens"), rows, row_len)


def stream_caps(ct: CostTables, parts: list[tuple], budget: int, quantile: float) -> np.ndarray:
    """Capacities (`COSTS` then item dimensions) for batches of `budget` pairs of these items (parts: (i_mol, i_spec,
    item_off, item_cost)): `fit_caps` over the pair-budgeted packing, at least the largest single item."""
    totals, single = [], []
    for i_mol, i_spec, item_off, item_cost in parts:
        D = len(COSTS) + item_cost.shape[1]
        lim = np.full(D, np.iinfo(np.int64).max // 4)
        lim[COSTS.index("pairs")] = budget
        totals.append(pack_items(ct, i_mol, i_spec, item_off, item_cost, lim)[1])
        single.append(pack_items(ct, i_mol, i_spec, item_off, item_cost, np.zeros(D, np.int64))[1].max(0))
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
    """The token rows and fragment chunks `RaggedCollator` needs for each step b: NLL batch b's molecules, then rank
    batch b's (each unit's list rows in list order), distinct molecules placed first-fit in order of first
    appearance. Returns the largest over steps, or (-1, -1) if a step needs more than `max_rows`."""
    seen = np.full(len(atoms), -1, np.int64)
    free = np.empty(max_rows, np.int64)
    tot = np.empty(max_rows, np.int64)
    need_rows, need_chunks = 0, 0
    for b in range(len(n_end)):
        free[:] = row_len
        tot[:] = 0
        used = 0
        for i in range(n_end[b - 1] if b else 0, n_end[b]):
            r = _place(n_item[i], b, seen, free, tot, atoms, frags)
            if r == -1:
                return -1, -1
            used = max(used, r + 1)
        for u in range(r_end[b - 1] if b else 0, r_end[b]):
            grp = unit_group[r_unit[u]]
            for c in range(g_off[grp], g_off[grp + 1]):
                r = _place(l_row[c], b, seen, free, tot, atoms, frags)
                if r == -1:
                    return -1, -1
                used = max(used, r + 1)
        chunks = 0
        for r in range(used):
            chunks += -(-tot[r] // chunk_len)
        need_rows = max(need_rows, used)
        need_chunks = max(need_chunks, chunks)
    return need_rows, need_chunks


@dataclass
class Plan:
    nll: Stream
    rank: Stream | None
    nll_shape: KShape
    comb_shape: KShape | None
    steps_per_epoch: int
    nll_per_batch: float
    units_per_batch: float
    info: dict = field(default_factory=dict)


def rank_units(g: Groups, ct: CostTables, cfg: KConfig) -> tuple[np.ndarray, np.ndarray]:
    """R members of training list groups, and how many spectra each unit takes: at most `spectra_per_mol`, fewer
    where its list's fragments times its spectra would exceed `rank_pairs`."""
    units = np.flatnonzero(g.is_r & ~g.held & (g.truth_pos >= 0))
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
    pool_a = np.flatnonzero(~g.held & ~g.is_r)
    pool_b = np.flatnonzero(~g.held)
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
        return Stream(np.concatenate(items), np.r_[0, np.concatenate(offs)].astype(np.int64), np.concatenate(specs),
                      np.asarray(ends, np.int64)), e

    lim_n = nll_shape.limits()
    a_stream, a_epochs = packed(lambda e: nll_epoch(pool_a, 0, e), nll_parts, lim_n, nll_shape.rows, cfg.boundary)
    b_stream, b_epochs = packed(lambda e: nll_epoch(pool_b, 1, e), nll_parts, lim_n, nll_shape.rows, cfg.steps - cfg.boundary)
    nll = Stream(np.r_[a_stream.item, b_stream.item], np.r_[a_stream.spec_off, b_stream.spec_off[1:] + a_stream.spec_off[-1]],
                 np.r_[a_stream.spec, b_stream.spec], np.r_[a_stream.ends, b_stream.ends + len(a_stream.item)])
    first_epoch = len(nll_epoch(pool_a, 0, 0)[0])
    steps_per_epoch = int(np.searchsorted(a_stream.ends, first_epoch) + 1)
    n_inst = np.diff(np.r_[0, nll.spec_off[nll.ends]])
    info = {"nll": {"members_a": len(pool_a), "members_b": len(pool_b), "epochs_a": a_epochs, "epochs_b": b_epochs,
                    "steps_per_epoch_a": steps_per_epoch, "instances_per_batch": float(n_inst.mean()),
                    "caps": caps_dict(nll_caps), "digest": nll.digest()}}
    rank = comb = None
    units_per_batch = 0.0
    if cfg.arm == "full":
        r0 = rank_epoch(0)
        r_caps = stream_caps(ct, [rank_parts(*r0)], cfg.rank_pairs, cfg.shape_quantile)
        r_shape = KShape.from_caps(caps_dict(r_caps), cfg.row_len, cfg.chunk_len, units=int(r_caps[-1]), cands=cfg.cands)
        rank, r_epochs = packed(rank_epoch, rank_parts, r_shape.unit_limits(), r_shape.rows, cfg.boundary)
        both = caps_dict(nll_shape.limits() + r_shape.limits())
        comb = KShape.from_caps(both, cfg.row_len, cfg.chunk_len, units=r_shape.units, cands=cfg.cands)
        rows, chunks = _combined_layout(nll.ends[: cfg.boundary], nll.item, rank.ends, rank.item, g.group, g.g_off, g.l_row,
                                        ct.atoms, ct.frags, cfg.row_len, cfg.chunk_len, comb.rows + 64)
        assert rows > 0, "a combined step needs more token rows than allowed"
        comb = replace(comb, rows=rows, chunks=chunks, atoms=rows * cfg.row_len)
        units_per_batch = float(np.diff(np.r_[0, rank.ends]).mean())
        info["rank"] = {"units": len(units), "spectra_per_unit": float(k_rank.mean()), "capped_units": int((k_rank < np.minimum(
            cfg.spectra_per_mol, np.diff(g.spec_off)[units])).sum()), "epochs": r_epochs, "units_per_batch": units_per_batch,
            "caps": caps_dict(r_caps) | {UNITS: int(r_caps[-1])}, "digest": rank.digest()}
    info["seconds"] = time.monotonic() - t0
    return Plan(nll, rank, nll_shape, comb, steps_per_epoch, float(n_inst.mean()), units_per_batch, info)


class KCollator:
    """A step's NLL batch and (phase A of the full arm) rank batch -> one `KShape` buffer."""

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: KShape, g: Groups):
        self.base = RaggedCollator(store, spectra, shape)
        self.shape, self.g = shape, g
        self.nbytes = self.base.nbytes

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
        v = sh.views(res["buf"].numpy())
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
        _, im = first_unique(i_mol)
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
    which the DataLoader, reading its workers in turn from worker 0, then yields in order."""

    def __init__(self, plan: Plan, collate: KCollator, start: int, stop: int, with_rank: bool):
        self.plan, self.collate, self.start, self.stop, self.with_rank = plan, collate, start, stop, with_rank

    def __iter__(self):
        info = get_worker_info()
        for s in range(self.start, self.stop):
            if info is None or (s - self.start) % info.num_workers == info.id:
                rank = self.plan.rank.batch(s) if self.with_rank else None
                yield s, self.collate(self.plan.nll.batch(s), rank)


# --------------------------------------------------------------------------------------------------------- model


class KForward(ForwardModel):
    """`ForwardModel` that also returns its molecule states (the prior head's and the probes' input). `parts` is
    `ForwardModel._forward_tensor`'s body with `glob` kept; `tests/test_e2s_ktrain.py` asserts the outputs equal."""

    def parts(self, batch: dict[str, torch.Tensor], gate_detach: torch.Tensor | None = None
              ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """`gate_detach` (per spectrum instance, bool): instances whose noise gate reads their molecule's state
        detached (the state's other uses, and the same molecule's other instances, keep its gradient)."""
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        frag, glob = self.fragment_states(batch)
        with torch.autocast(frag.device.type, enabled=False):
            cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                             batch["precursor_mz"])
            gamma, beta = self.film(cond).chunk(2, -1)
        pair_spec = batch["row_spec"][batch["pair_row"]]
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            projected = self.fragment_context(projected, batch, glob)
        h = projected[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = self.item_hidden(h)
        with torch.autocast(h.device.type, enabled=False):
            raw_logits = self.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        assert self.pair_lse_backend == "scatter"
        row_logits = scatter_lse(logits, batch["pair_row"], batch["row_spec"].shape[0])
        if gate_detach is None:
            t = self.noise_logits(batch, glob, cond)
        else:  # states [live; detached], each instance indexing the copy it reads
            mol = batch["spec_mol"] + gate_detach.long() * glob.shape[0]
            t = self.noise_logits(batch | {"spec_mol": mol}, torch.cat([glob, glob.detach()]), cond)
        out = mixture_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs,
                                 per_peak=self.per_peak_noise)
        return out | {"logit_absmax": raw_logits.detach().abs().amax()}, glob

    def _forward_tensor(self, batch):
        return self.parts(batch)[0]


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
        f = make_optimizers(self.f, hidden_matrices(self.f), tcfg)
        if self.prior is None:
            return f, []
        prior = [torch.optim.AdamW(param_groups(list(self.prior.parameters()), self.prior, tcfg.weight_decay), lr=tcfg.lr,
                                   betas=(0.9, 0.98), fused=True, capturable=True)]
        device_lrs(prior)
        return f, prior


class KLoss(RaggedModel):
    """The training step's forward on a `KShape` batch: NLL over the likelihood's instances and, with units, each
    unit's CE over its list on raw u and the prior's CE (module docstring). Sums, not means: the step normalises."""

    def __init__(self, net: KNet, shape: KShape, hits: int, gate_detach: bool = False):
        super().__init__(net.f, shape, hits)
        self.prior, self.gate_detach = net.prior, gate_detach and bool(shape.units)

    def _forward_tensor(self, v):
        b, info = self.expanded(v)
        valid = b["spec_valid"]
        # The rank instances' gates read their molecules' states detached: the CE's path into the gate stops there.
        detach = valid & (v["i_nll"] == 0) if self.gate_detach else None
        out, glob = self.model.parts(b, detach)
        spec_ll = out["spec_ll"].float()
        res = {"logit_absmax": out["logit_absmax"], **info}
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
        b, info = self.expanded(v)
        out, glob = self.model.parts(b)
        g = glob.float()
        prior = self.prior(g) if self.prior is not None else torch.zeros(g.shape[0], device=g.device)
        return {"spec_ll": out["spec_ll"].float(), "gate": out["noise_gate"].float(), "glob": g, "prior": prior, **info}


TOTALS = ("nll", "n_nll", "ce", "prior_ce", "units", "top1", "edge_overflow", "hit_overflow", "nonfinite", "grad_norm",
          "prior_grad_norm", "steps", "logit_absmax")


class KStep(GraphedStep):
    """One optimisation step (forward, backward, clipping, optimisers, EMAs) as a CUDA graph; `totals` (`TOTALS`)
    accumulate on the device until the caller reads and zeroes them. `alpha` is a device tensor (no recapture).
    `opts` = (the likelihood model's, the prior's): the prior's step only where the batch has rank units (its
    gradient is clipped on its own: the prior head's loss is not the likelihood's). `emas`: the averages this step
    updates (the prior's, too, only where it steps: its average is over its own training steps)."""

    def __init__(self, net: KNet, fwd, opts: tuple[list, list], emas: list[EMA], batch: StaticBatch, nll_per: float,
                 units_per: float, alpha: torch.Tensor, pool=lambda: None, max_grad_norm: float = 1.0, warmup: int = 3):
        super().__init__(batch, warmup, pool)
        self.fwd, self.emas, self.alpha = fwd, emas, alpha
        self.f_opts, self.prior_opts = opts
        self.opts = [*self.f_opts, *self.prior_opts]
        self.params = [p for p in net.f.parameters() if p.requires_grad]
        self.prior_params = [p for p in net.prior.parameters() if p.requires_grad] if self.prior_opts else []
        self.nll_per, self.units_per, self.max_grad_norm = nll_per, max(units_per, 1.0), max_grad_norm
        self.totals = torch.zeros(len(TOTALS), dtype=torch.float64, device=alpha.device)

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
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(self.batch.views)
        g1 = torch.autograd.grad(out["nll"] / self.nll_per, self.params, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(out["ce"] / self.units_per, self.params, allow_unused=True)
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


def s1_terms(lists: pl.DataFrame, queries: pl.DataFrame, reads: int) -> pl.DataFrame:
    """(cell, read, row, spectrum) of every S1 term: read 0 the query's own spectra, read 1 + d donor d's. Donor
    reads leave out the window's rows: no rival set of a swap read holds them (`casmi.e2s.kread.S1.swap`)."""
    qrs = []
    for q, own, donors in queries.select("q", "own", "donors").iter_rows():
        qrs += [(q, 0, s) for s in own]
        qrs += [(q, 1 + d, s) for d, don in enumerate(donors) for s in don["spectra"] if s >= 0]
    qrs = pl.DataFrame(qrs, schema={"q": pl.UInt32, "read": pl.Int64, "spectrum": pl.Int64}, orient="row")
    cells = lists.with_row_index("cell").select("cell", "q", "row", "kind")
    t = cells.join(qrs, on="q").filter((pl.col("read") == 0) | (pl.col("kind") != "window"))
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
    """One store's read instances: unique (row, spectrum) keys sorted by row, then spectrum (a molecule's spectra
    share its encoding), packed under the eval shape."""

    def __init__(self, name: str, store: PackedStore, spectra: PackedSpectra, keys: np.ndarray, ct: CostTables | None):
        self.name, self.store, self.spectra = name, store, spectra
        self.keys = np.unique(keys)
        self.i_mol, self.i_spec = (self.keys >> 32), (self.keys & 0xFFFFFFFF)
        self.costs = None if ct is None else Costs.of(store, spectra, self.i_mol, self.i_spec, ct.inst(self.i_mol, self.i_spec)[:, -1])
        self.ends = None

    def index(self, rows, spectra) -> np.ndarray:
        k = keys_of(rows, spectra)
        pos = np.searchsorted(self.keys, k)
        assert (self.keys[np.minimum(pos, len(self.keys) - 1)] == k).all()
        return pos


class ReadBatches(IterableDataset):
    """Batches (starts, ends) of a read set, round-robin over workers; each with its distinct molecules (store rows,
    in the collator's order)."""

    def __init__(self, rs: ReadSet, collate: RaggedCollator, starts: np.ndarray, ends: np.ndarray):
        self.rs, self.collate, self.starts, self.ends = rs, collate, starts, ends

    def __iter__(self):
        info = get_worker_info()
        for b, (a, e) in enumerate(zip(self.starts, self.ends, strict=True)):
            if info is None or b % info.num_workers == info.id:
                mols, _ = first_unique(self.rs.i_mol[a:e])
                yield a, e, mols, self.collate(self.rs.i_mol[a:e], self.rs.i_spec[a:e])["buf"]


class Reader:
    """S1 (own and donor reads, ksel's store), S2 and the memorisation sample (kgroups' store) through one eval shape;
    S1's own instances again in fp32. `__call__` returns the raw read (`casmi.e2s.kread`) and the probe rows' states."""

    def __init__(self, cfg: KConfig, g: Groups, hits: int, device, with_counts: bool = True):
        self.cfg, self.g, self.hits, self.device = cfg, g, hits, device
        groups, sel = Path(cfg.groups), Path(cfg.sel)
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
        ct_kg = CostTables(kg_store, kg_spec, groups / "edges.npz" if with_counts else None)
        ct_s1 = CostTables(s1_store, s1_spec, sel / "edges.npz" if with_counts else None)
        t = self.terms
        kg_keys = np.r_[keys_of(self.s2_terms["row"], self.s2_terms["spectrum"]),
                        keys_of(self.memo_terms["row"], self.memo_terms["spectrum"])]
        self.sets = {"s1": ReadSet("s1", s1_store, s1_spec, keys_of(t["row"], t["spectrum"]), ct_s1 if with_counts else None),
                     "kg": ReadSet("kg", kg_store, kg_spec, kg_keys, ct_kg if with_counts else None)}
        if not with_counts:
            return
        caps = np.maximum.reduce([fit_caps(rs.costs.pack(_unlimited(cfg.eval_pairs))[1],
                                           np.r_[rs.costs.mol.max(0), rs.costs.spec.max(0), rs.costs.inst.max(0)],
                                           COSTS.index("pairs"), cfg.eval_pairs, cfg.shape_quantile)
                                  for rs in self.sets.values()])
        self.shape = KShape.from_caps(caps_dict(caps), cfg.row_len, cfg.chunk_len)
        for rs in self.sets.values():
            rs.ends = pack_instances(rs.costs, self.shape)
        # S1's own instances (read 0), for the fp32 agreement read: the batches holding any.
        s1 = self.sets["s1"]
        own_t = t.filter(pl.col("read") == 0)
        self.own = np.zeros(len(s1.keys), bool)
        self.own[s1.index(own_t["row"], own_t["spectrum"])] = True
        starts = np.r_[0, s1.ends[:-1]]
        self.own_batches = np.flatnonzero(np.add.reduceat(self.own, starts) > 0)

    def graphs(self, net: KNet, pool) -> None:
        """The bf16 and fp32 read graphs (one static batch; their pool `pool`)."""
        batch = StaticBatch(self.shape, self.device)
        self.bf16 = GraphedForward(*self._compiled(net), batch, torch.bfloat16, pool=pool)
        self.fp32 = GraphedForward(*self._compiled(net), batch, torch.float32, pool=pool)
        self.collate = {k: RaggedCollator(rs.store, rs.spectra, self.shape) for k, rs in self.sets.items()}

    def _compiled(self, net: KNet):
        read = KRead(net, self.shape, self.hits)
        return read, compile_static(read, self.cfg.compile_mode)

    def _run(self, name: str, fwd: GraphedForward, batches: np.ndarray | None = None, glob_rows: np.ndarray | None = None):
        """Per key of read set `name` its log-likelihood (NaN outside `batches`, default all); per store row its prior
        score and, for `glob_rows`, its state; and the overflow count."""
        rs = self.sets[name]
        starts, ends = np.r_[0, rs.ends[:-1]], rs.ends
        if batches is not None:
            starts, ends = starts[batches], ends[batches]
        ll = np.full(len(rs.keys), np.nan, np.float32)
        gate = np.full(len(rs.keys), np.nan, np.float32)
        prior, glob, over = {}, {}, 0
        loader = DataLoader(ReadBatches(rs, self.collate[name], starts, ends), batch_size=None,
                            num_workers=self.cfg.workers, pin_memory=True, prefetch_factor=4)
        for a, e, mols, buf in loader:
            out = fwd(buf)
            ll[a:e] = out["spec_ll"][: e - a].cpu().numpy()
            gate[a:e] = out["gate"][: e - a].cpu().numpy()
            prior.update(zip(mols.tolist(), out["prior"][: len(mols)].cpu().tolist(), strict=True))
            if glob_rows is not None:
                want = np.flatnonzero(np.isin(mols, glob_rows))
                if len(want):
                    states = out["glob"][torch.from_numpy(want).to(self.device)].cpu().numpy()
                    glob.update(zip(mols[want].tolist(), states, strict=True))
            over += int(out["edge_overflow"]) + int(out["hit_overflow"])
        return ll, gate, prior, glob, over

    @torch.no_grad()
    def __call__(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The raw read (`casmi.e2s.kread`), and the states of `probe_rows` (kept out of the saved read: 256 floats
        a row)."""
        t0 = time.monotonic()
        ll1, gate1, prior1, _, over1 = self._run("s1", self.bf16)
        llk, gatek, priork, globk, overk = self._run("kg", self.bf16, glob_rows=self.probe_rows)
        t1 = time.monotonic()
        ll32, _, _, _, over32 = self._run("s1", self.fp32, self.own_batches)
        t2 = time.monotonic()
        s1, kg = self.sets["s1"], self.sets["kg"]
        t = self.terms
        cells, R = self.lists.height, self.n_reads
        idx = s1.index(t["row"], t["spectrum"])
        flat = t["cell"].to_numpy() * R + t["read"].to_numpy()
        n = np.bincount(flat, minlength=cells * R)
        u = np.where(n > 0, np.bincount(flat, weights=ll1[idx], minlength=cells * R), np.nan).reshape(cells, R)
        own = t["read"].to_numpy() == 0
        u32 = np.bincount(flat[own] // R, weights=ll32[idx[own]], minlength=cells)
        n_own = np.bincount(flat[own] // R, minlength=cells)
        gate_own = np.bincount(flat[own] // R, weights=gate1[idx[own]], minlength=cells) / np.maximum(n_own, 1)
        is_true = self.lists["is_true"].to_numpy()[t["cell"].to_numpy()]
        truth_own = own & is_true  # the NLL guard's spectra, in term order (the same every read)
        res = {"s1_u": u.astype(np.float32), "s1_u32": u32.astype(np.float32), "s1_gate": gate_own.astype(np.float32),
               "s1_prior": np.array([prior1[r] for r in self.lists["row"].to_list()], np.float32),
               "nll": -ll1[idx[truth_own]], "nll32": -ll32[idx[truth_own]],
               "ll_absdiff_max": np.float32(np.max(np.abs(ll32[self.own] - ll1[self.own]))),
               "overflow": np.int64(over1 + overk + over32), "seconds": np.array([t1 - t0, t2 - t1])}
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


class CountBatches(IterableDataset):
    def __init__(self, i_mol, i_spec, ends, collate):
        self.i_mol, self.i_spec, self.ends, self.collate = i_mol, i_spec, ends, collate

    def __iter__(self):
        info = get_worker_info()
        for b, (a, e) in enumerate(zip(np.r_[0, self.ends[:-1]], self.ends, strict=True)):
            if info is None or b % info.num_workers == info.id:
                yield a, e, self.collate(self.i_mol[a:e], self.i_spec[a:e])["buf"]


def count_universe(store: PackedStore, spectra: PackedSpectra, keys: np.ndarray, cfg: KConfig, out: Path, log) -> dict:
    """Every (row, spectrum) of `keys` (unique, sorted): its edges at `count_hits` window rows, on the GPU in one
    eager pass (a measurement made once and stored, as `casmi.e2s.kpack` counts); raises if a window is wider."""
    i_mol, i_spec = keys >> 32, keys & 0xFFFFFFFF
    costs = Costs.of(store, spectra, i_mol, i_spec)
    shape = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    ends = pack_instances(costs, shape)
    edges = np.zeros(len(keys), np.int32)
    widest = 0
    t0 = time.monotonic()
    loader = DataLoader(CountBatches(i_mol, i_spec, ends, RaggedCollator(store, spectra, shape)), batch_size=None,
                        num_workers=cfg.workers, pin_memory=True, prefetch_factor=4)
    with torch.no_grad():
        for b, (a, e, buf) in enumerate(loader):
            n, w = count_edges(shape.views(buf.cuda(non_blocking=True)), shape, cfg.count_hits)
            edges[a:e] = n[: e - a].cpu().numpy()
            widest = max(widest, int(w))
            if b % 500 == 0:
                log(f"  {out.name}: batch {b}/{len(ends)}")
    assert widest <= cfg.count_hits, f"a window of {widest} rows: count with more hits"
    np.savez(out, keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(cfg.count_hits))
    pairs = int(costs.inst[:, INST_COSTS.index("pairs")].sum())
    return {"instances": len(keys), "pairs": pairs, "batches": len(ends), "widest": widest, "seconds": time.monotonic() - t0,
            "edges": {"mean": float(edges.mean()), "p99": float(np.percentile(edges, 99)), "max": int(edges.max())}}


def kgroups_universe(g: Groups, reader: Reader, cfg: KConfig) -> np.ndarray:
    """Every (row, spectrum) any arm or read may score on kgroups' store: each member's database row against all its
    spectra (the likelihood), each rank unit's list against all its spectra (any epoch's choice), and the reads."""
    n = np.diff(g.spec_off)
    keys = [keys_of(np.repeat(g.row, n), g.spec)]
    units = np.flatnonzero(g.is_r & ~g.held & (g.truth_pos >= 0))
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
    reader.graphs(net, lambda: None)
    base.mkdir(parents=True, exist_ok=True)
    index = reader.index()
    np.savez(base / "index.npz", **index)
    raw, glob = reader()
    np.savez(base / "read.npz", **raw)
    from casmi.e2s import kread

    res["base"] = kread.summarise(index, raw, raw, cfg.lambdas, glob=glob, tol=cfg.nll_tol)
    res["hits"] = hits
    res["read_shape"] = asdict(reader.shape)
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
    g = Groups.load(held_groups(sel, groups), groups)
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    plan = build_plan(cfg, g, CostTables(store, spectra, groups / "edges.npz"))
    log(f"plan: {json.dumps(plan.info)}; S2 structures dropped from training lists: {g.dropped_s2}")
    reader = Reader(cfg, g, hits, device)
    index = reader.index()
    same_index(index, base_dir / "index.npz", "base")
    log(f"read shape {asdict(reader.shape)}")
    if cfg.arm == "full":
        mle = json.loads((mle_dir / "plan.json").read_text())
        assert mle["nll"]["digest"] == plan.info["nll"]["digest"], "the mle arm saw another NLL stream"
        mle_steps = {json.loads(r)["step"] for r in (mle_dir / "reads.jsonl").read_text().splitlines()}
        assert set(cfg.read_steps()) <= mle_steps, "the mle arm has not read at every step this arm reads"
        same_index(index, mle_dir / "index.npz", "the mle arm")
    digests = lambda info: (info["nll"]["digest"], info.get("rank", {}).get("digest"))  # noqa: E731
    if cfg.resume:
        saved = json.loads((out / "plan.json").read_text())
        assert digests(saved) == digests(plan.info), "the plan differs from the run's: a resumed run must see its streams"
    else:
        (out / "reads").mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg) | {"train": {k: getattr(tcfg, k) for k in (
            "lr", "muon_lr", "weight_decay", "muon_wd", "optimizer", "ema_epochs", "warmup_epochs", "min_lr_frac")},
            "model": asdict(tcfg.model), "hits": hits}, indent=1) + "\n")
        shapes = {"nll": asdict(plan.nll_shape)} | ({"comb": asdict(plan.comb_shape)} if plan.comb_shape else {})
        (out / "plan.json").write_text(json.dumps(plan.info | {"shapes": shapes}, indent=1) + "\n")
        np.savez(out / "index.npz", **index)
    base_raw = dict(np.load(base_dir / "read.npz"))

    result: dict = {"status": "running"}
    state = {"alpha_i": 0, "donor_high": 0, "step": 0, "edge_overflow": 0, "hit_overflow": 0}
    progress = [0]  # steps done (the checkpoint's are state["step"])
    reads_log = train_log = None
    try:
        torch.manual_seed(cfg.seed)  # the same likelihood model in both arms: the prior is built after it
        net = KNet(tcfg.model, cfg.prior_hidden if cfg.arm == "full" else 0).to(device)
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
        alpha = torch.tensor(cfg.alphas[state["alpha_i"]], device=device)
        graphs: dict[str, tuple] = {}
        owner: list[GraphedStep] = []
        pool = lambda: owner[0].graph_pool() if owner else None  # noqa: E731

        def step_graph(name: str, shape: KShape):
            """The step graph of `shape` (one per shape; the first owns the pool every later graph shares). The prior
            trains, and its average moves, where the shape has rank units."""
            if name not in graphs:
                batch = StaticBatch(shape, device)
                fwd = compile_static(KLoss(net, shape, hits, cfg.gate_detach), cfg.compile_mode)
                opts = (f_opts, prior_opts if shape.units else [])
                step = KStep(net, fwd, opts, emas if shape.units else emas[:1], batch, plan.nll_per_batch,
                             plan.units_per_batch, alpha, pool)
                diag = GradCosine(net, fwd, batch, plan.nll_per_batch, plan.units_per_batch, pool) if shape.units else None
                graphs[name] = (step, diag)
                if not owner:
                    owner.append(step)
            return graphs[name]

        def do_read(step: int) -> dict:
            t = time.monotonic()
            with contextlib.ExitStack() as averaged:
                for ema in emas:
                    averaged.enter_context(ema.applied())
                raw, glob = reader()
                ema_weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            np.savez(out / "reads" / f"{step}.npz", **raw)
            mle_raw = dict(np.load(mle_dir / "reads" / f"{step}.npz")) if cfg.arm == "full" else None
            summ = kread.summarise(index, raw, base_raw, cfg.lambdas, mle=mle_raw, glob=glob, tol=cfg.nll_tol)
            summ |= {"step": step, "alpha": float(alpha.item()), "read_seconds": time.monotonic() - t,
                     "train_overflow": {k: state[k] for k in ("edge_overflow", "hit_overflow")}}
            save_atomic({"model": ema_weights, "weights": "ema", "step": step, "config": asdict(cfg),
                         "model_config": asdict(tcfg.model)}, out / f"ema_{step}.pt")
            reads_log.write(json.dumps(summ, default=float) + "\n")
            reads_log.flush()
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

        read_at = set(cfg.read_steps())
        first = state["step"]
        phases = [("A", 0, cfg.boundary, cfg.arm == "full"), ("B", cfg.boundary, cfg.steps, False)]
        for phase, start, stop, with_rank in phases:
            start = max(start, first)
            if start >= stop:
                continue
            shape = plan.comb_shape if with_rank else plan.nll_shape
            graph, diag = step_graph("comb" if with_rank else "nll", shape)
            if not hasattr(reader, "bf16"):
                reader.graphs(net, pool)
            loader = Waited(DataLoader(StepBatches(plan, KCollator(store, spectra, shape, g), start, stop, with_rank),
                                       batch_size=None, num_workers=cfg.workers, pin_memory=True, prefetch_factor=4))
            t_log, waits, expect = time.monotonic(), [], start
            for step, batch in loader:
                assert step == expect, f"step {step} arrived where {expect} was due"
                expect += 1
                set_lr_scale(all_opts, lr_at(step, cfg.steps, warmup, tcfg) / tcfg.lr)
                cos = None
                if diag is not None and step % cfg.diag_every == 0:
                    diag(batch["buf"])
                    cos = diag.cos.tolist()
                graph(batch["buf"])
                progress[0] = step + 1
                if (step + 1) % cfg.log_every == 0 or step + 1 == stop or cos is not None:
                    tot = dict(zip(TOTALS, graph.totals.tolist(), strict=True))  # synchronises
                    graph.totals.zero_()
                    wall, wait = time.monotonic() - t_log, loader.take()
                    t_log = time.monotonic()
                    waits.append((step, wait, wall))
                    for k in ("edge_overflow", "hit_overflow"):
                        state[k] += int(tot[k])
                    n, units = max(tot["steps"], 1), max(tot["units"], 1)
                    rec = {"step": step + 1, "phase": phase, "lr": lr_at(step, cfg.steps, warmup, tcfg),
                           "alpha": float(alpha.item()) if with_rank else 0.0, "nll": tot["nll"] / max(tot["n_nll"], 1),
                           "ce": tot["ce"] / units, "prior_ce": tot["prior_ce"] / units, "train_top1": tot["top1"] / units,
                           "grad_norm": tot["grad_norm"] / n, "prior_grad_norm": tot["prior_grad_norm"] / n,
                           "logit_absmax": tot["logit_absmax"], "steps": tot["steps"],
                           "ms_per_step": 1e3 * wall / n, "loader_wait": wait / max(wall, 1e-9),
                           "edge_overflow": tot["edge_overflow"], "hit_overflow": tot["hit_overflow"]}
                    if cos is not None:
                        rec |= dict(zip(("grad_cos", "grad_nll", "grad_ce"), cos, strict=True))
                    train_log.write(json.dumps(rec) + "\n")
                    train_log.flush()
                    if tot["edge_overflow"] or tot["hit_overflow"]:
                        kill("overflow", step + 1)
                    if tot["nonfinite"]:
                        kill("non-finite loss or gradient", step + 1)
                    recent = [(w, t) for s_, w, t in waits if s_ > step - cfg.kill_wait_steps]
                    if step - start >= cfg.kill_wait_steps and sum(w for w, _ in recent) > cfg.kill_wait * sum(t for _, t in recent):
                        kill("loader wait", step + 1)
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
        for f in (reads_log, train_log):
            if f is not None:
                f.close()
    log(json.dumps(result))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prepare", "train", "plan"))
    for f, v in asdict(KConfig()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{f.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, tuple):
            ap.add_argument(f"--{f.replace('_', '-')}", type=lambda s: tuple(float(x) for x in s.split(",")), default=v)
        else:
            ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()
    cfg = KConfig(**{f: getattr(args, f) for f in asdict(KConfig())})
    use_expandable_segments()  # the process's allocator, before CUDA starts
    if args.stage == "prepare":
        prepare(cfg)
    elif args.stage == "train":
        train(cfg)
    else:  # the plan alone (CPU): sizes for the predictions
        groups = Path(cfg.groups)
        g = Groups.load(held_groups(Path(cfg.sel), groups), groups)
        store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
        edges = groups / "edges.npz"
        plan = build_plan(cfg, g, CostTables(store, spectra, edges if edges.exists() else None))
        print(json.dumps(plan.info | {"dropped_s2_rows": g.dropped_s2, "edges_counted": edges.exists(),
                                      "nll_shape": asdict(plan.nll_shape)} |
                         ({"comb_shape": asdict(plan.comb_shape)} if plan.comb_shape else {}), indent=1))


if __name__ == "__main__":
    main()
