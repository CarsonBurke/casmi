"""The omni trainer: `OmniModel` trained in one run on the likelihood and the matching, with rung 1's gates, reads,
kill lines and loop (`docs/history/omni-model-2026-11-15.md`, "Training" and "Build"; the loop is
`casmi.e2s.ktrain.train`'s, which every switch off reproduces). Owner: the trainer builder.

    python -m casmi.omni.train prepare                         # edge counts of the group units' instances
  python -m casmi.omni.train prepare --emission kinetics     # the same under E's isotope rows (+ the rank lists)
  python -m casmi.omni.train read-edges --emission kinetics  # S1's read instances alone (`prepare`'s last part)
  python -m casmi.omni.train lattice --emission kinetics     # lattice rows of every instance, then their edges
    python -m casmi.omni.train train --ladder control           # rung 1's full arm, through omni
    python -m casmi.omni.train train --ladder omni              # the whole model, one unit epoch
    python -m casmi.omni.train bench --ladder omni --bench-steps 300   # step time on the real path, no run dir

Presets (`LADDER`; any flag given explicitly overrides its preset, which is how a removal arm is written:
`--ladder omni --no-readout` is the whole model without R). Rung 1's rank units, cumulative:

  arm           flags added                                    reference  reads
  control-mle   --arm mle (every switch off)                   base       S1/S2 as ktrain's mle arm
  control       --arm full (list CE on rank units, prior head) mle        as ktrain's full arm
  emission      --emission kinetics                            mle        needs rung 2's count, then `prepare`

and the whole model on group units: "omni" (E's kinetics form, donor matching in one stream, Q, R, the scalar
prior, warm from rung 2's kin; read against kin's own last read), "omni-control" (Q and R off) and "omni-list" (R's
list term).

The control equals rung 1's mle / full arm: the same plan (the NLL stream's digest; the rank stream), the same
collated buffers (`data.OmniCollator` hands `KCollator`'s through), the same network (`OmniModel`, every switch off;
`tests/models/test_omni.py`), the same step (`OmniStep`: rung 1's loss expression, clipping, optimisers and averages;
`tests/models/test_omni_train.py` checks it against `KStep`), and the same reads. "mle" is the reference of every arm
(the default: rung 1's own mle run, `runs/e2s/ktrain/mle`, valid because the control reproduces it; an omni
control-mle run may be named instead).

Streams (`data`). Rank units: rung 1's two, A (NLL) beside B (the rank units), then phase B (NLL only). Group units:
one stream, the units' truth cells' NLL plus every other member as a solo NLL item in the same steps, one pass over
every member an epoch (`OConfig.likelihood` off: the matching alone).

Length. `steps`, or with group units `unit_epochs` (one unit epoch, ~3,020 steps at 3.0M pairs, is "omni"'s
length); `read_every` and `cull_after` likewise in steps or unit epochs (`EPOCH_TWINS`; the plan sizes them:
`OConfig.sized`). Both schedules (the run's, cosine to the last step; the warm start's, `warm_lr_scale`) read the
sized `steps`; the warmup and the averages' horizon count in rung 1's NLL epoch at `nll_pairs`.

Objective. loss = NLL / spectra per batch + (alpha (CE + qce_weight QCE) + prior CE) / matching terms per batch
(`objective`: CE the list CE, or with donor matching the donor-centred candidate direction and QCE the query
direction; prior CE rung 1's head's). alpha as rung 1: an index into `alphas`, moved at each phase-A read by the NLL
guard's gap to the reference (`ktrain.next_alpha`). With rank units phase B (the last `phase_b` of the steps) is
NLL only. With group units the NLL is the solo items' plus the units' truth cells' ("unit_nll", `nll_terms`), over
their spectra a step.

Optimisers: one set per `OmniModel.param_sets` entry (parameters partitioned by the losses that reach them: "core"
every loss, "readout" and the state projections R's matching, "prior" rung 1's head's CE), each with its own
optimisers (`OmniModel.optimizers`: NorMuon on the hidden matrices, AdamW on the rest; the prior's AdamW). A step
trains exactly the sets whose losses it carries (`step_sets`: NLL-only steps "nll", combined steps "nll" and
"units"), so no optimiser sees a parameter without its gradient (Muon's same-shape stacks must not change
membership: `casmi.optim.Muon` raises). Every switch off, the sets are "core" and "prior", `KNet.optimizers`' two
sides. Gradients are clipped per set; each set has its own average, which moves only when the set steps. G (the
edit stream) is not built (H1): a config with it is refused.

Each step is one CUDA graph (`OmniStep`: forward, backward, clipping, optimisers, averages), compiled with
`casmi.cuda_graph.compile_static` under bf16 autocast, one per static shape; the gradient cosine of the NLL and the
matching losses on the core parameters is a second graph every `diag_every` steps. All graphs share one pool.

Reads, gates and kill lines are rung 1's (`ktrain.Reader` through `OmniRead`, `casmi.e2s.kread.summarise`): S1
own and swap reads, the NLL guard, the swap gate, the e180 rule, eligibility; S2, memorisation and probes at the
full reads, and with `fp32_reads` the fp32 agreement; under the kinetics emission the read shapes carry each slot's raw peak count (`data.ReadCollator`)
and every edge count is rung 2's (`OConfig.edges_dir`; `prepare` adds the lists'). The NLL guard reads the plain
log-likelihood; with Q the matching score is rho-weighted and with R it adds R(i, c), so reads of those arms need the
per-query layout (`contracts`, "Reads."): Q- and R-on reads are refused (`OmniReader`). Lattice rows (`--lattice`)
read the prepared counts (the `lattice` stage), which size every shape's lattice capacity. Kill lines: overflow, a
non-finite loss or gradient, GPU idle over `kill_wait` of the wall time (the step graphs' event-timed share) for
`kill_wait_steps`, S1's NLL over base + `kill_nll` after `kill_nll_after`, the swap gain over `kill_donor` at two
consecutive reads. A killed run exits `EXIT_KILLED` (3), so mlq records a failure and
`--after-success` dependents don't start; a culled or paused one exits 0.

Writes `run_dir` (default runs/omni/ladder/<ladder or arm>; it must not exist unless `--resume`) as rung 1 does: config.json,
plan.json, index.npz, log.jsonl, reads.jsonl, reads/<step>.npz (a full read's probe states beside it,
<file>_probes.npy), ema_<step>.pt, ckpt.pt (live weights, every optimiser and average, the loop's state, at every
read and every `checkpoint_every` seconds; `--resume` continues bitwise: the streams are functions of the step;
`stop_after` ends a slice there as "paused"), result.json, and tb/ (`OmniBoard`: rung 1's tags plus the omni losses).
The plan comes from `startup.PlanStore` (data/cache/omni-plans), built only where no run has built it. The scalar
prior (`--prior scalar`) is fitted after the run, on CPU, by the `fit-prior` stage (`fit_prior_run`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import math
import re
import sys
import time
from dataclasses import MISSING, asdict, dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader

from casmi import receipt
from casmi.batchring import BatchRing
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import (
    GraphedForward,
    GraphedStep,
    StaticBatch,
    compile_static,
    prewarm,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.e2s import kread, ktrain
from casmi.e2s.kpack import (
    READ_SNAPPED,
    SIZE_BITS,
    PackedSpectra,
    PackedStore,
    canonical,
    rows_id,
    size_class,
)
from casmi.e2s.ktrain import (
    CostTables,
    Groups,
    KConfig,
    Reader,
    bucket_caps,
    caps_dict,
    held_groups,
    next_alpha,
    numeric_leaves,
    pack_items,
    read_scalars,
    same_index,
    stream_caps,
    truncate_jsonl,
)
from casmi.forward.model import CAP_EXTREMES, CAP_STATS, cap_empty, recorded_model
from casmi.omni import data as odata
from casmi.omni import shapes as oshapes
from casmi.omni import startup
from casmi.omni.acquire import Acquire
from casmi.omni.contracts import DROP_BITS, OmniShape, cell_sum
from casmi.omni.model import EMISSIONS, MATCHINGS, OmniConfig, OmniLoss, OmniModel, OmniRead
from casmi.omni.prior import ScalarPrior, molecule_classes
from casmi.omni.readout import ListReads
from casmi.training import EMA, SCHEDULES, Waited, ema_decay, lr_at
from casmi.transformer import AttnRes, depth_entropy

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "runs/omni/ladder"
EDGES = ROOT / "data/e2s/omni/edges.npz"  # `prepare`'s counts: kgroups' plus the group units' instances
EDGES_KINETICS = ROOT / "data/e2s/omni/edges_kinetics.npz"  # the same, under the kinetics emission's rows
LATTICE = ROOT / "data/e2s/omni/lattice"  # `prepare_lattice`'s counts: kgroups.npz (training, kg reads), ksel.npz
NEARDUP = ROOT / "data/e2s/omni/s1_neardup.npz"  # `near_duplicates`' flags per S1 query

# Each step count and its twin in unit epochs (`OConfig.sized`): a configuration gives one of a pair (`parse`, the
# ladder's presets).
EPOCH_TWINS = {"steps": "unit_epochs", "read_every": "read_epochs", "cull_after": "cull_epochs"}


# Cumulative presets (module docstring): each arm adds its flags to the previous arm's. Rung 1's rank units, the
# controls; the whole model on group units is "omni" (below).
LADDER_STEPS = (
    ("control-mle", {"arm": "mle"}),
    ("control", {"arm": "full"}),
    ("emission", {"emission": "kinetics"}),  # lattice rows (`--lattice`) follow S's faster enumeration
)


def ladder(name: str) -> dict:
    """The flags of ladder arm `name`: its own and every earlier arm's."""
    names = [n for n, _ in LADDER_STEPS]
    if name not in names:
        raise ValueError(f"ladder arm {name!r} not in {names}")
    out: dict = {}
    for _, flags in LADDER_STEPS[: names.index(name) + 1]:
        out |= flags
    return out


LADDER = {n: ladder(n) for n, _ in LADDER_STEPS}
# The whole model (`omni`): every built part on (E's kinetics form, donor-centred matching on group units in one
# stream with the solo members, Q, R, the scalar prior), the matching a primary objective at a fixed weight (one
# alpha: the NLL guard is reported, it moves nothing), warm from rung 2's kinetics run (S and E; Q, R and the prior
# fresh: `load_kinetics`) on the warm start's own schedule (`OConfig.warm_lr_mult`), read per query (Q and R need it)
# against that run's own last read (the base read: no reference run), the autocull's two fast S1-subset reads at a
# quarter and a half epoch (`cull_reads`; none with --no-cull) and the full read at the end, the cull counting from
# the first; its units one dataset class each, their
# members' spectra as many as the test's queries have (the leakage audit's findings 1 and 5). 3.0M pairs a step (19
# GiB; 5.0M ran 46% slower a step for 16% more units a second, past the memory budget), one unit epoch (~3,020
# steps: the two-stream run's sel plateaued by .55 of one, and its units repeating after one moved only the training
# CE). Measured at one unit epoch (S1's full read, 882 queries, paired): +.011 +- .006 sel over the same run with
# stream A beside the units (runs/omni/ladder/omni-e1, 4.2 NLL passes an epoch), NLL excess .026 against .042.
KIN = ktrain.RUNS / "kin"
LADDER["omni"] = LADDER["emission"] | {
    "matching": "donor", "units": "group", "query": True, "readout": True, "prior": "scalar",
    "init": str(KIN / "ema_16400.pt"), "base_dir": str(KIN), "base_read": "reads/16400.npz",
    "warm_lr_mult": 4.0, "warm_lr_warmup": 100,
    "alphas": (1.0,), "reference": "base", "read_layout": "query", "fast_reads": 1 / 3, "cull": True, "phase_b": 0.0,
    "unit_dataset": True, "unit_spectra_counts": odata.TEST_SPECTRA_COUNTS, "neardup": str(NEARDUP),
    "rank_pairs": 3_000_000, "unit_epochs": 1.0, "read_epochs": 0.25, "cull_epochs": 0.25, "cull_reads": 2,
    "diag_every": 0}  # no gradient-cosine graphs: a diagnostic, its compile and capture out of the run's budget
# Its control: kin warm with its own gate (Q off) and no R, the library dropped alike, so omni minus it is Q's and
# R's effect, and its step-0 read the library's removal alone.
LADDER["omni-control"] = LADDER["omni"] | {"query": False, "readout": False}
# List context in R (`readout.py`'s list term; data/tmp/omni_20261116/list_r_design.md): R_list, read against omni.
LADDER["omni-list"] = LADDER["omni"] | {"readout_list": True}
# The inverse channel J (`casmi.omni.inverse`), added to R's cell term: read against omni (and omni-full2/e1-units).
LADDER["omni-inv"] = LADDER["omni"] | {"inverse": True}
assert not any(k in p and t in p for p in LADDER.values() for k, t in EPOCH_TWINS.items()), "a preset gives both twins"


@dataclass
class OConfig(KConfig):
    """`KConfig` (rung 1's run: streams, schedule, reads, kill lines, paths) plus the omni switches and stream B.
    `mle_dir` is the reference run of every full arm (rung 1's mle run by default); `edges` the counted edges of
    every instance the plan may score (`edges_path`: this module's `prepare` for group units, kgroups' own for rank units)."""

    ladder: str = ""
    # Loader workers (rung 1's default is 2). Measured per worker and step on the group units (matching-pair, a host
    # at load ~30 with memory pressure): 14-43 ms announcing a step's records (`read_ahead`: thousands of
    # madvise calls, mostly system time) plus 6-11 ms collating, against a 34 ms step; two workers starved the GPU
    # (killed for GPU idle at 7,400). Six keep the loader ahead under that load, within the eight-worker budget.
    workers: int = 6
    # Wall time between checkpoints of the live state (ckpt.pt, beside the one every read writes): a slice killed at
    # its limit loses at most this much (common.md: at least every 5 min). `stop_after` (0: never), seconds from the
    # trainer's start: checkpoint and stop as "paused" at the first step past it, so a slice ends on its own before
    # its queue limit and the next resumes from that step (`--resume`, bitwise: the streams are functions of the step).
    checkpoint_every: float = 300.0
    stop_after: float = 0.0
    emission: str = "pair"
    lattice: bool = False
    query: bool = False
    readout: bool = False
    edit: bool = False
    matching: str = "list"
    prior: str = "head"  # "head" | "none" | "scalar" (full arm; the mle arm has none)
    readout_grad: bool = False
    readout_list: bool = False  # R's list term (`OmniConfig.readout_list`): reads add it per query (`QueryLayout`)
    inverse: bool = False  # J (`OmniConfig.inverse`)
    inverse_grad: bool = False
    inverse_dim: int = 128
    inverse_heads: int = 4
    qce_weight: float = 1.0
    # R's gauge pin (`objective.gauge`): its weight in the matching; 0 sizes it at the first combined step to
    # `gauge_share` of that batch's matching loss per nat^2 (the pin is 0 at init: R starts at 0), then fixes it.
    gauge_weight: float = 0.0
    gauge_share: float = 0.01
    # The acquisition dropout per bit (domain, adduct; rung 2's `cond_dropout` is .2): 0, both are known at test, and a
    # Q trunk trained to do without the domain learns to recover the dataset from the acquisition (`casmi.omni.query`).
    cond_dropout: float = 0.0
    # The domain bit's own rate where above cond_dropout (the adduct's stays cond_dropout): one uniform draw per slot
    # and bit against each bit's rate, so raising it drops the domain of more slots and leaves every other bit's
    # draw as it was. Trains Q's domain-free path (its calibration offsets, r(x)'s unknown domain) for a test
    # acquisition no training domain's row describes.
    drop_domain: float = 0.0
    ce_missing: float = 0.0  # training-only query-level CE->NaN dropout (bridges 92%-CE train to 0%-CE H1)
    frag_layers: int = 0  # >0: override base ForwardConfig.frag_layers (e.g. 2 for Omni-v5-Cascade)
    frag_cascade: bool = False  # True: use FragmentCascadeBlock inside FragmentEncoder
    neutral_domain: bool = False  # one calibration row in training and scoring
    no_ce_quadrature: bool = False  # 3-point learned monotonic quadrature for CE=NaN scans
    learned_stepped_weights: bool = False  # learned energy-dependent mixture weights for stepped-CE scans
    domain_blind_r: bool = False  # keep r(x) & Q.dr strictly domain-blind; domain enters only low-DOF calibration
    grass_tau: float = 0.0  # >0: soft <1% grass peak reweighting in Emission
    absence_weight: float = 0.0  # >0: bilateral absent-peak matching weight (c * smooth_log_m)
    # The kinetics acquisition's detection floor (`OmniConfig.floor`): "domain" rung 2's per-domain rows, "density"
    # a function of the raw peak count alone (seeded from the warm start's domain rows: `load_kinetics`).
    floor: str = "domain"
    # Acquisition augmentation (`casmi.omni.acquire`): the count curves of `groups`' spectra ("" off), the target set
    # the prior matches training to (FILE[:SET], a JSON of its quantiles, `acq_stats.py`'s, "" training itself: no
    # matched floor or cap), and the share drawn from the broad prior instead.
    acquire: str = ""
    acquire_target: str = ""
    acquire_broad: float = 0.25
    # The kinetics emission's own per-peak gate (`PeakNoise`, Q off), rung 2's `KConfig` sizes: with them the model
    # config is rung 2's kinetics run's field for field (the head, its adducts and the library aside, `GATE_FIELDS`).
    noise_dim: int = 64
    noise_ffn: int = 2
    units: str = "rank"  # stream B: "rank" (rung 1's) | "group"
    unit_members: str = "all"
    unit_pair_budget: int = 0  # independent per-unit draw cap, 0 uses rank_pairs
    unit_spectra: int = 0  # a unit member's spectra at most (0: `spectra_per_mol`, the NLL items')
    unit_spectra_counts: tuple[float, ...] = ()  # else drawn from these weights over 1, 2, ... (`data.UnitConfig`)
    unit_coverage: str = ""  # fixed physical sampling table for a sealed fit
    unit_donors: str = ""  # signed positive/positive, matched-acquisition units in a sealed fit
    donor_readout_weight: float = 0.0
    blocker_readout_weight: float = 0.0  # centred R-only margin on the highest native LL rival
    unit_dataset: bool = False  # every unit one dataset class, e180 or not (`data.UnitConfig.single_dataset`)
    members: int = 6
    delete_share: float = 0.55
    delete_near: int = 1
    mined: str = ""
    # A JSON of combined-step shapes (`train.py plan`'s comb_shapes, e.g. the elementwise max over a fine-tune's
    # arms) the group plan lays its steps out in instead of its own size classes (`data.pin_shapes`): runs that
    # should share compiled graphs share them exactly. Raises if a step does not fit.
    pin_shapes: str = ""
    neardup: str = ""  # `near_duplicates`' flags (`NEARDUP`): full reads also read S1 without those queries
    edges: str = ""
    # The kinetics emission's counted edges (its isotope sub-rows match more peaks than the item rows): rung 2's
    # count stage's directory (kgroups.npz, ksel.npz, count.json with the window cap `hits`).
    edges_dir: str = str(ktrain.RUNS / "kin_counts")
    # `prepare`'s base count, which it extends by the instances the base lacks: by default rung 2's count
    # (`edges_dir`) for the kinetics emission, kgroups' own (`groups`/edges.npz) for the pair one. A previous
    # prepare's output is a valid base for a store that keeps its rows (kgroups `--all-eligible` appends its lists).
    edges_base: str = ""
    # What `prepare` counts of the group units: "universe", every list row against every spectrum of each eligible
    # member (any run on these lists); "plan", only the instances of the units this run's unit epochs draw (a run
    # given `unit_epochs`, whose units do not depend on the counted edges). A run reading an instance the count lacks
    # stops at planning (`CostTables.inst`).
    count_scope: str = "universe"
    lattice_dir: str = str(LATTICE)
    lattice_sample: int = 64  # sampled unselected lattice rows per instance (`OmniShape.lattice_sample`)
    d_row: int = 128
    d_psi: int = 32
    query_dim: int = 128
    query_layers: int = 2
    d_z: int = 16
    d_q: int = 64
    readout_dim: int = 64
    readout_heads: int = 4
    mle_dir: str = str(ktrain.RUNS / "mle")
    base_dir: str = str(ktrain.RUNS / "base")
    # The base read within `base_dir` (fwd-v2's read.npz; a rung 2 run's reads/<step>.npz), over `base_dir`'s index.
    base_read: str = "read.npz"
    # A rung 2 kinetics checkpoint (`ktrain`'s ema_<step>.pt) S and E start from (`load_kinetics`); "": all fresh.
    init: str = ""
    # The warm start's schedule for what `init` loaded (`warm_lr_scale`): from the checkpoint's own learning rate
    # (`kinetics_lr`), up over `warm_lr_warmup` steps to `warm_lr_mult` times it, cosine back down to it at the end;
    # what is fresh (Q, R, the prior) keeps the run's schedule. 0: none, everything on the run's schedule (omni-full's
    # recipe, 2026-11-15). Re-warming a converged net to the full peak (20x
    # rung 2's last rate) undid its anneal: the control lost .6 nats of train NLL by step 800 and never recovered
    # (omni-full-control, 2026-11-15). 4: on rung 2's own anneal (kin, phase A, train NLL over 5 log windows), at
    # 4x its final rate (8.0e-5, step 12300) the train NLL sat .024 above phase A's best, at 4.75x (step 11800) .039:
    # 4x is the largest multiple within the NLL guard's tol (.03), an upper bound on the rate's own cost (those
    # steps had also trained less).
    warm_lr_mult: float = 0.0
    warm_lr_warmup: int = 100
    # Parameters (comma-separated names, `OmniModel.named_parameters`') trained at `fast_lr_mult` times the rate they
    # would have, in AdamW groups of their own (no weight decay: none is a Linear weight). The arm the scalar audit
    # proposed (ABLATIONS 2026-11-21): E's acquisition scalars still moving at the allowed rate at the end of
    # omni-kin2 and m1 (log_t_domain, floor, log_detect) are LR-limited. "": none.
    fast_params: str = ""
    fast_lr_mult: float = 10.0
    # The decay of both schedules (the run's, `lr_at`; the warm start's, `warm_lr_scale`): "cosine" over every step
    # after the warm-up, or "wsd" (warmup-stable-decay): each rate held at its peak until the last `decay_share` of
    # the steps, then 1 - sqrt of their elapsed share down to its floor. A WSD run's checkpoints before the decay are
    # reads of one schedule at many lengths (their averages stand in for the anneal), which is what a step ladder
    # needs from one run.
    schedule: str = "cosine"
    decay_share: float = 0.2
    # The reads' reference: "mle" (`mle_dir`, a reference run read at every step this run reads) or "base" (fwd-v2's
    # read, `base_dir`: one read, valid at any step).
    reference: str = "mle"
    # "instance" (rung 1's: unique (row, spectrum) instances, spectra independent) or "query" (`QueryReader`: per
    # query its spectra and candidates in units of K = 1, which Q and R need).
    read_layout: str = "instance"
    # Fast reads (query layout): the share of S1's queries (stratified by e180, a fixed draw) every read but the
    # last reads; the last reads all of S1 (and S2, memo and probes with `kg_reads`; fp32 with `fp32_reads`). 0: rung
    # 1's schedule.
    # With fast reads the reads before the last are the autocull's alone, and only with `cull` on: `read_every`'s
    # first `cull_reads` multiples (0: every multiple, as a config from before the field reads). No run selects a
    # checkpoint by them: the last step is the one read and served, and in 16 ladder runs it read at or above every
    # earlier read on the fast queries, within noise (docs/experiments/2026-11-22_omnirow_best-of-epoch.md). With
    # the cull off a run reads once, at its end. Two reads ("omni": .25 and .5 of its epoch, `cull_epochs` at the
    # first so the lines count from it) let the lines over two consecutive reads fire at the second; the gain line,
    # over three reads, needs `cull_reads` 3.
    fast_reads: float = 0.0
    cull_reads: int = 0
    # The full reads' fp32 agreement (`kread.fp32_agreement`; rung 1's on by default): off, no fp32 read graph
    # compiles and no fp32 pass runs (omnirow-c: 69 s of compile and 53 s of read at its last read). It gates nothing.
    fp32_reads: bool = False
    # The full reads' kg pass (query layout): S2, memorisation and the probes, one pass (`QueryReader.__call__`).
    # Diagnostics: no gate, cull or kill line reads them, and outside training nothing does (the verifier, ranker,
    # kaggle and npchem readers load ema_<step>.pt alone); `fit-prior` fits on S2, so it needs them. Off, the pass
    # does not run: 107-277 s of the last read (omnirow-b/c, omni-kin2/m1/p512). Its shapes are fitted either way,
    # so the setting changes no S1 graph or score.
    kg_reads: bool = False
    # The autocull (from read step `cull_after` on; `cull`): stop when the trajectory is clear. A line over two
    # consecutive reads (sel paired below the reference by more than `cull_se` SE, the NLL guard's excess over its
    # tol + 2 SE) fires only while the read is not moving back by more than `cull_trend_se` SE of its paired
    # difference from the read before; sel's gain over the last two reads fires when under `cull_gain` by more than
    # `cull_trend_se` SE. A culled run takes the full read where it stops.
    cull: bool = False
    # A control run (its run directory; "" none) of this run's plan and reads, read at every step this run reads: each
    # read is paired with the control's of its step ("vs_control": sel and the NLL, this run minus the control's), and
    # the autocull's reference line pairs with it in place of the reference, with no gain line (a control's own
    # plateau is not this arm's failure). A trunk change arm's same-step cull (casmi-ce, 2026-11-22).
    control_dir: str = ""
    cull_after: int = 3000
    cull_se: float = 2.0
    cull_gain: float = 0.003
    cull_trend_se: float = 1.0
    # Run length and reads in unit epochs (group units: an epoch is every unit once, `data.unit_epoch`), each the
    # twin of a step count (`EPOCH_TWINS`; given, it replaces its twin, which the plan derives: `sized`). `unit_epochs`
    # sizes the run (its phase A is that many epochs' unit batches, the last epoch cut at its share; whole epochs are
    # packed, never more); `read_epochs` the reads' spacing (rounded up, so the last spacing never leaves a read a
    # step before the end); `cull_epochs` where the autocull starts. 0: the step counts as given.
    unit_epochs: float = 0.0
    read_epochs: float = 0.0
    cull_epochs: float = 0.0
    # The independently audited fit binds the training roster and disables the internal benchmark reader
    # and its controllers. Only the declared last update publishes a scorer.
    sealed_fit: str = ""
    # The likelihood term (group units: the solo members' and the unit members' truth cells' NLL, `data` "One stream";
    # rank units have stream A, always). Off: the matching alone, an ablation (-.020 sel against kin, NLL excess
    # +2.4 at one unit epoch); the NLL is still read, not held to (no kill line, no cull line on it).
    likelihood: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not (0 <= self.cond_dropout <= 1 and 0 <= self.drop_domain <= 1 and 0 <= self.ce_missing <= 1):
            raise ValueError("cond_dropout, drop_domain and ce_missing are probabilities")
        if self.frag_layers < 0:
            raise ValueError("frag_layers must be nonnegative")
        if self.sealed_fit and (self.init or self.cull or self.control_dir or self.exclude or self.prior != "none"
                                or self.phase_b or len(self.alphas) != 1 or not self.mined):
            raise ValueError("sealed fit requires projected mined lists, fresh weights, one loss weight, "
                             "no internal controller, no prior and one phase")
        if self.unit_coverage and not (self.sealed_fit and self.unit_dataset and self.units == "group"
                                       and self.unit_spectra_counts == (4., 1.)):
            raise ValueError("coverage policy requires a sealed one-source fit and the original synthetic scan mix")
        if (self.unit_donors or self.donor_readout_weight) and not (
                self.unit_donors and self.unit_coverage and self.readout and self.matching == "donor"
                and self.donor_readout_weight > 0):
            raise ValueError("the auxiliary readout loss requires audited matched donors and native donor matching")
        if self.blocker_readout_weight < 0 or (self.blocker_readout_weight and not (
                self.sealed_fit and self.readout and self.matching == "donor")):
            raise ValueError("likelihood-rival readout supervision requires a sealed donor fit with readout")
        if self.acquire_target and not self.acquire:
            raise ValueError("acquire_target calibrates the augmentation: give its count curves (`acquire`)")
        if self.acquire and self.lattice:
            raise ValueError("lattice rows read the pack's peaks: acquisition variants would contradict them")
        if not 0 <= self.acquire_broad <= 1:
            raise ValueError(f"acquire_broad {self.acquire_broad}: a share in [0, 1]")
        if min(self.unit_epochs, self.read_epochs, self.cull_epochs) < 0:
            raise ValueError("unit_epochs, read_epochs and cull_epochs are nonnegative")
        group = self.arm == "full" and self.units == "group"
        if (self.unit_epochs or self.read_epochs or self.cull_epochs) and not group:
            raise ValueError("unit epochs are group units': --units group, the full arm")
        if group and (self.phase_b or self.lattice or self.reference != "base"):
            raise ValueError("group units train one stream (`data`, \"One stream\"): --phase-b 0 (no NLL-only phase), "
                             "no lattice rows (the rank units' alone), --reference base (its NLL is not the mle run's)")
        if not self.likelihood and (not group or self.diag_every or len(self.alphas) > 1):
            raise ValueError("--no-likelihood: group units, diag_every 0 (the gradient cosine pairs the NLL with the "
                             "matching) and one alpha (the NLL guard would throttle the only loss)")
        if self.reference not in ("mle", "base") or self.read_layout not in ("instance", "query"):
            raise ValueError("reference is mle or base; read_layout instance or query")
        if (self.query or self.readout) and self.read_layout != "query":
            raise ValueError("Q and R read per query: --read-layout query")
        if self.read_layout == "query" and self.lattice:
            raise NotImplementedError("per-query reads of lattice rows: not built (the lattice op has not landed)")
        if not (self.warm_lr_mult == 0 or self.warm_lr_mult >= 1) or self.warm_lr_warmup < 1:
            raise ValueError("warm_lr_mult is 0 (off) or at least 1 (the checkpoint's own rate); warm_lr_warmup a step or more")
        if self.schedule not in SCHEDULES or not 0 < self.decay_share <= 1:
            raise ValueError(f"schedule in {SCHEDULES}; decay_share in (0, 1]")
        if self.warm_lr_mult and not (self.init or self.sealed_fit):
            raise ValueError("warm_lr_mult schedules what --init loads: give --init")
        if self.fast_params and self.fast_lr_mult <= 0:
            raise ValueError("fast_lr_mult is a positive factor")
        if not 0 <= self.fast_reads < 1 or (self.fast_reads and self.read_layout != "query"):
            raise ValueError("fast_reads is a share in [0, 1), with the query read layout")
        if self.cull_reads == 1 or self.cull_reads < 0:
            raise ValueError("cull_reads is 0 (every read) or 2 or more: every cull line pairs two consecutive reads")
        if self.arm not in ("full", "mle"):
            raise ValueError("arm is full or mle")
        if self.emission not in EMISSIONS or self.matching not in MATCHINGS or self.units not in odata.UNITS:
            raise ValueError(f"emission in {EMISSIONS}, matching in {MATCHINGS}, units in {odata.UNITS}")
        if self.prior not in ("head", "none", "scalar"):
            raise ValueError("prior is head, none or scalar")
        if self.unit_pair_budget < 0:
            raise ValueError("unit_pair_budget must be nonnegative")
        if self.unit_members not in odata.UNIT_MEMBERS:
            raise ValueError(f"unit_members in {odata.UNIT_MEMBERS}")
        if self.matching == "donor" and self.units != "group":
            raise ValueError("donor matching needs group units (k >= 2 members): --units group")
        if self.edit:
            raise ValueError("G's edit stream is not built (H1 failed; casmi.omni.edit)")
        if self.init and (self.emission != "kinetics" or self.lattice):
            raise ValueError("--init loads a rung 2 kinetics network: the kinetics emission, without lattice rows")

    @property
    def name(self) -> str:
        return self.ladder or self.arm

    def sized(self, plan) -> OConfig:
        """This configuration with the step counts its unit-epoch twins (`EPOCH_TWINS`) give, from `plan` (its steps,
        and its unit epoch: `data.pack_units`' epoch 0 batches). The run reads only a sized configuration."""
        if not (self.unit_epochs or self.read_epochs or self.cull_epochs):
            return self
        epoch = plan.info["units"]["epoch_steps"]
        return replace(self, steps=len(plan.nll.ends) if self.unit_epochs else self.steps,
                       read_every=math.ceil(self.read_epochs * epoch) if self.read_epochs else self.read_every,
                       cull_after=round(self.cull_epochs * epoch) if self.cull_epochs else self.cull_after)

    def base_path(self) -> Path:
        return Path(self.base_dir) / self.base_read

    def read_steps(self) -> list[int]:
        """With fast reads, the cull's (`cull_reads` at `read_every`'s spacing, with `cull` on), the phase-B boundary
        and the last; else rung 1's schedule. Every controller and kill line judges these reads alone: with the cull
        off, none runs before the end (the NLL guard's alpha, the donor and NLL kill lines)."""
        if self.sealed_fit:
            return [self.steps]
        if not self.fast_reads:
            return super().read_steps()
        early = range(self.read_every, self.steps, self.read_every) if self.cull else range(0)
        early = early[: self.cull_reads] if self.cull_reads else early
        return sorted({*early, self.boundary, self.steps})  # rung 1's phase-B boundary read kept (rank units)

    def check_cull(self) -> None:
        """A sized configuration's cull can fire: its lines pair two consecutive reads at or after `cull_after`, so
        with the reads capped (`cull_reads`) two of them must fall there (a `cull_after` past the end: held off)."""
        if self.cull and self.fast_reads and self.cull_reads and self.cull_after < self.steps:
            counted = [s for s in self.read_steps() if self.cull_after <= s < self.steps]
            if len(counted) < 2:
                raise ValueError(f"the cull reads at {self.read_steps()[:-1]} but counts from {self.cull_after}: no two "
                                 "consecutive reads to fire on (set --cull-after/--cull-epochs at the first read, or "
                                 "--no-cull)")

    @property
    def reads_s2(self) -> bool:
        """Whether the full reads read S2, memo and the probes: the instance layout's always, the query layout's with
        `kg_reads`."""
        return self.read_layout != "query" or self.kg_reads

    def full_reads(self) -> set[int]:
        """With fast reads, the last read alone reads every set; else rung 1's schedule."""
        return {self.steps} if self.fast_reads else super().full_reads()

    def model(self, base):
        """`KConfig.model` (fwd-v2's config `base` with the size overrides) without the library embedding (the
        network's: `OmniConfig` reads none, so the recorded config is the one built), under the kinetics emission with rung 2's gate: the peak gate at
        `noise_dim` / `noise_ffn` (`ktrain`'s kinetics head's)."""
        cfg = replace(super().model(base), library=False)
        if self.frag_layers:
            cfg = replace(cfg, frag_layers=self.frag_layers, frag_cascade=self.frag_cascade)
        if self.emission != "kinetics":
            return cfg
        return replace(cfg, noise_gate="peak", noise_dim=self.noise_dim, noise_ffn=self.noise_ffn)

    def omni(self, model_cfg, adducts: tuple[str, ...] = ()) -> OmniConfig:
        """The network's configuration. The mle arm has no prior; the scalar prior is not trained here (it is f(c)
        alone, so the donor objective gives it no gradient: `ScalarPrior.fit` fits it after), so the network then
        carries no prior either."""
        prior = "none" if self.arm == "mle" or self.prior != "head" else "head"
        return OmniConfig(model_cfg, emission=self.emission, lattice=self.lattice, query=self.query,
                          readout=self.readout, edit=False, matching=self.matching, prior=prior,
                          prior_hidden=self.prior_hidden, gate_detach=self.gate_detach,
                          readout_grad=self.readout_grad, adducts=adducts, d_row=self.d_row, d_psi=self.d_psi,
                          query_dim=self.query_dim, query_layers=self.query_layers, d_z=self.d_z, d_q=self.d_q,
                          readout_dim=self.readout_dim, readout_heads=self.readout_heads,
                          readout_list=self.readout_list, inverse=self.inverse, inverse_grad=self.inverse_grad,
                          inverse_dim=self.inverse_dim, inverse_heads=self.inverse_heads, floor=self.floor,
                          neutral_domain=self.neutral_domain, no_ce_quadrature=self.no_ce_quadrature,
                          learned_stepped_weights=self.learned_stepped_weights, domain_blind_r=self.domain_blind_r,
                          grass_tau=self.grass_tau, absence_weight=self.absence_weight)

    def edges_path(self) -> Path:
        """`edges`, else: with lattice rows the `lattice` stage's (the lattice rows' edges too); group units' counts
        (`EDGES`, this module's `prepare`; `EDGES_KINETICS` under the kinetics emission); else kgroups' own (rung 1's;
        rung 2's count under the kinetics emission)."""
        if self.edges:
            return Path(self.edges)
        if self.lattice:
            return Path(self.lattice_dir) / "edges_kgroups.npz"
        if self.emission == "kinetics":  # rung 2's count holds the NLL's and the reads' instances, no lists
            return Path(self.edges_dir) / "kgroups.npz" if self.arm == "mle" else EDGES_KINETICS
        return EDGES if self.units == "group" else Path(self.groups) / "edges.npz"

    def lattice_paths(self) -> tuple[Path, Path]:
        """The prepared lattice counts (kgroups', ksel's: the `lattice` stage)."""
        return Path(self.lattice_dir) / "kgroups.npz", Path(self.lattice_dir) / "ksel.npz"

    def read_edges(self) -> tuple[Path, Path]:
        """The reads' counted edges (kgroups', ksel's): with lattice rows the `lattice` stage's; else rung 2's count
        under the kinetics emission and rung 1's prepare's otherwise, but ksel's for the per-query reads
        `query_read_edges` (theirs plus the window rows under donor spectra that `QueryReader`'s full reads keep)."""
        if self.lattice:
            d = Path(self.lattice_dir)
            return d / "edges_kgroups.npz", d / "edges_ksel.npz"
        kg, sel = self.rung_read_edges()
        return kg, self.query_read_edges() if self.read_layout == "query" else sel

    def rung_read_edges(self) -> tuple[Path, Path]:
        """The rung's read counts (kgroups', ksel's): rung 2's count under the kinetics emission, else rung 1's
        prepare's."""
        if self.emission == "kinetics":
            return Path(self.edges_dir) / "kgroups.npz", Path(self.edges_dir) / "ksel.npz"
        return Path(self.groups) / "edges.npz", Path(self.sel) / "edges.npz"

    def query_read_edges(self) -> Path:
        """`prepare_read_edges`' output, beside the ksel count it tops up (`rung_read_edges`): a function of that
        count and S1's lists alone."""
        sel = self.rung_read_edges()[1]
        return sel.with_name(sel.stem + "_query.npz")

    def hits(self) -> int:
        """The match's window rows: the widest window its counts saw, the reads' (rung 1's prepare; rung 2's count
        under the kinetics emission; the `lattice` stage's with lattice rows), the training instances' and the S1
        reads' (`edges_path`, `read_edges`: `prepare`'s new instances may be wider)."""
        if self.lattice:
            src = Path(self.lattice_dir) / "edges.json"
        else:
            src = Path(self.edges_dir) / "count.json" if self.emission == "kinetics" else Path(self.base_dir) / "prepare.json"
        hits = int(json.loads(src.read_text())["hits"])
        paths = (self.edges_path(),)
        if self.read_layout == "query" and not self.sealed_fit:
            paths += (self.query_read_edges(),)
        for path in paths:
            if path.exists():
                hits = max(hits, int(np.load(path)["widest"]))
        return hits


def corpus_adducts() -> tuple[str, ...]:
    """The vocabulary kpack's adduct ids index (`SpectrumStore.adducts`)."""
    from casmi.spectra import CORPUS, AdductVocab

    return tuple(AdductVocab((CORPUS / "spectra_store/adducts.txt").read_text().split("\n")).names)


def isotope_counter(device, adducts: tuple[str, ...] | None = None) -> callable:
    """`gpumatch.count_edges`' `rows` under the kinetics emission: its isotope sub-rows
    (`casmi.forward.kinetics.isotope_rows`; rung 2's `ktrain.isotope_counter`), over the adduct vocabulary `adducts`
    (a network's, `OmniConfig.adducts`; default the corpus's, `corpus_adducts`)."""
    from casmi.forward.isotopes import ISOTOPES
    from casmi.forward.kinetics import adduct_tables, isotope_rows

    tabs = adduct_tables(corpus_adducts() if adducts is None else adducts)
    carrier = torch.as_tensor(tabs["carrier"], device=device)
    has = torch.as_tensor(tabs["has_carrier"], device=device)
    iso = torch.as_tensor(ISOTOPES, device=device)
    return lambda bx: isotope_rows(bx, carrier, has, iso)


# Model config fields of the emission's noise gate: an arm may differ from its reference there alone (rung 2's
# `ktrain.HEAD_FIELDS` less the head and its adducts, which `OmniConfig` carries).
GATE_FIELDS = frozenset({"noise_gate", "noise_dim", "noise_layers", "noise_ffn"})


def same_trunk(ref: dict, model: dict) -> bool:
    """Whether two model configs (JSON form; `ref` may predate a gate field) agree but for `GATE_FIELDS`."""
    return all(model.get(k) == v for k, v in ref.items() if k not in GATE_FIELDS) and set(ref) - GATE_FIELDS <= set(model)


# A rung 2 kinetics network's library weights (its condition's embedding, the acquisition's library rate and time):
# no omni arm reads the library (`OmniConfig`).
KIN_LIBRARY = ("cond.lib.", "acquisition.r_lib", "acquisition.log_t_lib")
# The model config fields a rung 2 kinetics network may differ in: the library (it reads one) and the head and its
# adducts (`OmniConfig` carries them; checked against it apart).
KIN_FIELDS = frozenset({"library", "head", "adducts"})
# The density floor's offsets (`OmniConfig.floor`), in the emission's state: what no rung 2 checkpoint holds.
DENSITY_FLOOR = ("acquisition.floor_density", "acquisition.detect_density")


def kinetics_parts(net: OmniModel) -> dict[str, tuple[str, nn.Module]]:
    """The parts `load_kinetics` fills, each whole: name -> (its keys' prefix in the checkpoint, the module)."""
    return {"encoder": ("", net.structure.encoder), "rows": ("kinetics.", net.structure.rows), "emission": ("", net.emission)}


def kinetics_lr(path: Path) -> dict[str, float]:
    """The learning rates the rung 2 run of checkpoint `path` (`ktrain`'s ema_<step>.pt in its run directory) took
    its last step at: its schedule (`lr_at` over its config.json's steps and train fields, warmup in its plan's
    phase-A epochs) at the checkpoint's step. {"lr": AdamW's, "muon_lr": NorMuon's, "scale": of its peak}."""
    run = path.parent
    conf = json.loads((run / "config.json").read_text())
    epoch = json.loads((run / "plan.json").read_text())["nll"]["steps_per_epoch_a"]
    step = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["step"]
    return kinetics_rates(conf, epoch, step)


def kinetics_rates(conf: dict, steps_per_epoch: int, step: int) -> dict[str, float]:
    """Compute both last-step optimizer rates from the precursor's schedule."""
    from types import SimpleNamespace

    if step < 1:
        raise ValueError("a checkpoint before any step has no last learning rate")
    t = SimpleNamespace(**conf["train"])
    scale = lr_at(step - 1, conf["steps"], max(1, round(t.warmup_epochs * steps_per_epoch)), t) / t.lr
    return {"lr": t.lr * scale, "muon_lr": t.muon_lr * scale, "scale": scale}


def warm_lr_scale(step: int, total: int, warmup: int, mult: float, decay: int = 0) -> float:
    """The loaded parameters' learning rate over the checkpoint's own (`OConfig.warm_lr_mult`): linear from 1 to
    `mult` over `warmup` steps, then back to 1 at `total`: by a cosine, or with `decay` steps (WSD) held at `mult`
    until the last `decay` steps and 1 - sqrt of their elapsed share down (`lr_at`'s two decays)."""
    if step < warmup:
        return 1 + (mult - 1) * (step + 1) / warmup
    if decay:
        t = min(1.0, max(0.0, (step - (total - decay)) / decay))
        return 1 + (mult - 1) * (1 - math.sqrt(t))
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return 1 + (mult - 1) * 0.5 * (1 + math.cos(math.pi * t))


def run_schedule(cfg: OConfig, tcfg):
    """The run's schedule as `lr_at` reads it: fwd-v2's rate and floor (`tcfg`), the decay `cfg` gives (WSD's
    `decay` in steps of the sized run)."""
    from types import SimpleNamespace

    return SimpleNamespace(lr=tcfg.lr, min_lr_frac=tcfg.min_lr_frac, schedule=cfg.schedule, decay=decay_steps(cfg))


def decay_steps(cfg: OConfig) -> int:
    """WSD's decay length in steps (0 under the cosine)."""
    return max(1, round(cfg.decay_share * cfg.steps)) if cfg.schedule == "wsd" else 0


def warm_optimizers(net: OmniModel, tcfg, kin: dict[str, float] | None, fast: dict[str, float] | None = None,
                    fresh: tuple[str, ...] = ()) -> dict[str, list[torch.optim.Optimizer]]:
    """`net`'s optimisers (`OmniModel.optimizers`), every group marked "warm" or not; with `kin` (`kinetics_lr`) what
    `load_kinetics` fills (`kinetics_parts`) in groups of its own based at the checkpoint's last rates (NorMuon's
    matrices at its muon_lr, the rest at its lr), marked warm (`set_lrs`). `fast`: parameter name -> a factor on
    its rate (`OConfig.fast_params`), each AdamW's (a NorMuon matrix is refused), in groups of their own. `fresh`: the
    parameters (by name) of those parts the checkpoint had none of (`load_kinetics`' record): the run's own, not warm."""
    warm, lr_scale = set(), {}
    hidden = {id(p) for ps in net.param_sets().values() for p in ps.hidden}
    if kin is not None:
        new = {id(p) for n, p in net.named_parameters() if n in set(fresh)}
        warm = {id(p) for _, m in kinetics_parts(net).values() for p in m.parameters()} - new
        lr_scale = {i: kin["muon_lr"] / tcfg.muon_lr if i in hidden else kin["lr"] / tcfg.lr for i in warm}
    named = dict(net.named_parameters())
    for name, k in (fast or {}).items():
        if name not in named:
            raise ValueError(f"fast parameter {name!r} is not one of the network's")
        if id(named[name]) in hidden:
            raise ValueError(f"fast parameter {name!r} is a NorMuon matrix: its updates are orthogonalised, not scaled")
        lr_scale[id(named[name])] = lr_scale.get(id(named[name]), 1.0) * k
    opts = net.optimizers(tcfg, lr_scale or None)
    for opt in (o for os in opts.values() for o in os):
        for g in opt.param_groups:
            ids = {id(p) for p in g["params"]}
            if ids & warm and not ids <= warm:  # `make_optimizers` groups by factor: kin's rate equal to the run's
                raise ValueError("a group holds both loaded and fresh parameters: the checkpoint's last rate is the "
                                 "run's own, so its groups merged")
            g["warm"] = bool(ids & warm)
    return opts


def set_lrs(opts: list[torch.optim.Optimizer], fresh: float, warm: float) -> None:
    """Every group's learning rate: its base (`base_lr`) times `warm` in the warm start's groups, `fresh` in the rest."""
    for opt in opts:
        for g in opt.param_groups:
            g["lr"].fill_(g["base_lr"] * (warm if g["warm"] else fresh))


def load_kinetics(net: OmniModel, path: Path) -> dict:
    """Rung 2's kinetics network (`ktrain`'s ema_<step>.pt: `KNet`'s forward model under `f.`) into S and E, in
    place, each part strictly: the encoder's keys into S's encoder, `kinetics.*` into S's rows, the emission's (the
    acquisition, the ppm offset and widths, and with Q off its own gate) into E. Dropped: the library's weights
    (`KIN_LIBRARY`) and, with Q on, the checkpoint's gate (`cond.*`, `peak_noise.*`: Q's replaces it). Any other key,
    a part's key the checkpoint lacks, or a checkpoint of another trunk, head or adduct vocabulary is an error. Q,
    R and the prior keep their draws. The density floor's offsets (`OmniConfig.floor`, `DENSITY_FLOOR`) keep their
    zeros (fresh: the checkpoint's floor exactly). Returns the record: what loaded into which part, what was dropped,
    what is fresh."""
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    theirs, mine = recorded_model(ck["model_config"], type(net.cfg.model)), asdict(net.cfg.model)
    if theirs.get("head") != "kinetics" or tuple(theirs.get("adducts", ())) != tuple(net.cfg.adducts):
        raise ValueError(f"{path}: not a kinetics network over this run's adducts")
    # A sum-residual trunk loads into an attention-residual one (`ForwardConfig.attn_res`) with the pseudo-queries
    # left at their zeros, the same function exactly; the reverse would drop learned weights.
    grown = not theirs["attn_res"] and mine["attn_res"]
    if diff := sorted(k for k in (theirs.keys() | mine.keys()) - KIN_FIELDS - ({"attn_res"} if grown else set())
                      if theirs.get(k) != mine.get(k)):
        raise ValueError(f"{path}: another trunk (fields {diff})")
    if stray := [k for k in ck["model"] if not k.startswith("f.")]:
        raise ValueError(f"{path}: keys outside the forward model: {stray[:5]}")
    state = {k.removeprefix("f."): t for k, t in ck["model"].items()}
    parts = kinetics_parts(net)
    owned = {name: {pre + k for k in m.state_dict()} for name, (pre, m) in parts.items()}
    if sum(map(len, owned.values())) != len(set().union(*owned.values())):
        raise AssertionError("S's and E's keys overlap: the mapping would be ambiguous")
    gate = ("cond.", "peak_noise.") if net.cfg.query else ()
    dropped = sorted(set(state) - set().union(*owned.values()))
    if stray := [k for k in dropped if not k.startswith(KIN_LIBRARY + gate)]:
        raise ValueError(f"{path}: keys of no part: {stray[:5]}")
    fresh = {pre + n for _, (pre, m) in parts.items() for n in fresh_attn_res(m)} if grown else set()
    if net.cfg.emission == "kinetics" and net.cfg.floor == "density":  # its offsets: zeros, the checkpoint's floor
        fresh |= set(DENSITY_FLOOR)
    for name, (pre, m) in parts.items():
        if missing := sorted(owned[name] - set(state) - fresh):
            raise ValueError(f"{path}: {name}'s keys missing: {missing[:5]}")
        if unfilled := sorted(fresh & owned[name] & set(state)):
            raise ValueError(f"{path}: a sum-residual trunk carrying attention-residual keys {unfilled[:5]}")
        # Non-strict for the fresh keys alone: every other key of the part is in the state (`missing` above).
        m.load_state_dict({k.removeprefix(pre): state[k] for k in owned[name] - fresh}, strict=False)
    names = {id(t): n for n, t in net.named_parameters()}
    return {"path": str(path), "step": ck.get("step"), "weights": ck.get("weights"),
            "loaded": {name: len(ks - fresh) for name, ks in owned.items()}, "dropped": dropped,
            "fresh": sorted(names[id(t)] for _, (pre, m) in parts.items() for k, t in m.named_parameters()
                            if pre + k in fresh)}


def fresh_attn_res(m: nn.Module) -> list[str]:
    """`m`'s `AttnRes` pseudo-queries by state key: what a sum-residual checkpoint has none of (zeros: its function)."""
    return [f"{n}.query" if n else "query" for n, sub in m.named_modules() if isinstance(sub, AttnRes)]


def kinetics_adducts(cfg: OConfig, model_cfg) -> tuple[str, ...]:
    """The spectra's adduct vocabulary, which the kinetics emission reads (empty for the pair form)."""
    if cfg.emission != "kinetics":
        return ()
    names = corpus_adducts()
    if len(names) != model_cfg.n_adducts:
        raise ValueError(f"{len(names)} adduct names against the model's n_adducts {model_cfg.n_adducts}")
    return names


# -------------------------------------------------------------------------------------------------- the step


# raw_ce, raw_top1: C1's diagnostic, the candidate direction on raw scores (`OmniLoss`'s, out of the loss; rung 1's
# list CE is raw already). The soft caps' depth (`CAPPED`: E's item logits, the per-peak gate; `cap_stats`). The
# largest item |logit| last (logit_absmax): the pair emission's only logit extreme. Totals are sums but for the
# extremes (`TOTALS_REDUCE`), which reduce by max or min.
CAPPED = ("logit", "gate")
CAP_TOTALS = tuple(f"{m}_cap_{k}" for m in CAPPED for k in CAP_STATS)
TOTALS = ("nll", "n_nll", "unit_nll", "n_unit_nll", "ce", "qce", "prior_ce", "units", "top1", "edge_overflow", "hit_overflow", "nonfinite",
          "grad_norm", "prior_grad_norm", "readout_grad_norm", "steps", "raw_ce", "raw_top1", "gauge", "gauge_spread",
          *CAP_TOTALS, "logit_absmax")
TOTALS_REDUCE = {f"{m}_cap_{k}": k for m in CAPPED for k in CAP_EXTREMES} | {"logit_absmax": "max"}


class Totals:
    """A log window's totals (`TOTALS`), float64 on the device (`t`): `fold` adds a step's, in place (a CUDA graph
    captures it), `take` reads and restarts them (each reduction's identity: 0 for a sum, -inf for a max, inf for a
    min). With `norms` (`GradNorms`), each step's pre-clip gradient norms too, one row a step (`record`, in place:
    a ring of `cap` rows, so a window longer than `cap` keeps its last `cap`), read with the totals (`take_all`)."""

    def __init__(self, device: torch.device | str, norms: GradNorms | None = None, cap: int = 0):
        start = {"max": -math.inf, "min": math.inf}
        self.init = torch.tensor([start.get(TOTALS_REDUCE.get(k), 0.0) for k in TOTALS], dtype=torch.float64,
                                 device=device)
        self.t = self.init.clone()
        self.is_max, self.is_min = (torch.tensor([TOTALS_REDUCE.get(k) == r for k in TOTALS], device=device)
                                    for r in ("max", "min"))
        if norms is not None and cap < 1:
            raise ValueError("per-step norms need a ring of at least one row")
        self.norms, self.cap = norms, cap
        self.rows = torch.zeros((cap, len(norms.cols) if norms else 0), dtype=torch.float32, device=device)
        self.n = torch.zeros((), dtype=torch.int64, device=device)

    def fold(self, now: torch.Tensor) -> None:
        t = self.t
        t.copy_(torch.where(self.is_max, torch.maximum(t, now), torch.where(self.is_min, torch.minimum(t, now), t + now)))

    def record(self, row: torch.Tensor) -> None:
        """A step's norms (`GradNorms.cols`) as the window's next row."""
        self.rows.index_copy_(0, torch.remainder(self.n, self.cap).view(1), row.view(1, -1).float())
        self.n.add_(1)

    def reset(self) -> None:
        self.t.copy_(self.init)
        self.n.zero_()

    def take_all(self) -> tuple[dict[str, float], np.ndarray]:
        """The window's totals and its steps' norm rows, in step order (the last `cap` of a longer window)."""
        tot = dict(zip(TOTALS, self.t.tolist(), strict=True))  # synchronises
        n = int(self.n)
        rows = self.rows.cpu().numpy()
        rows = np.roll(rows, -(n % self.cap), axis=0) if n > self.cap else rows[:n].copy()
        self.reset()
        return tot, rows

    def take(self) -> dict[str, float]:
        return self.take_all()[0]


def grad_group(name: str) -> str:
    """A parameter's module for the per-step gradient norms (`GradNorms`): its path to a numbered block of a
    `layers` or `blocks` list (each transformer block on its own), else to depth two, three in S's encoder."""
    parts = name.split(".")
    for i in range(1, len(parts) - 1):
        if parts[i].isdigit() and parts[i - 1] in ("layers", "blocks"):
            return ".".join(parts[: i + 1])
    return ".".join(parts[:3] if len(parts) > 3 and parts[1] == "encoder" else parts[:2])


class GradNorms(NamedTuple):
    """What a step's norm row holds (`cols`): per parameter set its pre-clip gradient norm (`set/<name>`, what the
    clip reads), then per module (`grad_group`) its gradient's norm (`mod/<group>`), over every trained parameter.
    A set a step does not train, and the modules only it holds, read NaN that step. `group`: per parameter (by id)
    its module's column."""

    cols: tuple[str, ...]
    group: dict[int, int]

    @classmethod
    def of(cls, net: nn.Module, param_sets: dict) -> GradNorms:
        trained = {id(p) for ps in param_sets.values() for p in ps.params}
        names = [(id(p), grad_group(n)) for n, p in net.named_parameters() if id(p) in trained]
        mods = list(dict.fromkeys(g for _, g in names))
        cols = (*(f"set/{k}" for k in param_sets), *(f"mod/{g}" for g in mods))
        at = {c: i for i, c in enumerate(cols)}
        return cls(cols, {i: at[f"mod/{g}"] for i, g in names})


NORMS = "grad_norms.f32"  # a run's per-step norm rows (`open_norms`)


def open_norms(out: Path, cols: tuple[str, ...]):
    """The run's per-step norms file, for appending: float32 rows (step, *cols), the columns in grad_norms.json
    (a resumed run's must be the same)."""
    head, cols = out / "grad_norms.json", ["step", *cols]
    if head.exists():
        if json.loads(head.read_text())["cols"] != cols:
            raise ValueError(f"{head} records other norm columns than this run's")
    else:
        head.write_text(json.dumps({"cols": cols, "dtype": "float32", "rows": NORMS}, indent=1) + "\n")
    return (out / NORMS).open("ab")


def read_norms(out: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """A run's per-step norms (`open_norms`): steps, rows, columns."""
    cols = json.loads((out / "grad_norms.json").read_text())["cols"]
    a = np.fromfile(out / NORMS, np.float32).reshape(-1, len(cols))
    return a[:, 0].astype(np.int64), a[:, 1:], tuple(cols[1:])


def truncate_norms(path: Path, upto: int) -> None:
    """Drops the rows of steps from `upto` on (a resumed run redoes them; a step's row is step + 1's log)."""
    if path.exists():
        cols = len(json.loads((path.parent / "grad_norms.json").read_text())["cols"])
        a = np.fromfile(path, np.float32).reshape(-1, cols)
        a[a[:, 0] < upto].tofile(path)


def summarise_norms(out: Path, window: int) -> dict:
    """The run's per-step norms summarised (`norm_summary`, in grad_norms_summary.json); the result keeps per set
    its max, largest ratio to its window's median, and spike count."""
    full = norm_summary(*read_norms(out), window=window)
    (out / "grad_norms_summary.json").write_text(json.dumps(full, indent=1) + "\n")
    return {c: {k: full[c][k] for k in ("median", "max", "max_ratio", "spikes", "nonfinite")} for c in full
            if c.startswith("set/")}


def norm_summary(steps: np.ndarray, rows: np.ndarray, cols: tuple[str, ...], *, window: int, spike: float = 5.0,
                 top: int = 5) -> dict:
    """Per column (`GradNorms.cols`) of a run's per-step norms (`rows`, one a step of `steps`; NaN where the step
    did not train it, inf where its norm was not finite): the finite norms' mean, median and max, the count of
    non-finite ones, the `top` largest steps (step, norm), and the spikes: steps over `spike` x the median of their
    log window (`window` steps, by step // window), and every non-finite step, with the largest ratio
    (None where some ratio is unbounded: a non-finite norm, or a nonzero one over a window's median of 0)."""
    out = {}
    win = steps // window
    for j, c in enumerate(cols):
        x = rows[:, j].astype(np.float64)
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        s, v, w = steps[ok], x[ok], win[ok]
        fin = np.isfinite(v)
        _, inv = np.unique(w, return_inverse=True)
        med = np.array([np.median(v[(inv == k)]) for k in range(inv.max() + 1)])[inv]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(med > 0, v / med, np.where(v > 0, np.inf, 1.0))
        over = (ratio > spike) | ~fin
        order = np.argsort(-np.where(fin, v, np.finfo(np.float64).max), kind="stable")[:top]
        r = ratio[np.isfinite(ratio)]
        out[c] = {"n": int(ok.sum()), "nonfinite": int((~fin).sum()),
                  "mean": float(v[fin].mean()) if fin.any() else None,
                  "median": float(np.median(v[fin])) if fin.any() else None,
                  "max": float(v[fin].max()) if fin.any() else None,
                  "top": [[int(s[i]), float(v[i]) if fin[i] else "inf"] for i in order], "spikes": int(over.sum()),
                  "spike_steps": [int(t) for t in s[over][:top]],
                  "max_ratio": float(r.max()) if len(r) and np.isfinite(ratio).all() else None}
    return out


def cap_record(tot: dict[str, float]) -> dict[str, float]:
    """A log window's soft-cap depths from its totals (`CAP_TOTALS`): per capped quantity (`CAPPED`) the largest
    and smallest of its valid entries before the cap, signed ({m}_max, {m}_min), the share of them over CAP_NEAR of
    the cap ("near") and over the cap ("over"), and those entries' mean |x|; nothing for a quantity with no entries
    (not reported), a mean only where its share is not 0. The largest item |logit| over every entry (logit_absmax)
    only where the item logits report no depth (the pair emission): superseded by the signed valid extremes."""
    rec = {}
    for m in CAPPED:
        n = tot[f"{m}_cap_n"]
        if not n:
            if m == "logit":
                rec["logit_absmax"] = tot["logit_absmax"]
            continue
        rec |= {f"{m}_{k}": tot[f"{m}_cap_{k}"] for k in CAP_EXTREMES}
        for k in ("near", "over"):
            c = tot[f"{m}_cap_{k}"]
            rec[f"{m}_cap_{k}_share"] = c / n
            if c:
                rec[f"{m}_cap_{k}_mean"] = tot[f"{m}_cap_{k}_abs"] / c
    return rec
def step_losses(shape: OmniShape) -> frozenset[str]:
    """The losses a step of `shape` carries (`OmniLoss`): the NLL always, the matching with units, G's CE with edits."""
    return frozenset({"nll"} | ({"units"} if shape.units else set()) | ({"edit"} if shape.edits else set()))


def nll_terms(cfg: OConfig) -> tuple[str, ...]:
    """The `OmniLoss` sums a step's NLL is made of: stream A's items ("nll", rank units); with group units the solo
    items' ("nll") and the units' truth cells' ("unit_nll"), or none without the likelihood."""
    if cfg.arm == "full" and cfg.units == "group":
        return ("nll", "unit_nll") if cfg.likelihood else ()
    return ("nll",)


def step_sets(param_sets: dict, opts: dict, shape: OmniShape) -> list[tuple[str, list, list]]:
    """(name, optimisers, parameters) of every set a step of `shape` trains: those its losses reach."""
    losses = step_losses(shape)
    return [(k, opts[k], ps.params) for k, ps in param_sets.items() if ps.losses & losses]


SCOPE = "omni:"  # the profiler scopes' prefix (`OmniStep`, `profile_parts`)
# The network's parts (`OmniModel`'s children), as the profile names them.
PARTS = {"structure": "S", "query": "Q", "emission": "E", "readout": "R", "edit": "G", "inverse": "J", "prior": "prior",
         "scalar_prior": "prior"}


class OmniStep(GraphedStep):
    """One optimisation step as a CUDA graph (`ktrain.KStep`'s, generalised): forward, the loss (module docstring),
    backward, per-set clipping, the given sets' optimisers and averages; `totals` (`Totals`) fold on the
    device. `sets`: (name, optimisers, parameters) of the sets this step trains (`step_sets`); `emas` their averages.
    Totals' grad norms: "core" (grad_norm), "prior" (prior_grad_norm), every other set's together
    (readout_grad_norm: R and the state projections). `alpha`, `gauge_weight` device tensors (no recapture): the
    matching is CE + qce_weight QCE + gauge_weight gauge (R's gauge pin, `objective.gauge`). The NLL is the sum of
    `nll_terms` (`OmniLoss`'s keys: "nll" stream A's or the solo items', "unit_nll" the units' truth cells; none:
    no likelihood term) over `nll_per`."""

    def __init__(self, fwd, sets: list[tuple[str, list, list]], emas: list[EMA], batch: StaticBatch, nll_per: float,
                 units_per: float, alpha: torch.Tensor, *, qce_weight: float = 1.0, totals: Totals | None = None,
                 pool=lambda: None, max_grad_norm: float = 1.0, warmup: int = 3,
                 gauge_weight: torch.Tensor | None = None, nll_terms: tuple[str, ...] = ("nll",)):
        super().__init__(batch, warmup, pool)
        self.nll_terms = nll_terms
        self.fwd, self.sets, self.emas, self.alpha, self.qce_weight = fwd, sets, emas, alpha, qce_weight
        self.gauge_weight = torch.zeros((), device=alpha.device) if gauge_weight is None else gauge_weight
        self.opts = [o for _, opts, _ in sets for o in opts]
        self.nll_per, self.units_per, self.max_grad_norm = nll_per, max(units_per, 1.0), max_grad_norm
        dev = alpha.device
        self.totals = Totals(dev) if totals is None else totals
        self.no_cap = cap_empty(dev)  # a capped quantity the step does not report (`cap_stats` of no entries)
        nm = self.totals.norms
        if nm is not None:  # the norm row's layout (`GradNorms`): NaN where this step trains nothing
            at = {c: i for i, c in enumerate(nm.cols)}
            self.norm_sets = torch.tensor([at[f"set/{k}"] for k, _, ps in sets if ps], device=dev)
            base = torch.full((len(nm.cols),), math.nan, device=dev)
            base[self.norm_sets] = 0
            for _, _, ps in sets:
                base[[nm.group[id(q)] for q in ps]] = 0
            self.norm_base = base
            self.norm_idx: dict[tuple, torch.Tensor] = {}  # per (set, which of its parameters have gradients)

    def _clip(self, name: str, params: list) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Clips the set's gradients to `max_grad_norm` (`clip_grad_norm_`'s ops, so its result bit for bit):
        their pre-clip norm, and with per-step norms the squares of its parameters' norms summed into their
        modules' columns."""
        have = tuple(q.grad is not None for q in params)
        grads = [q.grad for q in params if q.grad is not None]
        if not grads:
            return torch.zeros((), device=self.alpha.device), None
        if len({(g.device, g.dtype) for g in grads}) > 1:
            raise ValueError(f"set {name}'s gradients mix devices or dtypes: clip_grad_norm_ would group them")
        per = torch._foreach_norm(grads)
        total = torch.linalg.vector_norm(torch.stack(per))
        torch.nn.utils.clip_grads_with_norm_(params, self.max_grad_norm, total, foreach=True)
        nm = self.totals.norms
        if nm is None:
            return total, None
        if (name, have) not in self.norm_idx:  # an eager call's (warm-up): a capture makes no host tensors
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"set {name}'s gradients changed at capture: warm the step first")
            self.norm_idx[name, have] = torch.tensor([nm.group[id(q)] for q, h in zip(params, have, strict=True) if h],
                                                     device=total.device)
        sq = torch.zeros(len(nm.cols), device=total.device)
        return total, sq.index_add_(0, self.norm_idx[name, have], torch.stack(per).float().square())

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        # The scopes name the step's parts for `profile_parts` (CPU markers: a replay runs none of them).
        with torch.profiler.record_function(f"{SCOPE}loss"), torch.autocast("cuda", dtype=torch.bfloat16,
                                                                             cache_enabled=False):
            out = self.fwd(self.batch.views)
        zero = torch.zeros((), device=out["nll"].device)
        loss = sum(out[k] for k in self.nll_terms) / self.nll_per if self.nll_terms else zero
        if "ce" in out:
            match = out["ce"] + self.qce_weight * out["qce"] if "qce" in out else out["ce"]
            if "gauge" in out:
                match = match + self.gauge_weight * out["gauge"]
            loss = loss + (self.alpha * match + out["prior_ce"]) / self.units_per
        with torch.profiler.record_function(f"{SCOPE}backward"):
            loss.backward()
        with torch.no_grad(), torch.profiler.record_function(f"{SCOPE}optimiser"):
            clipped = {name: self._clip(name, params) if params else (zero, None) for name, _, params in self.sets}
            norms = {name: n for name, (n, _) in clipped.items()}
            if self.totals.norms is not None:
                # NaN is "not trained": a non-finite norm is recorded as inf (the run is killed for it after).
                inf = lambda x: torch.where(torch.isnan(x), math.inf, x)  # noqa: E731
                sq = [q for _, q in clipped.values() if q is not None]
                row = self.norm_base + inf(torch.stack(sq).sum(0).sqrt()) if sq else self.norm_base.clone()
                at = inf(torch.stack([norms[name] for name, _, ps in self.sets if ps]).float())
                self.totals.record(row.index_copy_(0, self.norm_sets, at))
            for opt in self.opts:
                opt.step()
            for ema in self.emas:
                ema.update()
            get = lambda k: out[k].double() if k in out else zero.double()  # noqa: E731
            norm = lambda s: norms[s].double() if s in norms else zero.double()  # noqa: E731
            others = [norms[s].double() ** 2 for s in norms if s not in ("core", "prior")]
            aux = torch.sqrt(torch.stack(others).sum()) if others else zero.double()
            bad = ~torch.isfinite(loss)
            for g in norms.values():
                bad = bad | ~torch.isfinite(g)
            now = torch.cat([
                torch.stack([get("nll"), get("n_nll"), get("unit_nll"), get("n_unit_nll"), get("ce"), get("qce"), get("prior_ce"), get("units"), get("top1"),
                             get("edge_overflow"), get("hit_overflow"), bad.double(), norm("core"), norm("prior"), aux,
                             torch.ones((), dtype=torch.float64, device=loss.device), get("raw_ce"), get("raw_top1"),
                             get("gauge"), get("gauge_spread")]),
                *(out.get(f"{m}_cap", self.no_cap) for m in CAPPED), out["logit_absmax"].double()[None]])
            self.totals.fold(now)


class GradCosine(GraphedStep):
    """The cosine between the NLL's and the matching loss's (CE + qce_weight QCE) gradients on the core
    parameters, on a batch, without a step (`cos`: cosine, |g_nll|, |g_match|), as rung 1's."""

    def __init__(self, fwd, params: list[nn.Parameter], batch: StaticBatch, nll_per: float, units_per: float, *,
                 qce_weight: float = 1.0, pool=lambda: None, nll_terms: tuple[str, ...] = ("nll",)):
        super().__init__(batch, 2, pool)
        self.nll_terms = nll_terms
        self.fwd, self.params, self.nll_per, self.units_per = fwd, params, nll_per, max(units_per, 1.0)
        self.qce_weight = qce_weight
        self.cos = torch.zeros(3, device=params[0].device)

    def _body(self) -> None:
        grads = []  # one forward per gradient (the step's compiled backward donates its buffers)
        for key in ("nll", "match"):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = self.fwd(self.batch.views)
            if key == "nll":
                loss = sum(out[k] for k in self.nll_terms) / self.nll_per
            else:
                loss = (out["ce"] + self.qce_weight * out["qce"] if "qce" in out else out["ce"]) / self.units_per
            grads.append(torch.autograd.grad(loss, self.params, allow_unused=True))
        g1, g2 = grads
        with torch.no_grad():
            pairs = [(a, b) for a, b in zip(g1, g2, strict=True) if a is not None and b is not None]
            dot = sum((a.float() * b.float()).sum() for a, b in pairs)
            n1 = torch.sqrt(sum((a.float() ** 2).sum() for a in g1 if a is not None))
            n2 = torch.sqrt(sum((b.float() ** 2).sum() for b in g2 if b is not None))
            self.cos.copy_(torch.stack([dot / (n1 * n2).clamp_min(1e-30), n1, n2]))


# -------------------------------------------------------------------------------------------------------- reads


class OmniReader(Reader):
    """Rung 1's `Reader` (S1, S2, memo; the same read sets, shapes and index) with `OmniRead` as its forward, its
    shapes `OmniShape`s carrying what the network reads (`data.ReadCollator`): the slots' raw peak counts with the
    kinetics emission, and with lattice rows each read shape's lattice capacity (the most rows any of its batches
    holds, from the prepared counts `OConfig.lattice_paths`). Q and R read a different layout (`contracts`,
    "Reads.": per query its candidate list in units of K = 1, a cell's instances in one batch): refused here rather
    than read without their parts."""

    def __init__(self, cfg: OConfig, g: Groups, hits: int, device, raw_peaks: np.ndarray | None = None,
                 with_counts: bool = True):
        self.check(cfg)
        super().__init__(cfg, g, hits, device, with_counts, cfg.read_edges())
        self.raw_peaks = raw_peaks if cfg.emission == "kinetics" else None
        if not with_counts:
            return
        caps = [0] * len(self.shapes)
        if cfg.lattice:
            kg, s1 = (odata.LatticeCounts(p) for p in cfg.lattice_paths())
            for name, rs in self.sets.items():
                n = (s1 if name.startswith("s1") else kg)(rs.i_mol, rs.i_spec)
                per = np.add.reduceat(n, np.r_[0, rs.ends[:-1]]) if len(rs.ends) else np.zeros(0, np.int64)
                for b, x in zip(rs.buckets.tolist(), per.tolist(), strict=True):
                    caps[b] = max(caps[b], int(max(x, 1)))
            caps = [-(-size_class(c, SIZE_BITS["lattice"]) // 64) * 64 if c else 0 for c in caps]  # as `canonical`
            self.layout["lattice"] = caps
        sample = kg.sample if cfg.lattice else OmniShape.lattice_sample
        if cfg.lattice:
            assert s1.sample == sample, "kgroups' and ksel's lattice counts at different sample sizes"
        self.shapes = tuple(OmniShape(**asdict(sh), raw_peaks=self.raw_peaks is not None, lattice=c, lattice_sample=sample)
                            for sh, c in zip(self.shapes, caps, strict=True))

    @staticmethod
    def check(cfg: OConfig) -> None:
        if cfg.query or cfg.readout:
            raise ValueError("reads of Q or R arms are per query (`QueryReader`): --read-layout query")

    def graphs(self, net: OmniModel, pool) -> None:
        super().graphs(net, pool)
        self.collate = {k: [odata.ReadCollator(rs.store, rs.spectra, sh, self.raw_peaks) for sh in self.shapes]
                        for k, rs in self.sets.items()}

    def warm_buffers(self, warmup: startup.Warmup | None = None):
        for fp32, names in ((False, self.sets), (True, ("s1_own",) if self.cfg.fp32_reads else ())):
            for k, shape in enumerate(self.shapes):
                for name in names:
                    rs = self.sets[name]
                    if not (hit := np.flatnonzero(rs.buckets == k)).size:
                        continue
                    if warmup is not None:
                        buf = warmup.load(startup.read_key(fp32, k), shape.layout()[1])
                    else:
                        a, e = (int(rs.ends[hit[0] - 1]) if hit[0] else 0), int(rs.ends[hit[0]])
                        collate = (self.collate[name][k] if hasattr(self, "collate")
                                   else odata.ReadCollator(rs.store, rs.spectra, shape, self.raw_peaks))
                        buf = collate(rs.i_mol[a:e], rs.i_spec[a:e])["buf"]
                    yield fp32, k, buf
                    break

    def warm_inputs(self, warmup: startup.Warmup | None = None, fp32: bool | None = None
                    ) -> list[tuple[GraphedForward, torch.Tensor]]:
        """Each read graph's warm-up batch (`prewarm`'s calls) but those warmed already; with `fp32`, the graphs of
        that precision alone."""
        inputs = []
        for is32, k, buf in self.warm_buffers(warmup):
            if fp32 is not None and is32 != fp32:
                continue
            graph = (self.fp32 if is32 else self.bf16)[k]
            assert graph is not None, f"missing graph for reader bucket {k}, fp32={is32}"
            if graph.calls < graph.warmup:  # a graph held from an earlier fit (`graphs`) is warm already
                inputs.append((graph, buf))
        return inputs

    def _compiled(self, net: OmniModel, shape):
        read = OmniRead(net, shape, self.hits)
        return read, compile_static(read, self.cfg.compile_mode)


class QueryRead(OmniRead):
    """`OmniRead` on a per-query read batch (`data.QueryReadCollator`), with each unit cell's score summed on the
    device (`OmniModel.scores`' parts): "cell_ll" its rho-weighted log-likelihood, "cell_r" R's logit (0 with R
    off; R_cell alone with R's list term, whose R_list the reader adds per query: `QueryLayout._run_q`). Their sum is the raw score s(i, c) = ll + r that training's candidate direction centres and the decision
    rule ranks (`objective`)."""

    def _forward_tensor(self, v):
        res = super()._forward_tensor(v)
        cells = self.shape.cells
        ll = res["spec_ll"]
        if "log_rho" in res:  # the instance's slot is its i_spec (`data.write_slots`)
            ll = ll * torch.exp(res["log_rho"].float())[v["i_spec"].long()]
        res["cell_ll"] = cell_sum(ll, v["i_cell"], cells)
        res["cell_r"] = res["readout"].float() if "readout" in res else torch.zeros(cells, device=ll.device)
        return res


class QueryLayout:
    """The per-query read machinery over named read sets (`qsets`: `data.QueryReadSet`s, each with its cost tables in
    `cts`), for a subclass that sets them and `cfg`, `hits`, `device` and `raw_peaks`: one unit shape fitted over
    every set (`_fit`), `read_shapes` read graphs bucketed by fragment chunks, under `amp_dtype` autocast (bf16, as
    training reads) and, for the sets in `fp32_sets`, fp32 (`graphs`), and a set's pass (`_run_q`). `QueryReader` holds rung 1's read sets;
    `casmi.omni.evaluate.TableReader` a candidate table's."""

    fp32_sets: tuple[str, ...] = ()
    amp_dtype: torch.dtype = torch.bfloat16

    def _fit(self, cfg: OConfig, family: oshapes.ShapeFamily | None = None) -> None:
        """One unit shape over every set (`ktrain.stream_caps` at `eval_pairs`; the token rows any one unit needs),
        each set packed under it, then `read_shapes` shapes bucketed by fragment chunks (`Reader`'s). The batches are
        packed under the fitted shape and laid out in its size classes (`kpack.canonical`; each bucket's chunks and
        rows `size_class`es of its batches' needs), so read sets whose fits differ by a little (another fold, a
        rebuilt table, a sibling arm's) compile the same graphs and reuse them from the caches.

        `family` (`casmi.omni.shapes`): the sets read in its shapes instead, grown where they need more (the fitted
        caps and the canonical shape by max, the ladder's top bucket by what no bucket holds), so a table that fits
        it compiles nothing new. The family the sets read under is `self.family` (None without one)."""
        up = lambda x: -(-int(max(x, 1)) // 64) * 64  # noqa: E731
        caps = np.maximum.reduce([stream_caps(self.cts[n], [rs.parts()], cfg.eval_pairs, cfg.shape_quantile)
                                  for n, rs in self.qsets.items()])
        units = int(caps[-1])
        fitted = OmniShape.from_caps(caps_dict(caps), cfg.row_len, cfg.chunk_len, units=units, cands=cfg.cands,
                                     members=1, queries=up(units) if cfg.query else 0,
                                     raw_peaks=cfg.emission == "kinetics")
        rows = max(odata.unit_rows_of(rs.row, rs.u_off, self.cts[n], cfg.row_len) for n, rs in self.qsets.items())
        if rows > fitted.rows:  # chunks carry a row's padding each (`RaggedShape.from_caps`)
            fitted = replace(fitted, rows=rows, atoms=rows * cfg.row_len, chunks=fitted.chunks + rows - fitted.rows)
        if family is not None and family.fitted is not None:
            fitted = oshapes.merge(family.fitted, fitted)
        need = {}
        for n, rs in self.qsets.items():
            ct = self.cts[n]
            ends, _, over = pack_items(ct, *rs.parts(), fitted.unit_limits(), fitted.rows, cfg.row_len)
            assert not over.any(), f"a unit of read set {n} alone exceeds the read shape"
            rs.ends = ends
            nu = len(rs)
            z = np.zeros(0, np.int64)
            need[n] = ktrain._combined_layout(np.zeros(len(ends), np.int64), z, ends, np.arange(nu), np.arange(nu),
                                              rs.u_off, rs.row, ct.atoms, ct.frags, cfg.row_len, cfg.chunk_len,
                                              fitted.rows + 64)
            assert (need[n][:, 0] > 0).all(), "a read batch's molecules do not place as packed"
        # Slots are per (query, spectrum) (`data.write_slots`), the packer's spectra distinct ones: the shape holds
        # the most any batch needs of either.
        slots = peaks = 0
        for rs in self.qsets.values():
            npk = np.diff(rs.spectra.off).astype(np.int64)
            for b in range(len(rs.ends)):
                ia, ie = rs.instances(b)
                a, e = rs.batch(b)
                uq = np.repeat(rs.u_query[a:e], np.diff(rs.item_off[a : e + 1]))
                key = np.unique((uq << 32) | rs.i_spec[ia:ie]) if cfg.query else np.unique(rs.i_spec[ia:ie])
                sp = key & 0xFFFFFFFF
                slots, peaks = max(slots, len(sp)), max(peaks, int(npk[sp].sum()))
        shape = canonical(replace(fitted, uspectra=max(fitted.uspectra, slots), upeaks=max(fitted.upeaks, peaks)),
                          READ_SNAPPED)
        if cfg.query:
            shape = replace(shape, queries=up(size_class(shape.units, SIZE_BITS["queries"])))
        classed = {n: size_class(nd[:, 1], SIZE_BITS["chunks"]) for n, nd in need.items()}
        every, every_class = np.concatenate(list(need.values())), np.concatenate(list(classed.values()))
        if family is not None and family.chunks:
            # Canonical sizes stay canonical under max: the merge is a canonical shape holding both. A ladder short of
            # `read_shapes` buckets (fitted to a small first table) is refitted over its buckets and these batches;
            # a full one grows its top bucket alone, so its other graphs stay valid.
            family = replace(family, fitted=fitted, shape=oshapes.merge(family.shape, shape))
            family = (family.rebucket(every_class, every[:, 0], cfg.read_shapes) if len(family.chunks) < cfg.read_shapes
                      else family.grow_ladder(every_class, every[:, 0]))
        else:
            chunks = bucket_caps(every_class, cfg.read_shapes)
            bucket = np.searchsorted(chunks, every_class)
            rows = [int(size_class(int(every[bucket == b, 0].max()), SIZE_BITS["rows"])) for b in range(len(chunks))]
            if family is not None:
                family = replace(family, fitted=fitted, shape=shape, chunks=tuple(map(int, chunks)), rows=tuple(rows))
            else:
                family = oshapes.ShapeFamily(oshapes.key(cfg), fitted, shape, tuple(map(int, chunks)), tuple(rows))
        self.family, self.shape, self.shapes = family, family.shape, family.shapes()
        for n, rs in self.qsets.items():
            rs.buckets = family.assign(classed[n], need[n][:, 0])
            assert (rs.buckets >= 0).all(), "a read batch fits no bucket of the grown family"
        chunks, bucket = np.asarray(family.chunks), np.concatenate([rs.buckets for rs in self.qsets.values()])
        self.layout = {"chunks": chunks.tolist(), "rows": [sh.rows for sh in self.shapes], "units": self.shape.units,
                       "batches": {n: len(rs.ends) for n, rs in self.qsets.items()},
                       "chunks_needed_mean": float(every[:, 1].mean()), "chunks_padded_mean": float(chunks[bucket].mean())}

    def graphs(self, net: OmniModel, pool) -> None:
        """Per read shape an `amp_dtype` read graph, and an fp32 one for the shapes the batches of `fp32_sets` take; with
        R's list term, its head for the reads' post pass (`_run_q`: the same module, so an applied average reads).
        The graphs are held per (network, shape, hits, precision): called again on the same network (a refit under a
        shape family, `_fit`), a shape it already has keeps its graph, compiled and captured, and only new shapes
        compile; another network's graphs, and those of a precision this call does not read, are dropped."""
        fp32 = {int(b) for n in self.fp32_sets for b in self.qsets[n].buckets}
        self.list_head = net.readout.lists if net.cfg.readout_list else None
        held = getattr(self, "_held", {})
        dtypes = {self.amp_dtype, *((torch.float32,) if fp32 else ())}
        # Only this network's, in the shapes and window rows read now, at the precisions this call reads: the rest
        # (another network's, a shape a family grew past) are freed before anything new captures.
        now = set(self.shapes)
        held = self._held = {k: g for k, g in held.items()
                             if k[0] is net and k[1] in now and k[2] == self.hits and k[3] in dtypes}
        batches = {}  # one batch buffer a shape, which its graphs of either precision read

        def graph(shape, dtype):
            k = (net, shape, self.hits, dtype)
            if k not in held:
                batch = batches.get(shape) or next((g.batch for (_, s, *_), g in held.items() if s == shape), None)
                batches[shape] = batch = batch or StaticBatch(shape, self.device)
                held[k] = GraphedForward(*self._compiled(net, shape), batch, dtype, pool=pool)
            return held[k]

        self.amp = [graph(shape, self.amp_dtype) for shape in self.shapes]
        self.fp32 = [graph(shape, torch.float32) if b in fp32 else None for b, shape in enumerate(self.shapes)]
        self.qcollate = {n: [odata.QueryReadCollator(rs.store, rs.spectra, sh, self.raw_peaks_of(n)) for sh in self.shapes]
                         for n, rs in self.qsets.items()}

    def raw_peaks_of(self, name: str) -> np.ndarray | None:
        """Read set `name`'s raw peak count per spectrum (None when the shapes carry none): one store's, `raw_peaks`."""
        return self.raw_peaks

    def warm_buffers(self, warmup: startup.Warmup | None = None):
        unread = getattr(self, "unread_sets", ())  # sets no read runs (`QueryReader`: kg without `kg_reads`)
        for fp32, names in ((False, [n for n in self.qsets if n not in unread]), (True, self.fp32_sets)):
            for k, shape in enumerate(self.shapes):
                for name in names:
                    rs = self.qsets[name]
                    if not (hit := np.flatnonzero(rs.buckets == k)).size:
                        continue
                    if warmup is not None:
                        buf = warmup.load(startup.read_key(fp32, k), shape.layout()[1])
                    else:
                        collate = (self.qcollate[name][k] if getattr(self, "qcollate", None) is not None
                                   else odata.QueryReadCollator(rs.store, rs.spectra, shape, self.raw_peaks_of(name)))
                        buf = collate(rs, int(hit[0]))["buf"]
                    yield fp32, k, buf
                    break

    def warm_inputs(self, warmup: startup.Warmup | None = None, fp32: bool | None = None
                    ) -> list[tuple[GraphedForward, torch.Tensor]]:
        """Each read graph's warm-up batch (`prewarm`'s calls) but those warmed already; with `fp32`, the graphs of
        that precision alone."""
        inputs = []
        for is32, k, buf in self.warm_buffers(warmup):
            if fp32 is not None and is32 != fp32:
                continue
            graph = (self.fp32 if is32 else self.amp)[k]
            assert graph is not None, f"missing graph for reader bucket {k}, fp32={is32}"
            if graph.calls < graph.warmup:  # a graph held from an earlier fit (`graphs`) is warm already
                inputs.append((graph, buf))
        return inputs

    def _compiled(self, net: OmniModel, shape):
        read = QueryRead(net, shape, self.hits)
        return read, compile_static(read, self.cfg.compile_mode)

    def _run_q(self, name: str, fwds: list, glob_rows: np.ndarray | None = None) -> dict:
        """Every batch of set `name` (collated in place by `cfg.workers` processes: `BatchRing`) by `fwds` (a graph a
        read shape): per instance (the set's order) its
        log-likelihood and gate; per cell id its score and the score's R parts, "r_cell" and "r_list" (NaN and 0 for
        ids not in the set; the rest of the score is the rho-weighted log-likelihood); per store row its prior and,
        for `glob_rows`, its state; the overflow count. Outputs stay on the device until the pass ends.

        With R's list term the graphs' scores carry R_cell alone: each batch's list inputs ("list_*") go to a
        `readout.ListReads` under their caller ids (cell; query and spectrum: a list peak is one query's), which
        adds R_list per query once its last batch is read (queries are consecutive in batch order). Then "lists"
        is its diagnostic per query (query, cells, sd, sd shuffled; `ListReads`), else None."""
        rs, C = self.qsets[name], self.cfg.cands
        nb = len(rs.ends)
        lls, gates, scores, rs_, mol_ids, priors, want_ids, globs = [], [], [], [], [], [], [], []
        over = torch.zeros((), dtype=torch.int64, device=self.device)
        collates = self.qcollate[name]
        sizes = np.array([collates[k].nbytes for k in rs.buckets[:nb].tolist()], np.int64)

        def fill(b: int, buf: np.ndarray) -> None:
            collates[int(rs.buckets[b])](rs, b, buf)

        def ahead(b: int) -> None:
            ia, ie = rs.instances(b)
            collates[int(rs.buckets[b])].base.read_ahead(rs.i_mol[ia:ie], rs.i_spec[ia:ie])

        ring = BatchRing(sizes, fill, max(self.cfg.workers, 1), self.device, ahead=ahead)
        lists = None if self.list_head is None else ListReads(self.list_head)
        if lists is not None:
            dev = lambda x: torch.from_numpy(np.asarray(x, np.int64)).to(self.device)  # noqa: E731
            i_query = np.repeat(rs.u_query, np.diff(rs.item_off))
            past = int(rs.u_query.max()) + 1 if len(rs) else 0  # after the last batch every query is complete
        for b, buf in ring:
            out = fwds[int(rs.buckets[b])](buf)
            ia, ie = rs.instances(b)
            a, e = rs.batch(b)
            mols, _ = odata.first_unique(rs.i_mol[ia:ie])
            lls.append(out["spec_ll"][: ie - ia].float().clone())
            gates.append(out["gate"][: ie - ia].float().clone())
            scores.append((out["cell_ll"] + out["cell_r"])[: (e - a) * C].clone())
            rs_.append(out["cell_r"][: (e - a) * C].clone())
            mol_ids.append(mols)
            priors.append(out["prior"][: len(mols)].float().clone())
            if glob_rows is not None:
                want = np.flatnonzero(np.isin(mols, glob_rows))
                if len(want):
                    want_ids.append(mols[want])
                    globs.append(out["glob"][torch.from_numpy(want).to(self.device, non_blocking=True)])
            if lists is not None:
                live = out["list_cell"] < self.shape.cells  # the rest: padding instance peaks
                inst = out["list_inst"][live]
                lists.add(int(rs.u_query[a]), int(rs.u_query[e]) if e < len(rs) else past,
                          cell=dev(rs.i_cell[ia:ie])[inst], query=dev(i_query[ia:ie])[inst],
                          spectrum=dev(rs.i_spec[ia:ie])[inst], pos=out["list_pos"][live],
                          log_mass=out["list_log_mass"][live], explained=out["list_explained"][live],
                          own=out["list_own"][live], w=out["list_w"][live])
            over += out["edge_overflow"].long() + out["hit_overflow"].long()
        ll = torch.cat(lls).cpu().numpy() if lls else np.zeros(0, np.float32)
        gate = torch.cat(gates).cpu().numpy() if gates else np.zeros(0, np.float32)
        grid, rgrid = [x.cpu().numpy() for x in scores], [x.cpu().numpy() for x in rs_]
        score = np.full(int(rs.cell.max()) + 1 if len(rs.cell) else 0, np.nan, np.float64)
        r_cell, r_list = np.full_like(score, np.nan), np.zeros_like(score)
        for b in range(nb):
            ids, pos = rs.cells_of(b)
            score[ids] = grid[b][pos]
            r_cell[ids] = rgrid[b][pos]
        diag = None
        if lists is not None:
            ids, listed, diag = (x.cpu().numpy() for x in lists.result())
            score[ids] += listed
            r_list[ids] = listed
        prior = dict(zip(np.concatenate(mol_ids).tolist(), torch.cat(priors).cpu().tolist(), strict=True)) if priors else {}
        glob = dict(zip(np.concatenate(want_ids).tolist(), torch.cat(globs).cpu().numpy(), strict=True)) if globs else {}
        return {"ll": ll, "gate": gate, "score": score, "r_cell": r_cell, "r_list": r_list, "prior": prior, "glob": glob,
                "over": int(over), "lists": diag, "loader_wait_s": ring.waited}


class QueryReader(QueryLayout, Reader):
    """Rung 1's reads (S1's own and donor reads, S2, memorisation, probes, the fp32 agreement; the same raw read,
    `casmi.e2s.kread`, so `summarise` reads it unchanged) in the per-query layout (`contracts`, "Reads.";
    `data.QueryReadSet`): a query is one S1 read (query q under read r: its own spectra, or donor r's), one S2 or
    memorisation member; its candidates are its cells. Per cell the score is s = sum_x rho_x ll(x) + R (`QueryRead`;
    rung 1's plain sum with Q and R off), and the NLL guard's spectra read their plain log-likelihood. Sets: "s1"
    (every S1 read, `amp_dtype`: bf16), "s1_own" (read 0 alone, fp32), "kg" (S2 and memo), and with `fast_reads` "s1_fast" (a
    fixed, e180-stratified share of S1's queries, every read of each: `fast_queries`).

    The swap read every arm is gated on keeps the window rows in donor reads (`ktrain.s1_terms`' keep_window): with
    R's list term a cell's score reads its whole list, so the swap must change the spectra alone, not the list too;
    every other score reads its cell alone and is the same either way. "s1" keeps them (the full reads, so the last
    read's swap gate is the kept-window one, comparable across arms); "s1_fast" drops them as rung 1's reads do (the
    window is a third of the donor reads' terms: fast reads keep their time and their swap is a trend, not a gate).
    "s1_own" is read (fp32: its graphs, its pass) only with `fp32_reads`, and fitted under the read shapes either way,
    so the setting changes no bf16 graph."""

    def __init__(self, cfg: OConfig, g: Groups, hits: int, device, raw_peaks: np.ndarray | None = None):
        super().__init__(cfg, g, hits, device, with_counts=False, edges=cfg.read_edges())
        self.fp32_sets = ("s1_own",) if cfg.fp32_reads else ()
        self.kg_reads = cfg.kg_reads
        self.unread_sets = () if cfg.kg_reads else ("kg",)
        # Read shapes carry raw peak counts for the kinetics emission (its cut flag) and for Q (`OmniShape.raw_peaks`).
        self.raw_peaks = raw_peaks if cfg.emission == "kinetics" or cfg.query else None
        R, C = self.n_reads, cfg.cands
        t, lists = self.terms, self.lists
        cell, read = t["cell"].to_numpy(), t["read"].to_numpy()
        self.cell_q = lists["q"].to_numpy().astype(np.int64)
        self.is_true = lists["is_true"].to_numpy()

        def query_cells(t: pl.DataFrame) -> odata.QueryCells:  # cell c under read r: id c R + r, query q(c) R + r
            c, r = t["cell"].to_numpy(), t["read"].to_numpy()
            return odata.QueryCells.of_terms(c * R + r, self.cell_q[c] * R + r, t["row"].to_numpy(),
                                             t["spectrum"].to_numpy())

        s1, kept = query_cells(t), query_cells(ktrain.s1_terms(lists, self.queries, R, keep_window=True))
        # The NLL guard's spectra (`Reader.__call__`'s "nll"): the truths' own (cell, spectrum), in term order.
        own_true = (read == 0) & self.is_true[cell]
        self.nll_keys = ktrain.keys_of(cell[own_true], t["spectrum"].to_numpy()[own_true])
        assert (np.diff(self.nll_keys) > 0).all(), "the guard's spectra are not in (cell, spectrum) order"
        self.fast_q = self.fast_queries(cfg.fast_reads) if cfg.fast_reads else None
        n2 = int(self.s2_terms["cell"].max()) + 1 if len(self.s2_terms) else 0  # memo's ids follow every S2 id
        n2m = len(self.s2_m)
        s2t, mt = self.s2_terms, self.memo_terms
        kg = odata.QueryCells.of_terms(np.r_[s2t["cell"].to_numpy(), n2 + mt["cell"].to_numpy()],
                                       np.r_[s2t["m"].to_numpy(), n2m + mt["m"].to_numpy()],
                                       np.r_[s2t["row"].to_numpy(), mt["row"].to_numpy()],
                                       np.r_[s2t["spectrum"].to_numpy(), mt["spectrum"].to_numpy()])
        self.n_s2 = n2
        kg_edges, s1_edges = cfg.read_edges()
        s1_rs, kg_rs = self.sets["s1"], self.sets["kg"]
        cts = {"s1": CostTables(s1_rs.store, s1_rs.spectra, s1_edges), "kg": CostTables(kg_rs.store, kg_rs.spectra, kg_edges)}
        cells = {"s1": kept, "s1_own": s1.take(s1.cell % R == 0), "kg": kg}
        if self.fast_q is not None:
            cells["s1_fast"] = s1.take(self.fast_q[s1.query // R])
        # The test-conformed np read (`conformed_terms`): its own set, a query's spectra being fewer.
        conf = self.conformed_terms(cell, read, t["spectrum"].to_numpy(), t["row"].to_numpy(), s1_rs.spectra)
        if len(conf[0]):  # S1 has non-e180 queries
            cells["s1_conf"] = odata.QueryCells.of_terms(*conf)
        self.qsets, self.cts = {}, {}
        for name, qc in cells.items():
            src = "kg" if name == "kg" else "s1"
            rs = self.sets[src]
            self.qsets[name] = odata.QueryReadSet(name, rs.store, rs.spectra, qc, C)
            self.cts[name] = cts[src]
        self._fit(cfg)
        self.layout["fast_queries"] = int(self.fast_q.sum()) if self.fast_q is not None else 0

    def conformed_terms(self, cell, read, spectrum, row, spectra: PackedSpectra) -> tuple[np.ndarray, ...]:
        """The test-conformed np read's terms (cell, query, row, spectrum; the leakage audit's finding 2): S1's
        non-e180 queries under their own spectra, each query's spectra those of one or three collision energies
        (the test's acquisitions) where it has any, else all. Its m/z need no rounding: S1's peaks are on the
        test's 1e-4 grid already. Cells and queries keep their S1 ids (read 0)."""
        R = self.n_reads
        e180 = self.queries["e180"].to_numpy().astype(bool)
        n_ce = np.isfinite(np.asarray(spectra.ce)).sum(1)
        q = self.cell_q[cell]
        own = (read == 0) & ~e180[q]
        c, qq, sp, rw = cell[own], q[own], spectrum[own], row[own]
        test_like = np.isin(n_ce[sp], (1, 3))
        has = np.bincount(qq, weights=test_like, minlength=len(e180)) > 0
        keep = test_like | ~has[qq]
        return c[keep] * R, qq[keep] * R, rw[keep], sp[keep]

    def fast_queries(self, share: float) -> np.ndarray:
        """Per S1 query whether the fast reads read it: `share` of the e180 queries and of the rest, a fixed draw."""
        e180 = self.queries["e180"].to_numpy().astype(bool)
        keep = np.zeros(len(e180), bool)
        rng = np.random.default_rng(0)
        for part in (np.flatnonzero(e180), np.flatnonzero(~e180)):
            keep[rng.permutation(part)[: max(1, round(share * len(part)))]] = True
        return keep

    def _s1(self, name: str, fwds: list) -> tuple[dict, dict]:
        """S1's raw fields from set `name` (NaN where the set does not read; the guard's spectra too)."""
        r = self._run_q(name, fwds)
        rs, R = self.qsets[name], self.n_reads
        cells = self.lists.height
        u = np.full(cells * R, np.nan, np.float64)
        u[: len(r["score"])] = r["score"][: cells * R]
        own = rs.i_cell % R == 0
        lc = rs.i_cell[own] // R
        n_own = np.bincount(lc, minlength=cells)
        gate = np.where(n_own > 0, np.bincount(lc, weights=r["gate"][own], minlength=cells) / np.maximum(n_own, 1), np.nan)
        nll = np.full(len(self.nll_keys), np.nan, np.float32)
        key = ktrain.keys_of(lc, rs.i_spec[own])
        at = np.minimum(np.searchsorted(self.nll_keys, key), max(len(self.nll_keys) - 1, 0))
        hit = self.nll_keys[at] == key
        nll[at[hit]] = -r["ll"][own][hit]
        res = {"s1_u": u.reshape(cells, R).astype(np.float32), "s1_gate": gate.astype(np.float32),
               "s1_prior": np.array([r["prior"].get(x, np.nan) for x in self.lists["row"].to_list()], np.float32),
               "nll": nll, "overflow": np.int64(r["over"])}
        if r["lists"] is not None:  # R_list's spread per S1 read (`list_summary`)
            res["s1_lists"] = r["lists"]
        return res, r

    @torch.no_grad()
    def __call__(self, full: bool = True, fast: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        """`Reader.__call__`'s raw read and probe states; `fast` (not with `full`): S1 on the fast set alone, its
        fields over every cell (NaN off the set: `kread.s1_subset` takes the set's)."""
        assert not (full and fast)
        t0 = time.monotonic()
        res, r1 = self._s1("s1_fast" if fast else "s1", self.amp)
        res["seconds"] = np.array([time.monotonic() - t0])
        if not full:
            assert res["overflow"] == 0, "a read batch overflowed"
            return res, None
        R, cells = self.n_reads, self.lists.height
        t1 = time.monotonic()
        rk = self._run_q("kg", self.amp, glob_rows=self.probe_rows) if self.kg_reads else None
        t2 = time.monotonic()
        res |= {"overflow": np.int64(res["overflow"] + (rk["over"] if rk else 0)), "seconds": np.array([t1 - t0, t2 - t1])}
        if self.fp32_sets:
            r32, rf = self._s1("s1_own", self.fp32)
            s1, own = self.qsets["s1"], self.qsets["s1_own"]
            k1 = ktrain.keys_of(s1.i_cell, s1.i_spec)
            k32 = ktrain.keys_of(own.i_cell, own.i_spec)
            o1 = np.argsort(k1)
            at = o1[np.searchsorted(k1, k32, sorter=o1)]
            assert (k1[at] == k32).all()
            res |= {"s1_u32": r32["s1_u"][:, 0], "nll32": r32["nll"],
                    "ll_absdiff_max": np.float32(np.max(np.abs(rf["ll"] - r1["ll"][at]))),
                    "overflow": np.int64(res["overflow"] + r32["overflow"]),
                    "seconds": np.r_[res["seconds"], time.monotonic() - t2]}
        if "s1_conf" in self.qsets:
            rc = self._run_q("s1_conf", self.amp)
            conf = np.full(cells * R, np.nan)
            conf[: len(rc["score"])] = rc["score"][: cells * R]
            res["s1_conf_u"] = conf.reshape(cells, R)[:, 0].astype(np.float32)
            res["overflow"] = np.int64(res["overflow"] + rc["over"])
        assert res["overflow"] == 0, "a read batch overflowed"
        if rk is None:
            return res, None
        kg = self.qsets["kg"]
        for name, terms, off in (("s2", self.s2_terms, 0), ("memo", self.memo_terms, self.n_s2)):
            nc = int(terms["cell"].max()) + 1
            res[f"{name}_u"] = rk["score"][off : off + nc].astype(np.float32)
            mine = (kg.i_cell >= off) & (kg.i_cell < off + nc)
            c = kg.i_cell[mine] - off
            res[f"{name}_gate"] = (np.bincount(c, weights=rk["gate"][mine], minlength=nc)
                                   / np.maximum(np.bincount(c, minlength=nc), 1)).astype(np.float32)
        res["s2_prior"] = np.array([rk["prior"][x] for x in self.index_rows("s2")], np.float32)
        glob = np.stack([rk["glob"][x] for x in self.probe_rows.tolist()]).astype(np.float32)
        del cells, R
        return res, glob


def list_summary(diag: np.ndarray, reads: int | None = None) -> dict:
    """R_list's spread across a list's candidates (`readout.ListReads`' diagnostic: per query its cells, the SD of
    R_list over them as read and with each candidate's evidence shuffled over its spectrum's peaks), over the queries
    of two or more cells: the median of each SD and the ratio of the medians, shuffled to read. The shuffled SD is the
    part that needs no peak-by-peak pairing (counts and mass distributions), which the matching's centring leaves
    least constrained; a ratio near 1 says R_list mostly reads that. With `reads` (S1's query ids q R + r), apart for
    own reads (r = 0) and donor reads."""
    def one(d: np.ndarray) -> dict:
        d = d[d[:, 1] >= 2]
        if not len(d):
            return {"queries": 0}
        sd, sh = float(np.median(d[:, 2])), float(np.median(d[:, 3]))
        return {"queries": len(d), "cells_median": float(np.median(d[:, 1])), "sd_median": sd,
                "sd_shuffled_median": sh, "shuffled_ratio": sh / sd if sd > 0 else float("nan")}

    if reads is None:
        return one(diag)
    own = diag[:, 0].astype(np.int64) % reads == 0
    return {"own": one(diag[own]), "donor": one(diag[~own])}


def conformed_summary(index: dict, raw: dict) -> dict:
    """The test-conformed np read (`QueryReader.conformed_terms`) against the same queries' own read (all their own
    spectra): own RR with every rival ("all", sel's), each query's and the paired delta. Reads without the field
    have none."""

    q, true, kind = index["s1_q"], index["s1_true"].astype(bool), index["s1_kind"]
    nq = len(index["s1_e180"])
    riv = np.isin(kind, kread.RIVALS["all"])
    out = {}
    for name, u in (("conformed", raw["s1_conf_u"]), ("own", raw["s1_u"][:, 0])):
        better, tied, ok = kread.ranks(u.astype(np.float64), q, true, riv, nq)
        out[name] = np.where(ok, kread.rr_top1(better, tied)[0], np.nan)
    read = np.zeros(nq, bool)
    read[q[true & np.isfinite(raw["s1_conf_u"])]] = True
    conf, own = np.where(read, out["conformed"], np.nan), np.where(read, out["own"], np.nan)
    return {"queries": int(read.sum()), "rr": float(np.nanmean(conf)), "rr_own_spectra": float(np.nanmean(own)),
            "vs_own": kread.paired(conf, own)}


# ------------------------------------------------------------------------------------------------------ logging


TRAIN_TAGS = ktrain.TRAIN_TAGS | {"qce": "train/qce", "readout_grad_norm": "train/readout_grad_norm",
                                  "raw_ce": "train/raw_ce", "raw_top1": "train/raw_top1", "unit_nll": "train/unit_nll",
                                  "neg_bare_share": "train/neg_bare_share", "gauge": "train/gauge",
                                  "gauge_spread": "train/gauge_spread", "gauge_weight": "train/gauge_weight",
                                  "instances_per_s": "perf/instances_per_s", "nll_epochs": "perf/epochs",
                                  "unit_epochs": "perf/unit_epochs"} | {
    f"{m}_cap_{k}_{s}": f"train/{m}_cap_{k}_{s}" for m in CAPPED for k in ("near", "over") for s in ("share", "mean")} | {
    f"{m}_{k}": f"train/{m}_{k}" for m in CAPPED for k in CAP_EXTREMES}


def train_scalars(rec: dict) -> dict[str, float]:
    return {tag: float(rec[k]) for k, tag in TRAIN_TAGS.items() if k in rec} | {"perf/steps_per_s": 1e3 / rec["ms_per_step"]}


class OmniBoard(ktrain.Board):
    """Rung 1's TensorBoard writer (its tags; reads under val/ and read/), with the omni losses: rebuilt from the
    JSONL logs when opened, as rung 1's; logit_absmax described as superseded."""

    LOGS = (("log.jsonl", train_scalars), ("reads.jsonl", read_scalars))
    DESCRIPTIONS = {
        "train/logit_absmax": "Superseded by train/logit_max and train/logit_min: the signed extremes of the valid "
        "item logits before the cap. This is the largest |logit| over every entry, padding columns included; where "
        "those are logged (the kinetics emission) it is not, so it shows runs from before them and the pair "
        "emission's.",
    }

    def train(self, rec: dict) -> None:
        self.add(rec, train_scalars)


# ---------------------------------------------------------------------------------------------------- the run


class _Killed(Exception):
    pass


# The exit status of a `train` stage whose run a kill line stopped (result.json "status": "killed"), so mlq records
# the attempt as failed and `--after-success` dependents (a scoring job, the next stage of a chain) don't run against
# a run that never finished. Culled and paused runs exit 0: a cull is the ladder's verdict on a finished read, and a
# pause is resumed.
EXIT_KILLED = 3


class _Paused(Exception):
    """`OConfig.stop_after` passed: the live state is checkpointed at the step, for `--resume`."""


@dataclass
class Inputs:
    """What a run reads: the configuration of fwd-v2's trainer, the model config, the groups, store, lists and
    plan."""

    cfg: OConfig  # sized (`OConfig.sized`): the run's steps, reads and cull from its plan
    tcfg: object
    model_cfg: object
    omni_cfg: OmniConfig
    g: Groups
    store: PackedStore
    spectra: PackedSpectra
    lists: odata.Lists | None
    plan: odata.OmniPlan
    hits: int
    raw_peaks: np.ndarray | None = None
    # The groups the reads index, without the training exclusion (`OConfig.exclude`): a read is no training, and
    # reading the same sets as every earlier run keeps their reads pairable (`ktrain.same_index`). None: `g`.
    read_g: Groups | None = None
    # Per S1 query, whether the run's exclusion holds its truth (`kread.s1_held`; None: no exclusion). A guarded
    # run's reads are also reported without those queries, where it pairs with unguarded runs (theirs: `kread
    # --held-free`).
    s1_held: np.ndarray | None = None
    # The acquisition augmentation (`OConfig.acquire`): training collates apply it; the reads read as recorded.
    acquire: Acquire | None = None
    fit: dict | None = None

    @property
    def reads(self) -> Groups:
        return self.g if self.read_g is None else self.read_g


def plan_digests(info: dict) -> tuple:
    """What identifies a plan's streams (its info's digests): a resumed run must see the same."""
    return info["nll"]["digest"], info.get("rank", {}).get("digest"), info.get("units", {}).get("digest")


def fit_binding(cfg: OConfig) -> dict | None:
    """Check the audited physical rows before admitting a sealed fit."""
    if not cfg.sealed_fit:
        return None
    path = Path(cfg.sealed_fit)
    manifest = json.loads(path.read_text())
    if manifest.get("format") != "omni-kinetic-fit-v1" or manifest.get("zero_exposure") is not True:
        raise ValueError(f"{path}: no audited zero-exposure fit")
    groups, sel = Path(cfg.groups), Path(cfg.sel)
    files = {"members": groups / "members.parquet", "cands": groups / "cands.parquet",
             "mined": Path(cfg.mined), "s2": sel / "s2.parquet",
             "spectra_offsets": groups / "spectra/off.npy"}
    if {name: receipt.file_digest(file) for name, file in files.items()} != manifest.get("training"):
        raise ValueError(f"{path}: physical fit roles differ from their audit")
    spectra = {p.name: startup.file_identity(p) for p in (groups / "spectra").iterdir() if p.is_file()}
    if spectra != {name: item["identity"] for name, item in manifest["spectra"].items()}:
        raise ValueError(f"{path}: physical spectrum pack differs from its audit")
    packed = {p.name: startup.file_identity(p) for p in (groups / "packed").iterdir() if p.is_file()}
    if rows_id(groups / "packed") != manifest["packed_rows"] or packed != manifest["packed_files"]:
        raise ValueError(f"{path}: molecule rows refer to a different store")
    verified = receipt.file_digest(path)
    coverage_binding(cfg, verified)
    donor_binding(cfg, verified)
    return verified


def coverage_binding(cfg: OConfig, fit: dict | None) -> dict | None:
    if not cfg.unit_coverage:
        return None
    path = Path(cfg.unit_coverage)
    record = json.loads(path.with_suffix(".json").read_text())
    identity = receipt.file_digest(path)
    if record["fit_binding"] != fit or record["policy"] != identity:
        raise ValueError("coverage bytes or their audited positive membership changed")
    return identity


def donor_binding(cfg: OConfig, fit: dict | None) -> dict | None:
    if not cfg.unit_donors:
        return None
    path = Path(cfg.unit_donors)
    info = json.loads(path.with_suffix(".json").read_text())
    identity = receipt.file_digest(path)
    if info.get("fit_binding") != fit or info.get("policy") != identity:
        raise ValueError("matched donor rows differ from their signed fit and acquisition audit")
    return identity


def training_lists(cfg: OConfig) -> tuple[Groups, odata.Lists | None]:
    """The groups a run trains on (its exclusion applied: `OConfig.excluded`) and, for the full arm's group units,
    their lists: what `inputs` plans over, so what a plan-scoped `prepare` must count."""
    groups, sel = Path(cfg.groups), Path(cfg.sel)
    g = Groups.load(held_groups(sel, groups), groups, cfg.excluded())
    if cfg.arm != "full" or cfg.units != "group":
        return g, None
    key, vocab = odata.list_keys(groups, g)
    return g, odata.Lists.mined(g, key, Path(cfg.mined), vocab) if cfg.mined else odata.Lists.of_groups(g, key)


def inputs(cfg: OConfig, log=print, *, cache: startup.Cache | None = None, stage_startup: bool = False) -> Inputs:
    from casmi.forward.score import load_model

    fit = fit_binding(cfg)
    groups, sel = Path(cfg.groups), Path(cfg.sel)
    hits = cfg.hits()
    _, tcfg = load_model(Path(cfg.fwd), torch.device("cpu"))
    model_cfg = cfg.model(tcfg.model)
    omni_cfg = cfg.omni(model_cfg, kinetics_adducts(cfg, model_cfg))
    exclude = cfg.excluded()
    # What feeds the plan reads the plan store's view of the config: the fields it reads key the stored plan.
    plans = startup.PlanStore(startup.PLANS, cfg) if cache is None else None
    c = cfg if plans is None else plans.view
    g, lists = training_lists(c)
    read_g = None if exclude is None else Groups.load(held_groups(sel, groups), groups)
    s1_held = None if exclude is None else kread.s1_held(exclude, sel)
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    edges = cfg.edges_path()
    stale_rows(edges, groups / "packed")
    if cfg.unit_coverage:
        count = json.loads(edges.with_suffix(".json").read_text())
        if count.get("coverage") != coverage_binding(cfg, fit) or count.get("donors") != donor_binding(cfg, fit):
            raise ValueError("sealed counts do not bind the exact acquisition coverage used by the planner")

    def build_plan():
        lattice = odata.LatticeCounts(c.lattice_paths()[0]) if c.lattice else None
        return odata.build_plan(c, g, CostTables(store, spectra, c.edges_path()), lists, lattice)

    if plans is not None:
        plan = plans.plan(build_plan, log)
    elif stage_startup:
        plan = cache.ensure_plan(cfg, build_plan)
    else:
        start = time.perf_counter()
        plan = cache.load_plan()
        log(f"startup plan cache: {cache.path.name}, load {time.perf_counter() - start:.3f}s")
    cfg = cfg.sized(plan)
    cfg.check_cull()
    log(f"plan: {json.dumps(plan.info)}; S2 structures dropped from training lists: {g.dropped_s2}; held-out panels' spectra excluded: {g.excluded}, list rows {g.guarded} ({cfg.exclude or 'none'}); steps "
        f"{cfg.steps}, read every {cfg.read_every}, cull after {cfg.cull_after}")
    shapes = (*([plan.nll_shape] if plan.nll_shape is not None else []), *plan.comb_shapes)
    raw = odata.store_peak_counts(spectra) if any("s_raw_peaks" in sh.layout()[0] for sh in shapes) else None
    acquire = None
    if cfg.acquire:  # a variant only removes peaks: the plan above bounds every batch
        acquire = Acquire.load(Path(cfg.acquire), groups / "spectra", cfg.acquire_target or None,
                               broad=cfg.acquire_broad, seed=cfg.seed)
        log(f"acquire: {cfg.acquire}, target {cfg.acquire_target or 'training'}, prior {json.dumps(acquire.prior.summary())}")
    return Inputs(cfg, tcfg, model_cfg, omni_cfg, g, store, spectra, lists, plan, hits, raw, read_g, s1_held, acquire, fit)


def drop_rates(cfg: OConfig) -> tuple[float, ...]:
    """Each `DROP_BITS` bit's dropout rate, in its order (`OConfig.drop_domain`)."""
    # Kinetics uses a dropped-domain embedding distinct from the shared calibrated row.
    rates = {"domain": 0.0 if cfg.neutral_domain else max(cfg.cond_dropout, cfg.drop_domain)}
    return tuple(rates.get(k, cfg.cond_dropout) for k in DROP_BITS)


def training_collates(inp: Inputs, shapes) -> list[odata.OmniCollator]:
    return [odata.OmniCollator(inp.store, inp.spectra, sh, inp.g, inp.lists, raw_peaks=inp.raw_peaks,
                               dropout=drop_rates(inp.cfg), seed=inp.cfg.seed, acquire=inp.acquire)
            for sh in shapes]


# Loader workers collating the step store (`prepare_startup`): a bulk CPU job's share (common.md), not the trainer's
# `workers`. Nothing waits on the pace there; what each worker costs is its reads of the molecule store.
PREPARE_WORKERS = 4


def prepare_startup(cfg: OConfig, root: Path, cursor: int | None = None, stop: int | None = None) -> None:
    start = time.perf_counter()
    source = None if cfg.sealed_fit else startup.package_source()
    cache = startup.Cache(root, cfg)
    if cursor is None and cfg.resume:
        path = Path(cfg.run_dir or RUNS / cfg.name) / "ckpt.pt"
        cursor = startup.checkpoint_cursor(path)
    cursor = 0 if cursor is None else cursor
    inp = inputs(cfg, cache=cache, stage_startup=True)
    if not 0 <= cursor < inp.cfg.steps:
        raise ValueError(f"Omni warmup cursor {cursor} is outside the training plan")

    if stop is not None and not cursor < stop <= inp.cfg.steps:
        raise ValueError(f"Omni profile stop {stop} is outside the training plan after {cursor}")
    if stop is not None and cfg.sealed_fit:
        buckets = inp.plan.comb_bucket
        if len(np.unique(buckets[cursor:stop])) != len(np.unique(buckets)):
            raise ValueError(f"staged profile [{cursor}, {stop}) misses a production shape bucket")

    workers = min(cfg.workers, PREPARE_WORKERS)

    def steps():
        # Collated in loader workers, as training would collate them (`Run.steps`), compressed there too.
        for _, begin, end, with_rank in startup.phases(inp.cfg, cursor):
            if stop is not None:
                end = min(end, stop)
            if begin >= end:
                continue
            shapes = inp.plan.comb_shapes if with_rank else (inp.plan.nll_shape,)
            packed = startup.PackedSteps(inp.plan, training_collates(inp, shapes), begin, end, with_rank)
            yield from DataLoader(packed, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None)

    plan_s = time.perf_counter() - start
    start = time.perf_counter()
    cache.save_steps(cursor, steps, cfg, inp.plan, inp.cfg, stop)
    train_s = time.perf_counter() - start

    def reader_batches():
        reader_type = QueryReader if inp.cfg.read_layout == "query" else OmniReader
        # Both precisions' buffers (`fp32_reads` is in no binding): a run either way trains from this cache.
        reader = reader_type(replace(inp.cfg, fp32_reads=True), getattr(inp, "reads", inp.g), inp.hits,
                             torch.device("cpu"), inp.raw_peaks)
        for fp32, bucket, buf in reader.warm_buffers():
            yield startup.read_key(fp32, bucket), buf

    start = time.perf_counter()
    if not cfg.sealed_fit:
        cache.save_batches("readers", reader_batches, cfg, source)
    print(json.dumps({"startup_cache": str(cache.path), "cursor": cursor,
                      "plan_and_inputs_s": plan_s, "train_steps_s": train_s,
                      "reader_layout_and_buffers_s": time.perf_counter() - start}), flush=True)


class Run:
    """The network, its optimiser sets and averages, and one step graph per shape (shared pool), over a plan."""

    def __init__(self, cfg: OConfig, inp: Inputs, device: torch.device, stored: startup.Steps | None = None,
                 *, sealed_parent: Path | None = None, sealed_parent_lr: dict[str, float] | None = None,
                 verified_network: OmniModel | None = None):
        """`stored`: the plan's steps collated ahead (`prepare-startup`), read in place of collating them."""
        self.cfg, self.inp, self.device, self.stored = cfg, inp, device, stored
        assert len(inp.plan.nll.ends) == cfg.steps, "a configuration the plan has not sized (`Inputs.cfg`)"
        if sealed_parent is not None and (not inp.fit or cfg.init or sealed_parent_lr is None):
            raise ValueError("a verified sealed initializer requires its audited rates, a sealed plan and no other initializer")
        if cfg.warm_lr_mult and cfg.sealed_fit and sealed_parent is None:
            raise ValueError("the sealed warm learning rate requires a verified initializer")
        if verified_network is not None and (not inp.fit or cfg.init or sealed_parent is not None):
            raise ValueError("an injected verified network requires a sealed plan and sole initialization")
        torch.manual_seed(cfg.seed)  # rung 1's: the trunk first, the prior after it, new parts from forks
        self.net = (OmniModel(inp.omni_cfg) if verified_network is None else verified_network).to(device)
        # Loaded in place (no draw): the averages and optimiser states start from the loaded weights.
        init_path = sealed_parent or (Path(cfg.init) if cfg.init else None)
        self.init = load_kinetics(self.net, init_path) if init_path is not None else None
        self.param_sets = self.net.param_sets()  # in checkpoint order (core first, prior last: rung 1's)
        if self.init is not None and cfg.warm_lr_mult:
            self.init["lr"] = sealed_parent_lr if sealed_parent is not None else kinetics_lr(init_path)
        fast = {n.strip(): cfg.fast_lr_mult for n in cfg.fast_params.split(",") if n.strip()}
        self.opt_sets = warm_optimizers(self.net, inp.tcfg, self.init["lr"] if self.init and cfg.warm_lr_mult else None,
                                        fast, tuple(self.init["fresh"]) if self.init else ())
        self.all_opts = [o for s in self.param_sets for o in self.opt_sets[s]]
        decay = ema_decay(inp.tcfg, inp.plan.steps_per_epoch)
        self.emas = {s: EMA(ps.params, decay) for s, ps in self.param_sets.items()}
        self.warmup = max(1, round(inp.tcfg.warmup_epochs * inp.plan.steps_per_epoch))
        self.schedule = run_schedule(cfg, inp.tcfg)
        self.schedule_steps = cfg.steps
        self.alpha = torch.tensor(cfg.alphas[0], device=device)
        self.gauge_weight = torch.tensor(cfg.gauge_weight, device=device)
        # Without R, or without donor matching (whose objective is the only one with the pin), there is none to weigh.
        self.gauge_sized = cfg.gauge_weight > 0 or not (cfg.readout or cfg.inverse) or cfg.matching != "donor"
        self.counts = odata.step_counts(inp.plan, inp.g, inp.lists)
        # Data passes through each step: an NLL item is one phase's member (L in phase A, L and R in B); a unit one
        # of an epoch's units (group units).
        info = inp.plan.info
        items = self.counts["nll_items"]
        members = np.where(np.arange(len(items)) < cfg.boundary, info["nll"]["members_a"], info["nll"]["members_b"])
        self.nll_epochs = np.cumsum(items / np.maximum(members, 1))
        units = info.get("units", {})
        per_epoch = units["counts"]["units"] / units["epochs"] if units else 0
        self.unit_epochs = np.cumsum(self.counts["units"]) / per_epoch if per_epoch else None
        self.norms = GradNorms.of(self.net, self.param_sets)
        self.totals = Totals(device, self.norms, cfg.log_every)  # a window is log_every steps at most
        self.graphs: dict[tuple, tuple] = {}
        handle = torch.cuda.graph_pool_handle()
        self.pool = lambda: handle

    def load(self, ck: dict) -> dict:
        """A checkpoint's weights, optimiser states and averages, loaded in place (before any capture)."""
        self.net.load_state_dict(ck["model"])
        for opt, sd in zip(self.all_opts, ck["opts"], strict=True):
            # A loaded group is the saved one (its params aside): the warm marks (`warm_optimizers`) are this run's
            # structure, put back (a checkpoint from before them has none).
            warm = [g["warm"] for g in opt.param_groups]
            opt.load_state_dict(sd)
            for g, w in zip(opt.param_groups, warm, strict=True):
                g["warm"] = w
        for ema, sd in zip(self.emas.values(), ck["emas"], strict=True):
            ema.load_state_dict(sd)
        return ck["state"]

    def checkpoint(self, state: dict) -> dict:
        return {"model": self.net.state_dict(), "opts": [o.state_dict() for o in self.all_opts],
                "emas": [e.state_dict() for e in self.emas.values()], "state": dict(state), "config": asdict(self.cfg)}

    def loss(self, shape: OmniShape) -> OmniLoss:
        return OmniLoss(self.net, shape, self.inp.hits, self.cfg.donor_readout_weight,
                        self.cfg.blocker_readout_weight, ce_missing=self.cfg.ce_missing)

    def step_graph(self, key: tuple, shape: OmniShape):
        """The step graph of `shape` and (shapes with units, `diag_every` > 0) its gradient-cosine graph."""
        if key not in self.graphs:
            plan, cfg = self.inp.plan, self.cfg
            batch = StaticBatch(shape, self.device)
            fwd = compile_static(self.loss(shape), cfg.compile_mode)
            sets = step_sets(self.param_sets, self.opt_sets, shape)
            emas = [self.emas[s] for s, _, _ in sets]
            step = OmniStep(fwd, sets, emas, batch, plan.nll_per_batch, plan.units_per_batch, self.alpha,
                            qce_weight=cfg.qce_weight, totals=self.totals, pool=self.pool,
                            gauge_weight=self.gauge_weight, nll_terms=nll_terms(cfg))
            diag = (GradCosine(fwd, self.param_sets["core"].params, batch, plan.nll_per_batch, plan.units_per_batch,
                               qce_weight=cfg.qce_weight, pool=self.pool, nll_terms=nll_terms(cfg))
                    if shape.units and cfg.diag_every else None)
            self.graphs[key] = (step, diag)
        return self.graphs[key]

    def depth_entropy(self) -> dict | None:
        """The trunk's attention residuals' depth-weight entropy per reader (`casmi.transformer.depth_entropy`: 1
        uniform, the sum residual; 0 one source) on the first step graph's last training batch, eagerly under the
        live weights and the step's autocast, over its atoms and global tokens; None without attention residuals or
        before any step graph."""
        if not any(isinstance(m, AttnRes) for m in self.net.modules()) or not self.graphs:
            return None
        key, (step, _) = next(iter(self.graphs.items()))
        shape = self.inp.plan.comb_shapes[key[1]] if key[0] == "comb" else self.inp.plan.nll_shape
        loss = self.loss(shape)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            ent = depth_entropy(self.net, lambda: loss(step.batch.views))
        return {"graph": "/".join(map(str, key)), **ent}

    def size_gauge(self, shape: OmniShape, step: OmniStep, buf: torch.Tensor) -> float:
        """The gauge pin's weight (`OConfig.gauge_weight` 0): `gauge_share` x L0 / (1 nat^2), L0 = (CE + qce_weight
        QCE) / terms of this batch, measured eagerly before the step's capture (the pin is 0 at init, so its own
        value cannot size it: at `gauge_share` of L0 it is that share of the loss once R's member mean reaches
        about 1 nat RMS over the columns). Fixed after."""
        step.batch.load(buf)
        loss = self.loss(shape).eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = loss(step.batch.views)
        l0 = float((out["ce"] + self.cfg.qce_weight * out["qce"]) / out["units"].clamp(min=1))
        self.gauge_weight.fill_(self.cfg.gauge_share * l0)
        self.gauge_sized = True
        return float(self.gauge_weight)

    @contextlib.contextmanager
    def undone(self):
        """Every state a step writes restored in place after the block (in place: a graph captured later reads the
        same tensors): weights and buffers, optimiser states (a state the block creates zeroed, as a fresh one
        starts: AdamW's and NorMuon's), the averages, the totals and the CUDA generator. Gradients are left unset."""
        net = {k: v.clone() for k, v in self.net.state_dict().items()}
        opts = [{p: {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()} for p, st in o.state.items()}
                for o in self.all_opts]
        emas = [([a.clone() for a in e.avg], e.n.clone()) for e in self.emas.values()]
        rng = torch.cuda.get_rng_state(self.device)
        try:
            yield
        finally:
            with torch.no_grad():
                for k, v in self.net.state_dict().items():
                    v.copy_(net[k])
                for o, saved in zip(self.all_opts, opts, strict=True):
                    for p, st in o.state.items():
                        old = saved.get(p, {})
                        for k, v in st.items():
                            if k in old:
                                if torch.is_tensor(v):
                                    v.copy_(old[k])
                                else:
                                    st[k] = old[k]
                            elif torch.is_tensor(v):
                                v.zero_()
                            else:
                                raise RuntimeError(f"an optimiser state {k!r} with no fresh value to restore")
                for e, (avg, n) in zip(self.emas.values(), emas, strict=True):
                    torch._foreach_copy_(e.avg, avg)
                    e.n.copy_(n)
                self.totals.reset()
                for p in self.net.parameters():
                    p.grad = None
            torch.cuda.set_rng_state(rng, self.device)

    def warm_scale(self, step: int) -> float:
        """The loaded parameters' rate at `step` over the checkpoint's last (`warm_lr_scale`)."""
        return warm_lr_scale(step, self.schedule_steps, self.cfg.warm_lr_warmup,
                             self.cfg.warm_lr_mult, self.schedule.decay)

    def set_lrs(self, step: int) -> None:
        """Every group's learning rate at `step`: the run's schedule (`lr_at`), the warm start's loaded groups
        their own (`warm_scale`) over their base, the checkpoint's last rates."""
        fresh = lr_at(step, self.schedule_steps, self.warmup, self.schedule) / self.schedule.lr
        set_lrs(self.all_opts, fresh, self.warm_scale(step) if self.init is not None and self.cfg.warm_lr_mult else fresh)

    def prewarm(self, phases: list[tuple[str, int, int, bool]], reads: list[tuple[GraphedStep, torch.Tensor]] = ()) -> dict:
        """Every graph the run will capture warmed before any captures (`cuda_graph.prewarm`): per phase (name, start,
        stop, with rank) each of its shapes' step graph (and gradient-cosine graph) on the first step of the phase that
        takes the shape, and the reads' graphs (`reads`: graph, batch); R's gauge pin sized on the phase's first step
        as `steps` would. The steps' warm-ups are undone (`undone`): training starts from the weights it had. Returns
        the memory it measured."""
        plan = self.inp.plan
        calls = []
        t = time.perf_counter()
        for _, start, stop, with_rank in phases:
            if start >= stop:
                continue
            shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
            collates = self.collates(shapes) if self.stored is None else None

            def get_buffer(s, b, with_rank=with_rank, shapes=shapes, collates=collates):
                if self.stored is not None:
                    return self.stored.load(s, shapes[b].layout()[1])
                return next(iter(odata.OmniStepBatches(plan, collates, s, s + 1, with_rank)))[2]["buf"]

            for b, s in startup.warm_steps(plan, start, stop, with_rank):
                buf = get_buffer(s, b)
                step, diag = self.step_graph(("comb", b) if with_rank else ("nll",), shapes[b])
                if with_rank and not self.gauge_sized:  # size the gauge on the phase's first batch
                    first_bucket = int(plan.comb_bucket[start])
                    first = buf if start == s else get_buffer(start, first_bucket)
                    self.size_gauge(shapes[first_bucket], self.step_graph(("comb", first_bucket),
                                                                         shapes[first_bucket])[0], first)
                calls += [(g, buf) for g in (step, diag) if g is not None and all(g is not c for c, _ in calls)]
        torch.cuda.synchronize()
        batches_s = time.perf_counter() - t  # the batches collated in-process, the gauge sized
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        before = torch.cuda.memory_reserved(self.device)
        with self.undone():
            train_s = prewarm(calls)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # the snapshot's blocks, freed into the cache, not beside the pool
        reads_s = prewarm(reads)
        return {"graphs": len(calls) + len(reads), "seconds": {"batches": batches_s, "train": train_s, "reads": reads_s},
                "reserved_before_gib": before / 2**30,
                "warm_peak_gib": torch.cuda.max_memory_reserved(self.device) / 2**30,
                "pairs_cap": max(sh.pairs for sh in plan.comb_shapes) if plan.comb_shapes else plan.nll_shape.pairs}

    def collates(self, shapes) -> list[odata.OmniCollator]:
        return training_collates(self.inp, shapes)

    def phases(self) -> list[tuple[str, int, int, bool]]:
        return startup.phases(self.cfg)

    def steps(self, phase: str, start: int, stop: int, with_rank: bool, on_log, on_step=None,
              closes: frozenset[int] = frozenset(), *, schedule_offset: int = 0) -> None:
        """Steps [start, stop) of a phase through the loader and the step graphs. Every `log_every` steps (and at
        the phase's end, where a gradient cosine was taken, and after each step count in `closes`: the reads, so a
        checkpoint there leaves no window's totals unread) `on_log(step, record, totals, (idle, wall), norms)`,
        `norms` the window's steps' rows (`Totals.take_all`: steps step + 1 - len(norms) .. step); after every step
        `on_step(step)`, which may raise to stop."""
        cfg, plan = self.cfg, self.inp.plan
        shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
        if self.stored is not None:  # one worker decompresses a stored step in a few ms
            steps, workers = self.stored.batches(start, stop, [sh.layout()[1] for sh in shapes]), 1
        else:
            steps, workers = odata.OmniStepBatches(plan, self.collates(shapes), start, stop, with_rank), cfg.workers
        loader = Waited(DataLoader(steps, batch_size=None, num_workers=workers, pin_memory=True,
                                   prefetch_factor=4 if workers else None))
        # GPU busy time per log window from events around each step's work (rung 1's measure: replays are
        # asynchronous, so the host's wait on the loader is reported but is not the GPU's idle time).
        marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(cfg.log_every)]
        t_log, expect, n_marked = time.monotonic(), start, 0
        neg = np.zeros(2, np.int64)  # the window's negatives and those without spectra (`OmniPlan.negatives`)
        inst = 0  # the window's instances, both streams (`data.step_counts`)
        c = self.counts
        raw = ("ce", "top1") if cfg.matching == "list" else ("raw_ce", "raw_top1")  # rung 1's list CE is on raw scores
        for step, b, batch in loader:
            assert step == expect, f"step {step} arrived where {expect} was due"
            expect += 1
            graph, diag = self.step_graph(("comb", b) if with_rank else ("nll",), shapes[b])
            if with_rank and not self.gauge_sized:
                self.size_gauge(shapes[b], graph, batch["buf"])
            schedule_step = step + schedule_offset
            self.set_lrs(schedule_step)
            cos = None
            if n_marked < len(marks):
                marks[n_marked][0].record()
            if diag is not None and step % cfg.diag_every == 0:
                diag(batch["buf"])
                cos = diag.cos.tolist()
            graph(batch["buf"])
            inst += int(c["nll_instances"][step]) + (int(c["unit_instances"][step]) if with_rank else 0)
            if with_rank:
                neg += plan.negatives[step]
            if n_marked < len(marks):
                marks[n_marked][1].record()
                n_marked += 1
            if (step + 1) % cfg.log_every == 0 or step + 1 == stop or cos is not None or step + 1 in closes:
                tot, norms = self.totals.take_all()  # synchronises
                wall, wait = time.monotonic() - t_log, loader.take()
                t_log = time.monotonic()
                busy = sum(a.elapsed_time(e) for a, e in marks[:n_marked]) / 1e3
                n_marked = 0
                n, units = max(tot["steps"], 1), max(tot["units"], 1)
                rec = {"step": step + 1, "phase": phase, "lr": lr_at(schedule_step, self.schedule_steps, self.warmup, self.schedule)}
                if self.init is not None and cfg.warm_lr_mult:
                    rec["warm_lr"] = self.init["lr"]["lr"] * self.warm_scale(schedule_step)
                rec |= {"alpha": float(self.alpha.item()) if with_rank else 0.0, "nll": tot["nll"] / tot["n_nll"] if tot["n_nll"] else math.nan,
                       "ce": tot["ce"] / units, "qce": tot["qce"] / units, "prior_ce": tot["prior_ce"] / units,
                       "train_top1": tot["top1"] / units, "grad_norm": tot["grad_norm"] / n,
                       "prior_grad_norm": tot["prior_grad_norm"] / n, "readout_grad_norm": tot["readout_grad_norm"] / n,
                       "steps": tot["steps"], "ms_per_step": 1e3 * wall / n,
                       "loader_wait": wait / max(wall, 1e-9), "gpu_idle": max(wall - busy, 0.0) / max(wall, 1e-9),
                       "edge_overflow": tot["edge_overflow"], "hit_overflow": tot["hit_overflow"],
                       "instances_per_s": inst / max(wall, 1e-9), "nll_epochs": float(self.nll_epochs[step]),
                       "first_window": step + 1 - start <= cfg.log_every} | cap_record(tot)
                for j, col in enumerate(self.norms.cols[:len(self.param_sets)]):  # the window's largest pre-clip norms
                    if len(norms) and not np.isnan(norms[:, j]).all():
                        rec[f"{col.removeprefix('set/')}_grad_norm_max"] = float(np.nanmax(norms[:, j]))
                inst = 0
                if with_rank:  # C1: ce and train_top1 are what training ranks (donor-centred under donor matching)
                    # The units' truth cells' NLL per spectrum (with group units part of the likelihood).
                    rec["unit_nll"] = tot["unit_nll"] / max(tot["n_unit_nll"], 1)
                    rec |= {"raw_ce": tot[raw[0]] / units, "raw_top1": tot[raw[1]] / units,
                            "neg_bare_share": float(neg[1] / max(neg[0], 1))}
                    neg[:] = 0
                    if self.unit_epochs is not None:
                        rec["unit_epochs"] = float(self.unit_epochs[step])
                    if cfg.readout or cfg.inverse:
                        rec |= {"gauge": tot["gauge"] / units, "gauge_spread": tot["gauge_spread"] / units,
                                "gauge_weight": float(self.gauge_weight)}
                if cos is not None:
                    rec |= dict(zip(("grad_cos", "grad_nll", "grad_ce"), cos, strict=True))  # rung 1's keys
                on_log(step, rec, tot, (max(wall - busy, 0.0), wall), norms)
                t_log = time.monotonic()
            if on_step is not None and on_step(step):
                t_log = time.monotonic()
                loader.take()
        assert expect == stop, f"phase {phase} ended at step {expect}, not {stop}"


def train(cfg: OConfig, *, defer_read_warmup: bool = False, time_first_step: bool = False,
          startup_cache: Path | None = None) -> dict:
    _Bypasses.installed()  # before any compile
    t_start = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t_start:7.0f}s] {m}", flush=True)  # noqa: E731
    base_dir, mle_dir = Path(cfg.base_dir), Path(cfg.mle_dir)
    out = Path(cfg.run_dir or RUNS / cfg.name)
    if cfg.resume:
        assert (out / "ckpt.pt").exists(), f"nothing to resume in {out}"
    else:
        if defer_read_warmup:
            raise ValueError("deferred reader warmup is only supported when resuming a run")
        assert not out.exists(), f"{out} exists: a run directory is opened fresh (or pass --resume)"
    device = torch.device("cuda")
    # Everything that can refuse the run is checked before its directory exists.
    if not cfg.sealed_fit and cfg.read_layout == "instance":
        OmniReader.check(cfg)
    cache = read_warmup = stored = staged_cursor = None
    if startup_cache is not None:
        start = time.perf_counter()
        cache = startup.Cache(startup_cache, cfg)
        log(f"startup cache binding: {time.perf_counter() - start:.3f}s")
    inp = inputs(cfg, log, cache=cache) if cache is not None else inputs(cfg, log)
    cfg, plan = inp.cfg, inp.plan
    if cache is not None:
        staged_cursor = startup.checkpoint_cursor(out / "ckpt.pt") if cfg.resume else 0
        if not 0 <= staged_cursor <= cfg.steps:
            raise ValueError(f"Omni checkpoint cursor {staged_cursor} is outside the training plan")
        if staged_cursor < cfg.steps:
            stored = cache.open_steps(staged_cursor)
            stored.check(plan, cfg)
        if not cfg.sealed_fit:
            read_warmup = cache.open_batches("readers", startup.package_source())
    reader = None
    index = {}
    if not cfg.sealed_fit:
        reader_type = QueryReader if cfg.read_layout == "query" else OmniReader
        reader = reader_type(cfg, inp.reads, inp.hits, device, inp.raw_peaks)
        index = reader.index()
        same_index(index, base_dir / "index.npz", "base")
        log(f"read shapes {[asdict(sh) for sh in reader.shapes]}; layout {reader.layout}")
    against_mle = reader is not None and cfg.arm == "full" and cfg.reference == "mle"
    control_dir = Path(cfg.control_dir) if cfg.control_dir else None
    if control_dir is not None:
        same_index(index, control_dir / "index.npz", "the control")
        theirs = json.loads((control_dir / "config.json").read_text())
        if (theirs["read_every"], theirs["steps"], theirs["fast_reads"]) != (cfg.read_every, cfg.steps, cfg.fast_reads):
            raise ValueError(f"{control_dir}: another read schedule (read_every, steps, fast_reads) than this run's")
        their_plan = json.loads((control_dir / "plan.json").read_text())
        if any(their_plan.get(k, {}).get("digest") != plan.info.get(k, {}).get("digest") for k in ("nll", "units")):
            raise ValueError(f"{control_dir}: another plan (its streams' digests differ): a step is not the same step")
    if against_mle:
        mle = json.loads((mle_dir / "plan.json").read_text())
        assert mle["nll"]["digest"] == plan.info["nll"]["digest"], "the reference saw another NLL stream"
        assert same_trunk(json.loads((mle_dir / "config.json").read_text())["model"], asdict(inp.model_cfg)), \
            "the reference is another model: it must be this arm's trunk size"
        mle_reads = [json.loads(r) for r in (mle_dir / "reads.jsonl").read_text().splitlines()]
        assert set(cfg.read_steps()) <= {r["step"] for r in mle_reads}, "the reference has not read at every step this arm reads"
        assert cfg.full_reads() <= {r["step"] for r in mle_reads if r.get("read") == "full" or "s2" in r}, \
            "the reference has not read in full at every step this arm does"
        assert not cfg.reads_s2 or cfg.full_reads() <= {r["step"] for r in mle_reads if "s2" in r}, \
            "the reference has not read S2 at every step this arm reads it"
        same_index(index, mle_dir / "index.npz", "the reference")
    if cfg.resume:
        saved = json.loads((out / "plan.json").read_text())
        assert plan_digests(saved) == plan_digests(plan.info), "the plan differs from the run's: a resumed run must see its streams"
        run_cfg = json.loads((out / "config.json").read_text())
        schedule = ("steps", "phase_b", "read_every", "full_read_every", "schedule", "decay_share")
        assert all(run_cfg[k] == getattr(cfg, k) for k in schedule), f"a resumed run keeps its read schedule {schedule}"
        # What the plan's digests do not see but a step computes with: the dropout bits, the loss's weights.
        same = ("seed", "cond_dropout", "drop_domain", "neutral_domain", "acquire", "acquire_target",
                "acquire_broad", "qce_weight", "alphas", "likelihood", "sealed_fit", "unit_coverage", "unit_donors",
                "donor_readout_weight", "blocker_readout_weight")
        if run_cfg.get("fit_binding") != inp.fit:
            raise ValueError("a resumed run keeps its audited fit roster")
        default = OConfig.__dataclass_fields__  # a field newer than the run's config: the run had its default
        assert all(json.loads(json.dumps(getattr(cfg, k))) == run_cfg.get(k, default[k].default) for k in same), \
            f"a resumed run keeps its {same}"
        # The reads before the end, but whether the cull is on (a resume may turn it off, and so its reads).
        reads = ("fast_reads", "cull_reads", "cull_after")
        assert all(getattr(cfg, k) == run_cfg.get(k, default[k].default) for k in reads), \
            f"a resumed run keeps its {reads}: a run from before `cull_reads` resumes with --cull-reads 0 and its own cull_after (an omni run: --cull-epochs 0.5)"
        assert (recorded_model(run_cfg["model"], type(inp.model_cfg)) == asdict(inp.model_cfg)
                and recorded_omni(run_cfg["omni"]) == _omni_record(inp.omni_cfg)), \
            "a resumed run keeps its network"
    else:
        (out / "reads").mkdir(parents=True)
        tcfg = inp.tcfg
        (out / "config.json").write_text(json.dumps(asdict(cfg) | {"train": {k: getattr(tcfg, k) for k in (
            "lr", "muon_lr", "weight_decay", "muon_wd", "optimizer", "ema_epochs", "warmup_epochs", "min_lr_frac")},
            "model": asdict(inp.model_cfg), "omni": _omni_record(inp.omni_cfg), "hits": inp.hits,
            **({"fit_binding": inp.fit} if inp.fit is not None else {})}, indent=1) + "\n")
        shapes = ({"nll": asdict(plan.nll_shape)} if plan.nll_shape is not None else {}) | ({"comb": [asdict(sh) for sh in plan.comb_shapes]} if plan.comb_shapes else {})
        (out / "plan.json").write_text(json.dumps(plan.info | {"shapes": shapes}, indent=1) + "\n")
        if reader is not None:
            np.savez(out / "index.npz", **index)
    base_raw = dict(np.load(cfg.base_path())) if reader is not None else None
    clean = None  # S1's queries other than the near-duplicates (`near_duplicates`)
    if reader is not None and cfg.neardup:
        nd = np.load(cfg.neardup)
        qid = reader.queries["qid"].to_numpy()
        assert len(nd["qid"]) == len(qid) and (nd["qid"] == qid).all(), "near-duplicate flags of other S1 queries"
        clean = ~nd["near"]
    fast = None  # the fast reads' index and base read (`kread.s1_subset`)
    if reader is not None and cfg.fast_reads:
        fast = kread.s1_subset(index, base_raw, reader.fast_q)

    result: dict = {"status": "running"}
    state = {"alpha_i": 0, "donor_high": 0, "step": 0, "edge_overflow": 0, "hit_overflow": 0,
             "alpha_steps": [0] * len(cfg.alphas),  # combined steps trained at each alpha (the guard's throttle)
             "cull": json.loads(json.dumps(CULL_STATE)), "gauge_weight": None}
    progress = [0]
    reads_log = train_log = board = norms_log = None
    try:
        run = Run(cfg, inp, device, stored)
        if cfg.resume:  # before any capture: every tensor a graph reads is loaded in place
            saved = torch.load(out / "ckpt.pt", map_location=device, weights_only=False)
            if staged_cursor is not None and saved["state"]["step"] != staged_cursor:
                raise ValueError("Omni checkpoint cursor changed after startup cache validation")
            if saved.get("fit_binding") != inp.fit:
                raise ValueError("live checkpoint addresses a different audited fit roster")
            state = run.load(saved)
            del saved
            state.setdefault("cull", json.loads(json.dumps(CULL_STATE)))
            if reader is not None and "trail" not in state["cull"]:  # a checkpoint from before the cull's trends: its reads rebuild it
                state["cull"]["trail"] = cull_trail(out, cfg, state["step"], index, fast, reader.fast_q)
            if state.setdefault("gauge_weight", None) is not None:
                run.gauge_weight.fill_(state["gauge_weight"])
                run.gauge_sized = True
            for name in ("log.jsonl", "reads.jsonl"):
                truncate_jsonl(out / name, state["step"])
            truncate_norms(out / NORMS, state["step"])
            log(f"resumed at step {state['step']}")
        elif run.init:
            log(f"init: {json.dumps(run.init | {'dropped': len(run.init['dropped'])})}")
        progress[0] = state["step"]
        reads_log, train_log = (out / "reads.jsonl").open("a"), (out / "log.jsonl").open("a")
        norms_log = open_norms(out, run.norms.cols)
        board = OmniBoard(out)
        run.alpha.fill_(cfg.alphas[state["alpha_i"]])
        read_at, full_reads = set(cfg.read_steps()), cfg.full_reads()
        waits: list[tuple[int, float, float]] = []

        def kill(reason: str, step: int) -> None:
            result.update(status="killed", reason=reason, step=step)
            raise _Killed(reason)

        # The precisions whose read graphs are warm. The fp32 graphs serve the full reads alone, and only with
        # `fp32_reads` (`kread`: fp32 agreement is a full read's diagnostic), so they compile at the first full read,
        # not before training: an arm that never reads in full (killed, culled, or reading S1 alone until its end)
        # never compiles them.
        reader_warm = set() if defer_read_warmup else {False}
        full_precisions = {False, True} if cfg.fp32_reads else {False}

        def save_ema(step: int) -> None:
            save_atomic({"model": {k: v.detach().cpu() for k, v in run.net.state_dict().items()}, "weights": "ema",
                         "step": step, "config": asdict(cfg), "model_config": asdict(inp.model_cfg),
                         "omni": _omni_record(inp.omni_cfg),
                         **({"fit_binding": inp.fit} if inp.fit is not None else {})}, out / f"ema_{step}.pt")

        def do_read(step: int, full: bool | None = None, control: bool = True, note: dict | None = None) -> dict:
            """The read of `step` (full per `full_reads` unless `full` says), its record (with `note`) and
            checkpoint; with `control` the controllers' updates and the autocull's verdict on it ("cull" in the
            record), both in the state the checkpoint saves (without: a second read of a step already controlled,
            or the warm start's step 0, which no cull line counts)."""
            t = time.monotonic()
            full = step in full_reads if full is None else full
            if todo := sorted((full_precisions if full else {False}) - reader_warm):
                seconds = prewarm([c for fp32 in todo for c in reader.warm_inputs(read_warmup, fp32)])
                log(f"deferred reader warmup ({'+'.join(['amp', 'fp32'][f] for f in todo)}): "
                    f"{json.dumps({'seconds': seconds, 'compile': compile_record()})}")
                reader_warm.update(todo)
            is_fast = fast is not None and not full
            with contextlib.ExitStack() as averaged:
                for ema in run.emas.values():
                    averaged.enter_context(ema.applied())
                # The averaged weights are kept before the read, so a slice killed mid-read keeps the step's model.
                save_ema(step)
                raw, glob = reader(full=full, fast=True) if is_fast else reader(full=full)
                entropy = run.depth_entropy() if step else None  # step 0: no batch has loaded
            # An uncontrolled read beside the step's controlled one, not over it: the cull's full read after a fast
            # one, the warm start's step-0 read.
            kind = "fast" if is_fast else "full" if full else "s1"
            name = f"{step}{'' if control else '_' + kind}"
            np.savez(out / "reads" / f"{name}.npz", **raw)
            if glob is not None:  # the probe states, which `fit_prior_run` summarises again
                np.save(out / "reads" / f"{name}_probes.npy", glob)
            mle_raw = reference_read(cfg, step, full, "s2_u" in raw) if against_mle else None
            lists = list_summary(raw["s1_lists"], reader.n_reads) if "s1_lists" in raw else None
            idx, base = index, base_raw
            if is_fast:
                idx, base = fast
                raw = kread.s1_subset(index, raw, reader.fast_q)[1]
                mle_raw = None if mle_raw is None else kread.s1_subset(index, mle_raw, reader.fast_q)[1]
            summ = kread.summarise(idx, raw, base, cfg.lambdas, mle=mle_raw, glob=glob, tol=cfg.nll_tol)
            if control_dir is not None and step and (control_dir / "reads" / f"{step}.npz").is_file():
                summ["vs_control"] = vs_control(idx, raw, summ, control_dir, step, cfg, base,
                                                reader.fast_q if is_fast else None, index)
            if "s1_conf_u" in raw:  # the test-conformed np read beside its queries' own read
                summ["np_conformed"] = conformed_summary(index, raw)
            # S1 without the near-duplicate queries, and without the truths the exclusion holds, against base's alike
            if clean is not None and not is_fast:
                summ["no_neardup"] = kread.subset_sel(index, raw, base_raw, clean, cfg.lambdas)
            if inp.s1_held is not None and not is_fast:
                summ["held_free"] = kread.subset_sel(index, raw, base_raw, ~inp.s1_held, cfg.lambdas)
            summ |= {"step": step, "alpha": float(run.alpha.item()), "read_seconds": time.monotonic() - t,
                     "read": kind, "file": name, "queries": int(len(idx["s1_e180"])),
                     "train_overflow": {k: state[k] for k in ("edge_overflow", "hit_overflow")}} | (note or {})
            if lists is not None:
                summ["lists"] = lists
            if entropy is not None:
                summ["depth_entropy"] = entropy
            # The autocull reads the reads of one population: the fast reads' subset when there are fast reads, the
            # last read (every query, after training) left out.
            same = is_fast or fast is None
            summ["cull"] = None
            if control and same and step < cfg.steps:
                summ["cull"] = cull(cfg, state["cull"], step, summ, cull_trace(idx, raw, summ))
                summ["cull_trend"] = state["cull"]["trend"]
            reads_log.write(json.dumps(summ, default=float) + "\n")
            reads_log.flush()
            board.read(json.loads(json.dumps(summ, default=float)))
            log(f"read {step}: " + json.dumps({k: summ.get(k) for k in ("sel", "vs_ref", "nll", "swap_gate", "pass", "probe")}, default=float))
            if control and cfg.arm == "full" and step < cfg.boundary:
                i = next_alpha(state["alpha_i"], summ["nll"]["guard"], len(cfg.alphas), cfg.nll_tol)
                if i != state["alpha_i"]:
                    log(f"NLL guard gap: alpha {cfg.alphas[state['alpha_i']]} -> {cfg.alphas[i]}"
                        + (": the matching stream trains at weight 0" if cfg.alphas[i] == 0 else ""))
                    state["alpha_i"] = i
                    run.alpha.fill_(cfg.alphas[i])
            if control:
                state["donor_high"] = state["donor_high"] + 1 if summ["swap_gate"]["gain"] > cfg.kill_donor else 0
            result["last_read"] = {k: summ.get(k) for k in ("step", "read", "sel", "vs_ref", "vs_base", "nll", "swap_gate", "pass")}
            save_live(step)
            return summ

        def on_log(step, rec, tot, idle_wall, norms):
            if not rec.pop("first_window"):  # a loader's first window is its startup (workers, cold pages)
                waits.append((step, *idle_wall))
            ids = np.arange(step + 1 - len(norms), step + 1, dtype=np.float32)
            norms_log.write(np.column_stack([ids, norms]).astype(np.float32).tobytes())
            norms_log.flush()
            for k in ("edge_overflow", "hit_overflow"):
                state[k] += int(tot[k])
            train_log.write(json.dumps(rec) + "\n")
            train_log.flush()
            board.train(rec)
            if tot["edge_overflow"] or tot["hit_overflow"]:
                kill("overflow", step + 1)
            if tot["nonfinite"]:
                kill("non-finite loss or gradient", step + 1)
            recent = [(w, t) for s_, w, t in waits if s_ > step - cfg.kill_wait_steps]
            if step - phase_start[0] >= cfg.kill_wait_steps and sum(w for w, _ in recent) > cfg.kill_wait * sum(t for _, t in recent):
                kill("GPU idle", step + 1)

        saved = [time.monotonic()]  # the live state's last checkpoint

        def save_live(step: int) -> None:
            """The live state at `step` (ckpt.pt). Only where a log window just closed (`on_log` ran: its totals,
            the overflow counts and the kill lines, are in `state` and checked), so a resume continues as if the
            run had not stopped."""
            state["step"] = step
            state["gauge_weight"] = float(run.gauge_weight) if run.gauge_sized and (cfg.readout or cfg.inverse) else None
            checkpoint = run.checkpoint(state)
            if inp.fit is not None:
                checkpoint["fit_binding"] = inp.fit
            save_atomic(checkpoint, out / "ckpt.pt")
            saved[0] = time.monotonic()

        def on_step(step) -> bool:
            if time_first_step and step == first:
                torch.cuda.synchronize(device)
                log(f"first update complete: {json.dumps({'step': step + 1, 'compile': compile_record()})}")
            progress[0] = step + 1
            if in_rank[0]:
                state["alpha_steps"][state["alpha_i"]] += 1
            read = step + 1 in read_at
            if read and reader is None:
                with contextlib.ExitStack() as averaged:
                    for ema in run.emas.values():
                        averaged.enter_context(ema.applied())
                    save_ema(step + 1)
                save_live(step + 1)
            elif read:
                check_read(step, do_read(step + 1))
            elif (step + 1) % cfg.log_every:
                return False  # mid-window: no checkpoint (`save_live`)
            if cfg.stop_after and time.monotonic() - t_start >= cfg.stop_after and step + 1 < cfg.steps:
                if not read:
                    save_live(step + 1)
                result.update(status="paused", step=step + 1)
                raise _Paused
            if read or time.monotonic() - saved[0] < cfg.checkpoint_every:
                return read  # a read's wall time is not the loader's or the GPU's (Run.steps restarts its window)
            save_live(step + 1)
            return True  # nor is the checkpoint's

        def check_read(step: int, summ: dict) -> None:
            """The kill lines and the autocull on the read of `step + 1`."""
            # A run without a likelihood term (`likelihood` off) reads its NLL but is not held to it.
            if cfg.likelihood and step + 1 >= cfg.kill_nll_after * cfg.steps and summ["nll"]["base"]["excess"] > cfg.kill_nll:
                kill("NLL over base + kill_nll", step + 1)
            if cfg.arm == "full" and state["donor_high"] >= 2:
                kill("donor gain over kill_donor at two consecutive reads", step + 1)
            if (reason := summ["cull"]) is not None:
                if summ["read"] != "full":  # the run's result: the full read where it stops
                    do_read(step + 1, full=True, control=False)
                result.update(status="culled", reason=reason, step=step + 1)
                raise _Killed(reason)

        phase_start, in_rank = [0], [False]
        first = state["step"]
        todo = [(phase, max(start, first), stop, with_rank) for phase, start, stop, with_rank in run.phases()]
        reader_inputs = ()
        if reader is not None:
            reader.graphs(run.net, run.pool)
            if not defer_read_warmup:
                reader_inputs = reader.warm_inputs(read_warmup, fp32=False)
        log(f"prewarm: {json.dumps(run.prewarm(todo, reader_inputs) | {'compile': compile_record()})}")
        if run.init is not None and not cfg.resume and (cfg.cull or not cfg.fast_reads):
            # The warm start before any update, against the base read: the shift the init itself makes (the library
            # dropped; with Q on, Q's fresh gate for the checkpoint's), apart from what training moves.
            # "init_shift" names what that shift holds, so it is not read as the library's alone. A run reading
            # only at its end (fast reads, no cull) skips it with the cull's reads.
            do_read(0, full=False, control=False, note={"init_shift": "library+gate" if cfg.query else "library"})
        for phase, start, stop, with_rank in todo:
            if start >= stop:
                continue
            phase_start[0], in_rank[0] = start, with_rank
            waits.clear()
            run.steps(phase, start, stop, with_rank, on_log, on_step, closes=frozenset(read_at))
        result.update(status="done", step=cfg.steps)
    except (_Killed, _Paused):
        pass
    except BaseException as e:  # a crash still leaves its status
        import traceback

        result.update(status="crashed", error=repr(e), traceback=traceback.format_exc(), step=progress[0])
        raise
    finally:
        result["checkpoint_step"] = state["step"]
        result["matching_weight"] = matching_weight(cfg, state["alpha_steps"])
        result["gauge_weight"] = state.get("gauge_weight")
        result["seconds"] = time.monotonic() - t_start
        result["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30
        for f in (reads_log, train_log, board, norms_log):
            if f is not None:
                f.close()
        if (out / NORMS).exists():
            result["grad_norms"] = summarise_norms(out, cfg.log_every)
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    log(json.dumps(result))
    return result


def reference_read(cfg: OConfig, step: int, full: bool, s2: bool) -> dict | None:
    """The reference run's read at `step` (`mle_dir`), the one a read of this step pairs with: none at step 0 (a
    reference run reads from `read_every` on: the warm start's is judged against base alone), nor for a full read
    where the reference read fast (the cull's full read off the full-read steps: judged against base, as its
    record's "reference" says) or without the S2 this read (`s2`: it read S2) pairs with it."""
    if not step:
        return None
    ref = dict(np.load(Path(cfg.mle_dir) / "reads" / f"{step}.npz"))
    return None if full and (not read_whole(ref) or (s2 and "s2_u" not in ref)) else ref


def read_whole(raw: dict) -> bool:
    """Whether read `raw` read all of S1 (a full read; a fast one leaves its own scores NaN off the fast set), with
    or without the kg pass (`kg_reads`)."""
    return bool(np.isfinite(raw["s1_u"][:, 0]).all())


def fit_prior_run(run: Path) -> dict:
    """The scalar prior fitted on run `run`'s last full read (`fit_prior`; `--prior scalar` runs), on CPU after the
    run rather than in its GPU slot (8 min of omnirow-b's 38, on cold pages): writes what `fit_prior` writes and
    returns its result. The config is the run's own (`evaluate.run_config`)."""
    from casmi.omni.evaluate import run_config

    status = json.loads((run / "result.json").read_text()).get("status") if (run / "result.json").exists() else None
    if status not in ("done", "culled"):  # as the in-train fit: a paused or crashed run's last read is not its end
        raise ValueError(f"{run} is {status or 'unfinished'}: the prior is fitted on a done or culled run")
    cfg = run_config(json.loads((run / "config.json").read_text()))
    if cfg.prior != "scalar":
        raise ValueError(f"{run} has prior {cfg.prior!r}: the scalar prior is fitted on --prior scalar runs")
    reads = [json.loads(x) for x in (run / "reads.jsonl").read_text().splitlines()]
    if not (full := [r for r in reads if r["read"] == "full"]):
        raise ValueError(f"{run} has no full read to fit the prior on")
    step = full[-1]["step"]
    # Runs before the record named its file: the controlled read's, `<step>`, unless a fast read took that name
    # (a cull's uncontrolled full read was saved as `<step>_full`).
    name = full[-1].get("file") or (f"{step}_full" if (run / "reads" / f"{step}_full.npz").exists() else str(step))
    probes = run / "reads" / f"{name}_probes.npy"
    raw = dict(np.load(run / "reads" / f"{name}.npz"))
    if "s2_u" not in raw:
        raise ValueError(f"{run} read no S2 at its last read (`kg_reads` off): the scalar prior fits on S2")
    read = {"step": step, "raw": raw,
            "glob": np.load(probes) if probes.exists() else None,
            "mle": reference_read(cfg, step, True, True) if cfg.arm == "full" and cfg.reference == "mle" else None}
    index = dict(np.load(run / "index.npz"))
    groups, sel = Path(cfg.groups), Path(cfg.sel)
    reads_g = Groups.load(held_groups(sel, groups), groups)  # the reads' groups (`Inputs.reads`: no exclusion)
    s1_ik14 = ktrain.s1_tables(sel)[0]["ik14"]  # the readers' S1 lists (`ktrain.Reader.lists`)
    res = fit_prior(cfg, index, read, dict(np.load(cfg.base_path())), s1_ik14, s2_classes(index, reads_g, groups), run)
    print(f"prior fit at read {step}: {json.dumps(res, default=float)}", flush=True)
    return res


def s2_classes(index: dict, g: Groups, groups: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per S2 cell its prior class and literature count (`prior.molecule_classes`): a row listed in its drawn form
    is generated (as a served list would show it), any other by its InChIKey14 (`data.list_keys`)."""
    from casmi.omni.contracts import PRIOR_CLASSES

    key, vocab = odata.list_keys(groups, g)
    lpos = g.g_off[index["s2_group"]] + index["s2_pos"]
    ik14 = pl.Series([vocab[k] if k >= 0 else "" for k in key[lpos]])
    cls_, lit = molecule_classes(ik14)
    drawn = index["s2_drawn"].astype(bool)
    cls_[drawn] = PRIOR_CLASSES.index("generated_one")
    lit[drawn] = 0
    return cls_, lit


def _rr_by_source(score: np.ndarray, q: np.ndarray, true: np.ndarray, generated: np.ndarray, nq: int,
                  e180: np.ndarray | None = None) -> dict:
    """Own RR per query against every rival (cells of finite score), the database rivals alone and the generated
    ones alone (a query whose set is empty reads NaN): the mean (sel's halves where `e180` is given)."""

    out = {}
    cand = ~true & np.isfinite(score)  # NaN: not in the read's rival set
    for name, riv in (("all", cand), ("database", cand & ~generated), ("generated", cand & generated)):
        better, tied, ok = kread.ranks(score, q, true, riv, nq)
        has = np.bincount(q, weights=riv, minlength=nq) > 0
        rr = np.where(ok & has, kread.rr_top1(better, tied)[0], np.nan)
        out[name] = kread.split(rr, e180) if e180 is not None else {"mean": float(np.nanmean(rr)), "n": int(np.isfinite(rr).sum())}
    return out


def fit_prior(cfg: OConfig, index: dict, read: dict, base_raw: dict, s1_ik14, s2_cls: tuple, out: Path) -> dict:
    """The scalar prior (`prior.ScalarPrior.fit`) on a full read's frozen scores (`read`: its step, raw read,
    probe states, reference read), fitted on S1 and on S2 apart and reported side by side, a diagnostic only: no
    prior is served (`served` "none"; the run's result is the read without one). S2: every row of a member's list,
    members uniform, drawn rows generated (35% of its truths), so every class is fitted. S1: the "all" rivals,
    queries weighted as sel weighs them (its e180 and other halves each half the mass), the generated classes held
    at S2's offsets from natural (6 S1 truths are, outside the database; the held beta absorbs them). Each is
    cross-fitted (S1 over kread's halves of the queries, S2 over halves of its groups) and applied to the other set
    out of sample (S1's on S2 with its held offsets from the other half of S2). S1's cross-fit sel picks lambda on
    the same halves its prior was fitted on, so its lambda depends on its own labels: `sel_lambda1` is the clean
    number (lambda 1 is the fit's own rule). Per set
    and prior the own RR by rival source (database rows, generated rows); per fit the truth share its posterior
    implies outside "natural" (`ScalarPrior.implied_share`) on each set, beside each set's own truths' share.
    Writes reads/<step>_prior.npz (S1 with the S2 fit) and prior_fit.json."""
    from casmi.omni.contracts import PRIOR_CLASSES

    raw = read["raw"]
    gen_classes = [c for c in PRIOR_CLASSES if c.startswith("generated")]
    natural = PRIOR_CLASSES.index("natural")
    # S1 cells and weights.
    c1, l1 = molecule_classes(s1_ik14)
    q1, t1 = index["s1_q"], index["s1_true"].astype(bool)
    e180 = index["s1_e180"].astype(bool)
    nq1 = len(e180)
    w1 = np.where(e180, 0.5 / max(e180.sum(), 1), 0.5 / max((~e180).sum(), 1)) * nq1
    u1 = raw["s1_u"][:, 0].astype(np.float64)
    r1 = np.isin(index["s1_kind"], kread.RIVALS["all"]) | t1
    g1 = index["s1_kind"] == kread.S1_KINDS.index("generated")
    half1 = kread.S1(index, raw).half
    # S2 cells and weights.
    c2, l2 = s2_cls
    q2, u2 = index["s2_m"], raw["s2_u"].astype(np.float64)
    t2 = index["s2_pos"] == index["s2_truth"]
    nq2 = int(q2.max()) + 1
    w2 = np.ones(nq2)
    g2 = np.isin(c2, [PRIOR_CLASSES.index(c) for c in gen_classes])
    grp = index["s2_group"]
    ug = np.unique(grp)
    half2 = np.isin(grp, ug[np.random.default_rng(0).permutation(len(ug)) < len(ug) // 2])
    every2 = np.ones(len(q2), bool)

    def fit_s2(m):
        return ScalarPrior.fit(c2[m], l2[m], u2[m], q2[m], t2[m], w2)

    s2_fit = fit_s2(every2)
    held = {c: s2_fit["beta"][c] - s2_fit["beta"]["natural"] for c in gen_classes}

    def fit_s1(m):
        return ScalarPrior.fit(c1[m], l1[m], u1[m], q1[m], t1[m], w1, held=held)

    def s1_on_s2():
        """S2's cells scored by S1's fit, its held offsets from the S2 fit on the other half of S2's groups (S2's
        labels enter S1's fit only there: out of sample per half)."""
        p = np.zeros(len(q2))
        for h in (True, False):
            other = fit_s2(half2 != h)
            f = ScalarPrior.fit(c1[r1], l1[r1], u1[r1], q1[r1], t1[r1], w1,
                                held={c: other["beta"][c] - other["beta"]["natural"] for c in gen_classes})
            mine = half2 == h
            p[mine] = ScalarPrior.score(f, c2[mine], l2[mine])
        return p

    def crossed(fit, cls_, lit, q, half_of_cell, mask):
        """Each half's cells scored by the fit on the other half."""
        p = np.zeros(len(q))
        for h in (True, False):
            f = fit(mask & (half_of_cell != h))
            mine = half_of_cell == h
            p[mine] = ScalarPrior.score(f, cls_[mine], lit[mine])
        return p

    fits = {"s1": fit_s1(r1), "s2": s2_fit}
    s1_share = lambda f: ScalarPrior.implied_share(f, c1[r1], l1[r1], u1[r1], q1[r1], w1, c1[r1] != natural)  # noqa: E731
    s2_share = lambda f: ScalarPrior.implied_share(f, c2, l2, u2, q2, w2, c2 != natural)  # noqa: E731
    prior_s1 = {"none": np.zeros(len(q1)), "s1": crossed(fit_s1, c1, l1, q1, half1[q1], r1)}
    prior_s2 = {"none": np.zeros(len(q2)), "s2": crossed(fit_s2, c2, l2, q2, half2, every2)}
    prior_s1["s2"] = ScalarPrior.score(s2_fit, c1, l1)
    prior_s2["s1"] = s1_on_s2()
    s1_rr = {k: _rr_by_source(np.where(r1, u1 + p, np.nan), q1, t1, g1, nq1, e180) for k, p in prior_s1.items()}
    s2_rr = {k: _rr_by_source(u2 + p, q2, t2, g2, nq2) for k, p in prior_s2.items()}
    summs = {}
    for k in ("s2", "s1"):  # kread's summary with each fit's prior on S1 (lambda cross-fitted over its grid)
        with_prior = raw | {"s1_prior": prior_s1[k].astype(np.float32)}
        summs[k] = kread.summarise(index, with_prior, base_raw, cfg.lambdas, mle=read["mle"], glob=read["glob"],
                                   tol=cfg.nll_tol)
        if k == "s2":
            np.savez(out / "reads" / f"{read['step']}_prior.npz", **with_prior)
    brief = lambda sm: {"sel": sm["sel"]["sel"], "sel_lambda0": sm["sel"]["sel_lambda0"],  # noqa: E731
                        "sel_lambda1": sm["sel"]["by_lambda_in_sample"].get(1.0), "lambda_halves": sm["sel"]["lambda_halves"],
                        "vs_ref": sm["vs_ref"]["sel"], "e180_rule": sm["e180_rule"]}
    truth_share = {"s1": float((w1 * np.bincount(q1[t1], weights=c1[t1] != natural, minlength=nq1)).sum() / w1.sum()),
                   "s2": float((c2[t2] != natural).mean())}
    res = {"step": read["step"], "served": "none",
           "betas": {k: f["beta"] | {"gamma": f["gamma"], "tau": f["tau"]} for k, f in fits.items()},
           "non_natural_share": {"truths": truth_share,
                                 **{k: {"s1": s1_share(f), "s2": s2_share(f)} for k, f in fits.items()}},
           "s1_rr_by_source": s1_rr, "s2_rr_by_source": s2_rr,
           "s1_with_s2_prior": brief(summs["s2"]), "s1_with_s1_prior_crossfit": brief(summs["s1"]),
           "classes": {"s1_cells": np.bincount(c1, minlength=5).tolist(), "s1_truths": np.bincount(c1[t1], minlength=5).tolist(),
                       "s2_cells": np.bincount(c2, minlength=5).tolist(), "s2_truths": np.bincount(c2[t2], minlength=5).tolist()}}
    (out / "prior_fit.json").write_text(json.dumps({"fits": fits, "read": res, "summaries": summs}, indent=1,
                                                   default=float) + "\n")
    return res


CULL_STATE = {"below": 0, "nll_over": 0, "swap_over": 0, "trail": []}


def cull_trace(idx: dict, raw: dict, summ: dict) -> dict:
    """A read as the autocull pairs it with the reads before it (`cull`; `idx`, `raw` the read `summ` summarises):
    per query its own RR at the read's cross-fitted lambdas (sel's), per spectrum the guard's NLL, and what pairs
    them: the queries' e180 flags and each spectrum's query (the guard's clusters)."""

    s = kread.S1(idx, raw)
    return {"rr": s.own_x("all", tuple(summ["sel"]["lambda_halves"]))["rr"], "nll": raw["nll"].astype(np.float64),
            "e180": s.e180, "nll_q": np.asarray(idx["nll_q"])}


def vs_control(idx: dict, raw: dict, summ: dict, control: Path, step: int, cfg: OConfig, base: dict,
               fast_q: np.ndarray | None, index: dict) -> dict:
    """This read (`raw`, summarised as `summ`, over `idx`) minus the control run's read of its step, paired
    (`OConfig.control_dir`): sel at each run's own cross-fitted lambdas, e180-balanced as the reference comparison,
    and the guard's NLL, cluster-robust by query (tol 0: the excess is the difference). A fast read pairs the
    control's on the fast queries (`fast_q`, of the full `index`)."""
    theirs = dict(np.load(control / "reads" / f"{step}.npz"))
    if fast_q is not None:
        theirs = kread.s1_subset(index, theirs, fast_q)[1]
    their = kread.summarise(idx, theirs, base, cfg.lambdas, tol=cfg.nll_tol)
    d = cull_trend(cull_trace(idx, raw, summ), cull_trace(idx, theirs, their))
    # Whether both read the same S1 rows (a read's unread rows are NaN): a fast draw or layout of another plan would not.
    same_rows = bool(np.array_equal(np.isnan(raw["s1_u"]).any(1), np.isnan(theirs["s1_u"]).any(1)))
    return {"control": str(control), "sel": d["sel"], "nll": d["nll"], "control_sel": their["sel"]["sel"],
            "same_rows": same_rows}


def cull_trend(now: dict, before: dict) -> dict:
    """Read `now` minus read `before` (`cull_trace`s of one population), paired: sel (e180-balanced, as the
    reference comparison) and the guard's NLL (cluster-robust by query); each {"mean", "se"}."""

    sel = kread.paired_sel(now["rr"], before["rr"], now["e180"])
    nll = kread.nll_guard(now["nll"], before["nll"], 0.0, now["nll_q"])
    return {"sel": {"mean": sel["mean"], "se": sel["se"]}, "nll": {"mean": nll["excess"], "se": nll["se"]}}


def cull(cfg: OConfig, c: dict, step: int, summ: dict, trace: dict) -> str | None:
    """The autocull's verdict on the read of `step` (`OConfig.cull`; `trace` its `cull_trace`; `c` the running
    state, `CULL_STATE`, updated in place: the counts, the last two reads' traces, and in "trend" this read's paired
    differences from them): the reason to stop, or None. From `cull_after` on:
    - sel paired below the reference by over `cull_se` SE at two consecutive reads, and not rising since the read
      before (its paired difference under `cull_trend_se` SE);
    - the NLL guard's excess over its tol + 2 SE at two consecutive reads, and not falling since the read before
      (only with a likelihood term: `OConfig.likelihood`);
    - the swap control's share of the own-spectra gain over 1/3 at two consecutive reads (C1's gate; RR against the
      reference, while the own gain is positive);
    - sel's paired gain since two reads before under `cull_gain` by over `cull_trend_se` SE.
    The trends are why: a run below a line while it recovers (job 20811, culled at 2400 on an NLL excess of .198,
    .105, .064 with sel still rising) has not shown where it ends. A line without the reads it pairs with (fewer
    than two before) is judged without its trend. They replace no controller: the guard and the gates are
    reported."""
    trail = c.setdefault("trail", [])
    trend = [cull_trend(trace, t) for t in trail]  # against the read two before, then the read before
    trail.append(trace)
    del trail[:-2]
    c["trend"] = {"vs_last": trend[-1] if trend else None, "vs_two_before": trend[0] if len(trend) == 2 else None}
    if not cfg.cull or step < cfg.cull_after:
        return None
    controlled = "vs_control" in summ
    vs, g = summ["vs_control" if controlled else "vs_ref"]["sel"], summ["nll"]["guard"]
    own, swap = summ["s1"]["all"]["own_vs_ref"]["rr"]["mean"], summ["swap_gate"]["gain"]
    c["below"] = c["below"] + 1 if vs["mean"] + cfg.cull_se * vs["se"] < 0 else 0
    c["nll_over"] = c["nll_over"] + 1 if cfg.likelihood and g["excess"] > g["tol"] + 2 * g["se"] else 0
    c["swap_over"] = c["swap_over"] + 1 if own > 0 and swap > own / 3 else 0
    last, two = c["trend"]["vs_last"], c["trend"]["vs_two_before"]
    k = cfg.cull_trend_se
    # An SE the reads cannot give (a population of fewer than two queries a half): no trend for the guards, which then
    # fire as without one; the gain line then judges the gain alone.
    rising = last is not None and math.isfinite(last["sel"]["se"]) and last["sel"]["mean"] > k * last["sel"]["se"]
    falling = last is not None and math.isfinite(last["nll"]["se"]) and last["nll"]["mean"] < -k * last["nll"]["se"]
    if c["below"] >= 2 and not rising:
        return f"sel below the {'control' if controlled else 'reference'} by over {cfg.cull_se} SE at two consecutive reads, not rising"
    if c["nll_over"] >= 2 and not falling:
        return "NLL excess over tol + 2 SE at two consecutive reads, not falling"
    if c["swap_over"] >= 2:
        return "swap share of the own-spectra gain over 1/3 at two consecutive reads"
    if not controlled and two is not None and two["sel"]["mean"] + k * np.nan_to_num(two["sel"]["se"]) < cfg.cull_gain:
        return f"sel gained under {cfg.cull_gain} by over {k} SE over two reads"
    return None


def cull_trail(out: Path, cfg: OConfig, step: int, index: dict, fast: tuple | None, fast_q: np.ndarray | None) -> list:
    """The autocull's trail (`CULL_STATE`'s "trail") rebuilt from a run's saved reads: the traces of its last two
    controlled reads of the cull's population (the fast reads when there are fast reads) up to `step`, for a
    checkpoint from before the trail was kept."""
    full = cfg.full_reads()
    steps = [s for s in cfg.read_steps() if 0 < s <= step and s < cfg.steps and (fast is None or s not in full)]
    recs = {(r["step"], r["read"]): r for r in map(json.loads, (out / "reads.jsonl").read_text().splitlines())}
    trail = []
    for s in steps[-2:]:
        raw, idx = dict(np.load(out / "reads" / f"{s}.npz")), index
        if fast is not None:
            idx, raw = fast[0], kread.s1_subset(index, raw, fast_q)[1]
        kind = "fast" if fast is not None else "full" if s in full else "s1"  # `do_read`'s
        trail.append(cull_trace(idx, raw, recs[(s, kind)]))
    return trail


def matching_weight(cfg: OConfig, alpha_steps: list[int]) -> dict | None:
    """The stream-B weight the run trained at (the full arm's): combined steps per alpha, and the share of them at
    alpha 0, where the NLL guard switched the matching stream off (a run mostly there did not test its stream).
    Counted to the run's last step, a checkpoint's to its own."""
    if cfg.arm != "full":
        return None
    n = sum(alpha_steps)
    return {"steps": {str(a): k for a, k in zip(cfg.alphas, alpha_steps, strict=True)}, "combined_steps": n,
            "zero_share": sum(k for a, k in zip(cfg.alphas, alpha_steps, strict=True) if a == 0) / max(n, 1)}


def recorded_omni(rec: dict) -> dict:
    """A run's recorded `OmniConfig` (`_omni_record`'s) with any field newer than the record at its default: the run
    had it. A field the record holds that today's config lacks stays, and differs."""
    return {f.name: f.default for f in fields(OmniConfig) if f.name != "model" and f.default is not MISSING} | rec


def _omni_record(oc: OmniConfig) -> dict:
    return {f.name: getattr(oc, f.name) for f in fields(oc) if f.name != "model"} | {"adducts": list(oc.adducts)}


def steady(windows: list[dict]) -> dict:
    """The log windows past each loader's first, weighted by their wall time: ms per step over every step (the
    gradient-cosine steps included, as training pays them) and over the plain windows only (no cosine taken), and
    the GPU-idle and loader-wait shares of the wall time."""
    ws = [w for w in windows if not w["first_window"]]
    plain = [w for w in ws if "grad_cos" not in w]
    wall = lambda xs: sum(w["ms_per_step"] * w["steps"] for w in xs)  # noqa: E731
    per_step = lambda xs: wall(xs) / sum(w["steps"] for w in xs) if xs else float("nan")  # noqa: E731
    share = lambda k: sum(w[k] * w["ms_per_step"] * w["steps"] for w in ws) / wall(ws) if ws else float("nan")  # noqa: E731
    return {"ms_per_step": per_step(ws), "ms_per_plain_step": per_step(plain), "gpu_idle": share("gpu_idle"),
            "loader_wait": share("loader_wait"), "steps": int(sum(w["steps"] for w in ws))}


def _parts_of(events) -> list[tuple[object, str]]:
    """Each host event of profiler `events` with its part (`attribute`)."""
    from torch.autograd import DeviceType

    def up(e):
        while e is not None:
            yield e
            e = e.cpu_parent

    bwd = "autograd::engine::evaluate_function: "

    def kind(e):
        """("bwd", sequence number) or ("fwd", scope) or None, from the innermost marking ancestor."""
        for a in up(e):
            if a.name.startswith(bwd):
                return "bwd", a.sequence_nr
            if a.name.startswith(SCOPE):
                return "fwd", a.name.removeprefix(SCOPE)
        return None

    events = [e for e in events if e.device_type == DeviceType.CPU]
    kinds = [kind(e) for e in events]
    scope_of = {}
    for e, k in zip(events, kinds, strict=True):
        if k is not None and k[0] == "fwd" and e.sequence_nr >= 0:
            scope_of.setdefault(e.sequence_nr, k[1])
    out = []
    for e, k in zip(events, kinds, strict=True):
        name = ("other" if k is None else f"fwd:{k[1]}" if k[0] == "fwd" else f"bwd:{scope_of.get(k[1], 'other')}")
        if name in ("fwd:backward", "fwd:optimiser"):  # the scopes' own ops (backward's launch, the optimiser)
            name = name.removeprefix("fwd:")
        out.append((e, name))
    return out


def attribute(events, time: str = "self_device_time_total") -> dict[str, float]:
    """Profiler events (`torch.profiler.profile().events()`) summed by part, in ms of `time` (each op's own kernels by
    default): an op inside a `SCOPE` record_function scope is that scope's forward ("fwd:<name>", the innermost); a
    backward node's ops are the backward of the scope its forward op ran in ("bwd:<name>", matched by the autograd
    sequence number; "bwd:other" where none, e.g. the gradients' accumulation); the rest "other". Host events alone
    are summed: a device event (a kernel, a scope's device-side annotation) is already in the self time of the host
    op that launched it, so counting it too would count each kernel twice."""
    out: dict[str, float] = {}
    for e, name in _parts_of(events):
        out[name] = out.get(name, 0.0) + getattr(e, time) / 1e3
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def kernels_by_part(events) -> dict[str, dict[str, float]]:
    """Per part (`attribute`'s) the ms of each (launching op, kernel) pair, "op | kernel": the kernels `attribute`
    sums as each op's own device time, by name."""
    out: dict[str, dict[str, float]] = {}
    for e, name in _parts_of(events):
        for k in e.kernels:
            key = f"{e.name} | {k.name}"
            part = out.setdefault(name, {})
            part[key] = part.get(key, 0.0) + k.duration / 1e3
    return out


@contextlib.contextmanager
def part_scopes(net: nn.Module):
    """Each of `net`'s `PARTS` children's forward inside a `SCOPE` record_function scope (eager calls only)."""
    handles, open_ = [], {}

    def pre(name):
        def hook(mod, args):
            open_.setdefault(name, []).append(torch.profiler.record_function(SCOPE + name).__enter__())
        return hook

    def post(name):
        def hook(mod, args, out):
            open_[name].pop().__exit__(None, None, None)
        return hook

    for child, part in PARTS.items():
        mod = getattr(net, child, None)
        if isinstance(mod, nn.Module):
            handles += [mod.register_forward_pre_hook(pre(part)), mod.register_forward_hook(post(part))]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def profile_parts(run: Run, phase_steps: tuple[int, int], with_rank: bool, n: int, top: int = 8) -> dict:
    """Per step the kernel time of each part (`attribute`: S, Q, E, R, prior forward and backward, the loss's own
    ops, the optimiser) over `n` real steps from `phase_steps[0]` (collated in-process), each run eagerly as the
    step graph runs it (`OmniStep`'s body, uncompiled OmniLoss, own totals), after one unprofiled warm step; and the
    eager step's wall time; each part's `top` costliest kernels by name (`kernels_by_part`). Eager: kernel time an
    inductor-fused graph would spend on elementwise ops is overstated, launch gaps are not counted."""
    from torch.profiler import ProfilerActivity, profile

    plan, cfg = run.inp.plan, run.cfg
    start, stop = phase_steps
    stop = min(start + n + 1, stop)
    shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
    steps = {}

    def step_of(b):
        if b not in steps:
            sets = step_sets(run.param_sets, run.opt_sets, shapes[b])
            steps[b] = OmniStep(run.loss(shapes[b]),
                                sets, [run.emas[s] for s, _, _ in sets],
                                StaticBatch(shapes[b], run.device), plan.nll_per_batch, plan.units_per_batch,
                                run.alpha, qce_weight=cfg.qce_weight, gauge_weight=run.gauge_weight, nll_terms=nll_terms(cfg))
        return steps[b]

    batches = list(odata.OmniStepBatches(plan, run.collates(shapes), start, stop, with_rank))
    walls, parts, kernels, profiled = [], {}, {}, 0
    with part_scopes(run.net):
        for i, (_, b, batch) in enumerate(batches):
            st = step_of(b)
            st.batch.load(batch["buf"])
            torch.cuda.synchronize()
            if i == 0:  # warm: allocator, autotuned kernels, lazy state
                st._prepare()
                st._body()
                torch.cuda.synchronize()
                continue
            t = time.perf_counter()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                st._prepare()
                st._body()
                torch.cuda.synchronize()
            walls.append(time.perf_counter() - t)
            events = prof.events()
            for k, v in attribute(events).items():
                parts[k] = parts.get(k, 0.0) + v
            for part, ks in kernels_by_part(events).items():
                for k, v in ks.items():
                    kernels.setdefault(part, {})[k] = kernels.get(part, {}).get(k, 0.0) + v
            profiled += 1
    per = {k: v / max(profiled, 1) for k, v in sorted(parts.items(), key=lambda kv: -kv[1])}
    kernel = sum(per.values())
    # The profiler can record no device activity at all (CUPTI held or left unusable by an earlier profiler in the
    # process): the eager wall stands, the attribution does not, and the record says so rather than reading as 0 ms.
    no_kernels = profiled > 0 and kernel == 0
    if no_kernels:
        print("profile_parts: the profiler recorded no CUDA kernels; by part not attributed", flush=True)
    by_part: dict[str, float] = {}
    for k, v in per.items():
        name = k.split(":", 1)[-1]
        by_part[name] = by_part.get(name, 0.0) + v
    return {"steps": profiled, "shapes": sorted({int(b) for _, b, _ in batches}), "kernels_recorded": not no_kernels,
            "kernel_ms_per_step": kernel,
            "eager_wall_ms_per_step": 1e3 * float(np.mean(walls)) if walls else float("nan"),
            "ms_per_step": per,
            # Each part's costliest kernels (ms per step): what a part's time is spent on, by name.
            "top_kernels": {p: dict(sorted(((k, v / profiled) for k, v in ks.items()), key=lambda kv: -kv[1])[:top])
                            for p, ks in kernels.items()} if profiled else {},
            "by_part_ms": dict(sorted(by_part.items(), key=lambda kv: -kv[1])),
            "by_part_share": {k: v / kernel for k, v in sorted(by_part.items(), key=lambda kv: -kv[1])} if kernel else {}}


_PART_IN_PATH = re.compile(r"(?:\.|_modules\[')(" + "|".join(sorted(PARTS, key=len, reverse=True)) + r")\b")
_FRAME = re.compile(r'File "([^"]*/src/casmi/[^"]*)", line (\d+)')


def _source_tag(node_schedule, descriptive_names) -> str:
    """An inductor kernel's name by where its nodes come from (`source_kernel_names`): the commonest of its nodes'
    part (`PARTS`, from the module stack: a backward node's is its forward's), direction (f: a forward node, also
    when the partitioner recomputes it in the backward; b: backward) and innermost casmi frame (file stem and
    line), e.g. E_b_kinetic_rows412."""
    from collections import Counter

    from torch._inductor.utils import aggregate_origins

    tags = Counter()
    for o in aggregate_origins(node_schedule):
        if o.op != "call_function":
            continue
        bwd = o.meta.get("fwd_nn_module_stack") is not None
        stack = o.meta.get("fwd_nn_module_stack" if bwd else "nn_module_stack") or {}
        part = next((PARTS[m.group(1)] for path, _ in reversed(list(stack.values()))
                     if (m := _PART_IN_PATH.search(str(path)))), "other")
        frames = _FRAME.findall(o.meta.get("stack_trace") or "")
        where = f"{Path(frames[-1][0]).stem}{frames[-1][1]}" if frames else "nostack"
        tags[f"{part}_{'b' if bwd else 'f'}_{where}"] += 1
    return tags.most_common(1)[0][0] if tags else "unknown"


@contextlib.contextmanager
def source_kernel_names():
    """Inductor's kernels compiled in the block named by source (`_source_tag`) instead of by their aten ops, with
    inductor's and AOTAutograd's caches off: a cached graph would keep its old names, and the renamed code must not
    enter the shared cache. A CUDA graph's replay has no host ops to attribute its kernels by, so its kernels must
    carry their source themselves (`profile_graph`)."""
    from torch._inductor import config as inductor_config
    from torch._inductor.codegen import triton as triton_codegen

    was = triton_codegen.get_fused_kernel_name
    triton_codegen.get_fused_kernel_name = _source_tag
    try:
        with inductor_config.patch(force_disable_caches=True):
            yield
    finally:
        triton_codegen.get_fused_kernel_name = was


_TAGGED = re.compile(r"^triton_(?:poi|red|per|tem|for|sco)_(.+)_\d+$")


def profile_graph(run: Run, phase_steps: tuple[int, int], with_rank: bool, replays: int, top: int = 40) -> dict:
    """The captured step graphs' own kernels, as training replays them (compiled, fused, graphed): per shape of
    the phase (each on the first step of `phase_steps` that takes it) the replay's wall time (CUDA events, no
    profiler), the sum of its kernels' times and their count (one profiled replay set of `replays`), so the gap
    between the two is the graph's idle time; its costliest kernels by name; and the kernel time by source tag
    (`source_kernel_names`; a kernel without one, an extern or a hand-written kernel, takes the tag of the inductor
    kernel launched last before it, marked "~"); and for the first shape one replay's kernels in launch order (tag,
    name, microseconds). The steps' weights (how many of the whole plan's steps each shape takes) give the step's mean.
    The graphs' replays step the weights: run inside `Run.undone`."""
    from torch.profiler import ProfilerActivity, profile

    plan = run.inp.plan
    start, stop = phase_steps
    shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
    buckets = plan.comb_bucket[start:stop] if with_rank else np.zeros(stop - start, np.int64)
    weights = np.bincount(plan.comb_bucket if with_rank else np.zeros(1, np.int64), minlength=len(shapes))
    collates = run.collates(shapes)
    per_shape = {}
    for b in np.unique(buckets).tolist():
        s = start + int(np.flatnonzero(buckets == b)[0])
        _, _, batch = next(iter(odata.OmniStepBatches(plan, collates, s, s + 1, with_rank)))
        step, _ = run.step_graph(("comb", b) if with_rank else ("nll",), shapes[b])
        if step.graph is None:
            continue  # not captured in the bench's steps
        step(batch["buf"])
        torch.cuda.synchronize()
        marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(replays)]
        for a, e in marks:
            a.record()
            step.graph.replay()
            e.record()
        torch.cuda.synchronize()
        walls = sorted(a.elapsed_time(e) for a, e in marks)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(replays):
                step.graph.replay()
            torch.cuda.synchronize()
        kernels = sorted((e for e in prof.profiler.kineto_results.events()
                          if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                         key=lambda e: e.start_ns())
        by_name, by_tag, tag, sequence = {}, {}, "start", []
        first = len(kernels) // replays  # one replay's launches, in order
        for i, e in enumerate(kernels):
            name, ms = e.name(), e.duration_ns() / 1e6 / replays
            if m := _TAGGED.match(name):
                tag = m.group(1)
                key = tag
            else:
                key = f"~{tag}"
            n_ms = by_name.setdefault(name[:160], [0.0, 0])
            n_ms[0] += ms
            n_ms[1] += 1
            by_tag[key] = by_tag.get(key, 0.0) + ms
            if i < first and not per_shape:
                sequence.append((key, name[:60], round(e.duration_ns() / 1e3, 1)))
        kernel_ms = sum(v for v, _ in by_name.values())
        part_ms: dict[str, float] = {}
        for k, v in by_tag.items():
            p = k.lstrip("~").split("_")[0] + ("_b" if "_b_" in k else "_f" if "_f_" in k else "")
            part_ms[p] = part_ms.get(p, 0.0) + v
        per_shape[b] = {
            "steps": int(weights[b]), "replay_ms_median": walls[len(walls) // 2], "replay_ms_min": walls[0],
            "kernel_ms": kernel_ms, "kernels": len(kernels) // replays,
            "by_part_ms": dict(sorted(part_ms.items(), key=lambda kv: -kv[1])),
            "by_tag_ms": dict(sorted(by_tag.items(), key=lambda kv: -kv[1])[:4 * top]),
            "top_kernels": {k: {"ms": v, "calls": c // replays}
                            for k, (v, c) in sorted(by_name.items(), key=lambda kv: -kv[1][0])[:top]}}
        if sequence:
            per_shape[b]["sequence"] = sequence
    w = {b: r["steps"] for b, r in per_shape.items()}
    mean = lambda key: sum(w[b] * r[key] for b, r in per_shape.items()) / max(sum(w.values()), 1)  # noqa: E731
    parts = {}
    for b, r in per_shape.items():
        for k, v in r["by_part_ms"].items():
            parts[k] = parts.get(k, 0.0) + w[b] * v / max(sum(w.values()), 1)
    return {"replays": replays, "replay_ms_mean": mean("replay_ms_median"), "kernel_ms_mean": mean("kernel_ms"),
            "by_part_ms_mean": dict(sorted(parts.items(), key=lambda kv: -kv[1])), "shapes": per_shape}


# Dynamo's compile stages a record keeps (`compile_times`' names): the whole compile, tracing, AOTAutograd (which
# a cache hit skips into), inductor's lowering and its kernels' compile, the guards, and the kernels' autotuning
# (Triton configs benchmarked on their first run, after the compile: outside "total").
COMPILE_STAGES = {"total": "_compile.compile_inner", "trace": "bytecode_tracing", "aot": "create_aot_dispatcher_function",
                  "inductor": "compile_fx_inner", "kernels": "async_compile.wait", "guards": "build_guards",
                  "autotune": "CachingAutotuner.benchmark_all_configs"}


class _Above(logging.Handler):
    """Hands a logger's records at `level` or above to `parent` (the logger's propagation, at its old level)."""

    def __init__(self, level: int, parent: logging.Logger):
        super().__init__(level)
        self.parent = parent

    def emit(self, record: logging.LogRecord) -> None:
        self.parent.handle(record)


class _Bypasses(logging.Handler):
    """AOTAutograd's cache bypasses by reason (its log's INFO records): a bypassed graph recompiles every run."""

    PREFIX = "Bypassing autograd cache due to: "

    def __init__(self):
        super().__init__(logging.INFO)
        self.reasons: dict[str, int] = {}

    def emit(self, record: logging.LogRecord) -> None:
        if (msg := record.getMessage()).startswith(self.PREFIX):
            key = msg.removeprefix(self.PREFIX)[:200]
            self.reasons[key] = self.reasons.get(key, 0) + 1

    @classmethod
    def installed(cls) -> _Bypasses:
        """The process's handler (one), and AOTAutograd's cache opened to custom autograd functions (the gather,
        segment pool and kinetics ops' `autograd.Function`s): by default each train graph holding one bypasses
        the cache and recompiles its joint graph every run. The cache key holds the function's traced forward and
        backward subgraphs, so an edit to either is a miss, not a stale hit."""
        torch._functorch.config.autograd_cache_allow_custom_autograd_functions = True
        log = logging.getLogger("torch._functorch._aot_autograd.autograd_cache")
        if not (mine := [h for h in log.handlers if isinstance(h, cls)]):
            mine = [cls()]
            # INFO reaches this handler alone: torch's own handlers up the tree see what they saw before (the
            # level the logger had), not every cache line.
            was = log.getEffectiveLevel()
            log.addHandler(mine[0])
            log.addHandler(_Above(was, log.parent))
            log.setLevel(min(was, logging.INFO))
            log.propagate = False
        return mine[0]


def compile_record(since: dict | None = None) -> dict:
    """The process's compiles so far: seconds by compile stage (Dynamo's `compile_times`, summed over calls) and
    the persistent caches' hits and misses (inductor's FX graph cache, AOTAutograd's), which a warm start reads.
    `since`: an earlier record, for the compiles between the two alone (a process that compiles several networks)."""
    from torch._dynamo.utils import compile_times, counters

    names, values = compile_times(repr="csv", aggregate=True)
    seconds = dict(zip(names, map(float, values), strict=True))
    caches = {k: v for k, v in (*counters["inductor"].items(), *counters["aot_autograd"].items())
              if k.startswith(("fxgraph_cache", "autograd_cache"))}
    out = {"seconds": {k: seconds[n] for k, n in COMPILE_STAGES.items() if n in seconds}, "caches": caches,
           "aot_bypass_reasons": dict(_Bypasses.installed().reasons)}
    if since is not None:
        out = {part: {k: d for k, v in now.items() if (d := v - since[part].get(k, 0))} for part, now in out.items()}
    return out


def profile_reads(cfg: OConfig, inp: Inputs, run: Run, *, cache_only: bool = False) -> dict:
    """A read's seconds by stage on the real path, the network as it stands (a read's time does not depend on its
    weights): the reader's setup, its graphs (compile and capture), a fast read twice (the first after the graphs)
    and a full read, each read's summary (`kread.summarise`) apart."""

    t = time.monotonic()
    lap = lambda: time.monotonic() - t  # noqa: E731
    out = {}
    reader = (QueryReader if cfg.read_layout == "query" else OmniReader)(cfg, inp.reads, inp.hits, run.device, inp.raw_peaks)
    if not cache_only:
        index = reader.index()
        base_raw = dict(np.load(cfg.base_path()))
    out["setup_s"] = lap()
    t = time.monotonic()
    reader.graphs(run.net, run.pool)
    warm_inputs = reader.warm_inputs()
    prewarm(warm_inputs)
    out["graphs_s"] = lap()  # compiled and warmed (`Run.prewarm`'s reads part); each first read captures
    out["graphs"] = len(warm_inputs)
    del warm_inputs
    out["compile"] = compile_record()
    if cache_only:
        return out
    if cfg.fast_reads:
        fast = kread.s1_subset(index, base_raw, reader.fast_q)
        for i in range(2):
            t = time.monotonic()
            raw, glob = reader(full=False, fast=True)
            out[f"fast_{i}_s"] = lap()
        t = time.monotonic()
        f_index, f_base = fast
        kread.summarise(f_index, kread.s1_subset(index, raw, reader.fast_q)[1], f_base, cfg.lambdas, glob=glob,
                        tol=cfg.nll_tol)
        out["fast_summary_s"] = lap()
    t = time.monotonic()
    raw, glob = reader(full=True)
    out["full_s"] = lap()
    # The reader's passes (`QueryReader`: s1, kg (0 s without kg_reads), with fp32_reads s1_own).
    out["full_sets_s"] = raw["seconds"].tolist()
    out["layout"] = getattr(reader, "layout", None)
    t = time.monotonic()
    kread.summarise(index, raw, base_raw, cfg.lambdas, glob=glob, tol=cfg.nll_tol)
    out["full_summary_s"] = lap()
    if glob is not None:  # its parts (`kg_reads`): the linear probes on the molecule states, and the rest
        t = time.monotonic()
        kread.probes(index, raw, glob)
        out["full_summary_probes_s"] = lap()
    t = time.monotonic()
    kread.summarise(index, raw, base_raw, cfg.lambdas, glob=None, tol=cfg.nll_tol)
    out["full_summary_without_glob_s"] = lap()
    out["glob_shape"] = None if glob is None else list(glob.shape)
    out["queries"] = {"all": int(len(index["s1_e180"])),
                      "fast": int(reader.fast_q.sum()) if cfg.fast_reads else None}
    return out


def bench(cfg: OConfig, start: int, n: int, profile_steps: int = 4, reads: bool = True, graph_replays: int = 0,
          startup_cache: Path | None = None) -> dict:
    """Step time on the real path (the plan, loader, collation and step graphs of steps [start, start + n) of the
    phase holding `start`), no run directory: per log window ms per step, the GPU-idle share and the loader wait,
    the first window (compile, capture, cold pages) reported apart. Then, each apart and each optional, the step
    graphs' kernels by source over `graph_replays` replays (`profile_graph`: the step graphs compile cold, under
    `source_kernel_names`), the step's kernel time by part over `profile_steps` eager steps (`profile_parts`) and
    the reads' seconds by stage (`profile_reads`). The step timing is printed before any of them runs. With
    `startup_cache`, the plan and the steps are `prepare-startup`'s (`startup.Steps`), as `train` reads them."""
    _Bypasses.installed()
    t0 = time.monotonic()
    t = [t0]

    def lap() -> float:
        t.append(time.monotonic())
        return t[-1] - t[-2]

    seconds = {}
    device = torch.device("cuda")
    cache = startup.Cache(startup_cache, cfg) if startup_cache is not None else None
    inp = inputs(cfg, cache=cache) if cache is not None else inputs(cfg)
    cfg = inp.cfg
    phase, a, b, with_rank = next(p for p in startup.phases(cfg) if p[1] <= start < p[2])
    stop = min(start + n, b)
    if cfg.sealed_fit and (cache is None or reads or profile_steps or graph_replays):
        raise ValueError("profile a sealed fit from staged steps, with internal reads and optional profiles disabled")
    stored = cache.open_steps(start, stop=stop) if cache is not None else None
    if stored is not None:
        stored.check(inp.plan, cfg, stop=stop)
    seconds["inputs"] = lap()
    run = Run(cfg, inp, device, stored)
    seconds["run"] = lap()
    named = source_kernel_names() if graph_replays else contextlib.nullcontext()
    with named:
        warm = run.prewarm([(phase, start, stop, with_rank)])
        seconds["prewarm"] = lap()  # compile and the warm-up calls; each graph captures in its first step
        warm["compile"] = compile_record()
        windows = []
        run.steps(phase, start, stop, with_rank, lambda step, rec, tot, iw, norms: windows.append(rec))
        seconds["steps"] = lap()
    out = {"ladder": cfg.name, "phase": phase, "stored_steps": stored is not None, "steps": [start, stop], "windows": windows,
           "steady": steady(windows),
           "shapes": [asdict(sh) for sh in (inp.plan.comb_shapes if with_rank else (inp.plan.nll_shape,))],
           "plan_info": {k: inp.plan.info.get(k) for k in ("comb", "units", "rank")}, "prewarm": warm,
           "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
           "reserved_gib": torch.cuda.memory_reserved() / 2**30, "phase_seconds": seconds,
           "seconds": time.monotonic() - t0}
    print(json.dumps(out, default=float), flush=True)
    if graph_replays:
        try:
            with run.undone():
                out["graph"] = profile_graph(run, (start, stop), with_rank, graph_replays)
        except Exception as e:  # noqa: BLE001  a profile's failure leaves the timing standing
            import traceback

            out["graph"] = {"error": repr(e), "traceback": traceback.format_exc()}
        print(json.dumps({"graph": out["graph"]}, default=float), flush=True)
    # The step graphs' pool out of the way: the eager profile's activations would otherwise sit on top of it. The
    # reads capture into a fresh pool: the old one went with its graphs (capturing into it trips the allocator).
    run.graphs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    handle = torch.cuda.graph_pool_handle()
    run.pool = lambda: handle
    for name, todo, fn in (("profile", profile_steps > 0, lambda: profile_parts(run, (stop, b), with_rank, profile_steps)),
                           ("reads", reads, lambda: profile_reads(cfg, inp, run))):
        if not todo:
            continue
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001  a profile's failure leaves the timing standing
            import traceback

            out[name] = {"error": repr(e), "traceback": traceback.format_exc()}
        print(json.dumps({name: out[name]}, default=float), flush=True)
    out["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30
    out["seconds"] = time.monotonic() - t0
    print(json.dumps({"seconds": out["seconds"], "peak_vram_gib": out["peak_vram_gib"]}), flush=True)
    return out


def count_rung(cfg: OConfig) -> None:
    """The rung 2 counts omni's kinetics emission reads (`OConfig.edges_dir`: kgroups.npz, ksel.npz, count.json with
    the window cap `hits`), counted again on this tree's packs (`groups`, `sel`): rung 2's `ktrain count` (rung2k's
    `count_isotopes`), on the compiled count. Every instance the likelihood may score (each member not held out
    against all its spectra, the exclusion left out: a superset) and the kgroups reads', and ksel's reads'; under the
    kinetics head's isotope sub-rows. For a pack under another peak cap (`casmi.e2s.repack`), then `prepare`."""
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    groups, sel, out = Path(cfg.groups), Path(cfg.sel), Path(cfg.edges_dir)
    out.mkdir(parents=True, exist_ok=False)
    g = Groups.load(held_groups(sel, groups), groups)
    reader = Reader(cfg, g, hits=0, device=torch.device("cuda"), with_counts=False)
    n = np.diff(g.spec_off)
    live = np.repeat(~g.held, n)
    kg = np.unique(np.r_[ktrain.keys_of(np.repeat(g.row, n)[live], g.spec[live]), reader.sets["kg"].keys])
    log(f"kgroups universe: {len(kg)} instances")
    rows = isotope_counter(torch.device("cuda"))
    res = {"kgroups": ktrain.count_universe(reader.sets["kg"].store, reader.sets["kg"].spectra, kg, cfg, out / "kgroups.npz",
                                     log, rows)}
    log(json.dumps(res["kgroups"]))
    s1 = reader.sets["s1"]
    res["ksel"] = ktrain.count_universe(s1.store, s1.spectra, s1.keys, cfg, out / "ksel.npz", log, rows)
    log(json.dumps(res["ksel"]))
    res |= {"hits": max(res["kgroups"]["widest"], res["ksel"]["widest"], 1), "count_hits": cfg.count_hits,
            "groups": str(groups), "sel": str(sel), "seconds": time.monotonic() - t0,
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30}
    (out / "count.json").write_text(json.dumps(res, indent=1) + "\n")


def prepare(cfg: OConfig) -> None:
    """Edge counts of every instance an omni plan may score on kgroups' store (`OConfig.edges_path`): a base count
    plus the instances it lacks, counted the same way (`ktrain.count_universe`) and merged. The pair emission's base
    is kgroups' own (rung 1's prepare: the NLL, the rank units, the reads) and the lacking instances the group
    units' (`data.omni_universe`, both member sets; a mined table's rows too). The kinetics emission's base is rung
    2's count (`edges_dir`: the NLL and the reads, under its isotope rows) and the lacking instances the rank units'
    lists and the group units', counted under the same rows and window cap. `edges_base` replaces either base (a
    previous prepare's, on a store whose rows it counted). Rung 1's prepare (base read, ksel's counts) must have
    run, and rung 2's count for the kinetics emission. Then, for an arm that reads per query, S1's reads'
    (`prepare_read_edges`)."""
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    groups, sel = Path(cfg.groups), Path(cfg.sel)
    kinetics = cfg.emission == "kinetics"
    fit_binding(cfg)
    if kinetics and cfg.arm == "mle":
        raise ValueError("the kinetics mle arm reads rung 2's count as it is: nothing to prepare")
    base = Path(cfg.edges_base) if cfg.edges_base else Path(cfg.edges_dir) / "kgroups.npz" if kinetics else groups / "edges.npz"
    out = Path(cfg.edges) if cfg.edges else EDGES_KINETICS if kinetics else EDGES
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    if cfg.count_scope == "plan":
        if not cfg.unit_epochs:
            raise ValueError("a plan-scoped count needs the run's length in unit epochs: a step count's units depend "
                             "on the counted edges")
        # The run's own epochs: drawn from its groups and lists (exclusion applied), units and solo members both.
        tg, lists = training_lists(cfg)
        ct, ucfg = CostTables(store, spectra, None), odata.unit_config(cfg)
        universe = [odata.epoch_keys(odata.epoch_items(tg, lists, ct, ucfg, e, cfg.likelihood), lists)
                    for e in range(math.ceil(cfg.unit_epochs))]
    elif cfg.count_scope == "universe":
        g = Groups.load(held_groups(sel, groups), groups)  # also held groups, a superset of the run's
        key, vocab = odata.list_keys(groups, g)
        lists = odata.Lists.mined(g, key, Path(cfg.mined), vocab) if cfg.mined else odata.Lists.of_groups(g, key)
        universe = [odata.omni_universe(g, lists, m) for m in odata.UNIT_MEMBERS]
    else:
        raise ValueError(f"count_scope is universe or plan, not {cfg.count_scope!r}")
    if kinetics and not cfg.sealed_fit:  # rung 2's count has no lists: add the rank units and internal reads
        g = Groups.load(held_groups(sel, groups), groups)
        universe.append(ktrain.kgroups_universe(g, Reader(cfg, g, hits=0, device=torch.device("cuda"),
                                                          with_counts=False), cfg))
    keys = np.unique(np.concatenate(universe))
    top_up(cfg, base, out, keys, store, spectra, groups / "packed", log, t0)
    if cfg.read_layout == "query" and not cfg.sealed_fit:
        prepare_read_edges(cfg, log)


def prepare_read_edges(cfg: OConfig, log=print) -> None:
    """ksel's counted edges for every per-query S1 read instance (`OConfig.query_read_edges`): the rung's count (the
    instance reads', `OConfig.rung_read_edges`) plus the instances it lacks, the full reads' window rows under donor
    spectra (`QueryReader`; `ktrain.s1_terms`' keep_window). The `prepare` stage runs it after kgroups' counts for an
    arm that reads per query; the `read-edges` stage alone, for any."""
    if cfg.lattice:
        raise ValueError("lattice arms' reads are counted by the lattice stage")
    sel = Path(cfg.sel)
    base = cfg.rung_read_edges()[1]
    t = ktrain.s1_terms(*ktrain.s1_tables(sel), keep_window=True)
    keys = np.unique(ktrain.keys_of(t["row"].to_numpy(), t["spectrum"].to_numpy()))
    top_up(cfg, base, cfg.query_read_edges(), keys, PackedStore(sel / "packed"), PackedSpectra.load(sel / "spectra"),
           sel / "packed", log)


def stale_rows(edges: Path, packed: Path) -> str | None:
    """The rows id of the store at `packed` (`kpack.rows_id`), refusing the edge count `edges` if its .json record
    (`top_up`'s) was counted over this same store under another rows id: keyed by row ids the store has since
    permuted (`mine.reorder`). A count over another store (kgroups' under kmine, whose first rows are kgroups' and
    never move) is taken as it is, as is one without a record or from before records named their store."""
    rows, record = rows_id(packed), edges.with_suffix(".json")
    made = json.loads(record.read_text()) if record.exists() else {}
    if "store" in made and Path(made["store"]).resolve() == packed.resolve() and made.get("rows_id") != rows:
        raise ValueError(f"{edges} was counted over other row ids of {packed}: re-row it (`mine reorder`) or recount")
    return rows


def top_up(cfg: OConfig, base: Path, out: Path, keys: np.ndarray, store: PackedStore, spectra: PackedSpectra,
           packed: Path, log, t0: float | None = None) -> None:
    """`out` (and its .json record, its seconds since `t0`: the caller's start, else its own): `base`'s counted
    edges plus those of the `keys` (unique, sorted) it lacks, counted as it was (`ktrain.count_universe` at its
    window cap; the kinetics emission's isotope rows). `store` is the one at `packed`, whose rows id the record
    names (`stale_rows`)."""
    t0 = time.monotonic() if t0 is None else t0
    assert out != base, "a top-up writes its own edge file, not its base"
    rows = stale_rows(base, packed)
    have = np.load(base)
    missing = np.setdiff1d(keys, have["keys"], assume_unique=True)
    log(f"{out.name}: {len(keys)} instances, {len(missing)} not in {base}")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + "_new.npz")
    res = {"base": str(base), "base_counted": len(have["keys"]), "missing": len(missing), "emission": cfg.emission,
           "store": str(packed.resolve()), "rows_id": rows}
    if len(missing):
        rows = isotope_counter(torch.device("cuda")) if cfg.emission == "kinetics" else None
        res["count"] = ktrain.count_universe(store, spectra, missing, replace(cfg, count_hits=int(have["hits"])), part,
                                             log, rows)
        new = np.load(part)
        k = np.concatenate([have["keys"], new["keys"]])
        o = np.argsort(k)
        np.savez(out, keys=k[o], edges=np.concatenate([have["edges"], new["edges"]])[o],
                 widest=np.int64(max(int(have["widest"]), int(new["widest"]))), hits=have["hits"])
        part.unlink()
    else:
        np.savez(out, **dict(have))
    res["seconds"] = time.monotonic() - t0
    (out.with_suffix(".json")).write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(json.dumps(res, default=float))


def near_duplicates(cfg: OConfig, out: Path = NEARDUP, workers: int = 8) -> np.ndarray:
    """Per S1 query (index order) whether its truth is a near-duplicate of a training member: the same formula and
    skeleton (`casmi.structure.digests.skeletons`: heavy-atom graph, no bond orders or H) under another metric key,
    a tautomer or a drawing the key splits (the leakage audit's M5: 47 of S1's 882). Training members: kgroups'
    outside S2's groups. Written to `out` (with the S1 query ids), and read by `train` (`OConfig.neardup`)."""
    from casmi.structure.digests import skeletons

    groups, sel = Path(cfg.groups), Path(cfg.sel)
    st = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles", "formula"]).with_columns(
        pl.col("mol_id").cast(pl.Int64))
    s2 = pl.read_parquet(sel / "s2.parquet", columns=["group"])["group"].unique()
    mem = pl.read_parquet(groups / "members.parquet", columns=["mol_id", "group"]).filter(~pl.col("group").is_in(s2.implode()))
    train_ = mem.select("mol_id").unique().join(st, on="mol_id")
    queries = pl.read_parquet(sel / "queries.parquet", columns=["qid", "mol_id"]).sort("qid").with_columns(
        pl.col("mol_id").cast(pl.Int64)).join(st, on="mol_id", how="left", maintain_order="left")
    tsk = skeletons(train_["smiles"].to_list(), workers, extend=False)
    pairs = set(zip(tsk.tolist(), train_["formula"].to_list(), strict=True))
    keys = set(train_["key"].to_list())
    qsk = skeletons(queries["smiles"].to_list(), workers, extend=False)
    flag = np.array([s_ != 0 and (s_, f) in pairs and k not in keys for s_, f, k in zip(
        qsk.tolist(), queries["formula"].to_list(), queries["key"].to_list(), strict=True)], bool)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, qid=queries["qid"].to_numpy(), near=flag)
    return flag


def prepare_lattice(cfg: OConfig) -> None:
    """Lattice rows of every instance an omni plan or read may score (`data.count_lattice`: `Lattice.counts`, the
    collator's own function, at `lattice_sample`), over `workers` processes: on kgroups' store the NLL, rank units
    and kg reads (group units have no lattice rows: `OConfig`); on ksel's the S1 reads. Then their edges with the lattice rows
    (`count_lattice_edges`, GPU), which every lattice arm's training and reads size by. Into `lattice_dir`
    (kgroups.npz, ksel.npz, edges_kgroups.npz, edges_ksel.npz, edges.json with the window cap `hits`,
    lattice.json)."""
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    if cfg.emission != "kinetics":
        raise ValueError("lattice rows are the kinetics emission's: --emission kinetics")
    groups, sel, out = Path(cfg.groups), Path(cfg.sel), Path(cfg.lattice_dir)
    out.mkdir(parents=True, exist_ok=False)
    g = Groups.load(held_groups(sel, groups), groups)
    reader = Reader(cfg, g, hits=0, device=torch.device("cpu"), with_counts=False)
    kg = ktrain.kgroups_universe(g, reader, cfg)
    res = {}
    for name, keys, d in (("kgroups", kg, groups), ("ksel", reader.sets["s1"].keys, sel)):
        log(f"{name}: {len(keys)} instances")
        t = time.monotonic()
        n = odata.count_lattice(d / "packed", d / "spectra", keys, cfg.lattice_sample, cfg.workers, log=log)
        np.savez(out / f"{name}.npz", keys=keys, lattice=n, sample=np.int64(cfg.lattice_sample))
        res[name] = {"instances": len(keys), "seconds": time.monotonic() - t, "mean": float(n.mean()),
                     "p99": float(np.percentile(n, 99)), "max": int(n.max())}
        log(json.dumps(res[name]))
        store, spectra = PackedStore(d / "packed"), PackedSpectra.load(d / "spectra")
        res[f"edges_{name}"] = count_lattice_edges(store, spectra, keys, odata.LatticeCounts(out / f"{name}.npz"), cfg,
                                                   out / f"edges_{name}.npz", log)
        log(json.dumps(res[f"edges_{name}"]))
    res["hits"] = max(res["edges_kgroups"]["widest"], res["edges_ksel"]["widest"], 1)
    (out / "edges.json").write_text(json.dumps({"hits": res["hits"], "count_hits": cfg.count_hits}, indent=1) + "\n")
    (out / "lattice.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


def count_lattice_edges(store: PackedStore, spectra: PackedSpectra, keys: np.ndarray, lc: odata.LatticeCounts,
                        cfg: OConfig, out: Path, log, adducts: tuple[str, ...] | None = None) -> dict:
    """`ktrain.count_universe` with lattice rows: every key of `keys` (unique, sorted) its edges over the rows the
    kinetics emission matches (`Emission.edge_rows`: formula and selected lattice rows merged, their isotope
    sub-rows; sampled rows have none), each batch collated with its lattice rows (`data.ReadCollator`), on the GPU
    (`ktrain.count_pass`); raises if a window is wider than `count_hits`. `adducts`: the vocabulary the spectra's
    adduct ids index (default the corpus's)."""
    from casmi.e2s.kpack import Costs, RaggedShape, pack_instances
    from casmi.omni.emission import Emission

    i_mol, i_spec = keys >> 32, keys & 0xFFFFFFFF
    costs = Costs.of(store, spectra, i_mol, i_spec)
    base = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    ends = pack_instances(costs, base)
    per = np.add.reduceat(lc(i_mol, i_spec), np.r_[0, ends[:-1]])
    shape = OmniShape(**asdict(base), lattice=-(-int(per.max()) // 64) * 64, lattice_sample=lc.sample)
    em = Emission(adducts or corpus_adducts(), lattice=True, table=False).cuda()
    t0 = time.monotonic()
    loader = ktrain.CountBatches(i_mol, i_spec, ends, odata.ReadCollator(store, spectra, shape), cfg.workers,
                                 torch.device("cuda"))
    edges, widest = ktrain.count_pass(shape, loader, len(keys), log, out.name, lambda v: em.edge_rows(v, shape))
    assert widest <= cfg.count_hits, f"a window of {widest} rows: count with more hits"
    np.savez(out, keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(cfg.count_hits))
    return {"instances": len(keys), "batches": len(ends), "lattice_cap": shape.lattice, "widest": widest,
            "seconds": time.monotonic() - t0,
            "edges": {"mean": float(edges.mean()), "p99": float(np.percentile(edges, 99)), "max": int(edges.max())}}


def parse(argv: list[str] | None = None) -> tuple[str, OConfig, argparse.Namespace]:
    """The stage and the run's configuration: a ladder preset (`--ladder`), then every flag given explicitly."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("count", "prepare", "read-edges", "lattice", "neardup", "train", "plan",
                                      "bench", "prime-read-cache", "prepare-startup", "tb", "fit-prior"))
    ap.add_argument("--bench-start", type=int, default=0)
    ap.add_argument("--bench-steps", type=int, default=300)
    ap.add_argument("--bench-profile-steps", type=int, default=4, help="eager steps profiled by part (0: none)")
    ap.add_argument("--bench-reads", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bench-graph-replays", type=int, default=0,
                    help="step-graph replays profiled by kernel source (0: none; compiles cold)")
    ap.add_argument("--defer-read-warmup", action="store_true", help="warm cached readers when a resumed run first reads")
    ap.add_argument("--time-first-step", action="store_true", help="synchronize and log when training's first update completes")
    ap.add_argument("--startup-cache", type=Path,
                    help="directory of CPU-staged plans, stored training steps and read warmup batches")
    ap.add_argument("--startup-step", type=int, help="checkpoint cursor to stage (defaults to the resume cursor)")
    ap.add_argument("--startup-stop", type=int, help="stop staging at this profile step (default: entire plan)")
    defaults = asdict(OConfig())
    for f, v in defaults.items():
        name = f"--{f.replace('_', '-')}"
        if isinstance(v, bool):
            ap.add_argument(name, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        elif isinstance(v, tuple):
            ap.add_argument(name, type=lambda s: tuple(float(x) for x in s.split(",")), default=argparse.SUPPRESS)
        else:
            ap.add_argument(name, type=type(v), default=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    given = {f: getattr(args, f) for f in defaults if hasattr(args, f)}
    preset = dict(LADDER[given["ladder"]]) if given.get("ladder") else {}
    for steps, epochs in EPOCH_TWINS.items():  # one length a pair: the one given replaces its twin's preset
        if steps in given and epochs in given:
            ap.error(f"--{steps.replace('_', '-')} or --{epochs.replace('_', '-')}, not both")
        for k, twin in ((steps, epochs), (epochs, steps)):
            if k in given:
                preset.pop(twin, None)
    cfg = OConfig(**(preset | given))
    if args.defer_read_warmup and not (args.stage == "train" and cfg.resume):
        ap.error("--defer-read-warmup requires train --resume")
    if args.stage == "prepare-startup" and args.startup_cache is None:
        ap.error("prepare-startup requires --startup-cache")
    if args.startup_step is not None and args.stage != "prepare-startup":
        ap.error("--startup-step is only supported by prepare-startup")
    if args.startup_cache is not None and args.stage not in ("prepare-startup", "train", "bench"):
        ap.error("--startup-cache requires prepare-startup, train or bench")
    return args.stage, cfg, args


def main() -> None:
    stage, cfg, args = parse()
    if stage == "prepare-startup":
        prepare_startup(cfg, args.startup_cache, args.startup_step, args.startup_stop)
        return
    if stage == "fit-prior":  # CPU, on a finished run: its directory alone (`--run-dir`, or the ladder's default)
        fit_prior_run(Path(cfg.run_dir or RUNS / cfg.name))
        return
    use_expandable_segments()  # the process's allocator and device schedule, before CUDA starts
    use_blocking_sync()
    if stage == "count":
        count_rung(cfg)
    elif stage == "prepare":
        prepare(cfg)
    elif stage == "read-edges":
        prepare_read_edges(cfg)
    elif stage == "lattice":
        prepare_lattice(cfg)
    elif stage == "neardup":
        print(f"near-duplicate S1 queries: {int(near_duplicates(cfg).sum())}")
    elif stage == "train":
        result = train(cfg, defer_read_warmup=args.defer_read_warmup, time_first_step=args.time_first_step,
                       startup_cache=args.startup_cache)
        if result["status"] == "killed":
            sys.exit(EXIT_KILLED)
    elif stage == "bench":
        bench(cfg, args.bench_start, args.bench_steps, args.bench_profile_steps, args.bench_reads,
              args.bench_graph_replays, args.startup_cache)
    elif stage == "prime-read-cache":
        _Bypasses.installed()
        inp = inputs(cfg)
        run = Run(inp.cfg, inp, torch.device("cuda"))
        print(json.dumps(profile_reads(inp.cfg, inp, run, cache_only=True)), flush=True)
    elif stage == "tb":
        OmniBoard(Path(cfg.run_dir)).close()
    else:  # the plan alone (CPU)
        groups = Path(cfg.groups)
        g, lists = training_lists(cfg)
        store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
        edges = cfg.edges_path()
        plan = odata.build_plan(cfg, g, CostTables(store, spectra, edges if edges.exists() else None), lists)
        sized = cfg.sized(plan)
        print(json.dumps(plan.info | {"nll_shape": plan.nll_shape and asdict(plan.nll_shape),
                                      "comb_shapes": [asdict(s) for s in plan.comb_shapes],
                                      "run": {k: getattr(sized, k) for k in ("steps", "read_every", "cull_after")}},
                         indent=1, default=float))


__all__ = ["LADDER", "GradCosine", "OConfig", "OmniBoard", "OmniReader", "OmniStep", "Run", "bench", "numeric_leaves",
           "count_rung", "parse", "plan_digests", "prepare", "prepare_read_edges", "step_losses", "step_sets",
           "train"]

if __name__ == "__main__":
    main()
