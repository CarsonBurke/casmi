"""Train the writer (`casmi.aligned.writer`); invoke through an mlq GPU allocation.

    python -m casmi.aligned.wtrain --out runs/aligned/NAME [--steps N] [--pack data/aligned/wpack2] [--config JSON]

A step is one batch of one length bucket (`casmi.aligned.wdata`): queries with spectra, prior structures with
synthesised spectra (under `--recipe '{"synth": STORE}'`, `casmi.aligned.synth`) and prior structures with their
formula alone, one decoder pass over all. The loss is the sum of the groups' mean next-token negative log
likelihoods. Each bucket's step is one CUDA graph (bf16, compiled); the graphs share a pool.

With `--recipe '{"lists": true}'` the memory can hold a board of guesses (`WriterConfig.board`) and a step is two
batches, one update: the batch above and a batch of candidate lists (`casmi.aligned.wdata.Lists`), each a turn of
the guessing game (`casmi.aligned.writer.Guess`): the truth's negative log likelihood given the spectra and a board
of the network's own best guesses among the list, its misses before a turn the game reaches ruled out. That term is a likelihood of the same
kind as the writer's (with an empty board it is the writer's), added at `list_weight`. `init` starts from another
run's weights (the board's embeddings are new) and reads them before the first step. Such a run is selected on
`read/s1_slice_seq_rr_sel`: the reciprocal rank of the list the network emits by playing the game on the development
lists (`casmi.aligned.score.BoardRead`).

The development read, every `eval_every` steps on the averaged weights: the S1 queries (`data/e2s/ksel`, disjoint from
the evaluation queries; no training role holds their keys), each structure's likelihood with its spectra and with its
formula alone, in nats per structure, and the ranking of each truth among the database structures of its formula
(`casmi.aligned.score.S1Read`: `read/s1_slice_own_rr_sel` ..., the tags and rows of omni's reads). `dev/nll` is the mean of the Enveda-180 and the other queries' means with
spectra (the two populations weighed equally, as the selection read does); `dev/evidence` is what the spectra
remove from the formula-only likelihood. `best.pt` holds the averaged weights at the highest `read/s1_slice_own_rr_sel`
(the ranking is what the writer is used for; a catalogue-weighted run raises it while `dev/nll` rises); the run is
culled when that stops improving (`casmi.autocull`).

An invocation runs for `--minutes` and saves; the same command resumes it, so a long schedule is a chain of jobs
that each fit the queue's 15 minutes (`--until` ends the chain at a step without changing the schedule). A run's updates are its batch stream's batches in order, each once: batch n of
the stream is a function of `seed` and n (`casmi.aligned.wdata.Batches`), the state carries the stream's position
(`cursor`, apart from the schedule's `step`), and the warm-up calls that compile and capture the step's graphs are
undone (`casmi.training.Rewind`). A resumed run therefore goes on as an uninterrupted one would, up to the GPU's
own nondeterminism (not under `lists`: `wdata.Lists` draws a new stream at each start, by worker), and two recipes that differ in one part of a batch (say the prior rows' `np_share`) see the
same queries batch for batch. A run started from another's checkpoint (`init`) under the same seed takes up the
stream where that one stopped: no batch is replayed onto weights that have fitted it.

The experimental protocol (docs/validation.md, "Writer A/Bs"): a trunk under `schedule` "wsd" keeps its whole state
every `keep_every` steps of its constant phase; a branch (`branch`: one of those states) continues it exactly and
decays over its own last `decay` steps with its treatment present; its control is the same branch without it.

Outputs (OUT): last.pt (resumable), best.pt, status.json, dev.jsonl (one record per read), reads/<step>.npz (each
query's read, for `casmi.aligned.paired`), step<N>.pt (with `keep_every`), tb/. `--read CHECKPOINT ...` writes
checkpoints' development reads into OUT the same way, without training.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from casmi.aligned import retriever_fit
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.holdout import relaxes
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.pack import WriterPack
from casmi.aligned.parent_context import SLOTS, ParentFit
from casmi.aligned.score import BoardRead, ListReader, S1Read, log_s1, split_ranks
from casmi.aligned.wdata import (
    BUCKETS,
    HEAVY_SYNTH_BUCKETS,
    LIST_BUCKETS,
    SYNTH_BUCKETS,
    Batches,
    Bucket,
    Lists,
    Shape,
    query_batches,
    train_role_only,
)
from casmi.aligned.writer import (
    FORMULA_COUNT_CAP,
    LOSSLESS_PEAKS,
    Guess,
    Writer,
    WriterConfig,
    config_of,
    context_fields,
    evidence_fields,
    teacher_sums,
)
from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, prewarm, use_expandable_segments
from casmi.spectra import MAX_CE_VALUES
from casmi.training import EMA, Rewind, Waited, lr_at, make_optimizers, set_lr_scale, take


@dataclass
class Recipe:
    steps: int = 3_000  # updates; with prewarm and reads, under the queue's 15 minutes a job; a longer run is resumed slices
    lr: float = 3e-4
    min_lr_frac: float = 0.1
    weight_decay: float = 0.01
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup: int = 200
    schedule: str = "cosine"  # or "wsd": constant `lr` after the warm-up, then a decay over the last `decay` steps (`lr_at`)
    decay: int = 0
    seed: int = 0  # the batch stream (`wdata.Batches`): the arms of an A/B share it, a replicate takes its own
    ema_steps: int = 500
    eval_every: int = 500
    log_every: int = 100
    workers: int = 6
    synth: str = ""  # a store of synthesised spectra of the prior rows: train on `SYNTH_BUCKETS`
    np_share: float = 0.0  # of the prior rows a step draws, those drawn among the natural products (`wdata.draw_rows`)
    synth_focus: str = ""  # an .npy of prior rows (of the synthesised store) a share of each batch's synthesised rows is
    # drawn among (`wdata.focus_rows`): a dose of rows the run is about, which a uniform draw over 8M rows never gives
    synth_focus_share: float = 0.0
    lists: bool = False  # each step also a batch of candidate lists: turns of the guessing game
    energies: bool = False  # read every collision energy of a stepped spectrum (`WriterConfig.energies`), not its first
    lossless: bool = False  # lossless evidence encoder (1 mDa Fourier, m/z RoPE, breakdown curves, isotope subformulas)
    context: int = 0  # K retrieved spectral analogs (0: off; >0: ModiFinder + analog-conditioned context)
    context_v2: bool = False  # Phase 2B: unexplained peak residual pooling + frac_decoy_absent + slot_kind (0=measured, 1=sim_db_seed)
    analog_store: str = ""  # path to leak-free AnalogStore built by scripts/aligned/build_analog_store.py
    synth_analog: str = ""  # path to leak-free SynthAnalogStore (`iso_nb`, `lib_nb`) for synth_v4_clean
    public_templates: bool = False  # mix guarded non-E180 public Orbitrap/QTOF templates into synth spectra (covers 550-1200 Da NPs)
    ce_drop_p: float = 0.0  # probability of masking s_ce -> NaN per training evidence row (for unknown-CE panels like H1)
    formula_head: bool = False  # analog_v5: 2-layer autoregressive joint formula decoder P(F | S, clean_lib analogs, M_0)
    formula_loss_weight: float = 0.25  # weight of auxiliary blind formula NLL in TrainStep
    min_bucket2_p: float = 0.0  # floor on Bucket-2 (long/heavy >=450 Da NP) sampling probability
    heavy_synth_buckets: bool = False  # use HEAVY_SYNTH_BUCKETS (fewer measured B1/B2 queries, more B1/B2 synth) + proportional q/s loss weighting
    single_scan_p: float = 0.0  # probability of dropping a multi-scan query/synth to 1 random spectrum (for single-scan z_np)
    aug_rate: float = 0.5  # peak density/floor dropout probability (>0.5 adds a p=0.15 hard cap=30 slice for top30 invariance)
    parent_store: str = ""  # sealed fit and selection tapes for the paired four-slot parent arms
    parent_store_sha256: str = ""
    parent_arm: str = ""  # measured, db or mixed
    parent_initializer: str = ""  # sealed clean recipient-complement release also used for parent PMI
    holdout: str = ""  # a hold-out file (`casmi.aligned.holdout`): no path of the training sees its structures; the run
    # records its digest and refuses to resume or branch under another file's
    list_weight: float = 1.0
    list_synth_share: float = 0.5  # of the lists, those whose truth is a prior structure with synthesised spectra
    init: str = ""  # a checkpoint whose weights the model starts from: a best.pt (averaged weights), or a last.pt, whose
    # optimizer moments, weight average and batch stream position carry over too (set `warmup` 0 and `lr` near where
    # that run's schedule ended: a higher rate on the same weights costs ~2 nats of dev nll at once, ABLATIONS.md)
    branch: str = ""  # a kept state of a constant-rate run (`keep_every`): this run continues it (weights, moments,
    # averages, step, the stream's position) under the trunk's recipe but for the fields `--recipe` states, which
    # must keep the rate up to there (`branches`)
    keep_every: int = 0  # > 0: the whole state is also kept as step<N>.pt every this many steps, a branch's start
    cull_warmup: int = 4  # development reads before patience starts
    cull_patience: int = 4
    cull_min_delta: float = 0.003  # of the selection read's RR@25


BOARD = 8  # guesses a board holds under `lists` (`WriterConfig.board`)


def parent_fit(recipe: Recipe) -> ParentFit | None:
    """Validate recipe-level acquisition and checkpoint lineage constraints."""
    requested = (recipe.parent_store, recipe.parent_store_sha256, recipe.parent_arm)
    if not any(requested):
        if recipe.parent_initializer:
            raise ValueError("a parent initializer needs a sealed parent fit")
        return None
    if not all(requested) or not recipe.analog_store or not recipe.lossless or recipe.context != SLOTS:
        raise ValueError("a paired parent recipe needs all three parent fields and four lossless context slots")
    if recipe.synth or recipe.np_share or recipe.lists or recipe.init or recipe.branch or recipe.holdout:
        raise ValueError("parent fitting uses only its sealed measured cohort and starts a fresh checkpoint lineage")
    return ParentFit(Path(recipe.parent_store), recipe.parent_store_sha256, recipe.parent_arm)


def parent_initializer(recipe: Recipe, fit: dict) -> tuple[dict, dict]:
    """Only the exact clean scoring ancestor of the parent tape can initialize its reader."""
    from casmi.aligned.retriever_fit import verify_release

    live = verify_release(Path(recipe.parent_initializer))
    pmi = fit["inputs"].get("db", {}).get("pmi", {})
    cfg = live["manifest"]["config"]
    exact = live["manifest"]["inputs"]["checkpoint"]
    if (fit["config"]["db_source"] != "pmi" or pmi.get("release") != live["stamp"]
            or pmi.get("checkpoint") != exact
            or fit["inputs"]["copy_closure"]["v3_proof"]["sha256"] != live["binding"]["copy_closure_sha256"]):
        raise ValueError("parent initializer differs from the sealed recipient-disjoint PMI scorer")
    return live, {"release_sha256": live["stamp"]["sha256"], "checkpoint_sha256": exact["sha256"],
                  "cohort_sha256": cfg["cohort_sha256"]}


GROUPS = ("queries", "synth", "formula_only")


def group_losses(sums: torch.Tensor, bucket: Bucket) -> torch.Tensor:
    """(3, 2): summed negative log likelihood and target count of each of `GROUPS`' rows."""
    q, e = bucket.queries, bucket.evidence
    return torch.stack([sums[:q].sum(0), sums[q:e].sum(0), sums[e:].sum(0)])


def write_grads(params: list[torch.nn.Parameter], loss: torch.Tensor) -> None:
    """`loss`'s gradient into the parameters' standing `.grad` tensors (a parameter it does not reach: zeros). The
    tensors are allocated before any graph is captured and only written in place, so a step of one graph can add to
    what a step of another left there."""
    for p, g in zip(params, torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True), strict=True):
        p.grad.copy_(g)


class TrainStep(GraphedStep):
    """A batch of `Bucket`: the writer's loss and its gradient; with `apply` also the update (without: the
    `BoardStep` that follows adds its gradient and updates)."""

    def __init__(self, model: Writer, forward, opts, ema: EMA, shape: Shape, totals: torch.Tensor, pool,
                 apply: bool = True, formula_fn=None, formula_weight: float = 0.0,
                 formula_totals: torch.Tensor | None = None):
        super().__init__(StaticBatch(shape, totals.device), warmup=2, pool=pool)
        self.model, self.forward, self.opts, self.ema, self.totals, self.apply = model, forward, opts, ema, totals, apply
        self.formula_fn, self.formula_weight, self.formula_totals = formula_fn, formula_weight, formula_totals
        self.bucket, self.params = shape.bucket, list(model.parameters())

    def _body(self) -> None:
        v = self.batch.views
        fields = (*evidence_fields(self.model.config), *context_fields(self.model.config))
        ev_dict = {k: v[k] for k in fields}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.forward(v["tokens"][:, :-1], v["formula"], ev_dict)
            f_loss = self.formula_fn(v["formula"], ev_dict) if self.formula_fn is not None else None
        sums = teacher_sums(logits, v["tokens"][:, 1:].long(), self.model.config.pad)
        groups = group_losses(sums, self.bucket)
        if self.model.config.parent_context:
            loss = (sums[:, 0] / sums[:, 1].clamp(min=1)).mean()
        else:
            # A group the bucket has no rows of adds 0. When queries != synth (HEAVY_SYNTH_BUCKETS), weight
            # queries and synth proportionally to their share of evidence rows so scarce B2 measured queries
            # never get 12x per-example gradient amplification and memorize.
            per_grp = groups[:, 0] / groups[:, 1].clamp(min=1)
            b = self.bucket
            if b.synth > 0 and b.queries != b.synth:
                ev_n = float(b.queries + b.synth)
                loss = (2.0 * b.queries / ev_n) * per_grp[0] + (2.0 * b.synth / ev_n) * per_grp[1] + per_grp[2]
            else:
                loss = per_grp.sum()
        if f_loss is not None:
            loss = loss + self.formula_weight * f_loss
            if self.formula_totals is not None:
                self.formula_totals.add_(torch.stack([f_loss.detach().double(), f_loss.new_ones((), dtype=torch.float64)]))
        write_grads(self.params, loss)
        if self.apply:
            for opt in self.opts:
                opt.step()
            self.ema.update()
        self.totals.add_(groups.detach())


BOARD_TOTALS = ("nll", "tokens", "lists", "base_nll", "top1", "held", "gain_held", "gain_absent", "synth", "synth_top1",
                "later", "gain_later")


class BoardStep(GraphedStep):
    """A batch of candidate lists (`casmi.aligned.wdata.ListBucket`) after a `TrainStep` that left the writer's
    gradient: a turn of the guessing game each (`Guess`), its loss's gradient added and the update made. The
    standing gradients are then zero: a list batch without a writer batch before it (a warm-up call) trains on the
    game alone."""

    apply = True

    def __init__(self, model: Writer, forward, opts, ema: EMA, shape: Shape, totals: torch.Tensor, weight: float, pool):
        super().__init__(StaticBatch(shape, totals.device), warmup=2, pool=pool)
        self.model, self.forward, self.opts, self.ema, self.totals = model, forward, opts, ema, totals
        self.weight, self.params = weight, list(model.parameters())
        self.lists = torch.tensor(float(shape.bucket.lists), device=totals.device, dtype=torch.float64)

    def _body(self) -> None:
        v = self.batch.views
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            sums, base, above, ruled = self.forward(v["tokens"], v["formula"], {k: v[k] for k in evidence_fields(self.model.config)}, v["turn"], v["order"])
        grads = torch.autograd.grad(self.weight * sums[:, 0].sum() / sums[:, 1].sum(), self.params, allow_unused=True,
                                    materialize_grads=True)
        for p, g in zip(self.params, grads, strict=True):
            p.grad.add_(g)
        for opt in self.opts:
            opt.step()
        self.ema.update()
        for p in self.params:
            p.grad.zero_()
        sums, gain = sums.detach().double(), (base - sums[:, 0]).detach().double()
        top1, held, synth, later = above == 0, above < self.model.config.board, v["source"] == 1, ruled > 0
        self.totals.add_(torch.stack([sums[:, 0].sum(), sums[:, 1].sum(), self.lists, base.double().sum(), *(
            x.double().sum() for x in (top1, held, gain * held, gain * ~held, synth, top1 & synth, later, gain * later))]))


class ReadStep(GraphedStep):
    """Teacher-forced sums per row of a batch (`teacher_sums`), in `out` until the next call."""

    def __init__(self, model: Writer, forward, shape: Shape, device: torch.device, pool, formula_read=None):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.model, self.forward = model, forward
        self.out = torch.zeros(shape.bucket.rows, 2, device=device)
        self.formula_read = formula_read
        self.formula_out = torch.zeros(shape.bucket.queries, device=device) if formula_read is not None else None

    def _body(self) -> None:
        v = self.batch.views
        fields = (*evidence_fields(self.model.config), *context_fields(self.model.config))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            evidence = {k: v[k] for k in fields}
            logits = self.forward(v["tokens"][:, :-1], v["formula"], evidence)
            if self.formula_read is not None:
                self.formula_out.copy_(self.formula_read(v["formula"][:len(self.formula_out)], evidence))
        self.out.copy_(teacher_sums(logits, v["tokens"][:, 1:].long(), self.model.config.pad))


def read_likelihoods(steps: list[ReadStep], batches: list, buckets: tuple[Bucket, ...], n: int) -> np.ndarray:
    """(n, 3) per query: nats with spectra, nats with the formula alone, tokens (NaN: the query is in no batch)."""
    out = np.full((n, 3), np.nan)
    for b, buf, which in batches:
        steps[b](buf)
        sums = steps[b].out.double().cpu().numpy()
        q = buckets[b].queries
        out[which] = np.c_[sums[:len(which), 0], sums[q:q + len(which), 0], sums[:len(which), 1]]
    return out


def per_query_reads(nll: np.ndarray, dev_qid: np.ndarray, dev_e180: np.ndarray, ranks: dict[str, dict[str, np.ndarray]],
                    qid: np.ndarray, e180: np.ndarray) -> dict[str, np.ndarray]:
    """A development read per query, what a paired comparison of two reads needs (`casmi.aligned.paired`): the
    likelihood read's (`read_likelihoods`: nll, nll_formula, tokens; NaN where a query was not read) by `dev_qid`,
    and the ranking read's (`S1Read.per_query`: <score>_rr, <score>_top1) by `qid`, each with its e180 flags."""
    return {"dev_qid": dev_qid, "dev_e180": dev_e180, "nll": nll[:, 0], "nll_formula": nll[:, 1], "tokens": nll[:, 2],
            "qid": qid, "e180": e180} | {f"{name}_{what}": x for name, read in ranks.items() for what, x in read.items()}


def dev_record(nll: np.ndarray, e180: np.ndarray) -> dict:
    """The development read's numbers from `read_likelihoods` of the S1 queries."""
    ok = np.isfinite(nll[:, 0])
    rec = {"queries": int(ok.sum()), "left_out": int((~ok).sum())}
    for name, m in (("e180", ok & e180), ("other", ok & ~e180)):
        rec[name] = {"nll": float(nll[m, 0].mean()), "nll_formula": float(nll[m, 1].mean()),
                     "evidence": float((nll[m, 1] - nll[m, 0]).mean()), "tokens": float(nll[m, 2].mean()), "n": int(m.sum())}
    for k in ("nll", "nll_formula", "evidence"):
        rec[k] = 0.5 * (rec["e180"][k] + rec["other"][k])
    return rec


def _load_eval_analogs(store_path: Path, panel: str) -> tuple[AnalogStore, dict[int, tuple[np.ndarray, np.ndarray]]]:
    import polars as pl

    an = AnalogStore(store_path)
    df = pl.read_parquet(store_path / "eval_analogs" / f"{panel}.parquet")
    by_q: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for qid, nb, sf, sl in df.iter_rows():
        by_q[int(qid)] = (np.asarray(nb, np.int32), np.stack([np.asarray(sf, np.float32), np.asarray(sl, np.float32)], -1))
    return an, by_q


class DevRead:
    """The development read (the module's): each S1 query's likelihoods with spectra and with the formula alone
    (`read_likelihoods`) and its truth's ranks (`casmi.aligned.score.S1Read`; with `game`, the guessing game's
    lists too). When `config.context > 0` and `analog_store` is provided, reads BOTH analog-conditioned (`slice`)
    and blind (`k=0`, `blind`) on the exact same clean S1 queries."""

    def __init__(self, model: Writer, forward, pack: WriterPack, config: WriterConfig, device: torch.device, pool,
                 game: bool = False, analog_store: Path | None = None):
        if config.parent_context:
            raise ValueError("paired parent writers use a fixed training update instead of historical S1")
        self.reads = [ReadStep(model, forward, Shape(b, config), device, pool) for b in BUCKETS]
        reader = ListReader(model, device, pool)
        an_s1 = _load_eval_analogs(analog_store, "s1") if (config.context > 0 and analog_store is not None) else None
        self.ranking = S1Read(reader, pack, config, BoardRead(model, device, pool) if game else None, analogs=an_s1)
        self.ranking_blind = S1Read(reader, pack, config, None, analogs=None) if an_s1 is not None else None
        s1 = pack.queries.filter(set="s1")
        self.qid, self.e180 = s1["qid"].to_numpy(), (s1["pool"] == "e180").to_numpy()
        qb_an = None
        if an_s1 is not None:
            an_obj, by_q = an_s1
            empty_nb = (np.full(0, -1, np.int32), np.zeros((0, 2), np.float32))
            qb_an = (an_obj, [by_q.get(int(q), empty_nb) for q in self.qid])
        self.batches = query_batches(pack, config, [np.asarray(x) for x in s1["spectra"].to_list()], s1["mol"].to_numpy(),
                                     analogs=qb_an)

    def warm(self) -> list[tuple[GraphedStep, torch.Tensor]]:
        """A batch per graph, for `casmi.cuda_graph.prewarm`."""
        return [(self.reads[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(self.batches)}.items()] + self.ranking.warm()

    def __call__(self) -> tuple[dict, dict[str, np.ndarray]]:
        nll = read_likelihoods(self.reads, self.batches, BUCKETS, len(self.qid))
        ranks = self.ranking.per_query()
        rec = dev_record(nll, self.e180)
        rec["s1"] = {"slice": {name: split_ranks(x, self.ranking.e180) for name, x in ranks.items()}}
        if self.ranking_blind is not None:
            b_ranks = self.ranking_blind.per_query()
            rec["s1"]["blind"] = {name: split_ranks(x, self.ranking_blind.e180) for name, x in b_ranks.items()}
        return rec, per_query_reads(nll, self.qid, self.e180, ranks, self.ranking.qid, self.ranking.e180)


class SignedDevRead:
    """Read canonical SMILES and blind formula likelihood on the signed internal selection owners."""

    def __init__(self, model, forward, pack, config, device, pool, analog_store, formula_weight):
        self.buckets = tuple(replace(bucket, queries=64, alone=64) for bucket in BUCKETS)

        def formula_read(formula, evidence):
            memory, mask = model.encode_blind_for_formula(formula, evidence)
            logits = model.formula_head(formula, memory, mask)
            target = formula.long().clamp(0, FORMULA_COUNT_CAP - 1)
            return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), target,
                                                     reduction="none").mean(1)

        formula_fn = compile_static(formula_read, variants=len(self.buckets))
        self.reads = [ReadStep(model, forward, Shape(b, config), device, pool, formula_fn) for b in self.buckets]
        hold = pack.queries.filter(set="s1")
        self.qid = hold["qid"].to_numpy()
        analog, by_q = _load_eval_analogs(analog_store, "s1")
        if set(by_q) != set(self.qid):
            raise ValueError("selection analog tape does not cover the signed held owners")
        self.batches = query_batches(pack, config, [np.asarray(spec) for spec in hold["spectra"].to_list()],
                                     hold["mol"].to_numpy(), self.buckets,
                                     analogs=(analog, [by_q[int(q)] for q in self.qid]),
                                     analog_adduct_lines=model.adduct_line.cpu().numpy())
        if not self.batches or sum(len(ids) for _, _, ids in self.batches) != len(self.qid):
            raise ValueError("held selection contains an unsupported writer query")
        self.formula_weight = formula_weight

    def warm(self):
        return [(self.reads[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(self.batches)}.items()]

    def __call__(self):
        nll = np.empty((len(self.qid), 4))
        for bucket, batch, ids in self.batches:
            reader = self.reads[bucket]
            reader(batch)
            sums = reader.out.cpu().numpy()
            q, count = self.buckets[bucket].queries, len(ids)
            nll[ids] = np.c_[sums[:count, 0], sums[q:q + count, 0], sums[:count, 1],
                            reader.formula_out[:count].cpu().numpy()]
        if not (np.isfinite(nll).all() and (nll[:, 2] > 0).all()):
            raise FloatingPointError("non-finite loss on the signed writer selection tape")
        seq = float(nll[:, 0].sum() / nll[:, 2].sum())
        formula = float(nll[:, 3].mean())
        return {"queries": len(self.qid), "held_loss": seq + self.formula_weight * formula,
                "nll_token": seq, "formula_nll": formula}, {
            "qid": self.qid, "canonical_nll": nll[:, 0], "formula_only_nll": nll[:, 1],
            "tokens": nll[:, 2], "formula_nll": nll[:, 3],
        }


@dataclass(frozen=True)
class SignedFit:
    """A verified Writer V5 role and simulation binding supplied by the experiment launcher."""

    inputs: dict
    max_updates: int
    profile_steps: int = 0


def read_checkpoints(paths: list[Path], out: Path, pack_path: Path) -> None:
    """Checkpoints' development reads, each into OUT/<run>_<file>/ as a run's own reads are written (reads/<step>.npz,
    dev.jsonl): a best.pt's weights, or a run state's averaged weights (last.pt, step<N>.pt). One process and one set
    of graphs for all (the checkpoints must share a configuration; each is loaded into the same tensors). For paired
    comparisons (`casmi.aligned.paired`) of checkpoints that no run read this way; a checkpoint named twice is read
    twice (`_2`, ...): the read's own reproducibility."""
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    pack = WriterPack(pack_path)
    config = config_of(torch.load(paths[0], map_location="cpu", weights_only=False, mmap=True)["config"])
    model = Writer(config, pack.vocab).to(device).eval()
    handle = torch.cuda.graph_pool_handle()
    development = DevRead(model, compile_static(model, variants=len(BUCKETS)), pack, config, device, lambda: handle,
                          bool(config.board))
    labels: dict[str, int] = {}
    for path in paths:
        state = torch.load(path, map_location=device, weights_only=False)
        if config_of(state["config"]) != config:
            raise ValueError(f"{path} is of another configuration than {paths[0]}")
        model.load_state_dict(state["model"])  # in place: the captured graphs read these tensors
        if "ema" in state:
            with torch.no_grad():
                torch._foreach_copy_(list(model.parameters()), state["ema"]["avg"])
        if not labels:
            prewarm(development.warm())
        label = f"{path.parent.name}_{path.stem}"
        labels[label] = labels.get(label, 0) + 1
        dest = out / (label if labels[label] == 1 else f"{label}_{labels[label]}")
        rec, per_query = development()
        (dest / "reads").mkdir(parents=True, exist_ok=True)
        np.savez(dest / "reads" / f"{state['step']}.npz", **per_query)
        rec |= {"step": state["step"], "checkpoint": str(path)}
        with (dest / "dev.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({"label": dest.name, "step": rec["step"], "nll": rec["nll"],
                          "sel": rec["s1"]["slice"]["own"]["rr"]["sel"]}), flush=True)


BRANCH_FIXED = ("lr", "muon_lr", "warmup", "optimizer", "weight_decay", "muon_wd")


def branches(trunk: Recipe, branch: Recipe, step: int) -> None:
    """Raise unless `branch` can continue `trunk`'s state kept at `step`: the same optimizer and rates
    (`BRANCH_FIXED`), and the trunk's rate at the end of its warm-up and at the branch point (checked at the warm-up's
    end, step - 1 and step: enough for two WSD schedules, whose rates agree everywhere before either decays). The rest is the branch's own: the decay, the data and objective it is about, and its `seed`
    (the stream goes on from the trunk's position either way, so no batch is replayed; the arms of one A/B share a
    seed, and a replicate of an arm takes another)."""
    differ = [k for k in BRANCH_FIXED if getattr(trunk, k) != getattr(branch, k)]
    if differ:
        raise ValueError(f"a branch keeps its trunk's {differ}")
    for s in (min(step, trunk.warmup), step - 1, step):
        if not math.isclose(lr_at(s, trunk.steps, trunk.warmup, trunk), lr_at(s, branch.steps, branch.warmup, branch)):
            raise ValueError(f"the branch's rate at step {s} is not its trunk's: branch at a step of the trunk's "
                             "constant phase, with the branch's decay after it")


def same_holdout(saved: dict, holdout_sha: str | None, what: str, holdout: Path | None = None) -> None:
    """Raise unless a saved state or checkpoint (`last.pt`, a trunk's `step<N>.pt`, an init's `best.pt`) was trained
    under the hold-out file this run trains under, by its sha256 (None: none), or, given the run's file `holdout`,
    under one that file relaxes (`casmi.aligned.holdout.relaxes`: the same structures held, fewer synth_near rows,
    so the state saw nothing the run holds). An init without a hold-out may start a run without one only: weights
    trained on the held-out structures would carry them into the run."""
    got = saved.get("holdout")
    if got == holdout_sha or (holdout is not None and got is not None and relaxes(holdout, got)):
        return
    raise ValueError(f"{what} was trained under hold-out {got}, this run under {holdout_sha}")


def starting_states(recipe: Recipe, last: Path, holdout_sha: str | None, device,
                    holdout: Path | None = None) -> tuple[dict | None, dict | None, dict | None]:
    """The states a run starts from: its initial checkpoint (`init`) or its trunk's kept state (`branch`) when it is
    fresh, else its own `last.pt`; each checked to be of the run's hold-out (`same_holdout`; an init only when the
    run has one). An init or trunk may be of a hold-out the run's file `holdout` relaxes; its own last.pt may not."""
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        same_holdout(state, holdout_sha, "the run's last.pt")
        return None, None, state
    init = branch = None
    if recipe.init:
        init = torch.load(recipe.init, map_location=device, weights_only=False)
        if holdout_sha:
            same_holdout(init, holdout_sha, "the initial checkpoint", holdout)
    if recipe.branch:
        branch = torch.load(recipe.branch, map_location=device, weights_only=False)
        same_holdout(branch, holdout_sha, "the branch's trunk", holdout)
    return init, branch, None


def run(args: argparse.Namespace, *, signed: SignedFit | None = None) -> dict | None:
    deadline = time.monotonic() + 60 * args.minutes
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    overrides = json.loads(args.recipe) if args.recipe else {}
    if overrides.get("branch") and overrides.get("init"):
        raise ValueError("a run either branches from a kept state or starts from a checkpoint (`init`), not both")
    if overrides.get("branch") and any(overrides.get(k) for k in ("parent_store", "parent_store_sha256", "parent_arm")):
        raise ValueError("parent fitting starts a fresh checkpoint lineage")
    if overrides.get("branch"):  # a branch's recipe is its trunk's but for what it states (and keeps no states)
        trunk = torch.load(overrides["branch"], map_location="cpu", weights_only=False, mmap=True)["recipe"]
        overrides = trunk | {"keep_every": 0, "init": ""} | overrides
    recipe = Recipe(**overrides)
    parents = parent_fit(recipe)
    if args.steps:
        recipe.steps = args.steps
    maximum = signed.max_updates if signed is not None else recipe.steps
    profile = signed.profile_steps if signed is not None else 0
    stop = profile or (min(args.until, maximum) if args.until else maximum)
    if not profile and stop < maximum and (stop % recipe.eval_every or (recipe.keep_every and stop % recipe.keep_every)):
        raise ValueError("--until must be a step the run reads (`eval_every`) and keeps (`keep_every`) at")
    if signed is not None and (args.steps or args.config or any((
            parents, recipe.init, recipe.branch, recipe.holdout, recipe.lists, not recipe.synth,
            not recipe.lossless, not recipe.formula_head, recipe.context != 4, not recipe.context_v2,
            maximum < recipe.steps, profile and (out / "last.pt").exists(),
    ))):
        raise ValueError("signed Writer V5 requires a new native mixed fit and its pinned recipe")
    if recipe.schedule == "wsd" and not 0 < recipe.decay <= recipe.steps - recipe.warmup:
        raise ValueError("a warmup-stable-decay schedule needs a decay inside its steps")
    if not 0.0 <= recipe.min_bucket2_p <= 0.5:
        raise ValueError("min_bucket2_p must lie in [0, 0.5]")
    if not 0.0 <= recipe.single_scan_p <= 1.0:
        raise ValueError("single_scan_p must lie in [0, 1]")
    if not 0.0 <= recipe.aug_rate <= 1.0:
        raise ValueError("aug_rate must lie in [0, 1]")
    focus = Path(recipe.synth_focus) if recipe.synth_focus else None
    if (focus is None) != (recipe.synth_focus_share == 0) or (focus is not None and (not recipe.synth or recipe.lists)):
        raise ValueError("a synthesised focus needs its rows, a share, a store and no lists")
    holdout = Path(recipe.holdout) if recipe.holdout else None
    pack = WriterPack(args.pack, holdout)
    assert train_role_only(pack), "a training batch could draw a spectrum or molecule outside the training role"
    holdout_sha = pack.holdout and pack.holdout["sha256"]  # recorded in every state: resume, branch, init check it
    vocab = pack.vocab
    base_cfg = {"vocab": len(vocab.tokens), "pad": vocab.pad, "adducts": len(pack.adduct_deltas),
                "sources": 2 if recipe.synth else 1, "board": BOARD if recipe.lists else 0,
                "energies": MAX_CE_VALUES if (recipe.energies or recipe.lossless) else 1,
                "lossless": recipe.lossless, "context": recipe.context, "context_v2": recipe.context_v2,
                "parent_context": parents is not None, "formula_head": recipe.formula_head}
    if recipe.lossless:
        base_cfg["peaks"] = LOSSLESS_PEAKS
    analog_store = Path(recipe.analog_store) if recipe.analog_store else None
    if recipe.context > 0 and analog_store is None:
        raise ValueError("recipe.context > 0 requires recipe.analog_store")
    config = WriterConfig(**(base_cfg | (json.loads(args.config) if args.config else {})))
    if config.parent_context != (parents is not None):
        raise ValueError("the writer's parent context must follow the fit recipe")
    fixed_fit = bool(parents is not None or (pack.guard and pack.guard.get("purpose") == retriever_fit.PURPOSE))
    if signed is not None and fixed_fit:
        raise ValueError("signed Writer V5 requires its own guarded role view")
    fit_binding = {}
    if signed is not None:
        fit_binding["writer_v5_v4"] = signed.inputs
        from casmi.specworld.training import FitThroughput

        timing = FitThroughput()
    inherited = None
    if fixed_fit and parents is None:
        retriever_fit.admit_recipe(asdict(recipe))
        if not config.lossless or config.context or config.parent_context or config.sources != 1 or config.board:
            raise ValueError("PMI retriever requires a blind, measured-only lossless writer")
        path = pack.path / "fit_guard.json"
        fit_binding["pmi_retriever"] = retriever_fit.binding(path, retriever_fit.checked_guard(path), recipe.steps)
    if parents is not None:
        if not config.lossless or config.context != SLOTS or config.sources != 1 or config.board:
            raise ValueError("parent fitting requires the lossless measured-only writer with four context slots")
        source = parents.verify(pack, analog_store)
        fit_binding["parent_fit"] = {"sha256": parents.sha256, "arm": parents.arm,
                                        "db_source": source["config"]["db_source"],
                                        "copy_closure_sha256": source["inputs"]["copy_closure"]["v3_proof"]["sha256"],
                                        "selection": "fixed-final-update"}
        if recipe.parent_initializer:
            inherited, fit_binding["parent_initializer"] = parent_initializer(recipe, source)
    if "peaks_kept" in pack.build:
        pack_iso = bool(pack.build.get("isotopes", False))
        if pack_iso != config.lossless:
            raise ValueError(f"pack {args.pack} has isotopes={pack_iso}, incompatible with lossless={config.lossless}")
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not fixed_fit and signed is None:
        model = Writer(config, vocab).to(device)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(recipe.seed)
            model = Writer(config, vocab).to(device)
    for p in model.parameters():  # standing gradients, written in place by the steps (`write_grads`)
        p.grad = torch.zeros_like(p)
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    cull = AutoCullHook({"objective": MetricSpec("min", recipe.cull_min_delta)}, warmup_evaluations=recipe.cull_warmup,
                        patience_evaluations=recipe.cull_patience)
    step, best, culled, cursor = 0, math.inf, False, 0  # cursor: the next batch of the stream (`wdata.Batches`)
    best_step, owner_epoch = 0, None
    last = out / "last.pt"
    fresh = not last.exists()
    init, trunk_state, state = starting_states(recipe, last, holdout_sha, device, holdout)
    if fresh and inherited is not None:
        init = torch.load(inherited["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
        retriever_fit.check_checkpoint(init, inherited["binding"], fit_binding["parent_initializer"]["cohort_sha256"])
    if init is not None:
        start = init
        start_cfg = config_of(start["config"])
        if start_cfg.context > 0 and start_cfg.context_v2 != config.context_v2:
            raise ValueError("cannot warm-start context_v2 across incompatible non-zero context versions")
        if replace(start_cfg, board=config.board, context=config.context,
                   context_layers=config.context_layers, context_v2=config.context_v2,
                   parent_context=config.parent_context, formula_head=config.formula_head) != config:
            raise ValueError("the initial checkpoint is of another configuration")
        loaded = model.load_state_dict(start["model"], strict=False)
        allowed_missing = ("board", "peak_analog", "ctx_", "formula_unknown", "formula_head", "adduct_line")
        assert not loaded.unexpected_keys and all(k.startswith(allowed_missing) for k in loaded.missing_keys), loaded
        if "opts" in start and not loaded.missing_keys:  # a run's last.pt: its optimizers' moments carry over
            for opt, saved in zip(opts, start["opts"], strict=True):  # the moments; the rates are this recipe's
                opt.load_state_dict({"state": saved["state"], "param_groups": opt.state_dict()["param_groups"]})
        if inherited is None and start.get("seed") == recipe.seed:  # legacy initializers may continue their batch stream
            cursor = start.get("cursor", 0)
    ema = EMA(list(model.parameters()), 1 - 1 / recipe.ema_steps)
    if init is not None and "ema" in start and not loaded.missing_keys:
        ema.load_state_dict(start["ema"])  # a run state's average goes on too: the run's reads begin at its parent's
    if trunk_state is not None:
        start = trunk_state
        if config_of(start["config"]) != config:
            raise ValueError("the branch's trunk is of another configuration")
        branches(Recipe(**start["recipe"]), recipe, start["step"])
        model.load_state_dict(start["model"])
        for opt, saved in zip(opts, start["opts"], strict=True):  # the moments; the rates are this recipe's (the same)
            opt.load_state_dict({"state": saved["state"], "param_groups": opt.state_dict()["param_groups"]})
        ema.load_state_dict(start["ema"])
        step, cursor = start["step"], start["cursor"]
    if state is not None:
        if config_of(state["config"]) != config or Recipe(**state["recipe"]) != recipe:
            raise ValueError("checkpoint was written under another configuration or recipe; use another --out")
        if any(state.get(key) != value for key, value in fit_binding.items()):
            raise ValueError("checkpoint does not bind the same guarded writer fit")
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(state["ema"])
        cull.load_state_dict(state["cull"])
        step, best, culled, cursor = state["step"], state["best"], state["culled"], state.get("cursor", state["step"])
        if signed is not None:
            best_step = state["selected_step"]
        # (a run saved before the stream position was kept: its old stream was seeded by step, so any is new to it)
        if step >= stop and stop < maximum:  # a slice queued behind one that reached --until
            print(json.dumps({"paused": step, "until": stop}), flush=True)
            if signed is not None:
                timing.close()
            return
    if config.formula_head and state is None:
        ad_path = Path(recipe.synth) / "adduct_line.npy" if recipe.synth else None
        if ad_path is not None and ad_path.exists():
            model.set_adduct_lines(np.load(ad_path))
        else:
            from casmi.aligned.synth import adduct_lines
            from casmi.spectra import SpectrumStore
            model.set_adduct_lines(adduct_lines(SpectrumStore().adducts))

    def state() -> dict:
        full = {"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                "cull": cull.state_dict(), "step": step, "best": best, "culled": culled, "cursor": cursor,
                "seed": recipe.seed, "config": asdict(config), "recipe": asdict(recipe), "vocab": vocab.tokens,
                "holdout": holdout_sha, **fit_binding}
        if signed is not None:
            full |= {"selected_step": best_step, "training_owner_count": owner_epoch.owners,
                     "unsupported_owners": owner_epoch.unsupported_owners, "steps_per_epoch": owner_epoch.steps,
                     "measured_owner_visits": owner_epoch.visits_before(cursor)}
        return full

    from casmi.tb import SummaryWriter

    writer = SummaryWriter(out / "tb", purge_step=step + 1, flush_secs=30)
    checkpoints = Checkpointer(last, state, minutes=3)
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"parameters": parameters, "config": asdict(config), "recipe": asdict(recipe), "resumed_at": step,
                      "holdout": pack.holdout, **fit_binding}), flush=True)

    buckets = (HEAVY_SYNTH_BUCKETS if recipe.heavy_synth_buckets else SYNTH_BUCKETS) if recipe.synth else BUCKETS
    if parents is not None:
        buckets = tuple(replace(b, alone=0, queries=b.queries // 2 if inherited is not None else b.queries)
                        for b in buckets)
    elif fixed_fit:
        buckets = tuple(replace(b, queries=b.queries * 3 // 4, alone=b.alone * 3 // 4) for b in buckets)
    shapes = [Shape(b, config) for b in buckets]
    forward = compile_static(model, variants=len(shapes) + (0 if fixed_fit else len(BUCKETS)))
    formula_fn = compile_static(model.formula_nll, variants=len(shapes)) if config.formula_head else None
    handle = torch.cuda.graph_pool_handle()
    totals = torch.zeros(len(GROUPS), 2, device=device, dtype=torch.float64)
    formula_totals = torch.zeros(2, device=device, dtype=torch.float64)
    train = [
        TrainStep(
            model, forward, opts, ema, s, totals, lambda: handle, apply=not recipe.lists,
            formula_fn=formula_fn, formula_weight=recipe.formula_loss_weight,
            formula_totals=formula_totals if config.formula_head else None,
        )
        for s in shapes
    ]
    list_totals = torch.zeros(len(BOARD_TOTALS), device=device, dtype=torch.float64)
    if recipe.lists:
        guess = compile_static(Guess(model).to(device), variants=len(LIST_BUCKETS))
        train += [BoardStep(model, guess, opts, ema, Shape(b, config), list_totals, recipe.list_weight, lambda: handle)
                  for b in LIST_BUCKETS]
    if signed is not None:
        development = SignedDevRead(model, forward, pack, config, device, lambda: handle,
                                    analog_store, recipe.formula_loss_weight)
    else:
        development = (DevRead(model, forward, pack, config, device, lambda: handle, recipe.lists,
                               analog_store=analog_store) if not fixed_fit else None)

    store = Path(recipe.synth) if recipe.synth else None
    synth_analog = Path(recipe.synth_analog) if recipe.synth_analog else None
    analog_adduct_lines = model.adduct_line.cpu().numpy() if signed is not None else None

    def batches(start: int) -> Batches:
        return Batches(args.pack, config, buckets, recipe.seed, store, recipe.np_share, start, holdout, focus,
                       recipe.synth_focus_share, analog_store=analog_store, parents=parents,
                       synth_analog=synth_analog, public_templates=recipe.public_templates,
                       ce_drop_p=recipe.ce_drop_p, min_bucket2_p=recipe.min_bucket2_p,
                       single_scan_p=recipe.single_scan_p, aug_rate=recipe.aug_rate,
                       owner_epochs=signed is not None, analog_adduct_lines=analog_adduct_lines)

    def load(dataset, workers: int) -> Waited:
        return Waited(torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=workers,
                                                  prefetch_factor=4 if workers <= 3 else 8,
                                                  pin_memory=True, multiprocessing_context="forkserver",
                                                  persistent_workers=True))

    # A step's calls, each (graph, batch): the writer's batch and, under `lists`, a batch of lists (graph
    # `len(shapes) + its bucket`) whose call makes the update.
    # For plain writer runs (`not recipe.lists`), draw the few warm-up batches in-process and complete `prewarm`
    # BEFORE spawning forkserver DataLoader workers so compile RAM and worker RAM never overlap.
    held: list[list[tuple[int, torch.Tensor]]] = []
    if recipe.lists:
        halves = [load(batches(cursor), recipe.workers - recipe.workers // 2),
                  load(Lists(args.pack, config, LIST_BUCKETS, recipe.seed, store, recipe.list_synth_share, recipe.np_share, cursor, holdout),
                       recipe.workers // 2)]
        stream = ([plain, (len(shapes) + b, buf)] for plain, (b, buf) in zip(*halves, strict=True))
        while len({b for calls in held for b, _ in calls}) < len(train):
            held.append(next(stream))
    else:
        warm_ds = batches(cursor)
        n_warm = cursor
        n_train_buckets = len(train)
        if signed is not None:
            owner_epoch = warm_ds.prepare_owner_epoch(pack)
            n_train_buckets = sum(bool(count) for count in owner_epoch.bucket_steps)
        elif fixed_fit:
            warm_ds._prepare()
            n_train_buckets = int(np.count_nonzero(warm_ds.bucket_p))
        while len({b for calls in held for b, _ in calls}) < n_train_buckets:
            held.append([warm_ds.batch(n_warm)])
            n_warm += 1
        del warm_ds
        gc.collect()
    first = {b: buf for calls in reversed(held) for b, buf in calls}
    set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
    # The warm-up calls are real steps (`cuda_graph.prewarm`): undone, so a run's updates are its stream's batches in
    # order, each once, whether or not it was resumed.
    rewind = Rewind(list(model.parameters()), opts, [ema])
    warm = prewarm([(train[b], first[b]) for b in sorted(first)])  # the writer's graphs, then the lists'
    rewind.restore()
    del rewind
    if development is not None:
        warm += prewarm(development.warm())
    print(json.dumps({"prewarm_s": warm, "held_steps": len(held)}), flush=True)
    if not recipe.lists:
        halves = [load(batches(cursor + len(held)), recipe.workers)]
        stream = ([plain] for plain in halves[0])
    totals.zero_()
    formula_totals.zero_()
    list_totals.zero_()

    def read() -> dict:
        """The development record under the averaged weights; each query's reads go to reads/<step>.npz."""
        assert development is not None
        with ema.applied():
            rec, per_query = development()
        (out / "reads").mkdir(exist_ok=True)
        np.savez(out / "reads" / f"{step}.npz", **per_query)
        return rec | {"step": step}

    def evaluate() -> None:
        nonlocal best, best_step, culled
        t = time.perf_counter()
        rec = read() | fit_binding
        if signed is not None:
            objective = rec["held_loss"]
            for name in ("held_loss", "nll_token", "formula_nll"):
                writer.add_scalar(f"dev/{name}", rec[name], step)
        else:
            for k in ("nll", "nll_formula", "evidence"):
                writer.add_scalar(f"dev/{k}", rec[k], step)
                for pool in ("e180", "other"):
                    writer.add_scalar(f"dev_{pool}/{k}", rec[pool][k], step)
            log_s1(writer, rec["s1"]["slice"], step, config.board)
            objective = -rec["s1"]["slice"]["seq" if recipe.lists else "own"]["rr"]["sel"]
        if objective < best:
            best = objective
            best_step = step
            selected = out / "best.pt"
            if signed is not None:
                selected = out / "selected" / f"{step:06d}.pt"
                selected.parent.mkdir(exist_ok=True)
            with ema.applied():
                save_atomic({"model": model.state_dict(), "config": asdict(config), "vocab": vocab.tokens, "step": step,
                             "cursor": cursor, "seed": recipe.seed, "dev": rec, "holdout": holdout_sha, **fit_binding},
                            selected)
        decision = cull(objective=objective)
        culled = decision.should_cull
        rec |= {"best": best, "culled": culled, "read_s": time.perf_counter() - t}
        if signed is not None:
            rec["stale_looks"] = decision.stale_evaluations
        with (out / "dev.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def status(done: bool) -> None:
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps({"step": step, "steps": maximum, "best": best, "culled": culled, "done": done}) + "\n")
        tmp.replace(out / "status.json")

    if fresh and (recipe.init or recipe.branch):  # the starting weights' read
        evaluate()
    began, logged = time.perf_counter(), step
    segment_start = step
    if signed is not None:
        begin_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        warm_windows = []
        window = None
        first_epoch_wall = None
    pending = iter(held)  # the stream's first steps, held for the warm-up and undone there: each runs now, in order
    while step < stop and not culled and time.monotonic() < deadline:
        if signed is not None and step >= segment_start + 16 and window is None:
            begin_event.record()
            window = step, time.monotonic()
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
        for b, buf in next(pending, None) or next(stream):
            train[b](buf)
        step += 1
        cursor += 1
        if signed is not None:
            if window is not None and (step % recipe.log_every == 0 or step == stop):
                end_event.record()
                end_event.synchronize()
                warm_windows.append((window[1], time.monotonic() - window[1], step - window[0],
                                     begin_event.elapsed_time(end_event)))
                window = None
            if step == owner_epoch.steps:
                torch.cuda.synchronize()
                first_epoch_wall = time.perf_counter() - timing.start
        if recipe.keep_every and step % recipe.keep_every == 0:
            checkpoints.save(state(), out / f"step{step}.pt")
        if step % recipe.log_every == 0:
            sums = take(totals)
            if not np.isfinite(sums).all():
                raise FloatingPointError(f"non-finite training loss by step {step}")
            seconds = time.perf_counter() - began
            rate = (step - logged) / seconds
            per_token = {name: nll / n for name, (nll, n) in zip(GROUPS, sums, strict=True) if n}
            for name, x in per_token.items():
                writer.add_scalar(f"train/nll_per_token_{name}", x, step)
            if config.formula_head:
                f_sum, f_cnt = take(formula_totals)
                if not np.isfinite(f_sum):
                    raise FloatingPointError(f"non-finite formula_nll by step {step}")
                if f_cnt > 0:
                    per_token["formula_nll"] = float(f_sum / f_cnt)
                    writer.add_scalar("train/formula_nll", per_token["formula_nll"], step)
            if recipe.lists:
                x = dict(zip(BOARD_TOTALS, take(list_totals), strict=True))
                if not np.isfinite(x["nll"]):
                    raise FloatingPointError(f"non-finite board loss by step {step}")
                turn = ("a training turn of the guessing game (casmi.aligned.writer.Guess): the truth read given the "
                        "spectra and a board of the network's own best 8 of the list's candidates, its misses before a turn the game reaches ruled out")
                absent = x["lists"] - x["held"]
                board = {"board_nll_token": (x["nll"] / x["tokens"], f"Negative log likelihood per token of the truth in {turn}."),
                         "board_nll": (x["nll"] / x["lists"], f"Negative log likelihood (nats per structure) of the truth in {turn}."),
                         "board_base_nll": (x["base_nll"] / x["lists"], "The same truths' negative log likelihood (nats per structure) "
                                            "read with an empty board, no gradient: what the board has to beat."),
                         "list_top1": (x["top1"] / x["lists"], "Share of training lists whose truth the empty-board reading "
                                       "ranks first among its candidates (rivals: prior structures of its formula)."),
                         "board_holds_truth": (x["held"] / x["lists"], "Share of training lists whose truth is among the "
                                               "empty-board reading's best 8 candidates, so on the board.")}
                board["board_later_turns"] = (x["later"] / x["lists"], "Share of training turns with a guess ruled out: the "
                                              "truth was not the empty-board reading's first and the turn drawn was not the first.")
                if x["later"]:
                    board["board_gain_later"] = (x["gain_later"] / x["later"], "Nats per structure the board takes off the "
                                                 "truth's negative log likelihood, over the turns with a guess ruled out.")
                if x["held"]:
                    board["board_gain_held"] = (x["gain_held"] / x["held"], "Nats per structure the board takes off the truth's "
                                                "negative log likelihood, over the lists whose truth is on the board.")
                if absent:
                    board["board_gain_absent"] = (x["gain_absent"] / absent, "Nats per structure the board takes off the truth's "
                                                  "negative log likelihood, over the lists whose truth is not on the board: "
                                                  "what ruling guesses out is worth.")
                for name, hit, n in (("measured", x["top1"] - x["synth_top1"], x["lists"] - x["synth"]),
                                     ("synth", x["synth_top1"], x["synth"])):
                    if n:
                        board[f"list_top1_{name}"] = (hit / n, "`train/list_top1` over the lists whose truth is a training "
                                                      "molecule with measured spectra (the writer is fitted on these) or a "
                                                      "prior structure with synthesised spectra.")
                for name, (value, description) in board.items():
                    writer.add_scalar(f"train/{name}", value, step, description=description)
                    per_token[name] = value
            writer.add_scalar("speed/steps_per_s", rate, step)
            writer.add_scalar("speed/loader_wait_share", sum(h.take() for h in halves) / seconds, step)
            writer.add_scalar("train/lr_scale", lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr, step)
            if step % (10 * recipe.log_every) == 0:
                print(json.dumps({"step": step, "nll_token": per_token, "steps_per_s": rate}), flush=True)
            began, logged = time.perf_counter(), step
        if profile:
            continue
        if step % recipe.eval_every == 0 or step == maximum:
            if development is not None:
                evaluate()
            checkpoints.maybe_save(force=True, then=lambda: status(False))
            began, logged = time.perf_counter(), step
            for h in halves:
                h.take()
        else:
            checkpoints.maybe_save(then=lambda: status(False))
    if profile:
        if step != stop:
            raise RuntimeError(f"signed profile completed only {step} of {stop} updates")
        probe = read()
    else:
        checkpoints.maybe_save(force=True)
        checkpoints.close()
    if fixed_fit and step == recipe.steps:
        with ema.applied():
            save_atomic({"model": model.state_dict(), "config": asdict(config), "vocab": vocab.tokens,
                         "step": step, "cursor": cursor, "seed": recipe.seed, "holdout": holdout_sha,
                         **fit_binding}, out / "final.pt")
    if not profile:
        status(step >= maximum or culled)
    writer.close()
    print(json.dumps({"finished" if step >= maximum or culled or profile else "paused": step, "best": best, "culled": culled,
                      "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
    if signed is not None:
        timing.close()
        return timing.packed_report(warm_windows) | {
            "starting_update": segment_start, "step": step, "plateau_reached": bool(culled),
            "training_owner_count": owner_epoch.owners, "unsupported_owners": owner_epoch.unsupported_owners,
            "steps_per_epoch": owner_epoch.steps, "steps_per_bucket": list(owner_epoch.bucket_steps),
            "owner_counts_per_bucket": list(owner_epoch.owners_per_bucket),
            "measured_owner_visits": owner_epoch.visits_before(cursor),
            "measured_epochs_completed": cursor // owner_epoch.steps,
            "first_epoch_wall_s_in_segment": first_epoch_wall,
            "parameters": parameters, "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
            "probe": probe if profile else None, "prewarm_s": warm,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--steps", type=int, default=0, help="override the recipe's step count")
    ap.add_argument("--minutes", type=float, default=12.0,
                    help="wall budget of this invocation, prewarm included: then last.pt is saved and the same command "
                         "resumes (a job stays inside the queue's 15 minutes; a long schedule is a chain of them)")
    ap.add_argument("--until", type=int, default=0, help="pause at this step (saved; the same command resumes up to "
                    "it and no further), the schedule unchanged: a trunk's kept state as an endpoint, before any decay")
    ap.add_argument("--config", help="JSON overrides of WriterConfig")
    ap.add_argument("--recipe", help="JSON overrides of Recipe")
    ap.add_argument("--read", type=Path, nargs="+", help="no training: these checkpoints' development reads into OUT "
                    "(`read_checkpoints`)")
    args = ap.parse_args()
    if args.read:
        read_checkpoints(args.read, args.out, args.pack)
    else:
        run(args)


if __name__ == "__main__":
    main()
