"""Train E2S's masked graph flow on corpus (spectra, molecule) pairs.

    python -m casmi.e2s.train --set run_dir=runs/e2s/j0 epochs=10

Objective: the negative log-likelihood of the clean values at each copy's masked entries, per entry within the
copy (pairs and nodes apart) and averaged over the copies that hide something, conditional and unconditional
alike (`casmi.e2s.flow.flow_loss`, `casmi.e2s.data`). With `model.judge` and judge copies (`judges`), added to
it (`judge_loss`): `judge_weight` times the cross-entropy of the slot's true structure among its judge copies,
and `error_weight` times each of the binary cross-entropies of the error heads against where a wrong structure
differs from the true one (`casmi.e2s.wrongs`), per atom and per pair entry within the copy.

Self-conditioning (`model.self_condition`): in a `self_condition` share of the steps (drawn per step from the
seed) the model first predicts without gradient, and its bond probabilities at the hidden pair entries are an
input of the step (`pair_prev`); in the others that input is zero, as it is in validation and scoring.

`init`: a checkpoint of an earlier run to start from (its EMA weights if it has them), kept from this run's
splits as the trunk must be. Weights the earlier model lacks start as the model initialises them, and the
vectors of roles it lacks as its conditional role's (`casmi.e2s.score.load_weights`).

Optimisers (`casmi.training.make_optimizers`): NorMuon on the hidden weight matrices at `muon_lr`, AdamW on
the rest at `lr`; with `model.train_trunk` the trunk's parameters are their own group of each, at
`trunk_lr_scale` times the rate (printed at the start). One schedule scales them all.

What is logged from step 0 (`summarise`; train every 100 steps, validation at every evaluation, per mask kind):
  ce_cond, ce_uncond   nats per masked entry with and without the spectrum;
  ce_bonded            the same on the pair entries whose clean value is a bond (most masked pair entries are
                       "none" and nearly free);
  gain_<kind>          the spectrum's information gain on twin pairs (the same molecule, mask and input, with and
                       without the spectrum): unconditional minus conditional cross-entropy, in nats per mask.
                       `gain_rival` is the gain on rival-difference regions, the completions a ranker separates.
A flow that cannot use the spectrum shows gains near 0 while its cross-entropies still fall.

Validation, on every validation molecule (held out of training with every query structure,
`casmi.e2s.data.Molecules.held_out`, and no query's structure) with its validation spectra, built once:
  the statistics above, under training masks whose rival regions are the validation set's own
  (`casmi.e2s.regions`: a validation molecule against its real rivals, which training never sees);
  ce_edit, ce_structure  nats per masked entry of the edit and the structure-only copies;
  judge_loss, judge_top1, err_atom, err_pair   the judge's cross-entropy and how often its highest logit of a
                       slot is the true structure's; the error heads' binary cross-entropies.
  rr, rr_cond          the quantity that is scored (`ValidationRanking`): each molecule ranked among its rivals by
                       the chain-rule likelihood ratio (and by its conditional term alone), mean reciprocal rank;
  pair_acc, pair_d     the tournament's comparison (`casmi.e2s.score`) of each molecule with each of its rivals:
                       how often D[molecule, rival] > 0 (a tie half), and its mean in nats.
  judge_rr, err_auroc  with `model.judge`: the same molecules ranked among the same rivals by the judge's logit
                       (one pass of each whole graph), and the AUROC of the atom error logit over the rivals'
                       atoms against whether the atom touches a difference from the molecule (under a coupling).
The validation batches have no judge, edit or structure copy and `val_twins` twins, whatever the training
slots hold, so runs of different slots are compared on the same ones.
The best weights (`best.pt`, raw or EMA) are those of the highest validation rr, and with `model.judge` those of
the highest judge_rr are kept beside them (`best_judge.pt`): no evaluation query picks either.

The trunk's checkpoint must have been kept from this run's splits (`casmi.holdout.require_kept_from`); the
run's binding records its digest. That holds whether or not the trunk trains: a trained trunk starts from those
weights, and its further training sees only this run's training molecules (no held-out key in any role).

Exactly resumable from `last.pt` (model, optimisers, EMA, schedule position, random streams, the running log
sums); a resumed session recaptures its CUDA graphs. `RUN_CONTROL` fields may differ between sessions.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, compiled, use_expandable_segments
from casmi.e2s.data import (
    COND,
    EDIT,
    JUDGE,
    ROLES,
    ROLES_BEFORE_JUDGE,
    STRUCTURE,
    STRUCTURES,
    TWINNED,
    UNCOND,
    ContrastBatches,
    E2SShape,
    JudgeBatches,
    Molecules,
    ScoreBatches,
    TrainBatches,
    by_bucket,
    score_table,
    training_spectra,
)
from casmi.e2s.flow import (
    KINDS,
    MASK_BOND,
    PAIR_RING,
    WRONG,
    FlowConfig,
    Regions,
    flow_loss,
    log_likelihood,
    wrong_targets,
)
from casmi.e2s.graphs import N_BOND_TYPES, READING, check_reading
from casmi.e2s.model import E2SConfig, E2SModel, hidden_matrices, load_trunk, trunk_config
from casmi.e2s.score import (
    NEW_WEIGHTS,
    SharedPool,
    contrast_sums,
    copy_sums,
    load_weights,
    model_inputs,
)
from casmi.e2s.wrongs import StructurePool, Wrongs
from casmi.holdout import binding_changes, key_digest, require_kept_from, split_binding
from casmi.inverse.train import trained_negatives, write_run_state
from casmi.metric import expected_rr, place_expr
from casmi.receipt import file_digest
from casmi.spectra import SpectrumStore
from casmi.tb import SummaryWriter
from casmi.training import (
    EMA,
    GradNorms,
    Waited,
    device_lrs,
    ema_decay,
    group_by_mol,
    lr_at,
    make_optimizers,
    set_lr_scale,
)

ROOT = Path(__file__).resolve().parents[3]
# What a resumed session may change: how long and with how many workers it runs, not what it computes.
RUN_CONTROL = ("max_steps", "session_minutes", "checkpoint_minutes", "workers")


@dataclass
class E2STrainConfig:
    model: E2SConfig = field(default_factory=E2SConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    splits: str = "data/splits"
    run_dir: str = "runs/e2s/dev"
    # Rival regions (`casmi.e2s.regions`): the training set, its `val/` set and the validation ranking's rivals.
    regions: str = "data/tmp/e2s_20261109/regions"
    # Batches: `queries` slots of `copies` copies at the smallest of `buckets` (atoms); a larger bucket takes as
    # many slots as keep its pair entries (queries x copies x atoms^2) the same. The last `twins` copies of a
    # slot are unconditional twins of its first.
    queries: int = 16
    copies: int = 16
    twins: int = 4
    # Of a training slot's copies (`casmi.e2s.data.TrainBatches`): the molecule whole with `judges` of its wrong
    # structures, `edits` edit copies and `structures` structure-only molecules, the first two from `wrongs`
    # (`casmi.e2s.wrongs`) and the last from its pool. With `judge_period` n, every n-th batch is of judge
    # copies alone (1: every batch; 2: alternating with the slots above). The validation slots have no such
    # copy, and `val_twins` twins (0: `twins`).
    judge_period: int = 0
    judges: int = 0
    edits: int = 0
    structures: int = 0
    wrongs: str = "data/tmp/e2s_20261109/wrongs"
    val_twins: int = 0
    judge_weight: float = 1.0  # the judge's cross-entropy over a slot's judge copies, relative to the flow loss
    error_weight: float = 0.5  # each error head's binary cross-entropy
    self_condition: float = 0.5  # share of the steps with a first pass, if the model self-conditions
    init: str = ""  # a run's checkpoint to start from (module docstring)
    buckets: list[int] = field(default_factory=lambda: [32])
    spectra: int = 4
    peaks: int = 128
    cross: int = 64
    e180_share: float = 0.3  # enveda-180-only molecules per epoch, as a share of them (red-team change G)
    node_weight: float = 1.0  # the node entries' log-likelihood, relative to the pair entries'
    epochs: float = 10.0
    lr: float = 5e-4
    trunk_lr_scale: float = 0.1  # the trunk's learning rates relative to the candidate module's, if it trains
    weight_decay: float = 0.05
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    ema_epochs: float = 0.5
    warmup_epochs: float = 0.5
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    eval_every_epochs: float = 0.5
    val_candidates: int = 8  # a validation molecule and its rivals, at most, in the validation ranking
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    workers: int = 12
    seed: int = 0
    compile_mode: str = "default"
    # The model is told which copies of a slot read the spectrum (its first ones: `casmi.e2s.data`) and runs the
    # spectrum's modules on those alone; false: on every copy, masked by role. The same outputs, at more work.
    spectrum_prefix: bool = True
    checkpoint_minutes: float = 5.0
    session_minutes: float = 0.0  # graceful resumable process budget; the schedule is unchanged
    max_steps: int = 0  # stop (resumably) after this many steps of the schedule; 0: run it all


def shapes(cfg: E2STrainConfig) -> list[E2SShape]:
    small = min(cfg.buckets)
    return [E2SShape(max(1, cfg.queries * small**2 // n**2), cfg.copies, n, cfg.spectra, cfg.peaks, cfg.cross)
            for n in sorted(cfg.buckets)]


# Sums a step adds to (`flow_stats`), by copy group then mask kind, then the judge's; `summarise` turns them into
# the logged ratios.
GROUPS = ("cond", "uncond", "edit", "structure")
GROUP_SUMS = ("bond", "bonds", "bonded", "n_bonded", "node", "nodes")
KIND_SUMS = ("ll_cond", "ll_uncond", "masks")
JUDGE_SUMS = ("judge", "top1", "slots", "err_atom", "err_pair", "copies")
STATS = (["loss"] + [f"{g}/{s}" for g in GROUPS for s in GROUP_SUMS] + [f"{k}/{s}" for k in KINDS for s in KIND_SUMS]
         + [f"judge/{s}" for s in JUDGE_SUMS])


def judge_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], copies: int
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The judge's losses on a batch's JUDGE copies (slots of `copies`), and their `JUDGE_SUMS`.

    listwise  per slot with a true copy (its first judge copy: `casmi.e2s.data.TrainBatches`) and a wrong one,
              the cross-entropy of the true copy under a softmax of `judge` over the slot's judge copies; the
              mean over those slots.
    error     per judge copy, the binary cross-entropy of `atom_err` over its atoms and of `pair_err` over its
              pair entries i < j, each a mean within the copy, against `casmi.e2s.flow.wrong_targets` (all
              zero on a true copy); the mean over the judge copies of the sum of the two."""
    atom_wrong, pair_wrong = wrong_targets(batch["pair_out"], batch["atom_out"])
    judged = (batch["c_role"] == JUDGE) & (batch["c_weight"] > 0)
    N = atom_wrong.shape[1]
    atoms = torch.arange(N, device=judged.device) < batch["c_atoms"][:, None]
    pairs = (atoms[:, :, None] & atoms[:, None]).triu(1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    err_atom = (bce(out["atom_err"].float(), atom_wrong.float(), reduction="none") * atoms).sum(1) / atoms.sum(1).clamp(min=1)
    err_pair = (bce(out["pair_err"].float(), pair_wrong.float(), reduction="none") * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp(min=1)
    n = judged.sum()
    err_atom, err_pair = (err_atom * judged).sum(), (err_pair * judged).sum()

    slot = judged.view(-1, copies)
    truth = slot & (slot.cumsum(1) == 1)
    held = slot.sum(1) > 1
    # A slot without judge copies keeps its logits: finite, and counted nowhere.
    logits = out["judge"].float().view(-1, copies).masked_fill(~slot & slot.any(1, keepdim=True), -torch.inf)
    lp = torch.where(truth, torch.log_softmax(logits, 1), 0.0).sum(1)
    slots = held.sum()
    listwise = -(lp * held).sum()
    with torch.no_grad():
        top1 = (truth.gather(1, logits.argmax(1, keepdim=True))[:, 0] & held).sum()
    stats = torch.stack([s.detach().float() for s in (listwise, top1, slots, err_atom, err_pair, n)])
    return listwise / slots.clamp(min=1), (err_atom + err_pair) / n.clamp(min=1), stats


def flow_stats(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], node_weight: float, copies: int = 0,
               judge_weight: float = 1.0, error_weight: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """(loss, the batch's `STATS`): `casmi.e2s.flow.flow_loss` over the weighted copies that are not judge copies
    (those hide nothing), plus the weighted `judge_loss` if the model has the judge's heads (`copies` a slot)."""
    ll = log_likelihood(out["bond"], out["hs"], out["charge"], batch["pair_out"], batch["atom_out"])
    role, kind = batch["c_role"], batch["c_kind"]
    weight = batch["c_weight"] * (role != JUDGE)
    loss = flow_loss(ll, weight, node_weight)
    judged = torch.zeros(len(JUDGE_SUMS), device=loss.device)
    if "judge" in out:
        listwise, error, judged = judge_loss(out, batch, copies)
        loss = loss + judge_weight * listwise + error_weight * error
    stats = [loss.detach()]
    with torch.no_grad():
        total = ll["bond"] + ll["node"]
        for group in ((role == COND) | (role == TWINNED), role == UNCOND, role == EDIT, role == STRUCTURE):
            w = weight * group
            stats += [(w * ll[name]).sum() for name in GROUP_SUMS]
        for k in range(len(KINDS)):
            twinned, twin = (role == TWINNED) & (kind == k), (role == UNCOND) & (kind == k)
            stats += [(weight * twinned * total).sum(), (weight * twin * total).sum(), (weight * twinned).sum()]
    return loss, torch.cat([torch.stack([s.float() for s in stats]), judged])


def summarise(totals: list[float], steps: float) -> dict[str, float]:
    """The logged statistics of `STATS` sums over `steps` steps (see the module docstring)."""
    t = dict(zip(STATS, totals, strict=True))
    out = {"loss": t["loss"] / steps}
    for g in GROUPS:
        entries = t[f"{g}/bonds"] + t[f"{g}/nodes"]
        if g in ("edit", "structure") and not entries:
            continue
        out[f"ce_{g}"] = -(t[f"{g}/bond"] + t[f"{g}/node"]) / max(entries, 1)
        out[f"ce_bonded_{g}"] = -t[f"{g}/bonded"] / max(t[f"{g}/n_bonded"], 1)
        out[f"ce_node_{g}"] = -t[f"{g}/node"] / max(t[f"{g}/nodes"], 1)
    masks = sum(t[f"{k}/masks"] for k in KINDS)
    out["gain"] = sum(t[f"{k}/ll_cond"] - t[f"{k}/ll_uncond"] for k in KINDS) / max(masks, 1)
    for k in KINDS:
        out[f"gain_{k}"] = (t[f"{k}/ll_cond"] - t[f"{k}/ll_uncond"]) / max(t[f"{k}/masks"], 1)
    if t["judge/copies"]:
        out["judge_loss"] = t["judge/judge"] / max(t["judge/slots"], 1)
        out["judge_top1"] = t["judge/top1"] / max(t["judge/slots"], 1)
        out["err_atom"], out["err_pair"] = (t[f"judge/{name}"] / t["judge/copies"] for name in ("err_atom", "err_pair"))
    return out


def initial_weights(state: dict) -> dict[str, torch.Tensor]:
    """The weights a run starts from, of a checkpoint of an earlier one: a `last.pt`'s EMA weights if it has
    them (its trained parameters' averages over its raw ones), else the checkpoint's own (`best.pt`: the kind
    validation picked)."""
    weights = dict(state["model"])
    if state.get("ema"):
        was = E2SModel(E2SConfig(**state["config"]["model"]))
        names = [name for name, p in was.named_parameters() if p.requires_grad]
        weights |= dict(zip(names, state["ema"]["avg"], strict=True))
    return weights


def self_conditioned(seed: int, step: int, share: float) -> bool:
    """Whether step `step` of a run has the first pass: a function of the seed and the step, so of no session."""
    return bool(np.random.default_rng((seed, step)).random() < share)


def judge_outputs(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per copy, the judge's logit then its atoms' error logits; (C, 1 + N) float32."""
    return torch.cat([out["judge"][:, None], out["atom_err"]], 1).float()


class FlowStep(GraphedStep):
    """One optimisation step on a batch buffer of one shape; after `warmup` eager steps, one CUDA graph replay.
    Static results: `grad_norm` (before clipping), `diag` (gradient norm per entry of `diag_names`) and `totals`
    (`STATS`, then steps, summed since the last `totals.zero_()`; shared by the steps of every shape).

    `prev` (a model that self-conditions): zeros of the batch's `pair_prev`, the step's input of it; with
    `first_pass` the step predicts first, without gradient and as evaluation does (no `pair_prev`), and feeds the
    bond probabilities at the copies' hidden pair entries instead (none on a copy that hides nothing).

    `lit`: of every slot of its batches, the copies that read the spectrum, its first
    (`casmi.e2s.model.E2SModel.forward`); None: wherever their roles say."""

    def __init__(self, model: E2SModel, fwd, loss_fn, opts: list[torch.optim.Optimizer], ema: EMA | None,
                 batch: StaticBatch, totals: torch.Tensor, max_grad_norm: float, warmup: int = 3,
                 prev: torch.Tensor | None = None, first_pass: bool = False, lit: int | None = None, **graph):
        super().__init__(batch, warmup, **graph)  # gradients are allocated inside the graph's own pool and stay there
        assert prev is not None or not first_pass, "a first pass feeds pair_prev"
        self.model, self.fwd, self.loss_fn, self.opts, self.ema = model, fwd, loss_fn, opts, ema
        self.prev, self.first_pass, self.lit = prev, first_pass, lit
        self.max_grad_norm, self.totals = max_grad_norm, totals
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.grad_norm = torch.zeros((), device=totals.device)
        self.grad_norms = GradNorms(model.candidate)
        self.diag_names = self.grad_norms.names
        self.diag = torch.zeros(len(self.diag_names), device=totals.device)

    def _prepare(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self) -> None:
        views = self.batch.views
        if self.prev is not None:
            prev = self.prev
            if self.first_pass:
                self.model.eval()
                with torch.no_grad(), torch.autocast(self.prev.device.type, dtype=torch.bfloat16, cache_enabled=False):
                    bond = self.fwd(views, self.lit)["bond"]
                self.model.train()
                hidden = views["pair_in"] % PAIR_RING == MASK_BOND
                prev = torch.softmax(bond.float(), -1) * hidden[..., None]
            views = views | {"pair_prev": prev}
        with torch.autocast(self.totals.device.type, dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(views, self.lit)
        loss, stats = self.loss_fn(out, self.batch.views)
        loss.backward()
        with torch.no_grad():
            self.diag.copy_(torch.stack(self.grad_norms()))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True))
            for opt in self.opts:
                opt.step()
            if self.ema is not None:
                self.ema.update()
            self.totals += torch.cat([stats, stats.new_ones(1)]).double()


class ValidationRanking:
    """The scored quantity on validation: every validation molecule with a stored rival
    (`<regions>/val/candidates.parquet`) ranked among at most `val_candidates` - 1 of them by the chain-rule
    likelihood ratio, exactly as `casmi.e2s.score` scores a formula group (the steps of
    `casmi.e2s.flow.partition`, each candidate once with the molecule's spectra and once without), and compared
    with each of them as its tournament does (`casmi.e2s.data.ContrastBatches`). Its batches are built once;
    `shapes` are the scoring shapes of the training buckets, of as many copies, and `duel_shapes` the same with
    alternative targets."""

    def __init__(self, cfg: E2STrainConfig, mols: Molecules, spectra: SpectrumStore, groups: dict[int, np.ndarray],
                 batch_shapes: list[E2SShape]):
        per = cfg.val_candidates * cfg.flow.parts
        self.shapes = [E2SShape(max(1, s.total // per), per, s.atoms, s.spectra, s.peaks, s.cross) for s in batch_shapes]
        self.duel_shapes = [replace(s, alt=True) for s in self.shapes]
        corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles", "formula"])
        rivals = pl.read_parquet(ROOT / cfg.regions / "val/candidates.parquet").filter(
            pl.col("mol_id").is_in(list(groups))).group_by("mol_id", maintain_order=True).head(cfg.val_candidates - 1)
        truths = corpus.filter(pl.col("mol_id").is_in(rivals["mol_id"].unique().implode()))
        table = pl.concat([
            truths.select(qid="mol_id", formula="formula", smiles="smiles", is_true=pl.lit(True)),
            rivals.join(corpus.select("mol_id", "formula"), on="mol_id").select(
                qid="mol_id", formula="formula", smiles="smiles", is_true=pl.lit(False))])
        table = score_table(table.sort("qid", maintain_order=True), mols.graphs, batch_shapes[-1].atoms)
        assert (table["n_atoms"] > 0).all(), "a validation candidate has no graph in the buckets"
        self.qid, self.is_true = table["qid"].to_numpy(), table["is_true"].to_numpy()
        queries = pl.DataFrame({"qid": list(groups), "spectra": [g.tolist() for g in groups.values()]})
        # Each molecule (a query's first row: the sort is stable) against each of its rivals.
        rows = np.arange(table.height)
        self.pairs = np.stack([table.select(pl.col("row").first().over("qid"))["row"].to_numpy(), rows], 1)[~self.is_true]
        self.items, self.duels, self.judged = [], [], []
        # The judge's pass: each candidate whole, in the training shapes; a rival carries where it differs from
        # its molecule.
        truth = np.full(table.height, -1)
        truth[self.pairs[:, 1]] = table["graph"].to_numpy()[self.pairs[:, 0]]
        for bucket, (shape, part) in enumerate(by_bucket(table, self.shapes)):
            sets = [(self.items, ScoreBatches(part, queries, mols.graphs, spectra, shape, cfg.flow, COND, seed=cfg.seed)),
                    (self.duels, ContrastBatches(part, self.pairs, queries, mols.graphs, spectra,
                                                 self.duel_shapes[bucket], cfg.flow, cfg.seed))]
            if cfg.model.judge:
                sets.append((self.judged, JudgeBatches(part, queries, mols.graphs, spectra, batch_shapes[bucket],
                                                       cfg.flow, seed=cfg.seed, truth=truth)))
            for items, ds in sets:
                assert ds.lit == ds.shape.copies // (2 if items is self.duels else 1)
                for item in DataLoader(ds, batch_size=None, num_workers=cfg.workers):
                    buf = item["buf"].clone()  # not the loader workers' shared memory: a descriptor each
                    items.append((bucket, buf, ds.shape.views(buf.numpy())))
        assert self.items, f"no validation molecule has a rival in {cfg.regions}/val"

    def rr(self, score: np.ndarray) -> float:
        """The mean reciprocal rank of the molecules among their rivals by `score` (per table row; ties shared)."""
        t = pl.DataFrame({"qid": self.qid, "is_true": self.is_true, "score": score})
        above, level = place_expr(pl.col("score"), pl.col("score").filter("is_true").first())
        places = t.group_by("qid").agg(better=above.sum(), tied=level.sum() - 1)  # the truth is level with itself
        return float(expected_rr(places["better"].to_numpy(), places["tied"].to_numpy()).mean())

    def judge(self, judges: list[GraphedForward]) -> dict[str, float]:
        """Per bucket, `judges`: a batch buffer's `judge_outputs`."""
        logit = np.full(len(self.qid), np.nan)
        errors, wrong = [], []
        for bucket, buf, v in self.judged:
            out = judges[bucket](buf).cpu().numpy()
            scores = v["c_row"] >= 0
            logit[v["c_row"][scores]] = out[scores, 0]
            atoms = (np.arange(v["atom_out"].shape[1]) < v["c_atoms"][:, None]) & (scores & ~self.is_true[v["c_row"]])[:, None]
            errors.append(out[:, 1:][atoms])
            wrong.append((v["atom_out"][atoms] & WRONG) > 0)
        assert not np.isnan(logit).any(), "a validation candidate was not judged"
        errors, wrong = np.concatenate(errors), np.concatenate(wrong)
        return {"judge_rr": self.rr(logit), "err_auroc": float(roc_auc_score(wrong, errors)),
                "err_wrong_share": float(wrong.mean())}

    def __call__(self, forwards: dict[int, list[GraphedForward]], duels: list[GraphedForward],
                 judges: list[GraphedForward] | None = None) -> dict[str, float]:
        """Per bucket, `forwards`: a batch buffer's `copy_sums`, by the role its copies are given (all of them
        read the spectrum, or none); `duels`: one's `contrast_sums` (a slot's first half reads it); `judges`:
        one's `judge_outputs` (a model with the judge's heads; all read it)."""
        ll = np.zeros((2, len(self.qid)))
        for role, total in zip((COND, UNCOND), ll, strict=True):
            for bucket, buf, v in self.items:
                v["c_role"][:] = role
                sums = forwards[role][bucket](buf)[:, :2].sum(1).cpu().numpy()
                scores = v["c_row"] >= 0
                np.add.at(total, v["c_row"][scores], sums[scores])
        out = {"rr": self.rr(ll[0] - ll[1]), "rr_cond": self.rr(ll[0])}
        if judges is not None:
            out |= self.judge(judges)
        ratio = ll[0] - ll[1]
        out["ratio_truth"], out["ratio_rival"] = float(ratio[self.is_true].mean()), float(ratio[~self.is_true].mean())
        sums = np.zeros((len(self.pairs), 4))
        for bucket, buf, v in self.duels:
            scores = v["c_row"] >= 0
            np.add.at(sums, v["c_row"][scores], duels[bucket](buf).cpu().numpy()[scores])
        d = (sums[:, 0] - sums[:, 1])[sums[:, 2] > 0]  # the pairs that differ: all but two drawings of one structure
        assert len(d), "no validation molecule differs from a rival"
        out["pair_acc"], out["pair_d"] = float(((d > 0) + 0.5 * (d == 0)).mean()), float(d.mean())
        return out


def card_sharers(floor_mib: int = 1024) -> str:
    """The other processes computing on the GPUs with at least `floor_mib` of memory there, as "n (GiB)": a
    window's steps/s is this run's own only when there is none."""
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    held = [int(mib) for pid, mib in (row.split(",") for row in rows) if int(pid) != os.getpid() and int(mib) >= floor_mib]
    return f"{len(held)} ({sum(held) / 1024:.1f} GiB)"


def main(argv: list[str] | None = None) -> None:
    session_start = time.monotonic()
    cfg = parse_config(E2STrainConfig(), argv)
    trunk = torch.load(ROOT / cfg.model.trunk_ckpt, map_location="cpu", weights_only=False)
    cfg.model.trunk_model = trunk_config(trunk)
    use_expandable_segments()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    splits = ROOT / cfg.splits
    mols = Molecules(splits)
    batch_shapes = shapes(cfg)
    usable = training_spectra(spectra, cfg)
    usable &= (mols.atoms[spectra.mol_id] >= 2) & (mols.atoms[spectra.mol_id] <= batch_shapes[-1].atoms)
    train = usable & ~mols.held_out[spectra.mol_id]
    train[np.load(splits / "train_excluded_spectra.npy")] = False
    val = np.zeros_like(usable)
    val[np.load(splits / "val_spectra.npy")] = True
    train &= ~val
    # Validation molecules: held out of training, and no query's structure (those are scored, not validated on).
    val &= usable & mols.held_out[spectra.mol_id] & ~mols.queried[spectra.mol_id]
    groups, val_groups = (group_by_mol(np.flatnonzero(of), spectra.mol_id) for of in (train, val))
    judged = cfg.judges or cfg.edits or cfg.judge_period
    assert cfg.model.judge or not (cfg.judges or cfg.judge_period), "judge copies train the judge's heads"
    ds = TrainBatches(groups, mols, spectra, Regions(ROOT / cfg.regions), batch_shapes, cfg.flow, cfg.twins,
                      cfg.e180_share, cfg.seed, judges=cfg.judges, edits=cfg.edits, structures=cfg.structures,
                      wrongs=Wrongs(ROOT / cfg.wrongs) if judged else None,
                      pool=StructurePool(ROOT / cfg.wrongs) if cfg.structures else None, judge_period=cfg.judge_period)
    # Every validation molecule, under masks whose rival regions are the validation set's own.
    val_ds = TrainBatches(val_groups, mols, spectra, Regions(ROOT / cfg.regions / "val"), batch_shapes, cfg.flow,
                          cfg.val_twins or cfg.twins, 1.0, cfg.seed + 1, whole=True)
    ranking = ValidationRanking(cfg, mols, spectra, val_groups, batch_shapes)
    record = asdict(cfg) | {"shapes": [s.record() for s in batch_shapes], "roles": list(ROLES)}

    steps_per_epoch = len(ds)
    total = int(cfg.epochs * steps_per_epoch)
    model = E2SModel(cfg.model).to(device)
    load_trunk(model, trunk)
    trained = [p for p in model.parameters() if p.requires_grad]
    opts = make_optimizers(model, hidden_matrices(model), cfg,
                           {id(p): cfg.trunk_lr_scale for p in model.trunk.parameters()})
    for opt in opts:
        print(type(opt).__name__, "; ".join(
            f"{len(g['params'])} tensors / {sum(p.numel() for p in g['params']) / 1e6:.2f}M at lr {float(g['lr']):.2e} "
            f"wd {g['weight_decay']}" for g in opt.param_groups), flush=True)
    ema = EMA(trained, ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    eval_every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    # What the run is kept from: the split (the rival regions come from the decoy tables, under held-out-key
    # masks; validation picks the weights), the keys E2S holds out of every role on top of it, what its trunk
    # was kept from, and the reading of its graphs (`casmi.e2s.score` refuses a checkpoint of another). A trunk
    # checkpoint older than split bindings passes on its split path alone (reported).
    binding = split_binding(splits) | {
        "e2s_held_out": key_digest(mols.keys[mols.held_out].tolist()), "graph": READING,
        "trunk": {"path": cfg.model.trunk_ckpt, "sha256": file_digest(ROOT / cfg.model.trunk_ckpt)["sha256"]}}
    require_kept_from(ROOT / cfg.model.trunk_ckpt, trunk, binding, cfg.splits,
                      trained_negatives(ROOT / cfg.model.trunk_ckpt, trunk["config"]))
    del trunk
    # What else the weights have seen: the wrong structures' build (it names the isomer store and the masks it
    # was drawn under) and the run the weights start from, itself kept from this split.
    if judged or cfg.structures:
        binding["wrongs"] = {"path": cfg.wrongs, "sha256": file_digest(ROOT / cfg.wrongs / "stats.json")["sha256"]}
    if cfg.init:
        binding["init"] = {"path": cfg.init, "sha256": file_digest(ROOT / cfg.init)["sha256"]}
    totals = torch.zeros(len(STATS) + 1, device=device, dtype=torch.float64)
    # The highest validation value so far of each metric whose best weights are kept, by their file.
    kept = {"best.pt": "rr"} | ({"best_judge.pt": "judge_rr"} if cfg.model.judge else {})
    step, best, in_epoch = 0, dict.fromkeys(kept.values(), -math.inf), 0
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)

        def recipe(config: dict) -> dict:
            # A field the checkpoint predates is at its default, which is the run without it.
            config = asdict(E2STrainConfig()) | {"roles": list(ROLES_BEFORE_JUDGE)} | config | {
                "model": asdict(E2SConfig()) | config["model"], "flow": asdict(FlowConfig()) | config["flow"]}
            return {k: v for k, v in config.items() if k not in RUN_CONTROL}

        if recipe(state["config"]) != recipe(record):
            raise SystemExit(f"{ckpt} recipe differs from the resumed configuration")
        check_reading(state.get("split_binding", {}).get("graph"), str(ckpt))
        if changed := binding_changes(state, binding):
            raise SystemExit(f"{ckpt} was kept from other data than this run's splits; differs in {', '.join(changed)}")
        model.load_state_dict(state["model"])
        for opt, s in zip(opts, state["opt"], strict=True):
            opt.load_state_dict(s)
        device_lrs(opts)
        if ema is not None:
            ema.load_state_dict(state["ema"])
        step, ds.epoch, in_epoch = state["step"], state["epoch"], state["in_epoch"]
        best |= state["best"] if isinstance(state["best"], dict) else {"rr": state["best"]}  # one metric, once
        totals.copy_(state["totals"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    elif cfg.init:
        state = torch.load(ROOT / cfg.init, map_location="cpu", weights_only=False)
        check_reading(state.get("split_binding", {}).get("graph"), str(ROOT / cfg.init))  # the run's record says drawn
        require_kept_from(ROOT / cfg.init, state, binding, cfg.splits, None)
        load_weights(model, initial_weights(state), state["config"].get("roles", ROLES_BEFORE_JUDGE), NEW_WEIGHTS)
        if ema is not None:
            ema.load_state_dict({"avg": [p.detach().clone() for p in trained], "n": 0})
        print(f"weights of {cfg.init} (step {state['step']}, {state.get('weights', 'ema' if state.get('ema') else 'raw')})",
              flush=True)
        del state
    (run / "config.json").write_text(json.dumps(record, indent=2))
    checkpointer = Checkpointer(ckpt, lambda: {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts],
        "ema": ema.state_dict() if ema is not None else None, "step": step, "best": best, "epoch": ds.epoch,
        "in_epoch": in_epoch, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        "totals": totals, "config": record, "split_binding": binding}, cfg.checkpoint_minutes)

    lits = sorted({ds.lit(b) for b in range(max(cfg.judge_period, 1) + 1)})  # of the training batches' slots
    val_batches = list(val_ds)
    val_lits = sorted({item["lit"] for item in val_batches})
    # Per bucket: the training steps (and their first passes), and without gradients the validation batches and
    # the ranking's (with the spectrum, without it, its pairs, the judge's).
    fwd = compiled(model, len(batch_shapes) * (2 * len(lits) + len(val_lits) + 4), cfg.compile_mode)

    def loss_fn(out, batch):
        return flow_stats(out, batch, cfg.node_weight, cfg.copies, cfg.judge_weight, cfg.error_weight)

    # One captured graph per shape and number of copies that read the spectrum (two for a model that
    # self-conditions: with and without the first pass), in the pool of the first captured: only one of them
    # ever runs.
    pool = SharedPool()
    batches = [StaticBatch(shape, device) for shape in batch_shapes]

    def told(lit: int) -> int | None:
        return lit if cfg.spectrum_prefix else None

    def flow_steps(first_pass: bool) -> dict[int, list[FlowStep]]:
        return {lit: [FlowStep(model, fwd, loss_fn, opts, ema, batch, totals, cfg.max_grad_norm, pool=pool,
                               prev=torch.zeros(shape.total, shape.atoms, shape.atoms, N_BOND_TYPES, device=device)
                               if cfg.model.self_condition else None, first_pass=first_pass, lit=told(lit))
                      for shape, batch in zip(batch_shapes, batches, strict=True)] for lit in lits}

    steps = flow_steps(False)
    first_pass_steps = flow_steps(True) if cfg.model.self_condition and cfg.self_condition > 0 else None
    pool.steps += [step for by_lit in (steps, first_pass_steps or {}) for of in by_lit.values() for step in of]
    # Evaluation stays eager until it can share a training graph's pool (a resumed session may evaluate first).
    shared = {"pool": pool, "capture_ready": pool.captured}

    def forwards(sums, lit: int, static: list[StaticBatch]) -> list[GraphedForward]:
        """Per shape of `static`: `sums` of the model's outputs on a batch whose slots' first `lit` copies read
        the spectrum."""
        return [GraphedForward(model, lambda batch: sums(fwd(model_inputs(batch), told(lit)), batch), batch, torch.bfloat16,
                               **shared) for batch in static]

    copies = ranking.shapes[0].copies
    evals = {lit: forwards(lambda out, batch: loss_fn(out, batch)[1], lit, batches) for lit in val_lits}
    judges = forwards(judge_outputs, cfg.copies, batches) if cfg.model.judge else None
    ranked = [StaticBatch(shape, device) for shape in ranking.shapes]
    rankers = {COND: forwards(copy_sums, copies, ranked), UNCOND: forwards(copy_sums, 0, ranked)}
    duels = forwards(contrast_sums, copies // 2, [StaticBatch(shape, device) for shape in ranking.duel_shapes])
    # The evaluation forwards' eager warm-ups, before the train steps': their cached blocks are released here,
    # where after a step's capture they would add to its pool.
    for item in val_batches:
        if evals[item["lit"]][item["bucket"]].calls == 0:
            evals[item["lit"]][item["bucket"]](item["buf"])
    for of, items in ((rankers[COND], ranking.items), (rankers[UNCOND], ranking.items), (duels, ranking.duels),
                      (judges or [], ranking.judged)):
        for bucket, buf, _ in items:
            if of[bucket].calls == 0:
                of[bucket](buf)
    torch.cuda.empty_cache()
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(record, indent=2)}\n```")
    print(f"train {len(groups)} molecules / {int(train.sum())} spectra; val {len(val_groups)} molecules / "
          f"{int(val.sum())} spectra in {len(val_batches)} batches, {int(ranking.is_true.sum())} of them ranked among "
          f"{len(ranking.qid)} candidates in {len(ranking.items)} batches and against {len(ranking.pairs)} in "
          f"{len(ranking.duels)}; "
          f"{sum(p.numel() for p in trained) / 1e6:.2f}M trained parameters of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M; {steps_per_epoch} steps/epoch, {total} total; "
          f"{batch_shapes}", flush=True)

    def evaluate() -> dict[str, float]:
        sums = torch.zeros(len(STATS), dtype=torch.float64)
        for item in val_batches:
            sums += evals[item["lit"]][item["bucket"]](item["buf"]).double().cpu()
        return summarise(sums.tolist(), len(val_batches)) | ranking(rankers, duels, judges)

    def pause(message: str, status: str = "paused") -> None:
        checkpointer.maybe_save(force=True)
        checkpointer.close()  # last.pt durable before the state announcing it
        write_run_state(run, status, step, total, best["rr"])
        writer.close()
        print(message, flush=True)

    def log(metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, step)
        writer.flush()
        print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, "metrics": metrics}, allow_nan=False) + "\n")

    def keep_best(candidates: list[tuple[str, dict[str, float], dict]]) -> None:
        for name, by in kept.items():
            kind, metrics, weights = max(candidates, key=lambda c: c[1][by])
            if metrics[by] > best[by]:
                best[by] = metrics[by]
                save_atomic({"model": weights, "config": record, "step": step, "weights": kind, "metrics": metrics,
                             "split_binding": binding}, run / name)

    def weights() -> dict:
        return {k: v.clone() for k, v in model.state_dict().items()}

    write_run_state(run, "running", step, total, best["rr"])
    limit = min(total, cfg.max_steps) if cfg.max_steps else total
    t0, wait, taken = time.time(), 0.0, [0] * len(batch_shapes)  # `taken`: the logged window's steps per bucket
    while step < limit:
        if in_epoch >= steps_per_epoch:
            ds.epoch += 1
            in_epoch = 0
        ds.skip = in_epoch
        ds.stop = in_epoch + min(eval_every - step % eval_every, limit - step, steps_per_epoch - in_epoch)
        loader = Waited(DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=False,
                                   **({"prefetch_factor": 2} if cfg.workers else {})))
        for item in loader:
            if cfg.session_minutes > 0 and step > 0 and time.monotonic() - session_start >= 60 * cfg.session_minutes:
                pause(f"session paused safely at step {step}/{total}")
                return
            scale = lr_at(step, total, warmup, cfg) / cfg.lr
            set_lr_scale(opts, scale)
            first_pass = first_pass_steps is not None and self_conditioned(cfg.seed, step, cfg.self_condition)
            train_step = (first_pass_steps if first_pass else steps)[item["lit"]][item["bucket"]]
            train_step(item["buf"])
            taken[item["bucket"]] += 1
            step += 1
            in_epoch = item["index"] + 1
            if step % 100 == 0:
                dt, waited = time.time() - t0, loader.take() + wait
                *sums, n = totals.tolist()
                totals.zero_()
                metrics = summarise(sums, n)
                for name, v in metrics.items():
                    writer.add_scalar(f"train/{name}", v, step)
                writer.add_scalar("train/grad_norm", train_step.grad_norm.item(), step)
                for name, v in zip(train_step.diag_names, train_step.diag.tolist(), strict=True):
                    writer.add_scalar(name, v, step)
                writer.add_scalar("train/lr_scale", scale, step)
                writer.add_scalar("perf/steps_per_s", sum(taken) / dt, step)  # an evaluation restarts the window
                writer.add_scalar("perf/loader_wait", waited / dt, step)
                if step % 500 == 0 or step == 100:
                    print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items())
                          + f" {sum(taken) / dt:.2f} steps/s ({'/'.join(map(str, taken))} by bucket) loader wait "
                          f"{waited / dt:.1%} gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, others on the card "
                          f"{card_sharers()}", flush=True)
                t0, wait, taken = time.time(), 0.0, [0] * len(batch_shapes)
            if step % eval_every and step != total:
                checkpointer.maybe_save()
        wait += loader.take()
        # Exhausting the bounded iterator shuts down its worker pool before evaluation.
        if step % eval_every == 0 or step == total:
            t0 = time.time()
            metrics = evaluate()
            candidates = [("raw", metrics, weights())]
            if ema is not None:
                with ema.applied():
                    averaged = evaluate()
                    candidates.append(("ema", averaged, weights()))
                metrics = metrics | {f"ema_{k}": v for k, v in averaged.items()}
            log(metrics)
            keep_best(candidates)
            checkpointer.maybe_save(force=True)
            print(f"evaluated in {time.time() - t0:.0f} s", flush=True)
            t0, wait, taken = time.time(), 0.0, [0] * len(batch_shapes)
        if cfg.session_minutes > 0 and step < limit and time.monotonic() - session_start >= 60 * cfg.session_minutes:
            pause(f"session paused safely at step {step}/{total}")
            return
    if step < total:
        pause(f"stopped at max_steps: step {step}/{total}")
        return
    pause(f"done step {step}, best val " + " ".join(f"{k} {v:.4f}" for k, v in best.items()), "completed")


if __name__ == "__main__":
    main()
