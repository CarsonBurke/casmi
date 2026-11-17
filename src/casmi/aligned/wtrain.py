"""Train the writer (`casmi.aligned.writer`); invoke through an mlq GPU allocation.

    python -m casmi.aligned.wtrain --out runs/aligned/NAME [--steps N] [--pack data/aligned/wpack] [--config JSON]

A step is one batch of one length bucket (`casmi.aligned.wdata`): queries with spectra, prior structures with
synthesised spectra (under `--recipe '{"synth": STORE}'`, `casmi.aligned.synth`) and prior structures with their
formula alone, one decoder pass over all. The loss is the sum of the groups' mean next-token negative log
likelihoods. Each bucket's step is one CUDA graph (bf16, compiled); the graphs share a pool.

With `--recipe '{"lists": true}'` the model has the judge head (`WriterConfig.judge`) and a step is two batches, one
update: the batch above and a batch of candidate lists (`casmi.aligned.wdata.Lists`): the truth among prior
structures of its formula and of other formulas of its mass, each read against the spectra annotated under its own
formula. The lists' loss is the truth's negative log share of the softmax over its list's judge scores (times
`list_weight`). Its gradient is added to the writer's, on each weight tensor the two share scaled down to at most
`list_share` of the writer's gradient norm there (per tensor: the optimisers normalise per matrix and per
coordinate, so a norm over all weights would leave the tensors the head reads through to the lists). Run j0 gave
the lists updates of their own, uncapped, and lost the writer within 1,000 steps (ABLATIONS.md). So one network
writes and judges, and judging cannot outvote writing. `init` starts from another run's weights (the head is new)
and reads them before the first step: at the start the judge is the writer's likelihood ranking. Such a run keeps
`best.pt` at, and is culled on, the judge's `read/s1_slice_judge_rr_sel`.

The development read, every `eval_every` steps on the averaged weights: the S1 queries (`data/e2s/ksel`, disjoint from
the evaluation queries; no training role holds their keys), each structure's likelihood with its spectra and with its
formula alone, in nats per structure, and the ranking of each truth among the database structures of its formula
(`casmi.aligned.score.S1Read`: `read/s1_slice_own_rr_sel` ..., the tags and rows of omni's reads). `dev/nll` is the mean of the Enveda-180 and the other queries' means with
spectra (the two populations weighed equally, as the selection read does); `dev/evidence` is what the spectra
remove from the formula-only likelihood. `best.pt` holds the averaged weights at the lowest `dev/nll`; the run is
culled when `dev/nll` stops improving (`casmi.autocull`).

An invocation runs for `--minutes` and saves; the same command resumes it, so a long schedule is a chain of jobs
that each fit the queue's 15 minutes.

Outputs (OUT): last.pt (resumable), best.pt, status.json, dev.jsonl (one record per read), tb/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.aligned.pack import OUT as PACK
from casmi.aligned.pack import WriterPack
from casmi.aligned.score import ListReader, S1Read, log_s1
from casmi.aligned.wdata import (
    BUCKETS,
    LIST_BUCKETS,
    SYNTH_BUCKETS,
    Batches,
    Bucket,
    Lists,
    Shape,
    query_batches,
    train_role_only,
)
from casmi.aligned.writer import EVIDENCE, Reader, Writer, WriterConfig, list_loss, teacher_sums
from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, prewarm, use_expandable_segments
from casmi.training import EMA, Waited, lr_at, make_optimizers, set_lr_scale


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
    ema_steps: int = 500
    eval_every: int = 500
    log_every: int = 100
    workers: int = 6
    synth: str = ""  # a store of synthesised spectra of the prior rows: train on `SYNTH_BUCKETS`
    lists: bool = False  # each step also a batch of candidate lists under the listwise loss
    list_weight: float = 1.0
    list_synth_share: float = 0.5  # of the lists, those whose truth is a prior structure with synthesised spectra
    list_share: float = 0.5  # the most the lists' gradient norm may be of the writer's, on each tensor they share
    init: str = ""  # a checkpoint (best.pt) whose weights the model starts from
    cull_warmup: int = 4  # development reads before patience starts
    cull_patience: int = 4
    cull_min_delta: float = 0.05  # of the objective: nats per structure, or RR@25 under `lists`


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


def add_capped(params: list[torch.nn.Parameter], grads: tuple[torch.Tensor, ...], shared: list[bool],
               share: float) -> torch.Tensor:
    """Add a second loss's gradient `grads` to the standing gradients of `params`: on a `shared` parameter (one the
    standing gradient's loss trains) times min(1, share * |standing| / |grads|), norms over that tensor, so there
    the second loss weighs at most `share` of the first, whatever its size; elsewhere whole. Returns (3,) over the
    shared parameters: the standing and the added gradient's norms, and the norm of what was added over the added
    gradient's (1: nothing was capped)."""
    at = [i for i, s in enumerate(shared) if s]
    standing = torch.stack(torch._foreach_norm([params[i].grad for i in at]))
    added = torch.stack(torch._foreach_norm([grads[i] for i in at]))
    scale = (share * standing / added.clamp(min=1e-20)).clamp(max=1.0)
    for i, k in zip(at, scale.unbind(), strict=True):
        params[i].grad.add_(grads[i] * k)
    for i, s in enumerate(shared):
        if not s:
            params[i].grad.add_(grads[i])
    total = torch.linalg.vector_norm(added)
    kept = torch.where(total > 0, torch.linalg.vector_norm(added * scale) / total.clamp(min=1e-20), 1.0)
    return torch.stack([torch.linalg.vector_norm(standing), total, kept])


class TrainStep(GraphedStep):
    """A batch of `Bucket`: the writer's loss and its gradient; with `apply` also the update (without: the
    `ListStep` that follows adds its gradient and updates)."""

    def __init__(self, model: Writer, forward, opts, ema: EMA, shape: Shape, totals: torch.Tensor, pool, apply: bool = True):
        super().__init__(StaticBatch(shape, totals.device), warmup=2, pool=pool)
        self.model, self.forward, self.opts, self.ema, self.totals, self.apply = model, forward, opts, ema, totals, apply
        self.bucket, self.params = shape.bucket, list(model.parameters())

    def _body(self) -> None:
        v = self.batch.views
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.forward(v["tokens"][:, :-1], v["formula"], {k: v[k] for k in EVIDENCE})
        groups = group_losses(teacher_sums(logits, v["tokens"][:, 1:].long(), self.model.config.pad), self.bucket)
        # A group the bucket has no rows of adds 0.
        write_grads(self.params, (groups[:, 0] / groups[:, 1].clamp(min=1)).sum())
        if self.apply:
            for opt in self.opts:
                opt.step()
            self.ema.update()
        self.totals.add_(groups.detach())


LIST_TOTALS = ("loss", "lists", "top1", "synth", "synth_top1", "steps", "writer_grad", "list_grad", "list_scale")


class ListStep(GraphedStep):
    """A batch of candidate lists (`casmi.aligned.wdata.ListBucket`) after a `TrainStep` that left the writer's
    gradient: the listwise loss's gradient is added (`add_capped`: at most `share` of the writer's on each tensor
    the writer trains) and the update is made. The standing gradients are then zero: a list batch without a writer
    batch before it (a warm-up call) trains the head alone."""

    apply = True

    def __init__(self, model: Writer, forward, opts, ema: EMA, shape: Shape, totals: torch.Tensor, weight: float,
                 share: float, pool):
        super().__init__(StaticBatch(shape, totals.device), warmup=2, pool=pool)
        self.model, self.forward, self.opts, self.ema, self.totals = model, forward, opts, ema, totals
        self.weight, self.share, self.bucket = weight, share, shape.bucket
        self.lists = torch.tensor(float(shape.bucket.lists), device=totals.device)
        self.one = torch.ones((), device=totals.device)
        named = list(model.named_parameters())
        self.params = [p for _, p in named]
        self.shared = [not name.startswith("judge") for name, _ in named]

    def _body(self) -> None:
        v, b = self.batch.views, self.bucket
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            _, score = self.forward(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in EVIDENCE})
        real = (v["tokens"][:, 0] != self.model.config.pad).view(b.lists, b.cands)
        loss, top1 = list_loss(score.view(b.lists, b.cands), real)
        grads = torch.autograd.grad(self.weight * loss.mean(), self.params, allow_unused=True, materialize_grads=True)
        norms = add_capped(self.params, grads, self.shared, self.share)
        for opt in self.opts:
            opt.step()
        self.ema.update()
        for p in self.params:
            p.grad.zero_()
        synth = v["source"].view(b.lists, b.hyps)[:, 0] == 1  # the list's truth has synthesised spectra
        self.totals.add_(torch.cat([torch.stack([loss.sum(), self.lists, top1.sum().float(), synth.sum().float(),
                                                 (top1 & synth).sum().float(), self.one]), norms]).detach())


class ReadStep(GraphedStep):
    """Teacher-forced sums per row of a batch (`teacher_sums`), in `out` until the next call."""

    def __init__(self, model: Writer, forward, shape: Shape, device: torch.device, pool):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.model, self.forward = model, forward
        self.out = torch.zeros(shape.bucket.rows, 2, device=device)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.forward(v["tokens"][:, :-1], v["formula"], {k: v[k] for k in EVIDENCE})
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


def run(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + 60 * args.minutes
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    recipe = Recipe(**(json.loads(args.recipe) if args.recipe else {}))
    if args.steps:
        recipe.steps = args.steps
    pack = WriterPack(args.pack)
    assert train_role_only(pack), "a training batch could draw a spectrum or molecule outside the training role"
    vocab = pack.vocab
    config = WriterConfig(**({"vocab": len(vocab.tokens), "pad": vocab.pad, "adducts": len(pack.adduct_deltas),
                              "sources": 2 if recipe.synth else 1, "judge": recipe.lists}
                             | (json.loads(args.config) if args.config else {})))
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = Writer(config, vocab).to(device)
    for p in model.parameters():  # standing gradients, written in place by the steps (`write_grads`)
        p.grad = torch.zeros_like(p)
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    ema = EMA(list(model.parameters()), 1 - 1 / recipe.ema_steps)
    cull = AutoCullHook({"objective": MetricSpec("min", recipe.cull_min_delta)}, warmup_evaluations=recipe.cull_warmup,
                        patience_evaluations=recipe.cull_patience)
    step, best, culled = 0, math.inf, False
    last = out / "last.pt"
    fresh = not last.exists()
    if fresh and recipe.init:
        start = torch.load(recipe.init, map_location=device, weights_only=False)
        if WriterConfig(**start["config"] | {"judge": config.judge}) != config:
            raise ValueError("the initial checkpoint is of another configuration")
        loaded = model.load_state_dict(start["model"], strict=False)
        assert not loaded.unexpected_keys and all(k.startswith("judge") for k in loaded.missing_keys), loaded
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if WriterConfig(**state["config"]) != config or Recipe(**state["recipe"]) != recipe:
            raise ValueError("checkpoint was written under another configuration or recipe; use another --out")
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(state["ema"])
        cull.load_state_dict(state["cull"])
        step, best, culled = state["step"], state["best"], state["culled"]

    def state() -> dict:
        return {"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                "cull": cull.state_dict(), "step": step, "best": best, "culled": culled, "config": asdict(config),
                "recipe": asdict(recipe), "vocab": vocab.tokens}

    from casmi.tb import SummaryWriter

    writer = SummaryWriter(out / "tb", purge_step=step + 1, flush_secs=30)
    checkpoints = Checkpointer(last, state, minutes=3)
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"parameters": parameters, "config": asdict(config), "recipe": asdict(recipe), "resumed_at": step}), flush=True)

    buckets = SYNTH_BUCKETS if recipe.synth else BUCKETS
    shapes = [Shape(b, config) for b in buckets]
    forward = compiled(model, variants=len(shapes) + len(BUCKETS))
    handle = torch.cuda.graph_pool_handle()
    totals = torch.zeros(len(GROUPS), 2, device=device, dtype=torch.float64)
    train = [TrainStep(model, forward, opts, ema, s, totals, lambda: handle, apply=not recipe.lists) for s in shapes]
    list_totals = torch.zeros(len(LIST_TOTALS), device=device, dtype=torch.float64)
    if recipe.lists:
        reader = compiled(Reader(model), variants=len(LIST_BUCKETS))
        train += [ListStep(model, reader, opts, ema, Shape(b, config), list_totals, recipe.list_weight, recipe.list_share,
                           lambda: handle) for b in LIST_BUCKETS]
    reads = [ReadStep(model, forward, Shape(b, config), device, lambda: handle) for b in BUCKETS]
    ranking = S1Read(ListReader(model, device, lambda: handle), pack, config)

    s1 = pack.queries.filter(set="s1")
    dev = query_batches(pack, config, [np.asarray(x) for x in s1["spectra"].to_list()], s1["mol"].to_numpy())
    dev_e180 = (s1["pool"] == "e180").to_numpy()

    store = Path(recipe.synth) if recipe.synth else None

    def load(dataset, workers: int) -> Waited:
        return Waited(torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=workers, prefetch_factor=8,
                                                  pin_memory=True, multiprocessing_context="forkserver",
                                                  persistent_workers=True))

    # A step's calls, each (graph, batch): the writer's batch and, under `lists`, a batch of lists (graph
    # `len(shapes) + its bucket`) whose call makes the update.
    if recipe.lists:
        halves = [load(Batches(args.pack, config, buckets, step, store), recipe.workers - recipe.workers // 2),
                  load(Lists(args.pack, config, LIST_BUCKETS, step, store, recipe.list_synth_share), recipe.workers // 2)]
        stream = ([plain, (len(shapes) + b, buf)] for plain, (b, buf) in zip(*halves, strict=True))
    else:
        halves = [load(Batches(args.pack, config, buckets, step, store), recipe.workers)]
        stream = ([plain] for plain in halves[0])
    # Every graph warms before any captures (`cuda_graph.prewarm`): hold steps until each graph has a batch.
    held: list[list[tuple[int, torch.Tensor]]] = []
    while len({b for calls in held for b, _ in calls}) < len(train):
        held.append(next(stream))
    first = {b: buf for calls in reversed(held) for b, buf in calls}
    set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
    warm = prewarm([(train[b], first[b]) for b in sorted(first)])  # the writer's graphs, then the lists'
    step += sum(t.warmup for t in train if t.apply)
    warm += prewarm([(reads[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(dev)}.items()])
    warm += prewarm(ranking.warm())
    print(json.dumps({"prewarm_s": warm, "held_steps": len(held)}), flush=True)
    totals.zero_()
    list_totals.zero_()

    def read() -> dict:
        with ema.applied():
            rec = dev_record(read_likelihoods(reads, dev, BUCKETS, len(s1)), dev_e180)
            rec["s1"] = {"slice": ranking()}
        return rec | {"step": step}

    def evaluate() -> None:
        nonlocal best, culled
        t = time.perf_counter()
        rec = read()
        for k in ("nll", "nll_formula", "evidence"):
            writer.add_scalar(f"dev/{k}", rec[k], step)
            for pool in ("e180", "other"):
                writer.add_scalar(f"dev_{pool}/{k}", rec[pool][k], step)
        log_s1(writer, rec["s1"]["slice"], step)
        objective = -rec["s1"]["slice"]["judge"]["rr"]["sel"] if recipe.lists else rec["nll"]
        if objective < best:
            best = objective
            with ema.applied():
                save_atomic({"model": model.state_dict(), "config": asdict(config), "vocab": vocab.tokens, "step": step,
                             "dev": rec}, out / "best.pt")
        culled = cull(objective=objective).should_cull
        rec |= {"best": best, "culled": culled, "read_s": time.perf_counter() - t}
        with (out / "dev.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def status(done: bool) -> None:
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps({"step": step, "steps": recipe.steps, "best": best, "culled": culled, "done": done}) + "\n")
        tmp.replace(out / "status.json")

    if fresh and recipe.init:  # the initial weights' read (the warm-up's updates are at the schedule's first rate)
        evaluate()
    began, logged = time.perf_counter(), step
    # The warm-up calls were their batches' steps: a held step that lent a batch to one is not run again.
    pending = iter([calls for calls in held if all(buf is not first[b] for b, buf in calls)])
    while step < recipe.steps and not culled and time.monotonic() < deadline:
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
        for b, buf in next(pending, None) or next(stream):
            train[b](buf)
        step += 1
        if step % recipe.log_every == 0:
            sums = totals.cpu().numpy()
            totals.zero_()
            if not np.isfinite(sums).all():
                raise FloatingPointError(f"non-finite training loss by step {step}")
            seconds = time.perf_counter() - began
            rate = (step - logged) / seconds
            per_token = {name: nll / n for name, (nll, n) in zip(GROUPS, sums, strict=True) if n}
            for name, x in per_token.items():
                writer.add_scalar(f"train/nll_per_token_{name}", x, step)
            if recipe.lists:
                x = dict(zip(LIST_TOTALS, list_totals.cpu().numpy(), strict=True))
                list_totals.zero_()
                if not np.isfinite(x["loss"]):
                    raise FloatingPointError(f"non-finite list loss by step {step}")
                per_token |= {"list_loss": x["loss"] / x["lists"], "list_top1": x["top1"] / x["lists"]}
                writer.add_scalar("train/list_loss", x["loss"] / x["lists"], step,
                                  description="Listwise loss: the truth's negative log share of the softmax over its "
                                              "training list's judge scores (rivals: prior structures of its formula and "
                                              "of other formulas within 5 ppm).")
                writer.add_scalar("train/list_top1", x["top1"] / x["lists"], step,
                                  description="Share of training lists whose truth has the highest judge score.")
                for name, hit, n in (("measured", x["top1"] - x["synth_top1"], x["lists"] - x["synth"]),
                                     ("synth", x["synth_top1"], x["synth"])):
                    if n:
                        writer.add_scalar(f"train/list_top1_{name}", hit / n, step,
                                          description="`train/list_top1` over the lists whose truth is a training molecule "
                                                      "with measured spectra (the writer is fitted on these) or a prior "
                                                      "structure with synthesised spectra.")
                        per_token[f"list_top1_{name}"] = hit / n
                writer.add_scalar("train/judge_scale", model.judge_scale.item(), step,
                                  description="The judge score's weight on the log likelihood (starts at 1).")
                shared = "over the weights the writer and the judge share, mean over the interval's steps"
                writer.add_scalar("train/grad_norm_writer", x["writer_grad"] / x["steps"], step,
                                  description=f"Norm of the writer's loss's gradient {shared}.")
                writer.add_scalar("train/grad_norm_lists", x["list_grad"] / x["steps"], step,
                                  description=f"Norm of the listwise loss's gradient {shared}, before it is scaled.")
                writer.add_scalar("train/list_grad_scale", x["list_scale"] / x["steps"], step,
                                  description=f"Norm of the listwise loss's gradient as added over its norm, {shared}: 1 "
                                              f"unless on some tensor it was over {recipe.list_share:g} of the writer's.")
                per_token |= {"grad_writer": x["writer_grad"] / x["steps"], "grad_lists": x["list_grad"] / x["steps"],
                              "list_scale": x["list_scale"] / x["steps"]}
            writer.add_scalar("speed/steps_per_s", rate, step)
            writer.add_scalar("speed/loader_wait_share", sum(h.take() for h in halves) / seconds, step)
            writer.add_scalar("train/lr_scale", lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr, step)
            if step % (10 * recipe.log_every) == 0:
                print(json.dumps({"step": step, "nll_token": per_token, "steps_per_s": rate}), flush=True)
            began, logged = time.perf_counter(), step
        if step % recipe.eval_every == 0 or step == recipe.steps:
            evaluate()
            checkpoints.maybe_save(force=True, then=lambda: status(False))
            began, logged = time.perf_counter(), step
            for h in halves:
                h.take()
        else:
            checkpoints.maybe_save(then=lambda: status(False))
    checkpoints.maybe_save(force=True)
    checkpoints.close()
    status(step >= recipe.steps or culled)
    writer.close()
    print(json.dumps({"finished" if step >= recipe.steps or culled else "paused": step, "best": best, "culled": culled,
                      "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--steps", type=int, default=0, help="override the recipe's step count")
    ap.add_argument("--minutes", type=float, default=12.0,
                    help="wall budget of this invocation, prewarm included: then last.pt is saved and the same command "
                         "resumes (a job stays inside the queue's 15 minutes; a long schedule is a chain of them)")
    ap.add_argument("--config", help="JSON overrides of WriterConfig")
    ap.add_argument("--recipe", help="JSON overrides of Recipe")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
