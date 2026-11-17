"""Train the writer (`casmi.aligned.writer`); invoke through an mlq GPU allocation.

    python -m casmi.aligned.wtrain --out runs/aligned/NAME [--steps N] [--pack data/aligned/wpack] [--config JSON]

A step is one batch of one length bucket (`casmi.aligned.wdata`): queries with spectra, prior structures with
synthesised spectra (under `--recipe '{"synth": STORE}'`, `casmi.aligned.synth`) and prior structures with their
formula alone, one decoder pass over all. The loss is the sum of the groups' mean next-token negative log
likelihoods. Each bucket's step is one CUDA graph (bf16, compiled); the graphs share a pool.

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
from casmi.aligned.wdata import BUCKETS, SYNTH_BUCKETS, Batches, Bucket, Shape, query_batches, train_role_only
from casmi.aligned.writer import EVIDENCE, Writer, WriterConfig, teacher_sums
from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, prewarm, use_expandable_segments
from casmi.training import EMA, Waited, lr_at, make_optimizers, set_lr_scale


@dataclass
class Recipe:
    steps: int = 3_000  # with prewarm and reads, under the queue's 15 minutes a job; a longer run is resumed slices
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
    cull_warmup: int = 4  # development reads before patience starts
    cull_patience: int = 4
    cull_min_delta: float = 0.05  # nats per structure


GROUPS = ("queries", "synth", "formula_only")


def group_losses(sums: torch.Tensor, bucket: Bucket) -> torch.Tensor:
    """(3, 2): summed negative log likelihood and target count of each of `GROUPS`' rows."""
    q, e = bucket.queries, bucket.evidence
    return torch.stack([sums[:q].sum(0), sums[q:e].sum(0), sums[e:].sum(0)])


class TrainStep(GraphedStep):
    def __init__(self, model: Writer, forward, opts, ema: EMA, shape: Shape, totals: torch.Tensor, pool):
        super().__init__(StaticBatch(shape, totals.device), warmup=2, pool=pool)
        self.model, self.forward, self.opts, self.ema, self.totals = model, forward, opts, ema, totals
        self.bucket = shape.bucket

    def _body(self) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        v = self.batch.views
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.forward(v["tokens"][:, :-1], v["formula"], {k: v[k] for k in EVIDENCE})
        groups = group_losses(teacher_sums(logits, v["tokens"][:, 1:].long(), self.model.config.pad), self.bucket)
        (groups[:, 0] / groups[:, 1].clamp(min=1)).sum().backward()  # a group the bucket has no rows of adds 0
        for opt in self.opts:
            opt.step()
        self.ema.update()
        self.totals.add_(groups.detach())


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
                              "sources": 2 if recipe.synth else 1}
                             | (json.loads(args.config) if args.config else {})))
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = Writer(config, vocab).to(device)
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    ema = EMA(list(model.parameters()), 1 - 1 / recipe.ema_steps)
    cull = AutoCullHook({"nll": MetricSpec("min", recipe.cull_min_delta)}, warmup_evaluations=recipe.cull_warmup,
                        patience_evaluations=recipe.cull_patience)
    step, best, culled = 0, math.inf, False
    last = out / "last.pt"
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
    train = [TrainStep(model, forward, opts, ema, s, totals, lambda: handle) for s in shapes]
    reads = [ReadStep(model, forward, Shape(b, config), device, lambda: handle) for b in BUCKETS]
    ranking = S1Read(ListReader(model, device, lambda: handle), pack, config)

    s1 = pack.queries.filter(set="s1")
    dev = query_batches(pack, config, [np.asarray(x) for x in s1["spectra"].to_list()], s1["mol"].to_numpy())
    dev_e180 = (s1["pool"] == "e180").to_numpy()

    loader = torch.utils.data.DataLoader(Batches(args.pack, config, buckets, step, Path(recipe.synth) if recipe.synth else None),
                                         batch_size=None,
                                         num_workers=recipe.workers, prefetch_factor=8, pin_memory=True,
                                         multiprocessing_context="forkserver", persistent_workers=True)
    batches = Waited(loader)
    stream = iter(batches)
    # Every graph warms before any captures (`cuda_graph.prewarm`): hold batches until each bucket has one.
    held: list[tuple[int, torch.Tensor]] = []
    while len({b for b, _ in held}) < len(shapes):
        held.append(next(stream))
    first = {b: buf for b, buf in reversed(held)}
    set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
    warm = prewarm([(train[b], first[b]) for b in sorted(first)])
    step += sum(t.warmup for t in train)
    warm += prewarm([(reads[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(dev)}.items()])
    warm += prewarm(ranking.warm())
    print(json.dumps({"prewarm_s": warm, "held_batches": len(held)}), flush=True)
    totals.zero_()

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
        if rec["nll"] < best:
            best = rec["nll"]
            with ema.applied():
                save_atomic({"model": model.state_dict(), "config": asdict(config), "vocab": vocab.tokens, "step": step,
                             "dev": rec}, out / "best.pt")
        culled = cull(nll=rec["nll"]).should_cull
        rec |= {"best": best, "culled": culled, "read_s": time.perf_counter() - t}
        with (out / "dev.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def status(done: bool) -> None:
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps({"step": step, "steps": recipe.steps, "best": best, "culled": culled, "done": done}) + "\n")
        tmp.replace(out / "status.json")

    began, logged = time.perf_counter(), step
    pending = iter([x for x in held if x[1] is not first[x[0]]])  # the warm-up calls were those batches' steps
    while step < recipe.steps and not culled and time.monotonic() < deadline:
        b, buf = next(pending, None) or next(stream)
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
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
            writer.add_scalar("speed/steps_per_s", rate, step)
            writer.add_scalar("speed/loader_wait_share", batches.take() / seconds, step)
            writer.add_scalar("train/lr_scale", lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr, step)
            if step % (10 * recipe.log_every) == 0:
                print(json.dumps({"step": step, "nll_token": per_token, "steps_per_s": rate}), flush=True)
            began, logged = time.perf_counter(), step
        if step % recipe.eval_every == 0 or step == recipe.steps:
            evaluate()
            checkpoints.maybe_save(force=True, then=lambda: status(False))
            began, logged = time.perf_counter(), step
            batches.take()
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
