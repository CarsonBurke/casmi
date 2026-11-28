"""Train matched formula-only priors on signed Writer token representations."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi import receipt, usage
from casmi.aligned.pack import WriterPack
from casmi.aligned.wdata import Shape, bucket_of
from casmi.aligned.writer import teacher_sums
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import compiled, prewarm, use_expandable_segments
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import FitThroughput, training_device
from casmi.training import EMA, Rewind, make_optimizers, set_lr_scale
from scripts.specworld.train_np_denovo import (
    BUCKETS, CLEAN, DOSES, FORMAT, PRIOR_MODULES, ROOT, SEED, Recipe, WriterStep, _parameter_name, open_writer,
)

GRAPH_BUCKETS = tuple(replace(bucket, alone=2 * bucket.queries, queries=0) for bucket in BUCKETS)
PROFILE_STEPS = 128


@njit(cache=True)
def _pack(tokens, starts, ends, template):
    for i in range(len(starts)):
        n = ends[i] - starts[i]
        template[i, :n] = tokens[starts[i]:ends[i]]


class PriorRows:
    """An ordinal projection of formula/spelling rows, with no copied large token store."""

    def __init__(self, token_sources, starts, ends, formulas, source):
        self.tokens = token_sources
        self.starts, self.ends, self.formulas, self.source = starts, ends, formulas, source
        self.lengths = ends - starts
        self.buckets = bucket_of(self.lengths, GRAPH_BUCKETS)
        if (not len(starts) or (self.lengths < 2).any() or (self.buckets >= len(GRAPH_BUCKETS)).any()
                or len(formulas) != len(self.lengths)):
            raise ValueError("signed graph-only roster contains unsupported Writer sequences")
        self.groups = [np.flatnonzero(self.buckets == b) for b in range(len(GRAPH_BUCKETS))]

    @classmethod
    def measured(cls, pack, rows):
        canonical = pack.m_sp[rows]
        return cls((pack.sp_tok,), pack.sp_off[canonical], pack.sp_off[canonical + 1],
                   pack.m_formula[rows], np.zeros(len(rows), np.uint8))

    @classmethod
    def natural(cls, pack, role):
        rows = role.np_prior
        off = role.np_extra_offsets
        n = len(off) - 1
        return cls((pack.prior_tok, role.np_extra_tokens), np.r_[pack.prior_off[rows], off[:-1]],
                   np.r_[pack.prior_off[rows + 1], off[1:]], np.vstack((pack.prior_formula[rows], role.np_extra_formula)),
                   np.r_[np.zeros(len(rows), np.uint8), np.ones(n, np.uint8)])

    def schedule(self, epoch, *, shuffle=True):
        rng = np.random.default_rng([SEED, epoch])
        plan = []
        for b, rows in enumerate(self.groups):
            n = GRAPH_BUCKETS[b].rows
            order = rng.permutation(rows) if shuffle else rows
            plan += [(b, order[i:i + n]) for i in range(0, len(order), n)]
        if shuffle:
            rng.shuffle(plan)
        return plan

    def batch(self, b, rows, shapes, pad):
        buf, views = shapes[b].empty(pad)
        out = views["tokens"][:len(rows)]
        for s, tokens in enumerate(self.tokens):
            select = np.flatnonzero(self.source[rows] == s)
            part = rows[select]
            if len(part):
                # Most batches have one source. The direct path writes into the static buffer.
                target = out if len(select) == len(out) else np.full((len(part), out.shape[1]), pad, np.uint8)
                _pack(tokens, self.starts[part], self.ends[part], target)
                if target is not out:
                    out[select] = target
        views["formula"][:len(rows)] = self.formulas[rows]
        return buf, views


def _split_at(v, pad, skip, take):
    """Mask target positions before skip or after take, retaining the teacher prefix."""
    target = v["target_mask"][:, 1:]
    tokens = v["tokens"][:, 1:]
    real = tokens != pad
    ordinal = np.cumsum(real.ravel()).reshape(real.shape)
    target[:] = real & (ordinal > skip) & (ordinal <= skip + take)


class PriorShape(Shape):
    def layout(self):
        from casmi.batchbuf import layout

        b = self.bucket
        return layout(self.bucket.fields(self.config) | {"target_mask": (np.bool_, (b.rows, b.length))})


def _objective(writer):
    def loss(v):
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            logits = writer.prior_logits(v["tokens"][:, :-1], v["formula"])
        targets = v["tokens"][:, 1:].long().masked_fill(~v["target_mask"][:, 1:], writer.config.pad)
        return teacher_sums(logits, targets, writer.config.pad).sum(0)

    return loss


def train(args, scope):
    from scripts.specworld.np_denovo_roles import open_roles

    writer_roles = CLEAN / "roles-fit"
    admitted = open_roles(args.roles, writer_roles=writer_roles)
    pack = WriterPack(writer_roles / "pack")
    device = training_device()
    writer, clean_checkpoint = open_writer(pack, device)
    train = PriorRows.natural(pack, admitted) if args.population == "np" else PriorRows.measured(pack, admitted.measured_fit)
    held = PriorRows.measured(pack, admitted.measured_selection)
    binding = {"format": FORMAT, "phase": "prior", "population": args.population, "seed": SEED,
               "clean_writer": clean_checkpoint, "vocab": pack.vocab.tokens,
               "roles": receipt.file_digest(args.roles / "roles.json")}
    recipe = Recipe(lr=3e-4, muon_lr=.003, warmup=240, ema_steps=500)
    model_params = {}
    for name, param in writer.named_parameters():
        param.requires_grad_(_parameter_name(name) in PRIOR_MODULES)
        if param.requires_grad:
            model_params[name] = param
            param.grad = torch.zeros_like(param)
    params = list(model_params.values())
    opts = make_optimizers(writer, [p for p in writer.hidden_matrices() if p.requires_grad], recipe)
    ema = EMA(params, 1 - 1 / recipe.ema_steps)
    last = args.out / "last.pt"
    epoch, cursor, within, dose, steps, visits = 0, 0, 0, 0, 0, 0
    if last.exists():
        if args.profile:
            raise ValueError("a prior profile needs a fresh output directory")
        state = torch.load(last, map_location=device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("graph-only resume binding changed")
        writer.load_state_dict(state["trained"], strict=False)
        for opt, saved in zip(opts, state["optimizer"], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(state["ema"])
        epoch, cursor, within, dose, steps, visits = state["position"]
        del state
    pad = pack.vocab.pad
    pool = torch.cuda.graph_pool_handle()
    shapes = [PriorShape(b, writer.config) for b in GRAPH_BUCKETS]
    objective = compiled(_objective(writer), variants=2 * len(shapes), dynamic=False)
    updates = [WriterStep(writer, objective, shape, device, lambda: pool, opts, ema) for shape in shapes]
    readers = [WriterStep(writer, objective, shape, device, lambda: pool) for shape in shapes]

    def examples(source, epoch, shuffle):
        for b, rows in source.schedule(epoch, shuffle=shuffle):
            buf, view = source.batch(b, rows, shapes, pad)
            view["target_mask"][:] = view["tokens"] != pad
            yield b, torch.from_numpy(buf)

    warm = {}
    for b, buf in examples(train, epoch, True):
        warm.setdefault(b, buf)
        if len(warm) == sum(bool(len(group)) for group in train.groups):
            break
    rewind = Rewind(params, opts, [ema])
    prewarm([(updates[b], buf) for b, buf in sorted(warm.items())])
    rewind.restore()
    del rewind
    freeze = list(examples(held, 0, False))
    with torch.no_grad():
        first = dict(reversed(freeze))
        prewarm([(readers[b], buf) for b, buf in sorted(first.items())])

    def save(dose_complete):
        state = {"binding": binding, "trained": model_params, "optimizer": [o.state_dict() for o in opts],
                 "ema": ema.state_dict(), "position": [epoch, cursor, within, dose, steps, visits]}
        if dose_complete:
            for node in readers:
                node.totals.zero_()
            with ema.applied(), torch.no_grad():
                for b, buf in freeze:
                    readers[b](buf)
                nll, count = torch.stack([node.totals for node in readers]).sum(0).cpu().tolist()
                payload = binding | {"trained": model_params, "dose_complete": True, "tokens": dose,
                                     "steps": steps, "visits": visits, "held_nll_per_token": nll / count}
                save_atomic(payload, args.out / f"dose-{dose}.pt")
        save_atomic(state, last)

    maximum = args.through
    deadline = time.monotonic() + args.minutes * 60
    step_limit = PROFILE_STEPS if args.profile else math.inf
    with FitThroughput() as timing:
        while dose < maximum and steps < step_limit and time.monotonic() < deadline:
            wall = time.perf_counter()
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            before = steps
            plan = train.schedule(epoch)
            threshold = next(d for d in DOSES if dose < d)
            while cursor < len(plan) and dose < threshold and steps < step_limit and time.monotonic() < deadline:
                b, rows = plan[cursor]
                available = int(train.lengths[rows].sum()) - len(rows)
                take = min(available - within, threshold - dose)
                buf, view = train.batch(b, rows, shapes, pad)
                if within or take < available:
                    _split_at(view, pad, within, take)
                else:
                    view["target_mask"][:] = view["tokens"] != pad
                set_lr_scale(opts, min(1., (steps + 1) / recipe.warmup))
                updates[b](torch.from_numpy(buf).pin_memory())
                within += take
                steps += 1
                dose += take
                if within == available:
                    cursor += 1
                    visits += len(rows)
                    within = 0
            end.record()
            end.synchronize()
            timing.record_interval(wall, begin, end, steps - before)
            if cursor == len(plan):
                cursor = 0
                epoch += 1
            if not args.profile:
                save(dose == threshold)
        torch.cuda.synchronize()
        profile = timing.report(visits, len(train.lengths))
    checkpoints = {str(d): receipt.file_digest(args.out / f"dose-{d}.pt") for d in DOSES if d <= dose}
    report = binding | {"tokens": dose, "steps": steps, "visits": visits, "performance": profile,
                        "scope": scope.report(), "dose_complete": dose >= maximum, "checkpoints": checkpoints,
                        "profile": args.profile}
    receipt.write(args.out / "prior.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population", choices=("np", "measured"))
    parser.add_argument("--roles", type=Path, default=ROOT / "roles")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=DOSES, default=DOSES[-1])
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or args.minutes <= 0:
        parser.error("requires an admitted mlq GPU scope")
    args.roles, args.out = map(check_unsealed, (args.roles, args.out))
    use_expandable_segments()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lease").open("a") as lease, usage.Scope(whole=True) as scope:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, scope)


if __name__ == "__main__":
    main()
