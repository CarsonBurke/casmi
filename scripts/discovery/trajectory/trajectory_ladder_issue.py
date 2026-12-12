"""Issue native, internal-transition and orientation-disrupted physical retrieval."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from casmi.inverse import cleavage_features
from casmi.inverse import trajectory_ladder_pack as pack
from scripts.discovery import (
    adaptive_issue,
    catalogue_trial,
    event_fit,
    join_issue,
    rel_ions,
    rel_reader_data,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery import (
    trajectory_ladder_fit as trainer,
)
from scripts.discovery import (
    trajectory_ladder_inputs as inputs,
)
from scripts.discovery import (
    trajectory_ladder_plan as schedule,
)
from scripts.discovery.refit_model_data import require

ROOT = inputs.ROOT
ISSUE = ROOT / "issue"
PLAN = "eb649b37012c1c5b203316a70355c777697437e84076ce96db341e04b4e20f2c"
NAMES = ("direct", "ladder", "reversed")


def binding(fit, bank, layout):
    prior = join_issue.control(bank, layout)
    return dict(
        prior,
        fit=fit,
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), prior["shape"][1]],
        issuer=data.digest(__file__),
        trainer=data.digest(trainer.__file__),
        pack=data.digest(pack.__file__),
        trial=data.digest(catalogue_trial.__file__),
        projection=schedule.PIN,
        schedule=PLAN,
        model_code=data.digest(trainer.model.__file__),
        transition_code=data.digest(inputs.__file__),
        physical_inputs=inputs.binding("receiver"),
    )


def load(plan, pin):
    require(plan.sha256 == data.PLAN, "changed role authority")
    return event_fit.models(trainer, pin)


def delta(models, physical, ions):
    """One application to a batch of whole, independent physical positions."""
    b = physical.batch
    # The likelihood uses candidate-local peak indices. The observation
    # gather instead addresses the corresponding physical owners so no
    # [slot,96,16] matrix is repeated across the many formula competitors.
    by_owner = b._replace(candidate=physical.owner[b.candidate])
    sides = cleavage_features.sides(b)
    marks = cleavage_features.marks(by_owner, ions, 1)
    count = ions[physical.owner, 0, 9]
    args = b, sides, marks, count, 1, ions.size(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        direct = models["direct"](*args, None)
        aligned = models["ladder"](*args, physical.moments)
        broken = models["ladder"](*args, physical.moments, reverse=True)
    return torch.cat((direct, aligned, broken), -1).T


@torch.no_grad()
def sweep(models, ions, storage, store, order, active, cap, *, profile):
    """A single graph replay per balanced block, addressed by native output offsets."""
    n = store.n
    out = torch.full((len(NAMES), n + 1), torch.nan, device="cuda")
    take = rel_reader_data.upload(order)
    live = rel_reader_data.upload(active)
    ids, mask = take[0].clone(), live[0].clone()
    bad = torch.zeros((), device="cuda", dtype=torch.bool)
    stamp = perf_counter()
    first = store.batch(ids, mask, cap)
    pack.check(storage, order[0], active[0], store.block, first)
    if profile:
        last = store.batch(take[-1], live[-1], cap)
        pack.check(storage, order[-1], active[-1], store.block, last)
    check_s = perf_counter() - stamp

    def step():
        batch = store.batch(ids, mask, cap)
        bad.logical_or_(batch.batch.overflow)
        out.index_copy_(1, batch.output, delta(models, batch, ions))

    steps = min(len(take), 256) if profile else len(take)
    timing = []
    start = perf_counter()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i in range(steps):
            if i == 0 or i == 8:
                timing.append(torch.cuda.Event(enable_timing=True))
                timing[-1].record()
            ids.copy_(take[i])
            mask.copy_(live[i])
            if i < 4:
                step()
                continue
            if i == 4:
                with torch.cuda.graph(graph, stream=stream):
                    step()
            graph.replay()
        timing.append(torch.cuda.Event(enable_timing=True))
        timing[-1].record()
    torch.cuda.current_stream().wait_stream(stream)
    require(not bad.item(), "ragged physical overflow")
    checks = timing[0].elapsed_time(timing[1]) * 1e-3
    warm = timing[1].elapsed_time(timing[2]) * 1e-3
    total = perf_counter() - start
    if profile:
        for sample in (first, last):
            require(torch.isfinite(delta(models, sample, ions)).all().item(), "invalid real physical profile")
    return out[:, :n], dict(
        check_s=check_s,
        steps=steps,
        expected=len(order),
        total_s=total,
        capture_s=checks,
        warm_s=warm,
        forecast_s=checks + warm * (len(order) - 8) / (steps - 8),
    )


class Trial(catalogue_trial.Trial):
    @torch.inference_mode()
    def score(self, models, pairs, bank, layout, *, profile):
        start = perf_counter()
        observations = rel_ions.load_receiver()
        require(
            tuple(models) == trainer.ARMS
            and observations.sha256 == rel_ions.RECEIVER
            and np.array_equal(observations.owners, bank.owners)
            and data.sha(pairs) == rel_ions.EXPOSURE["receiver"],
            "different observations or weights",
        )
        fields, _ = inputs.load("receiver", schedule.PIN)
        order, active, cap = schedule.load(PLAN)
        storage = pack.Store(fields, schedule.BLOCK)
        require(storage.n == layout.scores[-1], "different candidate support")
        x = rel_reader_data.upload(observations.values)
        prior, proof = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
        require(proof == join_issue.control(bank, layout), "wrong native comparison")
        offset = rel_reader_data.upload(prior[proof["arms"].index("structure")])
        upload = perf_counter() - start
        changes, perf = sweep(models, x, fields, storage, order, active, cap, profile=profile)
        stats = dict(upload_s=upload, **perf)
        if profile:
            return None, stats
        z = (changes + offset[None]).contiguous()
        valid = torch.stack([t.isfinite().all() for t in z.split(1 << 22, 1)]).all()
        require(valid.item(), "unscored or invalid physical observation")
        return z, stats


TRIAL = Trial(ISSUE, NAMES, 1024)


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
