"""FIT-only matched races. Only the rate table differs between the two arms."""

import argparse
import json
from functools import partial
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_dynamic_grade as grade
from scripts.discovery import atom_horizon as horizon
from scripts.discovery import opponent_nominate as queue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

issue, source = grade.issue, grade.source
base, twin = horizon.base, horizon.twin
PIN = "fef52ddebb0b985b90d4c42c195114a12dd0a80c421251cd5d991b3a945a7ecc"
ARMS = ("balanced", "rank")


def rates(valid, nominees, arm):
    require(arm in ARMS, "unknown rate policy")
    rank = torch.arange(1, valid.shape[1] + 1, dtype=torch.float32, device=valid.device)
    weights = rank.pow(-0.85)[None] * valid
    if arm == "balanced":
        live = nominees != queue.PAD
        premium = weights.new_tensor([0.95, 0.75, 0.55, 0.35])
        weights.scatter_add_(1, nominees.long().masked_fill(~live, 0), live * premium)
        weights[:, 0].add_(live[:, 0] * 1.5)
    return weights


class Reader(twin.Reader):
    def molecules(self, g):
        # DB128 validation has physical inputs only. As in training, omit all incumbent prices.
        if len(g) == 3:
            g = g, torch.zeros(len(g[1]), device=g[1].device)
        return super().molecules(g)


def model():
    return Reader(twin.nested.Network(twin.acquisition.FEATURES))


class Fit(base.Fit):
    # Borrow only the bounded training step and clock schedule. The roster, views,
    # validation and all graph stores come exclusively from the independent fit.
    step = horizon.Fit.step
    epoch = horizon.supply.Supply.epoch

    def __init__(self, arm):
        super().__init__()
        q = queue.load(PIN, self.axis)
        queue.check(q, (self.valid & (self.groups == self.groups[:, :1])).cpu().numpy())
        self.weights_by_slot = rates(self.valid, torch.as_tensor(q, device="cuda"), arm)
        self.offset = torch.zeros_like(self.price)
        require(len(self.rows) == 61952 and len(self.val) == 4008 and self.width == 128, "changed fit")
        self.stream = torch.cuda.Stream()
        self.graph = twin.mixed.events.segment.inputs(self.graph, "fit")
        self.measurements = twin.acquisition.Crop(self.measurements)
        net = model().cuda()
        net.background.copy_(self.net.background)
        self.net = net
        self.optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.rate, betas=(0.9, 0.95), weight_decay=0.025, fused=True, capturable=True
        )
        self.weights = torch.tensor([0.25, 0.8, 1.0, 0.5, 1.0], device="cuda")
        self.rates.mul_(0.75)
        self.axis.update(
            arm=arm,
            queue=PIN,
            train=len(self.rows),
            val=len(self.val),
            parameters=sum(p.numel() for p in net.parameters()),
        )


def make(arm, pin):
    require(pin is None, "independent training")
    return Fit(arm)


def recipe(arm):
    require(arm in ARMS, "unknown recipe")
    return SimpleNamespace(
        NAME=f"opponent_{arm}",
        __name__="scripts.discovery.opponent_race",
        __file__=__file__,
        MODULES=(twin, *twin.MODULES, horizon, horizon.supply, queue, queue.data),
        EPOCHS=24,
        CHECKS=tuple(range(1, 25)),
        model=model,
        make=partial(make, arm),
        acquisition=twin.acquisition,
        observe=twin.observe,
        updates=twin.updates,
        UPDATES=twin.UPDATES,
    )


def evaluate(spec, pin):
    contest = grade.contest
    modules = (
        __file__,
        grade.__file__,
        grade.grade.__file__,
        contest.__file__,
        contest.grade.__file__,
        contest.common.__file__,
        contest.local.__file__,
    )
    code = list(map(digest, modules))
    root = source.directory(spec)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = read_receipt(root / "issue.json", pin)
        for tape in vars(issue.archive.load(root / "prices.npz", doc["sha256"])).values():
            full, major, delta, match, _, context, _ = tape
            require(
                np.max(np.abs(delta - (full - major))) < 5e-5
                and np.max(np.abs(delta - (match + context))) < 5e-5,
                "broken nested contrast",
            )
        reports = grade.run(spec, pin)
    require(code == list(map(digest, modules)), "grade drift")
    issue.archive.publish(
        root / "grade.json",
        scope,
        pin=pin,
        arm=spec.NAME,
        code=code,
        semantics=dict(zip(source.names(spec), spec.UPDATES, strict=True)),
        reports=reports,
        allow_evaluation=False,
        deployment_only=False,
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile", "train", "issue", "grade"))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("pin", nargs="?")
    args = parser.parse_args()
    require((args.pin is not None) == (args.action in ("issue", "grade")), "issue/grade require input pin")
    spec = recipe(args.arm)
    if args.action == "grade":
        return evaluate(spec, args.pin)
    if args.action == "issue":
        with usage.Scope() as scope:
            return issue.run(spec, args.pin, scope)
    base.refit_model.configure()
    if args.action == "train":
        return source.atom_lab.train(source.directory(spec), spec, source.atom_lab.binding(spec, None))
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = spec.make(None)
        result = fit.epoch(96)
        result["val"] = fit.validate(64)
    print(
        json.dumps(
            dict(
                result=result,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )


if __name__ == "__main__":
    main()
