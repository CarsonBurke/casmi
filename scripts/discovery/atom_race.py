"""Conditional-choice training with probability-proportional exponential clocks."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def rates(price, valid):
    order = price.masked_fill(~valid, -torch.inf).argsort(descending=True, stable=True)
    rank = order.argsort() + 1
    return rank.float().pow(-0.85).masked_fill(~valid, 0)


def race(weight, target, k=8, *, clocks=None):
    """Return eligible slots and *training-only* logit offsets for each sampled set."""
    if clocks is None:
        clocks = torch.empty_like(weight).exponential_()
    times = (clocks / weight).masked_fill(weight == 0, torch.inf)
    times.scatter_(1, target[:, None], -1.0)
    draws, slots = times.topk(k + 1, largest=False)
    selected = slots[:, :k]
    valid = draws[:, :k].isfinite()
    mask = torch.zeros_like(weight, dtype=torch.bool).scatter_(1, selected, valid)
    threshold = draws[:, k:]
    w = weight.gather(1, selected).masked_fill(~valid, 1.0)
    adjust = -torch.log(-torch.expm1(-threshold * w))
    return mask, torch.zeros_like(weight).scatter_(1, selected, adjust.masked_fill(~valid, 0))


class Race(base.Fit):
    def __init__(self, correct):
        super().__init__()
        self.correct = correct
        self.weights_by_slot = rates(self.price[self.rows], self.valid[self.rows])
        self.offset = torch.zeros_like(self.price)

    def epoch(self, limit=None):
        mask, adj = race(self.weights_by_slot, self.target[self.rows], base.K)
        # The ordinary draw now permutes a complete set with at most K live slots.
        # Validation rows never participate in the update.
        self.valid[self.rows] = mask
        self.offset[self.rows] = adj if self.correct else 0
        return super().epoch(limit)

    def step(self, length):
        self.optimizer.zero_grad(set_to_none=True)
        v = torch.randint(base.quadrature.VIEWS, (base.BATCH,), device="cuda")
        x = self.measurements.get(self.ids, v)
        g = self.graph.gather(self.slots.flatten(), length)
        valid = self.slots >= 0
        adjustment = self.offset.view(-1)[self.slots.clamp_min(0)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            scores = self.net.scores(z, s)
            losses = base.model.objectives(
                self.net,
                z,
                s,
                tuple(t + adjustment for t in scores),
                valid,
                valid[:, 0],
                self.fine[0][self.ids].long(),
                self.fine[1][self.ids],
            )
        (losses * self.weights).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(norm)
        self.totals[6].add_(
            (scores[-1].detach().masked_fill(~valid, -torch.inf).argmax(1) == 0).float().mean()
        )


def binding(arm):
    return dict(base=base.binding(), arm=arm, code=digest(__file__), emitter=digest(emit.__file__))


def train(root, arm, spec):
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Race(correct=arm == "race")
        stats = dict(binding=spec, axis=fit.axis, epochs=[])
        best = math.inf
        for step in range(1, base.EPOCHS + 1):
            result = fit.epoch()
            if step in (1, 2, 4, 6, 8, 12, 16, 20, 24):
                result["val"] = fit.validate()
                loss = result["val"]["values"][-1]
                if loss < best:
                    best = loss
                    stats["selected"] = step
                    torch.save(fit.net.state_dict(), root / "candidate.pt")
                    (root / "candidate.pt").replace(root / "model.pt")
            stats["epochs"].append(result)
            print(json.dumps(result), flush=True)
        require(spec == binding(arm), "training drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    stats.update(scope=scope.report(), process=usage.process(), model=digest(root / "model.pt"))
    with (root / "fit.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    print(digest(root / "fit.json"), stats["selected"], stats["process"])


@torch.inference_mode()
def release(root, arm, spec, pin):
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec and digest(path) == fit["model"], "wrong fit")
    with usage.Scope() as scope:
        net = base.model.AtomIon()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        net.eval().requires_grad_(False).cuda()
        axes = dict(base.menus.products(), w1=base.menus.w1())
        predictions = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
                raw = base.scans.load(source)
                views = emit.encode(net, raw)
                for role in roles:
                    menu = axes[role]
                    require(np.array_equal(menu.owners, raw.owners), "wrong owner")
                    require((np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(), "missing scans")
                    table = base.graphs.load(role, base.graphs.PINS[role], menu)
                    predictions[role] = emit.score(net, table, menu, views, False)
                    del table
                del views
        require(spec == binding(arm), "code drift")
        print(
            "sealed", issue.publish(arm, axes, predictions, dict(fit=pin, model=fit["model"], binding=spec))
        )
    print(scope.report(), usage.process())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("race", "naive"))
    parser.add_argument("--fit")
    args = parser.parse_args()
    base.refit_model.configure()
    root = Path(f"data/tmp/discovery_atom_{args.arm}_20261212")
    spec = binding(args.arm)
    if args.fit:
        release(root, args.arm, spec, args.fit)
    else:
        train(root, args.arm, spec)


if __name__ == "__main__":
    main()
