"""Matched training and sealed release for graph transfer interventions."""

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


class Uniform(base.Fit):
    def __init__(self):
        super().__init__()
        self.groups.zero_()

    def epoch(self, limit=None):
        self.price.uniform_()
        return super().epoch(limit)


def binding(arm):
    return dict(base=base.binding(), arm=arm, code=digest(__file__), emitter=digest(emit.__file__))


def train(root, arm, spec):
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Uniform()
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
    parser.add_argument("arm", choices=("uniform",))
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
