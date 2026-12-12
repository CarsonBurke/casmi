"""Run pinned graph-reader recipes without modifying prior experiment sources."""

import argparse
import json
import math
import re
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import atom_race
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def binding(recipe, init):
    return dict(
        base=atom_race.binding(recipe.NAME),
        code=digest(__file__),
        init=init,
        modules={m.__name__: digest(m.__file__) for m in (recipe, *recipe.MODULES)},
    )


def train(root, recipe, spec):
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = recipe.make(spec["init"])
        stats = dict(binding=spec, axis=fit.axis, epochs=[])
        best = math.inf
        for step in range(1, getattr(recipe, "EPOCHS", base.EPOCHS) + 1):
            result = fit.epoch()
            if step in getattr(recipe, "CHECKS", (1, 2, 4, 6, 8, 12, 16, 20, 24)):
                result["val"] = fit.validate()
                loss = result["val"]["values"][-1]
                if loss < best:
                    best = loss
                    stats["selected"] = step
                    torch.save(fit.net.state_dict(), root / "candidate.pt")
                    (root / "candidate.pt").replace(root / "model.pt")
            stats["epochs"].append(result)
            print(json.dumps(result), flush=True)
        require(spec == binding(recipe, spec["init"]), "training drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    stats.update(scope=scope.report(), process=usage.process(), model=digest(root / "model.pt"))
    with (root / "fit.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    print(digest(root / "fit.json"), stats["selected"], stats["process"])


@torch.inference_mode()
def release(root, recipe, spec, pin):
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec and digest(path) == fit["model"], "wrong fit")
    with usage.Scope() as scope:
        net = recipe.model()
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
        require(spec == binding(recipe, spec["init"]), "code drift")
        print(
            "sealed",
            issue.publish(recipe.NAME, axes, predictions, dict(fit=pin, model=fit["model"], binding=spec)),
        )
    print(scope.report(), usage.process())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", type=str)
    parser.add_argument("--fit")
    parser.add_argument("--init")
    args = parser.parse_args()
    require(re.fullmatch("[a-z][a-z0-9_]*", args.arm), "invalid arm")
    recipe = import_module("scripts.discovery.atom_" + args.arm)
    require(args.arm == recipe.NAME, "recipe mismatch")
    base.refit_model.configure()
    root = Path(f"data/tmp/discovery_atom_{args.arm}_20261212")
    spec = binding(recipe, args.init)
    if args.fit:
        release(root, recipe, spec, args.fit)
    else:
        train(root, recipe, spec)


if __name__ == "__main__":
    main()
