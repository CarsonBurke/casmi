"""Score endpoint assignments and frozen interventions on the same encoded inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_lab
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def predict(net, menu, views, table):
    positions = torch.as_tensor(np.flatnonzero(menu.valid.ravel()), device="cuda")
    widths = torch.bucketize(table.lengths(positions), torch.tensor(base.BUCKETS, device="cuda"))
    counts = widths.bincount(minlength=len(base.BUCKETS)).tolist()
    require(len(counts) == len(base.BUCKETS), "unhandled width")
    out = torch.zeros(6, menu.valid.size, device="cuda")
    for length, batch in zip(base.BUCKETS, positions[widths.argsort()].split(counts), strict=True):
        if not len(batch):
            continue
        for chunk in batch.split(min(2048, 65536 // length)):
            z = net.molecules(table.gather(chunk, length))
            owner = chunk // menu.valid.shape[1]
            total = 0
            for s in views:
                local = reader.Spectrum(*(x.index_select(0, owner) for x in s))
                total = total + torch.stack(net.scores(z, local, controls=True)).squeeze(-1)
            out[:, chunk] = total / len(views)
    return out.cpu().numpy().reshape(6, *menu.valid.shape)


@torch.inference_mode()
def run(pin, recipe=reader):
    root = Path(f"data/tmp/discovery_atom_{recipe.NAME}_20261212")
    spec = atom_lab.binding(recipe, None)
    proof = dict(fit=pin, binding=spec, issuer=digest(__file__))
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec and digest(path) == fit["model"], "wrong fit")
    base.refit_model.configure()
    with usage.Scope() as scope:
        net = recipe.model()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        net.eval().requires_grad_(False).cuda()
        axes = dict(base.menus.products(), w1=base.menus.w1())
        primary, intervention = {}, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
                raw = base.scans.load(source)
                views = emit.encode(net, raw)
                for role in roles:
                    menu = axes[role]
                    require(np.array_equal(menu.owners, raw.owners), "wrong measurement order")
                    require((np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(), "empty measurement")
                    table = reader.Inputs(
                        base.graphs.load(role, base.graphs.PINS[role], menu),
                        reader.bridges.load(role, reader.bridges.PINS[role]),
                    )
                    outputs = predict(net, menu, views, table)
                    del table
                    primary[role] = dict(zip(issue.ARMS, outputs[:3], strict=True))
                    intervention[role] = dict(atom=outputs[3], ion=outputs[4], joint=outputs[5])
                del views
        require(spec == atom_lab.binding(recipe, None) and proof["issuer"] == digest(__file__), "drift")
        main = issue.publish(recipe.NAME, axes, primary, proof)
        print("sealed", main)
        print(
            "controls",
            issue.publish(
                recipe.NAME + "_controls",
                axes,
                intervention,
                dict(proof, main=main, arms=dict(atom="erased", ion="swapped", joint="count")),
            ),
        )
    print(scope.report(), usage.process(), torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    if args.production:
        from scripts.discovery import atom_grounded

        run(args.fit, atom_grounded)
    else:
        run(args.fit)
