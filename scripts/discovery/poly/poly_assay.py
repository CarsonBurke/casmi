"""Authenticated intervention tapes from the FIT-only fragmentation reader."""

import sys

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_posterior as recipe
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

pack = recipe.poly_pack
source = pack.extract.source
io = source.archive
ROOT = source.directory(recipe)
names = ("chemistry", "aggregate", "aggregate_local", "local", "chemistry_aggregate", "complete", "detector")


def binding(pin):
    return dict(spec=source.binding(recipe, pin), code=digest(__file__), features=pack.PIN, names=list(names))


@torch.inference_mode()
def run(pin):
    recipe.base.refit_model.configure()
    proof = binding(pin)
    doc = read_receipt(ROOT / "fit.json", pin)
    model = ROOT / "model.pt"
    require(
        doc["binding"] == proof["spec"]["spec"]
        and doc["axis"]["features"] == pack.PIN
        and doc["model"] == digest(model),
        "source mismatch",
    )
    with usage.Scope() as scope:
        net = recipe.model()
        net.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False).cuda()
        records = pack.inputs()
        arrays, panels = {}, {}
        for role, scans, table, pos, anchor in pack.extract.sig.poly_issue.panels():
            del scans
            panels[role] = source.panel_identity(pos, anchor)
            dataset = pack.Pack(role, records, table, pos)
            widths = torch.tensor(recipe.Fit.widths, device="cuda")
            bucket = torch.bucketize(dataset.width, widths)
            groups = bucket.argsort().split(bucket.bincount(minlength=len(widths)).tolist())
            out = torch.empty((len(names), *pos.shape), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for width, group in zip(recipe.Fit.widths, groups, strict=True):
                    for idx in group.split(6144 // width):
                        if len(idx):
                            z = net(*dataset.gather(idx, width))
                            out[:, idx] = recipe.poly_reader.updates(z).reshape(len(names), -1, 15)
            arrays[role] = out.masked_fill(dataset.positions[None] < 0, 0).cpu().numpy()
            require(np.isfinite(arrays[role]).all(), "invalid grade")
            del dataset, table
    require(proof == binding(pin) and set(arrays) == set(source.PANELS), "drift")
    io.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        panels=panels,
        sha256=io.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    run(sys.argv[1])
