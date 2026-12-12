"""Cross training and inference graph laws on identical exposed molecules."""

import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_cluster as recipe
from scripts.discovery import poly_issue as emit
from scripts.discovery import poly_signatures as sig
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

source = emit.source
io = emit.io
ROOT = source.directory(recipe)
ORIGINAL = "0e79afb6631e4965387aabc31161cd2932056b7dba386222c2a4c21278f78488"
NAMES = ("fine", "nominal", "joint", "none", "original_exact", "cluster_trees", "original_trees")


def binding(pin):
    return dict(
        spec=source.binding(recipe, pin),
        code=digest(__file__),
        old=ORIGINAL,
        source=digest(emit.__file__),
        signatures=digest(sig.__file__),
        programs=recipe.cluster_table.PIN,
        kernel=digest(recipe.cluster_cuda.SOURCE),
        common=digest(recipe.poly.poly_cuda.SOURCE),
        controls=list(NAMES),
    )


def models(pin):
    proof = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(
        fit["binding"] == proof["spec"]["spec"]
        and all(fit["axis"][k] == proof[k] for k in ("kernel", "programs", "common"))
        and digest(path) == fit["model"],
        "wrong fit",
    )
    new = recipe.model()
    new.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    tree = sig.atom_isotope.model()
    tree.load_state_dict(new.state_dict())
    old = recipe.model()
    old.load_state_dict(sig.load(sig.atom_isotope).state_dict())
    return tuple(n.eval().requires_grad_(False).cuda() for n in (new, tree, old))


def select(g, idx):
    return type(g)(*(x[idx] for x in g))


def compute(nets, graphs, edges, schedule, trees, obs):
    new, tree, old = nets
    x, y = graphs
    idx = recipe.poly.emitter.bins(obs.mz)
    params = new.parameters_for(x, obs, edges)
    ll = new.spectrum(x, obs, schedule, params).gather(2, idx).log().mean(2)
    none = new.spectrum(x, obs, schedule, params, "none").gather(2, idx).log().mean((1, 2))
    swapped = (
        old.spectrum(y, obs, schedule, old.parameters_for(y, obs, edges)).gather(2, idx).log().mean((1, 2))
    )
    mixture = torch.stack(
        [tree.spectrum(x, obs, t, tree.parameters_for(x, obs, t)).gather(2, idx) for t in trees]
    ).mean(0)
    return 8 * torch.stack((ll[:, 1], ll[:, 0], ll.mean(1), none, swapped, mixture.log().mean((1, 2))))


def predict(nets, role, scans, graph, positions, baseline, profile):
    table = recipe.cluster_table.Table(role, graph)
    skip = np.isin(positions, table.skip).any(1)
    require(len(table.skip) == skip.sum(), "exception count")
    pos = torch.as_tensor(positions, device="cuda")
    live = torch.where(((pos >= 0) & ~torch.as_tensor(skip, device="cuda")[:, None]).flatten())[0]
    ns = scans.offset.diff()
    lengths = table.lengths(pos.flatten()[live])
    trees = recipe.poly.poly_tree.load(role)
    widths = recipe.Fit.widths
    bucket = torch.bucketize(lengths, torch.tensor(widths, device="cuda"))
    groups = live[bucket.argsort()].split(bucket.bincount(minlength=len(widths)).tolist())
    out = torch.zeros((7, pos.numel()), device="cuda")
    axis = torch.arange(int(ns.max()), device="cuda")
    for width, ids in zip(widths, groups, strict=True):
        if not len(ids):
            continue
        if profile:
            ids = ids[:128]
        for group in ids.split(49152 // width):
            slots = pos.flatten()[group]
            keys = group // pos.size(1)
            g = table.gather(slots, width)
            graphs = nets[0].encode(g), nets[2].encode(g)
            schedules = [trees.gather(slots, width, i) for i in range(4)]
            row, offset = torch.nonzero(axis[None] < ns[keys, None], as_tuple=True)
            obs = scans.offset[keys[row]] + offset
            chunk = min(256, 8192 // width)
            parts = []
            for rows, idx in zip(row.split(chunk), obs.split(chunk), strict=True):
                data = [select(x, rows) for x in graphs]
                views = [select(t, rows) for t in schedules]
                parts.append(
                    compute(
                        nets,
                        data,
                        select(g, rows),
                        table.schedule(slots[rows], width),
                        views,
                        scans.observation(idx),
                    )
                )
            scores = torch.cat(parts, 1)
            tmp = scores.new_zeros((6, len(group), len(axis)))
            tmp[:, row, offset] = scores
            out[:6, group] = tmp.sum(2) / ns[keys]
    z = out.reshape(7, *pos.shape).cpu().numpy()
    z[-1] = baseline
    z[:, skip] = 0
    require(np.isfinite(z).all() and not z[:, positions < 0].any(), "wrong scores")
    return z, np.flatnonzero(skip).tolist()


@torch.inference_mode()
def run(pin, profile):
    recipe.base.refit_model.configure()
    proof = binding(pin)
    old = source.directory(sig.atom_isotope)
    prior = read_receipt(old / "issue.json", ORIGINAL)
    prices = vars(io.load(old / "prices.npz", prior["sha256"]))
    with usage.Scope() as scope:
        nets = models(pin)
        arrays, panels, excluded = {}, {}, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for role, scans, graph, pos, anchor in emit.panels():
                panels[role] = source.panel_identity(pos, anchor)
                require(panels[role] == prior["panels"][role], "wrong positions")
                start = perf_counter()
                arrays[role], excluded[role] = predict(
                    nets, role, scans, graph, pos, prices[role][2], profile
                )
                print(
                    role,
                    excluded[role],
                    perf_counter() - start,
                    torch.cuda.max_memory_reserved() / 2**30,
                    flush=True,
                )
                del graph, scans
    require(binding(pin) == proof and set(arrays) == set(source.PANELS), "source drift")
    if profile:
        print(scope.report(), usage.process())
        return
    io.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        panels=panels,
        excluded=excluded,
        sha256=io.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    require(sys.argv[1] in ("profile", "issue"), "mode")
    run(sys.argv[2], sys.argv[1] == "profile")
