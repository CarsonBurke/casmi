"""Integrate spanning-tree and charge variation before scoring real ions."""

import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as source
from scripts.discovery import atom_isotope as recipe
from scripts.discovery import poly_issue, poly_tree_build
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = source.directory(recipe)
base = recipe.base
literal = source.literal
io = source.archive
MODES = ("joint", "none", "reverse", "neutral", "uniform")
UPDATES = ("fine", "nominal", "joint", "none", "reverse", "neutral", "uniform")


def binding(pin):
    return dict(
        spec=source.binding(recipe, pin),
        code=digest(__file__),
        tree=recipe.poly_tree.PIN,
        kernel=digest(recipe.poly_cuda.SOURCE),
        stack=digest(recipe.emitter.poly_stack.SOURCE),
        controls=list(UPDATES),
        transfer=digest(recipe.poly_transfer.SOURCE),
        engine=digest(poly_issue.__file__),
        axes=poly_tree_build.ISSUE,
    )


def score(net, graph, trees, obs):
    target = recipe.emitter.bins(obs.mz)
    views = []
    for tree in trees:
        params = net.parameters_for(graph, obs, tree)
        views.append(
            torch.stack([net.spectrum(graph, obs, tree, params, mode).gather(2, target) for mode in MODES])
        )
    # Integrate latent alternatives, never take the best for a known measurement.
    scores = torch.stack(views).mean(0).log().mean(-1)
    nominal, fine = scores[0].unbind(-1)
    return 8 * torch.stack((fine, nominal, *scores.mean(-1).unbind(0)))


def held(net, profile):
    # Reuse FIT data alignment, gather first acquisition and first tree.
    f = recipe.Fit.__new__(recipe.Fit)
    f.load()
    widths = torch.tensor(f.widths, device="cuda")
    idx = torch.bucketize(f.graph.lengths(f.address[f.val]), widths)
    groups = f.val[idx.argsort()].split(idx.bincount(minlength=len(widths)).tolist())
    totals = torch.zeros(len(MODES), 2, device="cuda")
    n = 0
    for width, group in zip(f.widths, groups, strict=True):
        for ids in group[: 96 if profile else None].split(8192 // width):
            if not len(ids):
                continue
            obs = f.scans.observation(f.scans.offset[ids])
            pos = f.address[ids]
            g = net.encode(f.graph.gather(pos, width))
            t = f.tree.gather(pos, width, 0)
            y = recipe.emitter.bins(obs.mz)
            params = net.parameters_for(g, obs, t)
            for i, mode in enumerate(MODES):
                totals[i] -= net.spectrum(g, obs, t, params, mode).gather(2, y).log().mean(2).sum(0)
            n += len(ids)
    return dict(zip(MODES, (totals / n).tolist(), strict=True))


def predict(role, net, scans, table, positions, profile):
    store = recipe.poly_tree.load(role)
    pos = torch.tensor(positions, device="cuda")
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(
        torch.equal(lengths > 0, pos >= 0) and torch.equal(lengths.flatten(), store.lengths(pos.flatten())),
        "length mismatch",
    )
    # Encode each structure once per occurrence, reuse for its complete acquisition series.
    ns = scans.offset.diff()
    flat = torch.nonzero((pos >= 0).flatten()).flatten()
    owner = flat // pos.size(1)
    require(bool((ns[owner] > 0).all()), "missing acquisitions")
    widths = (*base.BUCKETS, 128)
    bucket = torch.bucketize(lengths.flatten()[flat], torch.tensor(widths, device="cuda"))
    groups = flat[bucket.argsort()].split(bucket.bincount(minlength=len(widths)).tolist())
    out = torch.zeros((len(UPDATES), pos.numel()), device="cuda")
    order = torch.arange(int(ns.max()), device="cuda")
    for width, group in zip(widths, groups, strict=True):
        if not len(group):
            continue
        if profile:
            group = group[:128]
        slot = pos.flatten()[group]
        keys = group // pos.size(1)
        row, offset = torch.nonzero(order[None] < ns[keys, None], as_tuple=True)
        idx = scans.offset[keys[row]] + offset
        grids = [store.gather(slot, width, i) for i in range(4)]
        structures = []
        for part in slot.split(65536 // width):
            structures.append(net.encode(table.gather(part, width)))
        graph = recipe.emitter.Graph(*(torch.cat(rows) for rows in zip(*structures, strict=True)))
        chunk = min(256, 8192 // width)
        staging = []
        for ids, scan in zip(row.split(chunk), idx.split(chunk), strict=True):
            local = type(graph)(*(x[ids] for x in graph))
            trees = [type(t)(*(x[ids] for x in t)) for t in grids]
            staging.append(score(net, local, trees, scans.observation(scan)))
        points = torch.cat(staging, 1)
        sums = points.new_zeros((len(points), len(group), len(order)))
        sums[:, row, offset] = points
        out[:, group] = sums.sum(2) / ns[keys]
    values = out.view(len(out), *positions.shape).cpu().numpy()
    require(np.isfinite(values).all() and not values[:, positions < 0].any(), "invalid likelihoods")
    return values


@torch.inference_mode()
def run(pin, profile):
    base.refit_model.configure()
    proof = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(
        fit["binding"] == proof["spec"]["spec"]
        and fit["model"] == digest(path)
        and all(fit["axis"][key] == proof[key] for key in ("kernel", "stack", "tree", "transfer")),
        "changed model",
    )
    expected = read_receipt(poly_tree_build.RELEASE, proof["axes"])["panels"]
    with usage.Scope() as scope:
        net = recipe.model()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        net.eval().requires_grad_(False).cuda()
        arrays, records = {}, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            validation = held(net, profile)
            print(validation, flush=True)
            for role, scans, table, pos, anchor in poly_issue.panels():
                start = perf_counter()
                records[role] = source.panel_identity(pos, anchor)
                require(records[role] == expected[role], "wrong exposure")
                arrays[role] = predict(role, net, scans, table, pos, profile)
                print(role, perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30, flush=True)
                del table, scans
    require(proof == binding(pin) and set(arrays) == set(source.PANELS), "unstable issue")
    if profile:
        print(scope.report(), usage.process())
        return
    io.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        panels=records,
        held=validation,
        sha256=io.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    require(sys.argv[1] in ("profile", "issue"), "choose mode")
    run(sys.argv[2], sys.argv[1] == "profile")
