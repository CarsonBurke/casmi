"""Seal anchored 15-way updates from a contest-compatible atom_lab recipe.

A recipe may set CHALLENGE_CONTROLS to an ordered tuple of additional scores
returned by net.scores(z, s, control=name)[-1]. Only the blind arm omits the
external price while computing its provisional posterior.
"""

import argparse
import re
from importlib import import_module

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_contest_issue as contest
from scripts.discovery import atom_lab
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

shared = contest.shared
literal = contest.literal
archive = contest.archive
layout = contest.model
PANELS = ("history", "w1", "prospective", "h1", "np500")
EXTRA = {"events": ("separate", "count")}


def recipe(arm):
    require(re.fullmatch("[a-z][a-z0-9_]*", arm), "invalid arm")
    module = import_module("scripts.discovery.atom_" + arm)
    require(arm == module.NAME, "recipe mismatch")
    return module


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("pin")
    args = parser.parse_args()
    return recipe(args.arm), args.pin


def directory(model):
    return contest.ROOT.with_name(f"discovery_atom_{model.NAME}_20261212")


def names(model):
    extra = getattr(model, "CHALLENGE_CONTROLS", EXTRA.get(model.NAME, ()))
    require(
        isinstance(extra, tuple)
        and all(isinstance(k, str) and re.fullmatch("[a-z][a-z0-9_]*", k) for k in extra),
        "bad controls",
    )
    result = (*contest.NAMES, *extra)
    require(len(set(result) | {"base", "full", "standalone"}) == len(result) + 3, "duplicate control")
    return result


def binding(model, pin):
    return dict(
        arm=model.NAME,
        fit=pin,
        code=digest(__file__),
        contest=digest(contest.__file__),
        layout=digest(layout.__file__),
        data=digest(layout.data.__file__),
        council=digest(layout.council.__file__),
        literal=digest(literal.__file__),
        issuer=digest(shared.__file__),
        spec=atom_lab.binding(model, None),
        local=literal.PINS,
        pairs=literal.issued.PAIRS,
        names=list(names(model)),
    )


def panel_identity(positions, anchor):
    require(
        positions.shape == anchor.shape
        and positions.ndim == 2
        and positions.shape[1] == layout.WIDTH
        and np.isfinite(anchor).all(),
        "bad prior",
    )
    return dict(addresses=sha(positions), anchor=sha(anchor), slots=int((positions >= 0).sum()))


def responses(net, raw, z, s, initial, extra):
    """Preserve the contest arm order and take out the external price once in fp32."""
    primary = torch.stack(net.scores(z, s, controls=True)).float()
    require(primary.shape == (len(contest.NAMES) - 1, *initial.shape), "unexpected primary scores")
    blind = net.scores(raw, s)[2].float()
    more = []
    for control in extra:
        score = net.scores(z, s, control=control)[-1]
        require(score.shape == initial.shape, "unexpected control shape")
        more.append(score.float() - initial)
    return torch.cat((primary - initial[None], torch.stack((blind, *more))), 0)


def predict(model, net, menu, views, table, positions, anchor):
    shared.validate_positions(menu.valid, positions)
    panel_identity(positions, anchor)
    arms = names(model)
    require(len(views) > 0, "empty quadrature")
    device = views[0].vector.device
    pos = torch.as_tensor(positions, device=device)
    price = torch.as_tensor(anchor, dtype=torch.float32, device=device)
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(torch.equal(lengths > 0, pos >= 0), "missing graph")
    out = torch.zeros(len(arms), *pos.shape, device=device)
    widths = (*layout.base.BUCKETS, 128)
    bucket = torch.bucketize(lengths.amax(1), torch.tensor(widths, device=device))
    rows = torch.nonzero((pos >= 0).any(1)).flatten()
    counts = bucket[rows].bincount(minlength=len(widths)).tolist()
    require(len(counts) == len(widths), "unsupported width")
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for length, group in zip(widths, rows[bucket[rows].argsort()].split(counts), strict=True):
            for chunk in group.split(min(128, 65536 // (layout.WIDTH * length))):
                if not len(chunk):
                    continue
                chosen = pos[chunk]
                initial = price[chunk]
                graph = table.gather(chosen.flatten(), length)
                raw = net.molecules((graph, torch.zeros_like(initial).flatten()))
                z = layout.add_prior(raw, initial.flatten())
                total = 0
                for view in views:
                    s = layout.council.reader.Spectrum(*(x.index_select(0, chunk) for x in view))
                    total = total + responses(net, raw, z, s, initial, arms[len(contest.NAMES) :])
                out[:, chunk] = (total / len(views)).masked_fill(chosen[None] < 0, 0.0)
    result = out.cpu().numpy()
    require(np.isfinite(result).all() and not result[:, positions < 0].any(), "invalid scores")
    return result


def axes():
    return dict(layout.data.inputs.products(), w1=layout.data.inputs.w1())


def panels(net):
    menus = axes()
    for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        raw = layout.base.scans.load(source)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = shared.emit.encode(net, raw)
        for role in roles:
            menu = menus[role]
            require(
                np.array_equal(menu.owners, raw.owners)
                and (np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(),
                "wrong owners",
            )
            pos, scores = layout.data.axes(menu)
            table = layout.council.inputs(
                layout.base.graphs.load(role, layout.base.graphs.PINS[role], menu), role
            )
            yield role, menu, views, table, pos, np.where(pos >= 0, scores.ravel()[pos], 0.0)
            del table
        del views
    for role, (x, menu, table, loc, _) in literal.issued.inputs.axes(literal.issued.PAIRS).items():
        a = literal.incumbent(role)
        require(
            np.array_equal(x.owners, a.qid)
            and np.array_equal(loc[0], a.owner)
            and np.array_equal(np.ravel_multi_index(loc, menu.valid.shape)[a.top], a.positions),
            "literal mismatch",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = shared.emit.encode(net, x)
        yield role, menu, views, table, a.positions, a.score[a.top]


@torch.inference_mode()
def run(model, pin, scope):
    layout.base.refit_model.configure()
    root = directory(model)
    spec = binding(model, pin)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "wrong fit")
    net = model.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in panels(net):
        require(role in PANELS and role not in records, "unknown or repeated panel")
        records[role] = panel_identity(pos, anchor)
        arrays[role] = predict(model, net, menu, views, table, pos, anchor)
        print(role, records[role], flush=True)
        del table, views
    require(set(records) == set(PANELS) and binding(model, pin) == spec, "incomplete panels or code drift")
    payload = archive.save(root / "prices.npz", **arrays)
    archive.publish(
        root / "issue.json",
        scope,
        binding=spec,
        panels=records,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    model, pin = arguments()
    with usage.Scope() as scope:
        run(model, pin, scope)
