"""Issue one unmodified 15-way comparison on each frozen competition."""

import sys

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_contest as model
from scripts.discovery import atom_council_issue as shared
from scripts.discovery import atom_lab
from scripts.discovery import atom_literal_council as literal
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = shared.issue.inputs.ROOT.parent / "discovery_atom_contest_20261212"
archive = shared.issue.inputs.archive
NAMES = ("graph", "global", "joint", "independent", "uniform", "isolated", "blind")


def binding(pin):
    return dict(
        fit=pin,
        code=digest(__file__),
        literal=digest(literal.__file__),
        issuer=digest(shared.__file__),
        spec=atom_lab.binding(model, None),
        local=literal.PINS,
        pairs=literal.issued.PAIRS,
        names=list(NAMES),
    )


def predict(net, menu, views, table, positions, anchor):
    shared.validate_positions(menu.valid, positions)
    require(
        positions.shape == anchor.shape and positions.shape[1] == model.WIDTH and np.isfinite(anchor).all(),
        "bad prior",
    )
    pos = torch.as_tensor(positions, device="cuda")
    price = torch.as_tensor(anchor, dtype=torch.float32, device="cuda")
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(torch.equal(lengths > 0, pos >= 0), "missing graph")
    out = torch.zeros(len(NAMES), *pos.shape, device="cuda")
    widths = (*model.base.BUCKETS, 128)
    bucket = torch.bucketize(lengths.amax(1), torch.tensor(widths, device="cuda"))
    rows = torch.nonzero((pos >= 0).any(1)).flatten()
    counts = bucket[rows].bincount(minlength=len(widths)).tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length, group in zip(widths, rows[bucket[rows].argsort()].split(counts), strict=True):
            for chunk in group.split(min(128, 65536 // (model.WIDTH * length))):
                if not len(chunk):
                    continue
                chosen = pos[chunk]
                initial = price[chunk]
                graph = table.gather(chosen.flatten(), length)
                raw = model.council.Reader.molecules(net, graph)
                z = model.add_prior(raw, initial.flatten())
                agg = 0
                for view in views:
                    s = model.council.reader.Spectrum(*(x.index_select(0, chunk) for x in view))
                    update = torch.stack(net.scores(z, s, controls=True)) - initial[None]
                    blind = net.scores(raw, s)[2]
                    agg = agg + torch.cat((update, blind[None]), 0)
                out[:, chunk] = (agg / len(views)).masked_fill(chosen[None] < 0, 0.0)
    result = out.cpu().numpy()
    require(np.isfinite(result).all() and not result[:, positions < 0].any(), "invalid scores")
    return result


@torch.inference_mode()
def run(pin, scope):
    model.base.refit_model.configure()
    spec = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "wrong fit")
    net = model.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}

    def score(role, menu, views, table, positions, anchor):
        update = predict(net, menu, views, table, positions, anchor)
        records[role] = dict(addresses=sha(positions), anchor=sha(anchor), slots=int((positions >= 0).sum()))
        arrays[role] = update
        print(role, records[role], flush=True)

    axes = dict(model.data.inputs.products(), w1=model.data.inputs.w1())
    for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        raw = model.base.scans.load(source)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = shared.emit.encode(net, raw)
        for role in roles:
            m = axes[role]
            require(
                np.array_equal(m.owners, raw.owners)
                and (np.diff(raw.owner_offsets)[m.valid.any(1)] > 0).all(),
                "wrong owners",
            )
            pos, scores = model.data.axes(m)
            table = model.council.inputs(model.base.graphs.load(role, model.base.graphs.PINS[role], m), role)
            score(role, m, views, table, pos, np.where(pos >= 0, scores.ravel()[pos], 0.0))
            del table
        del views
    for role, (x, m, table, loc, _) in literal.issued.inputs.axes(literal.issued.PAIRS).items():
        a = literal.incumbent(role)
        require(
            np.array_equal(x.owners, a.qid)
            and np.array_equal(loc[0], a.owner)
            and np.array_equal(np.ravel_multi_index(loc, m.valid.shape)[a.top], a.positions),
            "literal mismatch",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = shared.emit.encode(net, x)
        score(role, m, views, table, a.positions, a.score[a.top])
    require(spec == binding(pin), "code drift")
    payload = archive.save(ROOT / "prices.npz", **arrays)
    archive.publish(
        ROOT / "issue.json",
        scope,
        binding=spec,
        panels=records,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(sys.argv[1], scope)
