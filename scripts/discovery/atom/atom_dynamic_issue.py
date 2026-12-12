"""Challenge issuance for readers that encode explicit scan identities."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as source
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

layout = source.layout
literal = source.literal
archive = source.archive
base = layout.base


def deployment(model):
    return getattr(model, "DEPLOYMENT_ONLY", False)


def roster(model):
    return ("history", "prospective", "w1") if deployment(model) else source.PANELS


def binding(model, pin):
    return dict(
        source.binding(model, pin),
        adapter=digest(__file__),
        semantics=list(model.UPDATES),
        roster=list(roster(model)),
        deployment_only=deployment(model),
    )


def encode(model, net, x):
    available = np.diff(x.owner_offsets) > 0
    require(available.any(), "empty measurement bank")
    ids = torch.as_tensor(np.where(available, np.arange(len(x)), available.argmax()), device="cuda")
    sampling = model.acquisition.Crop(base.quadrature.Quadrature(x, "cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return [model.observe(net, sampling.get(ids, view)) for view in range(base.quadrature.VIEWS)]


def panels(model, net):
    menus = source.axes()
    for label, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        raw = base.scans.load(label)
        views = encode(model, net, raw)
        for role in roles:
            menu = menus[role]
            require(
                np.array_equal(menu.owners, raw.owners)
                and (np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(),
                "unmeasured owners",
            )
            pos, price = layout.data.axes(menu)
            table = layout.council.inputs(base.graphs.load(role, base.graphs.PINS[role], menu), role)
            yield role, menu, views, table, pos, np.where(pos >= 0, price.ravel()[pos], 0.0)
            del table
        del views
    if deployment(model):
        return
    for role, (x, menu, table, loc, _) in literal.issued.inputs.axes(literal.issued.PAIRS).items():
        a = literal.incumbent(role)
        require(
            np.array_equal(x.owners, a.qid)
            and np.array_equal(loc[0], a.owner)
            and np.array_equal(np.ravel_multi_index(loc, menu.valid.shape)[a.top], a.positions),
            "literal alignment",
        )
        yield role, menu, encode(model, net, x), table, a.positions, a.score[a.top]


def predict(model, net, menu, views, table, positions, anchor):
    source.shared.validate_positions(menu.valid, positions)
    pos = torch.as_tensor(positions, device="cuda")
    price = torch.as_tensor(anchor, dtype=torch.float32, device="cuda")
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(torch.equal(lengths > 0, pos >= 0), "missing support")
    widths = (*base.BUCKETS, 128)
    bucket = torch.bucketize(lengths.amax(1), torch.tensor(widths, device="cuda"))
    rows = torch.nonzero((pos >= 0).any(1)).flatten()
    counts = bucket[rows].bincount(minlength=len(widths)).tolist()
    out = torch.zeros(len(source.names(model)), *pos.shape, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length, group in zip(widths, rows[bucket[rows].argsort()].split(counts), strict=True):
            for ids in group.split(min(128, 65536 // (layout.WIDTH * length))):
                if not len(ids):
                    continue
                chosen = pos[ids]
                initial = price[ids]
                raw = net.molecules(
                    (table.gather(chosen.flatten(), length), torch.zeros_like(initial).flatten())
                )
                z = layout.add_prior(raw, initial.flatten())
                total = 0
                for view in views:
                    total = total + model.updates(net, raw, z, view, ids, initial)
                out[:, ids] = (total / len(views)).masked_fill(chosen[None] < 0, 0.0)
    result = out.cpu().numpy()
    require(np.isfinite(result).all() and not result[:, positions < 0].any(), "invalid predictions")
    return result


@torch.inference_mode()
def run(model, pin, scope):
    base.refit_model.configure()
    spec = binding(model, pin)
    root = source.directory(model)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "unbound reader")
    require(fit.get("deployment_only", False) == deployment(model), "wrong training scope")
    if deployment(model):
        require(not fit["allow_evaluation"] and not fit["allow_promotion"], "deployment fit permissions")
    net = model.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in panels(model, net):
        require(role in roster(model) and role not in arrays, "unexpected panel")
        records[role] = source.panel_identity(pos, anchor)
        arrays[role] = predict(model, net, menu, views, table, pos, anchor)
        print(role, records[role], flush=True)
        del views, table
    require(set(arrays) == set(roster(model)) and binding(model, pin) == spec, "missing panel or drift")
    archive.publish(
        root / "issue.json",
        scope,
        binding=spec,
        panels=records,
        sha256=archive.save(root / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        deployment_only=deployment(model),
        allow_promotion=False,
    )


if __name__ == "__main__":
    model, pin = source.arguments()
    with usage.Scope() as scope:
        run(model, pin, scope)
