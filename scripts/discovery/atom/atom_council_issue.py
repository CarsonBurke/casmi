"""Issue complete per-owner candidate sets. No gradient or label access."""

import argparse

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_council as recipe
from scripts.discovery import atom_council_train as train
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

base = train.base


def load_model(pin):
    base.refit_model.configure()
    fit = read_receipt(train.ROOT / "fit.json", pin)
    path = train.ROOT / "model.pt"
    require(fit["binding"] == train.binding() and digest(path) == fit["model"], "wrong council fit")
    net = recipe.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).cuda()


def validate_positions(valid, index):
    n, width = valid.shape
    require(
        index.ndim == 2 and index.dtype == np.int64 and len(index) == n and index.shape[1] > 0,
        "invalid slate shape",
    )
    live = index >= 0
    require(((index == -1) | ((index // width) == np.arange(n)[:, None])).all(), "foreign or invalid address")
    require(valid.ravel()[index[live]].all(), "padded address")
    ordered = np.sort(index, axis=1)
    require(((ordered[:, 1:] < 0) | (ordered[:, 1:] != ordered[:, :-1])).all(), "repeated address")


@torch.inference_mode()
def predict(net, menu, views, table, positions=None):
    n, width = menu.valid.shape
    if positions is None:
        positions = np.where(menu.valid, np.arange(n * width, dtype=np.int64).reshape(n, width), -1)
    validate_positions(menu.valid, positions)
    pos = torch.as_tensor(positions, device="cuda")
    k = pos.shape[1]
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(torch.equal(lengths > 0, pos >= 0), "geometry support")
    largest = lengths.amax(1)
    boundaries = (*base.BUCKETS, 128)
    bucket = torch.bucketize(largest, torch.tensor(boundaries, device="cuda"))
    rows = torch.nonzero(largest > 0).flatten()
    counts = bucket[rows].bincount(minlength=len(boundaries)).tolist()
    require(len(counts) == len(boundaries), "unsupported width")
    out = torch.zeros(6, n, k, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length, group in zip(boundaries, rows[bucket[rows].argsort()].split(counts), strict=True):
            size = max(1, min(2048, 65536 // length) // k)
            for chunk in group.split(size):
                if not len(chunk):
                    continue
                chosen = pos.index_select(0, chunk)
                z = net.molecules(table.gather(chosen.flatten(), length))
                total = 0
                for view in views:
                    s = recipe.reader.Spectrum(*(x.index_select(0, chunk) for x in view))
                    total = total + torch.stack(net.scores(z, s, controls=True))
                out[:, chunk] = (total / len(views)).masked_fill(chosen[None] < 0, 0.0)
    values = out.cpu().numpy()
    require(np.isfinite(values).all() and not values[:, positions < 0].any(), "bad logits")
    return values


def prefix(menu, k=15):
    owners, rows, index, loc, shape = base.menus.literal(("score",))
    require(
        np.array_equal(owners, menu.owners)
        and shape == menu.valid.shape
        and np.array_equal(index, menu.sid[loc]),
        "different W1 drawing order",
    )
    owner, col = loc
    order = np.lexsort((rows["ik14"].rank("dense").to_numpy(), -rows["score"].to_numpy(), owner))
    rank, _ = base.menus.addresses(owner[order], len(owners))
    selected = order[rank < k]
    positions = np.full((len(owners), k), -1, np.int64)
    positions[owner[selected], rank[rank < k]] = owner[selected] * shape[1] + col[selected]
    validate_positions(menu.valid, positions)
    return positions


@torch.inference_mode()
def run(pin):
    spec = train.binding()
    proof = dict(binding=spec, fit=pin, issuer=digest(__file__), views=emit.quadrature.VIEWS)
    with usage.Scope() as scope:
        net = load_model(pin)
        axes = dict(base.menus.products(), w1=base.menus.w1())
        primary, intervention = {}, {}
        for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
            raw = base.scans.load(source)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                views = emit.encode(net, raw)
            for role in roles:
                menu = axes[role]
                require(
                    np.array_equal(menu.owners, raw.owners)
                    and (np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(),
                    "wrong measurements",
                )
                table = recipe.inputs(base.graphs.load(role, base.graphs.PINS[role], menu), role)
                data = predict(net, menu, views, table)
                primary[role] = dict(zip(issue.ARMS, data[:3], strict=True))
                intervention[role] = dict(zip(issue.ARMS, data[3:], strict=True))
                if role == "w1":
                    pos = prefix(menu)
                    leading = predict(net, menu, views, table, pos)
                del table
            del views
        require(spec == train.binding() and proof["issuer"] == digest(__file__), "drift")
        main = issue.publish(recipe.NAME, axes, primary, proof)
        print("sealed", main)
        print(
            "controls",
            issue.publish(
                recipe.NAME + "_controls", axes, intervention, dict(proof, main=main, arms=recipe.CONTROLS)
            ),
        )
        root = issue.directory(recipe.NAME)
        pin15 = issue.inputs.archive.save(root / "leading.npz", positions=pos, logits=leading)
        print("prefix", pin15, sha(pos))
    print(scope.report(), usage.process(), torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    run(parser.parse_args().fit)
