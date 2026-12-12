"""Read intact, edited and control menus at the selected mixed checkpoint."""

import sys

import numpy as np
import torch

from casmi import metric, usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_intervene as task
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

HEADS = ("native", "graph", "global", "joint", "empty", "rotation", "competition")


def summarize(y, valid, score, families):
    require(valid[np.arange(len(y)), y].all(), "missing target")
    z = np.where(valid[None], score, -np.inf)
    target = z[:, np.arange(len(y)), y, None]
    better, ties = metric.place(z, target)
    rr = metric.expected_rr(better.sum(-1), ties.sum(-1) - 1)
    top = (better.sum(-1) == 0) / ties.sum(-1)
    winner = metric.place(z, z.max(-1, keepdims=True))[1]
    edits = winner[..., 15:].sum(-1) / winner.sum(-1)
    f = np.unique(families, return_inverse=True)[1]
    groups = int(f.max()) + 1

    def estimate(values):
        mean = values.mean()
        sums = np.bincount(f, values - mean)
        se = np.linalg.norm(sums) / len(values) * np.sqrt(groups / max(groups - 1, 1))
        return [float(mean), float(se)]

    return dict(
        n=len(y),
        groups=groups,
        heads={
            name: dict(
                rr=estimate(x),
                first=float(t.mean()),
                edit_share=float(e.mean()),
                delta=estimate(x - rr[0]),
                vs_joint=estimate(x - rr[3]),
            )
            for name, x, t, e in zip(HEADS, rr, top, edits, strict=True)
        },
    )


@torch.inference_mode()
def run(pin, scope, arm="intervene"):
    recipe = issue.recipe(arm)
    task.contest.base.refit_model.configure()
    root = issue.directory(recipe)
    receipt = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(
        digest(path) == receipt["model"] and receipt["binding"] == issue.atom_lab.binding(recipe, None),
        "unbound fit",
    )
    fit = recipe.make(None)
    require(fit.axis == receipt["axis"], "changed axis")
    net = fit.net
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    ids = fit.val
    pos = ids[:, None] * task.WIDTH + torch.arange(task.WIDTH, device="cuda")
    lengths = fit.graph.lengths(pos.flatten()).view_as(pos).amax(1)
    widths = task.contest.base.BUCKETS
    bins = torch.bucketize(lengths, torch.tensor(widths, device="cuda"))
    out = torch.empty(len(HEADS), len(ids), task.WIDTH, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for width, nodes in zip(
            widths, bins.argsort().split(bins.bincount(minlength=len(widths)).tolist()), strict=True
        ):
            for group in nodes.split(32):
                if not len(group):
                    continue
                q = ids[group]
                z = net.molecules(fit.graph.gather(pos[group].flatten(), width))
                s = net.measurements(fit.measurements.get(q, 0))
                base = net.scores(z, s, controls=True)
                empty = s.query.clone()
                empty[..., 3] = 0.0
                blank = net.scores(z, s._replace(query=empty))[2]
                swap = net.scores(z, s._replace(query=s.query.roll(47, 1)))[2]
                out[:, group] = torch.stack((fit.price[q], *base[:3], blank, swap, base[3]))
    owner = fit.measurements.owners[ids].cpu().numpy()
    x = task.bank.load(task.PIN)
    role = fit.strata[ids.cpu().numpy()]
    y = fit.target[ids].cpu().numpy()
    valid = fit.valid[ids].cpu().numpy()
    scores = out.cpu().numpy()
    require(np.isfinite(scores).all() and x.held[owner].all(), "bad held predictions")
    result = {}
    for name, keep in dict(
        all=role >= 0,
        intact=role == 0,
        recovered=role == 1,
        control=role == 2,
        retained=(role == 0) & (y < 15),
        natural=(role == 0) & ~x.indexed[owner],
    ).items():
        if not keep.any():
            continue
        r = summarize(y[keep], valid[keep], scores[:, keep], x.family[owner[keep]])
        result[name] = r
        print(name, r["n"], {key: round(v["rr"][0], 6) for key, v in r["heads"].items()}, flush=True)
    ref = receipt["epochs"][receipt["selected"] - 1]["val"]["values"][2]
    require(abs(result["all"]["heads"]["joint"]["rr"][0] - ref) < 0.002, "validation drift")
    payload = issue.archive.save(
        root / "held.npz", role=role, owner=owner, valid=valid, target=y, scores=scores
    )
    issue.archive.publish(
        root / "held.json",
        scope,
        fit=pin,
        code=digest(__file__),
        heads=HEADS,
        sha256=payload,
        result=result,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(sys.argv[1], scope, *sys.argv[2:])
