"""Score positional alternatives under the owner's or a different owner's ion evidence."""

import sys

import numpy as np
import torch

from casmi import metric, usage
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

HEADS = ("graph", "global", "joint", "foreign", "empty", "rotation", "local", "excess")


def foreign(precursor, charge):
    require(len(precursor) >= 2 and np.isfinite(precursor).all(), "incomplete spectrum group")
    order = np.lexsort((precursor, charge))
    match = np.empty_like(order)
    match[order] = np.roll(order, -1)
    return match


def metrics(scores, valid):
    require(valid[:, 0].all() and np.isfinite(scores).all(), "invalid alternatives")
    x = np.where(valid[None], scores, -np.inf)
    better, ties = metric.place(x, x[:, :, :1])
    n = better.sum(-1)
    t = ties.sum(-1)
    rr = metric.expected_rr(n, t - 1)
    first = (n == 0) / t
    size = valid.sum(1)
    report = {}
    for count in [0, *np.unique(size)]:
        keep = size == count if count else size > 0
        report[str(count)] = dict(
            owners=int(keep.sum()),
            scores={
                name: dict(rr=float(r[keep].mean()), first=float(f[keep].mean()))
                for name, r, f in zip(HEADS, rr, first, strict=True)
            },
        )
    return report


def responses(net, z, s, swap):
    graph, global_score, joint = net.scores(z, s)
    foreign_score = net.scores(z, swap)[2]
    q = s.query.clone()
    q[..., 3] = 0.0
    empty = net.scores(z, s._replace(query=q))[2]
    rotated = net.scores(z, s._replace(query=s.query.roll(47, 1)))[2]
    return torch.stack(
        (
            graph,
            global_score,
            joint,
            foreign_score,
            empty,
            rotated,
            joint - global_score,
            joint - foreign_score,
        )
    )


@torch.inference_mode()
def run(scope, pin):
    from scripts.discovery import atom_orbit as task

    base = task.base
    base.refit_model.configure()
    fit = task.Fit()
    root = task.issue.directory(task)
    if pin:
        receipt = read_receipt(root / "fit.json", pin)
        require(
            receipt["binding"] == task.issue.atom_lab.binding(task, None)
            and digest(root / "model.pt") == receipt["model"],
            "wrong fit",
        )
        fit.net.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    net = fit.net.eval().requires_grad_(False)
    ids = fit.val
    measure = fit.measurements
    p = measure.get(ids, 0)
    match = foreign(
        (p.mz[:, 0] + p.loss[:, 0] / (2 * p.context[:, 0, 5]).abs().clamp_min(1)).cpu().numpy(),
        p.context[:, 0, 5].cpu().numpy(),
    )
    peer = torch.as_tensor(match, device="cuda")
    positions = ids[:, None] * task.WIDTH + torch.arange(task.WIDTH, device="cuda")
    lengths = fit.graph.lengths(positions.flatten()).view_as(positions).amax(1)
    bins = torch.bucketize(lengths, torch.tensor(base.BUCKETS, device="cuda"))
    out = torch.zeros(len(HEADS), len(ids), task.WIDTH, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        views = [net.measurements(measure.get(ids, j)) for j in range(base.quadrature.VIEWS)]
        for length, nodes in zip(
            base.BUCKETS,
            bins.argsort().split(bins.bincount(minlength=len(base.BUCKETS)).tolist()),
            strict=True,
        ):
            for group in nodes.split(64):
                if not len(group):
                    continue
                z = net.molecules(fit.graph.gather(positions[group].flatten(), length))
                total = 0
                for view in views:

                    def take(rows, view=view):
                        return type(view)(*(x.index_select(0, rows) for x in view))

                    total = total + responses(net, z, take(group), take(peer[group]))
                out[:, group] = total / len(views)
    report = metrics(out.cpu().numpy(), fit.valid[ids].cpu().numpy())
    print(report["0"])
    target = root.with_name(root.name + "_assay")
    target.mkdir(exist_ok=True)
    task.issue.archive.publish(
        target / ("after.json" if pin else "before.json"),
        scope,
        parent=task.START,
        fit=pin,
        code=digest(__file__),
        axis=fit.axis,
        report=report,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope, sys.argv[1] if len(sys.argv) > 1 else None)
