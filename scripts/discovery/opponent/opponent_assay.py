"""Shared physical view-zero held comparisons of two frozen clock policies."""

import sys

import numpy as np
import torch

from casmi import metric, usage
from scripts.discovery import atom_transport_assay as stats
from scripts.discovery import opponent_race as race
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

base = race.base
ORDER = ("global", "major", "full")


def opponents(queue, same, y):
    """Match the number of competitors, prefer earlier ranks, exclude the whole nomination set."""
    n = len(y)
    can = same & (np.arange(same.shape[1])[None] != y[:, None])
    can[:, 0] = False
    live = queue != race.queue.PAD
    selected = np.where(live, queue, 0)
    marked = np.zeros_like(same)
    np.put_along_axis(marked, selected, live, 1)
    remaining = can & ~marked
    active = np.take_along_axis(can, selected, 1) & live
    count = np.minimum(active.sum(1), remaining.sum(1))
    eligible = active & (active.cumsum(1) <= count[:, None])
    rivals = np.zeros_like(can)
    np.put_along_axis(rivals, selected, eligible, 1)
    others = remaining & (remaining.cumsum(1) <= count[:, None])
    require(
        n == len(queue) and np.array_equal(others.sum(1), rivals.sum(1)) and not (rivals & others).any(),
        "unmatched rivals",
    )
    return rivals, others


def summary(blocks, family, keep):
    reports = {}
    for field, full in blocks.items():
        scores = full[:, :, keep]
        result = {}
        for j, name in enumerate(ORDER):
            result[name] = dict(
                mean=scores[:, j].mean(1).tolist(),
                effect=stats.estimates(scores[0, j] - scores[1, j], family[keep]),
            )
        gain = scores[:, 2] - scores[:, 1]
        result["weak"] = stats.estimates(gain[0] - gain[1], family[keep])
        reports[field] = result
    return dict(n=int(keep.sum()), metrics=reports)


def pairs(z, y, opponent):
    truth = z[:, :, np.arange(len(y)), y, None]
    better, tied = metric.place(z, truth)

    def average(x):
        return np.where(opponent, x, 0.0).sum(-1) / np.maximum(opponent.sum(1), 1)

    return dict(first=average(1.0 - better - 0.5 * tied), nll=average(np.logaddexp(0.0, z - truth)))


def analyze(z, y, family, q, valid, groups):
    n = len(y)
    whole = stats.measurements(z.reshape(6, n, -1), valid, y)
    whole = {k: v.reshape(2, 3, n) for k, v in whole.items()}
    out = dict(all=summary(whole, family, np.ones(n, bool)))
    head = np.zeros_like(valid)
    head[:, 0] = valid[:, 0] & (y != 0)
    out["leader"] = summary(pairs(z, y, head), family, head[:, 0])
    same = valid & (groups == groups[:, :1])
    race.queue.check(q, same)
    chosen, other = opponents(q, same, y)
    mask = chosen.any(1) & same[np.arange(n), y]
    a, b = pairs(z, y, chosen), pairs(z, y, other)
    for name, subset in (("eligible", mask), ("correct", mask & (y == 0)), ("wrong", mask & (y != 0))):
        if subset.any():
            out[name] = dict(
                nominee=summary(a, family, subset),
                other=summary(b, family, subset),
                contrast=summary({k: a[k] - b[k] for k in a}, family, subset),
            )
    return out


def restore(arm, pin):
    recipe = race.recipe(arm)
    root = race.source.directory(recipe)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(
        fit["binding"] == race.source.atom_lab.binding(recipe, None)
        and fit["model"] == digest(path)
        and fit["axis"]["queue"] == race.PIN
        and fit["axis"]["arm"] == arm,
        "invalid fit",
    )
    net = recipe.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    best = fit["epochs"][fit["selected"] - 1]["val"]
    require(best["owners"] == 4008, "wrong split")
    return net.eval().requires_grad_(False).cuda(), best["values"]


@torch.inference_mode()
def run(pins):
    base.refit_model.configure()
    models, expected = zip(*(restore(k, pins[k]) for k in race.ARMS), strict=True)
    menu, labels = base.menus.fit()
    ids = np.flatnonzero(labels.validation)
    queue = race.queue.load(race.PIN, menu.identity())[ids]
    scans = base.scans.load("fit")
    require(len(ids) == 4008 and np.array_equal(menu.owners, scans.owners), "misaligned")
    measurement = race.twin.acquisition.Crop(base.quadrature.Quadrature(scans, "cuda"))
    tables = race.twin.mixed.events.segment.inputs(
        base.graphs.load("fit", base.graphs.PINS["fit"], menu), "fit"
    )
    rows = torch.tensor(ids, device="cuda")
    positions = rows[:, None] * 128 + torch.arange(128, device="cuda")
    lengths = tables.lengths(positions.flatten()).view_as(positions).amax(1)
    order = lengths.argsort()
    size = torch.bucketize(lengths[order], torch.tensor(base.BUCKETS, device="cuda")).tolist()
    rows, positions = rows[order], positions[order]
    results = []
    for i in range(0, len(ids), 8):
        k = base.BUCKETS[size[i + 7]]
        g = tables.gather(positions[i : i + 8].flatten(), k)
        x = measurement.get(rows[i : i + 8], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            results.append(
                torch.stack(
                    [torch.stack(net.scores(net.molecules(g), net.measurements(x))) for net in models]
                )
            )
    scores = torch.cat(results, dim=2)[:, :, order.argsort()].cpu().numpy().astype(float)
    report = analyze(scores, labels.target[ids], labels.family[ids], queue, menu.valid[ids], menu.groups[ids])
    actual = np.stack(
        [report["all"]["metrics"][field][head]["mean"] for field in ("rr", "conditional") for head in ORDER]
    ).T
    error = np.max(np.abs(actual - expected))
    print(actual, "max replay drift", error, flush=True)
    require(error < 2e-5, "wrong checkpoint replay")
    return dict(
        replay=error,
        owners=sha(menu.owners[ids]),
        report=report,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    pins = dict(zip(race.ARMS, sys.argv[1:], strict=True))
    modules = (__file__, stats.__file__, race.__file__)
    code = list(map(digest, modules))
    with usage.Scope() as scope:
        result = run(pins)
        require(code == list(map(digest, modules)), "assay drift")
    race.issue.archive.publish(
        race.queue.ROOT / "internal.json",
        scope,
        **result,
        code=code,
        pins=pins,
        order=list(race.ARMS),
        allow_evaluation=False,
        allow_promotion=False,
    )
