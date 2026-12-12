"""Matched one-scan falsifier on sealed reciprocal placements, before and after adaptation."""

from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from casmi import metric, usage
from scripts.discovery import atom_orbit_assay as assay
from scripts.discovery import atom_strict
from scripts.discovery import atom_twins_mask as masks
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_orbit_20261212")
PIN = "912f96512e04e33b0d79dc20bacbd25bf252b6f1d12a19102d835d3cf2dab9d2"
HEADS = ("graph", "global", "joint")


def pair(formula, off, charge, adduct, ce):
    """Per owner, maximize other distinct owners with the same settings. First scan breaks exact ties."""
    owner = np.repeat(np.arange(len(formula)), np.diff(off))
    require(len(owner) == len(ce) and np.all(np.diff(off) > 0), "empty matching owner")
    code = np.column_stack((formula[owner], charge, adduct, np.where(np.isnan(ce), np.inf, ce)))
    _, key = np.unique(code, axis=0, return_inverse=True)
    key = key.ravel()
    # A duplicate scan from the same owner contributes once.
    owners = np.unique(np.column_stack((owner, key)), axis=0)
    support = np.bincount(owners[:, 1])
    ix = np.lexsort((np.arange(len(owner)), key, -support[key], owner))
    pick = ix[off[:-1]]
    require(np.array_equal(owner[pick], np.arange(len(pick))), "wrong scan winner")
    chosen = key[pick]
    take = np.flatnonzero(np.bincount(chosen)[chosen] >= 2)
    group = chosen[take]
    order = np.argsort(group, kind="stable")
    edge = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1, len(order)]
    peer = np.empty_like(order)
    for a, b in zip(edge[:-1], edge[1:], strict=True):
        peer[order[a:b]] = np.roll(order[a:b], -1)
    require(
        len(take) > 1
        and np.array_equal(np.sort(peer), np.arange(len(peer)))
        and np.all(peer != np.arange(len(peer)))
        and np.array_equal(group, group[peer]),
        "not matched",
    )
    return take, pick[take] - off[take], peer, group


def select(ids, formula, x):
    off = x.owner_offsets
    lengths = off[ids + 1] - off[ids]
    local = np.r_[np.int64(0), np.cumsum(lengths)]
    scan = np.repeat(off[ids] - local[:-1], lengths) + np.arange(local[-1])
    rows, start, peer, group = pair(formula, local, x.charge[scan], x.adduct[scan], x.ce[scan])
    chosen = ids[rows]
    source = off[chosen] + start
    for col in (formula[rows], x.charge[source], x.adduct[source], x.ce[source]):
        require(np.array_equal(col, col[peer], equal_nan=True), "unmatched acquisition")
    return rows, start, peer, group, source


def addresses(crop, ids, start, view):
    q = crop.original
    counts = crop.counts[ids]
    a, b = atom_strict.addresses(
        counts, start, torch.ones_like(start), torch.full_like(start, view), crop.grid
    )
    return q.table[ids[:, None], a, b]


def clusters(family, formula):
    n = len(family)
    left = []
    right = []
    for vec in (family, formula):
        order = np.argsort(vec)
        keep = vec[order[1:]] == vec[order[:-1]]
        left.append(order[:-1][keep])
        right.append(order[1:][keep])
    graph = coo_matrix(
        (np.ones(sum(map(len, left)), bool), (np.concatenate(left), np.concatenate(right))), shape=(n, n)
    )
    return connected_components(graph, directed=False)[1]


def grade(scores, valid):
    """Arm by owner by candidate; slot permutations must already be undone."""
    require(valid[:, 0].all() and (valid.sum(1) >= 2).all() and np.isfinite(scores).all(), "invalid slates")
    x = np.where(valid[None], scores, -np.inf).astype(np.float64)
    above, equal = metric.place(x, x[:, :, :1])
    a, b = above.sum(-1), equal.sum(-1)
    return dict(rr=metric.expected_rr(a, b - 1), first=(a == 0) / b, margin=x[:, :, 0] - x[:, :, 1:].max(2))


def intervals(values, group):
    n = int(group.max()) + 1
    totals = np.zeros((n, len(values) + 1))
    np.add.at(totals, group, np.column_stack((*values.values(), np.ones(len(group)))))
    rand = np.random.default_rng(234551)
    reps = []
    for _ in range(16):
        draws = rand.integers(n, size=(256, n))
        x = totals[draws].sum(1)
        reps.append(x[:, :-1] / x[:, -1:])
    lo, hi = np.quantile(np.concatenate(reps), [0.025, 0.975], axis=0)
    return {
        name: [float(v.mean()), float(a), float(b)]
        for (name, v), a, b in zip(values.items(), lo, hi, strict=True)
    }


def results(scores, valid, family, formula):
    require(np.array_equal(scores[:, 0, 0], scores[:, 1, 0]), "graph-only scores changed")
    grp = clusters(family, formula)
    report = {}
    diffs = {}
    for j, name in enumerate(("before", "after")):
        true, swap = (grade(x, valid) for x in scores[j])
        for i, head in enumerate(HEADS):
            for metric_name in true:
                a, b = true[metric_name][i], swap[metric_name][i]
                tag = f"{name}_{head}_{metric_name}"
                report[tag] = [float(a.mean()), float(b.mean())]
                diffs[tag] = a - b
    for key in ("rr", "first", "margin"):
        diffs["adaptation_" + key] = diffs["after_joint_" + key] - diffs["before_joint_" + key]
    return dict(
        means=report,
        paired=intervals(diffs, grp),
        components=int(grp.max() + 1),
        largest=int(np.bincount(grp).max()),
    )


def evaluate(net, graph, inputs, peer, positions, base):
    views = [net.measurements(x) for x in inputs]
    n, k = positions.shape
    lengths = graph.lengths(positions.flatten()).view_as(positions).amax(1)
    bins = torch.bucketize(lengths, torch.tensor(base.BUCKETS, device="cuda"))
    out = torch.empty(2, len(HEADS), n, k, dtype=torch.float32, device="cuda")
    for width, rows in zip(
        base.BUCKETS, bins.argsort().split(bins.bincount(minlength=len(base.BUCKETS)).tolist()), strict=True
    ):
        for group in rows.split(64):
            if not len(group):
                continue
            z = net.molecules(graph.gather(positions[group].flatten(), width))
            for i, match in enumerate((group, peer[group])):
                total = 0
                for view in views:
                    s = type(view)(*(x.index_select(0, match) for x in view))
                    total = total + torch.stack(net.scores(z, s))
                out[i, :, group] = total / len(views)
    return out.cpu().numpy()


@torch.inference_mode()
def run(scope):
    from scripts.discovery import atom_orbit as task

    base = task.base
    base.refit_model.configure()
    m, y = base.menus.fit()
    menu, raw = task.twins.load(task.twins.PIN, k3=True)
    eligible = y.validation & menu.valid[:, 0] & ~masks.load().ambiguous
    pool = np.flatnonzero(eligible)
    require(len(pool) == 3131 and np.array_equal(m.owners, menu.owners), "changed twin support")
    formula = m.groups[pool, y.target[pool]]
    del m
    x = base.scans.load("fit")
    require(np.array_equal(menu.owners, x.owners) and (formula >= 0).all(), "scan or formula drift")
    rows, start, peer, group, scan = select(pool, formula, x)
    selected = pool[rows]
    stats = dict(
        owners=len(rows),
        formulas=len(np.unique(formula[rows])),
        groups=len(np.unique(group)),
        families=len(np.unique(y.family[selected])),
        no_ce=int(np.isnan(x.ce[scan]).all(1).sum()),
        same_family=int((y.family[selected] == y.family[selected[peer]]).sum()),
    )
    print(stats, flush=True)
    crop = atom_strict.Crop(base.quadrature.Quadrature(x, "cuda"))
    del x
    ids = torch.as_tensor(selected, device="cuda")
    local = torch.as_tensor(start, device="cuda")
    expect = torch.as_tensor(scan, device="cuda")
    inputs = []
    for j in range(base.quadrature.VIEWS):
        loc = addresses(crop, ids, local, j)
        require(bool((loc[..., 1] == expect[:, None]).all()), "wrong single-scan crop")
        inputs.append(base.quadrature.select(crop.original.x, loc))
    graph = task.Graph(raw, menu.positions)
    shift = np.random.default_rng(17721).integers(task.WIDTH, size=len(selected))
    cols = np.arange(task.WIDTH)
    positions = selected[:, None] * task.WIDTH + (cols - shift[:, None]) % task.WIDTH
    positions = torch.as_tensor(positions, device="cuda")
    other = torch.as_tensor(peer, device="cuda")
    net = task.model()
    task.initialize(net)
    net = net.cuda().eval().requires_grad_(False)
    scores = []
    for pin in (None, PIN):
        if pin:
            proof = read_receipt(ROOT / "fit.json", pin)
            require(
                proof["binding"] == task.issue.atom_lab.binding(task, None)
                and digest(ROOT / "model.pt") == proof["model"],
                "stale orbit",
            )
            net.load_state_dict(torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            shifted = evaluate(net, graph, inputs, other, positions, base)
        scores.append(
            np.take_along_axis(shifted, ((cols + shift[:, None]) % task.WIDTH)[None, None], axis=-1)
        )
    scores = np.stack(scores)
    family = y.family[selected]
    valid = menu.valid[selected]
    labels = formula[rows]
    report = results(scores, valid, family, labels)
    print(report, flush=True)
    payload = archive.save(
        ROOT / "matched.npz",
        scores=scores,
        valid=valid,
        ids=selected,
        formula=labels,
        family=family,
        shift=shift,
        peer=peer,
        scan=scan,
        group=group,
    )
    archive.publish(
        ROOT / "matched.json",
        scope,
        sha256=payload,
        stats=stats,
        report=report,
        code=digest(__file__),
        assay=digest(assay.__file__),
        strict=digest(atom_strict.__file__),
        after=PIN,
        before=task.START,
        twins=task.twins.PIN,
        mask=masks.PIN,
        heads=list(HEADS),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
