"""Paired validation-only reads of Council and the selected transport reader."""

import sys
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit, logsumexp

from casmi import metric, usage
from scripts.discovery import atom_council_issue as old
from scripts.discovery import atom_transport as task
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

COUNCIL = "164d0fc16253524af8eeaa90fb4bf0152b9215ec96d6695b90e88859361c9ef3"
HEADS = ("graph", "global", "joint", "initial", "no_phase", "isolated", "no_cuts")
DB = ("council", "joint")


def measurements(scores, valid, target, outside=None):
    """Candidate ranks exclude rejection. Retained-only likelihood conditions on an offer."""
    h, n, k = scores.shape
    live = target < k
    require(
        valid.shape == (n, k)
        and target.shape == (n,)
        and valid.any(1).all()
        and (target >= 0).all()
        and (target <= k).all()
        and valid[live, target[live]].all()
        and np.isfinite(scores).all(),
        "invalid slate",
    )
    z = np.where(valid[None], scores.astype(np.float64), -np.inf)
    index = np.where(live, target, valid.argmax(1))
    truth = z[:, np.arange(n), index]
    better, tied = metric.place(z, truth[..., None])
    a, b = better.sum(-1), tied.sum(-1)
    norm = logsumexp(z, axis=-1)
    values = dict(
        rr=metric.expected_rr(a, b - 1) * live,
        first=(a == 0) / b * live,
        conditional=norm - truth,
    )
    if outside is None:
        require(live.all(), "unpaid closed slate")
        return values
    require(outside.shape == (n,) and np.isfinite(outside).all(), "bad reject")
    logit = outside - norm
    values.update(
        nll=np.logaddexp(norm, outside) - np.where(live, truth, outside),
        reject=expit(logit),
        binary=np.logaddexp(0.0, np.where(live, logit, -logit)),
        brier=(expit(logit) - ~live) ** 2,
    )
    return values


def estimates(x, family):
    """CR1 estimate of uncertainty of a row mean, including repeated owner roles."""
    labels, f = np.unique(family, return_inverse=True)
    average = float(x.mean())
    if len(labels) < 2:
        return [average, None]
    residual = np.bincount(f, x - average)
    se = np.linalg.norm(residual) / len(x) * np.sqrt(len(labels) / (len(labels) - 1))
    return [average, float(se)]


def summarize(values, names, family, live, keep):
    choose = keep & live
    result = dict(n=int(keep.sum()), retained=int(choose.sum()), families=len(np.unique(family[keep])))
    require(result["n"] > 0, "empty stratum")
    joint = names.index("joint")
    heads = {}
    for i, name in enumerate(names):
        report = {}
        for key, block in values.items():
            subset = choose if key == "conditional" else keep
            if not subset.any():
                continue
            report[key] = estimates(block[i, subset], family[subset])
            if i != joint and key in ("rr", "nll", "conditional"):
                report["joint_minus_" + key] = estimates(
                    block[joint, subset] - block[i, subset], family[subset]
                )
        if choose.any():
            report["retained_rr"] = estimates(values["rr"][i, choose], family[choose])
        heads[name] = report
    result["heads"] = heads
    if "reject" in values:
        probability = values["reject"][joint, keep]
        bins = np.minimum((10 * probability).astype(int), 9)
        result["unpaid_rate"] = float((~live[keep]).mean())
        result["reliability"] = {
            int(j): [
                int((bins == j).sum()),
                float(probability[bins == j].mean()),
                float((~live[keep][bins == j]).mean()),
            ]
            for j in np.unique(bins)
        }
    return result


def slates(x, axis):
    """Rebuild signed sampler indices, then complete the missing unpaid withdrawal stratum."""
    role, owner, target, pos = task.examples(x)
    for key, value in dict(role=role, owners_expanded=owner, target=target, position=pos).items():
        require(sha(value) == axis[key], "changed training " + key)
    held = x.held[owner]
    role, owner, target, pos = (a[held] for a in (role, owner, target, pos))
    require(np.bincount(role).tolist() == axis["validation"] == [4339, 560, 379, 514], "changed roles")
    leading = x.held & (x.original >= 0) & (x.original < 15)
    withdrawn = (role == 1) | (role == 2)
    missing = leading.copy()
    missing[owner[withdrawn]] = False
    extra = np.flatnonzero(missing)
    full = x.view(np.where(missing, x.original + 1, 0))
    require(len(extra) == 2592 and (full.target[extra] == task.WIDTH).all(), "recovered excluded rows")
    return (
        np.r_[role, np.full(len(extra), 4, np.int8)],
        np.r_[owner, extra],
        np.r_[target, full.target[extra]],
        np.concatenate((pos, full.position[extra])),
    )


def predict(net, table, scans, owner, position, council=None):
    """Reuse geometry and view 0. No targets or source identities enter the readers."""
    pos = torch.as_tensor(position, device="cuda")
    ids = torch.as_tensor(owner, device="cuda")
    n, k = pos.shape
    lengths = table.lengths(pos.flatten()).view_as(pos)
    require(torch.equal(lengths > 0, pos >= 0), "unsupported geometry")
    largest = lengths.amax(1)
    widths = old.base.BUCKETS
    bins = torch.bucketize(largest, torch.tensor(widths, device="cuda"))
    counts = bins.bincount(minlength=len(widths)).tolist()
    names = HEADS if council is None else DB
    out = torch.empty((len(names), n, k), device="cuda")
    outside = torch.empty(n, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for width, group in zip(widths, bins.argsort().split(counts), strict=True):
            for q in group.split(task.BATCH):
                if not len(q):
                    continue
                g = table.gather(pos[q].flatten(), width)
                x = scans.get(ids[q], 0)
                s = net.measurements(x)
                z = net.molecules(g)
                if council is None:
                    full = net.scores(z, s, controls=True)
                    query = s.query.clone()
                    query[..., 3] = 0
                    blank = net.scores(z, s._replace(query=query))[2]
                    reject = net.outside(16 * s.vector).squeeze(-1).float()
                    outside[q] = task.flow.decision(full[2], pos[q] >= 0, reject)[:, -1]
                    values = (*full, blank)
                else:
                    base = council.scores(council.molecules(g), council.measurements(x))[2]
                    values = (base, net.scores(z, s)[2])
                out[:, q] = torch.stack(values).masked_fill(pos[q][None] < 0, 0)
    return out.cpu().numpy(), outside.cpu().numpy() if council is None else None


def groups(role, owner, bank):
    intact = role == 0
    original = bank.original[owner]
    return dict(
        scheduled=role < 4,
        intact=intact,
        matched=intact & (original < 128),
        missing=intact & (original == 128),
        natural=intact & ~bank.indexed[owner],
        leading=intact & (original < 15),
        withdrawals=(role == 1) | (role == 2) | (role == 4),
        recovered=role == 1,
        unpaid=(role == 2) | (role == 4),
        sampled_unpaid=role == 2,
        control=role == 3,
    )


def audit(result, signed):
    selected = signed["epochs"][signed["selected"] - 1]["val"]
    joint = result["scheduled"]["heads"]["joint"]
    require(
        selected["owners"] == result["scheduled"]["n"]
        and abs(joint["rr"][0] - selected["values"][0]) < 0.0005
        and abs(joint["nll"][0] - selected["values"][1]) < 0.001,
        "transport replay drift",
    )
    for r, name in enumerate(("intact", "recovered", "sampled_unpaid", "control")):
        n, rr, count = selected["roles"][str(r)]
        cell = result[name]
        require(
            n == cell["n"]
            and count == cell["retained"]
            and abs(rr - cell["heads"]["joint"]["rr"][0]) < 0.002,
            "role replay drift",
        )


@torch.inference_mode()
def run(pin, scope):
    start = perf_counter()
    signed = read_receipt(task.ROOT / "fit.json", pin)
    legacy = read_receipt(old.train.ROOT / "fit.json", COUNCIL)
    path = task.ROOT / "model.pt"
    require(signed["binding"] == task.binding() and signed["model"] == digest(path), "changed model")
    council = old.load_model(COUNCIL)
    net = task.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().cuda()
    x = task.bank.load(task.PIN)
    menu, y = old.base.menus.fit()
    require(
        legacy["axis"] == menu.identity()
        and all(signed["axis"][k] == v for k, v in menu.identity().items() if k != "role")
        and np.array_equal(x.owners, menu.owners)
        and np.array_equal(x.original, np.where(y.target < 0, 128, y.target))
        and np.array_equal(x.family, y.family)
        and np.array_equal(x.held, y.held),
        "changed families or menus",
    )
    role, owner, target, pos = slates(x, signed["axis"])
    masks = groups(role, owner, x)
    m = masks["matched"]
    db = pos[m, :128]
    require(
        m.sum() == 4008
        and np.array_equal(owner[m], np.flatnonzero(y.validation))
        and np.array_equal(db >= 0, menu.valid[owner[m]])
        and np.array_equal(target[m], y.target[owner[m]])
        and np.array_equal(db, np.where(db >= 0, owner[m, None] * task.bank.STRIDE + np.arange(128), -1)),
        "unmatched Council challenge",
    )
    cert = read_receipt(task.geo.ROOT / "verify.json", task.VERIFIED)
    require(
        cert["program"] == digest(task.geo.__file__)
        and cert["guided"] == task.bank.G == task.geo.G
        and cert["local"] == task.bank.H == task.geo.H
        and task.geo.STRIDE == task.bank.STRIDE,
        "wrong geometry",
    )
    base = old.base.graphs.load("fit", old.base.graphs.PINS["fit"], menu)
    del menu, y
    table = task.geo.join(task.geo.sources(old.recipe.inputs(base, "fit")))
    del base
    physical = old.base.scans.load("fit")
    require(np.array_equal(physical.owners, x.owners), "changed scans")
    scans = old.base.quadrature.Quadrature(physical, "cuda")
    del physical
    ready = perf_counter()
    common, _ = predict(net, table, scans, owner[m], db, council)
    scored = perf_counter()
    scores, outside = predict(net, table, scans, owner, pos)
    done = perf_counter()
    families = x.family[owner]
    live = target < task.WIDTH
    values = measurements(scores, pos >= 0, target, outside)
    result = {name: summarize(values, HEADS, families, live, keep) for name, keep in masks.items()}
    audit(result, signed)
    closed = measurements(common, db >= 0, target[m])
    db_report = summarize(closed, DB, families[m], live[m], live[m])
    ref = legacy["epochs"][legacy["selected"] - 1]["val"]["values"]
    a = db_report["heads"]["council"]
    require(abs(a["rr"][0] - ref[2]) < 0.0005 and abs(a["conditional"][0] - ref[5]) < 0.001, "Council drift")
    paired = estimates(values["rr"][HEADS.index("joint"), m] - closed["rr"][DB.index("joint")], families[m])
    for key, record in {"db": db_report, **result}.items():
        print(key, record["n"], record["retained"], record["heads"]["joint"]["rr"], flush=True)
    io = task.bank.guided.io
    payload = io.save(
        task.ROOT / "held.npz",
        owner=owner,
        role=role,
        positions=pos,
        target=target,
        scores=scores,
        outside=outside,
        db_rows=np.flatnonzero(m),
        db_scores=common,
    )
    io.publish(
        task.ROOT / "held.json",
        scope,
        code=digest(__file__),
        fit=pin,
        council=COUNCIL,
        sha256=payload,
        db=db_report,
        db_heads=DB,
        heads=HEADS,
        result=result,
        mixed_minus_db_rr=paired,
        seconds=dict(
            load=ready - start, db=scored - ready, mixed=done - scored, total=perf_counter() - start
        ),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(sys.argv[1], scope)
