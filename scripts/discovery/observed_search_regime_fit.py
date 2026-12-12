"""One conditional acquisition model over complete, nonuniform owner risk sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search_crossfit as cf
from scripts.discovery import observed_search_crossfit_values as offset
from scripts.discovery import observed_search_regime_project as measured
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PILOT = "f3f5d6889968b9c4a65cac5eb35b2bc8e8b81b7e2f664b142c33a97359b25808"
FULL = "ce08f748809730addce4a7685d39a1d1b9abfa17797bab1346d64a4926287747"
ROOT = measured.ROOT.parent
ARMS = ("fixed", "declared", "even", "signed", "reflected")
PHYSICAL = measured.model


def binding():
    return dict(
        schema="casmi.discovery.signed.acquisition.v1",
        responses=measured.binding(),
        code=data.digest(__file__),
        solver=data.digest(model.__file__),
        offset=data.digest(offset.__file__),
        pilot=PILOT,
        complete=FULL,
        arms=list(ARMS),
        allow_promotion=False,
    )


def aggregate(parts, weights, index=None, *, curvature=True):
    """Sum exact disjoint group moments, with one coefficient penalty overall."""
    prior = 0.5 * weights.square().sum()
    objective = prior * (1 - len(parts))
    if curvature:
        grad = weights * (1 - len(parts))
        hessian = torch.eye(len(weights), dtype=weights.dtype, device=weights.device) * (1 - len(parts))
    for source, problem in parts:
        x = source if index is None else source.index_select(1, index)
        if curvature:
            local, g, h = model.derivatives(x, problem, weights)
            grad.add_(g)
            hessian.add_(h)
        else:
            local = model.evaluate(x, problem, weights)
        objective += local
        del x
    if curvature:
        return objective, grad, hessian
    return objective


def solve(parts, columns, n):
    width = parts[0][0].size(1)
    device = parts[0][0].device
    index = None if columns is None else torch.tensor(columns, device=device, dtype=torch.long)
    weights = torch.zeros(width if columns is None else len(columns), dtype=torch.float64, device=device)
    trace = []
    for _ in range(24):
        loss, grad, hessian = aggregate(parts, weights, index)
        step = torch.linalg.solve_ex(hessian, grad).result
        decrement = float(step @ grad)
        require(0 <= decrement < float("inf"), "invalid conditional covariance")
        trace.append(dict(loss=float(loss) / n, decrement=decrement / n))
        if decrement / n < 1.0e-8:
            break
        fraction = 1.0
        while fraction >= 1 / 256:
            updated = weights - fraction * step
            current = aggregate(parts, updated, index, curvature=False)
            if current <= loss - 0.01 * fraction * decrement:
                weights = updated
                trace[-1]["step"] = fraction
                break
            fraction *= 0.5
        else:
            require(decrement / n < 5.0e-7, "unresolved covariance")
            break
    else:
        raise ValueError("incomplete likelihood fit")
    if index is not None:
        weights = torch.zeros(width, dtype=torch.float64, device=device).index_copy_(0, index, weights)
    return weights, trace


def training_targets():
    root, record = cf.issued.receipt("fit")
    path = root / "target"
    require(data.digest(path) == record["files"]["target"], "wrong training labels")
    target = np.memmap(path, dtype="<i4", mode="r")
    require(len(target) == 70902 and int(np.sum(target >= 0)) == 70901, "wrong target count")
    return target


def assign(native, full, declared, target):
    src = np.r_[0, native.cumsum()]
    dest = np.r_[0, full.cumsum()]
    require(
        src[-1] == len(declared)
        and len(full) == len(native) == len(target)
        and np.all((target >= -1) & (target < native)),
        "inconsistent target layout",
    )
    answer = np.full(len(target), -1, np.int64)
    keep = target >= 0
    answer[keep] = declared[src[:-1][keep] + target[keep]] - dest[:-1][keep]
    require(np.all((answer[keep] >= 0) & (answer[keep] < full[keep])), "misplaced owner truth")
    return answer


def blocks(counts, width):
    x = np.r_[0, counts.cumsum()]
    i = 0
    while i < len(counts):
        j = max(i + 1, int(np.searchsorted(x, x[i] + width, side="right") - 1))
        yield slice(i, j), slice(x[i], x[j])
        i = j


def inputs(pin):
    measurements, _, meta = measured.load(pin, "fit")
    counts, groups, channels = measured.fit_axis()
    price, _ = measured.control.receipt(measured.PRODUCTS)
    all_cost = offset.load_values(measured.PRODUCTS, price["input"], len(groups))
    source = measured.stream.fit_routes.ROOT / price["input"] / "evidence"
    require(not source.is_symlink() and data.digest(source) == price["axes"]["evidence"], "changed base mass")
    evidence = np.memmap(source, mode="r", dtype="<f8")
    n = meta["owners"]
    counts = counts[:n]
    rows = int(counts.sum())
    groups = groups[:rows]
    declared = np.flatnonzero(channels[:rows] & 1)
    baseline = measured.control.columns()
    native = baseline.counts[:n]
    original = training_targets()[:n]
    require(
        rows == len(measurements)
        and data.sha(counts) == meta["counts"]
        and data.sha(groups) == meta["groups"]
        and np.array_equal(baseline.group[: len(declared)], groups[declared])
        and np.array_equal(baseline.evidence[: len(declared)], evidence[declared].astype(np.float32)),
        "different signed physical opportunities",
    )
    target = assign(native, counts, declared, original)
    grid = measured.observation.obs.catalogue()
    banned = measured.observation.obs.exclusions("fit")
    start = grid.off[:-1]
    visible = grid.reps - (np.searchsorted(banned, start + grid.reps) - np.searchsorted(banned, start))
    require((visible > 0).all(), "empty formula retained")
    return (
        measurements,
        counts,
        groups,
        visible,
        evidence[:rows],
        all_cost[:rows],
        target,
        native,
        declared,
        original,
    )


def upload(x):
    return torch.as_tensor(x, device="cuda")


def design(pin):
    started = perf_counter()
    values, counts, groups, visible, evidence, products, target, original, declared, answer = inputs(pin)
    t = cf.fit.timing()
    parts = []
    stage = []
    retained = []
    capacity = 3_250_000
    inventory = upload(visible.astype(np.float32)).log()
    for a, b in blocks(counts, capacity):
        matrix = upload(values[b]).float()
        base = inventory.index_select(0, upload(groups[b].copy())) + upload(evidence[b].astype(np.float32))
        fixed = base + upload(products[b].copy())
        parts.append((matrix, cf.likelihood(fixed, upload(counts[a].astype(np.int64)), upload(target[a]))))
        i, j = np.searchsorted(declared, [b.start, b.stop])
        idx = upload(declared[i:j] - b.start)
        stage.append(matrix.index_select(0, idx))
        retained.append(fixed.index_select(0, idx))
    native = cf.likelihood(
        torch.cat(retained), upload(original.astype(np.int64)), upload(answer.astype(np.int64))
    )
    info = dict(
        n=len(counts),
        active=int((target >= 0).sum()),
        total=len(values),
        declared=len(declared),
        blocks=len(parts),
        setup=t - started,
        upload=cf.fit.timing() - t,
    )
    return parts, [(torch.cat(stage), native)], info


def parameters(parts, declared, info):
    settings = (("declared", declared, None), ("even", parts, PHYSICAL.EVEN), ("signed", parts, None))
    output = {}
    models = {}
    for name, matrices, idx in settings:
        start = cf.fit.timing()
        weights, trace = solve(matrices, idx, info["active"])
        output[name] = dict(weights=weights.tolist(), trace=trace, elapsed=cf.fit.timing() - start)
        print(name, trace[0], trace[-1], output[name]["elapsed"], flush=True)
        models[name] = weights.float()
    sign = torch.ones(PHYSICAL.WIDTH, device="cuda")
    sign[list(PHYSICAL.SIGNED)] = -1
    return torch.stack(
        (models["declared"], models["even"], models["signed"], models["signed"] * sign), 1
    ), output


def price(x, controls, w):
    out = torch.cat((controls[:, 0:1], x @ w), 1)
    if out.size(1) != len(ARMS):
        raise ValueError("different score channels")
    return out


@torch.inference_mode()
def issue(scope, profile):
    code = binding()
    pin = PILOT if profile else FULL
    parts, native, summary = design(pin)
    print(summary, cf.fit.gpu(), flush=True)
    weights, coefficients = parameters(parts, native, summary)
    del parts, native
    roles = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        if not profile:
            for role in measured.observation.chemistry.PINS:
                x, controls, info = measured.load(pin, role)
                y = price(upload(x).float(), upload(controls), weights).cpu().numpy()
                require(np.isfinite(y).all(), "nonfinite acquisition evidence")
                path = stage / (role + ".npy")
                np.save(path, y, allow_pickle=False)
                roles[role] = dict(axes=info, sha256=data.digest(path))
        require(code == binding(), "changed issuer")
        doc = dict(
            proof=code,
            source=pin,
            coefficients=coefficients,
            summary=summary,
            roles=roles,
            gpu=cf.fit.gpu(),
            usage=usage.process(),
            scope=scope.report(),
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        digest = data.digest(path)
        stage.rename(ROOT / ("fit-profile" if profile else "fit"))
    print(digest, doc["gpu"], doc["usage"], doc["scope"], flush=True)


def load(pin):
    p = ROOT / "fit" / "receipt.json"
    require(p.absolute() == p.resolve() and data.digest(p) == pin, "wrong likelihood release")
    doc = json.loads(p.read_bytes())
    require(
        doc["proof"] == binding() and doc["source"] == FULL and doc["summary"]["n"] == 70902,
        "different model release",
    )
    return doc


def increments(pin, role, routes):
    doc = load(pin)["roles"][role]
    counts = np.bincount(routes.owner, minlength=len(routes.unknown)).astype(np.int32)
    path = ROOT / "fit" / (role + ".npy")
    require(
        doc["axes"]["groups"] == data.sha(routes.group)
        and doc["axes"]["counts"] == data.sha(counts)
        and not path.is_symlink()
        and data.digest(path) == doc["sha256"],
        "unexpected role or costs",
    )
    values = np.load(path, allow_pickle=False)
    require(
        values.shape == (len(routes.owner), len(ARMS)) and values.dtype == np.float32, "wrong score shape"
    )
    return {a: values[:, i] for i, a in enumerate(ARMS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.profile)
