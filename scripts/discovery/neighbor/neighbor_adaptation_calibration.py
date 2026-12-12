"""Listwise empirical analog likelihood with distance-stratified shrinkage."""

import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import neighbor_adaptation_calibration_data as data
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "b8c813350033d86fc28bba7f099a08746d4f25e179bd962a100a2c553ed636ae"
ROOT = data.ROOT
base = data.base
NAME = "neighbor_calibration"
CHALLENGE_CONTROLS = ("weak", "permuted", "negative", "scalar")
ARMS = base.contest.names(sys.modules[__name__])
BOUNDARIES = (0.25, 0.40)
RIDGE = 50.0
SYMMETRIC = 9


def design(signal, kernel, valid, reverse=False):
    z = kernel.astype(float)
    direct, loss, carrier, count, _ = signal.astype(float).transpose(2, 0, 1)
    strength = direct + loss
    live = (strength > 0) & (z.max(2) < 0.999999)
    width = np.maximum(1, live.sum(1, keepdims=True))
    rank = np.maximum(1, np.cumsum(live, axis=1))
    if reverse:
        order = np.argsort(~live, kind="stable", axis=1)
        col = order[np.arange(len(z))[:, None], width - rank]
        z = z[np.arange(len(z))[:, None], col]
    z *= live[:, :, None]
    f = np.maximum(0.0, z - 0.20)
    reach = z.max((1, 2))
    raw = strength**2 * np.minimum(1.0, count / 5.0) * live

    def vote(weight, s=z):
        return np.einsum("ij,ijk->ik", weight, s)

    score = 8 * vote(raw) / np.sqrt(1.0 + (raw**2).sum(1, keepdims=True))
    average = z.sum(1) / width
    high = z.max(1)
    sa = (strength * live).sum(1, keepdims=True) / width
    top = (strength * live).max(1, keepdims=True)
    variance = (z * z).sum(1) / width - average**2
    soft = np.log1p(np.expm1(8 * z).sum(1) / width) / 8.0
    features = [
        average,
        high,
        f.sum(1) / width,
        np.sqrt(np.maximum(variance, 0.0)),
        high - soft,
        sa * average,
        sa * high,
        top * average,
        top * high,
    ]
    require(len(features) == SYMMETRIC, "feature drift")
    for affinity in (raw, direct, loss, carrier, 1.0 / rank, np.exp(10 * (strength - top)), np.log1p(count)):
        w = affinity * live
        w = (w - w.sum(1, keepdims=True) * live / width) / width
        features.extend([vote(w), vote(w, f)])
    features.append(score)
    x = np.stack(features, axis=2)
    x -= ((x * valid[:, :, None]).sum(1) / np.maximum(1, valid.sum(1, keepdims=True)))[:, None, :]
    x *= valid[:, :, None]
    return x, score, reach


def fit(x, anchor, target):
    n, w, d = x.shape
    scale = np.maximum(0.001, np.sqrt(np.einsum("ijk,ijk->k", x, x) / (n * w)))
    a = (x / scale).reshape(-1, d)
    y = np.arange(n)
    actual = a.reshape(n, w, d)[y, target].sum(0)
    coef = np.zeros(d)

    def objective(beta):
        logits = anchor + (a @ beta).reshape(n, w)
        return float((logsumexp(logits, axis=1) - logits[y, target]).sum() + 0.5 * RIDGE * (beta @ beta))

    start = prior = objective(coef)
    t = perf_counter()
    steps = 0
    for steps in range(1, 17):
        p = softmax(anchor + (a @ coef).reshape(n, w), axis=1)
        expected = np.einsum("ij,ijk->ik", p, a.reshape(n, w, d))
        grad = expected.sum(0) - actual + RIDGE * coef
        hess = a.T @ (p.reshape(-1, 1) * a) - expected.T @ expected + RIDGE * np.eye(d)
        update = np.linalg.solve(hess, grad)
        if grad @ update < 1.0e-6:
            break
        for k in range(20):
            cand = coef - update * 2.0 ** (-k)
            loss = objective(cand)
            if loss < prior:
                coef, prior = cand, loss
                break
        else:
            raise ValueError("no reducing step")
    require(grad @ update < 1.0e-5 and np.isfinite(coef).all(), "nonconverged")
    return coef / scale, dict(n=n, start=start / n, end=prior / n, steps=steps, elapsed=perf_counter() - t)


def train():
    spec = read_receipt(ROOT / "calibration_data.json", PIN)
    require(
        spec["binding"] == data.binding() and not spec["allow_evaluation"] and not spec["allow_promotion"],
        "different training inputs",
    )
    raw = data.archive.load(ROOT / "calibration_data.npz", spec["payload"])
    z, _, reach = design(raw.signal, raw.similarity, np.ones_like(raw.price, dtype=bool))
    distance = np.searchsorted(BOUNDARIES, reach, side="right")
    require(np.bincount(distance).tolist() == spec["distances"], "interval boundaries")
    models = {}
    stats = {}
    schemes = dict(
        joint=(slice(None), raw.teacher),
        graph=(slice(SYMMETRIC), raw.teacher),
        isolated=(slice(SYMMETRIC, -1), raw.teacher),
        blind=(slice(None), np.zeros_like(raw.teacher)),
        weak=(slice(None), raw.price),
        scalar=(slice(-1, None), raw.teacher),
    )
    models["pooled"], stats["pooled"] = fit(z, raw.teacher, raw.target)
    print("pooled", stats["pooled"], usage.process(), flush=True)
    for band in range(3):
        take = distance == band
        for name, (cols, price) in schemes.items():
            v, info = fit(z[take, :, cols], price[take], raw.target[take])
            if name not in models:
                models[name] = np.zeros((3, z.shape[2]))
            models[name][band, cols] = v
            stats[f"{name}{band}"] = info
        print(
            "distance", band, stats[f"joint{band}"], models["scalar"][band, -1], usage.process(), flush=True
        )
    return models, stats


def prices(models, kernel, features, valid):
    x, raw, reach = design(features, kernel, valid)
    y, _, _ = design(features, kernel, valid, reverse=True)
    distance = np.searchsorted(BOUNDARIES, reach, side="right")

    def score(name, values=x, cols=slice(None)):
        return np.einsum("ijk,ik->ij", values[:, :, cols], models[name][distance, cols])

    joint = score("joint")
    arms = dict(
        graph=score("graph"),
        **{"global": x @ models["pooled"]},
        joint=joint,
        independent=raw,
        uniform=score("joint", cols=slice(SYMMETRIC)),
        isolated=score("isolated"),
        blind=score("blind"),
        weak=score("weak"),
        permuted=score("joint", y),
        negative=-joint,
        scalar=score("scalar"),
    )
    require(
        tuple(arms) == ARMS and np.allclose(x[:, :, :SYMMETRIC], y[:, :, :SYMMETRIC], atol=1e-7),
        "bad assignment control",
    )
    tape = np.stack(list(arms.values()))
    require(np.isfinite(tape).all() and not tape[:, ~valid].any(), "bad support")
    return tape, reach


def reference(pool, proof):
    menu, y = base.retrieval.inputs.fit()
    train = np.flatnonzero(y.train)
    require(sha(train) == proof["training"] and sha(menu.owners) == proof["owners"], "changed reference")
    root = base.build.graphs.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", base.build.graphs.PINS["fit"])
    require(doc["menu"] == menu.identity(), "changed structures")
    index = base.build.read(root, doc, "index", "<i4", tuple(doc["shape"]))
    selected = index[train, y.target[train]]
    position = np.full(len(menu.owners), -1, np.int32)
    position[train] = np.arange(len(train))
    del menu, y, index
    return base.encode(pool, base.build.native(pool, root, doc), selected[:, None]), position


def run(pool, models):
    spec = read_receipt(ROOT / "neighbors.json", base.PIN)
    require(
        spec["binding"] == base.retrieval.binding()
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"],
        "exposure drift",
    )
    src = data.archive.load(ROOT / "neighbors.npz", spec["payload"])
    d, position = reference(pool, spec)
    outputs = {}
    panels = {}
    for role, rows, pos, anchor, raw, geometry in base.axes.axes(pool):
        key = "history" if role == "w1" else role
        require(spec["panels"][key]["owners"] == sha(raw.owners[rows]), "changed queries")
        neighbors = getattr(src, key + "_neighbors")
        features = getattr(src, key + "_features")
        refs = np.where(neighbors >= 0, position[neighbors], -1)
        require(np.array_equal(refs >= 0, neighbors >= 0), "wrong donor")
        q = base.encode(pool, geometry[1], geometry[0])
        similarity = base.kernel(pool, q, d, refs)[:, :, 0]
        tape, reach = prices(models, similarity, features, pos >= 0)
        outputs[role] = tape
        outputs[role + "_reach"] = reach
        panels[role] = dict(
            identity=base.contest.panel_identity(pos, anchor),
            distance=np.histogram(reach, [0.0, *BOUNDARIES, 1.0])[0].tolist(),
            amplitude=np.quantile(np.ptp(tape[2], axis=1), [0.5, 0.9, 0.99, 1.0]).tolist(),
        )
        print(role, panels[role]["distance"], panels[role]["amplitude"], flush=True)
        del geometry, raw, q
    return outputs, panels


def binding():
    return dict(data=PIN, parents=data.binding(), program=digest(__file__), arms=list(ARMS))


if __name__ == "__main__":
    receipt = binding()
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(4, grant())) as pool,
        threadpool_limits(limits=min(4, grant()), user_api="blas"),
    ):
        models, stats = train()
        outputs, panels = run(pool, models)
        require(binding() == receipt, "changed issuer")
        payload = data.archive.save(ROOT / "calibration.npz", **outputs)
    data.archive.publish(
        ROOT / "calibration.json",
        scope,
        binding=receipt,
        payload=payload,
        panels=panels,
        fits=stats,
        models={k: v.tolist() for k, v in models.items()},
        allow_promotion=False,
        allow_evaluation=False,
    )
