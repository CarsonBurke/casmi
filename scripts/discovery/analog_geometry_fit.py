"""Calibrate a local similarity response conditional on the eight matched structures."""

import json
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize

from casmi import usage
from scripts.discovery import analog_geometry_kernel as kernel
from scripts.discovery import fit_routes_target, reader_fit_gap
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = kernel.ROOT
PROFILE = "40136247d0c871bdbe1f73ab38bbc5f5ea0c08648099b5769fdc2d0533f8a95b"
GEOMETRY = "aeb55c046cfa1d9aeb567540f881a25622c1ab5c193154f686a4b1c8110b089a"
FIT = "66528538df9249b5e820729ab915daceffba9600819b59585e2a62ce1c10336a"
ARMS = ("base", "weighted", "independent", "conditional", "standalone", "reverse")
PAIRS = tuple((k, "base") for k in ARMS[1:-1]) + tuple(
    ("conditional", k) for k in ("weighted", "independent", "reverse")
)
TILE = 2048
N = kernel.SIZES[0]
RIDGE = 10.0
JITTER = 0.1


def read():
    doc = kernel.load("geometry", GEOMETRY)
    require(doc["source"] == PROFILE, "geometry profile mismatch")
    kernel.load("profile", PROFILE)
    with np.load(ROOT / "profile.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("sid", "groups", "owners", "rows", "features", "gram")}
    require(sha(data["sid"]) == doc["sid"], "changed offered drawings")
    path = reader_fit_gap.ROOT / "receipt.json"
    require(digest(path) == FIT, "unknown 40469 training replay")
    report = json.loads(path.read_bytes())
    require(
        report["policy"]["menu"] == kernel.FIT
        and report["fit"] == reader_fit_gap.FIT
        and digest(path.with_name("scores.npz")) == report["tape"],
        "unknown training scores",
    )
    with np.load(path.with_name("scores.npz"), allow_pickle=False) as f:
        base = f["scalar"]
    require(sha(base) == report["scalar"], "changed scalar")
    labels = fit_routes_target.load(report["policy"]["target"])
    require(labels.menu == kernel.FIT and len(labels.target) == N, "wrong training menu")
    path = kernel.scalar.ROOT / "receipt.json"
    require(digest(path) == kernel.SCALAR, "wrong production receipts")
    reports = json.loads(path.read_bytes())["reports"]
    tests = []
    offset = N
    for j, role in enumerate(kernel.ROLES[1:], 1):
        key = f"{role}_{role}"
        path = path.with_name(key + ".npz")
        require(
            digest(path) == reports[key]["sha"] and data["owners"][j] == reports[key]["owners"], "bad test"
        )
        with np.load(path, allow_pickle=False) as f:
            z = f["energy"][:, : kernel.K]
            require(
                np.array_equal(f["sid"][:, : kernel.K], data["sid"][offset : offset + len(z)]), "wrong slots"
            )
            tests.append(np.where(np.isfinite(z), z, 0.0))
            offset += len(z)
    return data, base, labels.target, np.vstack(tests)


def feature(geometry, gram, signals, active, *, reverse=False):
    """For every candidate predict observed agreements under five local covariance models."""
    direct, shift, carrier, _, coarse = signals.unbind(2)
    weight = (direct + shift) * coarse
    normalized = weight / torch.where(weight.sum(1, keepdim=True) > 0, weight.sum(1, keepdim=True), 1.0)
    y = torch.stack((normalized, direct, shift, carrier, torch.sqrt(weight)), dim=-1)
    if reverse:
        i = torch.arange(y.size(1), device=y.device)
        order = torch.where(active, active.sum(1, keepdim=True) - 1 - i, i)
        y = torch.gather(y, 1, order[:, :, None].expand_as(y))
    k = geometry.permute(0, 3, 1, 2)
    g = gram.permute(0, 3, 1, 2)
    covariance = g + JITTER * torch.eye(k.size(-1), device=k.device, dtype=k.dtype)
    precision = torch.linalg.inv_ex(covariance)[0]

    def channels(a):
        projection = a @ y[:, None]
        return torch.cat((projection, (a * k).sum(-1, keepdim=True)), dim=-1).transpose(1, 2).flatten(2)

    return channels(k), channels(k @ precision)


def fit(x, baseline, target):
    """Capture objective and analytic gradient together. Optimize only 1 or 30 coefficients."""
    live = torch.isfinite(baseline)
    center = (x * live[:, :, None]).sum(1) / live.sum(1, keepdim=True)
    x.sub_(center[:, None, :])
    x.masked_fill_(~live[:, :, None], 0)
    x = x.flatten(0, 1)
    scale = (x.square().sum(0) / live.sum()).sqrt()
    require((scale > 0).all().item(), "constant channel")
    x.div_(scale)
    theta = torch.zeros(x.size(1), device=x.device)
    row = torch.arange(len(target), device=x.device)
    truth = x.view(*baseline.shape, -1)[row, target].sum(0, dtype=torch.float64)

    def evaluate():
        z = (x @ theta).view_as(baseline) + baseline
        logp = z.log_softmax(dim=1)
        loss = -logp[row, target].sum(dtype=torch.float64) + 0.5 * RIDGE * theta.double().square().sum()
        expected = torch.bmm(logp.exp()[:, None], x.view(*baseline.shape, -1)).squeeze(1)
        grad = expected.sum(0, dtype=torch.float64) - truth + RIDGE * theta.double()
        return torch.cat((loss[None], grad))

    graph = torch.cuda.CUDAGraph()
    evaluate()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        value = evaluate()
    history = []

    def objective(t):
        theta.copy_(torch.from_numpy(t))
        graph.replay()
        result = value.cpu().numpy()
        history.append(float(result[0]))
        return float(result[0]), result[1:].copy()

    start = perf_counter()
    result = minimize(
        objective,
        np.zeros(len(theta)),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-8, gtol=1e-5, maxcor=30, maxls=40),
    )
    require(result.success and np.isfinite(result.x).all(), "failed fit: " + str(result.message))
    params = result.x / scale.cpu().numpy()
    report = dict(
        first=history[0],
        last=float(result.fun),
        evaluations=result.nfev,
        gradient=float(np.linalg.norm(result.jac)),
        seconds=perf_counter() - start,
        coefficients=params.tolist(),
        scales=scale.cpu().tolist(),
    )
    return params, report


def issue():
    data, train, target, held = read()
    ok = data["sid"] >= 0
    keep = np.flatnonzero(target < kernel.K)
    require(len(keep) == 65960 and ok[keep, target[keep]].all(), "incorrect target authority")
    n = len(data["rows"])

    def upload(x):
        return torch.as_tensor(x, device="cuda")

    start = perf_counter()
    with np.load(ROOT / "geometry.npz", allow_pickle=False) as f:
        geometry = upload(f["geometry"])
    gram = upload(data["gram"]).float() / kernel.SCALE
    signals = upload(data["features"])
    active = upload(data["rows"] >= 0)
    current = [torch.empty((n, kernel.K, 30), device="cuda") for _ in range(2)]
    for i in range(0, n, TILE):
        s = slice(i, i + TILE)
        raw = feature(geometry[s].float() / kernel.SCALE, gram[s], signals[s], active[s])
        for dest, src in zip(current, raw, strict=True):
            dest[s] = src
    reverse = feature(geometry[N:].float() / kernel.SCALE, gram[N:], signals[N:], active[N:], reverse=True)[1]
    del geometry, gram, signals, active, raw
    torch.cuda.synchronize()
    print("projection", perf_counter() - start, usage.process(), flush=True)
    independent, conditional = current
    outputs = {"base": held}
    reports = {}
    z = upload(np.where(ok[keep], train[keep], -np.inf))
    y = upload(target[keep].astype(np.int64))
    fit_rows = upload(keep)
    for arm, x in (
        ("weighted", independent[:, :, 24:25]),
        ("independent", independent),
        ("conditional", conditional),
        ("standalone", conditional),
    ):
        solo = arm == "standalone"
        base = torch.where(z.isfinite(), 0.0, z) if solo else z
        params, meta = fit(x[fit_rows], base, y)
        reports[arm] = meta
        print(arm, {k: v for k, v in meta.items() if k not in ("coefficients", "scales")}, flush=True)
        outputs[arm] = np.where(
            ok[N:], (0 if solo else held) + (x[N:].double() @ upload(params)).cpu().numpy(), 0.0
        )
        if arm == "conditional":
            outputs["reverse"] = np.where(
                ok[N:], held + (reverse.double() @ upload(params)).cpu().numpy(), 0.0
            )
    require(set(outputs) == set(ARMS) and all(np.isfinite(z).all() for z in outputs.values()), "bad scores")
    with (ROOT / "fit.npz").open("xb") as f:
        np.savez(
            f,
            **outputs,
            sid=data["sid"][N:],
            groups=data["groups"][N:],
            owners=data["owners"][1:],
            strong=data["features"][N:, :, :2].max((1, 2)) >= 0.5,
        )
    return dict(
        arms=list(ARMS),
        contrasts=list(PAIRS),
        fit=FIT,
        geometry=GEOMETRY,
        profile=PROFILE,
        sha=digest(ROOT / "fit.npz"),
        issuer=digest(__file__),
        optimization=reports,
        retained=len(keep),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    path = ROOT / "fit.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2)
    print(digest(path), result["reserved"], result["scope"], result["process"])
