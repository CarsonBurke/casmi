"""Freeze sensitivity of the directed reader before observing any labels.

The code reuses the trained root and mark maps. Every intervention shares the
original assignment tape. A score for a drawing depends only on that drawing
and query, so gradients of their sum give independent input derivatives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import cleavage, cleavage_features, cleavage_pack
from casmi.inverse.cleavage import neighbours, pool
from scripts.discovery import cleavage_base, cleavage_fit, cleavage_issue, rel_reader_data
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "815a2128e5d787efc0eaddb77fa69a28de1bcc8aa671d46c7fc2596bd7639dfe"
PINS = {
    "receiver": "754b5f67d19ad0f6f0d4a1b7f58b0d47dc45c0914822047177c8c24b65e002ca",
    "historical": "2e722265c21536548272513780cbc3789669da2390ad200f4e2b69b197ec23fb",
}
ROOT = Path("data/tmp/discovery_cleavage_audit_20261212")
ARMS = (
    "paired",
    "binary",
    "unit_event",
    "absence_only",
    "no_absence",
    "uniform_rate",
    "exchange_root",
    "exchange_inventory",
    "reverse",
    "exact_mass",
    "no_intensity",
    "ce40",
    "h_mark_zero",
    "h_zero_only",
    "narrow",
    "uniform_alias",
    "no_same",
    "no_other",
    "no_feedback",
    "temper",
    "deduplicate",
    "matched_temper",
)
COUNTS = ("cuts", "events", "peaks", "exchanges", "repeated", "narrow_events")
COLUMNS = (*cleavage_features.SIDE_FIELDS, *cleavage_features.MARK_FIELDS)
PROJECTIONS = ("reverse_root", "reverse_inventory", "exact_mass", "no_intensity", "ce40", "h_mark_zero")


def binding(role):
    return dict(
        schema="casmi.discovery.cleavage-audit.v1",
        fit=FIT,
        issue=PINS[role],
        inputs=cleavage_fit.binding(role),
        arms=list(ARMS),
        counts=list(COUNTS),
        columns=list(COLUMNS),
        projections=list(PROJECTIONS),
        issuer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (cleavage_base, cleavage_fit, cleavage_issue, cleavage, cleavage_pack, cleavage_features)
        },
        allow_promotion=False,
    )


def scan_context(peaks):
    """Mean intensity marks among ions of this scan and fractional occurrence per scan.

    Each represented peak has one unit of support. Observations in other
    scans at the same carrier and within 2mDa or 5ppm of this m/z share
    that unit when we discount repeated mass evidence.
    """
    mz, fraction, power, scan, adduct = (peaks[..., i] for i in (0, 3, 4, 5, 6))
    live = mz > 0
    w = ((scan[:, :, None] == scan[:, None, :]) & live[:, :, None] & live[:, None, :]).float()
    channels = torch.stack((fraction.sqrt(), (10000 * fraction).log1p() / 8, power.log1p() / 12), 2)
    with torch.autocast(peaks.device.type, enabled=False):
        typical = torch.bmm(w, channels) / w.sum(2, keepdim=True).clamp_min(1)
    delta = (mz[:, :, None] - mz[:, None, :]).abs()
    overlap = (
        (scan[:, :, None] != scan[:, None, :])
        & (adduct[:, :, None] == adduct[:, None, :])
        & (delta <= (5e-6 * mz[:, :, None]).clamp_min(0.002))
        & live[:, None, :]
    )
    weight = live.float() / (1 + overlap.sum(2, dtype=torch.int32))
    scale = weight.sum(1) / live.sum(1).clamp_min(1)
    return typical, weight, scale


def interventions(net, inputs, peaks):
    """Compute every counterfactual and local response on one device batch."""
    b, sides, marks, exposure, width, npeak = inputs
    size = len(exposure) * width
    npk = size * npeak
    candidate = b.candidate[b.edge]
    side = 2 * b.edge + b.hit[:, 2].int()
    peak = candidate * npeak + b.hit[:, 0].int()
    loc = candidate // width * npeak + b.hit[:, 0].int()
    scans = exposure.float().clamp_min(1).repeat_interleave(width)
    reciprocal = scans.rsqrt()
    multiplicity = pool(peak, b.hit_live, npk)
    cut_count = pool(b.candidate, b.cut_live, size)
    covered = multiplicity.view(size, npeak) > 0
    typical, weight, scale = scan_context(peaks)
    repeat = weight[:, None, :].expand(-1, width, -1).reshape(size, npeak)
    effective = scale.repeat_interleave(width)
    has_h = ((b.hit[:, 3] & 7) != 4) & b.hit_live
    # Direct and complement indices 25 and 27 are var/(var+error²).
    # This threshold means within one release scale on either dimension.
    precise = ((marks[:, 25] >= 0.5) | (marks[:, 27] >= 0.5)) & b.hit_live

    def states(x):
        left, right = net.root(x).chunk(2, dim=-1)
        state = F.silu(left + right.flip(1)).flatten(0, 1)
        log_rate = net.rate(state).squeeze(1).float()
        rate = 0.035 * torch.exp(3.0 * torch.tanh(log_rate / 3.0))
        integral = pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, size)
        return net.context(state)[side], rate[side] * b.hit_live, integral

    def product(hidden, rate):
        x = net.event(hidden).squeeze(1).float()
        return rate * (8.0 * torch.exp(5.0 * torch.tanh(x * 0.2)))

    def score(mass, integral):
        observed = pool(peak, mass, npk).log1p().view(size, npeak)
        z = (observed.sum(1) - integral * scans) * reciprocal
        return z, observed

    def direct(path, rate):
        hidden = F.silu(path)
        mass = product(hidden, rate)
        prob = mass / (1.0 + pool(peak, mass, npk)[peak])
        msg = net.send(hidden).float() * prob[:, None]
        same, other = neighbours(side, msg, 2 * len(sides))
        return mass, same, other

    def pair(path, rate, integral, same, other):
        feedback = net.receive(torch.cat((same, other), 1))
        hidden = F.silu(path + torch.tanh(feedback))
        return score(product(hidden, rate), integral)

    def replay(state, obs, rate, integral):
        path = state + obs
        _, same, other = direct(path, rate)
        return pair(path, rate, integral, same, other)[0]

    with torch.enable_grad():
        s = sides.detach().requires_grad_(True)
        m = marks.detach().requires_grad_(True)
        ctx, rate, integral = states(s)
        obs = net.observation(m)
        path = ctx + obs
        mass, same, other = direct(path, rate)
        anchor, observed = pair(path, rate, integral, same, other)
        dx, dm = torch.autograd.grad(anchor.sum(), (s, m))
    dx, dm = dx.float(), dm.float()
    act = torch.cat(
        (
            pool(b.candidate // width, dx.abs().sum(1), len(exposure)),
            pool(candidate // width, dm.abs(), len(exposure)),
        ),
        1,
    )
    estimates = []
    responses = dict(
        paired=anchor,
        binary=covered.sum(1) * np.log(2.0) * reciprocal,
        unit_event=multiplicity.view(size, npeak).log1p().sum(1) * reciprocal,
        absence_only=-integral * scans * reciprocal,
        no_absence=observed.sum(1) * reciprocal,
        uniform_rate=replay(
            ctx, obs, (integral / (2 * cut_count.clamp_min(1)))[candidate] * b.hit_live, integral
        ),
    )
    # Swapping both sides should agree with exchanging the incidence direction.
    for name, begin, end in (("exchange_root", 0, 15), ("exchange_inventory", 16, 32), ("reverse", 0, 32)):
        changed = sides.clone()
        changed[:, :, begin:end] = sides[:, :, begin:end].flip(1)
        context, new_rate, cost = states(changed)
        responses[name] = replay(context, obs, new_rate, cost)
        if name != "reverse":
            estimates.append(pool(b.candidate, ((changed.float() - sides.float()) * dx).sum((1, 2)), size))

    for name in PROJECTIONS[2:]:
        changed = marks.clone()
        if name == "exact_mass":
            changed[:, 24::2] = 0.0
            changed[:, 25::2] = 1.0
        elif name == "no_intensity":
            changed[:, 10:13] = typical.view(-1, 3)[loc]
        elif name == "ce40":
            changed[:, 14], changed[:, 15], changed[:, 16] = 1 / 3, 0.8, 0.0
        else:
            changed[:, :2], changed[:, 2] = 0.0, 1.0
        responses[name] = replay(ctx, net.observation(changed), rate, integral)
        estimates.append(pool(candidate, ((changed.float() - marks.float()) * dm).sum(1), size))

    responses.update(
        h_zero_only=replay(ctx, obs, rate * ~has_h, integral),
        narrow=replay(ctx, obs, rate * precise, integral),
        uniform_alias=replay(ctx, obs, rate / multiplicity[peak].clamp_min(1), integral),
        no_same=pair(path, rate, integral, torch.zeros_like(same), other)[0],
        no_other=pair(path, rate, integral, same, torch.zeros_like(other))[0],
        no_feedback=score(mass, integral)[0],
        temper=anchor * reciprocal,
        deduplicate=((observed * repeat).sum(1) - integral * scans * effective) * reciprocal,
        matched_temper=anchor * effective,
    )
    counts = (
        cut_count,
        pool(candidate, b.hit_live, size),
        covered.sum(1),
        pool(candidate, has_h, size),
        (covered & (repeat < 1)).sum(1),
        pool(candidate, precise, size),
    )
    values = torch.stack((*[responses[name] for name in ARMS], *counts, *estimates))
    return values.view(len(values), -1, width), act


def project(net, table, profile):
    rows, live, cap = cleavage_fit.schedule(table.store.cost, 1, cleavage_fit.BATCH)
    limit = 24 if profile else rows.shape[1]
    order, active = rel_reader_data.upload(rows[0, :limit]), rel_reader_data.upload(live[0, :limit])
    ids = torch.empty_like(order[0])
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    outputs = len(ARMS) + len(COUNTS) + len(PROJECTIONS)
    out = torch.empty((outputs, *order.shape, table.store.width), device="cuda")
    act = torch.empty((*order.shape, len(COLUMNS)), device="cuda")

    def step():
        batch = table.batch(ids, cap)
        bad.logical_or_(batch[0].overflow)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return interventions(net, batch, table.peaks[ids])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.stream(stream):
        for i, block in enumerate(order):
            ids.copy_(block)
            if i < 3 or len(order) < 12:
                z, g = step()
            else:
                if i == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        z, g = step()
                    begin.record()
                graph.replay()
            out[:, i].copy_(z)
            act[i].copy_(g)
        end.record()
    torch.cuda.current_stream().wait_stream(stream)
    require(
        not bad.item() and torch.isfinite(out).all().item() and torch.isfinite(act).all().item(), "bad audit"
    )
    ids = order[active]
    inverse = ids.argsort()
    ms = begin.elapsed_time(end) / (len(order) - 3) if len(order) >= 12 else None
    return (
        ids[inverse].cpu().numpy(),
        out[:, active][:, inverse].cpu().numpy(),
        act[active][inverse].cpu().numpy(),
        ms,
    )


def verify(scores, table, trial, ids):
    top = scores.arms.index("paired")
    size = len(ARMS) + len(COUNTS) + len(PROJECTIONS)
    raw = table.offsets.transfer[ids]
    live = np.isfinite(raw)
    require(
        trial.shape == (size, *raw.shape) and trial.dtype == np.float32 and np.isfinite(trial).all(),
        "trial shape",
    )
    require(
        scores.menu == table.offsets.menu and np.count_nonzero(trial[:, ~live]) == 0,
        "wrong menu or masked scores",
    )
    diff = ((raw + trial[0])[live] - scores.logits[top, ids][live]).astype(float)
    # FP32 segmented reductions can differ by accumulation order.
    error = float(np.abs(diff).max(initial=0.0))
    # 38923 measured this tail on repeated calls to the unmodified net.
    fraction = np.mean(np.abs(diff) > 5e-5)
    print("Precision", error, fraction, flush=True)
    require(error < 0.025 and fraction < 0.001, "counterfactual decoder disagrees with the signed reader")
    return dict(max_abs=error, fraction_above_5em5=float(fraction))


def publish(role, net, profile, scope):
    start = perf_counter()
    proof = binding(role)
    root = ROOT / role
    require(profile or (not root.exists() and not root.is_symlink()), "already issued")
    table = cleavage_fit.Table(role)
    tape = cleavage_issue.load(PINS[role], FIT, role)
    torch.cuda.synchronize()
    prepare = perf_counter() - start
    ids, z, g, ms = project(net, table, profile)
    error = verify(tape, table, z, ids)
    require(profile or np.array_equal(ids, np.arange(len(table))), "omitted or repeated owner")
    weights = {}
    for name in ("observation", "root", "receive", "context", "send", "event", "rate"):
        v = getattr(net, name).weight.detach().float()
        weights[name] = dict(column_norm=v.norm(dim=0).tolist(), singular=torch.linalg.svdvals(v).tolist())
    doc = dict(
        binding=proof,
        precision=error,
        weights=weights,
        avg_l1=g.mean(0).tolist(),
        prepare_s=prepare,
        graph_ms=ms,
        seconds=perf_counter() - start,
        n=len(ids),
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        process=usage.process(),
        scope=scope.report(),
    )
    print(role, {k: v for k, v in doc.items() if k not in ("binding", "weights", "avg_l1")}, flush=True)
    require(binding(role) == proof, "changed audit sources")
    if profile:
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "sealed"
        folder.mkdir()
        doc["files"] = {}
        for key, arr in (("tapes", z), ("l1", g)):
            arr.tofile(folder / key)
            doc["files"][key] = data.sha(arr)
        (folder / "issue.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        folder.rename(root)
    print("Issued", role, data.digest(root / "issue.json"), flush=True)


def read(role, pin):
    folder = ROOT / role
    require(
        folder.resolve() == folder.absolute()
        and {x.name for x in folder.iterdir()} == {"issue.json", "tapes", "l1"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in folder.iterdir()),
        "unsafe tape",
    )
    blob = (folder / "issue.json").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == pin, "changed audit release")
    doc = json.loads(blob)
    require(doc["binding"] == binding(role), "wrong sources")
    scores = cleavage_issue.load(PINS[role], FIT, role)
    baseline = cleavage_base.load(role)
    n, k = baseline.transfer.shape
    require(doc["n"] == n and scores.menu == baseline.menu, "changed receiver axis")

    def array(name, shape):
        p = folder / name
        require(
            p.stat().st_size == np.prod(shape) * 4 and data.digest(p) == doc["files"][name], "altered tape"
        )
        return np.memmap(p, mode="r", dtype="<f4", shape=shape)

    response = array("tapes", (len(ARMS) + len(COUNTS) + len(PROJECTIONS), n, k))
    g = array("l1", (n, len(COLUMNS)))
    return doc, baseline, scores, response, g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    parser.add_argument("--role", choices=list(PINS))
    args = parser.parse_args()
    with usage.Scope() as scope:
        base.configure()
        net = cleavage_issue.models(FIT)["paired"].requires_grad_(False)
        roles = [args.role] if args.role else (["receiver"] if args.mode == "profile" else list(PINS))
        for role in roles:
            publish(role, net, args.mode == "profile", scope)
    print(scope.report())
