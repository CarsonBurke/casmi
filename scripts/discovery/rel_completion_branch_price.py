"""Issue all legal product likelihoods with the recipient's frozen Structure and operator law."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_features as inputs
from scripts.discovery import rel_completion_placement_grade as grade
from scripts.discovery import unified_graphs
from scripts.discovery.refit_model_data import require

ROOT = inputs.ROOT.parent / "likelihood"
PROFILE = "f53cc75bc872e21c8f74a83e2bafd21d4078900bbced25ff36c3ee1dccd26e59"
QUERY = "a8e093113de247c496d54b76faf3ad3c35568990140dc229e3b4b713111d39f5"
ARMS = ("native", "inverse", "one", "paired", "away", "synthetic")
structure = inputs.identity.held


def binding():
    return dict(
        producer=grammar.digest(__file__),
        profile=PROFILE,
        earlier=QUERY,
        source=inputs.binding(),
        prediction=grade.issue.binding(),
        law=[grade.PROFILE, grade.REST],
        teacher=structure.binding(),
        arms=list(ARMS),
        allow_promotion=False,
        allow_evaluation=False,
    )


def read(stage, pin):
    doc = json.loads(checked(ROOT / stage / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == stage, "foreign law prices")
    return doc


def load(pin):
    """Column j of logp is the j-th ARMS conditional log probability, in original question order."""
    document = read("remaining", pin)
    root = ROOT / "remaining"
    with np.load(checked(root / "questions.npz", document["questions"]), allow_pickle=False) as f:
        ptr = f["ptr"]
    logp = np.memmap(checked(root / "logp", document["sha"]), mode="r", dtype="<f4").reshape(-1, len(ARMS))
    require(len(logp) == ptr[-1], "incomplete legal likelihoods")
    return document, ptr, logp


def timing():
    torch.cuda.synchronize()
    return perf_counter()


def upload(values):
    return torch.from_numpy(values).to("cuda", non_blocking=True)


def coefficients():
    slices = [grade.ARMS.index(k) - 1 for k in ARMS[1:]]
    layers = []
    for i, doc in enumerate(grade.receipts()):
        d = doc["issues"][str(i)]
        path = grade.issue.ROOT / doc["stage"] / f"{i}.npz"
        with np.load(checked(path, d["sha"]), allow_pickle=False) as f:
            c = f["coefficients"][grade.issue.FAMILIES.index("changing"), slices]
        require(
            (c[:, 55:] == 0).all() and d["fit"] == i ^ 1 and d["predict"] == i,
            "nonlinear weights or crossed training role",
        )
        layers.append(c[:, :55])
    return upload(np.array(layers, dtype=np.float32))


def encode(axes, root, previous):
    who = axes["who"]
    owner, route, models = structure.fit_structure.load(structure.OOF)
    require(
        grammar.sha(owner) == inputs.base.binding()["owner"] and not any(x.training for x in models),
        "untrusted Structure roster",
    )
    source = inputs.identity.release.issue.receipt("remaining", inputs.schedule.PRODUCTS)
    h = inputs.identity.release.issue.sources(source["binding"]["measured_sources"])
    require(
        np.array_equal(h["identities"], owner[who])
        and np.array_equal(who, h["who"])
        and np.array_equal(h["fold"] > 2, route[who])
        and np.isin(h["side"], [0, 1]).all(),
        "unauthorized route or observation order",
    )
    law = (h["fold"].astype(np.int64) - 1) * 2 + h["side"]
    del h
    if previous:
        saved = checked(ROOT / "profile" / "queries", previous["queries"])
        q = upload(np.fromfile(saved, np.float32).reshape(len(who), 10240))
        digest = previous["queries"]
        reused = len(q)
    else:
        doc = structure.read("profile", QUERY)
        ids = np.unique(structure.prep.read(structure.PROFILE)["owners"])
        require(grammar.sha(ids) == doc["owners"], "different prior query order")
        src = checked(structure.ROOT / "profile" / "queries", doc["queries"])
        old = np.memmap(src, mode="r", dtype="<f4").reshape(len(ids), 10240)
        known = np.isin(who, ids)
        q = torch.empty((len(who), 10240), device="cuda")
        q[upload(np.flatnonzero(known))] = upload(old[np.searchsorted(ids, who[known])])
        reused = int(known.sum())
        del old
        if not known.all():
            q[upload(np.flatnonzero(~known))] = structure.fit_routes_sweep.encode(
                owner, route, who[~known], models
            )
        q.cpu().numpy().tofile(root / "queries")
        digest = grammar.digest(root / "queries")
    return q, route[who], law, models, digest, reused


def frame(fd, meta, axes, route, k):
    key = meta["tile"][k]
    x, v = inputs.unpack(meta, fd, k)
    lo = int(key) * inputs.TILE
    ptr = axes["ptr"][lo : lo + len(x) + 1]
    start, stop = int(ptr[0]), int(ptr[-1])
    users = axes["recipients"][start:stop]
    require(len(v) == len(users), "different likelihood roster")
    visit = np.repeat(np.arange(len(x), dtype=np.int32), np.diff(ptr))
    role = route[users]
    arrays = []
    schedule = []
    active = 0
    for j in range(2):
        ix = np.flatnonzero(role == j)
        if len(ix):
            owner, inverse = np.unique(users[ix], return_inverse=True)
            drawing, column = np.unique(visit[ix], return_inverse=True)
            active += len(drawing)
            arrays.extend((owner, drawing, ix, inverse, column))
            schedule.append((j, len(owner), len(drawing), len(ix)))
    indices = np.concatenate(arrays).astype(np.int64)
    features = v.copy()
    features[:, -2:] = np.log1p(features[:, -2:])
    return (start, stop, x, features, indices, schedule, users.astype(np.int64), active)


def frames(tag, meta, axes, route):
    n = max(1, grant() - 1)
    with (inputs.ROOT / tag / "channels").open("rb") as f, ThreadPoolExecutor(max_workers=n) as workers:
        jobs = ((f.fileno(), meta, axes, route, k) for k in range(len(meta["tile"])))
        yield from unified_graphs.bounded(workers, jobs, frame, 2 * n + 1)


def score(cost, physical, selected, coeff):
    """Common translations cancel after conditional normalization over each legal roster."""
    physical[:, 26:] *= 20.0
    x = torch.cat((cost[:, 1:], physical), dim=1)
    w = coeff.index_select(0, selected)
    y = torch.bmm(w, x.unsqueeze(2)).squeeze(2)
    return torch.cat((cost[:, :1], y), 1)


def project(q, models, rows, indices, schedule, count, shifts):
    cost = torch.empty((count, 6), device=q.device)
    offset = 0
    for j, a, b, c in schedule:
        bound = offset + a + b + 3 * c
        user, drawing, here, recipient, column = indices[offset:bound].split((a, b, c, c, c))
        x = structure.refit.unpack(rows.index_select(0, drawing), shifts).float()
        mat = models[j].candidate(x)
        qry = q.index_select(0, user)
        pair = recipient, column
        cost[here, 0] = (qry @ mat.T)[pair]
        for i, (p, r) in enumerate(structure.PARTS, 1):
            cost[here, i] = (qry[:, p:r] @ mat[:, p:r].T)[pair]
        offset = bound
    require(offset == len(indices), "illegal tile packing")
    return cost


def stream(tag, doc, axes, q, route, models, law, coeff):
    meta = inputs.metadata(doc)
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    pilot = tag == "profile"
    n = doc["measurements"] if pilot else len(axes["recipients"])
    values = torch.full((n, len(ARMS)), torch.nan, device=q.device)
    cursor = projected = 0
    drift = torch.zeros((), device=q.device)
    spans = []
    start_time = timing()
    for k, part in enumerate(frames(tag, meta, axes, route)):
        a, b, x, v, ix, spec, user, active = part
        cost = project(q, models, upload(x), upload(ix), spec, len(v), shifts)
        if pilot or k % 128 == 0:
            drift = torch.maximum(drift, (cost[:, 0] - cost[:, 1:].sum(1)).abs().max())
        p = upload(v)
        physical = torch.cat((p[:, :24], p[:, -2:], p[:, 24:-2]), 1)
        result = score(cost, physical, law.index_select(0, upload(user)), coeff)
        first = cursor if pilot else a
        values[first : first + b - a] = result
        spans.append((a, b))
        cursor += b - a
        projected += active
        if k % 512 == 511:
            print("priced", k + 1, timing() - start_time, flush=True)
    require(cursor == doc["measurements"], "missing placement positions")
    return values, np.array(spans), projected, float(drift)


def normalize(root, measurements, law, coeff):
    _, plan = inputs.schedule.load(inputs.saved.PLAN)
    _, reused = inputs.saved.load(inputs.CACHE)
    old = reused["select"]
    role = law.index_select(0, upload(plan["recipients"][old].astype(np.int64)))
    obs = upload(reused["obs"])
    original = score(obs[:, :6], obs[:, 6:], role, coeff)
    active = np.flatnonzero(plan["previous"] < 0)
    require(
        len(active) == len(measurements) and len(active) + len(old) == len(plan["previous"]),
        "incomplete measurement projection",
    )
    full = torch.empty((len(plan["previous"]) + 1, len(ARMS)), device=measurements.device)
    full[0] = 0
    full.index_copy_(0, upload(active + 1), measurements)
    full.index_copy_(0, upload(old.astype(np.int64) + 1), original)
    ptr = plan["question"]
    require(torch.isfinite(full).all().item(), "missing physical score")
    worst = torch.zeros((), device="cuda")
    path = root / "logp"
    with path.open("xb") as f:
        for i in range(0, len(ptr) - 1, 65536):
            q = ptr[i : i + 65537]
            lo, hi = q[0], q[-1]
            if lo == hi:
                continue
            widths = np.diff(q)
            n = upload(widths[widths > 0].astype(np.int64))
            slot = upload(plan["slot"][lo:hi].astype(np.int64) + 1)
            z = full.index_select(0, slot)
            offsets = torch.cat((n.new_zeros(1), n.cumsum(0)))
            rows = torch.repeat_interleave(n, output_size=len(slot))
            z -= torch.segment_reduce(z, "max", offsets=offsets, unsafe=True).index_select(0, rows)
            mass = torch.segment_reduce(z.exp(), "sum", offsets=offsets, unsafe=True)
            z -= mass.log().index_select(0, rows)
            residual = torch.segment_reduce(z.exp(), "sum", offsets=offsets, unsafe=True)
            worst = torch.maximum(worst, (residual - 1).abs().max())
            z.cpu().numpy().tofile(f)
    error = float(worst)
    require(error < 1e-5 and path.stat().st_size == int(ptr[-1]) * len(ARMS) * 4, "probability leakage")
    np.savez(root / "questions.npz", ptr=ptr)
    return dict(
        sha=grammar.digest(path),
        questions=grammar.digest(root / "questions.npz"),
        positions=int(ptr[-1]),
        max_probability_residual=error,
    )


@torch.inference_mode()
def issue(root, pin, previous):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    tag = "remaining" if previous else "profile"
    t = timing()
    pilot = inputs.read("profile", PROFILE)
    axes = inputs.read_axes(pilot)
    doc = inputs.read(tag, pin)
    prior = read("profile", previous) if previous else None
    require(
        (previous and doc["previous"] == PROFILE and doc["axes"] == pilot["axes"])
        or (not previous and pin == PROFILE),
        "other observation inputs",
    )
    coeff = coefficients()
    q, route, labels, models, queries, reused = encode(axes, root, prior)
    law = upload(labels)
    loaded = timing()
    measurements, spans, active, error = stream(tag, doc, axes, q, route, models, law, coeff)
    issued = timing()
    require(error < 1e-4, "channel decomposition drift")
    if not previous:
        require(bool(measurements.isfinite().all()), "missing profile price")
        np.savez(root / "profile.npz", values=measurements.cpu().numpy(), spans=spans)
        result = dict(sha=grammar.digest(root / "profile.npz"))
    else:
        path = checked(ROOT / "profile" / "profile.npz", prior["sha"])
        with np.load(path, allow_pickle=False) as data:
            held, intervals = data["values"], data["spans"]
        positions = np.concatenate([np.arange(a, b) for a, b in intervals])
        require(
            len(positions) == len(held)
            and np.array_equal(
                np.sort(np.r_[inputs.metadata(pilot)["tile"], inputs.metadata(doc)["tile"]]),
                np.arange(pilot["total"]),
            ),
            "crossed or incomplete input tiles",
        )
        ix = upload(positions)
        require(bool(measurements.index_select(0, ix).isnan().all()), "repeated score")
        measurements.index_copy_(0, ix, upload(held))
        result = normalize(root, measurements, law, coeff)
    done = timing()
    return dict(
        **result,
        queries=queries,
        reused=reused,
        observations=doc["measurements"],
        projected=active,
        channel_error=error,
        setup_s=loaded - t,
        price_s=issued - loaded,
        finalize_s=done - issued,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def run(pin, previous):
    tag = "remaining" if previous else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "existing branch price")
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = issue(dst, pin, previous)
        grammar.stamp(
            dst / "receipt.json",
            dict(
                binding=binding(),
                stage=tag,
                features=pin,
                previous=previous,
                **stats,
                scope=scope.report(),
                usage=usage.process(),
            ),
        )
        dst.rename(ROOT / tag)
    print(stats, usage.process(), scope.report())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default=PROFILE)
    p.add_argument("--previous")
    args = p.parse_args()
    run(args.features, args.previous)
