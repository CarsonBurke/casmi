"""Audit how much directional chemistry reaches a trained K1 or ring rate.

Only signed geometry, previously released measurements and model prices are
used. A measured boundary is a site implicated by at least one compatible
path. It need not be the entire explanation of an observed ion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import cleavage_environment, cleavage_features, trajectory_site
from scripts.discovery import cooperative_cleavage_fit as train
from scripts.discovery import (
    event_fit,
    observed_physical_resolve,
    observed_two_channel,
    trajectory_site_alias,
    trajectory_site_fit,
)
from scripts.discovery import (
    observed_event_direct as raw,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_site_archive as archive,
)
from scripts.discovery.refit_model_data import require

FIT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
PIN = "062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913"
ARMS = ("geometry", "like")
OUT = archive.ROOT / "memory.json"


def model_weights():
    doc = event_fit.verify(train, FIT)
    path = Path(doc["parent"]["artifact"])
    before = event_fit.panel_ancestry._identity(path)
    models = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    require(tuple(models) == train.ARMS and data.digest(path) == doc["weights"], "wrong cooperative weights")
    result = {}
    for arm in ARMS:
        net = train.make(arm)
        net.load_state_dict(models[arm], strict=True)
        result[arm] = net.eval()
    require(before == event_fit.panel_ancestry._identity(path), "weights changed")
    return result


def decode(name):
    """Independent CPU transcription of the 32 physical channels."""
    e = name & 15
    degree = name >> 4 & 7
    h = name >> 7 & 7
    q = (name >> 10 & 31).astype(np.int32) - 8
    arom = name >> 15 & 1
    rings = name >> 16 & 3
    radius = name >> 18 & 15
    hybrid = name >> 22 & 7
    valence = name >> 25 & 7
    order = name >> 28 & 3
    conj = name >> 30 & 1
    ring = name >> 31 & 1
    x = (
        e == 0,
        e == 2,
        e == 3,
        e == 4,
        e == 5,
        (e >= 6) & (e <= 9),
        (e == 1) | (e > 9),
        e / 15,
        h / 3,
        (h > 0) & ((e == 2) | (e == 3) | (e == 5)),
        q > 0,
        q < 0,
        q * 0.5,
        degree / 4,
        degree == 1,
        degree > 2,
        arom,
        rings / 2,
        radius / 6,
        radius == 5,
        radius == 6,
        rings > 1,
        hybrid == 1,
        hybrid == 2,
        hybrid / 4,
        valence / 4,
        order == 0,
        order == 1,
        order == 2,
        order == 3,
        conj,
        ring,
    )
    return torch.from_numpy(np.stack(x, axis=1).astype(np.float32))


def steps(parent):
    return np.r_[np.int32(0), np.cumsum(parent, dtype=np.int32)]


def segments(length, initial):
    counts = steps(length)
    item = np.repeat(np.arange(len(length), dtype=np.int32), length)
    key = np.arange(len(item), dtype=np.int32) + initial[item] - counts[item]
    return item, key


def incoming(words, ptr, width):
    """Reference integer scatter. Derive ordered stars from immutable packed words."""
    shift = np.repeat(ptr[:-1], np.diff(ptr))
    start = shift + (words[:, 1] & 1023).astype(np.int32)
    n = (words[:, 1] >> 10 & 127).astype(np.int32)
    require(len(shift) == len(words) and n.min() > 0 and n.max() <= width, "invalid native star")
    global_row = (words[:, 1] >> 17).astype(np.int32) + shift
    heads = np.arange(len(words), dtype=np.int32)
    last = global_row[start + n - 1]
    out = np.full((width - 1, len(words)), -1, np.int32)
    for j in range(len(out)):
        live = n > 1 + j
        adj = global_row[start[live] + j]
        out[j, live] = np.where(adj == heads[live], last[live], adj) ^ 1
    return out


def intern(x):
    """Exact partitions within the current comparison. No lossy hash."""
    out = np.ascontiguousarray(x)
    key = out.view(np.dtype((np.void, out.itemsize * out.shape[1]))).ravel()
    return np.unique(key, return_inverse=True)[1].astype(np.int32)


def separation(code, neighborhood, pairs, depth=12):
    """First directed shell at which either endpoint can be different."""
    first, other = pairs
    levels = np.full(len(first), depth + 1, np.int32)
    base = code.astype(np.uint32)
    rank = base
    for d in range(depth + 1):
        match = (rank[first] == rank[other]) & (rank[first ^ 1] == rank[other ^ 1])
        levels[~match] = np.minimum(levels[~match], d)
        if d != depth:
            children = np.where(neighborhood >= 0, rank[neighborhood], np.uint32(0xFFFFFFFF))
            rank = intern(np.vstack((base, np.sort(children, axis=0))).T).astype(np.uint32)
    return levels


def matching(sides, env, kind, ptr):
    """Equal old inputs at both endpoints. Match orientations explicitly."""
    old = torch.cat((sides, env), dim=1).to(torch.bfloat16).view(torch.int16).numpy()
    direct = intern(old)
    membership = intern(np.stack((kind, direct, direct[np.arange(len(old)) ^ 1]), axis=1).astype(np.int32))
    out = []
    for a, b, c in zip(ptr[:-2:2], ptr[1:-1:2], ptr[2::2], strict=True):
        left, right = np.nonzero((membership[a:b, None] == membership[None, b:c]) & (kind[a:b, None] != 2))
        out.append(np.vstack((left + a, right + b)))
    return np.concatenate(out, axis=1).astype(np.int32)


def legacy(sites, whole, rows, draw, kind):
    """Decode native endpoint tensors, including the CPU two-shell oracle."""
    n = len(rows)
    old = torch.zeros((n, 2, 32))
    env = torch.zeros_like(old)
    context = torch.from_numpy(sites)
    indices = torch.arange(len(sites), dtype=torch.int32)[:, None]
    for start in range(0, n, 4096):
        q = slice(start, start + 4096)
        i = draw[q]
        c = rows[q]
        b = SimpleNamespace(
            whole=torch.from_numpy(whole[i]),
            cut=torch.from_numpy(c),
            roots=torch.from_numpy(sites[i[:, None], c[:, :2], :4]),
            cut_live=torch.from_numpy(kind[q] != 2),
        )
        old[q] = cleavage_features.sides_reference(b)
        env[q] = cleavage_environment.reference(context, indices, b.cut, torch.from_numpy(i), b.cut_live)
    old[kind == 1, :, 16:] = 0
    return old.flatten(0, 1), env.flatten(0, 1)


def witnessed(marks, off, hits, slots, starts, primary, secondary):
    query, source = segments(off[slots + 1] - off[slots], off[slots])
    events = hits[source].astype(np.int32)
    peak = events[:, 0]
    if secondary:
        mode = events[:, 1] >> 5
        left = starts[query] + np.where(mode >= 2, 2 * primary[query], 0)
        targets = [left + 2 * events[:, 2] + (mode & 1), left + 2 * events[:, 3] + (mode != 3)]
    else:
        targets = [starts[query] + 2 * events[:, 1] + events[:, 2]]
    for target in targets:
        np.bitwise_or.at(marks, (target, peak // 64), np.uint64(1) << (peak % 64).astype(np.uint64))


@dataclass(frozen=True)
class Batch:
    ptr: np.ndarray
    chemistry: torch.Tensor
    adj: np.ndarray
    sides: torch.Tensor
    env: torch.Tensor
    kind: np.ndarray
    pairs: np.ndarray
    levels: np.ndarray
    supported: np.ndarray
    close: np.ndarray
    owner: np.ndarray


def batch(role, menu, score):
    require(role in archive.RAW, "unavailable role")
    v = observed_physical_resolve.load(role)["products"]
    two = observed_two_channel.load(role, "products", bridge=v)
    book = archive.opened(role, trajectory_site_fit.PINS[role])
    require(data.sha(v.sid) == book.sid, "wrong chemistry dictionary")
    all_slots, gap = trajectory_site_alias.choose(v, menu, score)
    chosen = np.flatnonzero(all_slots[:, 1] >= 0)
    slots = all_slots[chosen, :2].ravel()
    draw = v.index.ravel()[slots]
    first, n, _ = book.index[draw].T
    ptr = steps(2 * n)
    _, take = segments(2 * n, 2 * first)
    words = book.words[take]
    adj = incoming(words, ptr, book.degree)
    c0, c1 = v.cut_off[draw], v.cut_off[draw + 1]
    r0, r1 = two.ring_off[draw], two.ring_off[draw + 1]
    cn, rn = c1 - c0, r1 - r0
    require(np.min(n - cn - rn) >= 0, "short chemical drawing")
    bond = ptr[:-1] // 2
    position = np.repeat(np.arange(len(slots), dtype=np.int32), n)
    rows = np.zeros((len(position), 24), np.uint8)
    kind = np.full(len(rows), 2, np.int32)
    for typ, (size, offset, start, raw_edges) in enumerate(
        ((cn, c0, bond, v.cuts), (rn, r0, bond + cn, two.ring))
    ):
        idx, src = segments(size, offset)
        _, dst = segments(size, start)
        require(np.array_equal(idx, position[dst]), "crossed boundary owners")
        rows[dst] = raw_edges[src]
        kind[dst] = typ
    sides, env = legacy(v.source.sites[draw], v.whole[draw], rows, position, kind)
    kinds = np.repeat(kind, 2)
    pairs = matching(sides, env, kinds, ptr)
    levels = separation(words[:, 0], adj, pairs)
    marks = np.zeros((len(words), 2), np.uint64)
    witnessed(marks, v.hit_off, v.hits, slots, ptr[:-1], cn, False)
    witnessed(marks, two.off, two.hits, slots, ptr[:-1], cn, True)
    common = np.any(marks[pairs[0]] & marks[pairs[1]], axis=1)
    owner = chosen[position[pairs[0] // 2] // 2]
    pmz = v.source.values[:, :, 2].max(1)
    close = (pmz[owner] >= 550) & (gap[owner] <= 2)
    return Batch(ptr, decode(words[:, 0]), adj, sides, env, kinds, pairs, levels, common, close, owner)


def round_bf16(x):
    return x.to(torch.bfloat16).float()


def linear(layer, inputs, rounded):
    if not rounded:
        return layer(inputs)
    bias = round_bf16(layer.bias) if layer.bias is not None else None
    return round_bf16(F.linear(round_bf16(inputs), round_bf16(layer.weight), bias))


def graph_states(model, chemistry, adj, rounded):
    val = round_bf16 if rounded else lambda x: x
    base = linear(model.label, chemistry, rounded)
    x = val(base.tanh())
    history = [x]
    steps = torch.from_numpy(adj)
    for _ in range(trajectory_site.HOPS):
        avg = val(trajectory_site.reduce_reference(x, steps))
        x = val(val(base + linear(model.pass_through, avg, rounded)).tanh())
        history.append(x)
    return history


def projections(model, batch, history, rounded):
    val = round_bf16 if rounded else lambda x: x
    last = history[-1]
    after = torch.zeros_like(batch.sides)
    rate = torch.zeros(len(after))
    embedding = torch.zeros((len(after), 32))
    for k, layer in enumerate((model.directed, model.arc)):
        mask = torch.from_numpy(batch.kind == k)
        width = layer.weight.shape[0]
        raw = val(batch.sides[mask, :width])
        env = val(batch.env[mask])
        combined = val(raw + linear(layer, last[mask], rounded))
        after[mask, :width] = combined
        if not k:
            sides = val(combined + linear(model.chemical, env, rounded))
            pre = linear(model.root, sides, rounded)
        else:
            pre = linear(model.ring_root, torch.cat((combined, env), dim=1), rounded)
        a, b = pre.reshape(len(pre) // 2, 2, -1).chunk(2, dim=2)
        y = val(F.silu(val(a + b.flip(1)))).flatten(0, 1)
        embedding[mask, : y.shape[1]] = y
        if k:
            z = linear(model.propensity, y, rounded).reshape(-1, 2).mean(1)
            rate[mask] = (1.8 * (z / 1.8).tanh()).repeat_interleave(2)
        else:
            z = linear(model.rate, y, rounded).reshape(-1)
            rate[mask] = 3 * (z / 3).tanh()
    return dict(state=last.numpy(), projected=after.numpy(), hidden=embedding.numpy(), rate=rate.numpy())


def covariance(states, pass_through, adj, start):
    """Pathwise second moments of the projected six-step chemistry response.

    Keep a covariance per directed edge. Contributions are added separately,
    retaining the actual degree normalization of each branch. In a tree the
    trace is the sum of squares of all paths contributing to the derivative.
    In a cycle this omits interference between paths that revisit an edge.
    """
    c = start.copy()
    ref = start.trace(axis1=1, axis2=2)
    transpose = adj[:, np.arange(len(ref)) ^ 1] ^ 1
    live = transpose >= 0
    count = live.sum(0).clip(1).astype(np.float32)
    rows = []
    for h in reversed(states[1:]):
        d = 1 - h * h
        c *= d[:, None, :]
        c *= d[:, :, None]
        c = pass_through.T @ c @ pass_through
        dest = np.zeros_like(c)
        baseline = np.zeros_like(ref)
        for src, valid in zip(transpose, live, strict=True):
            target = np.flatnonzero(valid)
            dest[target] += c[src[target]]
            baseline[target] += ref[src[target]]
        c = dest / count[:, None, None]
        ref = baseline / count
        rows.append([float(c.trace(axis1=1, axis2=2).sum(dtype=float)), float(ref.sum(dtype=float))])
    return np.asarray(rows)


def sensitivity(model, panel, history):
    w = model.graph.pass_through.weight.numpy()
    active = np.stack(
        [layer.weight.numpy().T @ layer.weight.numpy() for layer in (model.directed, model.arc)]
    )
    active = np.concatenate([active, np.zeros_like(active[:1])])
    rows = np.zeros((trajectory_site.HOPS, 2))
    slices = np.r_[panel.ptr[:-1:128], panel.ptr[-1]]
    for a, b in zip(slices[:-1], slices[1:], strict=True):
        if b == a:
            continue
        local = np.maximum(panel.adj[:, a:b] - a, -1)
        require(
            np.array_equal(local < 0, panel.adj[:, a:b] < 0) and local.max() < b - a, "crossed path update"
        )
        rows += covariance([x[a:b].numpy() for x in history], w, local, active[panel.kind[a:b]])
    return dict(rms=np.sqrt(rows[:, 0] / rows[:, 1]).tolist(), active=(rows[:, 1] / rows[0, 1]).tolist())


def spectrum(layer):
    values = torch.linalg.svdvals(layer.weight).square().numpy()
    return dict(
        energy=float(values.sum()),
        first=float(values[0] / values.sum()),
        rank=float(values.sum() ** 2 / (values**2).sum()),
    )


def quantify(lo, hi, pairs):
    i, j = pairs
    result = {}
    for k in lo:
        if k == "rate":
            diff = lo[k][i] - lo[k][j]
            raw = hi[k][i] - hi[k][j]
            result.update(
                rate=np.abs(diff),
                drift=np.abs(diff - raw),
                reverse=(np.sign(raw) != np.sign(diff)) & (np.abs(raw) > 1e-5),
            )
        else:
            a = lo[k]
            result[k] = np.sqrt(
                np.maximum(np.mean((a[i] - a[j]) ** 2, axis=1), np.mean((a[i ^ 1] - a[j ^ 1]) ** 2, axis=1))
            )
    return result


def summarize(panel, contrast):
    report = {}
    for scope, scope_mask in (
        ("all", panel.levels >= 0),
        ("supported", panel.supported),
        ("heavy_close", panel.supported & panel.close),
    ):
        for typ, name in enumerate(("direct", "ring")):
            group = (panel.kind[panel.pairs[0]] == typ) & scope_mask
            values = {}
            for begin, end in ((0, 2), (3, 4), (5, 6), (7, 12), (13, 13)):
                take = group & (panel.levels >= begin) & (panel.levels <= end)
                if not take.any():
                    continue
                cell = {k: v[take] for k, v in contrast.items()}
                values[str(begin)] = dict(
                    n=int(take.sum()),
                    owners=int(len(np.unique(panel.owner[take]))),
                    exact={k: int((cell[k] == 0).sum()) for k in ("state", "projected", "hidden", "rate")},
                    tiny=int((cell["rate"] < 0.01).sum()),
                    flipped=int(cell["reverse"].sum()),
                    median={k: float(np.median(v)) for k, v in cell.items() if k != "reverse"},
                    p90=float(np.quantile(cell["rate"], 0.9)),
                )
            report[scope + "_" + name] = values
    return report


def price(net, panel):
    high = graph_states(net.graph, panel.chemistry, panel.adj, False)
    low = graph_states(net.graph, panel.chemistry, panel.adj, True)
    out = {
        k: projections(net, panel, states, b) for k, states, b in (("exact", high, False), ("low", low, True))
    }
    diff = quantify(out["low"], out["exact"], panel.pairs)
    return dict(
        saturation=[float((x.abs() > 0.95).float().mean().item()) for x in high],
        motion=[float((x - y).square().mean().sqrt()) for x, y in zip(high[:-1], high[1:], strict=True)],
        operators={
            k: spectrum(x)
            for k, x in (("transition", net.graph.pass_through), ("primary", net.directed), ("ring", net.arc))
        },
        sensitivity=sensitivity(net, panel, high),
        pairs=summarize(panel, diff),
    )


@torch.inference_mode()
def main():
    require(not OUT.exists() and not OUT.is_symlink(), "existing audit")
    torch.set_num_threads(min(2, grant()))
    with usage.Scope() as scope:
        start = perf_counter()
        models = model_weights()
        decisions, menus, _ = raw.prices(raw.event.trial("cooperative_cleavage_issue"), FIT, PIN)
        report = dict(fit=FIT, issue=PIN, code=data.digest(__file__), roles={})
        for role in archive.RAW:
            scores = decisions[role]["products"]["like"]
            menu = menus[role]["products"]
            panel = batch(role, menu, scores)
            print("pairs", role, len(panel.levels), len(panel.kind), perf_counter() - start, flush=True)
            result = dict(
                scores=data.sha(scores),
                n=len(panel.ptr) // 2,
                directed=len(panel.kind),
                distinct=len(panel.levels),
                supported=int(panel.supported.sum()),
            )
            for arm, net in models.items():
                result[arm] = price(net, panel)
                print(role, arm, result[arm]["sensitivity"], perf_counter() - start, flush=True)
            report["roles"][role] = result
            del panel
    report.update(elapsed_s=perf_counter() - start, scope=scope.report(), process=usage.process())
    with OUT.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    OUT.chmod(0o444)
    print(data.digest(OUT), report["scope"], report["process"], flush=True)


if __name__ == "__main__":
    main()
