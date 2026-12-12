"""Fit two catalogue-aware spectrum rankers on the fixed 37936 complement.

Declare the producer, profile its real steps, and train with both immutable
pins. No receiver, metric, or model-selection interface is exposed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import panel_nested
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data

ROOT = Path("data/tmp/discovery_isomer_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
PROFILE = 24
CHUNK = 32


def contract():
    from casmi.inverse import isomer
    from scripts.discovery import isomer_support

    data.require(len(isomer_support.RECEIPT_SHA) == 64, "unpublished negative support")
    return dict(
        projection=data.contract(),
        refit=data.digest(base.__file__),
        support=isomer_support.RECEIPT_SHA,
        loader=data.digest(isomer_support.__file__),
        model=data.digest(isomer.__file__),
        recipe=dict(epochs=base.EPOCHS, kernel=base.KERNEL, batch=data.BATCH, chunk=CHUNK),
    )


def contract_digest(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True, allow_nan=False).encode()).hexdigest()


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def prepare(plan, root):
    data.require(plan.sha256 == data.PLAN, "changed nested plan")
    sources = contract_digest(contract())
    rows = plan.fit_rows(data.TEACHER)
    root.mkdir(parents=True, exist_ok=False)
    with (root / "fit.u32").open("xb") as stream:
        stream.write(rows)
    return plan.plan_sha256(data.TEACHER, **declaration(root)), sources


def check_support(inputs, bank):
    counts = np.diff(bank.off)
    group_count = len(bank.population)
    data.require(
        all(bank.binding[key] == inputs.binding[key] for key in ("keys", "pairs", "owners"))
        and bank.binding["groups"] == data.sha(inputs.groups.astype(np.int64, copy=False))
        and np.array_equal(bank.owners, inputs.spectra.owners)
        and np.array_equal(bank.group, inputs.groups)
        and bank.group.shape == bank.owners.shape
        and np.array_equal(np.unique(inputs.groups), np.arange(group_count))
        and bank.off.dtype == np.int64
        and bank.off.shape == (group_count + 1,)
        and bank.off[0] == 0
        and bank.off[-1] == len(bank.bits)
        and bank.bits.dtype == np.uint8
        and bank.bits.shape == (len(bank.bits), refit.BITS // 8)
        and bank.log_weight.shape == counts.shape
        and bank.log_weight.dtype == np.float32
        and (bank.population >= 0).all()
        and np.array_equal(counts, np.minimum(bank.population, CHUNK)),
        "unexpected support axes or population",
    )
    expected = np.log(np.maximum(bank.population, 1) / np.maximum(counts, 1))
    data.require(
        np.allclose(bank.log_weight, expected, atol=1.0e-6, rtol=0), "changed sample likelihood correction"
    )


def alternative_schedule(groups, rows, live, off):
    """Share each distinct measured group's projection, even across multiple chunks.

    Each slot in the resulting array is one physical address in the packed
    negative table. The final address len(bank) denotes a padding row that is
    never eligible as a competitor. The same schedule serves both model arms.
    """
    ordered = groups[rows]
    active = np.where(live[None], ordered, -1)
    active.sort(axis=-1)
    keep = active >= 0
    keep[:, :, 1:] &= active[:, :, 1:] != active[:, :, :-1]
    selected = active[keep]
    nb = keep.sum(axis=2).ravel()
    base_g = nb.cumsum() - nb
    offset = np.diff(off)
    n = offset[selected]
    lengths = np.add.reduceat(n, base_g)
    stride = ((int(lengths.max()) + 127) // 128) * 128
    data.require(stride > 0 and off[-1] < 2**31, "empty or unsupported catalogue")
    result = np.full((len(nb), stride), off[-1], dtype=np.int32)
    # Chunk the rank expansion so temporary gathers fit in L2. The last
    # batch of each epoch may be short. A padded query nominates no group.
    local = np.arange(CHUNK)
    for i in range(0, len(nb), 32):
        j = min(len(nb), i + 32)
        use = slice(base_g[i], base_g[j - 1] + nb[j - 1])
        address = off[selected[use], None] + local
        valid = local < n[use, None]
        dest = np.arange(stride) < lengths[i:j, None]
        result[i:j][dest] = address[valid]
    count = live.sum() * rows.shape[0]
    replicated = int(offset[ordered][:, live].sum())
    stats = dict(
        real_owners=int(count),
        alternatives=int(lengths.sum()),
        without_sharing=replicated,
        shape=stride,
        max=int(lengths.max()),
        mean=float(lengths.mean()),
        padding=float(1 - lengths.mean() / stride),
        rows=data.sha(rows),
        live=data.sha(live),
        negatives=data.sha(result),
    )
    return result.reshape((*rows.shape[:2], stride)), stats


def widths(lengths, *, graphs=4, align=128):
    """Minimize the number of padded matrix rows for at most four CUDA graphs.

    The schedule is known prior to fitting. Solve the small ordered partition
    problem exactly, preserving every draw and every query in its original step.
    """
    rounded = np.maximum(1, (lengths + align - 1) // align) * align
    values, counts = np.unique(rounded, return_counts=True)
    n = len(values)
    prefix = np.r_[0, counts.cumsum()]
    # cost[i,j] counts all rows when sizes i..j-1 share the largest width.
    cost = (prefix[None, :] - prefix[:, None]) * np.r_[0, values][None, :]
    cost = np.where(np.triu(np.ones_like(cost, bool), 1), cost, np.inf)
    optimum = np.r_[0.0, np.full(n, np.inf)]
    back = []
    for _ in range(min(graphs, n)):
        states = optimum[:, None] + cost
        back.append(states.argmin(axis=0))
        optimum = states.min(axis=0)
    bounds = []
    for previous in reversed(back):
        bounds.append(values[n - 1])
        n = previous[n]
    limits = np.array(bounds[::-1])
    return limits[np.searchsorted(limits, rounded)]


@triton.jit
def _project(bits, addresses, out, WIDTH: tl.constexpr, TILE: tl.constexpr):
    # The global output index has unit stride. The most significant bit is
    # the first fingerprint feature for every byte. Read the sentinel from
    # a dedicated zero row and exclude it from all losses via group = -1.
    row = tl.program_id(0)
    feature = tl.program_id(1) * TILE + tl.arange(0, TILE)
    address = tl.load(addresses + row)
    word = tl.load(bits + address * (WIDTH // 8) + feature // 8)
    flag = (word.to(tl.int32) >> (7 - feature % 8)) & 1
    tl.store(out + row * WIDTH + feature, flag.to(tl.bfloat16))


def project(bits, addresses):
    out = torch.empty((addresses.numel(), refit.BITS), dtype=torch.bfloat16, device=bits.device)
    _project[(addresses.numel(), refit.BITS // 1024)](bits, addresses, out, WIDTH=refit.BITS, TILE=1024)
    return out


class Training:
    def __init__(self, inputs, bank):
        check_support(inputs, bank)
        self.owners = data.Device(inputs)
        self.prior = self.owners.prior()
        counts = np.diff(bank.off)
        idx = np.repeat(np.arange(len(counts)), counts)
        self.family = torch.as_tensor(np.r_[idx, -1], device="cuda")
        self.importance = torch.as_tensor(np.append(bank.log_weight[idx], np.float32(0)), device="cuda")
        self.bits = torch.empty((len(idx) + 1, refit.BITS // 8), device="cuda", dtype=torch.uint8)
        for a in range(0, len(idx), 32768):
            b = min(a + 32768, len(idx))
            self.bits[a:b].copy_(torch.from_numpy(bank.bits[a:b].copy()))
        self.bits[-1].zero_()
        ids, valid = data.grouped_batches(inputs.groups, base.EPOCHS, chunk=CHUNK)
        neg, self.stats = alternative_schedule(inputs.groups, ids, valid, bank.off)
        count = np.count_nonzero(neg != len(idx), axis=2)
        self.widths = widths(count)
        data.require(
            (self.widths >= count).all() and self.widths.max() == neg.shape[-1], "truncated alternatives"
        )
        self.stats.update(
            bucket_sizes=np.unique(self.widths).tolist(),
            bucket_sha=data.sha(self.widths),
            bucket_padding=float(1 - count.sum() / self.widths.sum()),
        )
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(valid)).reshape(ids.shape[:2]), device="cuda"
        )
        self.rows = torch.as_tensor(ids, device="cuda")
        self.live = torch.as_tensor(valid, device="cuda")
        self.neg = torch.as_tensor(neg, device="cuda")

    def gather(self, addresses):
        return project(self.bits, addresses), self.family[addresses], self.importance[addresses]


def profile_projection(table):
    """Use actual packed addresses and masks, and compare every bit."""
    ids = table.neg[0, :PROFILE]
    x = project(table.bits, ids[0])

    def reference(a):
        return refit.unpack(table.bits[a], table.owners.shifts).bfloat16()

    data.require(torch.equal(x, reference(ids[0])), "projection differs from unsigned pack")
    del x
    events = {"dense": [], "fused": []}
    for j, order in enumerate(ids):
        methods = (("dense", reference), ("fused", lambda a: project(table.bits, a)))
        for label, fn in methods[::-1] if j % 2 else methods:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn(order)
            b.record()
            events[label].append((a, b))
    torch.cuda.synchronize()
    return {k: float(np.median([a.elapsed_time(b) for a, b in v])) for k, v in events.items()}


@torch.no_grad()
def profile_matrix(table):
    """Interleave the GEMMs on a real batch at the mixed precision boundary."""
    from casmi.inverse import isomer

    torch.manual_seed(37883)
    model = isomer.Isomer("catalogue").cuda()
    model.prior.copy_(table.prior)
    rows = table.rows[0, 0]
    bank, groups, log_weight = table.gather(table.neg[0, 0])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        query, _ = model.spectrum(*table.owners.observations(rows))
        x = model.candidate(bank)
        current = model.candidate(table.owners.fingerprints(rows))
        z = (query @ current.T).float()
        other = (query @ x.T).float()
    with torch.enable_grad():
        other.requires_grad_()
        loss = isomer._expanded(z, other, table.owners.groups[rows], table.live[0], groups, log_weight)
        dy = torch.autograd.grad(loss.sum(), other)[0].bfloat16()
    q = query.bfloat16()
    c = x.bfloat16()
    ops = {
        "forward": (q, c.T),
        "query": (dy, c),
        "candidate": (dy.T, q),
        "latent": (dy.T, q[:, refit.BITS :]),
    }
    full = dy.T @ q
    part = dy.T @ q[:, refit.BITS :]
    delta = (part.float() - full[:, refit.BITS :].float()).abs().max().item()
    del full, part, other
    events = {k: [] for k in ops}
    order = tuple(ops)
    for j in range(PROFILE):
        for label in order if j % 2 else order[::-1]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            torch.mm(*ops[label])
            b.record()
            events[label].append((a, b))
    torch.cuda.synchronize()
    return dict(
        max_abs=delta,
        median_ms={k: float(np.median([a.elapsed_time(b) for a, b in v])) for k, v in events.items()},
    )


def optimize(arm, table, *, profile):
    from casmi.inverse import isomer

    torch.manual_seed(37883)
    model = isomer.Isomer(arm).cuda()
    model.prior.copy_(table.prior)
    lr = torch.zeros((), device="cuda")
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, fused=True, capturable=True)
    rows = torch.empty_like(table.rows[0, 0])
    live = torch.empty_like(table.live[0])
    addr = torch.empty_like(table.neg[0, 0])
    denominator = len(table.owners.packed) / len(table.live)
    sums = torch.zeros(5, device="cuda")

    def step(width):
        optim.zero_grad(set_to_none=True)
        q = table.owners
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = isomer.objective(
                model,
                *q.observations(rows),
                q.fingerprints(rows),
                q.groups[rows],
                live,
                *table.gather(addr[:width]),
                kernel=base.KERNEL,
            )
        (losses[0] / denominator).backward()
        optim.step()
        sums.add_(losses.detach())

    stream = torch.cuda.Stream()
    graphs = {}
    capture = {}
    timings = {"fixed": [], "bucket": []}
    stream.wait_stream(torch.cuda.current_stream())
    history, times = [], []
    n_epochs = 2 if profile else base.EPOCHS
    batches = len(table.live)
    with torch.cuda.stream(stream):
        steps = 0
        for epoch in range(n_epochs):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            sums.zero_()
            begin.record()
            for batch in range(batches):
                rows.copy_(table.rows[epoch, batch])
                live.copy_(table.live[batch])
                addr.copy_(table.neg[epoch, batch])
                lr.copy_(table.lr[epoch, batch])
                fixed = profile and steps % 4 in (0, 3)
                width = addr.numel() if fixed else int(table.widths[epoch, batch])
                if steps < 4:
                    step(width)
                else:
                    if width not in graphs:
                        start = perf_counter()
                        graph = torch.cuda.CUDAGraph()
                        # Separate pools avoid assumptions about subsequent order.
                        with torch.cuda.graph(graph, stream=stream):
                            step(width)
                        graphs[width] = graph
                        capture[str(width)] = perf_counter() - start
                    if profile:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                    graphs[width].replay()
                    if profile:
                        b.record()
                        timings["fixed" if fixed else "bucket"].append((a, b))
                steps += 1
            end.record()
            times.append((begin, end))
            history.append(sums.clone())
    torch.cuda.current_stream().wait_stream(stream)
    losses = (torch.stack(history) / (denominator * batches)).cpu().numpy()
    data.require(np.isfinite(losses).all() and losses.shape == (n_epochs, 5), "invalid training losses")
    data.require(int(optim.state[model.mass]["step"].item()) == steps, "incomplete optimizer updates")
    seconds = [a.elapsed_time(b) / 1000 for a, b in times]
    stats = dict(
        arm=arm,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=seconds,
        replay_ms=1000 * sum(seconds) / steps,
        capture_s=capture,
    )
    if profile:
        stats["mean_ms"] = {k: float(np.mean([a.elapsed_time(b) for a, b in v])) for k, v in timings.items()}
        stats["median_ms"] = {
            k: float(np.median([a.elapsed_time(b) for a, b in v])) for k, v in timings.items()
        }
        stats["replay_ms"] = stats["mean_ms"]["bucket"]
    else:
        stats["loss"] = losses.tolist()
    return model, stats


def run(inputs, *, profile=False):
    from casmi.inverse import isomer
    from scripts.discovery import isomer_support

    base.configure()
    source = contract()
    started = perf_counter()
    table = Training(inputs, isomer_support.load())
    stats = dict(
        contract=source,
        binding=inputs.binding,
        trainer=data.digest(DRIVER),
        schedule=table.stats,
        upload_s=perf_counter() - started,
        kernel=base.KERNEL,
        batch=data.BATCH,
    )
    print("Schedule", table.stats, flush=True)
    if profile:
        stats["projection_ms"] = profile_projection(table)
        stats["matrix"] = profile_matrix(table)
    weights = {}
    for arm in isomer.ARMS:
        model, stats[arm] = optimize(arm, table, profile=profile)
        if not profile:
            weights[arm] = {k: v.cpu() for k, v in model.state_dict().items()}
        del model
        print(arm, stats[arm]["replay_ms"], "ms per batch", flush=True)
    stats.update(
        elapsed_s=perf_counter() - started,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    data.require(source == contract(), "changed recipe")
    return weights, stats


def fit(plan, root, pin, sources):
    data.require(sources == contract_digest(contract()), "changed fit source")
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        weights, report = run(data.fitting(plan, data.TEACHER))
        data.require(contract_digest(report["contract"]) == sources, "changed source pin")
        stats.update(report)
        return lambda stream: torch.save(weights, stream)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=train, **declaration(root))
    return dict(
        teacher=data.TEACHER, pin=pin, parent=model.reference(), weights=data.digest(model.artifact), **stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "plan", "fit"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    args = parser.parse_args()
    plan = panel_nested.Plan()
    root = ROOT / "fit"
    if args.command == "plan":
        print("Pins", *prepare(plan, root))
        return
    with usage.Scope() as scope:
        if args.command == "profile":
            _, result = run(data.fitting(plan, data.TEACHER), profile=True)
        else:
            result = fit(plan, root, args.pin, args.sources)
    result.update(scope=scope.report(), process=usage.process(), allow_promotion=False)
    if args.command == "profile":
        print(json.dumps(result, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Frozen", data.digest(path), result["scope"], result["process"], flush=True)


if __name__ == "__main__":
    main()
