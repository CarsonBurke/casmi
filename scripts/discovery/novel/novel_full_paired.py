"""Pair first-layer implementations over exactly the same measured parent evidence."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import binary_projection, refit
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_price as base
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = base.ROOT
PROFILE = "2543b6dcd828dbe1f6a11ba9c02ad40c99777aed34f57d2b190bcd901635024b"
MODES = ("reference", "joined", "split")


def binding():
    return dict(
        first=PROFILE,
        pricing=base.binding(),
        projection=io.digest(binary_projection.__file__),
        paired=io.digest(__file__),
        variants=list(MODES),
        stored=MODES[0],
    )


def prices(mode, query, stems, combined, counts, shifts, packed):
    if mode == "reference" or (mode == "joined" and not np.all(counts)):
        return base.project(query, stems, counts, shifts, packed, False)
    bits = refit.unpack(packed, shifts).float()
    return combined.score(query, bits, counts, split=mode == "split")


def windows(h):
    live = np.setdiff1d(np.flatnonzero(h["counts"][:, 0]), h["profile"], assume_unique=True)
    probe = live[np.linspace(0, len(live) - 1, 64, dtype=int)]
    return probe, np.setdiff1d(live, probe, assume_unique=True)


def prepare(device, table, profile):
    allow = torch.full((base.observed_bank.ROWS,), 7, device=device, dtype=torch.uint8)
    allow[base.upload(table["veto"])] = base.upload(table["exception"])
    return (base.upload(table["role"]), allow, base.upload(table["margin"]), base.upload(profile["adjusted"]))


def push(state, handles, block, owner, pieces, raw):
    role, allow, measured, adjusted = handles
    start = block * base.TILE
    n = raw.shape[1]
    scores = raw.new_full((2, len(owner), n + base.KEEP), -torch.inf)
    base._mix[(len(pieces),)](
        pieces,
        owner,
        role,
        allow[start:],
        measured,
        adjusted,
        raw,
        scores,
        n,
        scores.stride(0),
        base.KEEP,
        base.fit_routes_stream.CHUNK,
        num_warps=1,
    )
    state.push(start, owner, raw, scores)


def measure(table, a, q, routes, stems, blocks):
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    shared = binary_projection.BinaryStems(stems, diagnostics=True)
    heads = [base.Prefix(len(q)) for _ in MODES]
    handles = prepare(q.device, table, a)
    rounds = []
    checks = []
    distinct = items = 0
    for j, (block, ids, jobs, counts, packed) in enumerate(base.stream(table, routes, blocks)):
        owner, pieces, bits = map(base.upload, (ids, jobs, packed))
        x = q[owner]
        order = np.roll(np.arange(len(MODES)), j)
        stamp = [torch.cuda.Event(enable_timing=True) for _ in range(len(MODES) + 1)]
        out = [None] * len(MODES)
        stamp[0].record()
        for step, k in enumerate(order):
            out[k] = prices(MODES[k], x, stems, shared, counts, shifts, bits)
            stamp[step + 1].record()
        distinct += int(np.all(counts))
        items += out[0].numel()
        rounds.append((order, stamp, bool(np.all(counts))))
        checks.append(
            torch.stack(
                [torch.stack(((o - out[0]).abs().max(), (o != out[0]).sum().double())) for o in out[1:]]
            )
        )
        for state, raw in zip(heads, out, strict=True):
            push(state, handles, block, owner, pieces, raw)
        del raw, out
    torch.cuda.synchronize()
    errors = torch.stack(checks).cpu().numpy()
    timing = np.asarray(
        [
            np.array([a.elapsed_time(b) for a, b in zip(s[:-1], s[1:], strict=True)])[ix.argsort()]
            for ix, s, _ in rounds[1:]
        ]
    )
    same = [s for _, _, s in rounds[1:]]
    changes = {}
    for name, head in zip(MODES[1:], heads[1:], strict=True):
        diff = head.address != heads[0].address
        missed = head.address.sort(-1).values != heads[0].address.sort(-1).values
        changes[name] = dict(
            order=int(diff.sum()),
            order512=int(diff[:, :, :512].sum()),
            sets=int(missed.any(-1).sum()),
            positions=int((head.score != heads[0].score).sum()),
        )
    report = dict(
        mean=timing.mean(0).tolist(),
        median=np.median(timing, axis=0).tolist(),
        all_mean=timing[same].mean(0).tolist(),
        all_tiles=distinct,
        checked=items,
        changed=errors[:, :, 1].sum(0).astype(np.int64).tolist(),
        worst=errors[:, :, 0].max(0).tolist(),
        changes=changes,
    )
    return heads[0].values(), report


def inputs():
    proof = read_receipt(ROOT / "profile.json", PROFILE)
    require(proof["binding"] == base.binding() and proof["profile"] is True, "wrong physical projection")
    doc, h = base.grid.load(base.context.LAYOUT)
    _, a = base.context.load(base.CONTEXT)
    q, routes, stems = base.queries(doc, h)
    require(proof["routing"] == io.sha(routes), "changed routing")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return h, a, q, routes, stems


def save(name, out, blocks):
    path = ROOT / f"{name}.npz"
    with TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch) / path.name
        np.savez(tmp, **out, tiles=blocks)
        require(not path.exists(), "already issued")
        tmp.rename(path)
    return io.digest(path)


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    t = perf_counter()
    h, a, q, routes, stems = inputs()
    blocks, _ = windows(h)
    ready = perf_counter()
    out, result = measure(h, a, q, routes, stems, blocks)
    done = perf_counter()
    return dict(
        binding=binding(),
        sha=save("paired", out, blocks),
        routing=io.sha(routes),
        timing=result,
        setup_s=ready - t,
        loop_s=done - ready,
        total_s=perf_counter() - t,
    )


def load(pin):
    doc = read_receipt(ROOT / "paired.json", pin)
    require(doc["binding"] == binding(), "wrong physical comparison")
    with np.load(checked(ROOT / "paired.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    base.refit_model.configure()
    with usage.Scope() as scope:
        result = run()
    result.update(
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        gpu=torch.cuda.max_memory_allocated() / 2**30,
    )
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "paired.json", result)
