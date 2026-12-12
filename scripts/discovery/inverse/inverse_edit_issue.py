"""Blindly project displaced measurements through the frozen complementary FIT models."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import inverse_edit_inputs as source
from scripts.discovery.refit_model_data import BATCH, digest, require

s = source.s
INPUTS = "f701532e2908ba6c101171cd1d8b9807289541e86ad39588a35e1bf5852a2deb"
ARMS = source.view.ARMS
STEP = source.PREFIX
BLOCK = 4096


def binding():
    return dict(inputs=INPUTS, source=source.binding(), issuer=digest(__file__), refit=digest(refit.__file__))


def read(path, pin):
    require(
        not path.is_symlink() and not path.stat().st_mode & 0o222 and digest(path) == pin, "changed issue"
    )
    return json.loads(path.read_bytes())


def check(value, truth):
    require(
        value.shape == (len(truth), len(ARMS))
        and np.isfinite(value).all()
        and np.allclose(value[:, 0], truth, atol=3.1e-5, rtol=1e-6),
        "identity disagreement",
    )
    discrepancy = float(np.max(np.abs(value[:, 0] - truth)))
    value[:, 0] = truth
    return discrepancy


def maprows(x):
    first = np.searchsorted(x["keys"], np.arange(len(x["first"]) + 1) * s.D)
    base = np.arange(len(first)) + first * (len(ARMS) - 1)
    require(np.array_equal(x["keys"][x["query"]] // s.D, x["owner"]), "misaligned edit")
    owner = x["owner"]
    starts = x["query"] * (len(ARMS) - 1) + owner + 1
    return base, np.column_stack((base[owner], starts[:, None] + np.arange(len(ARMS) - 1))).astype(np.int32)


def spectrum(models, route, base, begin, end, files):
    """Route each owner's full set together through the same fold, including the identity."""
    query = torch.empty((base[end] - base[begin], refit.BITS + models[0].query.out_features), device="cuda")
    offset = begin
    for info in files:
        a, b = info["begin"], info["end"]
        if not begin <= a < end:
            continue
        path = source.FOLDER / f"{a}.npz"
        require(offset == a and b <= end and digest(path) == info["pin"], "misordered or foreign shard")
        with np.load(path) as shard:
            ptr, words = shard["offsets"], shard["packed"]
        require(
            len(ptr) == 1 + base[b] - base[a] and ptr[-1] == len(words) and np.all(np.diff(ptr) > 0),
            "broken CSR",
        )
        # Pad at the dedicated sink address used by the original dense gather.
        words = torch.as_tensor(words.view(np.int32), device="cuda")
        stops = torch.as_tensor(ptr, device="cuda")
        column = torch.arange(info["max_tokens"], device="cuda")
        fold = np.repeat(route[a:b], np.diff(base[a : b + 1]))
        for r, model in enumerate(models):
            selected = torch.as_tensor(np.flatnonzero(fold == r), device="cuda")
            for ix in selected.split(BATCH):
                if not len(ix):
                    continue
                where = stops[ix, None] + column
                valid = where < stops[ix + 1, None]
                w = words[where.masked_fill_(~valid, 0)]
                idx = (w.long() & 65535).masked_fill_(~valid, refit.WIDTH)
                val = (w & -65536).view(torch.float32).masked_fill_(~valid, 0.0)
                query[ix + int(base[a] - base[begin])] = model.spectrum(idx, val)[0]
        offset = b
    require(offset == end, "incomplete observations")
    return query


def cache_plan(x):
    """Only route-specific drawings in multiple windows need their learned code retained."""
    draws = x["draw"]
    windows = x["owner"] // STEP
    route = x["route"][x["owner"]]
    size = len(x["logical"])
    plan = np.full((2, size), -1, np.int32)
    count = 0
    for r in range(2):
        keep = route == r
        first, last = np.full(size, windows.max() + 1, np.int32), np.full(size, -1, np.int32)
        np.minimum.at(first, draws[keep], windows[keep])
        np.maximum.at(last, draws[keep], windows[keep])
        shared = first < last
        plan[r, shared] = count + np.arange(shared.sum())
        count += int(shared.sum())
    return plan, count


def score(model, query, packed, draw, take, slots, seen, cache):
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    unique, address = np.unique(draw, return_inverse=True)
    order = np.argsort(address)
    cuts = np.searchsorted(address[order], np.arange(0, len(unique) + BLOCK, BLOCK))
    old = seen[unique]
    index = slots[unique]
    require(np.all(index[old] >= 0), "uncached duplicate")
    seen[unique] = True
    rows = torch.as_tensor(take[order], device="cuda")
    where = torch.as_tensor(address[order], device="cuda")
    result = torch.empty(rows.shape, device="cuda")
    for j, start in enumerate(range(0, len(unique), BLOCK)):
        sl = slice(start, start + BLOCK)
        table, lookup = (
            (packed[0], packed[1][unique[sl]]) if isinstance(packed, tuple) else (packed, unique[sl])
        )
        bits = refit.unpack(table[torch.as_tensor(lookup, device="cuda")], shifts).float()
        stale = old[sl]
        pick = torch.as_tensor(np.flatnonzero(~stale), device="cuda")
        hidden = cache.new_empty((len(bits), cache.shape[1]))
        if len(pick):
            hidden[pick] = F.normalize(model.structure(bits[pick]))
        for mask, store in ((stale, False), ((index[sl] >= 0) & ~stale, True)):
            if mask.any():
                local = torch.as_tensor(np.flatnonzero(mask), device="cuda")
                dest = torch.as_tensor(index[sl][mask], device="cuda")
                if store:
                    cache[dest] = hidden[local]
                else:
                    hidden[local] = cache[dest]
        code = torch.cat((F.normalize(bits), hidden), 1)
        for a in range(cuts[j], cuts[j + 1], BLOCK):
            edge = slice(a, min(a + BLOCK, cuts[j + 1]))
            left = query[rows[edge]]
            right = code[where[edge] - start]
            result[edge] = torch.bmm(left, right.unsqueeze(-1)).squeeze(-1)
    out = np.empty(take.shape, np.float32)
    out[order] = result.cpu().numpy()
    return out, int((~old).sum())


def save(name, arrays):
    path = s.ROOT / f"{name}.npz"
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    path.chmod(0o444)
    return digest(path)


def load(pin):
    report = read(s.ROOT / "issue.json", pin)
    path = s.ROOT / "issue.npz"
    require(report["binding"] == binding() and digest(path) == report["file"], "different price source")
    with np.load(path) as z:
        return dict(z), report


@torch.inference_mode()
def issue(prefix):
    start = perf_counter()
    inputs = read(s.ROOT / "inputs.json", INPUTS)
    x, pin = source.axis()
    path = s.STAGE / "rows.npy"
    require(inputs["binding"] == source.binding() and digest(path) == pin, "changed support or input")
    bits = np.load(path, mmap_mode="r")
    _, routing, models = s.fit_structure.load(s.FIT)
    require(np.array_equal(routing[x["first"]], x["route"]), "wrong complement")
    base, rows = maprows(x)
    plan, count = cache_plan(x)
    cache = torch.empty((count, models[0].query.out_features), device="cuda")
    seen = np.zeros(plan.shape, bool)
    route = x["route"][x["owner"]]
    prior = x["owner"] < STEP
    result = np.empty(rows.shape, np.float32)
    done = 0
    if prefix:
        doc = read(s.ROOT / "profile.json", prefix)
        path = s.ROOT / "profile.npz"
        require(doc["binding"] == binding() and digest(path) == doc["file"], "different profile")
        with np.load(path) as z:
            result[prior] = z["result"]
            seen[route[prior], x["draw"][prior]] = True
            which = np.flatnonzero((plan >= 0) & seen)
            cache[torch.as_tensor(plan.flat[which], device="cuda")] = torch.as_tensor(
                z["hidden"], device="cuda"
            )
        done = doc["drawings"]
        packed = torch.tensor(bits, device="cuda")
    else:
        compact = np.unique(x["draw"][prior])
        packed = torch.as_tensor(bits[compact], device="cuda")
        # Route tables stay on original logical IDs, remap gathers in profile only.
        mapping = np.full(len(bits), -1, np.int32)
        mapping[compact] = np.arange(len(compact))
    ready = perf_counter()
    print("ready", ready - start, count, flush=True)
    windows = range(STEP, len(x["first"]), STEP) if prefix else [0]
    worst = 0.0
    for begin in windows:
        end = min(begin + STEP, len(x["first"]))
        query = spectrum(models, x["route"], base, begin, end, inputs["files"])
        for r, model in enumerate(models):
            take = np.flatnonzero((x["owner"] >= begin) & (x["owner"] < end) & (route == r))
            if not len(take):
                continue
            draw = x["draw"][take]
            table = packed if prefix else (packed, mapping)
            values, number = score(
                model, query, table, draw, rows[take] - int(base[begin]), plan[r], seen[r], cache
            )
            worst = max(worst, check(values, x["native"][take]))
            result[take] = values
            done += number
        del query
        if begin in (0, STEP):
            print("window", begin, end, done, worst, perf_counter() - ready, flush=True)
    if prefix:
        require(done == 1753827 and np.array_equal(result[:, 0], x["native"]), "incomplete projection")
        arrays = dict(zip(ARMS, result.T, strict=True))
    else:
        which = np.flatnonzero((plan >= 0) & seen)
        arrays = dict(
            result=result[prior], hidden=cache[torch.as_tensor(plan.flat[which], device="cuda")].cpu().numpy()
        )
    name = "issue" if prefix else "profile"
    return dict(
        binding=binding(),
        file=save(name, arrays),
        prefix=prefix,
        drawings=done,
        worst=worst,
        cuda=torch.cuda.max_memory_reserved() / 2**30,
        ready_s=ready - start,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix")
    arg = parser.parse_args()
    with usage.Scope() as scope:
        doc = issue(arg.prefix)
    doc.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in doc.items() if k != "binding"})
    print(s.shared.save(doc, s.ROOT / ("issue.json" if arg.prefix else "profile.json")))
