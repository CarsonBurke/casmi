"""One out-of-fold Structure price and its five terms on every held placement context."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import fit_routes_sweep, fit_structure
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_placement_bits as prep
from scripts.discovery.refit_model_data import require

PROFILE = "24dd526eddfb121899213c348c00159192363c516f135dd562ab4d46e357ab77"
ROOT = prep.base.ROOT / "prices"
OOF = prep.base.novel.fit.source.fit_structure_issue_release.OOF
TILE = 4096
BLOCK = 16 * TILE
PARTS = ((0, 2048), (2048, 6144), (6144, 8192), (8192, 9216), (9216, 10240))


def binding():
    return dict(
        fit=OOF,
        package=prep.binding(),
        profile=PROFILE,
        producer=grammar.digest(__file__),
        sources={m.__name__: grammar.digest(m.__file__) for m in (fit_routes_sweep, fit_structure, refit)},
    )


def read(tag, pin):
    f = ROOT / tag
    d = json.loads(checked(f / "receipt.json", pin).read_bytes())
    require(d["binding"] == binding() and d["stage"] == tag, "different Structure prices")
    return d


def encode(rows, owner_ids, route, models, dst):
    q = fit_routes_sweep.encode(owner_ids, route, rows, models)
    require(q.shape == (len(rows), 10240), "different Structure width")
    digest = sha256()
    with (dst / "queries").open("xb") as stream:
        for block in q.split(1024):
            x = block.cpu().numpy()
            digest.update(x)
            stream.write(x)
    return q, digest.hexdigest()


def restore(rows, doc):
    path = ROOT / "profile" / "queries"
    require(
        path.stat().st_size == len(rows) * 10240 * 4 and doc["owners"] == grammar.sha(rows),
        "wrong stored query axis",
    )
    q = torch.empty((len(rows), 10240), device="cuda")
    digest = sha256()
    with path.open("rb") as f:
        for part in q.split(1024):
            x = np.fromfile(f, np.float32, part.numel())
            digest.update(x)
            part.copy_(torch.from_numpy(x.reshape(part.shape)))
    require(digest.hexdigest() == doc["queries"], "changed stored query")
    return q, doc["queries"]


def axis(plan, route, rows, a, b):
    """Compact each candidate and receiver once per intersected (route, tile)."""
    wanted = np.flatnonzero((plan["rows"] >= a) & (plan["rows"] < b))
    sid = plan["rows"][wanted] - a
    owner = np.repeat(plan["owners"], np.diff(plan["ptr"]))[wanted]
    user = np.searchsorted(rows, owner)
    group = 2 * (sid // TILE) + route[owner]
    order = np.argsort(group, kind="stable")
    pos = np.r_[0, np.bincount(group, minlength=2 * ((b - a + TILE - 1) // TILE)).cumsum()]
    users = []
    slots = []
    indices = np.empty(len(order), np.int32)
    selected = np.empty(len(order), np.int32)
    schedule = []
    nu = ns = 0
    for t, (i, j) in enumerate(zip(pos[:-1], pos[1:], strict=True)):
        if j == i:
            continue
        u, indices[i:j] = np.unique(user[order[i:j]], return_inverse=True)
        r, selected[i:j] = np.unique(sid[order[i:j]] % BLOCK, return_inverse=True)
        schedule.append(
            (t // (2 * (BLOCK // TILE)), t % 2, slice(nu, nu + len(u)), slice(ns, ns + len(r)), slice(i, j))
        )
        users.append(u)
        slots.append(r)
        nu += len(u)
        ns += len(r)
    arrays = [np.concatenate(users), np.concatenate(slots), indices, selected]
    return wanted[order], schedule, [torch.as_tensor(x, device="cuda", dtype=torch.long) for x in arrays]


def price(q, models, path, meta, schedule, arrays):
    users, slots, indices, selected = arrays
    lo, hi = meta["low"], meta["high"]
    require(path.stat().st_size == (hi - lo) * prep.WIDTH, "invalid descriptor width")
    scores = torch.empty((len(indices), len(PARTS) + 1), device=q.device)
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    digest = sha256()

    def block(f):
        x = np.fromfile(f, dtype=np.uint8, count=BLOCK * prep.WIDTH)
        digest.update(x)
        return x.reshape(-1, prep.WIDTH)

    index = 0
    with path.open("rb") as f, ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(block, f)
        for k in range((hi - lo + BLOCK - 1) // BLOCK):
            buf = future.result()
            future = reader.submit(block, f)
            packed = torch.from_numpy(buf).to(q.device)
            while index < len(schedule) and schedule[index][0] == k:
                _, model, u, r, out = schedule[index]
                x = refit.unpack(packed.index_select(0, slots[r]), shifts).float()
                c = models[model].candidate(x)
                v = q.index_select(0, users[u])
                pair = (indices[out], selected[out])
                scores[out, 0] = (v @ c.T)[pair]
                for channel, (a, b) in enumerate(PARTS, 1):
                    scores[out, channel] = (v[:, a:b] @ c[:, a:b].T)[pair]
                index += 1
        require(
            future.result().size == 0 and digest.hexdigest() == meta["fingerprints"],
            "changed descriptor stream",
        )
    require(index == len(schedule) and torch.isfinite(scores).all().item(), "incomplete price stream")
    return scores.cpu().numpy()


@torch.inference_mode()
def project(root, tag, prior, pin):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    t = perf_counter()
    plan = prep.read(PROFILE)
    del plan["recipe"], plan["known"]
    packed = prep.ROOT / tag
    meta = json.loads(checked(packed / "receipt.json", pin).read_bytes())
    require(
        meta["binding"] == prep.binding() and meta["stage"] == tag and (not prior or meta["plan"] == PROFILE),
        "foreign materialization",
    )
    owner, route, models = fit_structure.load(OOF)
    require(
        grammar.sha(owner) == prep.base.binding()["owner"] and not any(m.training for m in models),
        "invalid OOF models",
    )
    rows = np.unique(plan["owners"])
    t1 = perf_counter()
    if prior:
        q, digest = restore(rows, read("profile", prior))
    else:
        q, digest = encode(rows, owner, route, models, root)
    t2 = perf_counter()
    arg, schedule, arrays = axis(plan, route, rows, meta["low"], meta["high"])
    torch.cuda.synchronize()
    t3 = perf_counter()
    scores = price(q, models, packed / "packed.u8", meta, schedule, arrays)
    t4 = perf_counter()
    require(scores.shape == (len(arg), 6), "bad split prices")
    drift = float(np.abs(scores[:, 0] - scores[:, 1:].sum(1)).max())
    result = root / "costs.npz"
    np.savez(result, position=arg.astype("<i4"), scores=scores)
    desc = dict(
        owners=grammar.sha(rows),
        queries=digest,
        slots=len(rows),
        output=len(arg),
        sha=grammar.digest(result),
        max_channel_sum_error=drift,
        projections=len(arrays[1]),
        setup_s=t1 - t,
        query_s=t2 - t1,
        schedule_s=t3 - t2,
        price_s=t4 - t3,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(desc, flush=True)
    return desc


def run(pin, prior):
    tag = "remaining" if prior else "profile"
    require(bool(prior) == (pin != PROFILE), "incomplete paired release")
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "existing Structure issue")
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            stats = project(root, tag, prior, pin)
        grammar.stamp(
            root / "receipt.json",
            dict(
                stage=tag,
                binding=binding(),
                observations=pin,
                previous=prior,
                usage=usage.process(),
                scope=scope.report(),
                **stats,
            ),
        )
        root.rename(ROOT / tag)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits", default=PROFILE)
    p.add_argument("--previous")
    args = p.parse_args()
    run(args.bits, args.previous)
