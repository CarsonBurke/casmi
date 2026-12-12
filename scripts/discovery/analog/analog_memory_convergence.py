"""Exact incidence of exchange offers in the observed donor neighbourhood.

Use all authorized donors, never truth keys. New action certificates are
stored as a sparse extension of the already published exchange dictionary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory_convergence as law
from casmi.inverse import completion_omission
from casmi.structure.digests import DigestStore
from scripts.discovery import analog_memory_exchange as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT.parent.parent / "convergence"
ORDER = source.order
MENU = ORDER.inventory.pack
SCREEN = MENU.screen
NAMES = law.NAMES


def binding(profile):
    return dict(
        schema="casmi.discovery.analog-convergence.v1",
        producer=data.digest(__file__),
        profile=profile,
        order=source.PIN,
        index=SCREEN.PIN,
        drawings=ORDER.inventory.PIN,
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                law,
                completion_omission,
                ORDER,
                MENU,
                SCREEN.index,
                SCREEN.index.shift,
            )
        },
        names=list(NAMES),
        promotion=False,
    )


def _lookup(table, ids):
    if not len(table):
        return np.full(len(ids), -1, np.int64)
    result = np.searchsorted(table, ids)
    result[table[np.minimum(result, len(table) - 1)] != ids] = -1
    return result


def cold_codes(idx, ids):
    """Sorted physical ids keep the graph store read in monotonically increasing order."""
    parent = np.searchsorted(idx["offset"], ids, side="right") - 1
    sid = idx["physical"][parent]
    cols = MENU.grammar.model.store_columns()
    aoff, atom, boff, bonds, state = tuple(cols[k] for k in MENU.COLS)
    require(np.all(cols["status"][sid] == 0), "unknown donor graph")
    size = (aoff[sid + 1] - aoff[sid]) + (boff[sid + 1] - boff[sid]) + 1
    ptr = np.r_[np.int64(0), np.cumsum(size, dtype=np.int64)]
    code = law.extend(aoff, atom, boff, bonds, state, sid, idx["info"][ids], ptr)
    cache.release_random()
    return ptr, code


def compact(ids, ptr, raw, prior, remap):
    """Store one physical code per new action or reuse a positively matched earlier one."""
    address = np.arange(len(ids))
    fresh = -1 - prior - address
    keep = remap == fresh
    lengths = np.diff(ptr)
    chosen = np.flatnonzero(keep)
    start = np.r_[0, np.cumsum(lengths[keep], dtype=np.int64)]
    live = remap <= -1 - prior
    target = -1 - prior - remap[live]
    require(np.all(keep[target]), "cyclic certificate links")
    remap[live] = -1 - prior - np.searchsorted(chosen, target)
    out = raw[np.repeat(keep, lengths)]
    require(start[-1] == len(out), "missing code")
    return dict(address=ids, ref=remap, ptr=start, code=out)


def certify(idx, menu, raw, actions, previous):
    distinct, inverse = np.unique(actions, return_inverse=True)
    inverse = inverse.reshape(actions.shape)
    known = _lookup(menu["action"], distinct)
    extra = _lookup(previous["address"], distinct)
    require(not ((known >= 0) & (extra >= 0)).any(), "repeated overlay")
    unseen = (known < 0) & (extra < 0)
    count = len(previous["ptr"]) - 1
    known[extra >= 0] = previous["ref"][extra[extra >= 0]]
    pending = distinct[unseen]
    ptr, code = cold_codes(idx, pending)
    references = -1 - count - np.arange(len(pending))
    known[unseen] = references
    links = known[inverse]
    verified = law.matched(links, raw, menu["ptr"], previous["code"], previous["ptr"], code, ptr)
    # Candidate addresses are either prior issued actions or catalogue
    # roots. They cannot themselves require a further move for lookup.
    moved = verified & (links[:, 0] <= -1 - count)
    references[-1 - count - links[moved, 0]] = links[moved, 1]
    saved = compact(pending, ptr, code, count, references)
    return (
        verified,
        saved,
        dict(
            probes=len(actions),
            addresses=len(distinct),
            new=len(pending),
            reused=int((extra >= 0).sum()),
            refused=int((code[ptr[:-1]] == 0).sum()),
            persisted=len(saved["ptr"]) - 1,
            correct=int(verified.sum()),
        ),
    )


def sources():
    sealed = ORDER.load(source.PIN)
    menu, raw = MENU.drawings(ORDER.inventory.PIN)
    idx = SCREEN.index.load(SCREEN.PIN)
    requests = []
    for role in ORDER.ROLES:
        mask = np.isfinite(sealed[role + "_logits"][ORDER.ARMS.index("contact"), :, 128:])
        h = sealed[role + "_h"]
        require((h[mask] >= 0).all(), "invalid exchange position")
        requests.append(np.where(mask, h, -1))
    slots = np.concatenate(requests)
    live = slots >= 0
    axes = [sealed[r + "_sid"] for r in ORDER.ROLES]
    require(
        np.array_equal(idx["sid"], np.concatenate(axes)) and np.all(np.diff(menu["action"]) > 0),
        "different donor exposure",
    )
    rows = SCREEN.density.lookup(idx)[0]
    inject = np.full(rows.shape, -1, np.int64)
    inject[live] = menu["action"][menu["back"][slots[live]]]
    require(np.max(idx["offset"]) < 2**31 and idx["sid"].shape[1] == law.WIDTH, "unsupported addresses")
    targets = np.column_stack((np.where(rows >= 0, idx["offset"][rows], -1), inject))
    dig = DigestStore()
    dig.check()
    skel = np.zeros_like(rows, dtype=np.uint64)
    skel[rows >= 0] = dig.skeleton[idx["sid"][rows >= 0]]
    require(skel[rows >= 0].all(), "missing skeleton")
    profile = np.concatenate(
        [
            np.linspace(0, len(axis) - 1, 26, dtype=int) + start
            for start, axis in zip((0, len(axes[0])), axes, strict=True)
        ]
    )
    return menu, raw, idx, rows, targets, skel, profile


def evaluate(fields, previous, profile_mode):
    menu, raw, idx, rows, targets, skeleton, profile = fields
    sample = profile if profile_mode else np.setdiff1d(np.arange(len(rows)), profile)
    require(
        np.array_equal(previous["owner"], np.array([], int) if profile_mode else profile),
        "projection prefix changed",
    )
    start = perf_counter()

    def search(q):
        return law.screen(idx["keys"], idx["offset"], rows[q], targets[q])

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        first = search(sample[0])
        warm = perf_counter()
        result = [first, *pool.map(search, sample[1:])]
    edges = np.concatenate([v[1] for v in result])
    off = np.r_[0, np.cumsum([len(v[1]) for v in result])]
    owners = np.repeat(sample, np.diff(off))
    verify = np.column_stack((edges[:, 2], targets[owners, edges[:, 0]]))
    require(np.all(verify >= 0), "inactive offer")
    found = perf_counter()
    print("Screened", len(sample), len(verify), warm - start, found - warm, flush=True)
    accepted, saved, stats = certify(idx, menu, raw, verify, previous)
    certified = perf_counter()
    print("Verified", stats, certified - found, flush=True)

    def emit(j):
        span, proposals = result[j]
        return law.evidence(span, proposals, accepted[off[j] : off[j + 1]], idx["info"], skeleton[sample[j]])

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        output = [emit(0), *pool.map(emit, range(1, len(sample)))]
    values = np.stack([v[0] for v in output])
    active = np.stack([v[1] for v in output])
    require(
        np.isfinite(values).all()
        and np.array_equal(values[:, :, 0], active.sum(2))
        and np.array_equal(values[:, 128:, 0] > 0, targets[sample, 128:] >= 0)
        and np.all(values[:, :, 10] <= values[:, :, 0] + 1e-6)
        and not np.diagonal(active[:, :128], axis1=1, axis2=2).any(),
        "invalid convergence",
    )
    # Keep every successful action once for subsequent independent audit.
    payload = dict(
        owner=sample,
        values=values,
        incidence=np.packbits(active, axis=2),
        evidence=np.column_stack((owners[accepted], edges[accepted])).astype(np.int32),
        **saved,
    )
    stats.update(
        owner_count=len(sample),
        controls=int(active[:, :128].any(2).sum()),
        generated=int(active[:, 128:].any(2).sum()),
        active=int(active.sum()),
        candidate_pairs=int(values[:, :, 5].sum()),
        shared_pairs=int(values[:, :, 7].sum()),
        screen_compile_s=warm - start,
        search_s=found - warm,
        certify_s=certified - found,
        pool_s=perf_counter() - certified,
    )
    return payload, stats


def read(name, pin, profile):
    root = ROOT / name
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "support.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unverified convergence directory",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unexpected convergence receipt")
    doc = json.loads(raw)
    require(doc["header"] == binding(profile), "changed physical bindings")
    with (root / "support.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "damaged support")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            return dict(archive)


def issue(profile, scope):
    name = "profile" if profile is None else "remainder"
    require(not (ROOT / name).exists(), "repeated evidence")
    start = perf_counter()
    doc = binding(profile)
    if profile is None:
        previous = dict(
            owner=np.empty(0, int),
            address=np.empty(0, np.int64),
            ptr=np.zeros(1, np.int64),
            code=np.empty(0, np.int32),
            ref=np.empty(0, np.int64),
        )
    else:
        previous = read("profile", profile, None)
    fields = sources()
    loaded = perf_counter()
    print("Loaded", loaded - start, flush=True)
    payload, stats = evaluate(fields, previous, profile is None)
    stats["load_s"] = loaded - start
    require(binding(profile) == doc, "changed recipe")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        np.savez(stage / "support.npz", **payload)
        meta = dict(
            header=doc,
            stats=stats,
            sha256=data.digest(stage / "support.npz"),
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / name)
    print(data.digest(ROOT / name / "receipt.json"), stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    with usage.Scope() as scope:
        issue(parser.parse_args().profile, scope)
    print(usage.process(), scope.report())
