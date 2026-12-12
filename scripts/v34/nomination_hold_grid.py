"""Build and authenticate only the missing positions of the held acquisition grid."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as fit
from scripts.v34 import nomination_grid as grid
from scripts.v34 import nomination_hold as held

ROOT = held.ROOT / "physics"
PROOF = held.ROOT / "proof.json"
CENSUS = "80711c468c7e8f654758aff97dd58a6861134d08a450c47ce5227f4d98c61417"
SCHEMA = "casmi.v34.nomination-grid.held.v1"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def plan():
    census = json.loads(checked(held.CENSUS, CENSUS).read_bytes())
    require(census["script"] == fit.digest(Path(held.__file__)), "census source drift")
    parent = grid.receipt(grid.PAIRED, grid.TRAINING)
    require(
        parent["pairs"] == fit.PAIR_SHA
        and parent["response"] == fit.PROJECT
        and parent["inputs"]["checkpoint"] == fit.FORWARD
        and parent["inputs"]["manifest"] == held.MANIFEST
        and tuple(parent["obs_channels"]) == grid.OBS
        and tuple(parent["global_channels"]) == grid.GLOBAL
        and parent["candidate_order"] == ["x", "y"],
        "paired physics drift",
    )
    p, ids, rows, original = held.roster()
    full = pl.read_parquet(fit.PAIRS, columns=["s", "t", "row_x", "row_y"])
    for key, cols, axis in (("ids", ("s", "t"), ids), ("rows", ("row_x", "row_y"), rows)):
        all_values = full.select(*cols).to_numpy().ravel().astype(np.int64)
        require(
            digest(all_values) == parent["inputs"][key] and np.array_equal(axis, all_values[original]),
            "wrong archive index",
        )
    off = np.load(checked(fit.PROJECTION / "off.npy", parent["inputs"]["offset_file"]), mmap_mode="r")
    d = grid.plan(p, ids, rows, original, off)
    require(
        len(d["candidate"]) == census["slots"] == 29448
        and len(ids) == 6408
        and int((np.diff(d["start"]) >= 4).sum()) == 2998
        and (np.diff(d["ion_off"]) > 0).all(),
        "held grid drift",
    )
    return p, d


def identity(d):
    sources = (
        grid.plan,
        grid.additional,
        grid.verify_increment,
        grid.assemble,
        held.nomination.nomination_grid,
    )
    return dict(
        schema=SCHEMA,
        role="local_component_zero",
        census=CENSUS,
        training=fit.RECEIPT,
        projection=fit.PROJECT,
        pairs=fit.PAIR_SHA,
        forward=fit.FORWARD,
        allow_promotion=False,
        script=fit.digest(Path(__file__)),
        obs_channels=list(grid.OBS),
        global_channels=list(grid.GLOBAL),
        helpers={f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in sources},
        axes={k: digest(v) for k, v in d.items()},
    )


def key_checks(d, pos, work):
    i, j = d["owner"][pos], d["candidate"][pos]
    require(
        len(pos) == 16632
        and np.array_equal(np.sort(pos), np.flatnonzero(d["owner"] // 2 != d["candidate"] // 2))
        and np.array_equal(work["scan_ids"], d["scans"][i])
        and np.array_equal(work["rows"], d["rows"][j])
        and np.array_equal(np.diff(work["off"]), np.diff(d["ion_off"])[pos]),
        "missing or misordered new keys",
    )


def verify_merged(d, data, archive, extra):
    """Recover the exact physical input for each reused and supplemental column."""
    off, obs, g = data["ion_off"], data["obs"], data["global"]
    require(
        np.array_equal(data["start"], d["start"])
        and np.array_equal(data["candidate"], d["candidate"])
        and np.array_equal(off, d["ion_off"])
        and np.isfinite(g).all()
        and np.isfinite(obs).all(),
        "assembled axes or scores drift",
    )
    owner, candidate = d["owner"], d["candidate"]
    old = np.flatnonzero(owner // 2 == candidate // 2)
    inc = extra["position"]
    new_off = grid.verify_increment(d, extra)
    for positions in (old, inc):
        for a in range(0, len(positions), 1024):
            ix = positions[a : a + 1024]
            n = off[ix + 1] - off[ix]
            target = grid.tape._ions(off, ix, n)
            v = obs[target]
            if positions is old:
                src = d["original"][owner[ix]]
                col = candidate[ix] % 2
                original = archive["obs"][grid.tape._ions(d["off"], src, n), np.repeat(col, n)]
                scores = archive["global"][src, col]
            else:
                original = extra["obs"][new_off[a] : new_off[a + len(ix)]]
                scores = extra["global"][a : a + len(ix)]
            require(
                np.array_equal(scores, g[ix])
                and np.array_equal(v, original)
                and np.array_equal(v[:, 14:], np.repeat(scores[:, 1::-1], n, axis=0))
                and np.array_equal(v[:, 6], v[:, 4] == 0),
                "per-position replay failed",
            )


def load(sha):
    p, d = plan()
    meta = grid.receipt(ROOT, sha)
    require(meta["identity"] == identity(d), "wrong held source or role")
    archive = grid.tape._arrays(grid.PAIRED, grid.receipt(grid.PAIRED, fit.RECEIPT), ("obs", "global"))
    extra = grid.tape._arrays(ROOT, meta, ("position", "obs", "global"))
    pos, work = grid.additional(d, meta["graph_first"])
    key_checks(d, pos, work)
    require(np.array_equal(extra["position"], pos), "stale supplemental slots")
    data = grid.assemble(d, archive, extra)
    verify_merged(d, data, archive, extra)
    return p, data


def run(sha):
    import torch

    from casmi.e2s.kpack import PackedSpectra
    from scripts.v34 import slate_physics_export as engine

    torch.set_num_threads(1)
    require(not (ROOT / "receipt.json").exists(), "already published")
    started = time.monotonic()
    _, d = plan()
    assets, ms = engine.bind()
    sp = PackedSpectra.load(held.nomination.SPECTRA)
    source = engine.original.source
    parent = grid.receipt(grid.PAIRED, fit.RECEIPT)
    peaks = source.observations(sp, d["scans"])
    q = np.load(checked(fit.PROJECTION / "q.npy", parent["inputs"]["context_file"]), mmap_mode="r")
    n = np.diff(d["off"])[d["original"]]
    require(
        np.array_equal(n, np.diff(peaks.off))
        and np.array_equal(peaks.context, q[grid.tape._ions(d["off"], d["original"], n)]),
        "changed original observation inputs",
    )
    contract = dict(
        identity=identity(d),
        kernel=assets["sources"],
        checkpoint=assets["forward"],
        config=assets["config"],
        store=assets["store"],
        fragments=engine.FRAGMENTS,
        instances=engine.INSTANCES,
        context=digest(peaks.context),
        mz=digest(peaks.mz),
        n=16632,
    )
    if sha is None:
        pos, work = grid.additional(d, False)
        key_checks(d, pos, work)
        report = engine.prove(ms, sp, work, np.arange(len(pos)))
        result = dict(contract=contract, geometry=report, ions=int(work["off"][-1]))
        return dict(proof=held.publish(PROOF, result), geometry=report, ions=result["ions"])
    proof = json.loads(checked(PROOF, sha).read_bytes())
    require(contract == proof["contract"], "changed inputs or code since proof")
    graph_first = proof["geometry"]["graph_first"]
    pos, work = grid.additional(d, graph_first)
    key_checks(d, pos, work)
    device = torch.device("cuda")
    model = (
        engine.original.load_forward_checkpoint(engine.original.FORWARD, device).eval().requires_grad_(False)
    )
    loaded = time.monotonic()
    result = engine.live.score_unique(
        model,
        ms,
        sp,
        work["scan_ids"],
        work["rows"],
        device,
        graph_first=graph_first,
        fragments=engine.FRAGMENTS,
        instances=engine.INSTANCES,
    )
    require(
        np.array_equal(result.scan_ids, work["scan_ids"])
        and np.array_equal(result.rows, work["rows"])
        and np.array_equal(result.off, work["off"]),
        "scored keys out of order",
    )
    extra = {"position": pos, "obs": result.obs.cpu().numpy(), "global": result.global_scores.cpu().numpy()}
    run = dict(
        load_s=loaded - started,
        score_s=time.monotonic() - loaded,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    grid.verify_increment(d, extra)
    metadata = dict(identity=contract["identity"], proof=sha, graph_first=graph_first, run=run)
    return dict(receipt=engine.original.publish(ROOT, extra, metadata), run=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("proof")
    for action in ("issue", "verify"):
        subs.add_parser(action).add_argument("sha")
    args = parser.parse_args()
    with Scope() as scope:
        if args.action == "verify":
            _, data = load(args.sha)
            stats = dict(arrays={k: digest(v) for k, v in data.items()}, sha=args.sha, ions=len(data["obs"]))
            stats["verification"] = held.publish(held.ROOT / "verified.json", stats)
        else:
            stats = run(getattr(args, "sha", None))
    print(json.dumps(dict(stats, usage=process(), scope=scope.report()), allow_nan=False))
