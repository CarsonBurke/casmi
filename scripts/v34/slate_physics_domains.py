"""Restore the measured instrument domain for FoldA without touching the signed zero-domain control."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.v34 import slate_inputs
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import digest, require
from scripts.v34.slate_physics_check import PROJECTION, check_slots

ROOT = slate_inputs.ROOT / "physics_domains"
SCHEMA = "casmi.v34.slate-physics-domains.v1"
PARENT = "075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6"
MAPPER = "4476aecdd6ee9e94c60d658b75911eb0a5d0fe47581a4256ebf035b72dd17654"


def load(sha, projection_sha=PROJECTION):
    """Read fully materialized, authenticated physical evidence in the original 36947 order."""
    meta = tape.receipt(ROOT, sha)
    require(
        meta["parent"] == PARENT
        and meta["schema"] == SCHEMA
        and meta["projection"] == projection_sha == PROJECTION
        and meta["mapper"] == MAPPER
        and meta["forward"] == tape.FORWARD
        and np.bincount(meta["domain_id"]).tolist() == [1315, 330, 408],
        "unexpected instrument projection",
    )
    out = tape._physics(ROOT, meta)
    require(
        out["obs"].shape == (meta["observed"], len(tape.OBS))
        and out["global"].shape == (meta["instances"], len(tape.GLOBAL)),
        "incomplete corrected grid",
    )
    return out


def patch(d, changed, fresh, out):
    """Scatter fresh graph-major scores into the original scan-major coordinate system."""
    rows, ids, off = d["rows"], d["scan_ids"], d["off"]
    affected = np.flatnonzero(changed[ids])
    dst = affected[np.lexsort((ids[affected], rows[affected]))]
    require(
        np.array_equal(ids[dst], fresh.scan_ids)
        and np.array_equal(rows[dst], fresh.rows)
        and fresh.off[0] == 0
        and np.array_equal(np.diff(fresh.off), np.diff(off)[dst]),
        "wrong corrected grid",
    )
    out["global"][dst] = fresh.global_scores.cpu().numpy()
    obs = fresh.obs.cpu().numpy()
    for i in range(0, len(dst), 2048):
        ix = dst[i : i + 2048]
        first, last = fresh.off[[i, i + len(ix)]]
        out["obs"][tape._ions(off, ix, off[ix + 1] - off[ix])] = obs[first:last]


def verify(d, changed, parent, out):
    off, g, obs = d["off"], out["global"], out["obs"]
    affected = changed[d["scan_ids"]]
    require(
        np.isfinite(g).all()
        and np.array_equal(g[~affected].view(np.uint32), parent["global"][~affected].view(np.uint32)),
        "unexpected global change",
    )
    for a in range(0, len(g), 2048):
        b = min(a + 2048, len(g))
        peak = slice(off[a], off[b])
        rows = np.repeat(np.arange(a, b), np.diff(off[a : b + 1]))
        keep = ~affected[rows]
        values = obs[peak]
        require(
            np.isfinite(values).all()
            and np.array_equal(values[:, 6], values[:, 4] == 0)
            and np.all(values[values[:, 6] == 1, 5] == 0)
            and np.array_equal(values[:, -2:], g[rows, 1::-1])
            and np.array_equal(values[keep].view(np.uint32), parent["obs"][peak][keep].view(np.uint32)),
            "unexpected observed change",
        )
    delta = np.abs(g[affected, 0].astype(float) - parent["global"][affected, 0])
    return dict(
        changed_likelihoods=int(np.count_nonzero(delta)),
        mean_abs=float(delta.mean()),
        max_abs=float(delta.max()),
        **check_slots(d, obs),
    )


def publish(d, changed, parent, fresh, contract):
    from casmi.disk import clone

    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        out = {}
        for name in ("obs", "global"):
            file = name + ".npy"
            clone(tape.ROOT / file, stage / file)
            out[name] = np.load(stage / file, mmap_mode="r+", allow_pickle=False)
        patch(d, changed, fresh, out)
        report = verify(d, changed, parent, out)
        meta = dict(
            **contract,
            check=report,
            files={k + ".npy": digest(stage / (k + ".npy")) for k in out},
            shapes={k + ".npy": list(a.shape) for k, a in out.items()},
            dtypes={k + ".npy": str(a.dtype) for k, a in out.items()},
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
        sha = digest(path)
        os.rename(stage, ROOT)
    return dict(receipt=sha, **report)


def run(args):
    from scripts.v33 import response_energies_domains as mapper

    start = time.monotonic()
    require(digest(Path(mapper.__file__)) == MAPPER, "changed domain source")
    d, packed = slate_inputs.load(PROJECTION)
    sp, changed = mapper.correct(packed)
    parent = tape.load(PARENT, PROJECTION)
    if args.command == "verify":
        out = load(args.sha)
        meta = tape.receipt(ROOT, args.sha)
        require(np.array_equal(sp.domain_id, meta["domain_id"]), "wrong domain map")
        return dict(receipt=args.sha, **verify(d, changed, parent, out))

    import torch

    from scripts.v34 import slate_physics_export as base

    torch.set_num_threads(1)
    contract, ms = base.bind()
    prior = tape.receipt(tape.ROOT, PARENT)
    require(prior["sources"] == contract["sources"], "scorer differs from 36947")
    todo = np.flatnonzero(changed[d["scan_ids"]])
    contract.update(
        schema=SCHEMA,
        parent=PARENT,
        mapper=MAPPER,
        raw=mapper.RAW_SHA,
        domain_export=digest(Path(__file__)),
        domain_id=sp.domain_id.tolist(),
        n_forward_instances=len(todo),
        reuse=len(d["rows"]) - len(todo),
        graph_first=True,
        changed_ions=int(np.diff(d["off"])[todo].sum()),
        changed_archive_keys=int((d["reuse"][todo] >= 0).sum()),
    )
    proof = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if args.command == "proof":
        report = base.prove(ms, sp, d, todo)
        return dict(
            proof=proof,
            geometry=report,
            changed=len(todo),
            changed_ions=contract["changed_ions"],
            changed_archive_keys=contract["changed_archive_keys"],
        )
    require(args.sha == proof and not ROOT.exists(), "changed domain projection or existing output")
    device = torch.device("cuda")
    model = base.original.load_forward_checkpoint(base.original.FORWARD, device).eval().requires_grad_(False)
    loaded = time.monotonic()
    print("Source domain correction", len(todo), flush=True)
    fresh = base.live.score_unique(
        model,
        ms,
        sp,
        d["scan_ids"][todo],
        d["rows"][todo],
        device,
        graph_first=True,
        fragments=base.FRAGMENTS,
        instances=base.INSTANCES,
    )
    stats = dict(
        load_s=loaded - start,
        score_s=time.monotonic() - loaded,
        peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    return dict(**publish(d, changed, parent, fresh, dict(**contract, proof=proof, run=stats)), **stats)


if __name__ == "__main__":
    from casmi.usage import Scope, process

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("proof")
    for cmd in ("issue", "verify"):
        sub.add_parser(cmd).add_argument("sha")
    with Scope() as scope:
        output = run(parser.parse_args())
    print(json.dumps(dict(**output, usage=process(), scope=scope.report()), allow_nan=False))
