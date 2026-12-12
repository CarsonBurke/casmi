"""One role at a time. Evaluate all multiway entries using a single provenance-blind ordering."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.usage import Scope, process
from scripts.v34 import nomination
from scripts.v34 import nomination_grid as grid
from scripts.v34 import nomination_hold_grid as held
from scripts.v34 import slate_physics as tape
from scripts.v34 import slate_physics_export as engine
from scripts.v34.slate_physics import digest, require
from scripts.v35.provenance import HISTORICAL, ROOT, SCHEMA


def plan(d):
    """Use only cell width, scan and drawing to schedule the physical model."""
    multi = np.diff(d["start"])[d["owner"]] > 2
    pos = np.flatnonzero(multi)
    ids = d["scans"][d["owner"][pos]]
    rows = d["rows"][d["candidate"][pos]]
    order = np.lexsort((ids, rows))
    pos = pos[order]
    return pos, dict(scan_ids=ids[order], rows=rows[order], off=np.r_[0, np.diff(d["ion_off"])[pos].cumsum()])


def scatter(d, archive, pos, fresh, out):
    """Only binary slates reuse the original two-column evidence."""
    off = d["ion_off"]
    before = d["original"]
    binary = np.flatnonzero(np.diff(d["start"]) == 2)
    old = before[binary]
    dst = d["start"][binary]
    n = d["off"][old + 1] - d["off"][old]
    src = tape._ions(d["off"], old, n)
    for j in (0, 1):
        out["global"][dst + j] = archive["global"][old, j]
        out["obs"][tape._ions(off, dst + j, n)] = archive["obs"][src, j]
    out["global"][pos] = fresh["global"]
    for a in range(0, len(pos), 2048):
        target = pos[a : a + 2048]
        left, right = fresh["off"][[a, a + len(target)]]
        out["obs"][tape._ions(off, target, off[target + 1] - off[target])] = fresh["obs"][left:right]


def save(meta, d, archive, pos, fresh):
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        shapes = {"global": (len(d["candidate"]), 4), "obs": (int(d["ion_off"][-1]), 16)}
        out = {
            k: np.lib.format.open_memmap(path / (k + ".npy"), mode="w+", dtype=np.float32, shape=s)
            for k, s in shapes.items()
        }
        scatter(d, archive, pos, fresh, out)
        for k in ("start", "candidate", "ion_off"):
            np.save(path / k, d[k], allow_pickle=False)
            out[k] = d[k]
        obs, g, off = out["obs"], out["global"], out["ion_off"]
        require(np.isfinite(g).all(), "nonfinite scores")
        for a in range(0, len(g), 2048):
            b = min(a + 2048, len(g))
            x = obs[off[a] : off[b]]
            require(
                np.isfinite(x).all()
                and np.array_equal(x[:, 6], x[:, 4] == 0)
                and np.array_equal(x[:, -2:], np.repeat(g[a:b, 1::-1], np.diff(off[a : b + 1]), axis=0)),
                "incorrect measured evidence",
            )
        meta.update(
            files={k + ".npy": digest(path / (k + ".npy")) for k in out},
            shapes={k + ".npy": list(a.shape) for k, a in out.items()},
            dtypes={k + ".npy": str(a.dtype) for k, a in out.items()},
        )
        f = path / "receipt.json"
        f.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        sha = digest(f)
        os.rename(path, ROOT / meta["role"])
        return sha


def bind(role, sp, assets):
    fit = role == "fit"
    parent = tape.receipt(grid.ROOT if fit else held.ROOT, HISTORICAL[role])
    _, d = grid.training() if fit else held.plan()
    axes = parent["arrays"] if fit else parent["identity"]["axes"]
    sign = engine.original.source.digest
    require({k: sign(a) for k, a in d.items()} == axes, "historical axes changed")
    pos, request = plan(d)
    require(len(pos) == (112684 if fit else 22628), "wrong multiway census")
    proof_path = grid.ROOT.parent / "physics-proof.json" if fit else held.PROOF
    require(digest(proof_path) == parent["proof"], "changed historical proof")
    previous = json.loads(proof_path.read_bytes())["contract"]
    source = previous["sources"] if fit else previous["kernel"]
    sources = {k: v for k, v in assets["sources"].items() if k != "projection"}
    require(all(source[k] == v for k, v in sources.items()), "changed frozen scorer")
    from scripts.v34.nomination_grid_export import acquisition_digest

    spec = acquisition_digest(sp, d["scans"])
    if fit:
        require(spec == parent["spectra"], "changed fit scans")
    meta = dict(
        schema=SCHEMA,
        role=role,
        parent=HISTORICAL[role],
        axes=axes,
        training=tape.TRAINING,
        forward=tape.FORWARD,
        allow_promotion=False,
        obs_channels=tape.OBS,
        global_channels=tape.GLOBAL,
        sources=sources,
        exporter=digest(Path(__file__)),
        graph_first=True,
        spectra=spec,
        multiway=len(pos),
        request={k: sign(a) for k, a in request.items()},
    )
    return d, pos, request, meta


def run(proof):
    torch.set_num_threads(1)
    assets, ms = engine.bind()
    original = engine.original
    sp = original.source.PackedSpectra.load(nomination.SPECTRA)
    jobs = {role: bind(role, sp, assets) for role in HISTORICAL}
    contract = {k: v[-1] for k, v in jobs.items()}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if proof is None:
        out = {}
        for role, (_, _, req, _) in jobs.items():
            order = np.lexsort((req["rows"], req["scan_ids"]))
            out[role] = engine.prove(ms, sp, req, order)
        return dict(proof=key, geometry=out)
    require(key == proof, "changed role or source after CPU proof")
    ROOT.mkdir(parents=True, exist_ok=True)
    require(not any((ROOT / k).exists() for k in jobs), "uniform grid already issued")
    archive = tape._arrays(grid.PAIRED, tape.receipt(grid.PAIRED, tape.TRAINING), ("obs", "global"))
    device = torch.device("cuda")
    model = original.load_forward_checkpoint(original.FORWARD, device).eval().requires_grad_(False)
    result = {}
    for role, (d, pos, req, meta) in jobs.items():
        start = time.monotonic()
        fresh = engine.live.score_unique(
            model,
            ms,
            sp,
            req["scan_ids"],
            req["rows"],
            device,
            fragments=engine.FRAGMENTS,
            instances=engine.INSTANCES,
            graph_first=True,
        )
        require(all(np.array_equal(getattr(fresh, k), a) for k, a in req.items()), "grid order changed")
        data = {"obs": fresh.obs.cpu().numpy(), "global": fresh.global_scores.cpu().numpy(), "off": fresh.off}
        del fresh
        meta.update(proof=proof, score_s=time.monotonic() - start)
        result[role] = save(meta, d, archive, pos, data)
        del data
        print(role, result[role], meta["score_s"], process(), flush=True)
    return dict(
        receipts=result,
        peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("proof")
    cmd.add_parser("issue").add_argument("proof")
    with Scope() as scope:
        output = run(getattr(parser.parse_args(), "proof", None))
    print(json.dumps(dict(**output, usage=process(), scope=scope.report()), allow_nan=False))
