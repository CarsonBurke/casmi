"""Fill absent FoldA grid entries. Run with the archived scorer on CASMI_SRC."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch

import casmi.v34
from casmi.usage import Scope, process
from scripts.v33 import response_physics as original
from scripts.v34 import slate_inputs
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import ROOT, digest, require

# Only the new grid extractor is absent in the 36736 tree on CASMI_SRC.
casmi.v34.__path__.append(str(Path(__file__).resolve().parents[2] / "src/casmi/models/v34"))
from casmi.v34 import physical_grid as grid  # noqa: E402
from scripts.v33 import physical_grid as live  # noqa: E402

# The packer adds a sentinel before geometric bucketing of both axes.
FRAGMENTS = 131_071
INSTANCES = 511
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"


def bind():
    parent = tape.receipt(original.ROOT, tape.TRAINING)
    for module in (original, original.source, original.async_pack, original.joint, original.instance_packing):
        path = Path(module.__file__)
        require(digest(path) == parent["sources"][path.name], f"changed 36736 scorer {path.name}")
    assets = parent["inputs"]
    require(
        digest(original.FORWARD) == assets["checkpoint"] == tape.FORWARD
        and digest(original.FORWARD.with_name("config.json")) == assets["config"],
        "FoldA checkpoint or configuration changed",
    )
    require(
        grid.GLOBAL_CHANNELS == original.GLOBAL_CHANNELS == tape.GLOBAL
        and grid.OBS_CHANNELS == original.OBS_CHANNELS == tape.OBS,
        "grid channels changed",
    )
    ms = original.source.MolStore(original.source.mol_cache())
    require(ms.root.name == assets["store"] and not ms.computed, "unexpected molecule store")
    sources = {
        "export": digest(Path(__file__)),
        "merge": digest(Path(tape.__file__)),
        "projection": digest(Path(slate_inputs.__file__)),
        "kernel": digest(Path(live.__file__)),
        "extractor": digest(Path(grid.__file__)),
        "load": hashlib.sha256(inspect.getsource(original.load_forward_checkpoint).encode()).hexdigest(),
    }
    contract = dict(
        schema=tape.SCHEMA,
        projection=PROJECTION,
        training=tape.TRAINING,
        archive=tape.ARCHIVE,
        forward=tape.FORWARD,
        config=assets["config"],
        store=ms.root.name,
        sources=sources,
        instances=84107,
        observed=3245385,
        reuse=10749,
        n_forward_instances=73358,
        fragment_limit=FRAGMENTS,
        instance_limit=INSTANCES,
        obs_channels=tape.OBS,
        global_channels=tape.GLOBAL,
        allow_promotion=False,
    )
    return contract, ms


def geometry(ms, ids, rows):
    original.source._offsets(ms, rows)
    cache = original.joint.get_mol_group_size_cache(ms)
    _, _, nu, nf = cache.lookup(rows)
    require((nf > 0).all() and np.isin(ms.status[rows], (0, 1)).all(), "missing physical record")

    def cost(order):
        mols = rows[order]
        chunks = live.fragment_chunks(
            ms, mols, max_slots=FRAGMENTS, max_pairs=FRAGMENTS, max_instances=INSTANCES
        )
        gather = [nf[order[a:b][np.unique(mols[a:b], return_index=True)[1]]].sum() for a, b in chunks]
        return dict(
            blocks=len(chunks),
            gathered=int(sum(gather)),
            max_gather=int(max(gather)),
            max_instances=max(b - a for a, b in chunks),
            max_pairs=max(int(nf[order[a:b]].sum()) for a, b in chunks),
        )

    scan = cost(np.arange(len(rows)))
    graph = cost(np.lexsort((ids, rows)))
    distinct = np.unique(rows, return_index=True)[1]
    return dict(
        scan=scan,
        graph=graph,
        fragments=int(nf.sum()),
        formulas=int(nu.sum()),
        distinct=len(distinct),
        minimum_gather=int(nf[distinct].sum()),
        status=np.bincount(ms.status[rows]).tolist(),
    )


def prove(ms, sp, d, todo):
    """One independent selector traversal per scan, then the pinned CPU parity fixture."""
    scans, inv = np.unique(d["scan_ids"], return_inverse=True)
    off, slots = live.peak_ordinals(sp, scans)
    peaks = original.source.observations(sp, scans)
    require(
        np.array_equal(off, peaks.off)
        and np.array_equal(slots, original.source.peak_slots(sp, scans, peaks))
        and np.array_equal(np.diff(off)[inv], np.diff(d["off"])),
        "unstable observed peak projection",
    )
    ids, rows = d["scan_ids"][todo], d["rows"][todo]
    report = geometry(ms, ids, rows)
    graph_first = report["graph"]["gathered"] < report["scan"]["gathered"]
    # A pair on one scan is the smallest shared shape for both interfaces.
    ix = np.flatnonzero((ids[1:] == ids[:-1]) & (np.diff(d["off"])[todo[1:]] > 0))[0]
    fixture = slice(ix, ix + 2)
    device = torch.device("cpu")
    model = original.load_forward_checkpoint(original.FORWARD, device).eval().requires_grad_(False)
    selected = ids[ix : ix + 1]
    expected, scores = original.score_queries(
        model,
        ms,
        sp,
        selected,
        rows[fixture].reshape(1, 2),
        original.source.observations(sp, selected),
        device,
    )
    result = live.score_unique(
        model,
        ms,
        sp,
        ids[fixture],
        rows[fixture],
        device,
        graph_first=graph_first,
        fragments=FRAGMENTS,
        instances=INSTANCES,
    )
    actual, global_scores = result.pairs(selected, rows[fixture].reshape(1, 2))
    require(
        np.array_equal(expected, actual.numpy()) and np.array_equal(scores, global_scores.numpy()),
        "CPU Forward result differs from paired implementation",
    )
    return dict(
        **report,
        graph_first=graph_first,
        scans=len(scans),
        slots=original.source.digest(slots),
        empty=int((np.diff(off) == 0).sum()),
        parity_rows=2,
        parity_peaks=len(expected),
    )


def publish(d, old, new, contract):
    """Validate all columns in staging. Rename the completed directory once."""
    import os
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp)
        shapes = {
            "obs": (contract["observed"], len(tape.OBS)),
            "global": (contract["instances"], len(tape.GLOBAL)),
        }
        out = {
            name: np.lib.format.open_memmap(
                folder / (name + ".npy"), mode="w+", dtype=np.float32, shape=shape
            )
            for name, shape in shapes.items()
        }
        tape.merge(d, old, new, out)
        tape.verify(d, old, out)
        metadata = dict(
            **contract,
            files={n + ".npy": digest(folder / (n + ".npy")) for n in out},
            shapes={n + ".npy": list(a.shape) for n, a in out.items()},
            dtypes={n + ".npy": str(a.dtype) for n, a in out.items()},
        )
        path = folder / "receipt.json"
        path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        sha = digest(path)
        os.rename(folder, ROOT)
    return sha


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    d, sp = slate_inputs.load(PROJECTION)
    old = tape.archive()
    if args.command == "verify":
        out = tape.load(args.sha, PROJECTION)
        tape.verify(d, old, out)
        return dict(
            receipt=args.sha, votes=len(old["rows"]), instances=len(out["global"]), observed=len(out["obs"])
        )

    contract, ms = bind()
    todo, _ = tape.plan(d, old)
    require(len(todo) == contract["n_forward_instances"], "wrong new acquisition count")
    if args.command == "proof":
        report = prove(ms, sp, d, todo)
        contract["graph_first"] = report["graph_first"]
    else:
        contract["graph_first"] = args.graph_first
    proof = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if args.command == "proof":
        return dict(proof=proof, geometry=report, **contract)
    require(args.sha == proof, "code, axes, packing or input changed after CPU proof")
    require(not ROOT.exists(), "physical slate already published")
    device = torch.device("cuda")
    model = original.load_forward_checkpoint(original.FORWARD, device).eval().requires_grad_(False)
    loaded = time.monotonic()
    print("FoldA ready", contract["n_forward_instances"], process(), flush=True)
    result = live.score_unique(
        model,
        ms,
        sp,
        d["scan_ids"][todo],
        d["rows"][todo],
        device,
        graph_first=args.graph_first,
        fragments=FRAGMENTS,
        instances=INSTANCES,
    )
    new = dict(
        scan_ids=result.scan_ids,
        rows=result.rows,
        off=result.off,
        obs=result.obs.cpu().numpy(),
        graph_first=args.graph_first,
    )
    new["global"] = result.global_scores.cpu().numpy()
    stats = dict(
        load_s=loaded - start,
        score_s=time.monotonic() - loaded,
        peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    sha = publish(d, old, new, dict(**contract, proof=proof, run=stats))
    return dict(receipt=sha, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("proof", "issue", "verify"):
        cmd = sub.add_parser(name)
        if name != "proof":
            cmd.add_argument("sha")
        if name == "issue":
            cmd.add_argument("--graph-first", action="store_true")
    with Scope() as scope:
        output = run(parser.parse_args())
    print(json.dumps(dict(**output, usage=process(), scope=scope.report()), allow_nan=False), flush=True)
