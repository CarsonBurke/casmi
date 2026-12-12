"""Authenticate fit owners and issue only missing within-cell FoldA observations."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi.oof_folds import OOF_SPLIT_MODE, oof_folds_for_skel_and_ik14, resolve_ik14_to_skel
from casmi.usage import Scope, process
from scripts.v34 import nomination
from scripts.v34 import nomination_grid as grid
from scripts.v34 import slate_physics_export as engine
from scripts.v34.nomination_grid import ROOT, digest, require

PROOF = ROOT.parent / "physics-proof.json"
SCORER = engine.original
SIGN = SCORER.source.digest


def verify_owners(p, d):
    """Independently confirm actual FoldA roles on just the training owners."""
    split = json.loads(SCORER.FORWARD.with_name("config.json").read_bytes())["oof_exclusion"]
    require(
        split["split_mode"] == OOF_SPLIT_MODE
        and split["excluded_folds"] == [0, 1]
        and split["n_skeleton_folds"] == 4
        and split["kept_vs_excluded_ik14_overlap"] == split["kept_vs_excluded_skel_overlap"] == 0,
        "wrong FoldA exclusions",
    )
    # The signed pair census attests exclusive aliases, including the external fit.
    manifest = nomination.PAIR_PATH.with_name("pairs.json")
    require(digest(manifest) == nomination.judge.MANIFEST, "changed owner certificate")
    cert = json.loads(manifest.read_bytes())
    require(
        cert["sha256"] == nomination.judge.PAIRS
        and cert["script"] == digest(Path("scripts/v33/ion_pairs.py")),
        "changed owner selection or roster",
    )
    training = Path("data/tmp/v33_joint_bags_20261211/foldA_pretrain_truth_ik14.txt")
    structures = Path("data/library_open_v2/structures.parquet")
    source = nomination.SPECTRA.parent / "scan_meta.parquet"
    for path in (source, training, structures):
        require(digest(path) == cert["input_hashes"][str(path)], "wrong owner metadata")
    expected = p.select("owner_x", "owner_y").to_numpy().ravel()
    require(len(np.unique(expected)) == len(expected), "fit owners repeated")
    actual = (
        pl.DataFrame({"scan_id": d["scans"]})
        .join(
            pl.read_parquet(source, columns=["scan_id", "mol_id"]),
            on="scan_id",
            how="left",
            maintain_order="left",
            validate="1:1",
        )
        .join(
            pl.read_parquet(structures, columns=["mol_id", "key", "formula", "train_ik14s"]),
            on="mol_id",
            how="left",
            maintain_order="left",
            validate="1:1",
        )
    )
    require(
        np.array_equal(actual["mol_id"], expected)
        and np.array_equal(actual["formula"], np.repeat(p["formula"], 2)),
        "scan and fit owner disagreement",
    )
    aliases = actual.select(pl.concat_list("key", "train_ik14s").alias("alias")).explode(
        "alias", empty_as_null=False
    )
    require(not set(training.read_text().splitlines()).intersection(aliases["alias"]), "fit alias exposed")
    keys = actual["key"].to_numpy().astype("S14")
    (skel,) = resolve_ik14_to_skel([keys])
    fold = oof_folds_for_skel_and_ik14(keys, skel, 4)
    require((skel != 0).all() and (fold == 1).all(), "non-excluded or unknown skeleton")
    return dict(
        n=len(keys),
        owners=SIGN(expected),
        skeletons=SIGN(skel),
        source_fold=1,
        excluded=split["excluded_folds"],
        training_overlap=0,
        manifest=nomination.judge.MANIFEST,
    )


def acquisition_digest(sp, ids):
    """Bind every packed input, including intensities not present after peak selection."""
    ids = np.sort(ids)
    sp.check(ids)
    fields = ["ce", "adduct_id", "lib_id", "domain_id", "charge", "precursor_mz", "carrier_mass", "carrier_h"]
    sig = {field: SIGN(getattr(sp, field)[ids]) for field in fields}
    counts = sp.off[ids + 1] - sp.off[ids]
    ix = grid.tape._ions(sp.off, ids, counts)
    sig.update(counts=SIGN(counts), mz=SIGN(sp.mz[ix]), intensity=SIGN(sp.w[ix]))
    return sig


def verify_context(sp, d):
    context = nomination.judge.INPUT / "q.npy"
    parent = grid.receipt(grid.PAIRED, grid.TRAINING)
    require(digest(context) == parent["inputs"]["context_file"], "changed archived context")
    q = np.load(context, mmap_mode="r", allow_pickle=False)
    ids = d["original"]
    peaks = SCORER.source.observations(sp, d["scans"])
    sizes = d["off"][ids + 1] - d["off"][ids]
    require(
        np.array_equal(np.diff(peaks.off), sizes)
        and np.array_equal(peaks.context, q[grid.tape._ions(d["off"], ids, sizes)]),
        "measured context does not match fit observations",
    )
    return dict(peaks=len(peaks.mz), context=SIGN(peaks.context))


def contract(d, sp):
    bound, ms = engine.bind()
    sources = dict(bound["sources"])
    sources.pop("projection")  # Direct annotation files are not part of training.
    sources.update(
        nomination=digest(Path(nomination.__file__)),
        assembler=digest(Path(grid.__file__)),
        issuer=digest(Path(__file__)),
    )
    require(
        sources["nomination"] == "1a67b9af1b118430a8c970ddb122dc10febbe141087b3aba7bdbf2e05cd5091a",
        "changed fit assignments",
    )
    return dict(
        schema=grid.SCHEMA,
        role="fit",
        allow_promotion=False,
        training=grid.TRAINING,
        pairs=nomination.judge.PAIRS,
        forward=bound["forward"],
        config=bound["config"],
        store=bound["store"],
        fragment_limit=engine.FRAGMENTS,
        instance_limit=engine.INSTANCES,
        obs_channels=list(grid.OBS),
        global_channels=list(grid.GLOBAL),
        sources=sources,
        arrays={k: SIGN(v) for k, v in d.items()},
        spectra=acquisition_digest(sp, d["scans"]),
    ), ms


def publish(extra, metadata, root=ROOT):
    require(not root.exists(), "projection already exists")
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        for key, values in extra.items():
            np.save(stage / key, values, allow_pickle=False)
        files = {key + ".npy": digest(stage / (key + ".npy")) for key in extra}
        meta = dict(
            **metadata,
            files=files,
            shapes={key + ".npy": list(v.shape) for key, v in extra.items()},
            dtypes={key + ".npy": str(v.dtype) for key, v in extra.items()},
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        sha = digest(path)
        os.rename(stage, root)
    return sha


def readback(sha):
    """Independently recover all original columns and each local ion position after assembly."""
    merged = grid.load(sha)
    _, d = grid.training()
    old = grid.tape._arrays(grid.PAIRED, grid.receipt(grid.PAIRED, grid.TRAINING), ("obs", "global"))
    for side in (0, 1):
        slot = np.flatnonzero(d["candidate"] == (d["owner"] // 2 * 2 + side))
        require(
            np.array_equal(merged["global"][slot], old["global"][d["original"], side]),
            "global replay changed",
        )
        for a in range(0, len(slot), 2048):
            src, target = d["original"][a : a + 2048], slot[a : a + 2048]
            owner = np.repeat(np.arange(len(src)), d["off"][src + 1] - d["off"][src])
            index = np.arange(len(owner)) - np.searchsorted(owner, owner)
            old_rows = d["off"][src[owner]] + index
            new_rows = merged["ion_off"][target[owner]] + index
            require(
                np.array_equal(merged["obs"][new_rows], old["obs"][old_rows, side]),
                "ion replay changed",
            )
    return dict(receipt=sha, scans=len(d["scans"]), slots=len(d["owner"]), ions=len(merged["obs"]))


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if args.command == "verify":
        return readback(args.sha)
    p, d = grid.training()
    sp = SCORER.source.PackedSpectra.load(nomination.SPECTRA)
    bound, ms = contract(d, sp)
    if args.command == "proof":
        owners = verify_owners(p, d)
        context = verify_context(sp, d)
        pos, request = grid.additional(d, graph_first=False)
        report = engine.prove(ms, sp, request, np.arange(len(pos)))
        proof = dict(
            contract=bound,
            owners=owners,
            geometry=report,
            context=context,
            requested=len(pos),
            observed=int(request["off"][-1]),
        )
        with PROOF.open("x") as f:
            f.write(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        return dict(proof=digest(PROOF), **proof)
    require(digest(PROOF) == args.sha and not ROOT.exists(), "changed proof or prior publication")
    proof = json.loads(PROOF.read_bytes())
    require(proof["contract"] == bound, "code or physical inputs changed since proof")
    graph_first = proof["geometry"]["graph_first"]
    pos, request = grid.additional(d, graph_first)
    device = torch.device("cuda")
    model = SCORER.load_forward_checkpoint(SCORER.FORWARD, device).eval().requires_grad_(False)
    loaded = time.monotonic()
    print("loaded FoldA", len(pos), process(), flush=True)
    result = engine.live.score_unique(
        model,
        ms,
        sp,
        request["scan_ids"],
        request["rows"],
        device,
        graph_first=graph_first,
        fragments=engine.FRAGMENTS,
        instances=engine.INSTANCES,
    )
    require(
        all(np.array_equal(getattr(result, key), values) for key, values in request.items()),
        "graph, acquisition or centroid order changed",
    )
    extra = dict(position=pos, obs=result.obs.cpu().numpy())
    extra["global"] = result.global_scores.cpu().numpy()
    stats = dict(
        load_s=loaded - start,
        score_s=time.monotonic() - loaded,
        peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    grid.verify_increment(d, extra)
    sha = publish(extra, dict(**bound, proof=args.sha, graph_first=graph_first, run=stats))
    return dict(receipt=sha, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    for name in ("proof", "issue", "verify"):
        cmd = sub.add_parser(name)
        if name != "proof":
            cmd.add_argument("sha")
    with Scope() as scope:
        output = run(parser.parse_args())
    print(json.dumps(dict(**output, usage=process(), scope=scope.report()), allow_nan=False), flush=True)
