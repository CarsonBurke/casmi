"""Authenticated CPU packing, then one full-menu inference pass on the prepared evidence."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi.usage import Scope, process
from scripts.discovery import common_e as e
from scripts.discovery import live_evidence
from scripts.discovery.common_e import require
from scripts.v34 import slate_inputs

CHECKPOINT = Path("data/tmp/v32_full_run_20261211/e_v32_zeroshot_aligned/e_ensemble.pt")
INV = Path("data/tmp/discovery_20261211/choice_observations.npz")
FIELDS = e.CANDIDATES + e.AXES + e.PEAKS


def vectors(sp, d, arm, forward):
    if arm == "v8":
        from scripts.v35.common_forward import load

        p, native = load(forward)
        for name in ("scan_ids", "rows"):
            require(np.array_equal(p[name], d[name]), "changed v8 coordinate")
        return native, p["off"], p["obs"], p["slots"][:, 0], p["cand"]
    from scripts.v34.slate_physics_domains import load

    require(forward == e.CORRECTED, "unexpected V34 tape")
    p = load(forward)
    offsets = [0]
    keep = []
    for i, (lo, hi) in enumerate(zip(sp.off[:-1], sp.off[1:], strict=True)):
        mz, w = sp.mz[lo:hi], sp.w[lo:hi]
        ix = np.flatnonzero((mz > 1) & (mz < sp.precursor_mz[i] - 1.5) & (w > 0))
        if len(ix) > 48:
            ix = np.sort(ix[np.argsort(-w[ix], kind="stable")[:48]])
        keep.append(lo + ix)
        offsets.append(offsets[-1] + len(ix))
    sel = np.concatenate(keep)
    projected = SimpleNamespace(
        mz=sp.mz[sel],
        w=sp.w[sel],
        off=np.array(offsets, np.int64),
        precursor_mz=sp.precursor_mz,
        charge=sp.charge,
        ce=sp.ce,
        adduct_id=sp.adduct_id,
    )
    require(
        np.array_equal(np.diff(projected.off)[d["scan_ids"]], np.diff(d["off"])),
        "changed V34 fragment selection",
    )
    g = np.add.reduceat(p["global"][d["slot_instance"]].astype(float), d["slot_off"][:-1], axis=0)
    obs = np.ascontiguousarray(p["obs"][:, [0, 1, 2, 3, 7]])
    return projected, d["off"], obs, g[:, 0], g[:, 1:]


def build(arm, forward):
    d, sp = slate_inputs.load(e.PROJECTION)
    meta = json.loads((slate_inputs.ROOT / "receipt.json").read_bytes())
    require(meta["slots"] == e.SLOTS and e.sha(INV) == e.OBSERVATIONS, "wrong Direct co-ordinates")
    with np.load(INV, allow_pickle=False) as z:
        require(z["slots"].item() == e.SLOTS, "wrong inverse order")
        retrieval = z["direct"][:, 0].copy()
    sp, off, obs, ll, absence = vectors(sp, d, arm, forward)
    inst = d["slot_instance"]
    scan = d["scan_ids"]
    slots = np.repeat(np.arange(e.N), np.diff(d["slot_off"]))
    require(
        len(inst) == 84107
        and np.array_equal(np.sort(inst), np.arange(len(scan)))
        and np.array_equal(d["rows"][inst], d["mol_rows"][slots])
        and np.array_equal(d["scan_owner"][scan[inst]], d["owner"][slots])
        and np.array_equal(np.diff(d["slot_off"]), np.bincount(d["scan_owner"])[d["owner"]])
        and np.array_equal(np.diff(off), np.diff(sp.off)[scan])
        and off[0] == 0
        and off[-1] == len(obs)
        and retrieval.shape == ll.shape == (e.N,)
        and absence.shape == (e.N, 3),
        "unbound acquisition or drawing",
    )
    result = []
    order = []
    for owner, (lo, hi) in enumerate(zip(d["start"], np.r_[d["start"][1:], e.N], strict=True)):
        indices = lo + np.argsort(d["mol_rows"][lo:hi], kind="stable")
        order.append(indices)
        candidates = inst[d["slot_off"][lo] : d["slot_off"][hi]].reshape(hi - lo, -1)[indices - lo]
        scans = scan[candidates[0]]
        require(
            np.all(scan[candidates] == scans) and np.all(d["scan_owner"][scans] == owner),
            "inconsistent rival acquisitions",
        )
        result.append(
            e.pack(
                sp,
                scans,
                index=candidates,
                off=off,
                obs=obs,
                formula=d["formula_id"][indices],
                retrieval=retrieval[indices],
                forward=ll[indices],
                absence=absence[indices],
                allow_empty=arm == "v10_48",
            )
        )
    return result, np.concatenate(order)


def flatten(bags, order):
    n = np.array([len(b["ll_fwd"]) for b in bags], np.int64)
    p = np.array([len(b["peak_mz"]) for b in bags], np.int64)
    x = {k: np.concatenate([b[k].ravel() if k in e.PEAKS else b[k] for b in bags]) for k in FIELDS}
    return dict(order=order, n=n, p=p, **x)


def unflatten(x):
    require(set(x) == set(FIELDS) | {"order", "n", "p"}, "bad common fields")
    n, p = x["n"], x["p"]
    bounds = [np.r_[0, a.cumsum()] for a in (n, p, n * p)]
    require(
        n.shape == p.shape
        and (n > 0).all()
        and (p >= 0).all()
        and (p <= 256).all()
        and np.array_equal(np.sort(x["order"]), np.arange(n.sum())),
        "bad padded shape",
    )
    bags = [{} for _ in n]
    for t, names in zip(bounds, (e.CANDIDATES, e.AXES, e.PEAKS), strict=True):
        for k in names:
            require(len(x[k]) == t[-1], "truncated peak or candidate axis")
            for i, (a, b) in enumerate(zip(t[:-1], t[1:], strict=True)):
                part = x[k][a:b]
                bags[i][k] = part.reshape(n[i], p[i]) if k in e.PEAKS else part
    return bags, x["order"]


def restore(flat, order):
    require(np.array_equal(np.sort(order), np.arange(len(order))), "changed Direct ordering")
    ix = np.argsort(order)
    scores = {k: x[ix] for k, x in flat.items()}
    e.validate(scores, len(order))
    return scores


def proof(bags):
    """One actual query and the first query without selected ions against the native v32 scorer."""
    import sys
    from importlib.util import module_from_spec, spec_from_file_location

    from scripts.discovery.live_search import FACTORISED

    source = Path(".worktrees/v6-makefast-p2/src/casmi/bayesian/v31_factorised_serve.py")
    require(e.sha(source) == FACTORISED, "changed oracle")
    spec = spec_from_file_location("casmi.bayesian.v31_factorised_serve", source)
    factor = module_from_spec(spec)
    require(spec.name not in sys.modules, "preloaded factor")
    sys.modules[spec.name] = factor
    spec.loader.exec_module(factor)
    oracle = live_evidence.AlignedEvidence.load(CHECKPOINT)
    model = e.CommonEvidence(CHECKPOINT)
    p = np.array([len(x["peak_mz"]) for x in bags])
    i = np.argsort(p)[len(p) // 2]
    probe = [bags[i]]
    if (p == 0).any():
        probe.append(bags[np.argmin(p)])
    result = model.score(probe)
    targets = [oracle.score_bag(b) for b in probe]
    expected = np.concatenate([x[0] for x in targets])
    actual = result["log_L_E"]
    err = np.max(np.abs(actual - expected))
    require(np.allclose(actual, expected, atol=2e-5, rtol=0), f"native parity {err}")
    return dict(owners=len(probe), slots=len(actual), max_abs=float(err))


def prepare(arm, forward):
    bags, order = build(arm, forward)
    x = flatten(bags, order)
    rebuilt, idx = unflatten(x)
    require(
        np.array_equal(order, idx)
        and all(
            np.array_equal(left[k], right[k])
            for left, right in zip(bags, rebuilt, strict=True)
            for k in FIELDS
        ),
        "lossy collation",
    )
    check = proof(rebuilt)
    folder = e.ROOT
    folder.mkdir(exist_ok=True)
    target = folder / (arm + ".inputs.npz")
    groups = list(e.batches(bags))
    count = int(x["p"] @ x["n"])
    padded = sum(len(group) * int(max(x["n"][group])) * int(max(1, max(x["p"][group]))) for group in groups)
    geometry = dict(
        owners=len(bags),
        slots=len(order),
        peaks=int(x["p"].sum()),
        cells=count,
        empty=int((x["p"] == 0).sum()),
        batches=len(groups),
        padded=padded,
        parity=check,
    )
    with target.open("xb") as f:
        np.savez(
            f,
            **x,
            arm=arm,
            forward=forward,
            producer=e.sha(Path(__file__)),
            kernel=e.sha(Path(e.__file__)),
            geometry=json.dumps(geometry),
        )
    return dict(**geometry, bytes=target.stat().st_size, prepared=e.sha(target))


def issue(arm, prepared):
    target = e.ROOT / (arm + ".inputs.npz")
    require(e.sha(target) == prepared, "wrong prepared evidence")
    source = dict(producer=e.sha(Path(__file__)), kernel=e.sha(Path(e.__file__)))
    with np.load(target, allow_pickle=False) as z:
        require(
            z["arm"].item() == arm and all(z[k].item() == v for k, v in source.items()), "wrong projection"
        )
        forward = z["forward"].item()
        geometry = json.loads(z["geometry"].item())
        bags, order = unflatten({k: z[k] for k in (*FIELDS, "p", "n", "order")})
    model = e.CommonEvidence(CHECKPOINT, device="cuda")
    torch.cuda.synchronize()
    start = time.monotonic()
    scores = restore(model.score(bags), order)
    elapsed = time.monotonic() - start
    e.validate(scores, e.N)
    with TemporaryDirectory(dir=e.ROOT) as scratch:
        folder = Path(scratch)
        path = folder / "scores.npz"
        np.savez(path, **scores)
        metadata = dict(
            schema=e.SCHEMA,
            arm=arm,
            slots=e.SLOTS,
            projection=e.PROJECTION,
            checkpoint=e.CHECKPOINT,
            forward=forward,
            observations=e.OBSERVATIONS,
            predictions=e.sha(path),
            prepared=prepared,
            arrays={k: e.digest(v) for k, v in scores.items()},
            sources=dict(**source, reader=e.READER, alignment=e.sha(Path(live_evidence.__file__))),
            direction="higher",
            geometry=geometry,
            precision="float32",
            allow_promotion=False,
        )
        receipt = folder / "receipt.json"
        receipt.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        pin = e.sha(receipt)
        os.rename(folder, e.ROOT / arm)
    reread = e.load(pin, arm)
    require(all(np.array_equal(reread[k], scores[k]) for k in scores), "score readback")
    target.unlink()
    return dict(
        receipt=pin,
        score_s=elapsed,
        allocated_gb=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
        geometry=geometry,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "issue"))
    parser.add_argument("arm", choices=e.ARMS)
    parser.add_argument("digest")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Scope() as scope:
        result = (prepare if args.task == "prepare" else issue)(args.arm, args.digest)
    print(json.dumps(dict(**result, usage=process(), scope=scope.report()), allow_nan=False))


if __name__ == "__main__":
    main()
