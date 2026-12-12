"""Extend the 36695 per-ion FoldA projection, preserving the original scan slots."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as fit

ROOT = Path("data/tmp/v33_response_coverage_20261211")
EXT = ROOT / "extension"
INVENTORY = ROOT / "geometry.json"


def partition(sp, ids, off, slots):
    """0 = original 48, 1 = remaining eligible, 2 = outside the prefilter."""
    n = sp.off[ids + 1] - sp.off[ids]
    full_off = np.r_[0, np.cumsum(n, dtype=np.int64)]
    local = np.arange(full_off[-1]) - np.repeat(full_off[:-1], n)
    src = np.repeat(sp.off[ids], n) + local
    mz, w = sp.mz[src], sp.w[src]
    eligible = (mz > 1) & (mz < np.repeat(sp.precursor_mz[ids].astype(float) - 1.5, n)) & (w > 0)
    count = np.diff(np.r_[0, np.cumsum(eligible)][full_off])
    require(np.array_equal(np.minimum(count, 48), np.diff(off)), "changed eligibility")
    require(
        slots.shape == (off[-1],) and (slots >= 0).all() and (slots < np.repeat(n, np.diff(off))).all(),
        "wrong selected axis",
    )
    selected = np.repeat(full_off[:-1], np.diff(off)) + slots
    require((np.diff(selected) > 0).all() and eligible[selected].all(), "changed selected slots")
    code = np.where(eligible, 1, 2).astype(np.uint8)
    code[selected] = 0
    return full_off, local, code, mz, w


def describe(off, code, w, idx):
    """Inventory the missing signal on just the requested scans."""
    scan = np.repeat(np.arange(len(off) - 1), np.diff(off))

    def totals(x):
        return np.bincount(scan, weights=x, minlength=len(off) - 1)[idx]

    n = totals(code == 1)
    eligible = totals(code < 2)
    weight = totals(w * (code < 2))
    removed = totals(w * (code == 1))
    sq = w.astype(float) ** 2
    return dict(
        scans=len(idx),
        packed=int(np.diff(off)[idx].sum()),
        eligible=int(eligible.sum()),
        missing=int(n.sum()),
        affected=int((n > 0).sum()),
        fraction=float((n > 0).mean()),
        eligible_quartiles=np.quantile(eligible, [0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        missing_weight=float(removed.sum() / weight.sum()),
        mean_missing_share=float((removed / np.where(weight > 0, weight, 1)).mean()),
        missing_weight_sq=float(totals(sq * (code == 1)).sum() / totals(sq * (code < 2)).sum()),
    )


def compare(new, old):
    require(
        new.shape == old.shape and np.allclose(new, old, rtol=1e-5, atol=1e-5), "changed Forward channels"
    )
    delta = np.abs(new - old)
    return int(np.count_nonzero(delta)), float(delta.max(initial=0))


def validate(obs, g, code, original, globals_):
    """Enforce original channel semantics before discarding duplicate observations."""
    global_drift = compare(g, globals_)
    idx = np.flatnonzero(code == 0)
    require(len(idx) == len(original), "wrong original peak count")
    changed = 0
    max_abs = 0.0
    for start in range(0, len(idx), 32768):
        sl = slice(start, start + 32768)
        a, b = obs[idx[sl]], original[sl]
        require(np.array_equal(a[:, :, (0, 6)], b[:, :, (0, 6)]), "changed support")
        n, d = compare(a, b)
        changed += n
        max_abs = max(max_abs, d)
    return dict(global_drift=global_drift, obs_drift=[changed, max_abs])


def run(project):
    import torch

    from casmi.cache import release_random
    from scripts.v33 import response_physics as ph

    torch.set_num_threads(1)
    require(not (EXT / "receipt.json" if project else INVENTORY).exists(), "output already issued")
    base = json.loads(checked(ph.ROOT / "receipt.json", fit.RECEIPT).read_bytes())
    sources = {
        p.name: fit.digest(p)
        for p in (Path(m.__file__) for m in (ph, ph.source, ph.async_pack, ph.joint, ph.instance_packing))
    }
    require(sources == base["sources"], "use the signed 36695 source tree")
    start = time.monotonic()
    data = ph.source.inputs()
    require(data.bindings == base["inputs"], "changed graph or observation input")
    pairs, original, globals_, off = fit.read()
    require(np.array_equal(data.off, off), "wrong per-scan offsets")
    full_off, slots, code, mz, w = partition(data.spectra, data.ids, off, data.slots)
    require(len(code) == base["total_packed"], "packed length changed")
    binding = dict(
        base=fit.RECEIPT,
        sources=sources,
        code=ph.source.digest(code),
        off=ph.source.digest(full_off),
        mz=ph.source.digest(mz),
        weights=ph.source.digest(w),
        script=fit.digest(Path(__file__)),
    )
    if not project:
        p, idx = fit.split(pairs, False)
        near = idx[np.repeat(p["similarity"].to_numpy() >= 0.5, 2)]
        counts = dict(fit=describe(full_off, code, w, idx), near=describe(full_off, code, w, near))
        release_random()
        return dict(binding=binding, counts=counts, sizes=np.bincount(code).tolist())
    inventory = json.loads(INVENTORY.read_bytes())
    require(
        inventory["binding"] == binding and inventory["counts"]["near"]["fraction"] > 0.1,
        "changed inventory or below preregistered prevalence",
    )
    device = torch.device("cuda")
    model = ph.load_forward_checkpoint(ph.FORWARD, device).eval().requires_grad_(False)
    loaded = time.monotonic()
    print("bound", binding, process(), flush=True)
    obs, g = ph._score(
        model, data.ms, data.spectra, data.ids, data.rows, full_off, slots, device, paired=True
    )
    scored = time.monotonic()
    drift = validate(obs, g, code, original, globals_)
    extra = obs[code != 0, :, :14]
    release_random()
    timings = dict(
        load_s=loaded - start,
        score_s=scored - loaded,
        verify_s=time.monotonic() - scored,
        cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    metadata = dict(
        schema="casmi.v33.response_coverage.v1",
        binding=binding,
        channels=ph.OBS_CHANNELS[:14],
        drift=drift,
        run=timings,
    )
    receipt = ph.publish(EXT, dict(off=full_off, code=code, extra=extra), metadata)
    return dict(receipt=receipt, drift=drift, run=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "project"))
    args = parser.parse_args()
    with Scope() as scope:
        report = run(args.mode == "project")
    report.update(usage=process(), scope=scope.report())
    if args.mode == "geometry":
        ROOT.mkdir(parents=True, exist_ok=True)
        with INVENTORY.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps(report, allow_nan=False), flush=True)
