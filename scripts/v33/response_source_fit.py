"""Freeze two V34 readers on equal numbers of paired examples, without prior or Forward inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_source as protocol
from scripts.v34 import fit_response as base

EDIT_SHA = "80af1000d9a1f141efaa365179851c1944690b4fe99bb9007f48721942e141e9"
CHANNELS = ("paths", "edit")
ORDER = ("excluded", "mixed")


def inputs():
    require((base.BATCH, base.EPOCHS) == (256, 10), "unexpected fit schedule")
    pairs = pl.read_parquet(checked(protocol.PAIRS, protocol.PAIR_SHA))
    raw, meta = base.read_projection(base.BASE, base.INPUT_SHA, ("x", "off", "q", "y"))
    edit, registration = base.read_projection(base.EDIT, EDIT_SHA, ("obs",))
    ratio, labels = base.read_projection(base.INTENSITY, base.RATIO_SHA, ("valid", "ratio"))
    require(
        meta["pairs"] == registration["pairs"] == labels["pairs_sha256"] == protocol.PAIR_SHA, "pair ancestry"
    )
    require(registration["parent"] == base.INPUT_SHA, "edit ancestry")
    off = raw["off"]
    require(len(off) == len(pairs) * 2 + 1 and off[0] == 0 and off[-1] == base.N_IONS, "wrong offset layout")
    split, arms = protocol.arms(pairs, np.diff(off))
    require(tuple(arms) == ORDER, "wrong arms")
    valid = ratio["valid"]
    require(
        not valid[base.active_rows(off, split.diagnose)].any() and (raw["y"][valid] == 2).all(),
        "intensity target outside approved rows",
    )
    return pairs, split, arms, dict(**raw, **ratio, edit=edit["obs"])


def compact(off, fit, held):
    """Omit ignored rows entirely. Retain fixed diagnosis order regardless of fit selection."""
    require(
        fit.dtype == held.dtype == np.bool_ and fit.shape == held.shape and not (fit & held).any(),
        "role overlap",
    )
    keep = fit | held
    selected = np.flatnonzero(base.active_rows(off, keep))
    lengths = np.diff(off)[np.repeat(keep, 2)]
    offsets = np.r_[0, lengths.cumsum()]
    train = fit[keep]
    diagnose = np.flatnonzero(np.repeat(held[keep], 2))
    active = base.active_rows(offsets, train)
    require(len(selected) == len(active) and lengths[diagnose].min() > 0, "invalid selected peak tape")
    require(
        keep.sum() == fit.sum() + held.sum() and not np.repeat(train, 2)[diagnose].any(),
        "diagnostic contamination",
    )
    return selected, offsets, active, train, diagnose


def load_inputs(device, raw, sim, fit, held):
    """Compact graphs and scans before tensorization, and select all targets strictly from fit."""
    take, off, active, train, diagnose = compact(raw["off"], fit, held)

    def put(array):
        return torch.from_numpy(array).to(device)

    train_peaks = put(active)
    sections, norm, features = {}, {}, []
    start = 0
    for key, name, width in (("paths", "x", 78), ("edit", "edit", 32)):
        array = raw[name]
        require(
            array.dtype == np.float32 and array.shape == (raw["off"][-1], 2, width), "wrong evidence layout"
        )
        x = put(array[take])
        mean, scale = base.fit_scale(torch.asinh(x), train_peaks)
        sections[key] = (start, start + width)
        norm[key] = (mean.cpu(), scale.cpu())
        features.append(base.standardize(x, mean, scale).bfloat16())
        start += width
        del x
    q = put(raw["q"][take])
    obs = base.Evidence(put(off), q.bfloat16(), torch.cat(features, dim=-1), sections)
    require(
        tuple(sections) == CHANNELS
        and torch.isfinite(obs.features).all()
        and torch.isfinite(obs.query).all(),
        "invalid observations",
    )
    # Never read an ignored or diagnostic label into a training tensor.
    y = np.full(len(take), 2, np.int64)
    ratio = np.zeros(len(take), np.float32)
    valid = np.zeros(len(take), bool)
    for dst, key in ((y, "y"), (ratio, "ratio"), (valid, "valid")):
        dst[active] = raw[key][take[active]]
    require(np.isfinite(ratio).all() and (y[valid] == 2).all(), "invalid shared supervision")
    mask = put(train)
    w = np.zeros(len(train), np.float32)
    w[train] = sim[fit]
    weights = (1 + 4 * put(w).square()) * mask
    weights = weights / weights[mask].mean()
    require(torch.isfinite(weights).all(), "invalid weight")
    return obs, norm, (put(y), put(ratio), put(valid), weights), mask, put(diagnose)


def run(root=None):
    device = "cpu" if root is None else "cuda"
    start = perf_counter()
    pairs, split, arms, raw = inputs()
    files = (Path(__file__), Path(protocol.__file__), Path(base.__file__), Path("src/casmi/models/v34/response.py"))
    report = dict(
        input=base.INPUT_SHA,
        edit=EDIT_SHA,
        ratio=base.RATIO_SHA,
        embargo=protocol.MASK_SHA,
        roster_sha256=protocol.HELD_SHA,
        channels=list(CHANNELS),
        epochs=base.EPOCHS,
        batch=base.BATCH,
        code={f.name: base.digest(f) for f in files},
        read_s=perf_counter() - start,
        arms={},
        files={},
    )
    scores = {}
    for arm, fit in arms.items():
        t = perf_counter()
        if arm == "excluded":
            split.validate(np.flatnonzero(fit))
        data, norm, targets, mask, diagnose = load_inputs(
            device, raw, pairs["similarity"].to_numpy(), fit, split.diagnose
        )
        require(int(mask.sum()) == 626 and len(diagnose) == 6408, "changed comparison size")
        summary = report["arms"][arm] = dict(
            fit_order=protocol.row_sha(pairs.filter(fit)),
            pairs=int(fit.sum()),
            near=int((fit & (pairs["similarity"].to_numpy() >= 0.50)).sum()),
            enveda=int(protocol.source_flags(pairs)[fit].sum()),
            overlap=int((fit & split.fit).sum()),
            training_peaks=int(base.active_rows(raw["off"], fit).sum()),
            prepare_s=perf_counter() - t,
        )
        print(arm, summary, flush=True)
        if root is not None:
            model, trace = base.train(data, targets, mask, arm="full")
            margins = base.predict(model, data, diagnose)
            order = torch.randperm(len(diagnose), generator=torch.Generator().manual_seed(405))
            restored = -base.predict(model, data, diagnose[order.cuda()], flip=True)[order.argsort().numpy()]
            require(np.isfinite(margins).all() and np.array_equal(margins, restored), "order dependence")
            scores[arm] = margins.reshape(-1, 2)
            path = root / f"{arm}.pt"
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "channels": list(data.sections),
                    "normalization": norm,
                    "layers": len(model.exchange),
                },
                path,
            )
            summary.update(loss=trace, seconds=perf_counter() - t)
            report["files"][path.name] = base.digest(path)
            del model
        del data, norm, targets, mask, diagnose
    if root is not None:
        out = root / "predictions.npz"
        np.savez(out, **scores)
        report["files"][out.name] = base.digest(out)
        report.update(
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
    report["seconds"] = perf_counter() - start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(grant())
    if args.verify_inputs:
        with Scope() as scope:
            report = run()
        print(report, scope.report(), process())
        return
    output = protocol.FIT_OUTPUT
    require(not output.exists(), "fit already frozen")
    with TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory) / "packet"
        root.mkdir()
        with Scope() as scope:
            report = run(root)
        report.update(scope=scope.report(), usage=process())
        receipt = root / "receipt.json"
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        digest = base.digest(receipt)
        os.rename(root, output)
    print("receipt", digest, "predictions", report["files"]["predictions.npz"], flush=True)


if __name__ == "__main__":
    main()
