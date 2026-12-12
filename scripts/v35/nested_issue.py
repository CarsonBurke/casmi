"""Issue held outside odds before revealing the hidden half for expansion scoring."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from casmi.v35 import choice, nested
from scripts.v35 import hold, nested_view, provenance, train

ROOT = Path("data/tmp/v35_nested_20261211")
SCHEMA = "casmi.v35.nested.held.v1"


def _reverse(data):
    """Reverse drawings inside this view, preserving each drawing's measured ion order."""
    start, off = data["start"], data["ion_off"]
    order = np.repeat(start[:-1] + start[1:] - 1, np.diff(start)) - np.arange(start[-1])
    # The half-view builder verifies equal peak counts inside every acquisition.
    take = np.repeat(off[order] - off[:-1], np.diff(off))
    take += np.arange(len(take))
    return {**data, "obs": data["obs"][take], "global": data["global"][order]}, order


@torch.no_grad()
def _score(data, teacher, heads, device):
    """Only a view with its own raw inputs can supply a student prediction."""
    batches = train.prepare(data, device, training=False)
    start = data["start"]
    slots = np.concatenate([b.slots.ravel() for b in batches])
    live = slots >= 0
    require(
        (slots >= -1).all() and np.array_equal(np.sort(slots[live]), np.arange(start[-1])),
        "incomplete choice assignment",
    )
    first = np.concatenate([b.slots[:, 0] for b in batches])
    rows = np.argsort(first)
    require(np.array_equal(first[rows], start[:-1]), "incomplete acquisition assignment")
    values, odds = [], []
    for b in batches:
        x, g, w = b.x.double(), b.g.double(), b.w.double()
        logits = teacher(x, g, w, b.valid)
        require(logits.shape == b.valid.shape and logits.dtype == torch.double, "wrong teacher output")
        values.append(logits.flatten())
        if heads:
            evidence = nested.evidence(x, g, w, b.valid, logits)
            z = torch.stack([head(evidence, b.valid) for head in heads.values()])
            require(z.shape == (len(heads), len(b.slots)) and z.dtype == torch.double, "wrong head output")
            odds.append(z)
    flat = torch.cat(values).cpu().numpy()
    require(np.isfinite(flat[live]).all() and np.isneginf(flat[~live]).all(), "invalid choice or padding")
    out = np.empty(start[-1], dtype=np.float64)
    out[slots[live]] = flat[live]
    if not heads:
        return out, {}
    per_scan = torch.cat(odds, dim=1).cpu().numpy()[:, rows]
    require(np.isfinite(per_scan).all(), "invalid outside odds")
    return out, dict(zip(heads, per_scan, strict=True))


def _verify(x, y, start):
    """Preserve every adjacent comparison and tie within each decision set."""
    require(x.shape == y.shape == (start[-1],), "wrong permutation shape")
    error = float(np.max(np.abs(x - y)))
    require(error <= 1e-11, "score drift after reversal")
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    order = np.lexsort((x, owner))
    same = np.diff(owner) == 0
    require(
        np.array_equal(np.sign(np.diff(x[order])[same]), np.sign(np.diff(y[order])[same])),
        "changed weak order after reversal",
    )
    return error


def _checked_view(data, teacher, heads, device):
    logits, odds = _score(data, teacher, heads, device)
    other, reverse = _reverse(data)
    repeat, other_odds = _score(other, teacher, heads, device)
    # The reversal is its own inverse. The expansion policy orders whole
    # acquisitions by outside odds, so preserve ties between acquisitions too.
    errors = {"choice": _verify(logits, repeat[reverse], data["start"])}
    for name, x in odds.items():
        errors[name] = _verify(x, other_odds[name], np.array([0, len(x)]))
    return logits, odds, errors


def predict(data, teacher, heads, device):
    require(data.keys() == {"start", "ion_off", "global", "obs"}, "unexpected held fields")
    require(tuple(heads) == nested.ARMS, "wrong outside arm order")
    for model in (teacher, *heads.values()):
        require(
            not model.training and all(p.dtype == torch.double for p in model.parameters()),
            "expected frozen double-precision inference",
        )
    small, visible = nested_view.half(data)
    seen, odds, small_errors = _checked_view(small, teacher, heads, device)
    del small
    # The complete competition is never passed to a head or its normalizer.
    full, _, full_errors = _checked_view(data, teacher, {}, device)

    # Restore an index vector once. The signed reader accepts only finite
    # float64, whereas the published hidden scores must be negative infinity.
    ids = np.arange(len(full), dtype=np.float64)
    index = hold.restore(ids, False)
    require(np.array_equal(np.sort(index), ids), "invalid canonical assignment")
    index = index.astype(np.int64)
    padded = np.full_like(full, -np.inf)
    padded[visible] = seen
    restored_full, restored_seen = full[index], padded[index]
    width = np.diff(data["start"])
    out = {"visible": visible[index]}
    for arm in nested.ARMS:
        out[arm + "_full"] = restored_full
        out[arm + "_seen"] = restored_seen
        out[arm + "_outside"] = np.repeat(odds[arm], width)[index]
    return out, {"visible": small_errors, "expansion": full_errors}


def dependencies():
    from scripts.v35 import nested_train

    modules = (
        nested_train,
        nested_view,
        nested,
        choice,
        train,
        train.choice_plan,
        train.features,
        provenance,
        hold,
        hold.anonymous,
        hold.grid,
    )
    return {m.__name__: train.sha(m.__file__) for m in modules}


def issue(fit_sha):
    from scripts.v35 import nested_train

    dest = ROOT / "held"
    require(not dest.exists(), "held predictions already issued")
    fit = checked(ROOT / "fit" / "receipt.json", fit_sha)
    hashes, issuer = dependencies(), train.sha(__file__)
    teacher, heads = nested_train.load(fit_sha, device="cuda")
    data = hold.held(False, uniform=True, grid_sha=provenance.HELD)
    require(len(data["start"]) == 6409 and len(data["global"]) == 29448, "wrong held population")
    predictions, errors = predict(data, teacher, heads, "cuda")
    require(
        hashes == dependencies() and train.sha(fit) == fit_sha and train.sha(__file__) == issuer,
        "issue dependencies changed",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "held"
        stage.mkdir()
        np.savez(stage / "scores.npz", **predictions)
        receipt = dict(
            schema=SCHEMA,
            arms=list(nested.ARMS),
            allow_promotion=False,
            shape="first-half",
            grid=provenance.HELD,
            fit=fit_sha,
            issuer=issuer,
            teacher=nested_train.TEACHER,
            scores=train.sha(stage / "scores.npz"),
            dependencies=hashes,
            verification=hold.anonymous.VERIFY_SHA,
            order="canonical",
            permutation_errors=errors,
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        digest = train.sha(path)
        os.rename(stage, dest)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha", required=True)
    with Scope() as scope:
        sha = issue(parser.parse_args().fit_sha)
        print(json.dumps(dict(receipt=sha, usage=process(), peak=torch.cuda.max_memory_allocated())))
    print(scope.report())
