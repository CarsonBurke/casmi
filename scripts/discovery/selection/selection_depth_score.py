"""Score ragged extensions only. Preserve the single 39963 complete response."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import event_issue, path_reader_fit, scan_marks_issue
from scripts.discovery import selection_depth_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

plan = inputs.plan
ROOT = plan.ROOT / "score"
PIN = "aa8891c1016c1a7b5c1aa8ec56425ab0949a3b48044a8c19fbdf679cdca0d09a"
TRIAL = scan_marks_issue.TRAIN
NEIGHBORS = scan_marks_issue.parent.yield_reader_issue.TRAIN.model
MAXIMUM = 2e-5
RMS = 2e-6


def binding():
    return dict(
        schema="casmi.depth.scan1",
        issuer=digest(__file__),
        projection=PIN,
        sources=inputs.binding(),
        model=plan.MODEL,
        fit=plan.FIT,
        batch=TRIAL.BATCH,
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                event_issue,
                event_issue.cleavage_fit,
                scan_marks_issue,
                path_reader_fit,
                NEIGHBORS,
                TRIAL,
                TRIAL.model,
                inputs,
            )
        },
        max_error=MAXIMUM,
        rms=RMS,
        allow_promotion=False,
    )


def context(v, owner, audit, device):
    """Gather exactly the signed owner contexts with a two-level packed mapping."""
    cols = []
    base = 0
    for role in inputs.ROLES:
        doc, fields = inputs.scan.columns(role)
        require([doc["values"], doc["roster"]] == audit["roles"][role]["scan"], "changed scan context")
        cols.append(inputs.scan._mount(fields["features"], device, None))
        base += doc["owners"]
    require(
        (owner >= 0).all()
        and (owner < base).all()
        and owner.shape == (len(v.source.index),)
        and (v.owner >= 0).all()
        and (v.owner < len(owner)).all(),
        "wrong acquisition addresses",
    )
    profile = torch.as_tensor(owner[v.owner], device=device, dtype=torch.int32)
    result = torch.cat(cols, dim=0).index_select(0, profile)
    require(
        result.dtype == torch.bfloat16 and result.shape == (len(v.owner), 96, 48), "wrong scan context shape"
    )
    return result


def corrections(net, table, ids, cap):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        value = net(*args, table.neighbors[ids], table.scan_context[ids])
    return value[None], args[0][0].overflow | args[3].batch.overflow


def check(owner, slot, out):
    require(
        out.dtype == np.float32
        and out.shape == slot.shape
        and np.isfinite(out).all()
        and not out[slot < 0].any(),
        "invalid sparse reader response",
    )
    controls = inputs.reference()
    layouts = plan.load(inputs.ORDER)
    q, p, source = inputs.mapping(layouts, controls)
    require(np.array_equal(q, owner) and np.array_equal(p, slot), "owner or request drift")
    i, j = np.nonzero((slot >= 0) & (source[slot] >= 0))
    require((source[slot[i, j]] == 0).all() and np.array_equal(np.unique(q), q[i]), "wrong controls")
    proof = {}
    start = 0
    for role in inputs.ROLES:
        ref = controls[role]["products"][1]
        use = (q[i] >= start) & (q[i] < start + len(ref))
        original = ref[q[i[use]] - start, 0]
        new = out[i[use], j[use]]
        delta = new.astype(np.float64) - original
        rms = float(np.sqrt((delta**2).mean()))
        maximum = float(np.abs(delta).max())
        proof[role] = dict(
            n=len(delta),
            old=sha(original),
            new=sha(new),
            rms=rms,
            maximum=maximum,
            changed=int(np.count_nonzero(delta)),
        )
        require(rms <= RMS and maximum <= MAXIMUM, f"response drift: {proof[role]}")
        start += len(ref)
    return proof


@torch.no_grad()
def score(scope):
    start = perf_counter()
    proof = binding()
    require(
        not ROOT.exists()
        and not ROOT.is_symlink()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and TRIAL.BATCH == path_reader_fit.BATCH == 128,
        "unexpected physical geometry",
    )
    plan.cross.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net = event_issue.event_fit.models(TRIAL, plan.FIT)[plan.MODEL]
    v, k, owner, slot, audit = inputs.load(PIN)
    table = path_reader_fit.Physical(v, k, v.sites)
    table.neighbors = NEIGHBORS.cache(table.peaks)
    table.scan_context = context(v, owner, audit, table.peaks.device)
    driver = SimpleNamespace(TRAIN=TRIAL, ARMS=(plan.MODEL,), corrections=corrections)
    torch.cuda.synchronize()
    ready = perf_counter()
    out = v.restore(event_issue.increments(driver, net, table)).cpu().numpy()[0]
    done = perf_counter()
    checks = check(owner, slot, out)
    checked = perf_counter()
    require(proof == binding(), "different physical issuer")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "score"
        stage.mkdir()
        path = stage / "extension.npz"
        np.savez(path, owner=owner, slot=slot, out=out)
        report = dict(
            binding=proof,
            sha=digest(path),
            bytes=path.stat().st_size,
            checks=checks,
            capacity=list(table.cap),
            owner=sha(owner),
            slot=sha(slot),
            out=sha(out),
            elapsed=[ready - start, done - ready, checked - done],
            live=int((slot >= 0).sum()),
            reserved=torch.cuda.max_memory_reserved(),
            allocated=torch.cuda.max_memory_allocated(),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), {k: v for k, v in report.items() if k != "binding"})


def load(pin):
    receipt = ROOT / "receipt.json"
    require(receipt.absolute() == receipt.resolve() and digest(receipt) == pin, "wrong extension")
    doc = json.loads(receipt.read_bytes())
    file = ROOT / "extension.npz"
    require(
        doc["binding"] == binding() and not file.is_symlink() and digest(file) == doc["sha"],
        "different reader or release",
    )
    with np.load(file, allow_pickle=False) as f:
        return f["owner"], f["slot"], f["out"]


if __name__ == "__main__":
    with usage.Scope() as scope:
        score(scope)
