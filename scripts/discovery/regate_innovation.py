"""Emit calibrated-reader chemistry once on the signed extension, before any outcome or prior.

Only the three original FIT arms run here. Assembly and typed bridge routines
are shared with the separate production fitting line. No calibration is applied
to partial candidate sets or virtual-carrier rows.
"""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import conditional_innovation_fit as training
from scripts.discovery import deployment_regate_context as context
from scripts.discovery import deployment_regate_reader as reader
from scripts.discovery import event_fit, event_issue
from scripts.discovery import observed_innovation_prices as legacy
from scripts.discovery import prospective_regate_issue as reference
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_regate_innovation_20261212")
ISSUE = ROOT / "issue"
FIT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
RAW = "b6498e097c97ec8e5d0f8ccd0c5668ba9144fa805841d4d74c1a048fa9087df3"
MODELS = ("angular", "half", "scalar")
ROLES = reader.ROLES
WIDTH = reader.support.WIDTH


def binding():
    src = reader.binding()
    require(
        training.parent is reader.train and training.BATCH == WIDTH == 128, "architecture or carriers changed"
    )
    return dict(
        **reference.BOUNDS,
        schema="casmi.discovery.regate-innovation1",
        fit=FIT,
        old=RAW,
        models=list(MODELS),
        geometry=src,
        workspace=src["workspace"],
        code=digest(__file__),
        modules={
            m.__name__: digest(m.__file__)
            for m in (
                training,
                training.model,
                training.parent,
                event_fit,
                event_issue,
                context,
                reader,
                legacy,
                reference,
            )
        },
    )


def calibration():
    doc = event_fit.verify(training, FIT)
    values = legacy.constants(doc)
    return {k: list(values[k]) for k in MODELS}


def controls():
    run = legacy.event.trial(legacy.TRIAL)
    require(
        legacy.event.arms(run) == legacy.ARMS and all(a in legacy.ARMS for a in MODELS),
        "unrecognized control reader",
    )
    original, doc = legacy.direct.load(run, FIT, RAW)
    select = [legacy.ARMS.index(k) for k in MODELS]
    return {
        role: {name: x[select] for name, x in policies.items()} for role, policies in original.items()
    }, doc


def corrections(models, t, ids, cap):
    args = training.parent.features(t, ids, t.batch(ids, cap))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = torch.stack([net(*args) for net in models.values()])
    return effects, training.parent.invalid(args)


@torch.no_grad()
def project(v, t, models):
    driver = SimpleNamespace(TRAIN=training, ARMS=tuple(models), corrections=corrections)
    out = v.restore(event_issue.increments(driver, models, t)).cpu().numpy()
    require(
        out.shape == (len(models), *v.source.index.shape)
        and out.dtype == np.float32
        and np.isfinite(out).all()
        and not out[:, v.source.index == 0].any(),
        "malformed physical release",
    )
    return out


def extension(models):
    start = perf_counter()
    v, k, owner, slot, _, audit, fields = context.load(reader.CONTEXT)
    t = reader.assemble(v, k, owner, audit, fields)
    rows, cols = np.nonzero(slot >= 0)
    require(np.array_equal(slot[rows, cols], np.arange(len(rows))), "incomplete physical offer mapping")
    request = dict(owner=owner[rows], sid=v.sid[v.source.index[rows, cols]], sentinel=audit["sentinel"])
    del k, fields, audit
    torch.cuda.synchronize()
    staged = perf_counter()
    values = project(v, t, models)
    request["effect"] = np.ascontiguousarray(values[:, rows, cols])
    stats = dict(
        cap=list(t.cap),
        stage_s=staged - start,
        forward_s=perf_counter() - staged,
        requests=len(rows),
        effect=sha(request["effect"]),
    )
    return request, stats


def parity(old, new):
    require(
        old.shape == new.shape
        and old.ndim == 2
        and old.shape[1] > 0
        and new.dtype == old.dtype == np.float32,
        "incorrect control shape",
    )
    delta = np.abs(old.astype(float) - new)
    proof = dict(
        n=old.shape[1],
        maximum=delta.max(1).tolist(),
        changed=(delta > 0).sum(1).tolist(),
        rms=np.sqrt((delta**2).mean(1)).tolist(),
    )
    require((delta <= reader.ATOL + reader.RTOL * np.abs(old)).all(), f"sentinel drift {proof}")
    return proof


def check(arrays, old, n):
    value = arrays["effect"]
    require(
        set(arrays) == {"owner", "sid", "sentinel", "effect"}
        and arrays["owner"].shape == arrays["sid"].shape == (value.shape[-1],)
        and value.shape == (n, len(arrays["sid"]))
        and value.dtype == np.float32
        and np.isfinite(value).all(),
        "malformed new chemistry",
    )
    ptr = 0
    results = {}
    for role in ROLES:
        stop = ptr + reader.support.SIZES[role]
        ids = arrays["sentinel"][ptr:stop]
        active = ids >= 0
        address = ids[active]
        require(
            np.array_equal(arrays["owner"][address], np.flatnonzero(active) + ptr),
            "incorrect physical sentinel",
        )
        results[role] = parity(old[role]["products"][:, active, 0], value[:, address])
        ptr = stop
    require(len(arrays["sentinel"]) == ptr, "incorrect control count")
    return results


def restore(orders, arrays, old, models):
    """Preserve products before full in the old address axis, keyed by owner and immutable SID."""
    previous = reader.POLICIES
    require(previous == ("products", "full"), "unknown overlay")
    results = {}
    offset = begin = 0
    for role in ROLES:
        n = reader.support.SIZES[role]
        owner, sid, control, lookup = reader.support.index_role(orders[role], n, offset)
        end = offset + len(sid)
        require(
            np.array_equal(owner + begin, arrays["owner"][offset:end])
            and np.array_equal(sid, arrays["sid"][offset:end])
            and np.array_equal(control, arrays["sentinel"][begin : begin + n]),
            "changed release addresses",
        )
        prior = np.concatenate([old[role][k] for k in previous], axis=-1)
        results[role] = {}
        for arm in reader.ARMS:
            m = orders[role][arm][0]["products"]
            z = (
                old[role]["products"]
                if arm == "structure"
                else reader.overlay(arrays["effect"], prior, lookup[arm]["products"], m.valid)
            )
            require(
                z.shape == (len(models), *m.valid.shape)
                and not z[:, ~m.valid].any()
                and np.isfinite(z).all()
                and z.dtype == np.float32,
                "invalid restored responses",
            )
            z.flags.writeable = False
            results[role][arm] = dict(zip(models, z, strict=True))
        offset = end
        begin += n
    require(offset == len(arrays["sid"]), "unclaimed measured positions")
    return results


@torch.no_grad()
def issue(scope):
    start = perf_counter()
    cfg = binding()
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == cfg["workspace"] and not ISSUE.exists(),
        "occupied release or wrong workspace",
    )
    training.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    original, doc = controls()
    values = calibration()
    all_nets = event_fit.models(training, FIT)
    nets = {k: all_nets[k] for k in MODELS}
    require(all(net.calibration() == values[k] for k, net in nets.items()), "different fitted controls")
    arrays, stats = extension(nets)
    checks = check(arrays, original, len(MODELS))
    require(cfg == binding() and torch.are_deterministic_algorithms_enabled(), "changed raw chemistry")
    print("extension", stats, checks, flush=True)
    context.publish(
        ISSUE,
        cfg,
        arrays,
        checks=checks,
        calibration=values,
        geometry=stats,
        owners={r: doc["reports"][r]["owners"] for r in ROLES},
        elapsed_s=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )


def load(pin, orders):
    doc = context.receipt(ISSUE, pin)
    require(doc["binding"] == binding() and doc["calibration"] == calibration(), "different reader")
    fields = context.packet(ISSUE, doc)
    prior, record = controls()
    require(check(fields, prior, len(MODELS)) == doc["checks"], "different controls")
    price = restore(orders, fields, prior, MODELS)
    for role in ROLES:
        signed = record["reports"][role]
        require(
            doc["owners"][role] == signed["owners"]
            and all(sha(orders[role]["structure"][0][p].sid) == signed["rows"][p] for p in reader.POLICIES),
            "different reference control",
        )
    return price, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(scope.report(), flush=True)
