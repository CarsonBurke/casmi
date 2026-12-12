"""Physical K2 responses on shared references outside each selected shortlist."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_raw_path as path
from scripts.discovery import trajectory_null as sample
from scripts.discovery.refit_model_data import require

INPUT = sample.ROOT / "projection"
ISSUE = sample.ROOT / "issue"
PLAN = "7af8c8d36f91a928c621d210373fd02a7c624e7231fd8e0b6447b68c576f9024"
ARMS = ("independent",)


def binding():
    return dict(
        schema="casmi.discovery.physical-null-issue.v1",
        producer=data.digest(__file__),
        selection=sample.binding(),
        plan=PLAN,
        arms=list(ARMS),
        fit=path.FIT,
        source=sample.REFERENCE,
        allow_evaluation=False,
        allow_promotion=False,
    )


def write(target, table, report):
    with TemporaryDirectory(dir=sample.ROOT) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        blob = stage / "arrays.npz"
        np.savez(blob, **table)
        report.update(bytes=blob.stat().st_size, digest=data.digest(blob))
        require(report["binding"] == binding(), "changed projection")
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(target)
    print(
        "frozen",
        data.digest(target / "receipt.json"),
        report["bytes"],
        report["stats"],
        report["process"],
        report["scope"],
        flush=True,
    )


def read(target, pin):
    doc = json.loads(sample.rel_issue._read(target / "receipt.json", pin, 1 << 20))
    blob = target / "arrays.npz"
    require(
        doc["binding"] == binding()
        and target.resolve() == target.absolute()
        and not blob.is_symlink()
        and doc["bytes"] == blob.stat().st_size
        and data.digest(blob) == doc["digest"],
        "other physical references",
    )
    return doc, np.load(blob, allow_pickle=False)


def project(scope):
    proof = binding()
    require(not INPUT.exists() and not INPUT.is_symlink(), "already projected references")
    plan, report = sample.load(PLAN)
    ions = []
    for role, p in plan.items():
        raw = path.observed_bridge_issue.load(role)
        require(data.sha(raw.owners) == report["roles"][role]["owners"], "other virtual owner")
        ions.append(raw.values[p["q"]])
    sid = np.vstack([p["sid"] for p in plan.values()])
    stats = dict(requests=int((sid >= 0).sum()), sid=data.sha(sid))
    virtual, two = path.observed_two_portable.build(
        path.observed_bridge_issue.GRAPH,
        sid,
        path.observed_bridge_issue.GRAPH_PIN,
        np.concatenate(ions),
        stats=stats,
    )
    require(
        np.array_equal(virtual.restore(virtual.index), virtual.source.index)
        and np.array_equal(virtual.sid[virtual.source.index], sid),
        "other virtual addresses",
    )
    arrays = {
        f"{name}_{k}": getattr(t, k)
        for name, t, columns in (
            ("raw", virtual.source, path.RAW),
            ("one", virtual, path.K1),
            ("two", two, path.K2),
        )
        for k in columns
    }
    write(INPUT, arrays, dict(binding=proof, stats=stats, process=usage.process(), scope=scope.report()))


def measured(pin, plan):
    doc, archive = read(INPUT, pin)
    sid = np.vstack([p["sid"] for p in plan.values()])
    with archive:

        def columns(k, fields):
            return {name: archive[f"{k}_{name}"] for name in fields}

        raw = path.observed_bridge.Inputs(
            **columns("raw", path.RAW), hit_off=None, hits=None, menu=doc["stats"]["sid"], sha256=pin
        )
        virtual = path.observed_bridge_channel.Conditional(raw, **columns("one", path.K1))
        two = path.observed_two_channel.Inputs(
            **columns("two", path.K2), menu=raw.menu, bridge=pin, sha256=pin
        )
    require(
        data.sha(sid) == doc["stats"]["sid"] and np.array_equal(sid, raw.sid[raw.index]),
        "different reference order",
    )
    return virtual, two


def corrections(nets, table, ids, cap):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effect = nets["independent"](*args)
    return effect[None], args[0][0].overflow | args[3].batch.overflow


def controls():
    menus, prices, _, _ = path.load(sample.REFERENCE)
    run = path.observed_event.trial("path_reader_issue")
    old, doc = path.observed_event_direct.load(run, path.FIT, path.PRIOR)
    arm = path.observed_event.arms(run).index("independent")
    result = {}
    for role, m in menus.items():
        full = path.rank.controls(role)[0]["full"]
        require(data.sha(full.sid) == doc["reports"][role]["rows"]["full"], "other known support")
        prior = old[role]["products"][arm]
        moved = prices[role]["ladder"]["independent"] - m["ladder"].scores
        require(np.allclose(moved, moved.astype(np.float32), rtol=0, atol=1e-10), "unstable subtraction")
        result[role] = np.hstack([prior, moved.astype(np.float32), old[role]["full"][arm]])
    return result


def restore(p, known, fresh):
    check = p["check"]
    take = p["route"]
    difference = fresh.ravel()[check].astype(np.float64) - known.ravel()[p["copied"]]
    maximum = float(np.max(np.abs(difference), initial=0))
    rms = float(np.sqrt(np.square(difference).mean()))
    require(maximum <= 2e-5 and rms < 2e-6, "failed pair controls")
    out = np.empty(len(take), np.float32)
    reused = take < 0
    out[reused] = known.ravel()[~take[reused]]
    out[~reused] = fresh.ravel()[take[~reused]]
    require(
        np.isfinite(out).all() and len(out) == int((p["sid"] >= 0).sum()) - len(check) + reused.sum(),
        "reference coverage",
    )
    return out, dict(
        checked=len(check), max_absolute=maximum, rms=rms, known=int(reused.sum()), pairs=len(out)
    )


def issue(pin, scope):
    proof = binding()
    require(
        not ISSUE.exists()
        and not ISSUE.is_symlink()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "wrong workspace or repeated issue",
    )
    plan, _ = sample.load(PLAN)
    old = controls()
    virtual, two = measured(pin, plan)
    event = path.observed_event
    run = event.trial("path_reader_issue")
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event.event_fit.models(run.TRAIN, path.FIT)
    run.Table = lambda v: run.TRAIN.Physical(v, two, v.sites)
    run.corrections = corrections
    run.ARMS = ARMS
    effect, stats = event.physical.apply(run, nets, virtual)
    start = 0
    out = {}
    for role, p in plan.items():
        n = len(p["q"])
        out[role], stats[role] = restore(p, old[role], effect[0, start : start + n])
        start += n
    require(start == effect.shape[1], "different query coverage")
    stats["reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    write(
        ISSUE, out, dict(binding=proof, input=pin, stats=stats, process=usage.process(), scope=scope.report())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.projection:
            issue(args.projection, scope)
        else:
            project(scope)
