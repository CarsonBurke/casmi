"""Measure full-scan physical evidence without access to answers or scored decisions."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import observed_ion_pages_read as inputs
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_tail_power as trial
from scripts.discovery import observed_tail_power_native as native
from scripts.discovery import observed_two_channel as dual
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_tail_power_20261212")
FIT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
BASELINE = "76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515"
RUN = "path_reader_issue"
POLICY = "products"
WORKSPACE = ":4096:8"


def proof():
    return dict(
        schema="observed.tail.power.v1",
        publisher=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__) for m in (trial, native, inputs, pages, resolve, dual, direct)
        },
        source=direct.proof(event.trial(RUN), FIT),
        baseline=BASELINE,
        pages=inputs.release.PIN,
        provenance=inputs.issue.binding(),
        arms=list(trial.ARMS),
        primary=trial.PRIMARY,
        cap=trial.CAP,
        policy=POLICY,
        workspace=WORKSPACE,
        deterministic=True,
        allow_promotion=False,
    )


def control(v, two, split):
    """Empty increment or an exact 48+48 partition with unchanged scan counts."""
    n, k = v.index.shape
    count = n if split else 0
    origin = np.arange(count, dtype=np.int32)
    flags = np.zeros((n, 96), np.uint8)
    if split:

        def half(start):
            pos = np.arange(96) - start
            m = np.where((pos >= 0) & (pos < 48), pos, -1)
            mapping = np.broadcast_to(m.astype(np.int16), (n, 96)).copy()
            values = np.zeros_like(v.values)
            values[:, :48] = v.values[:, start : start + 48]
            a = inputs._compact(v.hit_off, v.hits, v.isotope, origin, mapping, k)
            b = inputs._compact(two.off, two.hits, two.isotope, origin, mapping, k)
            return (
                replace(v, values=values, hit_off=a[0], hits=a[1], isotope=a[2]),
                replace(two, off=b[0], hits=b[1], isotope=b[2]),
            )

        suffix, extra = half(48)
        first, second = half(0)
        require(
            np.array_equal(np.diff(first.hit_off) + np.diff(suffix.hit_off), np.diff(v.hit_off))
            and np.array_equal(np.diff(second.off) + np.diff(extra.off), np.diff(two.off)),
            "split lost physical assignments",
        )
    else:
        first, second = v, two
        suffix = replace(v, index=v.index[:0], values=v.values[:0], hits=v.hits[:0], hit_off=v.hit_off[:1])
        extra = replace(two, off=two.off[:1], hits=two.hits[:0])
    return (
        first,
        second,
        SimpleNamespace(
            origin=origin,
            ordinal=np.ones(count, np.int32),
            base_flags=flags,
            flags=flags[:count],
            bridge=suffix,
            two=extra,
            identity_partition=split,
        ),
    )


def comparison(base, pred, v, owners):
    address = v.position[owners]
    mask = address >= 0
    target = base.ravel()[address[mask]]
    observed = pred[mask]
    require(len(target) and np.all(np.isfinite(observed)), "no finite witnesses")
    diff = (observed - target).astype(float)
    old = v.source.scores + base
    new = old.copy()
    new.ravel()[address[mask]] = v.source.scores.ravel()[address[mask]] + observed

    def order(prices):
        return np.argsort(-np.where(v.source.index > 0, prices, -np.inf), kind="stable")[:, :25]

    return dict(
        live=len(diff),
        max=float(abs(diff).max()),
        rms=float(np.sqrt(np.mean(diff**2))),
        changes=int(np.count_nonzero(diff)),
        displayed=int(np.count_nonzero(order(new) != order(old))),
    )


def controls_ok(comparison):
    return comparison["max"] <= 3e-5 and comparison["rms"] <= 1e-6 and comparison["displayed"] == 0


def sample(inc, n):
    events = np.bincount(inc.origin, weights=np.diff(inc.two.off[:: inc.bridge.index.shape[1]]), minlength=n)
    return np.unique(
        np.r_[
            np.linspace(0, n - 1, 128, dtype=np.int32), np.argmax(events), np.argmax(np.bincount(inc.origin))
        ]
    ).astype(np.int32)


@torch.no_grad()
def run(net, sources, owners):
    start = perf_counter()
    table = trial.Table(*sources)
    table.prepare(net)
    batches = list(trial.schedule(table.cost, table.origin, owners))
    torch.cuda.synchronize()
    loaded = perf_counter()
    out = []
    bad = torch.zeros((), device="cuda", dtype=torch.bool)
    for batch in batches:
        result, overflow = table.run(net, batch)
        out.append(result)
        bad.logical_or_(overflow)
    result = torch.cat(out, dim=1).cpu().numpy()
    elapsed = perf_counter() - loaded
    require(not bad.item() and np.isfinite(result).all(), "nonfinite or overflowing owner group")
    rows = np.concatenate([b.ids for b in batches])
    stats = dict(
        rows=len(rows),
        batches=len(batches),
        max_rows=max(len(b.ids) for b in batches),
        assigned=table.cost[rows].sum(0).tolist(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        setup=loaded - start,
        scoring=elapsed,
    )
    return result, stats


def project(net, role, base, doc, profile):
    t = perf_counter()
    v = resolve.load(role)[POLICY]
    two = dual.load(role, POLICY, bridge=v)
    inc = pages.load(role, v, two)
    x = v.source
    parent = doc["reports"][role]
    owners = data.sha(x.owners)
    sid = data.sha(x.sid[x.index])
    require(
        x.role == role
        and x.policy == POLICY
        and owners == parent["owners"]
        and sid == parent["rows"][POLICY]
        and np.array_equal(v.restore(v.index), x.index),
        "wrong physical order or menu",
    )
    require(
        np.array_equal(v.values[:, 0, 9] >= 1, (inc.base_occurrences >= 0).any(1))
        and np.array_equal(inc.bridge.values[:, 0, 9], v.values[inc.origin, 0, 9]),
        "lost acquisition count",
    )
    rows = sample(inc, len(v.index)) if profile else np.arange(len(v.index), dtype=np.int32)
    report = dict(
        owners=owners,
        rows=sid,
        sites=len(v.index),
        added=len(inc.origin),
        sample=len(rows),
        loaded=perf_counter() - t,
    )
    print(role, report, usage.process(), flush=True)
    if not profile:
        results, stats = native.run(net, (v, two, inc))
        controls = dict(extra=results[trial.ZERO], plain=results[-2], split=results[-1])
        report["native"] = stats
        for mode, values in controls.items():
            report[mode] = dict(replay=comparison(base, values, v, rows))
        print(role, report, usage.process(), flush=True)
        require(all(controls_ok(report[key]["replay"]) for key in controls), "failed numerical replay")
        scores = v.restore(results[: len(trial.ARMS)])
        require(np.array_equal(scores[trial.ZERO], base), "zero not byte identical to frozen reference")
        delta = base[None] + (scores - scores[trial.ZERO])
        event.physical.validate(delta, x.index > 0)
        return delta, report
    for mode in ("extra", "plain", "split"):
        t = perf_counter()
        source = (v, two, inc) if mode == "extra" else control(v, two, mode == "split")
        outputs, stats = run(net, source, rows)
        del source
        stats["total"] = perf_counter() - t
        chosen = trial.ARMS.index("all") if mode == "split" else trial.ZERO
        stats["replay"] = comparison(base, outputs[chosen], v, rows)
        if mode == "plain":
            require(np.all(outputs == outputs[trial.ZERO]), "empty increment changes some policies")
        report[mode] = stats
        print(role, mode, stats, flush=True)
    return None, report


def issue(profile, scope):
    root = ROOT / "issue"
    require(profile or not root.exists() and not root.is_symlink(), "release already exists")
    binding = proof()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE, "wrong workspace")
    run = event.trial(RUN)
    baseline, doc = direct.load(run, FIT, BASELINE)
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net = event.event_fit.models(run.TRAIN, FIT)["independent"]
    index = event.arms(run).index("independent")
    ROOT.mkdir(exist_ok=True, parents=True)
    reports = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        for role in ("prospective",) if profile else event.ROLES:
            delta, stats = project(net, role, baseline[role][POLICY][index], doc, profile)
            if not profile:
                path = stage / f"{role}.npy"
                np.save(path, delta, allow_pickle=False)
                path.chmod(0o444)
                stats.update(shape=list(delta.shape), sha256=data.digest(path))
            reports[role] = stats
        require(binding == proof() and torch.are_deterministic_algorithms_enabled(), "changed reader")
        result = dict(binding=binding, reports=reports, usage=usage.process(), scope=scope.report())
        print("profile" if profile else "complete", result["usage"], result["scope"], flush=True)
        if profile:
            return
        path = stage / "receipt.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2))
        path.chmod(0o444)
        stage.rename(root)
        print("issued", data.digest(root / "receipt.json"), flush=True)


def load(pin, role):
    root = ROOT / "issue"
    path = root / "receipt.json"
    require(
        role in event.ROLES
        and root.resolve() == root.absolute()
        and not path.is_symlink()
        and data.digest(path) == pin,
        "wrong observation intervention release",
    )
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == proof() and tuple(doc["reports"]) == event.ROLES, "different experiment")
    report = doc["reports"][role]
    path = root / f"{role}.npy"
    require(not path.is_symlink() and data.digest(path) == report["sha256"], "modified scores")
    values = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        list(values.shape) == report["shape"]
        and values.dtype == np.float32
        and len(values) == len(trial.ARMS)
        and np.isfinite(values).all(),
        "invalid score axis",
    )
    return values, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        issue(parser.parse_args().profile, scope)
