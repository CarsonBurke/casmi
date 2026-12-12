"""Hold the final path reader fixed while replacing the retained physical menu.

Each unseen owner/drawing receives one pair-local correction. Rebatch one
already issued offer per owner to check numerical agreement. Scores for
shared positions are taken literally from their prior authenticated issue.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    observed_bridge,
    observed_bridge_channel,
    observed_bridge_issue,
    observed_event,
    observed_event_direct,
    observed_physical_extend,
    observed_two_channel,
    observed_two_portable,
    rel_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_raw_rank as rank
from scripts.discovery.refit_model_data import require

ROOT = rank.ROOT.parent
INPUT = ROOT / "path-input"
ISSUE = ROOT / "path"
FIT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
PRIOR = "76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515"
RAW = ("sid", "sites", "values", "whole", "cut_off", "cuts", "mask", "index")
K1 = observed_physical_extend.VIRTUAL
K2 = ("ring_off", "ring", "group", "exposure", "off", "hits", "isotope")
ARMS = ("independent", "coupled")


def binding(pin):
    run = observed_event.trial("path_reader_issue")
    return dict(
        schema="casmi.discovery.ladder-gate.v1",
        gate=pin,
        reader=data.digest(rank.__file__),
        prior=PRIOR,
        fit=FIT,
        arms=list(ARMS),
        base=observed_event_direct.proof(run, FIT),
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                observed_two_portable,
                observed_physical_extend,
                observed_bridge,
                observed_bridge_channel,
            )
        },
        allow_evaluation=False,
        allow_promotion=False,
    )


def plan(pin):
    """Reuse products first, then full. Only unused slots and per-owner checks are requested."""
    menus, doc = rank.read(pin)
    take, active, request = [], [], []
    for role in rank.ROLES:
        old, info = rank.controls(role)
        target = menus[role]["ladder"]
        primary = menus[role]["products"]
        require(
            info["owners"] == doc["reports"][role]["owners"]
            and np.array_equal(primary.sid, old["products"].sid)
            and np.array_equal(primary.scores, old["products"].scores),
            "wrong control",
        )
        left = observed_physical_extend.alignment(primary, target)
        right = observed_physical_extend.alignment(old["full"], target)
        ix = np.where((left < 0) & (right >= 0), right + primary.sid.shape[1], left)
        take.append(ix)
        active.append(target.valid)
        request.append(observed_physical_extend.requested(target, ix))
    return np.vstack(take), np.vstack(active), np.vstack(request), doc


def project(pin, scope):
    require(not INPUT.exists() and not INPUT.is_symlink(), "existing gate projection")
    proof = binding(pin)
    take, _, wanted, doc = plan(pin)
    values = []
    for role in rank.ROLES:
        v = observed_bridge_issue.load(role)
        require(data.sha(v.owners) == doc["reports"][role]["owners"], "wrong owner observations")
        values.append(v.values)
    stats = dict(
        reuse=int((take >= 0).sum()),
        checks=int((take >= 0).any(1).sum()),
        requested=int((wanted >= 0).sum()),
        sid=data.sha(wanted),
    )
    print("plan", stats, flush=True)
    v, two = observed_two_portable.build(
        observed_bridge_issue.GRAPH,
        wanted,
        observed_bridge_issue.GRAPH_PIN,
        np.concatenate(values),
        stats=stats,
    )
    require(
        np.array_equal(v.sid[v.source.index], wanted) and np.array_equal(v.restore(v.index), v.source.index),
        "unrecoverable alternate support",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        payload = stage / "axes.npz"
        arrays = {
            f"{name}_{k}": getattr(obj, k)
            for name, obj, columns in (("raw", v.source, RAW), ("one", v, K1), ("two", two, K2))
            for k in columns
        }
        np.savez(payload, **arrays)
        require(binding(pin) == proof, "changed input")
        report = dict(
            binding=proof,
            stats=stats,
            sha256=data.digest(payload),
            size=payload.stat().st_size,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(INPUT)
    print(
        "frozen",
        data.digest(INPUT / "receipt.json"),
        report["size"],
        stats,
        report["process"],
        report["scope"],
    )


def inputs(pin):
    doc = json.loads(rel_issue._read(INPUT / "receipt.json", pin, 1 << 20))
    path = INPUT / "axes.npz"
    proof = doc["binding"]
    require(
        proof == binding(proof["gate"])
        and INPUT.resolve() == INPUT.absolute()
        and path.stat().st_size == doc["size"]
        and not path.is_symlink()
        and data.digest(path) == doc["sha256"],
        "different path input",
    )
    with np.load(path, allow_pickle=False) as archive:

        def read(k, fields):
            return {field: archive[f"{k}_{field}"] for field in fields}

        raw = observed_bridge.Inputs(
            **read("raw", RAW), hit_off=None, hits=None, menu=doc["stats"]["sid"], sha256=pin
        )
        v = observed_bridge_channel.Conditional(raw, **read("one", K1))
        two = observed_two_channel.Inputs(**read("two", K2), menu=raw.menu, bridge=pin, sha256=pin)
    require(data.sha(raw.sid[raw.index]) == doc["stats"]["sid"], "different physical support")
    return v, two, proof


def correction(nets, table, ids, cap):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = torch.stack([nets[k](*args) for k in ARMS])
    return result, args[0][0].overflow | args[3].batch.overflow


def previous(run, role, old):
    j = [observed_event.arms(run).index(a) for a in ARMS]
    return np.concatenate([old[role][k][j] for k in ("products", "full")], axis=-1)


def resolved(old, take, fresh, active, index):
    """Use original scores for every overlap, even if a control was reissued."""
    shared = take >= 0
    q, p = np.nonzero(shared)
    anchor = np.zeros_like(fresh)
    anchor[:, q, p] = old[:, q, take[q, p]]
    identity = np.where(shared, np.arange(take.shape[1]), -1)
    return observed_event.physical.merge(anchor, fresh, identity, active, index)


def publish(pin, scope):
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong cublas workspace")
    v, two, proof = inputs(pin)
    take, active, wanted, doc = plan(proof["gate"])
    require(np.array_equal(wanted, v.sid[v.source.index]), "changed physical support")
    run = observed_event.trial("path_reader_issue")
    old, check = observed_event_direct.load(run, FIT, PRIOR)
    anchor = []
    for role in rank.ROLES:
        require(check["reports"][role]["owners"] == doc["reports"][role]["owners"], "other path reference")
        anchor.append(previous(run, role, old))
    observed_event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = observed_event.event_fit.models(run.TRAIN, FIT)
    run.ARMS = ARMS
    run.corrections = correction
    run.Table = lambda virtual: run.TRAIN.Physical(virtual, two, virtual.sites)
    fresh, stats = observed_event.physical.apply(run, nets, v)
    effect, audit = resolved(np.concatenate(anchor, axis=1), take, fresh, active, v.source.index)
    require(max(audit["maximum"]) <= 2e-5 and max(audit["rms"]) < 2e-6, f"rebatching discrepancy {audit}")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "path"
        stage.mkdir()
        path = stage / "corrections.npy"
        np.save(path, effect, allow_pickle=False)
        require(proof == binding(proof["gate"]), "changed path inputs")
        report = dict(
            binding=proof,
            inputs=pin,
            sha256=data.digest(path),
            stats=stats,
            audit=audit,
            process=usage.process(),
            scope=scope.report(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    print(
        "frozen",
        data.digest(ISSUE / "receipt.json"),
        stats,
        audit,
        report["process"],
        report["scope"],
        report["reserved_gib"],
    )


def load(pin):
    doc = json.loads(rel_issue._read(ISSUE / "receipt.json", pin, 1 << 20))
    proof = doc["binding"]
    path = ISSUE / "corrections.npy"
    require(
        proof == binding(proof["gate"])
        and ISSUE.resolve() == ISSUE.absolute()
        and not path.is_symlink()
        and data.digest(path) == doc["sha256"],
        "changed path scores",
    )
    effect = np.load(path, allow_pickle=False)
    menus, spec = rank.read(proof["gate"])
    run = observed_event.trial("path_reader_issue")
    old, check = observed_event_direct.load(run, FIT, PRIOR)
    output = {}
    first = 0
    for role, menu in menus.items():
        n = spec["reports"][role]["n"]
        ref = check["reports"][role]
        require(
            ref["owners"] == spec["reports"][role]["owners"]
            and data.sha(menu["products"].sid) == ref["rows"]["products"],
            "changed path anchor",
        )
        pair = effect[:, first : first + n], previous(run, role, old)[:, :, : rank.rank.DEPTH]
        prices = {}
        for m, d in zip(("ladder", "products"), pair, strict=True):
            observed_event.physical.validate(d, menu[m].valid)
            prices[m] = {k: menu[m].scores + j for k, j in zip(ARMS, d, strict=True)}
        output[role] = prices
        first += n
    require(effect.shape == (len(ARMS), first, rank.rank.DEPTH), "different complete gate projection")
    return menus, output, spec, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "issue"))
    parser.add_argument("--pin", required=True)
    a = parser.parse_args()
    with usage.Scope() as scope:
        (project if a.mode == "project" else publish)(a.pin, scope)
