"""Four authenticated family-disjoint graph and public calibration roots."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing.reduction import DupFd
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import conditional_residual, relational, residual_kernel
from scripts.discovery import fit_prior_fit as roles
from scripts.discovery import fit_prior_honest_inputs as inputs
from scripts.discovery import fit_prior_honest_train as worker
from scripts.discovery import fit_prior_train as policy
from scripts.discovery import (
    isomer_fit,
    panel_ancestry,
    panel_inner,
    panel_nested,
    panel_spectra,
    panel_training,
    refit_model,
    rel_reader_data,
    transfer_fit,
    transfer_prior_lookup,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ROOT = inputs.ROOT
FOLDS = inputs.FOLDS
SUPPORT = "472c449a0ba29a8c94e01712fc39e4bdd4a569e979028f946c0453ad789cbb3b"


def structure_parents(pin):
    from scripts.discovery import fit_structure as source

    doc = read_receipt(source.ROOT / "fit.json", pin)
    plan = source._plan()
    require(
        doc["profile"] is False
        and doc["contract"] == source._contract(plan)
        and doc["contract"]["bank"] == SUPPORT
        and source.TEACHERS == ((0, 1, 2), (0, 3, 4))
        and len(doc["fits"]) == 2,
        "wrong Structure support or teacher",
    )
    audit = panel_inner._Audit(plan._a)
    parents = {}
    for i, (teacher, r) in enumerate(zip(source.TEACHERS, doc["fits"], strict=True)):
        source._check(r, plan.fit_rows(teacher))
        parent = panel_ancestry.Parent(**r["parent"])
        meta = audit.document(parent)
        decl = source._declaration(i)
        require(
            Path(parent.artifact) == decl["output"]
            and Path(parent.receipt) == decl["receipt"]
            and meta["producer"]["file"] == str(parent.receipt) + ".training.json"
            and plan._pin(teacher, meta["producer"]["sha256"]) == doc["contract"]["pins"][i],
            "changed Structure producer",
        )
        plan._check(teacher, meta, audit)
        for k in teacher[1:]:
            parents[k] = (teacher, parent)
    return parents


def certify(axis, folds, i, teacher, parent, audit, donor, prepare):
    keep = axis.assignment[axis.family] != 0
    family, owners = axis.family[keep], axis.owners[keep]
    mask = roles.route(i, folds, family, teacher)
    k = roles.DONOR[i]
    fam = family[mask]
    held = family[folds == i]
    direct = owners[mask]
    role = axis.rows([k])
    require(
        np.array_equal(np.unique(role[:, 1]), direct) and data.sha(direct) == donor["owners"],
        "different direct donor",
    )
    inherited = audit.inherited(parent)
    require(not inherited[fam].any() and not inherited[held].any(), "supervised ancestor crossed pair")
    decl = dict(refit_model.declaration(ROOT / f"fold{i}"), producer=DRIVER, parents={"structure": parent})
    path = decl["roles"]["fit"]
    if prepare:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            inputs.save(path, role)
    require(
        not path.is_symlink() and path.stat().st_nlink == 1 and data.digest(path) == data.sha(role),
        "changed calibration role",
    )
    partition = policy.partition(fam)
    split = roles.split(i)
    audit.check(panel_training._recipe(**decl), split)
    spec = dict(
        receiver=i,
        donor=k,
        n=len(fam),
        held=len(held),
        scans=len(role),
        owners=data.sha(direct),
        family=data.sha(fam),
        partition=data.sha(partition),
        rows=np.bincount(partition).tolist(),
        target=donor["values"],
        pairs=data.sha(role),
        teacher=list(teacher),
        pin=panel_inner.plan_sha256(split=split, **decl),
    )
    return spec, (decl, role, fam)


def layout(projection, *, prepare=False):
    inputs_doc = inputs.read(projection)
    lineage = inputs_doc["binding"]
    plan = panel_nested.Plan()
    axis = plan._a
    folds = transfer_fit.folds(plan)
    keep = axis.assignment[axis.family] != 0
    require(
        data.sha(axis.owners[keep]) == lineage["owner_sha"]
        and np.array_equal(folds, axis.assignment[axis.family[keep]]),
        "incorrect fold assignment",
    )
    parents = structure_parents(lineage["structure"])
    audit = panel_inner._Audit(axis)
    routes = []
    sources = []
    for i in FOLDS:
        donor = inputs_doc["donors"][str(roles.DONOR[i])]
        spec, args = certify(axis, folds, i, *parents[i], audit, donor, prepare)
        routes.append(spec)
        sources.append(args)
    require(sum(r["n"] for r in routes) == len(folds) == 70902, "missing FIT owner")
    config = dict(
        schema="casmi.fit.honest.prior.v1",
        plan=plan.sha256,
        assignment=panel_inner.ASSIGNMENT_SHA,
        inputs=projection,
        support=SUPPORT,
        menu=lineage["menu"],
        oof=lineage["structure"],
        production=False,
        roles=routes,
        folds=data.sha(folds),
        arms=list(policy.ARMS),
        features={k: conditional_residual.feature_names(k, transfer_prior_lookup.NAMES) for k in policy.ARMS},
        source=data.digest(DRIVER),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                worker,
                policy,
                roles,
                refit_model,
                data,
                transfer_fit,
                rel_reader_data,
                conditional_residual,
                residual_kernel,
                relational,
            )
        },
        allow_evaluation=False,
        allow_promotion=False,
    )
    return config, sources, folds


def one(gpu, projection, spec, args):
    start = perf_counter()
    decl, role, family = args
    report = {}

    def produce(steps):
        data.check_stream(steps, role)

        def write(stream):
            job = gpu.submit(
                worker.train, projection, decl["roles"]["fit"], family, spec, DupFd(stream.fileno())
            )
            stats = job.result()
            roles.check(stats, spec)
            require(stats["weight_bytes"] == os.fstat(stream.fileno()).st_size > 0, "incomplete weights")
            report.update(stats)

        return write

    parent = panel_inner.fit(
        split=roles.split(spec["receiver"]), expected_plan_sha256=spec["pin"], train=produce, **decl
    )
    fit = dict(
        **report,
        parent=parent.reference(),
        weights=data.digest(parent.artifact),
        producer_s=perf_counter() - start,
    )
    print("fitted", spec["receiver"], fit["elapsed_s"], fit["producer_s"], fit["reserved_gib"], flush=True)
    return fit


def run(projection, plan):
    start = perf_counter()
    cfg, sources, _ = layout(projection)
    require(isomer_fit.contract_digest(cfg) == plan, "different authenticated plan")
    # Overlap only independent physical verification. The worker sees a single
    # direct donor at a time and returns a model through that producer's stream.
    with (
        ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as gpu,
        ThreadPoolExecutor(max_workers=2) as publishers,
    ):
        tasks = [
            publishers.submit(one, gpu, projection, s, args)
            for s, args in zip(cfg["roles"], sources, strict=True)
        ]
        records = [f.result() for f in tasks]
    require(layout(projection)[0] == cfg, "calibration protocol changed")
    return dict(contract=cfg, fits=records, elapsed=perf_counter() - start)


def verify(pin):
    require(ROOT.resolve() == ROOT.absolute(), "substituted calibration root")
    doc = read_receipt(ROOT / "fit.json", pin)
    cfg, sources, folds = layout(doc["contract"]["inputs"])
    require(cfg == doc["contract"] and len(doc["fits"]) == len(FOLDS), "wrong calibration roots")
    audit = panel_inner._Audit(panel_inner._allocation())
    parents, ids = {}, {}
    for s, r, (decl, _, _) in zip(cfg["roles"], doc["fits"], sources, strict=True):
        roles.check(r, s)
        i = s["receiver"]
        parent = panel_ancestry.Parent(**r["parent"])
        path = Path(parent.artifact)
        meta = audit.document(parent)
        require(
            path == decl["output"]
            and Path(parent.receipt) == decl["receipt"]
            and meta["producer"]["file"] == str(parent.receipt) + ".training.json"
            and panel_inner._pin(roles.split(i), meta["producer"]["sha256"]) == s["pin"]
            and set(meta["roles"]) == {"fit"}
            and meta["roles"]["fit"]["sha256"] == s["pairs"]
            and meta["parents"] == {"structure": decl["parents"]["structure"].reference()},
            "untrusted producer or calibration roles",
        )
        audit.check(meta, roles.split(i))
        ids[i] = panel_ancestry._identity(path)
        parents[f"fold{i}"] = parent
    hashes = panel_ancestry.verify(parents, **panel_spectra.observed_sources())
    require(
        all(
            hashes[f"fold{i}"] == r["weights"] and ids[i][2] == r["weight_bytes"]
            for i, r in zip(FOLDS, doc["fits"], strict=True)
        ),
        "unverified scoring model",
    )
    return doc, folds, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "fit"))
    p.add_argument("projection")
    p.add_argument("--pin")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.command == "plan":
            cfg, _, _ = layout(args.projection, prepare=True)
            print("pin", isomer_fit.contract_digest(cfg), usage.process(), scope.report())
            raise SystemExit
        report = run(args.projection, args.pin)
    report.update(usage=usage.process(), scope=scope.report())
    path = ROOT / "fit.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("fit", data.digest(path), report["elapsed"], report["usage"], report["scope"])
